# MuseGlimmer ランタイム・サーバー contract

## C++ / HIP コアモデル (`muse_glimmer`)

独立モデルファミリー `muse_glimmer`（`include/shelf/models/muse_glimmer/`・`src/shelf/models/muse_glimmer/`）として `model_descriptor` / `model_weights_factory` / `model_policy` へ統合する。単一 GPU（`TP=1`）および 2 GPU テンソル並列（`TP=2`、`--tensor-parallel 2`）に対応し、組み込み MTP および `TP > 2` は明示的に `unsupported` を返す。Vision Tower のテンソルはテキスト推論時のチェックポイント検証・ロードで安全にスキップする。

### テキストモデル数式契約

- 52 層 Dense・`hidden_size=6656`・`intermediate_size=19968`（SwiGLU）・`num_attention_heads=32`・`num_key_value_heads=2`・`head_dim=128`・`vocab_size=202048`・`tie_word_embeddings=false`。
- `embed_norm`: パラメータなしの weightless RMSNorm（`eps=1e-5`）。
- 各層 Sandwich 4 正規化: `input_layernorm`（`1+w`, `eps=1e-5`）・`post_attention_layernorm`（`1+w`, `eps=1e-8`）・`pre_feedforward_layernorm`（`1+w`, `eps=1e-5`）・`post_feedforward_layernorm`（`1+w`, `eps=1e-8`）。
- 最終正規化 `model.language_model.norm`: `0+w`（`RmsNormWeightMode::DIRECT`, `eps=1e-5`）。
- Q/K 正規化とスケール: RoPE 前に per-head weightless RMSNorm（`eps=1e-5`）を適用し、アテンションスケールは `qk_scale_factor / sqrt(head_dim)`（`3.87 / sqrt(128)`）。
- Gated Attention: `input_layernorm` 出力から独立 `self_attn.gate_proj` を計算し、アテンション出力へ `sigmoid(gate)` を要素積してから `o_proj` → `post_attention_layernorm` → 残差加算を行う。
- 3:1 SWA / Global・Hybrid RoPE / NoPE: Local 層（`sliding_attention`, `sliding_window=2048`, `rope_theta=500000.0`）と Global 層（`full_attention`, `sliding_window=0`, NoPE `layer_rope_theta=0`）を層ごとに切替える。
- 出力ヘッド: 独立 `lm_head` の出力ロジットへ `ScaleNode` で `output_multiplier`（`0.19611613513818404`）と `final_logit_softcapping * tanh(logits / final_logit_softcapping)`（`20.0`）を適用する。

### 重み・KV キャッシュ・DFlash2 外部ドラフター

- 重み形式: 4-bit EXL3-INT8（mul24 `0x00DCD12D`）および BF16。
- KV キャッシュ形式: `BF16`・`FP8`・`rotg4`（`rotg4:k4v4` / `rotg4:k5v4`、`head_dim=128` 向け `RHT-128` 4 グループ×32 要素・72B/88B スロットに対応）。`qk_scale_factor=3.87` の実モデル品質検証により、`--kv-cache-dtype auto` の既定値は `rotg4:k5v4` を選択する。可変長 `PagedKVPool` へは Global 13 層のみを確保し（`rotg4:k5v4` で 1 トークンあたり `4,160 B`、1M トークンで約 `3.88 GiB`）、SWA 39 層（`sliding_window=2048`）はシーケンススロット単位の固定長リングバッファ `SwaRingKvPool`（`kStateIdSwaRing`、`ring_pages = ceil((sliding_window + max(max_batch_rows, 64) + page_tokens) / page_tokens) + 2`、BF16/FP8/RotG4＋先頭 16 トークン FP16 Sink・Prefix Cache チェックポイント保存復元・DFlash2 Tree Verify パス収集対応）へ分離して保持する。デコードは `v_decode_d128_q16`（BF16 / ハードウェア FP8 復号 4-wave 独立 WMMA split-K 最大 128 分割・`rows * q_heads` 並列リダクション）・`RotG4Split`（`rotg4_split_wmma_128` 4-wave 独立バリアレス WMMA・Wave32 レジスタ LUT・最大 128 分割・`rotg4_reduce_128` 並列 WHT-128・SWA 実効長上限付き）、プリフィルは `attention_paged_prefill_d128_fast`（BF16/FP8/RotG4 2 ページ WMMA・SWA タイルスキップ）、DFlash2 検証は `paged_verify_d128`（`q=32, kv=2, head_dim=128`・`rows <= 8` 時の `kv_heads` 単位共有 1 回読込・最大 128 分割・Wave32 レジスタ LUT・BF16/FP8/RotG4・SWA 対応）を使用する。
- 実行最適化: `c=1..16` AR Decode、複数要求 DFlash2 Verify（`c >= 2, M <= 16`）、`TP=2` 単一・複数要求 Verify（`M <= 32`）、および `--ngram` 併用時の 31 トークン Online Suffix Verify（`M <= 32`）は既定で GPU-MCU 実行経路（`SHELF_MUSE_GLIMMER_MCU=1`、`=0` で通常 HIP Graph / Verify MK 経路へ切替）を使用する。`TP=2` では各ランク `q_heads=16 / kv_heads=1 / inter=9984` と `lm_head` 語彙 2 分割（`202,240 = 2 × 101,120`、LL128 P2P argmax 結合）で動作し、Post-RMSNorm 直前に行単位フラグレス LL128 P2P AllReduce を融合する。`rotg4`（`k5v4` / `k4v4`、`v_bits=4`）では AR Decode（`c=1..16`）・DFlash2 / Online Suffix Verify（`M <= 32`）とも全コンテキスト長で GPU-MCU を適用し、`BF16` KV では短文 Verify（可視長 `<= 512`）・AR（可視長 `<= 1024`）で GPU-MCU を適用する（MCU 非対応の `FP8` KV は HIP Graph / Verify MK を維持）。単一 GPU での単一要求フル幅 DFlash-2 Verify（`c=1, M=16`, 可視長 `<= 8192`）および MCU 非適用となる Verify（`ROTG4` の `17 <= M <= 64`・`BF16` の可視長 `> 512` または `M > 16`・`FP8` の `2 <= M <= 64`・`SHELF_MUSE_GLIMMER_MCU=0` 時、チェーン／ツリー検証およびデバイス側 `has_tree_mask_dev` ゲート対応・`SHELF_MUSE_GLIMMER_SPARSE=0` 時）は 128-CTA 協調永続 Verify Megakernel（`src/shelf/models/muse_glimmer/kernels/verify_megakernel.hip`・`verify_mk_dispatch.hip`、`SwaRingKvPool`＋`PagedKVPool` 対応、`M <= 16` `kMT=1` / `17 <= M <= 64` `kMT=2`、層別適応 `active_splits`）を自動適用し、単一要求長文 Verify（`c=1`, 可視長 `> 8192`）・`M > 32` AR / 非 MCU 経路・未対応サンプリング条件では HIP Graph（`default_verify_graph_cache=true` 常時有効、`paged_verify_d128` / `RotG4Split` 128 分割 WMMA Full Attention）を自動選択する。DFlash-2 自動検証行予算は **`VerifyBudget = 24`**（`muse_glimmer_verify_batch_row_budget`, `ROTG4`/`FP8`/`BF16` 共通、`DFLASH2_SESSION_POOL_SLOTS = 8` に整合）を登録し、`c=1`（`TP=1`: Verify MK `<= 8K` / `paged_verify_d128` `> 8K`、`TP=2`: 協調 GPU-MCU `M <= 32`）・`c=2..5, M <= 16`（GPU-MCU）・`c=6..8, 17 <= M <= 24`（`TP=1`: Verify MK、`TP=2`: GPU-MCU `M <= 32`）の最適経路で投機し、`c >= 9` は自動 AR 退避（`c=9..16` は連続バッチ GPU-MCU、`c >= 17` は grouped EXL3 DirectForward）＋同時数低下時の自動リシード復帰を行う。Decode / Verify は全コンテキスト長で 100% ロスレスの Full Attention を維持する。長文 Prefill（8K 超）は既定で Full Attention とし、`SHELF_MUSE_GLIMMER_SPARSE=1` 指定時のみ NoPE Global 13 層 Quest 型 FP8 `(k_min, k_max)` Sparse Prefill を有効化する。通常経路および Prefill・`M > 16` バッチでは `direct_exl3_grouped_projections`（`rows <= 64` の 4-way `q+k+v+attn_gate` / 2-way `mlp_gate+mlp_up` グループ化投影）・`rows >= 64` 4-way/2-way EXL3 融合（`direct_exl3_post_norm_res_pre_norm_rotate_multi`）・weightless QK-Norm＋RoPE 融合・`Exl3AttnProducer`（`6656×4096`）・`Exl3SwigluProducer`（`19968×6656`）・最終ギャザー融合（`H=6656, V=202112`）を使用する:
  - `SHELF_MUSE_GLIMMER_MCU`（既定 `1`、`0` で無効化）: 上記条件を満たす単一要求および複数要求連続バッチの Decode / Verify（`c=1..16`, `M=1..32`・`M <= 16` 1 タイル WMMA および `17 <= M <= 32` 2 タイル WMMA・DFlash2 chain / 適応ツリー検証 `rope_positions` / `tree_anc_offsets` / デバイス側 `has_tree_mask_dev` ゲート対応、`muse_glimmer_mcu_context_eligible`）を専用高占有率カーネル群（WMMA 転置コレスク `codes` レイアウト `[p][g][s][h][m][8B]`、`M <= 16` の EXL3 5/4/6-bit WMMA および 3-bit `head_screen` すべて `occ=16.0`、AR Decode 向け 4-wave 独立バリアレス FP16 WMMA Split-K `attn_split_k5/k4`、DFlash2 Verify 向け 8-wave 行間 KV 共有 FP16 WMMA Split-K `attn_verify_k5/k4`（リクエスト単位で最大 8 行の均等グループへ分割して 1 ページ K/V を LDS で 1 回復号共有、`occ=8.0`）、BF16 向け `attn_split_bf16`（`occ=16.0`）、動的 Split-K 最大 128 分割・SWA/Global 独立分割・`16 MiB` フラット部分和バッファ）へ分割し、`barrier=1`（大グリッド完了・レーン合流）と `barrier=0`（Lane 0/1 デュアルレーン並列・極小後処理 `kChain` チェーン＋K$ 無効化）を混在させた直線 AQL プランで GPU-MCU 実行する経路（`mcu_abi.h`・`mcu_decode.{h,hip}`・`mcu_workers.hip`）。Layer 0 での `embed_tokens`（BF16 / `Int8W32`）＋weightless RMSNorm＋`input_layernorm`＋4 平面量子化の融合実行、coherent mapped `dev_dyn` によるゼロコピー引数受け渡し、512 スレッド LDS 完結融合カーネル（`PostAttnRes+PreFfNormQ2`・`PostFf+Tap+NextPreAttn`）、5 層 hidden tap、固定 2-Stage 3-bit `head_screen`（単一・複数要求とも全出力同一ポリシー時に Greedy および `top_k <= 64` Gumbel 結合確率的サンプリング `in_wgp_sample_screened_topk_gumbel_wgp` の双方に対応、`TP=2` Greedy では語彙 2 分割 LL128 P2P argmax 結合を実行、`top_k=0` や `top_k > 64` または `head_screen` 非対応時は全語彙 6-bit＋`sampling_sample_row` へ自動切替、Greedy/Stochastic 混在時は 52 層本体を MCU 実行してテールのみ通常経路へ委譲）を用いる。非対象バッチ（Prefill・`M > 32`・永続 Verify MK 等）へ切り替わる際は常駐 FSM を `release_resident`（`pause_muse_glimmer_mcu_resident`）で一時停止し、次回の対象ステップで自動再開する。
  - `SHELF_MUSE_GLIMMER_SPARSE`（既定 `0`、`1` で有効化）: NoPE Global 13 層の長文 Prefill（8K 超）向け **Quest 型 FP8 E4M3 外向き丸め `(k_min, k_max)` バウンディング直方体**（128 次元方向性保持・`256 B / (layer, page, kv_head)` ≒ `52 MiB / 128K`・Full Write 維持・`page_off > 0` 時の KV ページ厳密再計算による投機ロールバック非汚染）を有効化するオプトイン経路。Prefill（8K 超）では `(q_min, q_max) × (k_min, k_max)` の 4 積最大上界と Compact Unpack により未選択ページの `rotg4` 復号をスキップしつつ最終プロンプトチャンクを Full Attention で保護し、Decode / Verify でもメタデータ更新のみ継続してマルチターン Prefill の整合を保つ。
- DFlash2 外部ドラフター（`--dflash2-model-dir`）: 既存の `src/shelf/runtime/dflash2/`・`src/shelf/kernels/dflash2/` を共用し、GDN 状態を持たないターゲット（`num_gdn_states == 0`）で安全に動作する。`target_layer_ids=[1, 13, 25, 37, 49]`（`tap_shift=0`）と Target の `embed_tokens`・`lm_head`（3-bit `head_screen` 共有対応）を共有し、ドラフター側 `lm_head` の `output_multiplier` / `final_logit_softcapping` はドラフター自身の `config.json`（未指定時は `1.0` / `0.0`）のみを適用する（`Muse-Glimmer-1.5-30B-assistant` の `norm.weight` RMS=0.509 は既にターゲット倍率相当を織り込み済み）。DFlash2 側の `attention_conv`/`mlp_conv` `kernel_projection`（`grouped_dynamic_conv_vec4_kernel` および `conv_finish_residual_rmsnorm_vec4_kernel` 融合）および EXL3-INT8 グループ化投影（QKV 3-way・Gate/Up 2-way・SwiGLU 融合 Down）にも対応する。
  - `SHELF_DFLASH2_ADAPTIVE_TREE`（既定 `1`、`0` で無効化）: 単一要求 Greedy（`--dflash2-tree-budget` 未指定・`block_size == 16`）において、末尾の 1-WGP（256 スレッド・LDS 完結、`spill=0`）カーネル `dflash2_adaptive_tree_builder_kernel` が毎ラウンド `M=16` 枠を動的に「純正 `1+15` 鎖 ↔ 親条件付き 16 ノードミニツリー」へ変形する。高確信度区間（先頭 4 位置の累積確率 `>= p_lock`、既定 `0.85`）は `has_tree_mask_dev = 0` の純正鎖を出力し、低マージン区間のみ浅い位置の次点候補を親条件付き codebook 再評価で最大 1〜2 歩延長（減衰係数 `ext_gamma=0.75`）する。物理行を一次鎖優先で配置し、一次鎖ルートが採用されたラウンドは KV / SWA / Target Tap の Gather をスキップする。`DFlash2AdaptiveTreeDeviceOut`（960 B）により `verify_token_ids` とツリーメタデータをデバイス上で Verify 経路（`TP=1` / `TP=2` `hipMemcpyPeerAsync`）へ直接受け渡す。`--ngram` 併用時に強い Online Suffix 一致があるラウンドは適応ツリーをバイパスし、`M <= 32` 鎖として最大 31 トークンを検証する。
  - `SHELF_DFLASH2_TP2_BACKBONE`（既定 `1`、`0` で無効化）: `TP=2` 実行時、DFlash-2 5 層バックボーンの重みを `build_dflash2_tp_partition_plan` で 2 ランクに分割し、各層で `tp4_oneshot_ar_bf16_kernel_wide` による 2-rank P2P AllReduce を行う。rank 0 / rank 1 の両方で同期 HIP Graph（`propose_graph`）を実行し、rank 1 は `skip_selector=true` / `backbone_only=true` とすることで `DFlash2TpProposal::set_peer_backbone_source` が rank 1 の `backbone_output` をゼロコピー再利用する。
- 検証: CPU 契約（`test_muse_glimmer_config`・`test_muse_glimmer_direct_contract`：`VerifyBudget=24`・`resident_eligible` KV 判定・Verify MK 資格判定を含む）、永続 Verify MK 単体 GPU テスト（`test_muse_glimmer_verify_megakernel`：`SwaRingKvPool`＋`PagedKVPool`・`ROTG4 k5v4/k4v4` / `FP8` / `BF16`・`M=4/5/16/24`・チェーン／ツリー検証・30B 実ジオメトリ）、および合成チェックポイントによる PyTorch 参照 GPU パリティ（`test_muse_glimmer_parity_gpu`：BF16 / EXL3-INT8・SWA 境界・KV 3 形式・DFlash2 chain/tree・`--serve-stdio` リーク 0）で保護する。

### オプトイン SidecarV7 拡張（既定 OFF・`TP=1` / `TP=2` 両対応）

すべてのサイドカー拡張は既定 OFF のオプトイン構成であり、無効時は原子フラグ参照のみで通常推論経路（AR / DFlash2 / `TP=1` / `TP=2`）に影響しない。

- **自律制御・神経修飾＋Shared-KV ループ（`sidecar_v6.{h,cpp}`）**: 5 次元神経修飾状態と 122 KB 重み（`.sfsv6`）により、`ForceStopThinking`・`RequestRewindFork`・`FlagAbstain` の自律判定（`harness_guard` プロファイルで単発ランダム分岐のみ抑止）および Layer 24–36 の最大 `+2` 周 Shared-KV ループ（26 スロット Rank-16 分散 Loop-LoRA `.sflr` v2, 11.07 MB、および後半 4 層 Layer 48–51 非線形 SwiGLU-LoRA `.sflr` 8 スロット, 3.41 MB）を実行する。`TP=2` では各ランクへ LoRA を複製し rank 0 主導でステップ更新する。
- **ネイティブ QSA v2（`qsa_sidecar.{h,hip}`）**: NoPE Global 13 層向けの行単位 INT8 サイドカー（`SFQSA002`, 55.4 MB; `SFQSA001` BF16 後方互換）。`__builtin_amdgcn_sudot4` GPU-MCU 疎 Decode（最大 2M トークン・`kMuseMcuQsaMaxSelPages=2048`）・`PIN_RECENT`（最大 12,288 トークン）・コンテキスト長自動正規化付き層別 GA ロールバック（`muse_qsa_effective_fallback_mass_th`）・QSA ガイド付き Sparse Prefill（VRAM / Host-L2 KV 両対応）を提供する。`TP=2` では各ランクが独立したデバイススロットを保持し、追加 AllReduce なしで同一選択を行う。
- **L1 動的 Delta-PLE 記憶（`POINT` サンプラ、`franken_ple.{h,hip}`）**: ホスト側ゼロコピー `mmap`（`SFDPLE02`、任意スロット数 `num_slots`・4-way セットアソシアティブ・可変ランク最大 `512`・`gate_dim <= 64` 属性文脈ゲート・セッション内エンティティリングバッファ `recent_ents[16]`・8 KB MALL 常駐 Mip2 存在ビットマップ）および `SFDPLE01`（16,384 スロット Rank-64 後方互換）に対応したエンティティ N-gram ＋ step-chained 記憶テーブル。GPU 側へは読出し射影行列 `W_out` と属性文脈ゲート射影 `W_q_gate`（MALL 常駐・数 MB）のみを配置し、`run_muse_glimmer_direct_tail` にて AR Decode・DFlash2 Verify（拒否ドラフトの自動巻戻しと複数候補行評価）・`TP=1`/`TP=2` 共通で最終読み出し直前に RMS 整合加算を行う。未ヒット時は MCU `lm_head` 経路を維持し、属性ゲート付き候補では最大コサイン類似度が `gate_tau` 未満の場合に無音スキップする。
- **L2 Mip2 隠れ状態セマンティック記憶（`LINEAR` サンプラ、`franken_ple.{h,hip}`）**: `SFL2M001` バイナリ（IVF 粗セントロイド＋CSR クラスタオフセット＋最大 8 ステップ鎖エントリ、`W_q_sem`・`W_out_sem` MALL 常駐）を読み込み、Layer-52 正規化隠れ状態から GPU 1-WGP 内で直接意味検索・高マージンゲート（`s_1 >= tau_sim`・`s_1 - bg >= tau_margin`・`s_1 - s_2 >= 0.06`）・多ステップ自動連鎖・ロックフリー GPU Feedback Ring（`kFeedbackRingCap = 1024`, `ple_feedback` RPC 回収）を実行する。3 重 Foil ガード（`POINT` 優先排他・直近 32 トークン内の未登録数値 ID／固有名詞ハード遮断・Hard-Negative 対照学習）により 1 文字違い Foil へのフォールバック誤発火を抑止する。
- **オンライン継続学習・睡眠 Mipmap 統合・ホットリロード経路**: `shelf-server` は `--sidecar-v7-telemetry-dir`（軽量対話テレメトリ書出し）・`GET /v1/sidecar_v7/status`・`POST /v1/sidecar_v7/reload`（`delta_ple_path` および `semantic_l2_path` の無再起動ホットリロード）を提供する。`tools/sidecar_v7_sleep_distill.py`（`SFDPLE02` 4-way 割当・自己完結潜在リプレイ・属性単位上書き・LRU・安全エイリアス展開・4 層毒防御）、`tools/sidecar_v7_sleep_consolidate.py`（サリエンス選別・矛盾上書き正規化・Mip2 `SFL2M001` IVF ボトムアップ生成・4 項目自動リグレッションゲート）、および `tools/sidecar_v7_online_trainer.py`（`1:1` / `2:2` 両対応＋4 項目シャドウ検証ゲート）と連携する。
- 検証: `test_muse_glimmer_sidecar_v6_cpu`・`test_muse_glimmer_qsa_sidecar_cpu`・`test_muse_glimmer_franken_ple_cpu`。R&D 実測の詳細は `docs/research/20261224/muse_glimmer_sidecar_v7_report.md` を参照。

### Vision エンコーダ＋マルチモーダルプロジェクタ (`muse_glimmer_vision`)

- 実装箇所: `src/shelf/models/muse_glimmer/vision/`（`vision_weights.{h,cpp}`・`vision_encoder.{h,hip}`）を `VisionEncoderSession`（`src/shelf/models/vision_encoder.cpp`）へ統合し、サーバー側は `src/apps/server/serverlib/muse_glimmer_vision.py` で提供する。
- 数式契約:
  - パッチ埋め込み: `(temporal=2, channel=3, py=14, px=14)` 展開（`patch_dim=1176`、WMMA 向けに 16 要素境界 `1184` へゼロパディング）による bias なし線形射影。
  - 2D 位置埋め込み: `position_embedding_table`（`32×32`）の双線形補間（`align_corners=False`, `padding_mode="zeros"`）。`use_ij_pos_encoding=true`（MuseGlimmer 1.5）は `(gh, gw)` 順、`false`（1.0）は `(gw, gh)` 順を切替える。
  - `ln_pre`（LayerNorm `eps=1e-5`）→ `32×32` 疎ウィンドウ並び替え（`sp_perm`）→ 50 層 ViT（`hidden_size=1536`, `intermediate_size=8960`, `16` heads, `head_dim=96`, 2D 1-indexed `[w, h]` NEOX RoPE `theta=10000`, `layer_types` に従う `window_attention` / `full_attention` WMMA Flash Attention, exact erf GELU）→ `ln_post` → 逆並び替え＋`merge_size=2` channel-outer pixel-shuffle（`6144` 次元）→ `vision_adapter`（`6144→4096→4096`, bias なし, exact erf GELU）→ `vision_projection`（`4096→6656`, bias なし）→ `perception_emb_norm`（weightless RMSNorm, `eps=1e-5`）。
- 量子化・実行モード: 6-bit EXL3-INT8（`mul24`）および BF16 重みの両方に対応。既定（`--vision --vision-device auto|gpu`）は GPU HIP エンコーダ＋`SHLFMM02`、`--vision-device cpu` は PyTorch CPU フォールバック＋`SHLFMM01` を使用する。`--vision` 未指定時は 0 B の追加 VRAM でテキスト専用推論の速度・出力に影響しない。
- ランタイム統合: `ContinuousBatcher` および `dflash2_spec_prefill` が `MultimodalPrefillState` 経由で AR・DFlash-2 の両方で画像埋め込み注入に対応し、プリフィル完了・キャンセル・エラー時に即時 GPU/ホスト解放する。1D RoPE（`mrope_delta=0`）のためデコード時は通常の HIP Graph / DFlash-2 検証を維持し、画像リクエストではプレフィックスキャッシュの検索・保存を無効化する。
- プロンプト展開と動画拒否: テンプレートの `<|patch|>`（200092）を画像ごとに `<|image_start|>`（200080）+ `N_i` 個の `<|patch|>` + `<|image_end|>`（200081）へ展開する。動画入力（`video_url` / `input_video` / `video` / `video_token_id=200091` / `grid_t > 1`）は明示的に HTTP 400（`unsupported_parameter`）または `Status::unsupported` を返す。
- 検証: `test_muse_glimmer_vision_cpu`、`test_muse_glimmer_vision_gpu`（`head_dim=96`・BF16 / 6-bit EXL3・`window_attention`/`full_attention`・`use_ij_pos_encoding`・複数画像・oversized 一時作業領域・VRAM リーク 0）、`tests/server/test_muse_glimmer_vision.py`。

## モデル検知（サーバー）

`config.json` の `model_type: "muse_glimmer"` と `architectures: ["MuseGlimmerForConditionalGeneration"]` を `serverlib.muse_glimmer` で検知する。DFlash2 アシスタントの `model_type: "qwen3"` をベースモデルと誤検知しない。

## チャットテンプレート

実 `chat_template.jinja` をプロンプトレンダリングの正本とする。`reasoning_effort` は `low=8`、`medium=32`、`high=256`、既定 `xhigh=512` である。テンプレート自身は `enable_thinking` を参照しないため、サーバーは次の規則で整合を取る。

- `enable_thinking=false` の工具なし要求では、生成 prompt に ` to=user<|message|>` を付加し、思考チャネルを生成させない。
- `enable_thinking=false` または強制ツール接頭辞（関数名指定・単一ツールの `required`）注入時は、`to=self` を思考として公開せず、`reasoning_content` と `reasoning_tokens` を 0 とする。工具あり・`tool_choice="auto"`（または複数ツールの `required`）かつ `enable_thinking=true` では `to=self` を `reasoning_content` と `reasoning_tokens` として返す。
- 履歴の `reasoning_content` は `preserve_thinking=false` または思考無効時に除去する。

## 応答チャネル

- `to=self` は `reasoning_content`。`<|eom|>` は応答終了ではなくチャネル切替である。
- `to=commentary` はユーザー可視の中間更新なので、OpenAI の `content` deltas として送出する。非ストリーミングの `content` も同じ順序で連結する。
- `to=user` は最終応答の `content`。`<|eot|>` と `<|end_of_text|>` で生成を終了する。チャネル境界直後の `<|eom|>` / `<|eot|>` / `<|end_of_text|>` やヘッダ前の空白・改行も誤漏洩なく処理する。
- ByteLevel トークナイザの `feed_ids()` は増分 UTF-8 デコーダで復号し、トークン境界を跨ぐマルチバイト文字（絵文字・CJK 等）の `U+FFFD` 化を防ぐ。
- ツール受信者は `to=<function_name>`、本文は `<atem:function_calls>` / `<atem:invoke>` / `<atem:parameter>` 形式。1 メッセージ 1 呼び出しを基本とし、`<|eom|>` で連続した複数呼び出しも解析する。
- `tool` ロールの結果は `<|start|>tool <name><|message|><tool_output name="...">` 形式でレンダリングする。

## ToolChoice と構造化出力

`auto` / `none` / `required` / 関数指定を検証する。強制指定では ATEM のツール接頭辞を prompt に付加し、生成側に漏らさない。`<|eom|>` / `<|eot|>` で閉じた不正・未知・strict 違反・禁止ツール呼び出しは、後続で `finish=length` に達した場合でも `tool_parse_failure` として即座に拒否する。未終端の途中打ち切り呼び出しは `finish=length` では出力せず、その他では `tool_parse_failure` とする。strict ツールの引数はサーバー側で schema 検証する。

`response_format` の `json_object` / `json_schema` は XGrammar を使用する。MuseGlimmer は複数チャネルを共有する単一 grammar を持てないため、構造化出力は `enable_thinking=false` と `to=user` の prompt 接頭辞に限定する。思考有効との組み合わせは `unsupported_parameter` とする。

## 検証（サーバー）

`tests/server/test_muse_glimmer_server.py` は実テンプレート、4 段階の effort、チャネル、ATEM、任意境界のストリーミング、ToolChoice、tool result、HTTP を CPU で検証する。
