# 既定ポリシー正本表（Default Policies）

本ドキュメントは、`shelf` の推論・投機デコード・並列実行における **既定ポリシー値の正本** である。
Verify / AllReduce / Megakernel / KV / Prefix Cache の性能改善を行った際は、本表の既定値・最終チューニング SHA・見直し候補を確認し、再評価が必要かを判断する。

> [!NOTE]
> 本表に記載する SHA と日付は、各既定値が最後にチューニング・確定された時点を追跡する基準契約（ドリフト監査用ベースライン）である。コード上の既定値を変更した場合は本表も同一コミットで同期する。

---

Qwen4-35B-A3B の GPU-MCU 選択は [環境変数の設定](../user/env_vars.md) に従う。既定の `SHELF_MCU=auto` はヘッドレスと確認できる `gfx1201` が対象で、常駐容量の検査を通った場合に使う。単一 GPU（`TP=1`）で `--mtp-drafts` 未指定かつ `SHELF_MCU_MTP=2` 有効時、単一要求（`c=1`）の自律ループは既定で `K=4`（`M==5` 高速 Verify）+ `Dyn-K`（`th1=1.0` / `th3=3.0`）を選び、同時実行（`c >= 2`）は自動的に固定 `K=2`（`Dyn-K` バイパス）で動作する（`--mtp-drafts N` の明示指定で固定幅へ戻せる）。`TP=2`（2× R9700 P2P）では AR Decode（FP8 KV は生成 ID の差を避けるため `SHELF_MCU_BATCH_DECODE=1` の明示時のみ、既定 `c=2..16`）および Greedy 統合 MTP（既定 `c=1..4`、`McuBatchMtpTeam`）が GPU-MCU 協調経路（`o_proj` split-K 融合 LL128 AllReduce＋16 KiB P2P argmax 補助バッファ）に対応する。

Mistral 5 は [連続バッチ処理](architecture.md#mistral-5-の実行境界) で各要求の状態を独立して管理する。内蔵 MTP は単独のデコードで最大 3 個まで動的に選ぶ。受理率による縮小は 4 ラウンド目の完了後、先読みの停止は 8 ラウンド目の完了後から判定する。複数要求の同時デコードで Dyn-K 有効時は検証行コストに基づき `B=2` および `B=6..8` で最大 1 個、`B=3..5` と `B=9..16` で最大 2 個を選ぶ。全バッチで実効検証行予算に収まるよう K を縮小し、行数 64 の上限では 17 件で最大 2 個、32 件で 1 個にする。固定 K と Dyn-K の双方で同じ行予算の上限を適用し、B=16 で実効行数 17 のような予算不足時は AR へ切り替える（`e1361089` ベース、2026 年 12 月 20 日）。検証行数やグラフの再利用条件を変更したときは、貪欲生成と公式サンプリングで固定 1 個と 2 個を再比較する。Dyn-K が無効なときは現在設定されている上限に従う。生成可能な長さと作業領域の上限は常に適用する。Mistral 5 の [検証行予算](../user/compute.md#mistral-5-のテキスト生成)が正の場合は、この上限内で共通の割り当て処理を使う。

Mistral 5 の KV 形式は主層と MTP を独立に解決する。MTP の `auto` は自身の DSA の `fp8_kv_cache` が有効な場合だけ FP8 を選び、無効な場合は BF16 core を維持する。再評価では長文での出力品質、同時要求数ごとの生成速度、先頭保護領域を含むメモリ使用量を確認する。

Mistral 5 の `serve` は[プレフィックスキャッシュ](prefix_cache.md#mistral-5)を既定で有効にする（`e83cb3aa` ベース、2026 年 12 月 19 日）。保存間隔は 4096 トークン、保持上限は 128 件かつホスト側で 8 GiB。モデルや同時会話数を変更した際は、再利用率、初回入力の処理時間、ホストの空き容量を再評価する。

Mistral 5 の入力処理は既定で最大 1,024 行（`afa46130`、2026 年 12 月 19 日）、デコードの融合は既定で有効（`SHELF_MISTRAL5_MK=0` で無効化可）。少数行の MQA のキー分割、DSA の複数 CTA による選択、系列長 65,536 未満の DCP 候補のパックを既定で使う（`4326dfd8`、2026 年 12 月 18 日）。長文 prefill（記述子未使用・FP8 `rows >= 16` / BF16 `rows >= 32`・各行のローカル有効長 `>= 6,144`）では、既存 64 MiB `dsa_scores` 作業領域のみを再利用する完全ロスレス Dual-Anchor DoSA 融合インデクサ（`launch_dsa_scores_and_topk_dosa`、`kDsaDosaAutoLocalLenGate = 6144`）を既定で有効化する（A-908、2026 年 12 月 23 日）。再評価では重み形式別に単独生成と混合長バッチの一致、長文での速度と候補の丸めによる差を確認する。

## 1. モデル系統 × GPU 数 × 並列構成ごとの既定値一覧

| モデル系統 | GPU 数 / 構成 | `default_mtp_drafts (K)` | `auto_verify_budget (B)` | DFlash2 / DFly2 `B` 上限・`K` 上限 | TP / Verify Graph 既定 | Megakernel 既定 | 最終チューニング SHA・日付 | 今後の見直し候補 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** (`qwen4`) | **1 GPU** (`TP=1`) | `2`（1 層 MTP・バッチ `c >= 2` 固定）<br>単一要求 `c=1` GPU-MCU 自動時: `K=4`（`M==5`）+ `Dyn-K`（`th1=1.0, th3=3.0`） | MTP: `64`（ROTG4 かつ Verify MK ON 時、`c >= 33` で自動 AR）<br>BF16 KV / MK OFF 時: `0` | DFlash2: `B = min(hw, max_batch)`（ROTG4 Verify MK 上限 `64`、`c >= 22` で自動 AR へ移行）<br>コスト認識 Geometric-MLE Adaptive-K 既定 ON（`K_max(c)`: `c=1: 6`, `c=2..4: 3`, `c=5..21: 2`、`--no-dflash2-adaptive` で固定幅）<br>`dflash2_max_drafts = 6`（EXL3/BF16、FP8 MoE は `0`＝無制限）、`verify_draft_cap = 7` | TP Graph: N/A（1 GPU）<br>単一 GPU Verify Graph: `qwen3_5_qsa` の DFlash2 target で既定 ON | **ON**（`SHELF_QWEN4_35B_MEGAKERNEL=1`）<br>ROTG4: Decode/Batch/Verify `M <= 64`<br>BF16: Batch `M <= 16`・Verify `M <= 8` | `98754a17` ベース / 2026-12-18（1-GPU `c=1` GPU-MCU `K=4 + Dyn-K` 既定 ON・`c >= 2` 自動 `K=2` 固定）<br>`a48e0532` ベース / 2026-12-17（DFlash2 `B=64`・`K_max(c)`・Geometric-MLE Adaptive-K 既定 ON） | Radix Prefix Cache 併用時の DFlash2 境界スナップショット頻度最適化 |
| **Qwen4-35B-A3B** (`qwen4`) | **2 GPU** (`TP=2`) | `2`（1 層 MTP） | MTP: `64`（ROTG4 時、`tp_size <= 4` 許可、`c >= 33` で自動 AR）<br>BF16 KV 時: `0` | DFlash2: `B = min(hw, max_batch)`（ROTG4 時最大 `64`、`c >= 22` で自動 AR）、コスト認識 Geometric-MLE Adaptive-K 既定 ON（`K_max(c)` 適用）、`dflash2_max_drafts = 6`、per-shard coarse head・最適 Top-K・`sampled_ids_only` 既定 ON | **ON（既定 `64` 行まで）**<br>TP Segment Graph 常時有効 | **ON**（2 GPU P2P fine-grained inbox 経由で Decode/Batch/Verify 対象、ROTG4 `M <= 64` / BF16 Batch `M <= 16`・Verify `M <= 8`） | `91d76a38` / 2026-12-20（GPU-MCU AR はランクごとに 64 ブロックを精査、FP8 AR は明示指定時のみ、統合 MTP は既定で最大 4 要求）<br>`a48e0532` ベース / 2026-12-17（DFlash2 `B=64`・Adaptive-K 既定 ON 同期）<br>`4e868905` (2026-12-12) | `c=24..32` 帯での `Concentrate` / `Balanced` 切替点の再評価 |
| **Qwen4-35B-A3B** (`qwen4`) | **4 GPU** (`TP=4`) | `2`（1 層 MTP） | MTP: `64`（ROTG4 時、`fg4` 4-rank P2P 許可、`c >= 33` で自動 AR）<br>BF16 KV 時: `0` | DFlash2: `B = min(hw, max_batch, 16)`（ROTG4 時最大 `16`、`c >= 6` で自動 AR）、`dflash2_max_drafts = 6` | **ON（既定 `64` 行まで）**<br>TP Segment Graph 経路を使用 | **ON**（4-rank P2P `fg4` 4-slot ゼロ MALL フラッシュリング経由で Decode/Batch/Verify 対象、ROTG4 `M <= 64` / BF16 Batch `M <= 16`・Verify `M <= 8`） | `a48e0532` / 2026-12-17（4 ランクの一体型 Decode/Verify と DFlash2 の自動予算） | — |
| **Qwen3.8-Flash-Next** (`qwen4`) | **2 GPU** (`TP=2`, EXL3 Mod-2) | `2`（1 層 MTP） | MTP: `64`（ROTG4 時、`qwen4_flashnext_verify_batch_row_budget` 登録済み、`c >= 33` で自動 AR）<br>BF16 KV 時: `0` | DFlash2 は ROTG4 かつ TP 通信条件を満たす場合に最大 64 行。6 行を超えると通常の TP 実行を使う。`dflash2_max_drafts = 6`、`verify_draft_cap = 0` | **ON（既定 `64` 行まで）**<br>（`Decode M >= 4` / `Verify M >= 7` で自動適用） | **ON**（`SHELF_FLASHNEXT_MEGAKERNEL=1`・`BATCH=1`・`VERIFY=1`）<br>2-rank P2P (`fg4`) 永続 MK、ROTG4/BF16 とも Decode `1 <= M <= 3`・Verify `2 <= M <= 6`（上限を超える場合は通常の TP 実行に戻り、条件を満たせば TP Segment Graph を使用） | `c6bd9f73` / 2026-12-13（`exl3_mod2` + 2-GPU 永続 MK・`TP=2` カットオフ最適化） | `Verify M=3` 時の MoE P1 尾波解消と `TP=2` Prefill さらなる高速化 |
| **Qwen3.8-Flash-Next** (`qwen4`) | **4 GPU** (`TP=4`) | `2`（1 層 MTP） | MTP: `64`（ROTG4 時、`qwen4_flashnext_verify_batch_row_budget` 登録済み、`c >= 33` で自動 AR）<br>BF16 KV 時: `0` | DFlash2 は 4 ランクで自動予算なし（`hw = 0`）。`dflash2_max_drafts = 6`、`verify_draft_cap = 0` | **ON（既定 `64` 行まで）**<br>（MK 対象外 `M > 16` やフォールバック時に適用） | **ON**（`SHELF_FLASHNEXT_MEGAKERNEL=1`・`BATCH=1`・`VERIFY=1`）<br>4-rank P2P (`fg4`) 永続 MK、ROTG4/BF16 とも `M <= 16` | `aab1f0e8` / 2026-12-13（MTP `B=64` 適用）<br>`5f697658` (2026-12-13) | **TP4 永続 MK の `M <= 16 → 64` 拡張**および `c >= 24` 高並列帯での自動 AR 移行点再評価 |
| **Hy4-Flash** (`hy4_flash`) | **4 GPU** (`TP=4`) | DFly2 既定 `4`（設定可能範囲 `2..5`） | DFly2: `192`（`Hy4GroupedPlan::max_rows`、`c >= 97` で自動 AR） | DFly2: `B = 192`（`default_dfly2_auto_verify_budget(192)`）、`max_draft_tokens = 5`<br>`default_adaptive_ar_min = 0`（同時数による強制 AR 無効、`--dfly-adaptive` で受理率 EMA による動的 K / AR 切替＋`c > 16` で `K <= 4` クランプ） | TP Segment Graph: N/A<br>専用 HIP Graph: **ON**（全 peer P2P かつ `tp in {1,2,4}` で target / draft とも既定有効） | なし（専用 HIP Graph + `Hy4GroupedPlan` 融合カーネル、DFly2 3-bit `head_screen` は `tp <= 2 \|\| dfly_single_gpu` で既定 ON） | `2e6e1c7b` / `db55ac7a` (2026-12-11)<br>`158af78e` (2026-12-08) | 高同時数（`c=16..32`）での `adaptive_ar_min`・`B=192` 上限（`B=64/96/128` 比較） |
| **MuseGlimmer 1.5** (`muse_glimmer`) | **1 GPU** (`TP=1`) | なし（組み込み MTP 非対応） | DFlash2: **`24`**（`ROTG4` / `FP8` / `BF16` KV 時、`DFLASH2_SESSION_POOL_SLOTS=8` に整合し `c >= 9` で自動 AR） | DFlash2 外部ドラフター（2.77B EXL3-INT8、`target_layer_ids=[1,13,25,37,49]`、`default_dflash2_drafts=15`・`dflash2_max_drafts=15`）、`B = min(24, max_batch)`（`c=1..8` で投機継続、`c >= 9` で無タップ自動 AR 退避＋同時数低下時自動リシード復帰）、単一要求 Greedy（`--dflash2-tree-budget` 未指定）では 1-WGP 親条件付き適応 `M=16` ツリー（`SHELF_DFLASH2_ADAPTIVE_TREE=1` 既定 ON、`p_lock=0.85, ext_gamma=0.75`、0-copy デバイス橋渡し＋一次鎖優先レイアウトによる Gather スキップ）および `--ngram` 併用時の 31 トークン Online Suffix バイパス（`M <= 32`）を使用、コスト認識 Geometric-MLE Adaptive-K 既定 ON（`muse_glimmer_dflash2_adaptive_profile`: `initial_k=15, cap_c2=7, cap_c3_to_4=3, cap_c5_plus=2`, `c=1: ar=31.5ms, base=39.2ms, slope=0.28ms/tok`、`--no-dflash2-adaptive` で固定幅）、`kv_cache_dtype=auto` は実モデル品質検証に基づき `rotg4:k5v4` を既定選択、SWA 39 層は固定長リングバッファ `SwaRingKvPool` へ分離（`PagedKVPool` は Global 13 層のみ）、3-bit `head_screen`（単調 `ScaleNode`＋パディング語彙 `202112` 対応）・`paged_verify_d128`（`rows <= 8` `kv_heads` 共有・最大 128 分割・BF16/FP8/RotG4＋SWA 対応）既定 ON、推論制御ガードは **`StopToAnswer` 既定 ON**（Budget Guard 単独 `ratio=0.94, reserve=1024, repeat=0`、実効予約枠は `min(reserve, max(32, max_new_tokens / 4))`、ツール自由維持、`SHELF_MUSE_STOP_TO_ANSWER=0` / `--no-muse-stop-to-answer` で無効化可）・**`ROLLBACK` 既定 OFF**（`SHELF_MUSE_ROLLBACK=1` / `--muse-rollback` でオプトイン）・**`surgical_loop_mode` 既定 OFF**（オプトイン、難問数学向け）、SidecarV7 実証済み機能（**ネイティブ QSA v2** `sparse_prefill=ON / pin_recent=2048`・**外付け長期記憶: `TP=1`/`TP=2` 両対応 NoPE Global 13 層 長期 KV バンク `.sfkvbank` + 自動記録／L2 4 層 SwiGLU-LoRA／浅層 `SFMP0001`**・**オンライン／睡眠継続学習ツール群**）および **`TP=1`/`TP=2` 難問並列探索（`B=2` 非対称 `KV-Fork` ＋ `S0-2_mass` NoPE 結晶化 `@2400` ＋ `DFlash2` ギアチェンジ ＋ GPU-MCU 統合）** は `shelf-server` で既定 ON（`--no-sidecar-v7-*` / `--no-kv-bank` / `--no-kv-bank-auto-capture` / `--no-muse-kv-fork` で個別無効化可；同時実行中・KV バンクマウント中・ツール／画像／grammar／`DP > 1` 構成では通常 `generate` 経路へ自動フォールバック）、実験枠（神経修飾 `.sfsv6` / 分散 Loop-LoRA / `surgical_loop_mode` / Stage D1・D2）は既定 OFF | TP Graph: N/A（1 GPU）<br>単一 GPU Verify Graph: **常時 ON**（`default_verify_graph_cache=true`、Verify MK・単一要求長文 Verify `> 8192`・`BF16` 長文・`M > 32`・`FP8`・`SHELF_MUSE_GLIMMER_MCU=0` 時で使用） | **ON（連続バッチ GPU-MCU `M <= 32`＋128-CTA 永続 Verify MK 協調併用）**<br>GPU-MCU（`SHELF_MUSE_GLIMMER_MCU=1`、`M <= 32`・2 タイル WMMA 対応）: `RotG4`（`k5v4`/`k4v4`, `v_bits=4`）は AR Decode（`c=1..16`, 4-wave 独立 WMMA）・複数要求 DFlash2 Verify（`c >= 2, M <= 16`, 8-wave 行間 KV 共有 WMMA、動的 Split-K 最大 128 分割）・`M <= 32` Online Suffix Verify とも全コンテキスト長、`BF16` は複数要求短文 Verify `<= 512`・AR `<= 1024`（`FP8` は HIP Graph / Verify MK を維持）<br>128-CTA 永続 Verify MK（`verify_megakernel.hip`, `ROTG4`/`FP8`/`BF16`＋`SwaRingKvPool`、デバイス側 `has_tree_mask_dev` 対応）: 単一要求フル幅 Verify（`c=1, M=16, vis <= 8192`）および MCU 非適用 Verify（`ROTG4` `17 <= M <= 64`、`BF16` `vis > 512` または `M > 16`、`FP8` `2 <= M <= 64`、`MCU=0` 時）<br>単一要求長文 Verify（`c=1`, `vis > 8192`）と `M > 16` AR / 非 MCU 経路は grouped EXL3 DirectForward（`rows <= 64`）＋`paged_verify_d128` 128 分割 WMMA HIP Graph を自動選択；Decode / Verify は全長 100% ロスレス Full；Global 13 層 Quest 型 FP8 `(k_min, k_max)` Sparse Prefill `SHELF_MUSE_GLIMMER_SPARSE=0` 既定 OFF・`=1` オプトイン | 2026-12-25（`StopToAnswer` の `stop_min_answer_reserve` を `384 → 1024` へ更新、`shelf-server` で長期 KV バンク `.sfkvbank` + 自動記録および `TP=1`/`TP=2` 難問並列探索 `B=2` 非対称 `KV-Fork` + `S0-2_mass` + GPU-MCU 統合を既定 ON 化、`surgical_loop_mode` はオプトイン既定 OFF；`VerifyBudget=24`・外部 DFlash-2 主軸を維持） | `c >= 2` 実測ノット補正、Quest 型 FP8 Sparse Prefill の既定 ON 昇格評価、Loop-LoRA の簡潔コード出力蒸留による `surgical_loop_mode` 既定化再評価、In-Model DStreamer（Stage D2）のバッチ並列ドラフト＋凍結 4 層貫通蒸留による再評価 |
| **MuseGlimmer 1.5** (`muse_glimmer`) | **2 GPU** (`TP=2`) | なし（組み込み MTP 非対応） | DFlash2: **`24`**（`ROTG4` / `FP8` / `BF16` KV 時、`c >= 9` で自動 AR） | DFlash2 外部ドラフター（2.77B EXL3-INT8、`default_dflash2_drafts=15`・`dflash2_max_drafts=15`、5 層バックボーン TP=2 分割 `SHELF_DFLASH2_TP2_BACKBONE=1` 既定 ON・`tp4_oneshot_ar_bf16_kernel_wide` 2-rank P2P AllReduce・両ランク同期 HIP Graph・rank 1 `backbone_output` ゼロコピー再利用・vec4 動的畳み込み融合、rank 0 の 3-bit `head_screen` 再利用により追加 VRAM 0）、単一要求 Greedy（`--dflash2-tree-budget` 未指定）では 1-WGP 親条件付き適応 `M=16` ツリー（`SHELF_DFLASH2_ADAPTIVE_TREE=1` 既定 ON、デバイス直接トークン橋渡し＋`hipMemcpyPeerAsync`＋一次鎖優先レイアウト Gather スキップ）および `--ngram` 併用時の 31 トークン Online Suffix バイパス（`M <= 32`）を使用、Prefix Cache 併用時も GDN/QSA/PLE 非保有モデルは TP 境界スナップショット捕捉を許可し `K=15` フル維持、Adaptive-K 既定 ON（`--no-dflash2-adaptive` で固定幅、`TP=2` は 1-GPU 共通プロファイルを共有）、`kv_cache_dtype=auto` は `rotg4:k5v4`、各ランク `q_heads=16 / kv_heads=1 / inter=9984`・`lm_head` 語彙 2 分割（`202,240 = 2 × 101,120`、Global 13 層 `PagedKVPool`・SWA 39 層 `SwaRingKvPool` ともランクごとに 1 KV ヘッド） | **ON**（`SHELF_MUSE_GLIMMER_MCU=0` または `M > 32` / Prefill フォールバック時に `DirectForward::run_tp` を使用） | **ON（TP=2 協調 GPU-MCU `M <= 32` + フラグレス LL128 P2P AllReduce / 語彙分割 argmax 結合）**（`SHELF_MUSE_GLIMMER_MCU=1`・`tp_whole_program_dispatch` 経由で `c=1..16`・`M <= 32`（`M <= 16` は 1 タイル、`17 <= M <= 32` は 2 タイル WMMA）およびデバイス側 `has_tree_mask_dev` ゲートに対応。Post-RMSNorm 直前に行単位 LL128 P2P AllReduce、`lm_head` 出力に語彙 2 分割 LL128 P2P argmax 結合を融合し、`mlp_gu` は TP=2 時 `split=1`＋コンパクトストライド、5 GEMM カーネルは `M <= 16` で 16 waves/CU（91 VGPR）で実行。`presence_penalty` 等で尾部が未完了の場合は `run_muse_glimmer_direct_tail` へ自動フォールバック） | `feat/muse-glimmer-tp2-opt` / 2026-12-23（TP=2 `lm_head` 語彙 2 分割＋LL128 P2P argmax 結合・GPU-MCU `M <= 32` 2 タイル WMMA＋31-tok Online Suffix・1-WGP 親条件付き適応 `M=16` ツリー＋0-copy 橋渡し・DFlash-2 5 層バックボーン TP=2 分割既定 ON、`VerifyBudget=24` 再評価の結果維持） | `TP=2` 専用 Adaptive-K コストプロファイル分離（低受理ドメインの `slope` が 1-GPU より平坦なため）、`c >= 2` 連続バッチでの TP=2 実測チューニング、GPU-MCU 内自律適応ツリー展開 |
| **Hy-MT3-1.8B** (`hunyuan_v1_dense`) | **1 GPU** (`TP=1`) | なし（組み込み MTP 非対応） | DFlash2: `32`（BF16 / FP8 KV 時、`c >= 11` で自動 AR） | DFlash2 外部ドラフタ（FP8 主軸 / BF16 互換、`target_layer_ids=[4,12,20,28]`、`block_size=8`、`dflash2_max_drafts=15`）、`B = min(32, max_batch)`（`c <= 10` で DFlash2、`c >= 11` で無タップ自動 AR 退避＋再シードヒステリシス 16 ラウンド）、コスト認識 Geometric-MLE Adaptive-K 既定 ON（`hunyuan_dflash2_adaptive_profile`: `initial_k=7, c=2:7, c=3..4:5, c>=5:3`、`--no-dflash2-adaptive` で固定幅）、複数要求初回 prefill 一括化 | TP Graph: N/A（1 GPU）<br>単一 GPU Verify Graph: 既定 ON（`M <= 128` 永続 MK を内包）、Decode Graph 最大 `2048` 要求 | **ON**（BF16 / FP8 KV 両対応）<br>AR `M=1` 無タップ: `hunyuan_persistent_decode_kernel`<br>Verify `M <= 128`（タップ書出し対応）および AR `M=2..64` 無タップ: `hunyuan_persistent_verify_kernel` | A-867 / 2026-12-22 | Hy-MT3-7B 向け `M <= 128` 永続 Verify MK 拡張・`verify_batch_row_budget` 再評価 |
| **Qwen3.5 Dense / Qwen3.8-27B** (`qwen35`) | **1 GPU** (`TP=1`) | `7`（`mtp_num_hidden_layers != 1` 既定） | MTP: `45`（ROTG4 / FP8 / BF16 KV かつ Megakernel ON 時、`c >= 23` で自動 AR）<br>MK OFF 時: `0` | DFlash2: `B = min(45, max_batch)`（ROTG4 / FP8 / BF16 KV とも `45` 行、`c <= 15` で投機継続、`c >= 16` で自動 AR 退避＋無タップ `skip_target_taps` 実行＋同時数低下時自動リシード復帰）、`verify_draft_cap = 7` | TP Graph: N/A（1 GPU）<br>単一 GPU Verify Graph: 既定 ON（`default_verify_graph_cache=true`）、Decode Graph 最大 `64` 要求 | **ON**（`SHELF_QWEN35_MEGAKERNEL=1`）<br>EXL3-INT8 / FP8 Block128 W8A8 WMMA / BF16 重み、ROTG4 / FP8 / BF16 KV とも 128-CTA 永続 MK（Decode `M=1` 全長対応、Batch Decode / Verify `2 <= M <= 64` は `max_visible_tokens < 2048` で適用、長文はスタンドアロン WMMA へ自動フォールバック） | A-921 / 2026-12-24（FP8 Block128 W8A8 WMMA Fused Decode/Verify MK 対応追加；A-889 基準） | 長文 2K〜16K 複数行 Verify 時の `kQwen35VerifyMkMaxVisible` 緩和／WMMA 融合および `TP=2` 向け永続 MK 拡張 |

### 単一要求の Shadow N-gram

| 設定 | 既定値 | 適用条件と見直しの目安 | 基準 SHA・日付 |
| --- | --- | --- | --- |
| [Shadow の提案上限](mtp.md) | 基本 K | Qwen4-35B-A3B の単一 GPU 自律 MTP。明示指定で拡幅できる。検証幅の変更前後で Greedy の出力が一致するか、部分受理後とバースト境界を含めて再評価する | `ad6adc97`（2026-12-17） |

### 自動予算の適用条件

- MTP はモデルの行数フックが 32 以上を返し、並列検証が有効な場合に適用する。TP は 2 の累乗とする。CPU MoE、値のトレースは対象外となる（Qwen4 系統は ROTG4 KV および Verify Megakernel 有効時 `64` 行、Qwen3.5 Dense 単一 GPU は ROTG4 / FP8 / BF16 KV かつ Megakernel 有効時 `45` 行）。Flash-Next の 64 行はスケジューラーの予算で、永続カーネルの行数上限とは独立している。
- DFlash2 はチェーン検証で Executor が返す行数上限とバッチ上限の最小値（Qwen4 ROTG4 Verify Megakernel 構成では最大 64 行）を自動予算として使う。複数ランクでは TP 実行フックとランク間の共有通信領域が必要となる。TP=4 ではモデルの対応宣言、全ランクの受信領域とフラグ、同期用の連番と中断通知が必要となる。既定でコスト認識 Geometric-MLE Adaptive-K が有効であり、並列度連動の上限 `K_max(c)`（`c=1`: 設定値、`c=2..4`: 最大 `3`、`c >= 5`: 最大 `2`）を適用する。行予算がある場合は、同じバッチで検証する各要求の `1 + K_i` の合計を予算内に収める。実効予算が 0 の場合は予算による自動 AR 移行を行わない。`--no-dflash2-adaptive` で固定幅へ切り替えられる。
- 正の `--spec-verify-budget` はバッチの上限まで優先する。DFlash2 のチェーン検証では、Executor が正の上限を返す場合、明示予算にもこの上限を適用する。自動 AR 移行には予算指定が 0 かつ `--spec-budget-policy auto` であることが必要となる。

### 事前充填の通信と MoE（固定既定値）

| 機能 | 固定既定 | 適用条件 | 最終調整 |
| --- | --- | --- | --- |
| Prefill 2-Shot `ti8` AllReduce | 有効（固定） | 全方向 P2P、BF16、65 行以上。4 ランクは対称な 2 ペア間で ti8 圧縮、2 ランクは非圧縮。[通信条件](multi-gpu.md) | `af4abb96`（2026-12-13） |
| Prefill Sequence Parallelism | 有効（固定・下限 1,024 行） | 2 ランク全方向 P2P の事前充填で、1,024 行以上のトークン独立領域（Hyper-Connection 混合・RMSNorm 等）を ReduceScatter + AllGather で 2 GPU に分割実行する。Decode・投機検証を含むバッチと非対応構成は対象外。[通信条件](multi-gpu.md) | `6449dc5e`（2026-12-21） |
| MoE `down_proj` + `combine` 融合 | 有効（固定） | [EXL3 grouped の出力領域再利用](quantization.md)と、4 ランクの 2-Shot および 2 ランクの `PairIntra` への MoE 入力融合。PairIntra では 65 行以上で、ローカルの部分和領域がエキスパート出力、共有出力、ゲート、選択重み、行番号と重ならない場合に融合する | `c6bd9f73` / 2026-12-13 |

### 確率的サンプリング

| 設定 | 既定値 | 適用条件と見直しの目安 | 最終調整 |
| --- | --- | --- | --- |
| [語彙を分割する Top-K](sampling.md#active-set-top-k-path) | 自動 | 全出力が確率的で同一の `1 <= top_k <= 64` を使い、作業領域に収まるときに 2 カーネルで処理する。語彙数や出力行数ごとの分割方法が変わったときに再評価する | `a299956f`（2026-12-16） |
| Mistral 5 の GPU Top-P / Min-P | 自動 | `top_k=0`、正の温度、`top_p<1`、マスクと存在ペナルティなしで GPU 上で候補集合を決定する。P2P 有効の TP=2 では全語彙をランク 0 へ集める。P2P 無効の TP=2、TP=4、Top-K や制約付き行では CPU で抽選する | `ff96c66c` ベース / 2026-12-20 |
| [投機サンプリングカップリング](sampling.md#投機サンプリングカップリング) | `auto`（常時適用） | 単一 GPU・非分割出力層の MTP-2 並列検証および Qwen4-35B-A3B の GPU-MCU 経路（`c=1` 自律ループ MTP・`c=2..16` バッチ MTP）で、バッチ内の全出力要求が同一の `1 <= top_k <= 64` を使う確率的同質バッチに限り、提案と検証で乱数を共有する。Greedy や `K=0`・`K>64`、異種 `K` や Greedy との混在バッチ、事前計算した提案、DFA / DRY 制約、他の提案方式や複数 GPU は既定で対象外とし、経路変更時に適用範囲を再評価する | `25938e73`（2026-12-17） |

### 補足: その他のモデル系統（Qwen3.5 Dense TP>=2 / その他 Qwen4 等）

- `default_mtp_drafts (K)`: `7`（`include/shelf/models/model_descriptor.h:68`）。Qwen4 系統で `mtp_num_hidden_layers != 1` の場合も `7`。
- `auto_verify_budget (B)`: `0`（`verify_batch_row_budget` フック未登録時。Qwen3.5 Dense 単一 GPU は上表のとおり `45` を登録済み）。
- `dflash2_max_drafts`: `0`（モデル側の上限なし）。

---

## 2. 実装上の参照元（Single Source of Truth）

各既定値は以下のソースファイルで定義されている。既定値を変更する際は該当箇所と本表を必ず同期すること。

- **Verify 行数予算 (`auto_verify_budget`)・自動 AR フォールバック（MTP `B < 2 * active_sessions`、DFlash2 `B < 3 * active_sessions`）・`SpecBudgetPolicy`**:
  - `src/shelf/components/spec/speculative_budget.cpp`（`default_mtp_auto_verify_budget`・`default_dflash2_auto_verify_budget`・`default_dfly2_auto_verify_budget`・`spec_auto_ar_fallback_triggered`）
  - `src/shelf/engine/serve.hip`（`auto_verify_budget`・`mtp_effective_verify_budget`）
  - `src/shelf/runtime/continuous_batcher.cpp`・`src/shelf/runtime/dflash2_spec_decoder.cpp`（DFlash2 予算適用・`pure_decode_mode` AR フォールバック・自動リシード復帰）
  - `src/shelf/models/hy4_flash/generate.hip`（DFly2 `Hy4GroupedPlan::max_rows = 192` 適用）
- **MTP の実行プロファイル**
  - `include/shelf/models/qwen4/model/mtp_verify.h`（`mtp_async_verify_profile`: `hidden=2560, layers=48, experts=512, topk=10` を `FlashNext`、他 Qwen4 を `Extended` へ分類）
- **モデル別 MTP / DFlash2 / DFly2 ドラフト長既定値**:
  - `src/shelf/models/model_descriptor.cpp`（`make_qwen4_capabilities`・`make_hunyuan_dense_capabilities`: `default_mtp_drafts`, `dflash2_max_drafts`）
  - `include/shelf/models/hy4_flash/residency.h`・`src/shelf/models/hy4_flash/residency.cpp`（`default_draft_tokens = 4`, `default_adaptive_ar_min = 0`）
- **HIP Graph 既定値**:
  - `src/shelf/runtime/executor.hip`（TP Segment Graph は常時有効、Verify は 64 行まで固定、`default_verify_graph_cache`）
  - `src/shelf/models/qwen4/exp/executor_definition.cpp`（`default_verify_graph_cache = (identity == "qwen3_5_qsa")`）・`src/shelf/models/muse_glimmer/model/executor_definition.cpp`（`default_verify_graph_cache = true`）
  - `src/shelf/models/hy4_flash/generate.hip`・`include/shelf/models/hy4_flash/graph.h`（`graph_topology` に基づき target / draft とも常時有効）
- **Megakernel 既定値・対象行数上限**:
  - `src/shelf/models/qwen4/exp/executor_definition.cpp`・`src/shelf/models/qwen4/moe/executor_definition.cpp`（`verify_batch_row_budget`・`verify_draft_cap`・`max_decode_graph_requests`）
  - `src/shelf/models/qwen4/model/megakernel_dispatch.hip`（`qwen4_35b_verify_batch_row_budget`・`qwen4_35b_megakernel_eligible`・`kQwen4_35bVerifyMaxM = 64`）
  - `src/shelf/models/qwen4/exp/megakernel_dispatch.hip`（`qwen4_flashnext_verify_batch_row_budget`・`qwen4_flashnext_megakernel_eligible`・`kQwen4FlashNextVerifyMaxM = 16`）
  - `src/shelf/models/hunyuan_dense/model/decode_dispatch.hip`・`src/shelf/models/hunyuan_dense/model/direct_forward.hip`・`src/shelf/models/hunyuan_dense/model/executor_definition.cpp`（`hunyuan_verify_batch_row_budget = 32`・`kHunyuanVerifyMkMaxRows = 128`・`kHunyuanDecodeMkMaxRows = 64`・`hunyuan_dflash2_adaptive_profile`・`require_zero_target_taps = false`・`max_decode_graph_requests = 2048`）
  - `src/shelf/models/qwen35/model/megakernel_dispatch.hip`・`src/shelf/models/qwen35/model/direct_forward.hip`・`src/shelf/models/qwen35/model/executor_definition.cpp`・`src/shelf/models/qwen35/kernels/{megakernel.hip,verify_megakernel.hip}`（`qwen35_dense_verify_batch_row_budget = 45`・`kGdnDenseVerifyMaxM = 64`・`kQwen35VerifyMkMaxVisible = 2048`・`SHELF_QWEN35_MEGAKERNEL`）
  - `src/shelf/models/muse_glimmer/model/{direct_forward.hip,executor_definition.cpp,mcu_decode.hip,verify_mk_dispatch.hip}`・`src/shelf/models/muse_glimmer/kernels/{mcu_workers.hip,verify_megakernel.hip}`・`include/shelf/models/muse_glimmer/kernels/{exl3_sdot4_device.h,mcu_abi.h}`・`include/shelf/components/sampling/muse_reasoning_guard.h`・`src/shelf/components/sampling/muse_reasoning_guard.cpp`・`include/shelf/runtime/dflash2/dflash2_adaptive_batch.h`・`src/shelf/kernels/dflash2/{candidate_selector.hip,grouped_dynamic_conv.hip}`・`src/shelf/kernels/fused/tp_combine.hip`・`src/shelf/runtime/dflash2/{dflash2_spec_decoder.cpp,executor.hip,proposal_shard.cpp,tp_proposal.hip}`（`muse_glimmer_tp_whole_program_dispatch`・`muse_glimmer_mcu_resident_eligible`・`muse_glimmer_verify_batch_row_budget = 24`・`kMuseMcuMaxRows = 32`・`kMuseGlimmerMaxVerifyRows = 64`・`kMuseGlimmerSingleReqMaxContextForVerifyMk = 8192`・`muse_glimmer_dflash2_adaptive_profile`・`dflash2_can_capture_boundary`・`MuseReasoningGuardConfig`・`SHELF_MUSE_GLIMMER_MCU`・`SHELF_DFLASH2_ADAPTIVE_TREE`・`SHELF_DFLASH2_TP2_BACKBONE`・`SHELF_MUSE_STOP_TO_ANSWER`・`SHELF_MUSE_ROLLBACK`）
- **2 カーネル・64-CU 並列分割 Top-K および投機サンプリングカップリング**:
  - `include/shelf/kernels/optimized/sampling_limits.h`（`kStochasticPartitionedTopKMaxK = 64`・`kSamplingPreFilterGumbelFlag`）
  - `src/shelf/kernels/optimized/stochastic_sampling.hip`・`src/shelf/inference/execution/sampling_dispatch.hip`（2 カーネル並列分割 Top-K＋サンプリングディスパッチ）
  - `include/shelf/components/spec/spec_sampling_coupling.h`・`src/shelf/components/spec/spec_sampling_coupling.cpp`（`SpecSamplingCouplingMode::Auto` 既定・`parse_spec_sampling_coupling_mode`・`spec_coupling_active_for_request`・`target_row_needs_pre_filter_gumbel`）
  - `src/shelf/runtime/executor.hip`・`src/shelf/runtime/mtp/mtp_drafter.cpp`・`src/shelf/runtime/dflash2_spec_decoder.cpp`・`src/shelf/models/hy4_flash/generate.hip`・`src/shelf/models/qwen4/model/mcu_mtp_verify.hip`・`src/shelf/models/qwen4/model/mcu_batch_mtp.hip`・`include/shelf/components/gpu_mcu/sampling/in_wgp_sampling_engine.h`（系統別適用・GPU-MCU 連携および行単位フラグ設定）

---

## 3. 環境変数オーバーライド優先順位の要点

- **MTP の行予算と Dyn-K**。正の `--spec-verify-budget` が自動予算より優先される。実効予算が 0 なら同時要求数で K を減らさない。単一要求の GPU-MCU では [Dyn-K](../user/env_vars.md) が候補の得点差に応じて検証を早める。
- **TP Segment Graph Verify**:
  - 常時有効で、Verify は `64` 行まで ON。
- **Hy4-Flash DFly2**:
  - `--spec-verify-budget` または `--spec-budget-policy`（`auto` 以外）を明示指定した場合、`adaptive_ar_min` は `0` として扱われ予算制御が優先される。

---

## 4. Prefix Cache / KV-Tier・マルチターンベンチ既定値

| 項目 | 既定値 | 参照元 | 備考 |
| :--- | :--- | :--- | :--- |
| `--prefix-cache-save-interval` | 4,096 トークン（`0` で定期保存を停止） | [保存と保持の条件](prefix_cache.md)・`0bb08b7e`（2026-12-13） | 長文でのホスト使用量、保存時のコピー量、分岐後に再計算するトークン数を併せて見直す |
| `shelf-bench multi-turn --mtp` | **OFF**（`--mtp` / `--mtp-drafts N` 指定時のみ ON、`N` 省略時はモデルの `default_mtp_drafts`） | `src/apps/bench/kv_tier_common.h`・`src/apps/bench/multi_turn.hip` | 既存 AR ベンチ CLI 互換を維持。MTP ドラフト長（Qwen4-35B-A3B `K=2`）・`auto_verify_budget`（`B=64`）は第 1 節の正本値から変更なし |
| `ColdPageCodec` バッチ上限（`PrefixCache` 経由） | `256` ページ／回（2 スロット非同期ステージング） | `src/shelf/runtime/prefix_cache.cpp`・`src/shelf/inference/state/cold_page_codec.hip` | `kv-tier` L2/L3 オフロード・復元での GPU パック／アンパックと D2H/H2D を二重バッファ化 |
| `KvTierAdapter` pinned 転送バッファ | 2 スロット × 最大 `32 MiB`（遅延確保・復元間再利用、`shutdown()` で解放） | `src/shelf/runtime/kv_tier_adapter.cpp` | 復元ごとのページング可能一時バッファ確保と二重 `lookup_prefix` を排除 |
| MTP Prefix Cache 併用時 `MtpSnapshotCache` 上限 | 最大 256 件かつ保存データ合計 1 GiB | `src/shelf/engine/serve.hip`・`src/shelf/runtime/mtp/mtp_drafter.cpp` | KV リング、隠れ状態、トークン列の合計で判定する。件数か容量が上限を超えると、最後の参照が古いものから削除する |
| RotG4 L2 ホスト KV 併用時の Prefix Cache 定期保存 | 通常の `prefix_cache_->save_interval()` に従う | `src/shelf/runtime/continuous_batcher.cpp`・`src/shelf/inference/prefix/prefix_kv_cache.cpp` | ホストへの退避時にキャッシュ索引を更新する。階層 KV の有無で保存間隔を変えない |
| RotG4 L2 ホスト KV メモリ余裕ガード | `MemAvailable` に対し `max(4 GiB, 10%)` を確保（`SHELF_KV_HOST_ALLOW_OVERCOMMIT=1` で解除可） | `src/shelf/runtime/memory_plan.cpp`・`src/shelf/runtime/tp/tensor_parallel.cpp` | TP 全ランクの合計を検査する。空き容量が不明な場合も確保を拒否する |

---

## 5. サーバーと計算プロセスの既定値

以下は標準入出力で通信する実行経路に適用する。位置引数で単発生成する `inkling2` は対象外で、`pong` を返さない。Qwen の内蔵 MTP の判定では、必須テンソルと量子化用の付随データがそろい、ヘッダーに記載された範囲がファイル内に収まることを確認する。

KV キャッシュ、MTP、最大系列長、並列構成の解決は **C++ `shelf-compute` を単一の正本（Single Source of Truth）** とし、`shelf-server` はユーザー明示の上書きのみを転送して `pong.capabilities` から解決結果を受け取る薄いパススルーとして動作する。最小引数起動（`--model-dir` のみ）で `shelf-compute`・`shelf-server` とも同一の推奨構成へ解決され、無損失 KV や AR 単独実行が必要な開発・検証・ベンチ比較では `--kv-cache-dtype bf16 --no-mtp`（`--no-mtp` は `--mtp-drafts 0` でも可）で確実に切り替えられる。ベンチマーク用 CLI の `shelf-bench` は従来どおり明示 AR / BF16 互換（`multi-turn` は `--mtp` オプトイン、`pp` / `tg` / `quality` は既定 `bf16`）を維持する。

| 項目 | 統一既定値（`shelf-compute` / `shelf-server`） | 解決ルールと開発者オプトアウト | 参照元 |
| :--- | :--- | :--- | :--- |
| `--kv-cache-dtype` | **`auto`** | `auto` は RotG4 対応かつ `head_dim=256` のモデル（`Qwen4` / `Qwen3.8-Flash-Next` / `Qwen3.8` / `Qwen3.5`）で `rotg4:k4v4`（`--kv-tier-dir` 併用時も同じ）、`Hy4-Flash` で `octave`、`Mistral 5` で `rotg4:k4v4:s16`（DSA 有効かつ `dsa.fp8_kv_cache=true`、`head_dim=256` の場合、それ以外は `bf16`）、非対応モデル（`PLaMo-3` / `Hy-MT3` 等）で `bf16` を選択。オプトアウト: `--kv-cache-dtype bf16` / `fp8` / `rotg4[:...]` を明示。解決値は `pong.capabilities.kv_cache_dtype` へ出力 | `src/apps/compute/compute_cli.cpp`・`src/shelf/models/mistral5/config.cpp`・`src/apps/compute/hy4_compute.cpp`・`src/shelf/models/model_descriptor.cpp` |
| `--mtp-kv-cache-dtype`（Mistral 5） | **`auto`** | MTP の DSA の `fp8_kv_cache` が有効な場合だけ FP8 を選び、無効な場合は BF16 core を維持する。主層の形式だけで選択しない。`fp8`、`bf16`、`rotg4[:k4v4\|k5v4][:s16]` で上書き可能。確保した形式は `pong.capabilities.mtp_kv_cache_dtype` で確認できる。 | `src/shelf/models/mistral5/config.cpp` |
| `--mtp` / `--no-mtp` / `--mtp-drafts` | **`auto`**（3 値: `Auto` / `ForceOn` / `ForceOff`） | `Auto` 時は競合投機（`--dflash2-model-dir` / `--dfly-dir` / `--ngram` 単独 / `--ngram-cache` / `--dump-logits`）および非対応構成（`qwen35` の Dense で TP が 2 以上）でなく、C++ の safetensors / マニフェスト検査で有効な内蔵 MTP 重みを確認できた場合に自動有効化（モデル既定提案数: 1 層 Qwen4 は 2・単一 GPU c=1 GPU-MCU は `K=4+Dyn-K`、その他 Qwen は 7、Mistral 5 は `min(depth, 3)`）。重みがない場合はエラーにせず AR へフォールバック。`ForceOn`（`--mtp` / `--mtp-drafts N > 0`）は重み欠落時に明確なエラーを返す。`ForceOff`（`--no-mtp` / `--mtp-drafts 0`）は内蔵重みがあっても MTP を無効化。解決値は `pong.capabilities`（`mtp_enabled` / `mtp_auto` / `mtp_drafts` / `spec_mode` 等）へ出力 | `src/apps/compute/compute_cli.cpp`・`src/apps/compute/mistral5_compute.cpp`・`src/apps/compute/stdio_server.hip`・`src/shelf/models/model_descriptor.cpp` |
| `--max-seq-len` | **`auto`** | `auto` は `min(モデルネイティブ上限, 131072)` を目標とし（`PLaMo-3` は `2048`、`Mistral 5` は最大 `4096`）、VRAM 逼迫時は利用可能 KV 容量に収まる範囲へ自動縮小（原則 1024 トークン単位。これ未満はページ単位または残りの範囲内）。明示 `--max-seq-len N` は常に最優先。解決値は `pong.capabilities.max_seq_len` を経由して `/v1/meta`・`/v1/models`・起動バナーへ反映 | `src/apps/compute/compute_cli.cpp`・`src/apps/compute/mistral5_compute.cpp`・`src/apps/compute/hy4_compute.cpp`・`src/shelf/runtime/memory_plan.cpp`・`src/shelf/engine/compute_session.hip` |
| マルチ GPU 並列構成 | `shelf-compute` が自動解決（`shelf-server` は `--resolve-parallel` へ問い合わせ） | 並列フラグがすべて未指定の場合のみ [モデル別の自動選択表](../user/multi-gpu.md#複数-gpu-での自動選択) を適用。サーバーは解決済みの非既定値を子に渡し、再選択を防ぐ。TP、DP のいずれかを明示すると既存の明示指定経路を使う | `src/shelf/models/model_descriptor.cpp`・`src/apps/compute/compute_cli.cpp`・`src/apps/compute/hy4_compute.cpp`・`src/apps/server/shelf_server.py` |


HTTP リクエストのサンプリング設定は `shelf-server` が補う。`presence_penalty` の省略時と `null` 時は Qwen4・Qwen3.8-Flash-Next で `1.5`、その他のモデルで `0.0` を使う。明示した `0.0` は常に優先する。思考終了後の自動切り替えは [サンプリング仕様](sampling.md#presence_penalty) に従う。`shelf-compute` 単体と `shelf-bench` の既定は `0.0` のままとする。

統一既定解決器（C++ Single Source of Truth）の基準は 2026-12-18（旧最小起動基準 `453f2ea4`・複数 GPU 自動選択基準 `4191e695` を統合）。モデルの重み構成や並列ローダーの対応範囲が変わった場合は自動選択の条件を見直す。MTP の判定は C++ のモデルプローブ（`src/shelf/models/model_descriptor.cpp`）が索引に記載されたシャード、または単一の `model.safetensors` のヘッダーを参照し、量子化マニフェストがある場合は論理名と物理テンソルを照合する。

通常の KV プールでは予約ページと末尾 1 トークンの余裕を確保する。自動設定の TP は各ランクが確保できるページ数の最小値にそろえる。DP はレプリカごとの確定値の最小値を公開する。RotG4 のホスト退避時は VRAM 枠とホスト容量を別々に検査する。PLaMo 3 ではモデルの窓幅と位置上限を考慮し、最大 2048 の固定枠を確保する。
