# HunYuanDenseV1 (`hunyuan_v1_dense`)

Tencent **Hy-MT3-1.8B / Hy-MT3-7B**（`model_type: "hunyuan_v1_dense"`、`architectures: ["HunYuanDenseV1ForCausalLM"]`）の BF16 および EXL3-INT8（mul24、body 4 bpw・`lm_head` 6 bpw）推論 contract。現在は単一 GPU（TP=1、speculative decode 非対応）の `shelf-compute` / `shelf-bench` / `shelf-server` で動作する。

## 対応形状と config gate

`src/shelf/models/hunyuan_dense/model/config.cpp` は `config.json` を検査し、未実装機能を tensor 読み込み前に `Status::unsupported` で拒否する。

| モデル | layers | hidden | intermediate | q_heads | kv_heads | head_dim | vocab_size | EXL3 `lm_head` 出力 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hy-MT3-1.8B | 32 | 2048 | 6144 | 16 | 4 | 128 | 120818 | 120832 |
| Hy-MT3-7B | 32 | 4096 | 14336 | 32 | 8 | 128 | 128167 | 128256 |

- `model_type == "hunyuan_v1_dense"` かつ（指定がある場合は）`architectures` に `"HunYuanDenseV1ForCausalLM"` を含むことを必須とする
- `use_cla == true`、`attention_bias == true`、`bias == true`、`mlp_bias == true`、`add_classification_head == true`、`use_qk_norm == false`、`use_rotary_pos_emb == false`、`hidden_act != "silu"`、`norm_type != "rms"` は拒否する
- `--rope-factor` の明示上書きは拒否し（`auto` のみ受理）、`max_seq_len` は `max_position_embeddings`（262144）以下に制限する
- 停止 token は `generation_config.json` の `eos_token_id`（スカラーまたは配列: 1.8B は `120020`、7B は `[127960, 127967]`）を優先し、無い場合は `config.json` の `eos_token_id` にフォールバックする

## アーキテクチャ差分と lowering 契約

1. **Post-RoPE QK RMSNorm**
   - `self_attn.q_proj` / `self_attn.k_proj` 出力に対して先に `RoPENode`（`bf16_intermediates = true`）を適用し、その後に `self_attn.query_layernorm` / `self_attn.key_layernorm`（`group_size = 128`, `OFFSET_BF16_SMALL_GROUP`）を適用する。
   - すべての RMSNorm（`input_layernorm` / `post_attention_layernorm` / `query_layernorm` / `key_layernorm` / `model.norm`）は `+1` オフセット無しの標準 RMSNorm であり、`weight_offset = 0.0f` を設定して正規化後の BF16 中間丸めと重み乗算を公式 `HunYuanDenseV1RMSNorm` に一致させる。
2. **NTK-Alpha 静的 RoPE**
   - `rope_scaling.type == "dynamic"` かつ正の `alpha`（`1000.0`）が指定されている場合、`EffectiveRopeProfile::Type::NtkAlpha` として解決する。
   - Executor 初期化時に $\theta_{\text{eff}} = \theta \cdot \alpha^{d / (d - 2)}$（$d = \text{head\_dim}$）を計算し、float32 周波数テーブル（`float32_frequencies = true`）を生成する。
   - `dynamic` で `alpha` が無い設定や他の未対応 `rope_scaling.type` は `Status::unsupported` で拒否する。
3. **128 境界パディング済み EXL3 `lm_head` と `tie_word_embeddings`**
   - 原本 BF16 チェックポイントは `tie_word_embeddings: true` で `lm_head.weight` を持たず、`model.embed_tokens.weight`（または事前量子化 `.int8_w32` + `.int8_w32_scales`）を共有する。
   - EXL3-INT8 チェックポイントは `config.json` に `tie_word_embeddings: true` を残したまま独立した 6 bpw の `lm_head.{trellis,suh,svh,mul1}` を持ち、EXL3 制約のため出力次元が 128 の倍数へパディングされている。
   - Loader は `lm_head.trellis`・`lm_head.int8_w32`・`lm_head.weight` が存在する場合は独立した重みとして優先ロードし（無い場合のみ `tie_word_embeddings` に従い `model.embed_tokens` を共有し、既に `Int8W32` なら再量子化なしで直接共有する）、行数が `vocab_size` または `[vocab_size, vocab_size + 128)` の 128 倍数であることを検証する。
   - Graph lowering は `LinearNode` 出力幅を `w.lm_head.rows`（パディング済み次元）で確保しつつ、`SamplingNode` の有効語彙幅に `c.vocab_size` を渡す。`Executor::logits` の行ストライドは `program.cpp` と同じ 16 バイト境界に揃え、`ComputeSession::copy_logits` および `shelf-bench quality` は先頭 `vocab_size` 列だけをホストへコピーする。これにより argmax / stochastic sampling / KLD 評価でパディング領域 `[vocab_size, padded_vocab)` は一切参照されない。
4. **EXL3-INT8 実行と高並列バッチ最適化パス**
   - Layer 線形重み（`q_proj` / `k_proj` / `v_proj` / `o_proj` / `gate_proj` / `up_proj` / `down_proj`）は EXL3-INT8 mul24 経路と融合 `RMS_NORM`（`OFFSET_BF16`, `weight_offset = 0.0f` 対応）・融合 `SWIGLU` + EXL3 入力回転（`rows >= 64`）・HIP Graph（`max_graph_batch = 2048`）を使用する（`plamo_exl3_linear` は無効）。
   - Hy-MT3 の単一 GPU 実行では、既定で 64 行以上を対象に `rb32_gemmd` を選択する。行数と作業領域に収まる 128 列ブロック数に応じて `PTA=1/2/4`（32/64/128 行）を選び、必要なら列方向に分割する。対応する 4・6 bit の F32 出力は `OutF32=true` で直接書き出す。1.8B の 6 bit `lm_head` では、出力数と入力行数が一致する decode で gather・標準 RMSNorm・入力回転を融合できる。
   - `rows >= 2` の prefill / バッチ decode では `hymt_qk_rope_norm_kv_append_kernel` により Q/K の BF16 RoPE・128 次元 Post-RoPE QK-Norm・BF16/FP8 KV-Append を融合する。FP8 KV では標準の 128 要素 RMSNorm と同じ順序で二乗和を計算する（メモリプランナの workspace エイリアス検知時は安全に KV→Q の 2 段または標準経路へフォールバック）。
   - 16 トークンのページを用いる `head_dim=128` の GQA 4:1 では、4 個の Q ヘッドが LDS 上の K/V を共有する。マスク・木構造・スライディングウィンドウのない 4 行以上かつ `rows × kv_heads >= 128` の BF16 / FP8 decode が対象（FP8 は 2 バッファ LDS プリフェッチと `cvt_pk_f32_fp8` 復号・2 トークン対オンライン softmax を用いる）。これに満たない場合は Q ヘッドごとに CTA を割り当てる（FP8 `head_dim=128` はベクトル化 `cvt_pk_f32_fp8` 専用経路を使用）。
   - `head_dim=128` の FP8 KV-Append は 1-wave レジスタ完結・`cvt_pk_fp8_f32` 量子化経路（`impl_d128`）を使い、128 行以上の FP8 prefill は BF16 WMMA 上で K/V を `cvt_pk_f32_fp8` で厳密復号するタイル化経路を選択する。
   - GDN 状態を持たないため `make_gdn_state_layout` は `declared_model_type == "hunyuan_v1_dense"` に対して空レイアウトを返す。
5. **B=1 decode 永続協調 Megakernel および層内融合**
   - Hy-MT3-1.8B（`hidden=2048, intermediate=6144`）および Hy-MT3-7B（`hidden=4096, intermediate=14336`）の EXL3-INT8（body 4 bit）・BF16 または FP8 E4M3 KV・単一要求 1 行 decode（`actual_rows == 1`、`num_requests == 1`）では、`src/shelf/models/hunyuan_dense/model/decode_dispatch.hip`（`try_hunyuan_megakernel`）が全 32 層を 1 回の協調カーネル起動へ統合する **`hunyuan_persistent_decode_kernel`**（`src/shelf/models/hunyuan_dense/kernels/decode.hip`、RDNA4、最大 128 CTA、`WG=256`）を既定有効で実行する。
   - 4 bit EXL3 M=1 行列ベクトル積は `gemv_exl3_4bit_m1` により、RDNA4 `v_dot4_i32_iu8`（`__builtin_amdgcn_sudot4`）＋ `fast_pack4_b3_signed`（`0x80C0` バイアス融合）＋ 4 ワード 2 段ソフトウェアパイプライン＋ `address_space(1)` `global_load_b32` を使う。グリッド同期バリアは `arrival`/`epoch` を別 128 B キャッシュラインへ分離し、relaxed スピン＋デバイススコープ release/acquire フェンスで同期する。Attention は短文（`pos < 32`）を単一パス、長文（`pos >= 32`）を split-K（1.8B は 128 CTA で 8 分割、それ以外で 6 分割、7B は 4 分割）で処理する。
   - 協調起動、wave32、ワークグループ上限とカーネルごとの常駐可能数を確認し、128・96・64・48・32 CTA の順に選ぶ。96 CTA 以上には 32 WGP 以上を要求する。条件を満たさない場合や `SHELF_HUNYUAN_DENSE_PERSISTENT=0` の場合は BF16 KV で層内融合、FP8 KV で標準経路に戻る。
   - HIP Graph に同期カウンタの初期化も記録し、position と sequence slot はリプレイごとにデバイスから読む。要求ごとの `max_seq_len` は実行前の `validate_scheduled_batch` で検査する。カーネルはページ表の範囲と物理ページ番号を検査し、異常時はエラーフラグを立てる。
   - prefill、複数行、BF16 重み、値トレースやデバッグ指定時は標準経路（およびバッチ QK 融合）を使う。`SHELF_HUNYUAN_DENSE_MEGAKERNEL=0` で B=1 融合全体を無効化でき、`SHELF_HUNYUAN_DENSE_PERSISTENT=0`・`SHELF_HUNYUAN_DENSE_QK_FUSION=0`・`SHELF_HUNYUAN_DENSE_HIP_GRAPH=0` で個別に制御できる。

## executor 定義

`shelf::hunyuan_dense::build_model_definition` が lowering、`resolve_rope_profile` の
NTK-Alpha profile、KV geometry、stop token、decode 融合ポリシーを解決する。コンパイルは共通
`shelf::runtime::plan_executor(ModelDefinition&&, max_sequences)` が行う。

## サーバー統合

`src/apps/server/shelf_server.py` は `model_type == "hunyuan_v1_dense"` を非 reasoning 翻訳モデルとして扱い、起動時の reasoning template 検査をスキップして `supports_reasoning=False` で `ChatService` を初期化する。これにより `/v1/chat/completions`（通常応答および SSE ストリーミング）の出力が `reasoning_content` へ誤分離されず `content` として返される。
