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
   - `rows >= 64`（`SHELF_EXL3_RB32_MIN_ROWS`、既定 `64`）では `exl3_mul24_prefill_8a8_rb32_gemmd`（`64..128` 行は `PTA=1` / `kPBM=32`、それ以上は `PTA=2` / `kPBM=64`）を使用し、6 bit F32 `lm_head` も `OutF32=true` により 32 行チャンク分割・別段 `rotate_out` 無しの 1 パス投影を実行する。
   - `rows >= 2` の prefill / バッチ decode では `hymt_qk_rope_norm_kv_append_kernel` により Q/K の BF16 RoPE・128 次元 Post-RoPE QK-Norm・BF16/FP8 KV-Append を融合する（メモリプランナの workspace エイリアス検知時は安全に KV→Q の 2 段または標準経路へフォールバック）。
   - PagedAttention では `head_dim = 128` かつ GQA 4:1（`q_heads = 4 * kv_heads`）の BF16 KV / FP8 E4M3 KV decode に専用協調カーネル（`attention_paged_bf16_gqa4_d128_kernel` / `attention_paged_fp8_gqa4_d128_kernel`）を使用し、4 つの Q head が 1 回の K/V ページ読込を LDS で共有して KV 帯域を 1/4 に削減する。
   - GDN 状態を持たないため `make_gdn_state_layout` は `declared_model_type == "hunyuan_v1_dense"` に対して空レイアウトを返す。
5. **B=1 decode 永続協調 Megakernel および層内融合**
   - Hy-MT3-1.8B（`hidden=2048, intermediate=6144`）および Hy-MT3-7B（`hidden=4096, intermediate=14336`）の EXL3-INT8（body 4 bit）・BF16 または FP8 E4M3 KV・単一要求 1 行 decode（`actual_rows == 1`、`num_requests == 1`）では、`src/shelf/models/hunyuan_dense/model/decode_dispatch.hip`（`try_hunyuan_decode`）が全 32 層を 1 回の協調カーネル起動へ統合する **`hunyuan_persistent_decode_kernel`**（`src/shelf/kernels/fused/hunyuan_dense/decode.hip`、RDNA4 128 CTA・`WG=256`・`occ=8.0`・0 スピル・0 Waterfall）を既定有効で実行する。
   - 4 bit EXL3 M=1 行列ベクトル積は `gemv_exl3_4bit_m1` により、16 行 WMMA ではなく RDNA4 `v_dot4_i32_iu8`（`__builtin_amdgcn_sudot4`）＋ `fast_pack4_b3_signed`（`0x80C0` バイアス融合）＋ 4 ワード 2 段ソフトウェアパイプライン＋ `address_space(1)` `global_load_b32` へ置き換え、高 VGPR 消費と WMMA パイプライン遅延を排除している。グリッド同期バリアは `arrival`/`epoch` を別 128 B キャッシュラインへ分離し、relaxed スピン＋デバイススコープ release/acquire フェンスで同期する。Attention は短文（`pos < 32`）を単一パス、長文（`pos >= 32`）を中間バリア無し split-K（`long_split_k = 8`）で処理する。
   - 協調グリッドが確保できない環境や `SHELF_HUNYUAN_DENSE_PERSISTENT=0` 指定時（BF16 KV）は、従来の層内 10 起動融合（`hymt_norm_rotate` / `sdot4` 版 `hymt_gemm` / `hymt_attention` / `hymt_residual` / `hymt_swiglu`）へフォールバックする。
   - position と sequence slot は実行時にデバイスから読むため HIP Graph と併用でき、追加の GPU アロケーションは行わず executor の既存 scratch / EXL3 ワークスペースを再利用する。final gather・final norm・6 bit `lm_head`・sampling は標準経路を使う。
   - prefill、複数行、BF16 重み、値トレースやデバッグ指定時は標準経路（およびバッチ QK 融合）を使う。`SHELF_HUNYUAN_DENSE_MEGAKERNEL=0` で B=1 融合全体を無効化でき、`SHELF_HUNYUAN_DENSE_PERSISTENT=0`・`SHELF_HUNYUAN_DENSE_QK_FUSION=0`・`SHELF_HUNYUAN_DENSE_HIP_GRAPH=0` で個別に制御できる。

## executor 定義

`shelf::hunyuan_dense::build_model_definition` が lowering、`resolve_rope_profile` の
NTK-Alpha profile、KV geometry、stop token、decode 融合ポリシーを解決する。コンパイルは共通
`shelf::runtime::plan_executor(ModelDefinition&&, max_sequences)` が行う。

## サーバー統合

`src/apps/server/shelf_server.py` は `model_type == "hunyuan_v1_dense"` を非 reasoning 翻訳モデルとして扱い、起動時の reasoning template 検査をスキップして `supports_reasoning=False` で `ChatService` を初期化する。これにより `/v1/chat/completions`（通常応答および SSE ストリーミング）の出力が `reasoning_content` へ誤分離されず `content` として返される。
