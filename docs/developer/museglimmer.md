# MuseGlimmer ランタイム・サーバー contract

## C++ / HIP コアモデル (`muse_glimmer`)

独立モデルファミリー `muse_glimmer`（`include/shelf/models/muse_glimmer/`・`src/shelf/models/muse_glimmer/`）として `model_descriptor` / `model_weights_factory` / `model_policy` へ統合する。対象は単一 GPU 実行であり、マルチ GPU TP（`--tensor-parallel > 1` または自動 TP 選択）および組み込み MTP は明示的に `unsupported` を返す。Vision Tower のテンソルはテキスト推論時のチェックポイント検証・ロードで安全にスキップする。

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
- KV キャッシュ形式: `BF16`・`FP8`・`rotg4`（`rotg4:k4v4` / `rotg4:k5v4`、`head_dim=128` 向け `RHT-128` 4 グループ×32 要素・72B/88B スロットに対応）。`qk_scale_factor=3.87` の実モデル品質検証により、`--kv-cache-dtype auto` の既定値は `rotg4:k5v4` を選択する。デコードは `v_decode_d128_q16`（BF16 / ハードウェア FP8 復号 4-wave 独立 WMMA split-K 最大 128 分割・`rows * q_heads` 並列リダクション）・`RotG4Split`（`rotg4_split_wmma_128` 4-wave 独立バリアレス WMMA・Wave32 レジスタ LUT・最大 128 分割・`rotg4_reduce_128` 並列 WHT-128・SWA 実効長上限付き）、プリフィルは `attention_paged_prefill_d128_fast`（BF16/FP8/RotG4 2 ページ WMMA・SWA タイルスキップ）、DFlash2 検証は `paged_verify_d128`（`q=32, kv=2, head_dim=128`・`rows <= 8` 時の `kv_heads` 単位共有 1 回読込・最大 128 分割・Wave32 レジスタ LUT・BF16/FP8/RotG4・SWA 対応）を使用する。
- 実行最適化: GPU-MCU は非対象とし、通常 HIP Graph（Decode の SWA＋Global ハイブリッド構成キャッシュ鍵対応に加え、GDN 非搭載 `num_gdn_states == 0` ターゲットの DFlash2 単独 Verify `2 <= N <= 16` も `default_verify_graph_cache` で HIP Graph 化）・4-way EXL3 グループ化投影（`q+k+v+attn_gate`）・`RESIDUAL_ADD + RMS_NORM + EXL3` 融合・weightless QK-Norm＋RoPE 融合・`Exl3AttnProducer`（`6656×4096`）・`Exl3SwigluProducer`（`19968×6656`）・最終ギャザー融合（`H=6656, V=202112`）を使用する。
- DFlash2 外部ドラフター（`--dflash2-model-dir`）: 既存の `src/shelf/runtime/dflash2/`・`src/shelf/kernels/dflash2/` を共用し、GDN 状態を持たないターゲット（`num_gdn_states == 0`）で安全に動作する。`target_layer_ids=[1, 13, 25, 37, 49]`（`tap_shift=0`）と Target の `embed_tokens`・`lm_head`（3-bit `head_screen` 共有対応）を共有し、ドラフター側 `lm_head` の `output_multiplier` / `final_logit_softcapping` はドラフター自身の `config.json`（未指定時は `1.0` / `0.0`）のみを適用する（`Muse-Glimmer-1.5-30B-assistant` の `norm.weight` RMS=0.509 は既にターゲット倍率相当を織り込み済み）。DFlash2 側の `attention_conv`/`mlp_conv` `kernel_projection` および EXL3-INT8 グループ化投影（QKV 3-way・Gate/Up 2-way・SwiGLU 融合 Down）にも対応する。
- 検証: CPU 契約（`test_muse_glimmer_config`・`test_muse_glimmer_direct_contract`）および合成チェックポイントによる PyTorch 参照 GPU パリティ（`test_muse_glimmer_parity_gpu`：BF16 / EXL3-INT8・SWA 境界・KV 3 形式・DFlash2 chain/tree・`--serve-stdio` リーク 0）で保護する。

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
