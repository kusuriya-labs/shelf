# MuseGlimmer サーバー contract

## モデル検知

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

## 検証

`tests/server/test_muse_glimmer_server.py` は実テンプレート、4 段階の effort、チャネル、ATEM、任意境界のストリーミング、ToolChoice、tool result、HTTP を CPU で検証する。C++ / HIP は変更しない。
