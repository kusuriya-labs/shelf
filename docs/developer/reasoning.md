# Reasoning（Thinking）contract

Shelf Server の Chat Completions は、Qwen3.8 系 chat template の thinking を
既定で有効にし、思考と回答を別の field で返す。この文書が reasoning の current contract の
正本である。API 例は [../user/server.md](../user/server.md) に置く。MuseGlimmer のチャネル固有 contract は [museglimmer.md](museglimmer.md) を参照する。

```text
HTTP request
  -> ChatRequest (reasoning options)
  -> openai_messages_to_hf()
  -> codec.prompt_ids()            chat template へ enable_thinking / reasoning_effort / preserve_thinking
  -> 推論予算と thinking 予算の解決  (既定は無制限。明示予算指定時のみ answer reserve と soft_close を解決)
  -> Compute.generate / generate_stream   (max_new_tokens / reasoning_budget_tokens / reasoning_close_token / reasoning_soft_close_tokens)
  -> GenerationRegionParser        REASONING / ANSWER の分割（request ごとに 1 個）
  -> codec.parse_answer()          ANSWER のみを tool parser へ
  -> OpenAI wire serializer
```

## 入力

| 入力 | 既定 | 意味 |
| --- | --- | --- |
| `reasoning_budget_tokens` | 省略（サーバー既定 `0` = 無制限） | thinking に許す最大トークン数（`0` で強制終了なし、省略時はサーバー設定に従う。`4096` 未満の短い予算は非推奨）。Chat Completions / Responses 共通 |
| `answer_reserve_tokens` | 省略（サーバー既定 `2048`） | `reasoning_budget_tokens > 0` 時に回答用に独立確保するトークン枠。`max_new_tokens` に収まるようクランプし、思考後の回答打ち切りを防ぐ。Chat Completions / Responses 共通 |
| `reasoning_close_mode` | 省略（サーバー既定 `"soft"`） | thinking 予算到達時の終了方式（`"soft"` または `"hard"`）。Chat Completions / Responses 共通 |
| `reserve_answer_tokens` | 省略（非推奨・互換用） | 旧 Chat Completions 拡張。既定の暗黙 `budget / 4` 強制終了は廃止済み。個別の思考予算を省略した場合の動作は[サーバーの推論予算](../user/server.md#推論予算)を参照 |
| `reasoning_effort` | `"xhigh"` | 既定は `low` / `medium` / `xhigh`。template が `low` / `high` / `xhigh` を持つ場合（Qwen4 等）は `"high"` も受理し `"medium"` は `"high"` へ写像する |
| `chat_template_kwargs.enable_thinking` | `true` | `false` で thinking 無効（非 thinking 時は template に不要な `reasoning_effort` を渡さない） |
| `chat_template_kwargs.preserve_thinking` | `true` | 履歴の reasoning を chat template へ渡すか |

- `reasoning_budget_tokens` / `answer_reserve_tokens` は `0` 以上 `2^32 - 1` 以下の整数（`null` は省略と同じ）。型不正・負数・範囲外は HTTP 400。`reasoning_budget_tokens > 0` と `enable_thinking=false` の同時指定、および非 reasoning モデルや Hy4-flash での指定は HTTP 400。
- `reasoning_close_mode` は `"soft"` / `"hard"` のみ受理する（`null` は省略と同じ）。未対応値・型不正は HTTP 400（`param=reasoning_close_mode`、`code=unsupported_parameter`）。
- `reserve_answer_tokens` は真偽値（または `null`）を受け付ける。他の型を指定すると HTTP 400 を返す。
- `reasoning_effort` は原則受けた値をそのまま chat template へ渡す。ただし loaded chat template の probe で `"high"` を受理し `"medium"` を受理しない場合（Qwen4）に限り、API 上 `"medium"` を受け付けて template へは `"high"` として渡す。Qwen3.8 のように `"high"` を受理しない template では `"high"` は HTTP 400 とし、`xhigh` へ読み替えない。
- `reasoning_effort` の型不正、未対応値は HTTP 400（`param=reasoning_effort`、
  `code=unsupported_parameter`）。`null` は省略と同じである。
- `chat_template_kwargs` は allow-list である。`enable_thinking` / `preserve_thinking` 以外の
  key は HTTP 400（`param=chat_template_kwargs.<key>`、`code=unsupported_parameter`）。
  値が boolean でない場合も 400。
- `reasoning_effort` と `enable_thinking=false` の同時指定は矛盾として HTTP 400。
- `reasoning`（OpenAI の別 transport）は引き続き HTTP 400。

## Prompt

`codec.prompt_ids()` は `apply_chat_template()` に 3 つの引数を明示的に渡す。既定値は
実モデルの chat template の既定と一致するため、省略時と同じ Token 列になる。

- thinking 有効時、生成開始位置は assistant turn の `<think>` の内側である。開始 tag は
  Prompt 側にあり、生成列には現れない。
- thinking 無効時、Prompt 側で thinking block が閉じており、生成開始位置は回答側である。
- 生成可能長は `max_seq_len - len(prompt_ids)` で決まる（Prompt は実レンダリング Token 列）。
- prefix cache の key はこの Prompt Token 列である。`reasoning_effort` や履歴が違えば別の
  Prompt になり、同じ prefix として扱われない。
- `tools` は従来どおり chat template へ渡す。effort 指示は template が system 部へ書くので
  あり、server が独自の System Prompt を足すことはない。

### 起動時 probe

server は起動時に `codec.reasoning_capability()` で実ロード chat template を検査する。

- thinking 有効の Prompt が `<think>` を含み close tag を含まないこと
- thinking 無効の Prompt（`enable_thinking=False`、非 thinking 用 effort 指定を含む）が close tag を含むこと
- 候補 effort（`low` / `medium` / `high` / `xhigh`）のうち受理される effort の描画結果が 2 種類以上あり、同一でないこと

満たさない場合は、reasoning 設定を無視して起動するのではなく、理由を stderr へ出して
終了 code 2 で停止する。

## 生成の分割

境界は**生の Token ID** で判定する。`</think>` の Token 列は
`codec.reasoning_close_ids()` が tokenizer から取得する（実モデルでは単一の control token）。
tokenizer の encoding が decode で往復しない場合は、レンダリング済み Prompt 側の当該
Token 列を正本にする。

状態は `REASONING` と `ANSWER` の 2 つで、close tag を検出した時点で 1 回だけ遷移する。

- 境界 tag 自体はどちらの領域の文字列にも含めない。
- thinking 無効時は最初から `ANSWER` である。
- `ANSWER` の先頭空白は strip する。`REASONING` は生成された文字列のまま返す。
- 末尾が不完全な UTF-8 である間は出力を保留し、完結した時点で送る。
  バイト列に復元できる対応 tokenizer は領域ごとに UTF-8 のデコード状態を保持する。
  独自の decode 処理では、後続 Token による文頭の書き換えにも対応するため、領域が確定してから一括でデコードする。
- 複数 Token の close tag は部分一致を保留し、不一致または生成終了で保留分を推論本文に戻す。
- close tag に到達せず EOS / `length` で終わった場合、`reasoning_content` のみを返し、
  `content` は空文字列、`tool_calls` は空である。回答を捏造しない。
- streaming と非 streaming は同じ Parser を使う。最終的に
  `join(delta.reasoning_content) == message.reasoning_content`、
  `join(delta.content) == message.content` が成立する。

実装は `src/apps/common/shelf_chat/reasoning.py`（tokenizer 非依存の状態機械）と
`codec.new_region_parser()` / `codec.split_generation()` にある。

## thinking 予算とエンジン内 `soft_close`

既定では thinking の強制終了を行わず（`reasoning_budget_tokens = 0`）、`max_new_tokens`（または `--inference-budget-tokens`）の範囲内でモデル自身の自然な `</think>` に任せる。過思考ループの抑止には、短い思考予算による強制切断ではなく `presence_penalty`（Qwen4 系統の `shelf-server` 既定 `1.5`＋`</think>` 後 `post_thinking.presence_penalty = 0.0`）を第一選択とする。

明示的に思考上限を設ける場合は `reasoning_budget_tokens`（推奨 `>= 4096`、`1..4095` は精度劣化のため非推奨）と独立した `answer_reserve_tokens`（既定 `2048`）および `reasoning_close_mode`（既定 `"soft"`）を指定する。サーバー側の決定規則は [../user/server.md](../user/server.md) 「推論予算」を正本とし、ここには compute 側の contract を書く。

compute の `generate` は次の field を受理する。

| field | 型 | 意味 |
| --- | --- | --- |
| `reasoning_budget_tokens` | uint32（`0 <= v <= UINT32_MAX`） | thinking に許す最大 Token 数。`0` は予算なし（ゼロオーバーヘッド既定経路） |
| `reasoning_close_token` | int32（`-1` または `0 <= id < vocab_size`） | thinking を閉じる単一 Token ID。`reasoning_budget_tokens > 0` と同時に必須 |
| `reasoning_soft_close_tokens` | int32 配列（長さ `1..64`、省略・`null` 可） | `soft_close` 時に予算到達位置から逐次注入するまとめフレーズ＋`reasoning_close_token` の Token ID 列。末尾要素は必ず `reasoning_close_token` と一致し、末尾より前に `reasoning_close_token` を含んではならず、`reasoning_open_token` を含んではならない。`reasoning_budget_tokens > 0` が必須 |

型・範囲不正、`reasoning_budget_tokens > max_new_tokens`、`reasoning_soft_close_tokens` の規約違反は compute が `invalid_argument`（HTTP 400）で拒否する。

### 状態機械（`hard` / `soft_close`）

- **予算なし（`reasoning_budget_tokens == 0`）**: 予算判定・強制注入・ドラフト制限のいずれも発火せず、オーバーヘッドはゼロである。
- **自然終了**: 予算到達前、または予算ちょうど（`soft_close_index == 0` かつ `generated_tokens == reasoning_budget_tokens`）にモデル自身が `reasoning_close_token` を生成した場合、その場で `thinking_closed = true` となり、まとめフレーズは注入しない。
- **`hard` モード（`reasoning_soft_close_tokens` 未指定）**: 未クローズのまま `generated_tokens >= reasoning_budget_tokens` に達した位置の Token を単一の `reasoning_close_token` へ置換し、`thinking_closed = true` とする。
- **`soft_close` モード（`reasoning_soft_close_tokens` 指定時）**:
  - 未クローズのまま `generated_tokens >= reasoning_budget_tokens` に達すると、`soft_close_index = 0 .. len - 1` の強制トークン注入状態へ入る（追加のプロンプト再 prefill は一切行わない）。
  - 注入中（`soft_close_index > 0` または予算到達済み未クローズ）は `thinking_allowance = 0` となり、通常 AR・MTP・DFlash2・Online N-gram のすべての経路で当該スロットのドラフト提案数を `0` に抑止する。これにより投機的無駄撃ちゼロで 1 トークンずつ確実に KV キャッシュ・GDN 状態・ドラフタ状態を更新しながら `reasoning_soft_close_tokens[soft_close_index++]` を確定する。
  - 末尾の `reasoning_close_token` が確定した時点で `thinking_closed = true` へ遷移し、`post_thinking` サンプリング（例: `presence_penalty = 0.0`）および遅延 grammar が即座に有効化され、ウォームな KV キャッシュのまま通常の AR / MTP / DFlash2 / Online N-gram 回答生成へ復帰する。
  - 強制注入の途中で `max_new_tokens` に達した場合は上限を超過せず `FinishReason::MaxNewTokens`（`finish_reason="length"`）で終了する。
  - `GenerationRegionParser` は `</think>` より前の注入フレーズをすべて `reasoning_content` として扱い、`</think>` 検出時に 1 回だけ `ANSWER` へ遷移するため、streaming / 非 streaming の完全一致を保つ。

`shelf-server` は起動時に `codec.reasoning_soft_close_ids()` でモデルのトークナイザから短いまとめフレーズ（`"\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n"`）＋`reasoning_close_token` の ID 列を 1 回だけ解決してキャッシュする。close tag が単一 Token でないモデルでは予算・`soft_close` を課さない。

## Tool calling

tool parser へ渡すのは `ANSWER` 領域の文字列だけである。

- tool parser は `prefix=""` で生成し、Prompt の `</think>` を start anchor として使わない。
  これにより thinking 有効時（close tag が Prompt に存在しない）でも同じ Parser を使える。
- `REASONING` 内の `<tool_call>` は tool call として解釈しない。
- 応答形式（`tool_calls` の wire 形式、arguments が JSON string、`finish_reason="tool_calls"`）は
  thinking 無効時と同じである。
- parse に失敗した markup を content へ昇格させない挙動も従来どおりである。

## wire

非 streaming:

```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "reasoning_content": "条件を整理すると…",
      "content": "答えは42です。"
    },
    "finish_reason": "stop"
  }]
}
```

- `reasoning_content` は空でないときだけ message に現れる。thinking 無効時は field 自体が
  無く、従来の応答形と同じになる。
- tool call 時も `content: null` と `tool_calls` の形を保ち、`reasoning_content` を併せて返す。

streaming:

- `delta.reasoning_content` と `delta.content` / `delta.tool_calls` を別 chunk で送る。
  1 つの delta に `reasoning_content` と `content` を同時に入れない。
- 最後は従来どおり `finish_reason` 付き chunk と `data: [DONE]`。
- `stream_options.include_usage` の usage chunk は従来どおりである。

`finish_reason` は reasoning の有無で変わらない（`stop` / `length` / `tool_calls`）。
thinking 中に `max_completion_tokens` へ達した要求は `length` であり、回答が空でも正常応答である。

## usage

`completion_tokens` は reasoning（および `soft_close` 注入トークン）を含む生成 Token 数である。

思考予算が有効な場合、回答予約枠を確保してから思考と終了列に使える長さを決める。生成上限が小さい場合の扱いと互換パラメータの優先順位は、[サーバーの推論予算](../user/server.md#推論予算) に従う。

`completion_tokens_details.reasoning_tokens` は Chat Completions では未実装である（Responses API の非 streaming では `output_tokens_details.reasoning_tokens` を返す）。

## 会話履歴

`openai_messages_to_hf()` は assistant message の `reasoning_content` を chat template へ渡す。

```json
[
  {"role": "user", "content": "問題を解いて"},
  {"role": "assistant", "reasoning_content": "まず条件を整理する", "content": "結果はAです。"},
  {"role": "user", "content": "その根拠は？"}
]
```

- `preserve_thinking=true` のとき、template は履歴の thinking を Prompt に含める。
  `false` のときは含めない。
- `reasoning` という別名も受理する。両方ある場合は値が一致することを要求し、矛盾は 400。
- server は会話履歴を保存しない。client が過去の `reasoning_content` を送らない場合、
  server はそれを復元できない。

## エラー

| 状況 | 応答 |
| --- | --- |
| `reasoning_effort` が未対応値・型不正 | 400 `unsupported_parameter` |
| `reasoning_effort` + `enable_thinking=false` | 400 `invalid_request` |
| `reasoning_budget_tokens > 0` + `enable_thinking=false` | 400 `invalid_request` |
| `reasoning_budget_tokens > 0`（非 reasoning / Hy4-flash） | 400 `unsupported_parameter` |
| `reasoning_close_mode` が `"soft"` / `"hard"` 以外 | 400 `unsupported_parameter` |
| `chat_template_kwargs` の未対応 key | 400 `unsupported_parameter` |
| `chat_template_kwargs` の値が boolean でない | 400 `invalid_request` |
| assistant 履歴の reasoning が文字列でない | 400 |
| close tag 未到達で終了 | 200（`reasoning_content` のみ、`content` 空） |

## 制限

- Chat Completions の `completion_tokens_details.reasoning_tokens` は未実装である。
- `shelf-server` では Qwen4 系統の既定 `presence_penalty` を `1.5`（思考有効時は `post_thinking.presence_penalty = 0.0` を自動設定）とする。`temperature` / `top_p` / `top_k` の既定値は全モデル共通で `0` / `1.0` / `0` のままである。

## 構造化出力との併用

単一 token の close tag を持つモデルでは、compute は thinking 中に mask を適用しない。
通常 decode では、自然な close token または予算による強制 close token の出力直後に
request を mask 待ちへ移し、server は close token を matcher に渡さず初期 mask を返す。
以後は回答 token ごとに matcher を進める。

DFlash2 有効時も thinking 中は server との mask 往復なしで通常どおり DFlash2 を実行する。
verify で自然な close token または予算による強制 close token を検出すると、その位置で
出力と target 状態（GDN / KV）および DFlash2 context を切り詰めて commit し、次 round から
grammar 制約付き DFlash2（`draft` / `draft_masks` 往復）へ切り替える（詳細は
[dflash2.md](dflash2.md) を参照）。MTP 有効時は通常 decode へフォールバックする。

thinking 予算が 0 でも同様に自然な close を待つ。thinking 中に上限や EOS で終了した
場合は回答がなく、JSON の完成は保証されない。
