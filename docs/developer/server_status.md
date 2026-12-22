# Server

Shelf Server (`shelf-server`) の開発者向け入口である。server の対応 surface と、
詳細 contract を持つ current doc へのリンクを示す。個別仕様は各 doc を正とする。

## Scope

`shelf-server` は aiohttp で OpenAI Chat Completions、Responses、Anthropic Messages の各 API の一部を提供し、
`shelf-compute --serve-stdio` へ直接 JSONL stdio で接続する。

```text
OpenAI / Anthropic client
    │ HTTP / SSE
    ▼
shelf-server
    ├── aiohttp
    ├── openai_protocol.py      request validation / wire encoding
    ├── responses_protocol.py   Responses API validation / wire encoding
    ├── anthropic_protocol.py   Messages の入力検証と JSON 応答の変換
    ├── anthropic_service.py    Messages の SSE イベント生成
    ├── mistral5_vision.py      Pixtral の前処理・GPU/CPU 推論・SHLFMM01 書き込み
    ├── vision_encoder.py       Qwen4 Vision 検証・前処理・3D M-RoPE・SHLFMM01/02 書き込み
    ├── chat_service.py         HF messages -> chat template -> compute -> response parser
    ├── replica_router.py       multi-replica DP router (prefix affinity + load balance)
    └── compute_client.py       asyncio native JSONL client
    │ persistent JSONL stdio
    ▼
shelf-compute --serve-stdio   (token IDs in / token IDs out)
```

起動順は model processor load → compute subprocess 起動 → `ping` → capability 取得 →
HTTP listen である。server が ready になるまで port を accept しない。

`ping` で `batch_frames: true` を要求すると、対応する compute は `pong` の
`capabilities.batch_frames` で対応を通知する。連続するトークンのイベントは最大 4,096 件ずつ
JSON 配列 1 行で返せる。単一イベントと終端は従来のオブジェクト形式を使う。
要求がなければ各行は単一の JSON オブジェクトとなる。`false` で配列を停止できる。
サーバーはリクエストごとに受信済みのトークンを最大 64 件までまとめ、次の到着を待たずに
デコードする。停止文字列または文法制約がある場合は 1 トークンずつ処理する。
compute 終了時の `SERVE_POOL_USAGE` は配信制御の解放後に残った KV ページ数とシーケンス、GDN の使用スロット数を示す。

Qwen4 と、padding・truncation などのバックエンド設定を変更せずに使える Qwen2Tokenizer / TokenizersBackend は、プロンプトの準備を上限付きで並行実行する。PLaMo 3 と独自 tokenizer は直列で処理する。構造化出力では、文法コンパイラの初期化とコンパイルをロックで保護する。

長い入力を JSON に変換する際はトークン列を分割し、チャンク間でイベントループに制御を戻す。compute の標準入力には、書き込みロックの下でリクエストごとに改行を含む 1 行を渡す。

compute の親プロセス死亡時の扱い:

- 通常の SIGINT / SIGTERM / SIGHUP では server の cleanup が
  `compute.shutdown()` を実行し、JSONL shutdown で compute を停止する。
- server が SIGKILL などで cleanup を実行できない場合も、compute subprocess には
  Linux の `PR_SET_PDEATHSIG(SIGTERM)` が設定されるため、server の終了に追従して
  compute も終了する。
- `ping` に失敗した起動途中の compute も `shutdown()` で停止する。各レプリカは専用のプロセスグループを持ち、終了要求後も残る子プロセスには SIGTERM、期限を過ぎると SIGKILL を送る。
- Mistral 5 の `P2P team aborted` / `P2P barrier timed out` は回復不能な致命エラーである。compute は未完了要求へ error を返した後、非ゼロで終了する。単一レプリカでは server が `/health` と `/readiness` を 503 にし、cleanup 後に非ゼロで終了してスーパーバイザーの再起動を促す。DP では fatal レプリカをルーティングから除外し、健康なレプリカが残る限り 200 を維持する。全レプリカが利用不能になった時点で 503 とし、cleanup 後に非ゼロで終了する。

DP 起動時の PLE テーブルはサーバーが作る匿名 memfd に置く。各レプリカが独立してファイルを開いて排他ロックを取得し、全行の書き込み後に完了フラグを設定する。公開済みのヘッダーがモデルと一致する場合だけ共有ページを使う。

## Supported

- `GET /health`（単体時は稼働可否、DP 時は各レプリカの負荷・Prefix ヒット数・稼働サマリーを含む）
- `GET /readiness`（1 つ以上の健全レプリカが応答可能なら 200、全停止時は 503）
- `GET /v1/models`（各 model に `context_length` および `capabilities.vision` を含む）
- `GET /v1/meta`（起動オプションの正本値、`data_parallel`、`inflight` / `queued`、compute の `kv_cache`、DP 時は `replicas`）
- `POST /v1/chat/completions` と `POST /v1/responses`（非 stream / SSE）
- 構造化出力: Chat の `json_object` / `json_schema`、Responses の `text.format`
  （`text` / `json_object` / `json_schema`）、strict tool schema の subset（[server.md](../user/server.md)）
- stream の usage: `stream_options.include_usage` 指定時のみ `[DONE]` 直前に
  `choices: []` の usage チャンク（`prompt_tokens_details.cached_tokens` 付き）
- sampling: `temperature` / `top_p` / `top_k` / `seed` / `max_tokens` /
  `max_completion_tokens`（`seed` 省略または `null` 時はリクエストごとに `1`〜`2^63 - 1` の暗号学的乱数を自動発行し、`seed=0` を含む明示整数はそのまま渡す）
- tools: `tools`、`tool_choice="auto"` / `"none"` / `"required"` / 名前指定、`assistant.tool_calls`、
  `role=tool` の round-trip、OpenCode agent loop
- Qwen の非 strict ツール呼び出しは Transformers の応答パーサーで解析し、生成後の修復は行わない。
- Mistral 5 では SSE と一括応答の両方で Tekken v15 の生成 ID を解析する。思考の開始・終了、ツール呼び出し、引数の境界は特殊トークンの ID で判定し、通常のバイト列は UTF-8 の文字がそろい次第、思考または本文として返す。ツール呼び出しは引数の JSON オブジェクトを順に読み、応答の末尾まで検証してから返す。非 strict の強制指定ではプロンプトに含めた `[TOOL_CALLS]` と、関数名が確定している場合は関数名と `[ARGS]` も解析時に補う。[利用条件とエラー時の動作](../user/server.md)を参照。
- Tekken v15 の文法には語彙の順位に特殊トークン数を加えた ID と元のバイト列を使う。終了 ID は 2、ツールの開始と引数の区切りは ID 9 と 32 で照合する。思考終了を待つ要求では ID 35 の確定後に最初のマスクを要求する。マスクを待つスロットはデコード対象から外し、他の要求の処理とキャンセルを継続する。[標準入出力の契約](../user/compute.md#mistral-5-のテキスト生成)を参照。
- reasoning（Qwen3.8 の thinking。既定で有効、`reasoning_effort` は
  `low` / `medium` / `xhigh`、応答は `reasoning_content` と `content` に分離する。
  thinking は request の推論予算から answer reserve を引いた地点で compute 側で閉じる）
- concurrent serving（複数 request が Continuous Batching へ到達する）
- request cancellation（HTTP client disconnect → JSONL cancel → ContinuousBatcher cancel）
- DFlash2 speculative decode（通常経路および構造化出力付き request）

## 認証と Messages の処理

`--api-key` または `SHELF_API_KEY` が設定されている場合は、起動時にキーを検証し、本文を読む前にミドルウェアで照合する。認証対象と入力形式は[利用ガイド](../user/server.md#api-キー認証)を参照する。非 ASCII の資格情報は一致と見なさない。キーはサーバーのメタデータや推論引数に含めない。

`POST /v1/messages` は検証後に共通の `ChatRequest` に変換する。Chat Completions ではトップレベルの `enable_thinking` と `chat_template_kwargs.enable_thinking` の矛盾を拒否する。Messages では `thinking` の省略を無効に変換する。[対応範囲](../user/server.md#anthropic-messages-api)に従い、署名は生成も検証もせず、署名付きの入力は拒否する。ツール履歴では呼び出し ID と結果を一対一で照合し、失敗した結果には `Error: ` を付ける。

Chat Completions、Responses、Messages は本文長が既知で 16 MiB を超える場合、読み込み前に HTTP 413 を返す。長さ不明の転送でも aiohttp が読み込み中に上限を検査する。Messages の超過エラーは `request_too_large` である。

HTTP サーバーは `handler_cancellation=True` で起動する。SSE の出力待ちでも切断時に生成処理へキャンセルが伝わり、ストリームを `finally` で閉じる。Messages の正常終了は `message_delta` と `message_stop`、配信開始後の異常終了は `error` で通知する。

Messages の `user` に含まれる base64 画像は、テキストとの順序を保って `image_url` に変換する。構文とデコード後のサイズを検査し、`ChatService` の準備時に画像ごとに 1 回デコードして、宣言された MIME と実形式を照合する。

JSON と SSE の両方で `prepare_async` が画像ペイロードを登録する。キャンセル時は登録済みのファイルを回収し、キャンセル後に登録されたファイルは登録時に削除する。SSE では `handle_messages` が準備直後からレプリカの確認、ヘッダー送信、ストリーム終了までを `finally` で囲む。`ChatService.stream` と重複して削除しても、ファイルや専用ディレクトリが既にない場合はエラーにしない。

## Mistral 5 Vision と stdio ペイロード契約

`--vision` を指定すると、compute は画像構成と全層の重み名を確認し、対応時に `vision_supported=true`、`vision_gpu=false`、`vision_payload_format=SHLFMM01` を通知する。サーバーは Tekken と画像設定の一致、重みの形と型を検査する。`--vision-device auto|gpu|cpu` でサーバー側の PyTorch GPU（常駐／2 スロット層別ストリーミング／OOM フォールバック）または CPU 推論を使い、埋め込み受け渡しは `SHLFMM01` のまま維持する。compute 側の `vision_gpu` はネイティブ GPU ViT の有無を示すため `false` のままである。`--vision-cpu-dtype` で FP32・BF16・per-channel INT8 を選択でき、テキストのみの起動では画像重みを展開しない。

- Tekken v15 はテキストの後に画像が 1 枚だけある場合に画像を先頭へ移す。複数画像では入力順を維持する。画像ごとに、統合後の列数の `[IMG]`（10）と行末の `[IMG_BREAK]`（12）を繰り返し、最後の区切りを `[IMG_END]`（13）に替える。事前の長さ検査には区切りを含める。
- 白背景の RGB を OpenCV の面積補間で変換する。各成分を 255 で割り、平均 (0.48145466, 0.4578275, 0.40821073)、標準偏差 (0.26862954, 0.26130258, 0.27577711) で正規化する。各画像を独立に処理し、2 次元 RoPE では偶数番の周波数を行、奇数番を列に割り当てる。正規化後にチャネルごとに 2 × 2 パッチをまとめ、線形射影と tanh 近似の GELU を使うアダプターを通す。
- 共通の SHLFMM01 には `[IMG]` の絶対位置と BF16 の埋め込みを格納する。位置の 3 軸には同じ連番を入れ、`mrope_delta` は 0。テキスト側は通常の 1 次元位置を使う。各ランクはチャンク内の連続する画像行を作業領域に転送し、主層の全残差経路と 1 トークン先の MTP 入力に適用する。画像付き Prefill ではグラフの記録と再生を行わず、デコードでは通常のグラフを使う。

## Qwen4 Vision と stdio ペイロード契約

Vision は既定で無効であり、`--vision`（または `SHELF_VISION=1`、`--no-vision` / `SHELF_DISABLE_VISION=1` で上書き）で明示的に有効化する。無効時は ViT 重み・作業領域および `DeviceBatchContextStorage.rope_positions` を確保せず、サーバー側も Pillow / NumPy を import しない。

- `ping` 応答の `capabilities` に `vision_supported`（boolean）、`vision_gpu`（boolean）、`vision_payload_format`（`"SHLFMM02"` / `"SHLFMM01"` / `"none"`）を返す。`vision_supported=true` は TP=1/2/4・MTP 有効・DFlash2 無効・最適化ディスパッチ有効で、GPU 経路では GPU ViT ロード済み、CPU 経路では対応する Vision 設定が検出された場合に通知する。
- `--vision-device cpu` では compute 側の GPU ViT アリーナを確保せず、SHLFMM01 の BF16 埋め込みを全ランクで受理する。GPU 経路の TP=2/4 では rank 0 だけが ViT を保持し、符号化後の BF16 埋め込みをホスト経由で各ランクのデバイスバッファへ供給する。他ランクに ViT 重みは配置しない。画像の prefill は要求ごとに分け、各チャンクの画像行と 3 軸の位置を切り出す。検証した `mrope_delta` と画像フラグは全ランクのシーケンスと MTP ドラフターに引き継ぐ。
- CPU ViT の `--vision-cpu-dtype` は `auto|fp32|int8|bf16` を共通指定する。Qwen4 の `auto` は AVX-512 BF16 非対応 CPU で FP32 を選択する。Qwen4 の INT8 はパッチ射影と、深さ 8 以上では先頭 8 層・未満では先頭 4 層（層数を超えない）を FP32 に残し、残りの linear を per-channel 重み＋動的活性化量子化で実行する。Mistral 5 の `auto` は既存の FP32 を維持し、8 層以上のモデルの INT8 では先頭 1 層を FP32 に残し、残りの linear weights を block size 128 の per-channel INT8 に pack する。
- `generate` リクエストのオプション欄として `mm_payload_path`（文字列）と `mrope_delta`（32 ビット符号付き整数）を受け付ける。3 軸の各位置は入力系列長未満とし、最大位置に 1 を足した値は入力系列長と `mrope_delta` の和に一致させる。セクションの合計は回転次元の半分以下とする。未対応構成や grammar 併用時は生成前に `invalid_argument` で拒否し、マルチモーダル系列は単一・複数要求の GPU-MCU 経路から除外する。
- GPU ViT はパッチ射影の FP32 出力を QKV 用の作業領域に一時保存する。バイアスを加えた射影と補間した位置埋め込みをそれぞれ BF16 に丸めてから加算する。BF16 入力の GEMM が 512 行以上で 64 行の倍数でない場合、64 行単位の部分と末尾を分け、各出力型の要素単位で書き込み位置を進める。
- `SHLFMM02` バイナリ（48 バイトヘッダー + `embed_positions` + `pos_3d` + `grid_thw` + BF16 `pixel_values`）は確保・H2D・起動前に `load_mm_payload_host` が桁あふれ検査付きで全セクション境界・モデル出力幅・パッチ寸法・グリッド積和・厳密単調増加の位置配列を検証する。サーバーは要求ごとの専用 `0700` ディレクトリに排他的 `0600` で作成し、準備中キャンセルや失敗時を含め単一所有者として確実に削除する。
- `SHLFMM01` は CPU ViT が生成した `[num_vision_tokens, hidden_size]` の BF16 埋め込みと 3D M-RoPE を格納する。読み込み時は通常ファイルに限定し、末尾のシンボリックリンクと非有限の埋め込みを拒否する。CPU オフロードでは V2 を受理せず、TP=1/2/4 の各ランクが同じ埋め込みを自分の作業領域へアップロードする。画像付き要求はプレフィックスキャッシュを利用せず、テキスト専用起動ではペイロードと RoPE 作業領域を確保しない。

## Unsupported

以下は明示的に HTTP 400（`code=unsupported_parameter`）で拒否する。silent ignore はしない。

- `reasoning`（OpenAI の reasoning transport object）
- `parallel_tool_calls=false`
- `n != 1` / `logit_bias` / `logprobs`

以下は route 自体を持たない。

- 保存済み Responses の取得
- `POST /v1/completions` など未登録 path → HTTP 404 `code=not_found`

## Input validation

`POST /v1/chat/completions` と `POST /v1/responses` の request は、生成開始前に
`openai_protocol.py` と `responses_protocol.py` で型・必須構造を検査し、不正入力は
HTTP 400（`OpenAIProtocolError`、`code=invalid_request` または `unsupported_parameter`）で
拒否する。

- **role**: Chat Completions の `messages[].role` は `parse_chat_request()` と
  `openai_messages_to_hf()` の双方で `system` / `developer` / `user` / `assistant` / `tool` の
  文字列のみ受理する。Responses の `input[].role` は `user` / `assistant` / `system` /
  `developer` の文字列のみ受理する。
- **function.name**: `tools[].function.name`（Responses の `tools[].name` を含み、非 strict
  tool を除外しない）、`tool_choice` の関数名指定、履歴 `assistant.tool_calls[].function.name`、
  Responses `function_call.name` はすべて非空文字列であることを要求する。strict tool を含む場合と `tool_choice="required"` の場合は、候補すべてに
  これに加えて `[A-Za-z0-9_-]{1,64}` と重複不可を強制する。

`temperature`、`top_p`、`min_p` は、float32 への変換でゼロになる正の値を主設定と `post_thinking` の両方で拒否する。compute が返したエラーの先頭に付くソース位置は HTTP 応答から除く。

入力型検証の in-process 回帰は `tests/server/test_server_input_types.py` が固定する。

## Prefix cache

prefix cache は compute runtime に実装されており、server はその protocol クライアントである。 Mistral 5 の `serve` は[独自のページ管理](prefix_cache.md#mistral-5)を使い、`done.restored_tokens` と[ヒット数・処理量](../user/compute.md#mistral-5-のテキスト生成)を返す。以下は共通ランタイムの契約である。

- server は常に `prefix_cache_checkpoint_position = 0` を送る
  （prefix の再利用位置は compute 側の radix lookup に一元化されている）
- compute は `0` 以外を `invalid_argument` で拒否する
- `capabilities.prefix_cache` は compute 側で `PrefixCache::create` が成功したとき `true`
- `done` event は `prefill_tokens` / `restored_tokens` / `cache_checkpoint_tokens` を返す
  （`prefill_tokens = input - restored_tokens`、`cache_checkpoint_tokens` は常に 0）

詳細は [prefix_cache.md](prefix_cache.md) を参照。

## Compute metrics

`GET /v1/meta` は起動オプション由来の値に加えて、compute の KV 使用量を返す。

- `AsyncComputeClient.kv_stats()` が JSONL の control op `{"op":"stats"}` を送り、
  `{"event":"stats","kv":{...}}` を待つ。`ping` と同じ `_control_lock` で直列化する。
- `shelf-compute` の通常の JSONL 応答には `speculative` も含む。MTP と DFlash2 の累積値で、`rounds` はバッチ単位、`lane_rounds` は要求単位のラウンド数（DFlash2 は提案のあるラウンドのみ）、`round_ms` は合計時間である。`accepted_drafts`、`proposed_drafts`、`emitted_tokens` はそれぞれ受理数、提案数、出力数を示す。区間の受理率には受理数と提案数の前後差を使う。`serve_mcu_mtp_rounds` と `serve_mcu_mtp_verify_rounds` は GPU-MCU で自律実行した回数と検証のみを実行した回数を示す。
- compute は `ContinuousBatcher::kv_capacity_snapshot()`（物理 page 数、active request、
  KV Banker の安全性、overcommit）と `queued_count()`（sequence slot / KV admission 待ち）
  から応答を組み立てる。KV page の導入・解放は decode と同じ `PagedKVPool` を見る。
- 値は page 単位である。`free_tokens` は空き page を `page_tokens` で換算した値であり、
  page 境界の端数は含まない。
- 取得は短い timeout（既定 5 秒）で行い、間に合わない場合は直近に取得できた
  `kv_cache` を `stale: true` として返す。直近値も無ければ `kv_cache: null` を返す。
  server の起動値と `inflight` / `queued` は常に返すため、client は `null` を
  「メトリクス未取得」として扱う。

user 向けのフィールド表は [../user/server.md](../user/server.md) を参照。

## Compute request log

compute は request が完了するたびに stderr へ 1 行を出す。server は compute の stderr を
`[compute] ` 接頭辞付きで自身の stderr へ転送する。

```text
[req 12] prompt=102400 restored=102144 prefill=256 gen=37 prefill_ms=... prefill_tok_s=... ttft_ms=... decode_ms=... decode_tok_s=...
```

- `prompt` / `prefill` / `gen` は token 数であり、`prefill = prompt - restored`。
- `restored` は prefix cache から復元した token 数である。0 は cache miss を意味する。
- `prefill_ms` は DFlash2 の prefill 実行区間である。非 DFlash2 では prefill batch の
  `execute_batch` 時間の合計である。
- `ttft_ms` は submit から最初の token event までであり、queue 待ちを含む。
- `decode_ms` は最初の token event から done までである。
- `prefill_tok_s = prefill / prefill_ms`、`decode_tok_s = gen / decode_ms` である。
- prefill 中は 3 秒ごとに次の行も出す。DFlash2 は prefill chunk の完了時、
  それ以外は prefill batch の完了時に判定する。

```text
[req 12] prefill_tok_s=482.1 tokens=4096 interval_s=3.02
```

- decode 中も 3 秒ごとに次の行を出す。

```text
[req 12] decode_tok_s=38.4 tokens=1520 interval_s=3.01
```

## Architecture

責務境界と layer 構成は [architecture.md](architecture.md) を参照。

## Detailed contracts

- generation stop token: [qwen35.md](qwen35.md)
- reasoning（thinking / reasoning_effort / reasoning_content）: [reasoning.md](reasoning.md)
- sampling: [sampling.md](sampling.md)
- prefix cache: [prefix_cache.md](prefix_cache.md)
- server regression suite: [testing.md](testing.md)

## User guide

利用方法・起動 options・API 例は [../user/server.md](../user/server.md) を参照。

## Known limitations

- reasoning token 数の内訳（`completion_tokens_details.reasoning_tokens`）と、
  履歴の server 側永続化は未実装である。thinking 予算は要求やサーバーの設定に従う
  （[reasoning.md](reasoning.md) 「thinking 予算」）。
- `Full JSON Schema semantics` は保証しない。非 strict tool の schema は chat template へ
  説明として渡すだけである。strict tool は対応する subset を生成時に制約する。
- embeddings / audio / realtime API / TLS termination /
  multi-model hot loading は対象外。Qwen4 Vision は MTP 有効（`TP=1/2/4`・DFlash2/grammar 非併用・Chat Completions または Messages の base64 画像）のオプトイン構成のみ対応する。
