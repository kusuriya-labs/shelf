# shelf-server

モデルのディレクトリを指定して起動すると、OpenAI Chat Completions、Responses、Anthropic Messages の各 API の一部を `/v1` 配下で利用できる。

```bash
./build/shelf-server \
    --model-dir /path/to/Qwen3.8-27B-FP8 \
    --port 8123
```

[Mistral 5](compute.md#mistral-5-のテキスト生成) のチャットには配布の `tekken.json` と Python の `regex` パッケージも必要。例として `build/shelf-server --model-dir /path/to/model --device 0,1 --port 8123` で起動できる。各レプリカの `--max-concurrent-requests` は 1〜32（既定 4）で、自動コンテキスト長の上限は 4096 トークン。内蔵 MTP があれば `shelf-compute` 側の既定解決により自動で使う。`--kv-cache-dtype` と `--mtp-kv-cache-dtype` で主層と MTP 層の [KV 形式](compute.md#mistral-5-のテキスト生成) を個別に指定できる。MTP は自身の DSA 設定に従い、主層が既定の `rotg4:k4v4:s16` だけを理由に `fp8` を使わない。`/v1/meta` の `kv_cache_dtype` と `mtp_kv_cache_dtype` で実際の形式を確認できる。`--mtp-drafts` で下書きの上限を 1〜3 に指定し、`--no-mtp` または `--mtp-drafts 0` で無効にできる。Chat Completions の既定値は `temperature=1`、`top_p=1`、`min_p=0.005`、`reasoning_effort=high`（指定可能な値は `low`、`high`、`max`）。画像入力は `--vision` で有効になる。外部の投機モデルには対応しない。

Mistral 5 の `presence_penalty` は既定で 0、範囲は −2〜2。思考の長さを `reasoning_budget_tokens` で制限し、`[/THINK]`（ID 35）の直後から `post_thinking` で回答用のサンプリング設定に切り替えられる。`reasoning_close_mode` が `soft` の場合は、予算に収まれば短いまとめの文を終了トークンの前に置く。`response_format` の `json_object` と `json_schema` は思考終了後の回答に適用する。思考を無効にした場合は先頭から適用する。思考予算、回答用の切り替え、文法のいずれかを指定した要求は 1 トークンずつ生成する。通常の MTP の行数は [検証行の予算](compute.md#mistral-5-のテキスト生成)で制御できる。

Mistral 5 の[プレフィックスキャッシュ](compute.md#mistral-5-のテキスト生成)はレプリカごとに既定で有効。会話履歴を含む入力を送ると、先頭から一致する部分の処理を省略する。`usage.prompt_tokens_details.cached_tokens` で再利用したトークン数を確認できる。`--prefix-cache 0` で無効になる。保存間隔は `--prefix-cache-save-interval`、保持件数は `--prefix-cache-max-entries` で指定する。方式は radix、削除順は LRU に固定される。

Qwen3.8-Flash-Next EXL3-INT8 の単一 GPU 配信では `--moe-cpu` を指定できる。コールドエキスパートの個数と実行用 VRAM の設定は [shelf-compute](compute.md#qwen38-flash-next--hy4-flash-の-cpu-併用) を参照。

上の例では次のエンドポイントが利用できる。

```text
http://127.0.0.1:8123/v1
```

対応範囲は次のとおり。

* `GET /health`
* `GET /readiness`
* `GET /v1/models`
* `GET /v1/meta`
* `POST /v1/chat/completions`（非stream / stream）
* `POST /v1/responses`（非stream / stream）
* `POST /v1/messages`（JSON / SSE）
* `POST /v1/systemone`（`joint_head.safetensors` 搭載モデルのみ）

各 POST エンドポイントは UTF-8 の JSON を受け付ける。Chat Completions、Responses、Messages の本文は 16 MiB が上限で、超過時は HTTP 413、不正な UTF-8 または JSON には HTTP 400 を返す。SystemOne の上限は 1 MiB で、超過時は HTTP 400 を返す。

embeddings、audio、TLS 終端、複数モデルの同時配信は対象外。画像入力（Qwen4 / Mistral 5 / MuseGlimmer 1.5）は既定で無効であり、`--vision`（または `SHELF_VISION=1`）で有効にすると、OpenAI Chat Completions の `image_url`（base64 データ URL）と [Anthropic Messages](#anthropic-messages-api) の `image` ブロックを利用できる。

依存は Python / `aiohttp` / `transformers==5.14.1` / `jinja2` である。
構造化出力には `xgrammar==0.2.9` が必要である。未導入でも通常の request は利用できる。
画像入力（`--vision`）を使う場合は `Pillow` および `numpy` が必要である。既定のテキスト専用起動では不要であり、ViT 重み・作業領域のアリーナ常駐消費も 0 B となる。

## Mistral 5 の画像入力

画像重みを含む NemoChonk の配布版または [EXL3-INT8 版](quantize.md)で、`build/shelf-server --model-dir /path/to/model --device 0,1 --vision` のように起動する。Pillow、NumPy、`opencv-python-headless`、PyTorch（CPU 版で可）、`safetensors` が必要。実行場所は `--vision-device auto|gpu|cpu` で指定する。`auto` / `gpu` では ROCm 版 PyTorch が利用可能なら先頭 GPU で BF16 推論を行い、空き VRAM に応じて常駐または 2 スロット層別ストリーミングを使い、OOM 時は 1 スロット縮小して再試行し、それでも失敗した場合は CPU へ自動フォールバックする。`cpu` または GPU 非利用環境では CPU 推論となり、画像重みは最初の画像要求で CPU に読み込み、`--vision-cpu-dtype auto|fp32|int8|bf16` で計算形式を選べる。`auto` は従来の FP32 を維持し、`int8` は 8 層以上のモデルで先頭 1 層を FP32 に残し、残りの linear weights を block size 128 の per-channel INT8 へ動的にパックする。INT8 はメモリ消費を抑えられるが、CPU によっては FP32 より遅くなる。TP は 1、2、4 に対応し、内蔵 MTP の有無を問わない。

`GET /v1/meta` の `vision_supported` が `true` のとき、Chat Completions で次のように指定する。複数の画像とテキストを同じ配列に入れられる。URL の形式、画像形式、枚数と画素数の上限は下記の Qwen4 と共通。画像重みがない場合、画像入力が無効な場合、構造化出力の文法と併用する場合は HTTP 400 が返る。

```json
{"model":"shelf","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,..." }},{"type":"text","text":"何が写っていますか。"}]}]}
```

画像は長辺を最大 1540 画素に収め、縦横を 28 画素単位で切り上げる。各行の末尾に区切りを 1 個置くため、最大の正方形は 55 × 56 = 3080 トークンを使う。画像付きの要求ではプレフィックスを保存・再利用しない。

## 画像入力（Qwen4 Vision / オプトイン）

`--vision`（または環境変数 `SHELF_VISION=1`、`--no-vision` / `SHELF_VISION=0` で明示無効化）を指定し、ビジュアル重み（`model.visual.*`）を持つ Qwen4 系チェックポイントを TP=1、2、4・MTP 有効・DFlash2 無効・最適化ディスパッチ有効の構成で起動すると、`POST /v1/chat/completions` の `user` メッセージで `{"type": "image_url", "image_url": {"url": "data:image/<type>;base64,..."}}` を受け付ける。

`--vision-device auto|gpu|cpu`（環境変数 `SHELF_VISION_DEVICE=cpu` も可）で実行場所を選べる。既定は GPU ViT で、TP=2/4 では rank 0 だけが ViT を保持して符号化し、BF16 の出力埋め込みを全ランクへ供給する。`cpu` では compute 側の GPU ViT を予約・ロードせず、サーバーの CPU ViT が SHLFMM01 の埋め込みを全ランクへ渡す。CPU 経路には PyTorch（CPU 版で可）と `safetensors` も必要。CPU の `--vision-cpu-dtype` は `auto|fp32|int8|bf16` で、AVX-512 BF16 非対応 CPU の `auto` は FP32 に切り替わる。INT8 はパッチ射影と先頭の transformer 層を FP32 に残し、残りを per-channel 量子化する。

- **機能確認**: `GET /v1/models` の各モデル要素に `capabilities.vision`（compute が実際に画像を受理できるかどうか）を返す。未対応構成（`TP>4`・DFlash2・非 MTP・grammar/構造化出力併用・テキスト専用モデル）で画像を送ると、SSE ヘッダー送信前に HTTP 400 を返す。
- **許可形式と安全性**: 外部 URL（`http://` / `https://` / `file://` 等）は SSRF 防止のため拒否する。許可 MIME は `image/png`、`image/jpeg`（`image/jpg`）、`image/webp`、`image/gif`、`image/bmp` で、実際の画像マジック／形式と宣言 MIME が一致しない場合は HTTP 400 で拒否する。アニメーション GIF / WebP は先頭フレーム（frame 0）のみを使用する。
- **サイズ・展開上限**: HTTP 本文全体の上限は 16 MiB（単一画像のデコード後上限は 20 MiB だが、Base64 膨張により HTTP 経由では約 12 MiB 未満で先に本文上限 413 に達する）。RGB 展開前に画像ヘッダーを検査し、1 リクエストあたり既定で最大 16 枚（`SHELF_VISION_MAX_IMAGES`）、1 枚最大 3,600 万画素（`SHELF_VISION_MAX_IMAGE_SOURCE_PIXELS`）、合計最大 6,400 万画素、総パッチ数最大 16,384（`SHELF_VISION_MAX_PATCHES`）、および展開後プロンプト長が `max_seq_len` 未満であることを検証する。環境変数で上限を引き上げても、最大 64 枚、総パッチ数 65,536 までとする。上限超過や破損画像（Pillow の過大画像例外を含む）は HTTP 400 を返す。
- **一時ファイル管理**: 前処理済みペイロードは 要求ごとの専用ディレクトリ（`0700`）内に排他的 `0600` で作成され、応答完了・エラー・クライアント切断・準備中キャンセルのいずれでも即時削除する。

## 画像入力（MuseGlimmer 1.5 Vision / オプトイン）

`vision_config.model_type == "muse_glimmer_vision"` の重み（6-bit EXL3-INT8 または BF16）を含む MuseGlimmer 1.5 チェックポイントで `--vision` を指定すると、OpenAI Chat Completions（`image_url` base64 データ URL）および Anthropic Messages の画像入力を受け付ける。単一 GPU 構成で AR および DFlash-2（`--dflash2-model-dir`）併用の両方に対応する。

- `--vision-device auto|gpu|cpu` で GPU ViT（既定、SHLFMM02）と CPU ViT（SHLFMM01、`--vision-cpu-dtype auto|fp32|int8|bf16`）を切替えられる。`--vision` 未指定時は追加 VRAM 消費 0 B でテキスト専用推論に影響しない。
- 画像はアスペクト比を維持しつつ 28 画素単位（`patch_size=14 × merge_size=2`、上限 `max_image_tokens=4096`）へリサイズされ、`<|image_start|>` + `N` 個の `<|patch|>` + `<|image_end|>` へ展開される。URL 検証・MIME 検証・サイズ上限・一時ファイル管理は Qwen4 と共通。動画入力（`video_url` / `input_video` / `video`）および構造化出力 grammar との併用は HTTP 400（`unsupported_parameter`）を返す。

## MuseGlimmer SidecarV7・長期 KV バンク（`.sfkvbank`）・難問並列探索とオンライン・睡眠継続学習

MuseGlimmer 1.5 では、実証済みの超長文スパース（ネイティブ QSA v2: `sparse_prefill=ON`・`pin_recent=2048`）・外付け長期記憶（L2 4 層 SwiGLU-LoRA・浅層 `SFMP0001`、および **`TP=1` / `TP=2` 両対応の NoPE Global 13 層 長期 KV バンク `.sfkvbank` + 自動記録**）・**難問並列探索（`B=2` 非対称 `KV-Fork` ＋ `S0-2_mass` NoPE 結晶化 ＋ `DFlash2` ギアチェンジ ＋ GPU-MCU 統合、`TP=1` / `TP=2` 両対応）**・オンライン／睡眠継続学習ツール群が既定 ON で動作する。

- **NoPE Global 13 層 長期 KV バンク（`TP=1` / `TP=2` 既定 ON、`--no-kv-bank` / `--no-kv-bank-auto-capture` で無効化可）**: 既定で `<data_dir>/work/memory.sfkvbank`（`--kv-bank <path>` で変更可）を使用し、情報提供ターンの自動記録と異セッション由来 KV の Global 13 層動的マウント（無関係質問はゼロ発火でアンマウント）を 30B 本体の推論と一体で処理する（`TP=1` と `TP=2` 間で同一の `.sfkvbank` ファイルを相互共有可能、`TP > 2` または `DP > 1` 構成では自動 OFF）。管理 API として `GET /v1/kv_bank/status`・`POST /v1/kv_bank/tombstone`・`POST /v1/kv_bank/compact`・`POST /v1/kv_bank/save`、および高ヒットチャンクを浅層 PLE 学習へ連携する `GET /v1/kv_bank/hot`・`POST /v1/kv_bank/export_hot` を提供する。
- **難問並列探索（`B=2` 非対称 `KV-Fork`、`TP=1` / `TP=2` 既定 ON、`--no-muse-kv-fork` で無効化可）**: 思考が 2,400 トークン（`--muse-kv-fork-step`）を超える長考難問でのみ `DFlash2` から自動ギアチェンジし、Full KV 保護ブランチと `S0-2_mass` NoPE 結晶化ブランチを GPU-MCU 常駐カーネルで並走させて逆方向 Judge Pass で勝者を選出する。2,336 トークン未満の易問・中問は `DFlash2` ファストパスでゼロオーバーヘッド完走し、同時実行中・KV バンクマウント中・ツール／画像／grammar／`DP > 1` 構成では通常の `generate` 経路へ自動フォールバックする。
- **チェックポイント自動検出**: `<data_dir>/work/` → `<model_dir>/sidecar/` → `<model_dir>/` から対応ファイル（`.sfqsa`, `*sleep*/*swiglu*.sflr`, `.sfmp`）を自動検出して有効化する（ファイル未配置時は待機状態で起動し、推論経路へ影響しない）。明示パス指定または `--no-sidecar-v7-qsa` / `--no-sidecar-v7-sleep-lora` / `--no-sidecar-v7-shallow-ple` で個別に制御できる。
- **オンライン・睡眠継続学習の自動起動**: 起動時に `<model_dir>/.shelf_sidecar`（書込不可時は `~/.local/share/shelf/sidecar/<model_name>`）へ軽量対話テレメトリを書き出し、推論未使用の空き GPU を検出すると `tools/sidecar_v7_online_trainer.py`（QSA 自己修復・睡眠ルール抽出・`.sfkvbank` 高ヒットチャンク抽出・深層睡眠 SwiGLU-LoRA）を自動起動する。検証ゲート通過後に `POST /v1/sidecar_v7/reload` で無再起動ホットリロードされる（状態確認は `GET /v1/sidecar_v7/status`、`--no-sidecar-v7-online-train` / `--no-sidecar-v7-telemetry` で無効化可）。
- **実験枠（既定 OFF）**: 神経修飾（`--sidecar-v7-weights`）・層内分散 Loop-LoRA（`--sidecar-v7-loop-lora --sidecar-v7-profile experimental`）・Stage D1/D2（`--sidecar-v7-dflash-lora` / `--sidecar-v7-dstreamer`）は明示指定時のみ有効化される。

```bash
# 最小起動（QSA v2・長期 KV バンク・難問並列探索・空き GPU 継続学習がすべて自動有効化）
./build/shelf-server \
    --model-dir /path/to/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw --device 0

# TP=2 推論＋長期 KV バンク保存先と継続学習 GPU を明示指定する例（TP=2 でも KV-Fork 既定 ON）
./build/shelf-server \
    --model-dir /path/to/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw --device 0,1 --tensor-parallel 2 \
    --kv-bank /path/to/memory.sfkvbank \
    --sidecar-v7-train-gpus 2,3
```

## API キー認証

環境変数 `SHELF_API_KEY` を設定して起動すると、`GET /health` と `GET /readiness` を除くすべての要求に認証が必要になる。`--api-key` を指定すると環境変数より優先する。両方を省略した場合だけ認証が無効になる。キーには空白を含まない表示可能な ASCII 文字を 1 文字以上使う。空文字列などの無効な設定では起動しない。

クライアントは `Authorization: Bearer <key>` または `x-api-key: <key>` を送る。どちらも一致しない場合は HTTP 401 を返す。コマンドラインへのキーの露出を避けるには環境変数を使う。外部に公開する場合は TLS を終端するプロキシなどで通信を保護する。

## 起動

```bash
./build/shelf-server \
    --model-dir /path/to/Qwen3.8-27B-FP8
```

起動順は model processor load → `shelf-compute` subprocess 起動 → `ping` →
capability 取得 → HTTP listen である。model load は server lifetime 中に 1 回だけ行われ、
request ごとに compute process を起動しない。server が ready になるまで port は accept しない。

起動完了時、stderr に以下が表示される。

```text
Shelf Server

Model:              shelf (Qwen3.8-27B-FP8)
Endpoint:           http://127.0.0.1:8000/v1
Context:            131072 (auto)
Concurrency:        4
Token budget:       8192
KV dtype:           rotg4:k4v4 (auto)
Prefix cache:       enabled (strategy=radix, policy=geometric, checkpoints=auto -> 16, host_ram=1.20 GiB, save_interval=4096, capabilities.prefix_cache=true)
Speculative:        MTP (7 drafts, ngram=on, auto)
Inference budget:   32768 tokens (thinking unlimited, default answer reserve 2048, close=soft)
  prompt > 262144:  65536 tokens (thinking unlimited)
Presence penalty:   0 (default)

Reasoning:          enabled (thinking on, effort xhigh, preserve_thinking on)
Efforts:            low, medium, xhigh

Supported:          Chat Completions, Responses, SSE, tools, reasoning, sampling, concurrency, cancel
Structured output:  json_object, json_schema, strict tools (requires xgrammar)

Ready.
```

最小引数起動（`--model-dir` のみ）では、C++ `shelf-compute` の単一既定解決器（Single Source of Truth）が実ユーザー向けの推奨構成を自動選択し、`shelf-server` は明示上書きのみを転送して `pong.capabilities` から確定値を反映する。

- **KV キャッシュ（`--kv-cache-dtype auto`）**: `shelf-compute` が RotG4 対応モデル（`Qwen4`・`Qwen3.8-Flash-Next`・`Qwen3.8`・`Qwen3.5` の `head_dim=256`）で `rotg4:k4v4`（`--kv-tier-dir` 併用時も同じ）、`Hy4-flash` で `octave`、`Mistral 5` で `rotg4:k4v4:s16`（非対応の設定では `bf16`）、非対応モデル（`PLaMo 3`・`Hy-MT3` 等）で `bf16` を自動選択する。
- **MTP 投機デコード（既定 `auto`）**: `shelf-compute` がチェックポイント内の内蔵 MTP 重みと競合設定（`--dflash2-model-dir` / `--dfly-dir` / `--ngram` 単独 / `--ngram-cache` 等）を検査し、対応構成で自動有効化する（`--no-mtp` または `--mtp-drafts 0` で無効化、`--mtp` / `--mtp-drafts N > 0` で強制有効化）。
- **GPU-MCU（既定は `SHELF_MCU=auto`）** — `Qwen4-35B-A3B` を `gfx1201` の GPU 1 枚で実行する場合、Linux DRM で画面出力がないと確認できたときに GPU-MCU を有効にする。対象 GPU の PCI BDF と一致する DRM カードで、Writeback を除くコネクタが 1 件以上あり、すべての `enabled` が `disabled` の場合が該当する。画面出力がある場合や判定できない場合は無効にし、標準エラー出力に一度だけ案内を表示する。16 WGP の `gfx1200` では `SHELF_MCU=1` を指定しても起動しない。詳細は [env_vars.md](env_vars.md) を参照。
- **コンテキスト長（`--max-seq-len auto`）**: モデルのネイティブ上限と `131072` の小さい方を目標とし（`PLaMo 3` は `2048`、`Mistral 5` は最大 `4096`）、VRAM 逼迫時は利用可能 KV 容量に収まる範囲へ自動縮小する。
- **複数 GPU の自動選択** — 並列フラグを省略すると、同じ版の `shelf-compute --resolve-parallel` に問い合わせ、モデルと GPU 枚数に合う TP 数で子プロセスを起動する。起動バナーと `/v1/meta` の `tensor_parallel`、`parallel_mode` で確認できる。[モデルごとの条件](multi-gpu.md)を参照。

`--max-seq-len N` を明示した場合は縮小せず、必要な KV 容量を確保できなければ起動に失敗する。DP では全レプリカの確定値の最小値を公開する。`--kv-vram-tokens` による RotG4 のホスト退避を使う場合、VRAM 上のトークン数はコンテキスト長の上限にならない。重みや作業領域、指定した VRAM 枠、ホストの退避領域を確保できない場合は、`auto` でも起動できない。

次の指定で従来の BF16 KV、投機なし、32,768 トークンの構成に戻せる。

```bash
./build/shelf-server \
    --model-dir /path/to/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --no-mtp --kv-cache-dtype bf16 --max-seq-len 32768
```

GPU-MCU が自動で有効になると、`SHELF_MCU_MTP=2`、`SHELF_MCU_BATCH_DECODE=1`、`SHELF_MCU_BATCH_MTP=1`、`SHELF_MCU_SHARED_WGP=1` 相当の設定になる。これらを個別に指定すると `SHELF_MCU=0` よりも優先されるため、次の例では個別設定を解除しておく。

```bash
# ヘッドレス環境で GPU-MCU を無効にする
SHELF_MCU=0 ./build/shelf-server \
    --model-dir /path/to/Qwen4-35B-A3B-EXL3-INT8-4bpw

# 画面出力にも使う R9700（32 GiB）で GPU-MCU を試す
# 常駐カーネルによりデスクトップの描画が遅くなる場合がある
SHELF_MCU=1 ./build/shelf-server \
    --model-dir /path/to/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --arena-gib 28
```

## options

`--help` は実用で使う基本オプションだけを表示し、末尾に `--help-all` の案内を出します。`--help-all` は Basic / Advanced / Debug / experimental の 3 段階に全オプションを分類します。以下の表も同じ段階を表示します。

`--prefix-cache-max-entries` は全モデル経路共通の正準名です。`--prefill-chunk` と `--max-num-batched-tokens` は別々の制御です。

<!-- cli:server -->
| tier | option | 説明 |
| --- | --- | --- |
| Basic | `-h, --help` | show Basic options |
| Basic | `--help-all` | show all help tiers |
| Basic | `--model-dir MODEL_DIR` | model directory |
| Basic | `--model MODEL` | model name reported by the API |
| Basic | `--host HOST` | listen address (default 127.0.0.1) |
| Basic | `--port PORT` | listen port (default 8000) |
| Basic | `--api-key API_KEY` | API キー認証を有効にする（環境変数 SHELF_API_KEY より優先） |
| Basic | `--vision` | Qwen4 / Mistral 5 / MuseGlimmer 1.5 の画像入力を有効にする（既定 OFF、SHELF_VISION=1 でも有効化可） |
| Basic | `--no-vision` | Vision を明示的に無効にする（--vision / SHELF_VISION=1 を上書き） |
| Basic | `--vision-device {auto,gpu,cpu}` | Vision 実行場所: auto \| gpu \| cpu（既定 auto、SHELF_VISION_DEVICE も可） |
| Basic | `--compute COMPUTE` | shelf-compute path |
| Basic | `--max-seq-len N\|auto` | max sequence length: auto \| N (default auto: sizes up to 131072 within model limit and available VRAM; PLaMo 3: 2048) |
| Basic | `--max-num-batched-tokens MAX_NUM_BATCHED_TOKENS` | 1ステップのトークン数の上限。executor の行数もこの値から決まる（既定 8192） |
| Basic | `--prefill-chunk PREFILL_CHUNK` | 1 ステップの prefill token 数と executor の行数上限（既定は 8192、Hy4 は 1024） |
| Basic | `--max-concurrent-requests MAX_CONCURRENT_REQUESTS` | max in-flight requests per replica (default 4) |
| Basic | `--inference-budget-tokens INFERENCE_BUDGET_TOKENS` | max generated tokens per request (default 32768) |
| Basic | `--default-presence-penalty DEFAULT_PRESENCE_PENALTY` | default presence_penalty when omitted by client in [-2, 2] (default: 1.5 on Qwen4 / Qwen3.8-Flash-Next, 0.0 on other models) |
| Basic | `--arena-gib N\|auto\|-N` | arena GiB: N - 0.3 (N > 0.3); -N = total VRAM minus (N + 0.3); auto = free VRAM minus 1.125 GiB (default auto) |
| Basic | `--device DEVICE` | comma separated GPU devices, one per rank; when parallel flags are omitted and multiple GPUs are given, automatically selects TP on supported models; otherwise count must match data_parallel * tensor_parallel (default 0; auto-assigned 0..N-1 when --data-parallel > 1) |
| Basic | `--data-parallel N` | number of independent compute replicas routed by prefix affinity and load (default 1) |
| Basic | `--tensor-parallel N` | tensor parallel size: a power of two (1, 2, 4, 8, ...); forwarded to compute (default 1; auto on multi-GPU when omitted) |
| Basic | `--kv-cache-dtype KV_CACHE_DTYPE` | KV cache dtype: auto \| bf16 \| fp8 \| octave \| rotg4[:k4v4\|k5v4][:s16] (default auto; resolved by shelf-compute) |
| Basic | `--page-tokens PAGE_TOKENS` | paged KV page size in tokens (default 16) |
| Basic | `--prefix-cache {0,1}` | enable prefix cache (default 1) |
| Basic | `--mtp` | checkpoint の MTP block を drafter として強制有効化する（既定 auto: shelf-compute が内蔵 MTP 重みと競合設定を判定） |
| Basic | `--no-mtp` | MTP 投機デコードを明示的に無効にする（AR 単独実行・開発比較用） |
| Basic | `--mtp-drafts MTP_DRAFTS` | MTP の draft tokens per round（0 で MTP 無効、1 以上で MTP 強制有効、未指定時は shelf-compute のモデル既定） |
| Basic | `--spec-verify-budget SPEC_VERIFY_BUDGET` | 投機デコード（MTP / DFlash2 / DFly2）のステップ総 Verify 行予算 sum(1 + K_i) <= N（既定 0 = 自動） |
| Advanced | `--placement PLACEMENT` | Hy4 の expert 配置表 |
| Advanced | `--engram-dir ENGRAM_DIR` | Hy4 FP8 Engram のディレクトリ |
| Advanced | `--dfly-dir DFLY_DIR` | Hy4 DFly2 のディレクトリ |
| Advanced | `--dfly-drafts {2,3,4,5}` | Hy4 DFly2 draft tokens per round (default 4) |
| Advanced | `--dfly-adaptive` | adaptively adjust Hy4 DFly2 draft tokens per round |
| Advanced | `--vision-cpu-dtype {auto,fp32,int8,bf16}` | CPU ViT の計算形式: auto \| fp32 \| int8 \| bf16（既定 auto） |
| Advanced | `--kv-pool-tokens KV_POOL_TOKENS` | Hy4 共有 KV ページプールの総 token 容量（未指定時は VRAM から自動算出） |
| Advanced | `--prefill-decode-interval PREFILL_DECODE_INTERVAL` | prefill が N 回連続したら decode を優先する（既定 1、0 で無効） |
| Advanced | `--reasoning-budget-tokens REASONING_BUDGET_TOKENS` | default max thinking tokens per request; 0 disables forced thinking stop (default 0; values 1..4095 are deprecated) |
| Advanced | `--answer-reserve-tokens ANSWER_RESERVE_TOKENS` | default answer token reserve kept when a thinking budget is active (default 2048) |
| Advanced | `--reasoning-close-mode {soft,hard}` | how to close thinking at reasoning_budget_tokens: soft or hard (default soft) |
| Advanced | `--mtp-kv-cache-dtype MTP_KV_CACHE_DTYPE` | Mistral 5 MTP KV cache dtype: auto \| bf16 \| fp8 \| rotg4[:k4v4\|k5v4][:s16] |
| Advanced | `--kv-vram-tokens KV_VRAM_TOKENS` | cap RotG4 VRAM KV tokens and offload older pages to Host L2 (default 0) |
| Advanced | `--kv-l2-cache-mb KV_L2_CACHE_MB` | persistent far VRAM 8-way LRU cache for L2 Host KV: auto \| 0 \| N (default auto) |
| Advanced | `--kv-tier-dir KV_TIER_DIR` | optional L2/L3 kv-tier NVMe cache directory (default disabled) |
| Advanced | `--working-set-reserve-gib WORKING_SET_RESERVE_GIB` | arena headroom kept free for the working set (0 = size it from the row bucket, default 0) |
| Advanced | `--rope-factor {auto,1,2,4}` | static YaRN rope factor forwarded to compute (default auto) |
| Advanced | `--prefix-cache-max-entries auto\|N` | ホストに保存する prefix checkpoint 数: auto \| 1..65535（既定 auto、Mistral 5 の auto は 128） |
| Advanced | `--prefix-cache-policy {geometric,keep-all,tip-only}` | prefix checkpoint retention policy: geometric \| keep-all \| tip-only (default geometric) |
| Advanced | `--prefix-cache-save-interval PREFIX_CACHE_SAVE_INTERVAL` | periodic prefix checkpoint spacing in tokens; 0 disables periodic checkpoints (default 4096) |
| Advanced | `--dflash2-model-dir DFLASH2_MODEL_DIR` | DFlash2 draft model directory (enables speculative decoding) |
| Advanced | `--dflash2-drafts DFLASH2_DRAFTS` | speculative draft tokens per round (default: model default resolved by shelf-compute) |
| Advanced | `--dflash2-tree-budget N\|auto` | tree verify rows: auto uses 10 for one decoding request if speculative, 8 otherwise (default 0; 0 disables) |
| Advanced | `--dflash2-adaptive` | 要求ごとの DFlash2 受理率と並列度コストに応じてドラフト数を調整する（既定 ON） |
| Advanced | `--no-dflash2-adaptive` | DFlash2 の動的ドラフト数調整を無効化し固定幅で実行する |
| Advanced | `--dflash2-max-sessions DFLASH2_MAX_SESSIONS` | requests that may speculate at once; the rest decode without speculation (0 = min(--max-concurrent-requests, 8)) |
| Advanced | `--spec-budget-policy {auto,concentrate,balanced}` | Verify 行予算の割当ポリシー: auto \| concentrate \| balanced（既定 auto） |
| Advanced | `--ngram-cache` | MTP や DFlash2 と併用せず、オンライン N-gram 単独で投機する |
| Advanced | `--ngram` | online n-gram / suffix 投機的デコードを有効にする（単一 GPU の MTP 時は既定有効） |
| Advanced | `--no-ngram` | online n-gram ハイブリッド投機を無効にする |
| Advanced | `--moe-cpu` | EXL3 のコールドエキスパートを CPU で実行する |
| Advanced | `--moe-host-experts MOE_HOST_EXPERTS` | 層あたり host に退避する routed expert 数（default 0） |
| Advanced | `--logit-bias-file LOGIT_BIAS_FILE` | トークン単位のカスタムロジットバイアスファイル（テキスト `id:bias` または JSON オブジェクト、-100 以下で禁止） |
| Advanced | `--sidecar-v7-weights SIDECAR_V7_WEIGHTS` | MuseGlimmer SidecarV7 の 122KB 重みファイル（.sfsv6、既定 OFF） |
| Advanced | `--sidecar-v7-qsa SIDECAR_V7_QSA` | MuseGlimmer SidecarV7 の QSA v2 インデクサ重みファイル（.sfqsa、既定 ON・自動検出） |
| Advanced | `--no-sidecar-v7-qsa` | MuseGlimmer QSA v2 疎アテンションの既定自動有効化を無効化 |
| Advanced | `--sidecar-v7-profile {observe,default,harness_guard,experimental}` | SidecarV7 制御プロファイル: observe/default/harness_guard（既定: 無介入観測＋abstain ガードのみ、動的ループ/神経修飾/ロールバック OFF） \| experimental（動的ループ・神経修飾・分岐を明示有効化） |
| Advanced | `--sidecar-v7-qsa-budget SIDECAR_V7_QSA_BUDGET` | QSA 遠距離ブロック予算（4 トークン/ブロック、既定 512 = 2048 tok） |
| Advanced | `--sidecar-v7-qsa-fallback-th SIDECAR_V7_QSA_FALLBACK_TH` | QSA 層別 GA ロールバック閾値（Top-K 質量比、既定 0.88） |
| Advanced | `--sidecar-v7-qsa-pin-recent SIDECAR_V7_QSA_PIN_RECENT` | QSA 生成ウィンドウの直近ピン留めトークン数（既定 2048、0 で最小 512） |
| Advanced | `--sidecar-v7-qsa-sparse-prefill` | QSA ガイド付き Sparse Prefill を有効化（既定 ON） |
| Advanced | `--no-sidecar-v7-qsa-sparse-prefill` | QSA ガイド付き Sparse Prefill を無効化 |
| Advanced | `--sidecar-v7-shallow-ple SIDECAR_V7_SHALLOW_PLE` | Phase 3 浅層 Mip0/Mip1 PLE テーブル（.sfmp、既定 ON・自動検出） |
| Advanced | `--no-sidecar-v7-shallow-ple` | Phase 3 浅層 PLE の既定自動有効化を無効化 |
| Advanced | `--sidecar-v7-loop-lora SIDECAR_V7_LOOP_LORA` | Layer 24-36 層内分散 Loop-LoRA 重みファイル（.sflr、--sidecar-v7-profile experimental 時のみ有効） |
| Advanced | `--sidecar-v7-sleep-lora SIDECAR_V7_SLEEP_LORA` | L2 意味・手順記憶 SwiGLU-LoRA 重みファイル（.sflr、既定 ON・自動検出） |
| Advanced | `--no-sidecar-v7-sleep-lora` | L2 睡眠 SwiGLU-LoRA の既定自動有効化を無効化 |
| Advanced | `--sidecar-v7-dflash-lora SIDECAR_V7_DFLASH_LORA` | DFlash-2 オンライン追従 SwiGLU-LoRA 重みファイル（.sfdl、既定 OFF） |
| Advanced | `--sidecar-v7-dstreamer SIDECAR_V7_DSTREAMER` | MuseGlimmer モデル内蔵 DStreamer 重みファイル（.sfds、既定 OFF） |
| Advanced | `--sidecar-v7-data-dir SIDECAR_V7_DATA_DIR` | SidecarV7 継続学習のデータ基底ディレクトリ（既定: <model_dir>/.shelf_sidecar） |
| Advanced | `--sidecar-v7-telemetry-dir SIDECAR_V7_TELEMETRY_DIR` | オンライン・睡眠継続学習用の軽量テレメトリ書出しディレクトリ（既定 ON: <data_dir>/telemetry） |
| Advanced | `--no-sidecar-v7-telemetry` | オンライン・睡眠継続学習用のテレメトリ書出しを無効化 |
| Advanced | `--sidecar-v7-online-train` | オンライン・睡眠継続学習ワーカーを空き GPU で自動起動する（既定 ON） |
| Advanced | `--no-sidecar-v7-online-train` | オンライン・睡眠継続学習ワーカーの自動起動を無効化 |
| Advanced | `--sidecar-v7-train-gpus SIDECAR_V7_TRAIN_GPUS` | オンライン・睡眠継続学習へ割り当てる GPU 番号（カンマ区切り、未指定時は推論未使用 GPU を自動選択） |
| Advanced | `--sidecar-v7-train-poll-sec SIDECAR_V7_TRAIN_POLL_SEC` | オンライン・睡眠継続学習ワーカーのポーリング間隔（秒、既定 30.0） |
| Advanced | `--sidecar-v7-sleep-idle-sec SIDECAR_V7_SLEEP_IDLE_SEC` | 深層睡眠学習（後半 4 層 SwiGLU-LoRA .sflr）を自動開始するアイドル秒数（既定 300.0） |
| Advanced | `--sidecar-v7-sleep-interval-sec SIDECAR_V7_SLEEP_INTERVAL_SEC` | 新規概念・ルール蓄積時に深層睡眠学習を定期実行する最大間隔秒（既定 3600.0） |
| Advanced | `--muse-stop-to-answer` | MuseGlimmer の思考自動停止・回答橋渡し（StopToAnswer）を有効化 |
| Advanced | `--no-muse-stop-to-answer` | MuseGlimmer の StopToAnswer を無効化 |
| Advanced | `--muse-rollback` | MuseGlimmer の Anchor 巻き戻し分岐（ROLLBACK、既定 OFF）を有効化 |
| Advanced | `--muse-kv-fork` | MuseGlimmer TP=1/TP=2 難問並列探索（B=2 非対称 KV-Fork + S0-2_mass）を有効化（既定 ON） |
| Advanced | `--no-muse-kv-fork` | MuseGlimmer 難問並列探索（KV-Fork）の既定自動有効化を無効化 |
| Advanced | `--muse-kv-fork-step MUSE_KV_FORK_STEP` | MuseGlimmer 難問並列探索の分岐・NoPE 結晶化発火ステップ数（既定 2400） |
| Advanced | `--kv-bank KV_BANK` | MuseGlimmer NoPE Global 13 層 長期 KV バンクファイル（.sfkvbank、既定 ON: <data_dir>/work/memory.sfkvbank） |
| Advanced | `--no-kv-bank` | MuseGlimmer 長期 KV バンク（.sfkvbank）の既定自動有効化を無効化 |
| Advanced | `--kv-bank-auto-capture` | ユーザー発話の情報提供ターンを自動的に .sfkvbank へ記録する（既定 ON） |
| Advanced | `--no-kv-bank-auto-capture` | KV バンクの自動記録を無効化（既存バンクの検索マウントのみ継続） |
| Advanced | `--kv-bank-top-k KV_BANK_TOP_K` | KV バンク検索でマウントする最大チャンク数（既定 4） |
| Advanced | `--kv-bank-min-score KV_BANK_MIN_SCORE` | KV バンクのゼロ発火ゲート閾値（既定 1.25、未満時はアンマウントでベースライン一致） |
| Advanced | `--kv-bank-max-mount-pages KV_BANK_MAX_MOUNT_PAGES` | 1 リクエストで VRAM へマウントする最大 KV ページ数（既定 64 = 1024 tok） |
| Advanced | `--kv-bank-max-pages KV_BANK_MAX_PAGES` | KV バンク自動コンパクションの上限ページ数（既定 4096 = 65536 tok） |
| Advanced | `--sidecar-v5 SIDECAR_V5` | Inkling-2 GPU-MCU サイドカー v5 重みファイル（.bin、既定 OFF） |
| Advanced | `--sidecar-config SIDECAR_CONFIG` | Inkling-2 GPU-MCU サイドカー v5 設定 JSON（--sidecar-v5 と併用） |
| Debug / experimental | `--ja-langmix-guard` | `post-</think>` の日本語他言語混入抑止ガードを有効にする（既定 off） |
<!-- /cli:server -->

不正な値は起動時に拒否される。`--max-concurrent-requests` / `--max-seq-len` /
`--inference-budget-tokens` / `--page-tokens` / `--dflash2-drafts` は 1 以上である。
`--arena-gib auto` は compute と同じ memory plan を compute 側の stderr に出す。
DFlash2 で TP=1・draft 数 7 以外の場合、tree budget の省略時は警告を出して
chain を使う。auto で stochastic sampling を使う request は通常 decode する。

### prefix cache

prefix cache は常に有効である。active KV pool の物理 page を refcount 付きで共有し、
save は page を登録するだけ、restore は block table に page を map するだけで、
KV のコピーも shadow pool も作らない。cache は KV pool の全 page を追跡できるため、
`--max-seq-len` を削って prefix cache の領域を作る必要はない。

モデル固有の GDN state と DFlash2 ring だけは shadow slot を持つ。
Qwen3.8-27B / TP=2 / DFlash2 ではこの予約は約 0.45 GiB/rank である。
起動時に compute の stderr に出る `MEMORY_PLAN tp prefix cache` で確認する。

DFlash2 の単一 GPU 実行では、cache miss の非整列 prompt に対し、入力の prefix を
保存するため追加の prefill を行う場合がある。その場合は最初の token までの時間と
一時 KV 使用量が増える。境界が 1024 token を超える場合、prefix hit の場合、または
TP の場合はこの追加保存を行わず、自然な prefill 終端が page 境界と重なったときに保存する。

## 推論予算

request 1 個あたりの生成予算（推論予算）は `--inference-budget-tokens`（default 32768）である。

- client が `max_completion_tokens` / `max_tokens` を指定した場合、その値と推論予算の
  小さい方が生成上限になる。予算を超える指定は 400 ではなく clamp される。
- 未指定の場合は推論予算そのものが上限になる。
- prompt の token 数が 262144 を超える request は、
  予算が 65536 に拡大される。
  判定基準は当該 request の prompt token 数であり、会話の履歴や server 全体の占有ではない。
  この段階が発火するには `--max-seq-len` が 262144 より大きいことが
  必要である（`--max-seq-len 262144` では prompt が閾値を超えられない）。
- 既定では暗黙の思考強制終了を行わない（`--reasoning-budget-tokens 0`）。モデルは `max_tokens` / `--inference-budget-tokens` の範囲内で自然に `</think>` を閉じる。過思考ループの抑止には `presence_penalty`（Qwen4-35B-A3B・Qwen3.8-Flash-Next は思考中の既定値が `1.5`、回答時は `0.0`）を推奨する。
- 明示的に思考上限を設ける場合は、CLI の `--reasoning-budget-tokens N`（またはリクエスト単位の `reasoning_budget_tokens`）と独立した回答予約枠 `--answer-reserve-tokens M`（既定 `2048`、またはリクエスト単位の `answer_reserve_tokens`）を指定する。
- 回答枠を予約した場合、思考・終了列・回答の合計が生成上限に収まるよう思考予算を切り詰める。まとめフレーズが入らない場合は単一の終了トークンを使う。予約枠の指定を省略した場合、既定値を生成上限の半分までに制限する。思考と終了に各 1 トークンを残せないほど予約枠が大きい場合は、予約枠も縮小する。
- 思考予算に到達した際の終了方式は `--reasoning-close-mode soft|hard`（またはリクエスト単位の `reasoning_close_mode`、既定 `"soft"`）で選ぶ。`"soft"` ではエンジン内で短いまとめフレーズ＋`</think>` を追加プロンプト再 prefill なしで KV 状態へ逐次注入し、唐突な単一 `</think>` 切断（`"hard"`）による回答精度低下を防ぐ。
- `4096` 未満の短い思考予算（`1..4095`）は推論精度を大きく劣化させるため非推奨である（`--reasoning-budget-tokens 1..4095` 指定時は起動時に警告を出力する）。思考短縮には `presence_penalty` と `soft_close`（`>= 4096`）の併用を推奨する。
- 旧 Chat Completions 拡張の `reserve_answer_tokens` は後方互換のため引き続き受理する（非推奨）。リクエストの `reasoning_budget_tokens` が優先される。これを省略すると、`false` でサーバーの思考予算を無効化できる。サーバーの思考予算が 0 で `true` だけを指定した場合、回答予約枠はサーバー既定値と `2048` の大きい方になり、生成上限がその枠を超える場合にだけ強制終了を有効にする。
- 生成上限は `--max-seq-len` から prompt を引いた残りでも上限を受ける。

細部は [../developer/reasoning.md](../developer/reasoning.md) と
[../developer/stop_conditions.md](../developer/stop_conditions.md) を参照。

## DFlash2 speculative decoding

`--dflash2-model-dir` を指定すると DFlash2 を有効化する。詳細は
[../developer/dflash2.md](../developer/dflash2.md) を参照。

指定時の挙動:

- `--max-concurrent-requests` は指定値を尊重する。DFlash2 でも複数 request を受付できる。
  KV の物理容量は起動時に arena の余りから確定し、request ごとに拡張しない。
  KV admission は通常 decode と同じ KV Banker が行うため、不足時は一部の request が
  Queued になり、Active の完了後に admission される。
- tool calling / sampling / cancel は DFlash2 経路でも利用できる。
- DFlash2 有効時は既定で適応制御（`--dflash2-adaptive`）が ON になり、要求ごとの継続率と並列度コストから検証幅を決める（`--no-dflash2-adaptive` で適応制御を止めても、行予算は適用される）。
  検証の行予算（Qwen4 ROTG4 自動予算は最大 64 行）の範囲で、`c = 1` は `--dflash2-drafts` の解決値まで、`c = 2..4` は最大 `3`、`c >= 5` は最大 `2` に制限する。自動予算が 64 行かつ配分方式が `auto` のとき、`c >= 22` で通常デコードに移る。適応制御対象の要求が終了すると stderr に
  `DFLASH2_ADAPTIVE_SESSION` が出る。`request_id` で stdio の `done` と対応付けられる。
  受理率の低下で通常デコードに移ったまま終了した要求にも、`speculative_stats` に `final_k=0` と観測結果を返す。各フィールドの意味は [compute の DFlash2 設定](compute.md) を参照。
- `--prefill-decode-interval N` は prefill が `N` 回続いた時点で、実行可能な decode 要求を次のバッチで優先する。既定は `1` で、`0` を指定すると無効になる。
- verify は単一 request を含め既定で lossy chunk を使うため、非投機 greedy と
  生成列が一致しない場合がある。

TP 数にかかわらず、drafter の block size が 8 または 16、sliding window が 256 以上の場合、prefill の
context 構築は既定で最大 256 行ずつ処理する。上記の drafter 条件を満たさない場合は従来の処理に戻る。

Qwen3.8-27B-DFlash2、同時 request 1 件では追加 scratch は 16.953 MiB。KV の自動予算は
その分減るため、収容できる context の上限も下がる。実際の容量は起動 log の
`KV budget` で確認する。測定では長い prompt の TTFT が短縮した一方、入力によっては
平均受理数が低下した。行数による数値差と測定結果は
[性能記録](../perf/dflash2-prefill-rows-default.md)を参照。

```bash
./build/shelf-server \
    --model-dir models/Qwen3.8-27B-FP8 \
    --dflash2-model-dir models/Qwen3.8-27B-DFlash2 \
    --port 8123 \
    --device 0 \
    --arena-gib auto \
    --max-seq-len 4096 \
    --kv-cache-dtype fp8
```

## MTP speculative decoding

内蔵 MTP block（`mtp.*`）を持つ対応モデルでは、競合する投機オプション（`--dflash2-model-dir` / `--dfly-dir` / `--ngram` 単独）や非対応構成がなければ起動時に自動有効化される。Qwen3.5 系の Dense はレプリカごとに単一 GPU の場合に限り自動有効化する。明示的に有効化する場合は `--mtp`、MTP だけを無効にする場合は `--no-mtp` を指定する。`--mtp` と `--dflash2-model-dir` は排他的である。

- server の MTP は複数 request を同時に保持する。dense など QSA / PLE を持たない
  target は active な request の verify を 4 request / 32 行ずつの chunk にまとめて
  実行する。Qwen4Exp は同じ深さのドラフトをまとめて生成する。エキスパートをホストに退避すると、
  候補を 1 行ずつ直列検証する。
  `--max-concurrent-requests` が同時に保持する request 数の上限である。
- qwen4exp で `--tensor-parallel` を使うときは、MTP block を全 rank に分割し、
  drafter は target の語彙分割 lm_head を共用する。routed expert も TP で行列分割されるため、EXL3 INT8 では
  local の N / K が 128 の倍数になる checkpoint だけが TP>1 で起動できる。
- MTP も prefix cache を使う。target に加えて MTP drafter の KV ring と hidden /
  position を保存・復元する。`restored_tokens` に復元数が出る。checkpoint 間隔は
  `--prefix-cache-save-interval` で調整できる。
- tool calling / sampling / cancel は MTP 経路でも利用できる。cancel は prefill 中なら
  次の chunk 境界、生成中なら次の spec round で反映される。
- 思考予算（`reasoning_budget_tokens`）に達すると、次の生成位置に指定の `reasoning_close_token` を置く。
- `--mtp-drafts` の基本値は MTP が 1 層の Qwen4 で 2、それ以外で 4。
  1 層の Qwen4 では単一 GPU の自律ループが 1 要求を処理するとき、検証予算が自動または 5 行以上なら
  最大 4 ドラフトの Dyn-K を使う。同時に複数の要求を処理するときは基本値の 2 に戻る。
  `/v1/meta` の `c1_auto_drafts` と `c1_dyn_k` は起動設定を表し、実際の適用には GPU と要求が
  [自律ループの条件](compute.md) を満たす必要がある。`--mtp-drafts 2` で自動切り替えを無効にできる。
- エキスパートを退避しない場合は既定で融合検証を使う。候補のスコアが近いと、通常生成と
  選択する ID が異なる場合がある。
  詳細は [../developer/mtp.md](../developer/mtp.md) を参照する。

```bash
./build/shelf-server \
    --model-dir models/Qwen3.8-27B-exl3 \
    --mtp --mtp-drafts 4 \
    --device 0,1 --tensor-parallel 2 \
    --max-seq-len 524288 --rope-factor 2 \
    --kv-cache-dtype fp8 \
    --port 8123
```

## 使い方

### chat completions

`enable_thinking` はトップレベルにも指定できる。`chat_template_kwargs.enable_thinking` と両方を指定する場合は同じ真偽値を使う。値が異なると HTTP 400 を返す。トップレベルの `null` は省略と同じ扱いで、両方を省略した場合の既定値は `true` である。

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "shelf",
    "messages": [
      {"role": "user", "content": "Hello"}
    ],
    "temperature": 0,
    "max_tokens": 32
  }'
```

`ignore_eos: true` を指定すると、停止トークンが生成されても生成を継続し、
`max_tokens` に達した時点で `finish_reason: "length"` として終了する。
既定は `false` で、従来どおり停止トークンで `finish_reason: "stop"` になる。
ストリーミングと `/v1/responses` でも同じ値が compute 側へ転送される。JSON Schema または strict tool を使う要求で `ignore_eos: true` を指定すると、HTTP 400 を返す。

### streaming

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "shelf",
    "messages": [
      {"role": "user", "content": "Hello"}
    ],
    "stream": true,
    "temperature": 0,
    "max_tokens": 32
  }'
```

末尾に `data: [DONE]` が出る。stream chunk を連結した文字列は、同じ request の非 stream 結果と一致する。

`stream_options: {"include_usage": true}` を付けると、`[DONE]` の直前に
`choices: []` の usage チャンクが 1 つ追加される。usage は
`prompt_tokens` / `completion_tokens` / `total_tokens` と、prefix cache 復元量を
`prompt_tokens_details.cached_tokens` で返す。`stream_options` を付けない stream では
usage チャンクは出ない。OpenCode と DeepSeek Harness は既定で `include_usage` を送るため、
付けなくても両者には届く。

usage チャンクの例:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion.chunk",
  "created": 1780000000,
  "model": "shelf",
  "choices": [],
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 8,
    "total_tokens": 20,
    "prompt_tokens_details": {"cached_tokens": 0}
  }
}
```

### health / readiness

`GET /health` は稼働中の compute レプリカが 1 つ以上あれば HTTP 200（`{"status": "ok", "healthy": true, "ready": true}`）を返し、全レプリカが停止していれば HTTP 503 を返す。`--data-parallel N`（`N > 1`）指定時は、これに加えて `data_parallel`、`healthy_replicas`、および各レプリカの負荷・Prefix ヒット数・稼働状態を含む `replicas` 配列を返す。

`GET /readiness` は稼働中の compute プロセスが存在すれば `{"ready": true}` を返す。
生存していない場合は `{"ready": false}` を status 503 で返す。
Kubernetes の readiness probe などに使う。

### マルチレプリカ Data Parallel（`--data-parallel`）

複数の GPU で独立した `shelf-compute` レプリカを並列起動し、単一の HTTP エンドポイントから
Prefix アフィニティ＋最小負荷ルーティングで振り分ける。

- `--device` の GPU 数は `data_parallel * tensor_parallel` と一致させる（重複不可）。`--data-parallel > 1` で `--device` を省略すると `0..N-1` を自動割り当てする。
- デバイスは先頭から連続するグループに分割されるため、PCIe スイッチ局所性を維持できる。例: `--data-parallel 2 --tensor-parallel 2 --device 0,1,2,3` ではレプリカ 0 が `0,1`、レプリカ 1 が `2,3` を担当する。
- `--max-concurrent-requests` は **1 レプリカあたり** の同時実行上限であり、クラスタ全体の上限は `data_parallel * max_concurrent_requests` である。
- `--spec-verify-budget` と `--spec-budget-policy` は全レプリカに同じ値を渡す。行予算と自動 AR 切り替えの並列数はレプリカごとに計算する。要求数が行予算を上回る場合も各要求のアンカーは 1 行を使い、ドラフトの割り当ては 0 になる。
- 各リクエストのトークン列から先頭ブロック単位のハッシュを計算し、最長一致 Prefix を持つ健全レプリカへ優先ルーティングする（飽和時や負荷偏り時は最小負荷の健全レプリカへ自動退避する）。
- Linux 環境では `--data-parallel > 1` 起動時に匿名 `memfd` を介して PLE テーブルの物理ページをレプリカ間で共有する。共有できない場合は各レプリカが通常の読み込み経路を使う。

```bash
./build/shelf-server \
    --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --data-parallel 2 --tensor-parallel 2 --device 0,1,2,3 \
    --kv-cache-dtype rotg4:k4v4 --max-seq-len 524288 \
    --max-concurrent-requests 32 --max-num-batched-tokens 2048 --prefill-chunk 2048 \
    --mtp --mtp-drafts 2 --prefix-cache 1 --port 8123
```

### metadata

`GET /v1/meta` は server が起動オプションから持つ正本値と、現在の in-flight 状態を返す。
`limit.context`（OpenCode）や `contextWindow`（DeepSeek Harness）を
`--max-seq-len` と一致させる際の照合元として使う。`kv_cache` のページ数と token 数は
arena、model、prefix cache の設定に依存する。以下は Qwen4 の例である。

```bash
curl http://127.0.0.1:8000/v1/meta
```

```json
{
  "model": "shelf",
  "max_seq_len": 131072,
  "max_seq_len_mode": "auto",
  "max_concurrent_requests": 4,
  "inference_budget": {
    "tokens": 32768,
    "large_context_tokens": 262144,
    "large_context_inference_budget_tokens": 65536,
    "reasoning_budget_tokens": 0,
    "answer_reserve_tokens": 0,
    "thinking_budget_tokens": 0,
    "reasoning_close_mode": "soft"
  },
  "sampling": {
    "default_presence_penalty": 1.5,
    "default_post_thinking_presence_penalty": 0.0
  },
  "arena_gib": "auto",
  "device": "0",
  "tensor_parallel": 1,
  "kv_cache_dtype": "rotg4:k4v4",
  "kv_cache_dtype_mode": "auto",
  "working_set_reserve_gib": 0,
  "speculative": {"method": "mtp", "drafts": 4, "ngram": true},
  "speculative_mode": "auto",
  "prefix_cache": true,
  "inflight": 0,
  "queued": 0,
  "kv_cache": {
    "page_tokens": 16,
    "total_pages": 8193,
    "used_pages": 0,
    "free_pages": 8193,
    "capacity_tokens": 131088,
    "free_tokens": 131088,
    "active_requests": 0,
    "queued_requests": 0,
    "banker_safe": true,
    "overcommit_pages": 0,
    "stale": false
  }
}
```

| フィールド | 意味 |
| --- | --- |
| `model` | `--model` で報告する model 名 |
| `max_seq_len` / `max_seq_len_mode` | 解決済みのコンテキスト上限（`--max-seq-len`）と解決モード（`"auto"` または `"explicit"`） |
| `max_concurrent_requests` | `--max-concurrent-requests`。最大 in-flight 数 |
| `inference_budget` | 推論予算。`tokens`（`--inference-budget-tokens`）、`large_context_tokens`、`large_context_inference_budget_tokens`、`reasoning_budget_tokens` / `answer_reserve_tokens` / `thinking_budget_tokens` / `reasoning_close_mode` |
| `sampling` | サーバー既定の `default_presence_penalty`（Qwen4・Qwen3.8-Flash-Next は `1.5`、その他は `0.0`）および思考終了後の `default_post_thinking_presence_penalty` |
| `arena_gib` | `--arena-gib`（`"auto"` または数値 GiB） |
| `device` / `tensor_parallel` | `--device` / `--tensor-parallel` |
| `kv_cache_dtype` / `kv_cache_dtype_mode` | 解決済みの KV cache dtype と解決モード（`"auto"` または `"explicit"`） |
| `mtp_kv_cache_dtype` | Mistral 5 で確保した MTP KV 形式。MTP 未ロード時は `disabled` |
| `spec_verify_budget` / `spec_budget_policy` | Mistral 5 のレプリカごとの検証行予算（0 は自動）と割り当て方針 |
| `working_set_reserve_gib` | `--working-set-reserve-gib` |
| `speculative` / `speculative_mode` | 有効時の drafter（`{"method": "mtp", "drafts": 2, "ngram": true}`・`{"method": "dflash2", "drafts": 7}`・`{"method": "dfly2", "drafts": 4, "adaptive": false}`・`{"method": "ngram", "drafts": 15}` 等、無効時は `null`）と解決モード（`"auto"` または `"explicit"`） |
| `reasoning` | reasoning の既定（`enabled` / `default_reasoning_effort` / `default_reasoning_budget_tokens` / `default_answer_reserve_tokens` / `default_reasoning_close_mode` / `soft_close_tokens`）と、API が受理する別名を含む `reasoning_efforts` |
| `prefix_cache` | compute の `capabilities.prefix_cache` |
| `inflight` | 現在 generate 中の request 数 |
| `queued` | in-flight 上限待ちの request 数（compute 内部の KV admission は含まない） |
| `kv_cache` | compute の KV 使用量。page 単位の実測値。取得できないときは `null` |

`kv_cache` は compute の `stats` op を 1 回問い合わせた結果である。page 単位で丸めているため
`free_tokens` は「あと何 token 受け付けられるか」の上限ではなく、空き page を token に換算した値である。

| `kv_cache` のフィールド | 意味 |
| --- | --- |
| `page_tokens` | KV page の token 数（`--page-tokens`） |
| `total_pages` / `used_pages` / `free_pages` | 物理 KV page の総数・使用中・空き |
| `capacity_tokens` / `free_tokens` | page を token に換算した容量と空き |
| `active_requests` | KV を確保済みで decode 中の request 数 |
| `queued_requests` | compute に submit 済みで、sequence slot または KV admission を待つ request 数 |
| `banker_safe` | KV Banker の不変条件を満たしているか |
| `overcommit_pages` | active request の最大要求が物理 page を超えた量（通常は 0） |
| `stale` | 直近に取得した値を返しているか。最新の取得に失敗したとき `true` |

`kv_cache` は HTTP 応答を待たせないよう短い timeout で取得する。compute が prefill 中などで
間に合わない場合は、直近に取得できた値を `stale: true` として返す。直近値も無い場合は
`null` を返し、server の起動オプション由来のフィールドはそのまま返す。

### client の context 設定

`/v1/meta` の `max_seq_len` が正本である。クライアント側の context 上限を次の 2 箇所で揃える。

- OpenCode: `opencode.json` の `providers.shelf.models.shelf.limit.context`
- DeepSeek Harness: `cordis.patch.yml` の `llm-pi-ai` にある `shelf` provider の
  model entry の `contextWindow`（出力上限は `maxTokens`。OpenCode の `limit.output` と揃える）

32 GiB の GPU 1 枚では 27B の FP8 重みに KV を足せないため、131072 token を配るときは
TP=2 と FP8 KV を使う。

```bash
./build/shelf-server \
    --model-dir models/Qwen3.8-27B-FP8 \
    --tensor-parallel 2 --device 2,3 --port 8123 \
    --kv-cache-dtype fp8 --max-seq-len 131072
```

起動後に `curl -s http://127.0.0.1:8123/v1/meta` で `max_seq_len` を確認し、両クライアントの
値をその値へ合わせる。`--max-seq-len` を変えたらクライアント側も同じ値に更新する。

### sampling

受け付ける request parameter:

```text
model / messages / stream
stream_options（include_usage のみ）
max_tokens / max_completion_tokens（両方指定で値が異なる場合は reject）
temperature / top_p / min_p / top_k / presence_penalty / seed / post_thinking / stop
tools / tool_choice
reasoning_effort（low / medium / xhigh、Qwen4 は high も可）
reasoning_budget_tokens / answer_reserve_tokens / reasoning_close_mode（soft / hard）
chat_template_kwargs（enable_thinking / preserve_thinking）
n=1 / frequency_penalty=0
```

`stop` は非空文字列または 1〜4 個の非空文字列の配列を受理する。最初に一致した文字列より前の `content` を返し、生成を cancel して `finish_reason="stop"` とする。stream では一致しうる末尾を保留する。`reasoning_content` と、tools を指定した場合の tool call の markup・引数には適用せず、tool call の前後をまたぐ一致も扱わない。stop の一致時の `completion_tokens` は一致までにサーバが受信した生成 token 数であり、非表示の stop や reasoning を含む。cancel 前に compute が先行生成した token は含まれない場合がある。prefix cache の hit 数は cancel 時には返らない。

Chat では `user`、`metadata`、`service_tier`、`parallel_tool_calls=true` を受理するが、使用しない。`store` は `false` のみ受理し、`true` は拒否する。`frequency_penalty` は未指定または 0 のみ受理する。`presence_penalty` は `[-2.0, 2.0]` の有限数値を受理し、当該リクエストの生成済みトークン（プロンプトは対象外）のロジットから `presence_penalty` を減算する（Hy4-flash では非 0 を HTTP 400 で拒否する）。省略または `null` 時の既定は **Qwen4・Qwen3.8-Flash-Next 系統で `1.5`、その他のモデルで `0.0`**（`--default-presence-penalty` でサーバー全体を上書き可能）であり、リクエストで `presence_penalty: 0.0` を明示指定した場合は常に `0.0` となる。

`top_k` / `min_p` / `post_thinking` は Shelf extension である。指定がない値の既定は
`temperature=0`（greedy）/ `top_p=1.0` / `min_p=0.0` / `top_k=0` である。`temperature=0` でも、最大値のトークンを選ぶ前に `presence_penalty` を適用する。`presence_penalty` のサーバー既定が非 0（Qwen4 既定 `1.5` 等）かつ thinking 有効時にクライアントが `presence_penalty` および `post_thinking.presence_penalty` を明示指定していない場合、サーバーは回答フェーズの精度劣化（数式記号・変数・コード識別子の再利用阻害）を防ぐため自動的に `post_thinking.presence_penalty=0.0` を適用する。クライアントが `presence_penalty` または `post_thinking.presence_penalty` を明示指定した場合は通常の継承・上書き規則に従う。`seed` を省略または `null` にした場合はリクエストごとにランダムな 63-bit 正整数（`1`〜`2^63 - 1`）を自動発行する（`seed=0` を含む有効整数を明示指定した場合はその値をそのまま使用する）。

`post_thinking` を指定すると、思考終了トークン（`</think>`）確定後の回答フェーズのみサンプリングパラメータを上書きする（`temperature` / `top_p` / `min_p` / `presence_penalty` / `top_k` のうち 1 項目以上を指定、省略項目と `seed` はベース設定を継承）。`chat_template_kwargs.enable_thinking=false` との併用、非 reasoning モデル、単一 close token を持たないモデル、および Hy4-flash では HTTP 400 で拒否する。境界契約の詳細は [../developer/sampling.md](../developer/sampling.md#思考終了後のサンプリング) を参照。

```json
{
  "model": "shelf",
  "messages": [{"role": "user", "content": "2+2は？"}],
  "temperature": 1.0,
  "top_p": 0.95,
  "top_k": 20,
  "post_thinking": {"temperature": 0.6}
}
```

### reasoning（thinking）

Qwen3.8 の thinking は**既定で有効**である。生成した思考は
`message.reasoning_content`（stream では `delta.reasoning_content`）で返り、
回答は `content` に分離される。

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "shelf",
    "messages": [{"role": "user", "content": "12と19を足すと？"}],
    "reasoning_effort": "xhigh",
    "temperature": 0,
    "max_completion_tokens": 1024
  }'
```

```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "reasoning_content": "12 + 19 を計算する。10 + 10 = 20、2 + 9 = 11、合計 31。",
      "content": "31"
    },
    "finish_reason": "stop"
  }]
}
```

streaming では `delta.reasoning_content` の chunk が続いたあと、境界を越えると
`delta.content` の chunk に切り替わる。1 つの chunk に両方は入らない。

```text
data: {"choices":[{"delta":{"reasoning_content":"12 + 19 を"}}]}
data: {"choices":[{"delta":{"reasoning_content":"計算する。"}}]}
data: {"choices":[{"delta":{"content":"31"}}]}
data: {"choices":[{"delta":{},"finish_reason":"stop"}]}
```

| parameter | 既定 | 意味 |
| --- | --- | --- |
| `reasoning_effort` | `"xhigh"` | `low` / `medium` / `xhigh`（Qwen4 は `high` も可）。それ以外は HTTP 400 |
| `reasoning_budget_tokens` | `0`（無制限） | 思考の最大トークン数（`0` で強制終了なし、`4096` 未満は非推奨） |
| `answer_reserve_tokens` | `2048` | `reasoning_budget_tokens > 0` 時に回答用に独立確保するトークン枠 |
| `reasoning_close_mode` | `"soft"` | 思考予算到達時の終了方式（`"soft"` = エンジン内まとめフレーズ注入＋`</think>`、`"hard"` = 単一 `</think>` 置換） |
| `chat_template_kwargs.enable_thinking` | `true` | `false` で thinking 無効（回答のみ） |
| `chat_template_kwargs.preserve_thinking` | `true` | 履歴の reasoning を Prompt に含めるか |

- thinking を無効にする場合、`reasoning_effort` および `reasoning_budget_tokens > 0` は同時に指定できない（HTTP 400）。
- `max_completion_tokens` は思考も消費する。思考中に上限へ達した要求は
  `finish_reason="length"` となり、`content` が空でも正常応答である。
- 履歴を送るときは、assistant message の `reasoning_content` をそのまま返すと
  thinking を保ったまま継続できる。server は会話を保存しないため、client が送らない
  過去の思考は復元されない。
- Chat Completions の `completion_tokens_details.reasoning_tokens` 内訳は未実装である。

詳細な contract は [../developer/reasoning.md](../developer/reasoning.md) を参照。

### tools

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "shelf",
    "messages": [
      {"role": "user", "content": "大阪の現在の気温をget_weatherを使って確認して"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get current weather for a city",
          "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
          }
        }
      }
    ],
    "tool_choice": "auto",
    "temperature": 0,
    "max_tokens": 128
  }'
```

応答は OpenAI 形式の `tool_calls` になる。function arguments は JSON object ではなく
JSON string である。

```json
{
  "choices": [
    {
      "finish_reason": "tool_calls",
      "message": {
        "role": "assistant",
        "content": null,
        "tool_calls": [
          {
            "id": "call_0",
            "type": "function",
            "function": {
              "name": "get_weather",
              "arguments": "{\"city\": \"大阪\"}"
            }
          }
        ]
      }
    }
  ]
}
```

Shelf Server は tool を実行しない。実際の tool 実行は client 側（OpenCode 等）が行う。
client が tool 結果を `role: "tool"` message として返すと、Shelf はそれを読んで次の
assistant 応答を生成する。

`tool_choice` は `auto`、`none`、`required`、関数名指定を受け付ける。`none` は tool 定義を model へ渡さない。
非 strict の `required` と関数名指定では思考を閉じ、tool call の開始部分を prompt に補って生成する。
その開始部分は prompt token に含み、生成上限には含まない。強制指定では生成完了まで stream 出力を保留する。
非 strict の関数名指定と候補が 1 件の `required` では、関数名までを prompt に含める。
`required` の候補名は重複のない `[A-Za-z0-9_-]{1,64}` に限る。Qwen で候補が複数の場合は XGrammar で列挙した名前からモデルが選ぶため、XGrammar が必要で、`ignore_eos=true` は指定できない。
非 strict の引数の構文と意味はモデルの生成次第で、schema に対する保証はない。生成上限に到達して未完了の
markup は tool call に変換せず、`length` を返す。tools 未指定や存在しない関数名は 400 とする。
Chat での関数名指定は `{"type":"function","function":{"name":"get_weather"}}`、
Responses では `{"type":"function","name":"get_weather"}` とする。正常に完了した tool call の
`finish_reason` は `tool_calls`、出力上限に達した場合は tool call の有無にかかわらず `length` である。

Mistral 5 で `strict: true` のツールを指定すると、XGrammar が `[TOOL_CALLS]`、関数名、`[ARGS]`、引数の JSON の順に制約する。`auto` では開始トークンが選ばれるまで本文も生成できる。全ツールが非 strict の場合、複数候補の `required` では生成後に関数名を候補と照合するため、XGrammar は不要。
思考中や本文、引数に含まれる文字列 `[TOOL_CALLS]` はそのまま保持する。自動選択で引数が不正または未完了の場合は、
呼び出しに変換せず本文として返す。強制指定で有効な呼び出しが得られず、生成上限にも達していない場合は `tool_parse_failure` を返す。
強制指定で生成上限に達した場合、一括応答と SSE のどちらでも未完了の呼び出しやプロンプトに補った部分を本文に含めない。生成済みの思考は `reasoning_content` に残す。

Qwen の非 strict のツール呼び出しは Transformers の応答パーサーで解析する。生成後に引数を修復せず、
ツール呼び出しの形式を解析できない場合はエラーとして扱う。

streaming 中の tool call にも対応する。OpenAI 形式の `delta.tool_calls` として返り、
model 固有の `<tool_call>` 等の markup は client へ漏れない。

### concurrency と cancel

Hy4-flash の DFly2 で `--dfly-adaptive` を指定すると、要求ごとに候補数を調整する。`GET /v1/meta` の `speculative.drafts` は初期値である。連続バッチの統計を取得できる場合、`speculative.slots` に稼働中のスロット番号、現在の候補数 `draft_tokens`、要求内の切替回数 `k_switches`、受理数の移動平均 `acc_ema` が並ぶ。`stale` が真の場合は直前に取得した値を示す。compute の JSONL では `done` が完了した要求の値を返し、`stats.k_switches` が全要求の累計を返す。

Hy4-flash は `--max-concurrent-requests` で TP=1 なら 1〜32、TP>1 なら 1〜16 スロットを予約する。`/v1/meta` の KV 統計では DSA 12 層の共有ページプールにおける 256 token 単位（`page_tokens = 256`）の総ページ数・使用中ページ数・空きページ数を返し、`--kv-pool-tokens` で総容量を指定できる。TP=1 ではページ予算と空きスロットに応じて要求を受け入れ（不足時は LRU Prefix Cache 解放後に `waiting` で Admission Control）、`--prefill-decode-interval`（既定 `1`）で長文 prefill チャンク間に decode を優先割り込みして token を配信する。単一スロットの Graph と複数スロットの DFly2 の切り替え、必要な KV 容量、複数 GPU での照合手順は [Hy4-flash の実行](hy4_flash.md)を参照する。

`--max-concurrent-requests N` は最大 in-flight request 数であり、同時に 1 executor step で
scheduler が扱える最大 request 数でもある。physical KV capacity は起動時に arena の余りから
確定し、実行中に拡張しない。容量が不足する場合、一部の request は Queued となり、
KV Banker が Active 完了後に admission する。`max_seq_len + 1` すら入らない構成は
**起動時に拒否**する（`--working-set-reserve-gib` が起動後に必要な余白、
DFlash2 有効時は drafter の weight と session pool 領域も確保計算に入る）。

`--max-num-batched-tokens N`（既定 8192）は 1 executor step の token 予算で、
executor の row bucket も決める。prompt が N を超えても prefill は chunk 分割で進む。
N を下げると program workspace が減り、その分だけ KV capacity が増える
（context を大きく取る構成では N が実質的な容量ダイヤルになる）。

`--prefill-chunk N`（既定 8192）を指定すると、`--max-num-batched-tokens` との
小さい方を 1 step の予算と row bucket に使う。N は 16〜8192 である。

client が connection を切断すると、stream / 非 stream のどちらでも in-flight generation は
cancel される（`finish_reason="cancelled"`）。MTP の prefill は次の chunk 境界（`--max-num-batched-tokens`）、
生成は次の spec round で反映する。cancel は request-specific であり、他の in-flight
request の KV / GDN / token stream には影響しない。

## Anthropic Messages API

`POST /v1/messages` には `model`、正の整数の `max_tokens`、空でない `messages` を指定する。次の例は認証を有効にしたサーバーから SSE で受け取る。通常の JSON でまとめて受け取る場合は `stream` を省略する。

```bash
curl -N http://127.0.0.1:8123/v1/messages \
  -H "x-api-key: $SHELF_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"shelf","max_tokens":256,"stream":true,"messages":[{"role":"user","content":"こんにちは"}]}'
```

- Qwen4・Mistral 5・MuseGlimmer 1.5 で `--vision` を有効にすると、JSON と SSE のどちらでも `user` の `content` 配列にテキストと複数の画像を指定できる。画像は `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}` の形で、`data` に画像の base64 文字列だけを入れる。
- [画像形式とサイズの制限](#画像入力qwen4-vision--オプトイン)は Chat Completions と共通。外部 URL、SVG、実際の形式と異なる MIME、無効な base64、画像入力が無効な構成、`assistant`・`system`・`tool_result` 内の画像は SSE 開始前に HTTP 400 で拒否する。HTTP 本文が 16 MiB を超えると HTTP 413 を返す。
- `system` は文字列または text ブロックの配列で指定する。`stop_sequences` は最大 64 件で、一致すると `stop_reason` が `stop_sequence` になり、停止文字列を返す。
- 思考出力は既定で無効である。対応モデルでは `"thinking":{"type":"enabled","budget_tokens":128}` のように指定する。Shelf では `max_tokens` 未満の正の整数を予算に使える。思考ブロックは署名なしで返す。`signature` 付きの履歴、`adaptive`、思考とツール強制の併用には HTTP 400 を返す。
- カスタムツールは `name` と `input_schema` で定義する。`tool_choice.type` は `auto`、`none`、`any`、`tool`（`name` 必須）に対応する。`strict: true` と `disable_parallel_tool_use: true` は HTTP 400 になる。応答の各 `tool_use.id` に対応する `tool_result.tool_use_id` を次の user メッセージの先頭に 1 件ずつ含める。
- `metadata`、`anthropic_version`、`service_tier`、ブロックやツールの `cache_control` は推論やキャッシュ制御には使わない。トップレベルの `cache_control` や `output_config` など未対応の項目には HTTP 400 を返す。

## Responses API

`POST /v1/responses` はテキストと function calling に対応し、`stream: true` では
イベント名と sequence number を含む SSE を返す。`input` は文字列、または
`message`（user / assistant / system / developer）、`function_call`、
`function_call_output`、`reasoning` の item 配列である。message の content は
文字列または `input_text` / `output_text` の配列とし、`instructions` は system
message として扱う。tool は `type: function`、`name`、`description`、
`parameters` を同じ object に置く。tool の実行と結果の再送はクライアントが行う。

`max_output_tokens`、`temperature`、`top_p`、`min_p`、`top_k`、`presence_penalty`、`seed`、`post_thinking`、`reasoning.effort`
（`low` / `medium` / `xhigh`、Qwen4 は `high` も可）、`enable_thinking`、`preserve_thinking`、`chat_template_kwargs`、`reserve_answer_tokens`、`stop`、`reasoning_budget_tokens`、`answer_reserve_tokens`、`reasoning_close_mode`（`soft` / `hard`）、`tool_choice`（`auto` / `none` / `required` / 関数名指定）、
`parallel_tool_calls: true`、`truncation: disabled`、空の `include` または
`include: ["reasoning.encrypted_content"]` を受け付ける。後者を指定しても暗号化された思考は返さない。
`reasoning.summary: "auto"` は受理するが summary の生成は指定できない。
Responses では `metadata`、`user`、`prompt_cache_key`、`client_metadata`、
`parallel_tool_calls: true` を受理するが使用しない。
`/v1/responses` はステートレスなため、`store` は `false` のみ受理し、`true` および `previous_response_id` / `conversation` は会話履歴を `input` へ再送するよう案内するエラーメッセージ付きで HTTP 400 を返す。usage の `input_tokens_details.cached_tokens` は
compute の prefix cache の復元数である。非 stream の `output_tokens_details` は
reasoning token 数を含む。stream では reasoning token 数を取得できない。
出力上限に達すると `status: "incomplete"`、`incomplete_details.reason: "max_output_tokens"` を返し、
stream では `response.incomplete` で終了する。正常終了時は `response.completed` で終了する。

`previous_response_id`、`conversation`、画像・音声・ファイル、`custom` tool、
`parallel_tool_calls: false`、
`truncation: auto`、その他の `include`、暗号化された入力、未対応の項目は HTTP 400 で拒否する。
`web_search` と `namespace` tool はモデルに渡さず除外するため、検索や namespace 内の tool は使えない。
`GET /v1/responses` と保存済み response の取得には対応しない。

以下はサーバーの認証を無効にした場合の OpenAI Python SDK の例である。認証時は `api_key` に設定済みのキーを渡す。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
for event in client.responses.create(model="shelf", input="こんにちは", stream=True):
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
```

## サポート外の API

未知のトップレベルキーは HTTP 400（`code=unsupported_parameter`）で拒否する。明示的に受理して無視するキーは、Chat と Responses の各節に列挙したものに限る。

Chat Completions では、非 0 の `frequency_penalty`、`top_logprobs`、`prediction`、`modalities`、`audio`、`web_search_options` も未対応。次の一覧も Chat Completions に適用する。Responses の未対応項目は上記の節に記載する。

```text
reasoning
text
parallel_tool_calls=false
n != 1 / logit_bias / logprobs
```

以下は route 自体を持たない。

```text
その他の未登録 path -> HTTP 404 {"error": {"code": "not_found"}}
```

## Prefix Cache

prefix cache は compute runtime が提供する。共有 prefix の paged KV は active KV pool の
page を refcount 付きで共有し、GDN state だけを page 単位で保持する。
共有 prefix への extension や multi-turn の会話で prefill を省略する。

- server は `prefix_cache_checkpoint_position = 0` を送り、先頭に `system` / `developer` メッセージを持つ
  チャット要求では、その末尾境界を `prefix_cache_save_hint` として compute 側へ渡す
  （保存が完了した後の別セッションや並列要求で、共通部分を再利用できる）
- raw JSONL client が `prefix_cache_checkpoint_position` に `0` を超える値を送った場合は `invalid_argument` で拒否する
- `capabilities.prefix_cache` は prefix cache の作成成功時 `true`
- `done` の `restored_tokens` に復元 token 数が入り、`prefill_tokens` は
  `input - restored_tokens` になる
- 同一プロンプトの再実行は、入力末尾の 1 page 手前の checkpoint から restore する
  （残した 1 page は最初のサンプル forward に使う）。
  DFlash2 経路でも prefix cache を使い、drafter ring を持つ entry だけを restore する
- `radix` 方式により入力末尾 2 点と `--prefix-cache-save-interval` 間隔の checkpoint を作り、
  先頭 prefix の共有に向く。共有 prefix が分岐した位置も checkpoint になる
  （[../developer/prefix_cache.md](../developer/prefix_cache.md)）

`--prefix-cache` / `--prefix-cache-max-entries` /
`--prefix-cache-policy` / `--prefix-cache-save-interval`（既定 `4096`）および単一 GPU・単一レプリカ時の
`--kv-tier-dir` は `shelf-compute` へ転送される。
`--kv-tier-dir` は TP と DP がすべて 1 で、プレフィックスキャッシュが有効な場合に使える。Hy4-flash は対象外。
ビルドと RotG4 の条件は [compute の設定](compute.md) を参照。
`GET /v1/meta` の `prefix_cache_strategy` / `prefix_cache_policy` /
`prefix_cache_checkpoints` / `prefix_cache_checkpoints_mode` /
`prefix_cache_checkpoints_display` / `prefix_cache_host_bytes` /
`prefix_cache_save_interval` が起動時に解決された設定とホスト RAM 確保量を示す。データ並列では、チェックポイント数と確保バイト数は全レプリカの合計である。
既定の `--prefix-cache-max-entries auto` と `--prefix-cache-policy geometric` により、
各セッションの過去 checkpoint は幾何学的に間引かれつつ先端と共通分岐点が保護され、
利用可能ホスト RAM の 12.5% を目安に枠数が決まる。最低目標の 8 枠を確保する場合も 16 GiB と空き容量から求めた上限を守る。
prefix cache の VRAM は `--max-concurrent-requests` で決まり、
`--prefix-cache-max-entries` は host memory だけを増やす。

詳細は [../developer/prefix_cache.md](../developer/prefix_cache.md) を参照。

## エージェントからの利用

agent frontend は OpenAI 互換 client として接続する。ユーザーが起動するのは
`shelf-server` だけである。

ブラウザでチャットと稼働状況を確認するには、別途ソースから
`src/apps/server/webui/shelf_ui_server.py` を起動する。設定と利用手順は
[webui/README.md](../../src/apps/server/webui/README.md) を参照。

### OpenCode

OpenCode の project config（`opencode.jsonc`）に OpenAI-compatible provider を追加する。

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "model": "shelf/shelf",
  "providers": {
    "shelf": {
      "name": "Shelf",
      "env": ["SHELF_API_KEY"],
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {"baseURL": "http://127.0.0.1:8000/v1"},
      "models": {"shelf": {
        "name": "Shelf",
        "limit": {"context": 32768, "output": 8192}
      }}
    }
  }
}
```

`limit` は server の `--max-seq-len` に合わせる。正本は `GET /v1/meta` の
`max_seq_len` である。OpenCode は既定で 32000 の output
budget を要求するが、server は明示 `max_tokens` を残り context window に丸めるため、
`limit` を指定しないと出力が途中で切れることがある。
`limit.output` は `--max-seq-len` から実際の prompt 長を引いた残りに収まる必要がある。

`limit.context` が一致していれば、OpenCode のフッターの usage（トークン数と
`% ctx`）と auto-compaction の判定が server の実値と一致する。usage は
`stream_options.include_usage` を OpenCode が既定で送るため、server 側の
stream 応答に usage チャンクが載っていればそのまま表示される。

認証時はクライアントの `SHELF_API_KEY` にサーバーと同じキーを指定する。
model は `shelf/shelf` を選ぶ。

### Codex CLI

Codex CLI を Responses API の custom provider として接続する例を示す。
Codex の `prompt_cache_key` と `client_metadata` は受理するが推論には使用しない。
`include: ["reasoning.encrypted_content"]` と `reasoning.summary: "auto"` は受理するが、
暗号化 reasoning と summary は返さない。履歴中の `encrypted_content: null` は受理し、
暗号化された実データは拒否する。`web_search` と `namespace` は除外するため、
それらに依存する作業は実行できない。function tool はクライアントが実行し、
その結果を次のリクエストに含める。`custom` tool は未対応である。

```toml
model_provider = "shelf"
model = "shelf"

[model_providers.shelf]
name = "Shelf"
base_url = "http://127.0.0.1:8000/v1"
wire_api = "responses"
supports_websockets = false
```

### DeepSeek Harness

DeepSeek Harness（`dsh-llm-pi-ai`）は openai-completions プロトコルの
custom gateway として接続する。`$DSH_HOME/profiles/<profile>/cordis.patch.yml` に
route を追加する。

```yaml
- id: llm-pi-ai
  config:
    providers:
      shelf:
        apiKeyEnv: SHELF_API_KEY
        api: openai-completions
        baseURL: http://127.0.0.1:8000/v1
        models:
          - id: shelf
            contextWindow: 32768
```

`contextWindow` は server の `--max-seq-len`（正本は `GET /v1/meta` の
`max_seq_len`）に合わせる。これがないとコンテキスト占有リングの分母が
既定値（262144）になり、占有率が過小表示になる。usage は pi-ai が既定で
`stream_options.include_usage` を送るので、server の stream 応答に usage チャンクが
載っていればプロバイダ報告値として扱われる。設定は次リクエストから反映され、
再起動は不要である。

## runtime dependency

```bash
pip install 'aiohttp' 'transformers==5.14.1'
```

server / compute の責務境界は
[../developer/architecture.md](../developer/architecture.md) を参照する。
ユーザーは `shelf-compute` を個別に起動する必要はない。

## エラー挙動

- 起動: 不正な option 値、model directory 不在、`shelf-compute` 不在は、
  stderr へ理由を表示して non-zero で終了する。
- request: unsupported な parameter、不正な message role（非文字列や未対応 role を含む）、
  不正な function.name（空文字列や非文字列を含む）、不正な tool arguments、未知の model name は
  HTTP 400（model は 404）であり、生成を開始しない。
- context: prompt が `--max-seq-len` を超える場合は HTTP 400 となる。明示 `max_tokens` は
  残り context に丸められ、超過を理由とした 400 は無い。
- cancel: stream client の切断などで cancel された generation は `finish_reason="cancelled"`
  となる。

## テスト

server / compute の E2E は `tests/server/` の Python suite で検証する。model directory は
`SHELF_MODEL_DIR` で指定する。

```bash
SHELF_MODEL_DIR=models/Qwen3.8-27B-FP8 \
python3 tests/server/run_server_regression.py --all
```

`tests/server/run_server_regression.py` が canonical な server regression runner である。
non-zero return は失敗として扱う。`--list` で group と test の一覧を表示できる。
suite の詳細は [../developer/testing.md](../developer/testing.md) を参照する。

## 構造化出力

DFlash2 でトークンごとの許可マスクを使う構造化出力は単一 GPU で利用する。TP 実行ではマスク付き要求が拒否される。

Chat Completions は `response_format` の `json_object` と `json_schema` を受理する。
Responses は `text.format` の `text`、`json_object`、`json_schema` を受理し、
`json_object` と `json_schema` を同じ制約経路で処理する。
thinking 有効時は思考終了トークン（Mistral 5 では `[/THINK]`、Qwen では `</think>`）まで自由に生成し、その後の回答に制約を適用する。
単一 token の close tag を持たないモデルでの thinking 併用、tools、stop との
併用は HTTP 400 で拒否する。stream と非 stream、temperature > 0 に対応する。
JSON Schema は `type`、`properties`、`required`、`items`、`enum`、
`additionalProperties`（boolean）、`title`、`description` の subset を受け付ける。
`enum` は scalar 型のみで、すべての値が指定された型と一致する必要がある。
未対応キーワードは HTTP 400 とする。生成上限に達した場合は JSON が未完成となりうる。

Chat の `tools[].function.strict: true` と Responses の function tool の `strict: true` は、
引数を同じ schema subset で制約する。parameters の最上位は `additionalProperties: false` の
object、parameter 名は英数字、`_`、`-` に限る。`required` / 関数名指定は文法で強制し、
`auto` は tool 開始後のみに制約を適用する。thinking 時は close token の後から有効になる。
string 内の tool markup による区切り衝突を避けるため、生成される文字列中の生の `<` は
禁止し、`<` を含む string enum は 400 とする。XML parameter の enum は XGrammar が
値の外側に許す空白を除いて schema の enum 値へ対応付ける。非 strict の型変換は行わない。浮動小数点に変換できないほど大きい値は
不正な JSON を返さず tool parse failure とする。
strict tools の stream は完成した tool call をまとめて送る。生成上限に達した未完成の call は
返さない。strict tools と stop の併用、および response_format と tools の併用は 400 とする。

制約付き request は DFlash2 が有効な場合、DFlash2 投機 decode と併用して動作する
（thinking 有効時は `</think>` まで通常どおり DFlash2 で生成し、検出位置で状態を整えて
次のラウンドから制約付き DFlash2 へ切り替える）。MTP が有効な場合は引き続き通常 decode へ
フォールバックする。単一 GPU の `--mtp` 構成では、`--no-ngram` を指定しない限り Online N-gram ハイブリッド投機が既定で有効になり、DFlash2 では `--ngram` 指定時にドラフトと入力履歴を組み合わせられる。[照合と検証の仕様](../developer/online_ngram.md)

`--ngram` 単独でサーブすると、同時に処理している要求数に応じて検証する候補数を自動調整する。8 件以上の間は通常のバッチ decode を使い、要求が減ると投機を再開する。設定値と統計の意味は [compute の N-gram 設定](compute.md) を参照。


`--ja-langmix-guard` を指定すると、`shelf-compute --serve-stdio` に同フラグを転送して `</think>` 以降の日本語出力における JIS 外漢字・純中国語多文字語彙・ハングル・その他非ラテン文字の混入を抑止する（既定オフ。Hy4-flash では非対応）。詳細は [compute のガード設定](compute.md#日本語他言語混入抑止ガード--ja-langmix-guard) を参照。

`--logit-bias-file PATH` を指定すると、`shelf-compute --serve-stdio` へ同オプションを転送し、指定ファイルのトークン単位ロジットバイアス（`-100.0` 以下はハード禁止）を起動時に適用する（既定未指定。`--ja-langmix-guard` と併用可。Hy4-flash では非対応）。詳細は [compute のロジットバイアス設定](compute.md#カスタムロジットバイアスファイル--logit-bias-file) を参照。

## PLaMo 3 Translate

実験的対応である。挙動や対応範囲は今後変わる可能性がある。

PLaMo 3 Translate の BF16 checkpoint は翻訳用 chat template を使う。2B の
EXL3-INT8（mul24）checkpoint も `--model-dir` に指定できる。
量子化モデルにも配布 tokenizer などのファイルが必要。
サーバーの
`--max-seq-len` の既定値は 2048。prompt と生成を合わせた上限は、モデルの
`window_size`、`max_position_embeddings`、2048 の最小値である。
reasoning は無効である。

```bash
./build/shelf-server --model-dir /path/to/plamo-3-translate-0.8b --port 8123
curl http://127.0.0.1:8123/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"shelf","messages":[{"role":"user","content":"今日は良い天気ですね。"}],
       "temperature":0,"chat_template_kwargs":{"source_lang":"ja","target_lang":"en",
       "context":"天気についての会話","glossary":[{"source":"天気","target":"weather"}]}}'
```

`target_lang` は必須。`source_lang`、`context`、`glossary` は任意で、
日本語への翻訳では `form` に `polite` または `plain` を指定できる。
配布 tokenizer の custom code を使用するため、必要な Python 依存も導入する。
PLaMo の利用には [PLaMo Community License](https://plamo.preferredai.jp/info/plamo-community-license-en)
が適用される。商用利用には事前登録と年間売上高の条件があり、再配布や
出力の利用にも条件があるため、使用前に原文を確認する。

## SystemOne (`/v1/systemone`)

`POST /v1/systemone` はテキストの状態と複数の質問を一度に評価する。単一 GPU の Clef-2 で `joint_head.safetensors` と `joint_head_config.json` を読み込むと `GET /v1/meta` の `systemone` が `true` になる。データ並列ではすべてのレプリカで対応している場合に利用できる。通常のモデルでは判定用の重みやキャッシュを確保せず、正しい形式の判定要求に HTTP 501（`systemone_not_supported`）を返す。

### リクエスト例

```json
{
  "model": "shelf",
  "state": {"goal": "ビルドエラーの解消", "step": 3},
  "questions": {
    "next_action": {
      "type": "choice",
      "instructions": "次に何をするか",
      "criteria": {"stop": "作業終了", "continue": "作業継続"}
    },
    "stuck": {"type": "noul", "instructions": "作業が止まっているか"},
    "progress": {"type": "score", "instructions": "進捗を評価", "criteria": ["未着手", "作業中", "完了"]}
  }
}
```

### 応答例

```json
{
  "model": "shelf",
  "answers": {
    "next_action": {
      "type": "choice",
      "choice": "continue",
      "confidence": 0.7214,
      "probabilities": {"stop": 0.2786, "continue": 0.7214}
    },
    "stuck": {"type": "noul", "noul": 0.1432},
    "progress": {
      "type": "score",
      "score": 1.09,
      "confidence": 0.71,
      "legend": {"0": "未着手", "1": "作業中", "2": "完了"},
      "probabilities": {"0": 0.10, "1": 0.71, "2": 0.19}
    }
  },
  "usage": {"input_tokens": 250, "output_tokens": 0}
}
```

- `model` はサーバーの公開名に合わせる。`state` が文字列ならそのまま使い、それ以外の JSON 値はキー順に整形する。`questions` は空白のみのキーを含まない 1〜64 件のオブジェクトで、`instructions` が未指定か空文字列なら質問 ID を使う。
- `choice` は空でない `criteria` オブジェクトをキーの昇順で評価し、応答では入力順に確率を並べる。`noul` は真である確率を返す。`criteria` の `true` と `false` で判定基準を指定できる。`score` は空でない `criteria` 配列の添字（0 始まり）の期待値を返す。
- 確率とスコアは小数第 4 位に丸める。`return_logits: true` では各回答に小数第 6 位までの `logits` も含める。テキストを生成しないため `output_tokens` は 0 になる。
- 本文の上限は 1 MiB。選択肢は全質問で合計 512 件、選択肢の説明と ID を符号化した区間は合計 8,192 トークンまで。プロンプト長はサーバーのコンテキスト長と 32,768 の小さい方を上限とする。`max_state_tokens` で状態の先頭から使う長さを指定できる。`truncate_state: true` ではスキーマを残して状態の末尾をさらに切り詰める。
- 形式違反、JSON キーの重複、長さ超過は HTTP 400、モデル名の不一致は 404、画像・動画の指定は 501 になる。選択されたレプリカが通常生成中の場合や利用できるレプリカがない場合は 503 を返すため、生成完了後に再試行する。
- Radix 方式の Prefix Cache と `ClefHiddenCache` の双方に共通の状態がある場合、保存したページ境界から評価を再開する。
