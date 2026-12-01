# Inkling-2-Mini：実チェックポイントと R9700 ネイティブ高速経路

[Issue #36](https://github.com/jyohukuchan/shelf-swarm-lab/issues/36) の Milestone 3。実験 ID は `exp-issue36-inkling2-m3`、実行 ID は `run-20261130T232331Z-b7cffe88`。比較元は [Milestone 2](issue36_inkling2_m2.md) の `34c69ab5`。判定は **ACCEPT**。今回の入力では従来経路と同じ logits を返し、R9700 の全計測条件で改善したため、ネイティブ高速経路を既定とする。

## チェックポイント

| 項目 | 確認値 |
|---|---|
| 配布元 | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) |
| ローカルパス | `/home/homelab1/datapool/ai_models/safetensors/Inkling-2-Mini` |
| リビジョン | `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`（15/15 ファイルの取得メタデータが一致） |
| 本体 | `model-00001-of-00001.safetensors`、19,526,019,168 バイト、1,244 テンソル |
| MTP | `mtp.safetensors`、635,801,416 バイト、54 テンソル。取得したが推論では未使用 |
| テキスト重み | 822 テンソル、18,889,358,496 バイト。本体の全テンソル名は配布インデックスと一致 |

`hf download` で取得。２つの safetensors はファイル長がヘッダーの最終オフセットと一致し、SHA-256 も取得メタデータと一致した（`job-20261130T233419Z-86a94f12`）。本体は `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`、MTP は `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`。

重み２ファイルのほかに、`model.safetensors.index.json`、`config.json`、`hf_quant_config.json`、`generation_config.json`、`tokenizer.json`、`tokenizer_config.json`、`tiktoken/tokenizer.model`、`special_tokens_map.json`、`processor_config.json`、`chat_template.jinja`、`README.md`、`.gitattributes`、`.eval_results/Inkling-2-Mini.yaml` を確認した。

## 実装と数値契約

- 量子化の方式はテンソルの実データで確認した。NVFP4 と MXFP8 は routed expert に混在し、テキストの attention 射影、埋め込み、語彙射影などは BF16。テキスト本体は学習済み相対バイアスと Full attention の log-scaling を使い、RoPE / YaRN は不要。SWA は既存の固定窓リング、Full は指定コンテキスト長分の BF16 KV を使用する。
- Phase C は別チェックポイントへの再量子化ではなく、**同じ NVFP4 / MXFP8 重みを使う RDNA4 ネイティブ高速経路**を選んだ。変換済みモデルの保存先はない。ハードウェア FP8 変換、E2M1 のビット参照、E8M0 の指数ビット構成、wave32 内の縮約を組み合わせ、BF16 丸め箇所・FP32 の加算順・格納バイト数を変えない。`SHELF_INKLING2_EXPERTS=reference` は M2 と同じ expert カーネルを選ぶ。
- `shelf-compute inkling2` は `config.json` の EOS `200006` で打ち切る。`shelf-bench pp/tg/quality` は Inkling の executor を直接使い、読み込んだ重み・KV・その他状態・arena 確保量と空き VRAM の差を分けて記録する。
- 対象は単一 GPU・単一シーケンスのテキスト推論。共有バッチスケジューラを必要とする `shelf-server`、Vision、MTP / DSpark、FP8 KV は検証対象外。

## 検証

Class 0 は ROCm 10.2（`/opt/rocm/core`）、`gfx1201`、Ninja Release でビルドし、CPU CTest **164/164 合格、スキップ 0**。`tools/check_kernel_spills.py --list` は対象 66 カーネルで VGPR・SGPR spill と private segment がすべて 0。追加した NVFP4 / MXFP8 の２カーネルも含む（`job-20261130T233343Z-acf33b06`）。

Class 1 は `test_inkling2_gpu` と `test_inkling2_real_gpu` の **2/2 合格、スキップ 0**（`job-20261130T233034Z-81762da2`）。合成試験は２つの量子化形式の expert GEMV のバイト一致、`shelf-compute` の EOS 停止、`pp/tg/quality` の接続を確認した。

実モデル試験は `[200002, 200004, 34182]` の全３行（各 200,058 語彙）を比較した。一括 prefill と、２トークンの prefill ＋ １トークンの逐次 decode の logits はバイト一致。CPU オラクルは GPU 独自の層計画・KV リング・縮約順を使わず、全履歴と倍精度の内積で同じ配布重みを実行した。これは別エンジンの活性化量子化を含む比較ではなく、同じ重み専用量子化契約に対する照合。

| トークン位置（0 起点） | CPU 対 GPU の最大絶対誤差 | コサイン類似度 | KL（CPU → GPU） | top-1 |
|---:|---:|---:|---:|---|
| 0 | 0.165784 | 0.9999860203 | 0.000179420223 | 一致 |
| 1 | 0.140308 | 0.9999789041 | 0.000051222368 | 一致 |
| 2 | 0.277225 | 0.9999644707 | 0.000003513019 | 一致 |

`shelf-compute` では `tokenizer.json` の `tokenizers` バックエンドと配布の `chat_template.jinja` を使用した。`transformers` は環境内の `huggingface-hub` の版制約で起動できなかったため、Jinja の `generation` / `endgeneration`（応答区間を追跡するタグ）を除いた同じテンプレートを使った。テンプレートは `add_generation_prompt` を参照せず、モデルが応答ロールとコンテンツ種別の ID を生成する。tokenizer の語彙は 200,058 件で、語彙のパディングは logits に含めない。思考チャネルと回答チャネルは `<|content_thinking|>` / `<|content_text|>` で区別した。

初回の 128 トークン試行では４種すべてで有限 logits と生成 ID を確認し、英語を別プロセスで２回実行すると greedy ID は一致した。日本語は 128 トークンでは回答チャネルに到達しなかった。上限 256 で再実行すると４種とも回答を完了し、EOS `200006` で停止した。以下は回答チャネルからの抜粋（`job-20261130T233024Z-1cebb10a`、`job-20261130T233441Z-cbe41613`）。

| 入力 | 出力例 | 生成数（EOS と制御 ID を含む） |
|---|---|---:|
| 日本語：桜の説明 | 「日本の春には、桜が淡いピンク色に咲き誇り、街や公園を華やかに彩ります。」 | 238 |
| 英語：夜空に星が見える理由 | “The night sky has stars because distant luminous stars emit light that reaches Earth when the Sun is below the horizon and the sky is dark.” | 141 |
| コード：非負整数の階乗 | `for i in range(2, n + 1): result *= i`。負の入力を拒否し、`factorial(5)` は `120` | 145 |
| 推論：赤３個・青２個から非復元で青２個 | `2/5 × 1/4 = 1/10` | 174 |

英語は A と B の 141 生成 ID も完全一致。生成用プロンプトは日本語、英語、コードで `reasoning_effort=none`、推論で `low`。

## 高速経路の品質と決定性

４種のプロンプトと固定回答を１列に連結し、`quality --context 8 --positions 260` で教師強制した。A を１回、B を独立プロセスで２回実行。260 位置 × 200,058 語彙の FP32 logits は、**A と B、および B の連続２回でバイト一致**した（`job-20261130T233441Z-cbe41613`）。

| 指標 | A と B の比較 |
|---|---:|
| KL 平均（A → B） | 0 |
| top-1 一致率 | 100%（260/260） |
| logits 最大絶対差 | 0 |
| PPL | 両経路とも 22.8279012 |

３つの dump の SHA-256 は `cb943bf5dac6e95c0824e4ac2929984362dfef06b5050a539d9ca921a684c413`、入力 ID ファイルの SHA-256 は `b0d3802bde80923a6a262893c864e01ae79c906522e884649009716b188a65ad`。一致はこの入力と計測条件についての結果であり、別ランタイムや活性化量子化との一致は主張しない。

## 測定条件

- 計算ジョブは `shelf-lab submit` 経由。R9700 は `ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55`。性能は `perf` の排他、単一プロセスずつ、BF16 KV、`--arena-gib 18`、A/B の順をペアごとに反転。A は同じバイナリの `reference`、B は `fast`。モデル読み込みは計測時間から除く。`pp` は逐次 prefill と最終 logits 取得、`tg` は４トークンのウォームアップ後に教師入力で 32 ステップを測る。
- 性能用の入力は `The Sun is a star. Earth moves in an orbit around it. The Moon orbits Earth. The night sky changes with the seasons. ` の 100 回反復を、配布 tokenizer で特殊トークンを追加せずに符号化した 2,901 トークン。空白区切りの ID ファイルの SHA-256 は `11b893497e091cf5c3667181a81a361cdb5a49337b8f33bcb07dccc4df07b75f`。
- 2,048 トークンのペア比較では、`tg --context 2048` が decode の直前に行う同じ単一呼び出しの prefill を `TG_PREFILL_*` で計測し、別途 `pp --prompt-tokens 2048` でも A のベースラインを確認する。ファイルの検証・GPU arena の確保・重みのロードは prefill/decode と別計測。

ブローカーが割り当てたシェルでの主な引数は以下。`$MODEL` は上記のチェックポイント、`$CORPUS` は性能測定用の入力ファイル。`--class perf` は性能測定、`--class shared --gpus r9700 --vram-gb 20` は実モデルの機能・品質検証に使用した。

```bash
SHELF_INKLING2_EXPERTS=reference build/shelf-bench pp --model-dir "$MODEL" --tokens-file "$CORPUS" --arena-gib 18 --prompt-tokens 512 --runs 1
SHELF_INKLING2_EXPERTS=fast build/shelf-bench tg --model-dir "$MODEL" --tokens-file "$CORPUS" --arena-gib 18 --context 2048 --tokens 32 --warmup 4
SHELF_INKLING2_MODEL_DIR="$MODEL" ctest --test-dir build -R '^test_inkling2_(real_)?gpu$' -V
```

## R9700 排他ベンチ

５ペア（AB / BA / AB / BA / AB）の中央値。改善率は各ペアの `B / A - 1` の中央値。全条件で５ペアとも高速化し、いずれの経路・条件でも試行間の最小値と最大値の差は 1.7% 未満だった。計測ジョブ `job-20261130T233116Z-04e8925d` は 2,610.4 秒、汚染検知 0。

| 条件 | A: 従来経路 (tok/s) | B: RDNA4 高速経路 (tok/s) | ペア改善率 |
|---|---:|---:|---:|
| `pp` 512 | 16.3142 | 17.9062 | +9.76% |
| prefill 2,048（`tg` 内計時） | 10.7702 | 11.4450 | +6.27% |
| `tg` ctx=128 | 17.4395 | 19.2577 | +10.38% |
| `tg` ctx=2,048 | 8.6390 | 9.0592 | +4.86% |

単独の `pp --prompt-tokens 2048` は A で 10.7721 tok/s（190.120 秒）。2,048 トークンで高速化の割合が小さくなる理由として、両経路で共通の attention と KV 読み出しの比率が増えることが考えられる。カーネル別時間による律速の切り分けは未実施。

| VRAM 内訳 | A / B 共通 |
|---|---:|
| 重み（アライメント込み） | 18,889,358,976 バイト（17.592 GiB） |
| KV：`pp` 512 / 2,048 | 96.0 / 224.0 MiB |
| KV：`tg` ctx=128 / 2,048（ウォームアップと生成分を含む） | 30.750 / 225.125 MiB |
| その他状態・作業域 | 3,711,112 バイト（3.539 MiB） |
| arena 確保量 | 18.000 GiB |
| HIP が報告した空き VRAM の差 | 18.143 GiB |

### ５ペアの生データ

単位は tok/s、セルは A → B の順で表記。実際の実行順は第２・第４ペアで B → A。

| ペア | `pp` 512 | prefill 2,048 | `tg` ctx=128 | `tg` ctx=2,048 |
|---:|---:|---:|---:|---:|
| 1 | 16.3410 → 17.9256 | 10.7743 → 11.4441 | 17.4395 → 19.2758 | 8.6394 → 9.0592 |
| 2 | 16.3168 → 17.9215 | 10.7702 → 11.4471 | 17.4454 → 19.2045 | 8.6365 → 9.0678 |
| 3 | 16.3101 → 17.9023 | 10.7694 → 11.4450 | 17.4483 → 19.2598 | 8.6408 → 9.0587 |
| 4 | 16.3021 → 17.9062 | 10.7702 → 11.4120 | 17.2218 → 19.2577 | 8.6390 → 9.0499 |
| 5 | 16.3142 → 17.9013 | 10.7695 → 11.4520 | 17.4310 → 19.2170 | 8.5015 → 9.0620 |

## 台帳

作業中の 24 時間集計では 68 実行、657 計算ジョブ、記録されたクォータエラーは０件。入力・出力・キャッシュのトークン欄は全モデルで０表示のため、実際の消費量はこの台帳からは確定できない。取得と初回ビルドを並行させ、合成試験、短い実モデル品質比較、長文の排他測定の順に進めた。
