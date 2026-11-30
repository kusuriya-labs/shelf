# Issue #23: 共有接頭辞から分岐する単一 token 応答の prefill

実験 ID: `exp-issue23-prefix-tail`。基準は `main` の `b5e873ed`。

## 仮説と実装範囲

2,154 token の入力で保存可能な最後の境界は 2,144 token である。80 token を復元済みなら、従来は残りを 2,064 + 10 token の 2 ステップに分割していた。KV はページで共有できるが、GDN の conv 履歴と recurrent state は更新されるので、2,154 token 処理後に 2,144 token の checkpoint として登録することはできない。

候補では、すでに共有接頭辞を復元した出力上限 1 token 以下の通常生成について、初見の枝に限り末尾の専用ステップを省く。繰り返し現れた枝では正しい位置で止めて保存する。初回ミス、共有分岐点の発見、定期保存、slot、DFlash2、複数 token を生成する会話の入力末尾保存は維持する。decode を一度も行わない通常生成では出力末尾用の rolling capture も不要である。

代償は、候補が末尾保存を見送った枝を直後に再利用したとき、その一度は浅い共有 entry から再計算することである。64 枠の指紋表で競合すると保存判断も変わりうるが、復元の根拠は常に radix 上の実 token とその位置の checkpoint である。指紋だけで KV や GDN を復元することはない。

## 測定条件

- `shelf-lab` 経由、実行 ID `run-20261130T115456Z-c6d1a342`。Release、ROCm 10.2、R9700。
- A は同じ `main` をビルドした #20 のバイナリ、B は候補。各回 server を再起動し独立のプロンプトでウォームアップ。`--prefix-cache 1 --max-concurrent-requests 16 --max-num-batched-tokens 8192`、モデルは `Qwen3.8-27B-EXL3-INT8-3.05bpw-issue52`。
- Track D prefill: `short_2k`、同時数 4、16 要求、出力 1 token。Track D が入力に埋め込む UUID を固定し、同一の入力長・内容で比較。`SHELF_BATCH_TRACE=1` でウォームアップを除くステップを数える。
- Track D agentic: 同時数 4、固定した資料を使う 4 会話 × 3 ターン、各ターン出力上限 16、greedy。過去の応答を次の入力に含める。`SHELF_SERVER_TOKEN_LOG` の生 ID 列と、要求別応答ハッシュ、復元 token 数を比較する。

比較入力を再現する場合は、ベンチマークの Python プロセス内だけで `uuid.uuid4()` を `UUID("ecdd344c66c14f5a80eea38ad8b73d2c")` に固定する。ウォームアップは `要点\n` に `warm up ` を 2,048 回連結し、thinking 無効、出力上限 1。agentic の入力は次の式で再生成できる。

```python
from pathlib import Path

lines = Path("tools/bench/real_v1/short_2k.txt").read_text().splitlines(keepends=True)
conversations = [
    {"workload_type": "doc", "max_tokens": 16,
     "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
     "turns": [{"messages": [{"role": "user", "content": prompt}]} for prompt in (
         f"資料 {i}。" + "".join(lines[i:i + 10]) + "\n実装の目的を一文で説明してください。",
         "この実装を検証する方法を一つ挙げてください。",
         "先ほどの方法の注意点を一つ挙げてください。")]}
    for i in range(4)
]
```

## A/B 実測

計測ジョブ `job-20261130T120237Z-d0cefa03`。汚染フラグは 0、各モードの全要求が完了した。

|順|short_2k (tok/s)|ステップ|TTFT p50 (ms)|agentic 復元 / 入力 token|
|---|---:|---:|---:|---:|
|A1|2,177.41|32|3,945.8|880 / 1,475|
|B2|2,266.72|18|3,760.3|880 / 1,475|
|B3|2,264.71|18|3,764.5|880 / 1,475|
|A4|2,173.30|32|3,948.4|880 / 1,475|

prefill は 2 回ずつの平均で 2,175.35 → 2,265.72 tok/s（+4.15%）。ステップ数は 43.75% 減った。4 回とも 16 要求合計の入力は 34,438 token、復元は 896 token（2.60%）。各要求の応答ハッシュと生成 ID 列が一致した。#20 の cache 無効化による比較と異なり、両側とも cache は有効である。

agentic は全回、要求ごとの復元量まで同じで、ヒット率は 59.66%。A1・B2・A4 は 12 応答すべてが一致した。B3 は 3 応答が異なった。この回は最初に受け付けた会話が異なり、初めの 3 ステップの行数も `64,251,15` から `80,229,21` に変わっていた。この HTTP 比較だけからは、同時実行時に常に同一の出力になるとは判断できない。

Release ビルドは `job-20261130T115616Z-4427e1f5` と差分ビルド、CPU 全 162 件は `job-20261130T120357Z-034f5f48`（skip なし）、spill 検査は `job-20261130T120136Z-34a1a37f` で合格。外部ファイルが必要な CPU テストには PLaMo 0.8B と `ngram4-staging/qwen4exp-e2e-link` を指定した。

実モデルの JSONL prefix 契約は 19/19、DFlash2 は 99/99 合格（`job-20261130T120250Z-6818938c`）。KV の `bf16`・`fp8`・`octave:c4v4` すべてで、入力境界・出力境界・長い prefix の復元と target-only greedy との出力一致を確認した。

shared（4 GiB）の `test_prefix_cache` と `test_prefix_cache_batcher` はともに合格（`job-20261130T120237Z-6bf4ea6b`）。追加ケースは、96 token の共有位置から初見の枝を 1 ステップで完了し、再訪で 112 token の境界を保存し、その位置からの再生成が同じ ID になることを確認する。

## 出力差の切り分けと採否

同じ 4 会話を JSONL で再実行し、応答ごとに生成 ID・入力長・復元長を比較した。最初の検証 `job-20261130T122509Z-80812943` では 4 件を固定順で一括投入しても A/B の完全一致は 10/12 だった。そこで `job-20261130T123246Z-9d3cd4bb` で投入順・入力・バイナリを変えずに対照を取った。

- **並列（4 件）**: `main` 同士でも初回に対し 8/12、10/12 の一致にとどまった。差はキャッシュを復元していない初回ターンにも現れる。候補同士の 2 回は 12/12 一致。並列時の差は `main` にも存在し、到着順だけでは説明できない。非決定性の内部原因までは特定していない。
- **直列（4 会話をターンごとに交互に投入）**: A/B の 12/12 で生成 token ID 全列・入力長・復元長が完全一致した。両者とも 880/1,475 token を復元。会話の履歴は実際の生成結果から毎回組み直した。

**Forge 判定: ACCEPT（heavy-queue へ）**。性能目標を満たし、指定の復元契約と、再現性を確保した複数ターンで出力が一致した。並列実行の常時ビット一致は、候補・基準ともに保証できない。次段では、1 token 応答の直後に同じ新規枝を延長する負荷で、追加の再計算と 64 枠の競合の影響を評価する。
