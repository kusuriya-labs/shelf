# マルチ GPU 実行

テンソル並列（TP）は層内の行列を、パイプライン並列（PP）は層を分割する。Qwen の MoE では全 TP ランクが同じエキスパートを選び、各ランクの行列積の部分和を合算する。Hy4-flash は[配置表](hy4_flash.md)で重みを割り当てる。

1 レプリカの GPU 数は `PP × TP`。サーバーのデータ並列（DP）を含めた合計は `DP × PP × TP` となる。`--device` にはレプリカごとに、ステージ順、TP ランク順に重複なく GPU を並べる。

## 複数 GPU での自動選択

`shelf-server` と `shelf-compute` は、複数の GPU を `--device` で指定し、並列フラグをすべて省略すると、次の構成を選ぶ。表では 1 の並列度を省略した。実際に起動できるかは各 GPU の空き容量や接続にも依存する。

| モデルと重みの形式 | 2 GPU | 4 GPU |
| --- | --- | --- |
| Qwen4-35B-A3B EXL3-INT8 / Quark MXFP4 | TP=2 | TP=4 |
| Qwen4-35B-A3B Block FP8 | TP=2 | TP=4（KV ヘッドを複製） |
| Qwen3.8-Flash-Next EXL3-INT8 | TP=2 | TP=4 |
| Qwen3.8-Flash-Next Quark MXFP4 | TP=2 | 非対応 |
| Qwen3.8-27B（EXL3-INT8、Block FP8、MXFP4、BF16） | TP=2 | TP=4 |
| Qwen3.6-35B-A3B EXL3-INT8 | 非対応 | 非対応 |
| Qwen3.6-35B-A3B Quark MXFP4 | TP=2 | 非対応 |
| Hy4-Flash（`--placement` 必須） | TP=2（所有者 0 のみ） | TP=4 |

- 自動選択は 2 枚または 4 枚で使える。3 枚では PP に対応するモデルで `--pipeline-parallel 3` を指定する。Hy4-flash の 4 bpw 本体は 32 GiB の GPU 2 枚には収まらない。
- Flash-Next の MXFP4 は 4 分割後の幅 160 が 64 の倍数にならない。`qwen4_exp` 形式の Flash-Next で読み込めるエキスパート重みは EXL3 と MXFP4 に限る。
- Qwen4-35B-A3B の Block FP8 はエキスパートの分割幅が 128 の倍数で、KV ヘッド数が TP 数を割り切る場合に複製できる。KV ヘッドが 2 個なら TP=4 のランク 0 と 1 が先頭のヘッドを、2 と 3 が次のヘッドを保持する。
- PLaMo 3 と Hy-MT3 は単一 GPU で実行する。サーバーで複数レプリカを使う場合は `--data-parallel` を明示する。Inkling-2 は単一 GPU の専用サブコマンドで実行する。
- `--tensor-parallel`、`--pipeline-parallel`、サーバーの `--data-parallel` のいずれかを明示すると、既定値と同じ値でも自動選択を行わない。Hy4 のサブコマンドは TP のみを受け付ける。明示した台数と構成が合わない場合はエラーになる。
- サーバーは起動バナーと `GET /v1/meta` の `tensor_parallel`、`parallel_mode` に結果を表示する。自動選択時は `parallel_mode` が `auto` になる。`shelf-compute` を直接起動すると、自動選択した構成を標準エラーに `AUTO_PARALLEL:` として出力する。

次は並列構成を明示する例である。

```bash
./build/shelf-server \
    --model-dir models/Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw \
    --pipeline-parallel 3 --tensor-parallel 1 \
    --device 0,1,2 \
    --prefix-cache 0 --port 8123
```

この例では PP=3 のためプレフィックスキャッシュを無効にしている。

## モデルと量子化方式ごとの対応

| モデル | model_type | 構造 | 量子化 | PP | TP |
| --- | --- | --- | --- | --- | --- |
| `Qwen3.8-27B-Quark-AWQ-MXFP4` | `qwen3_5` | dense / 64 層 | MXFP4 | 対応 | 2 / 4 |
| `Qwen3.8-27B-EXL3-INT8-4bpw` | `qwen3_5` | dense / 64 層 | EXL3 INT8 4bpw | 対応 | 2 / 4 |
| `Qwen3.8-Flash-Next-Quark-MXFP4` | `qwen4_exp` | MoE / 48 層 / 512 expert | MXFP4 | 対応 | 2 |
| `Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw` | `qwen4_exp` | MoE / 48 層 / 512 expert | EXL3 INT8 3.05bpw | 対応 | 1 / 2 / 4 |
| `Qwen3.8-Flash-Next-EXL3-INT8-4bpw` | `qwen4_exp` | MoE / 48 層 / 512 expert | EXL3 INT8 4bpw | 未計測 | 1 / 2 / 4 |
| `Qwen4-35B-A3B-EXL3-INT8-4bpw` | `qwen4_moe` | MoE / 40 層 / 256 expert | EXL3 INT8 4bpw | 未計測 | 2 / 4 |
| `Qwen3.8-Flash-Next-DFlash2` | `qwen3` | drafter / 5 層 | — | 未対応 | 1 |
| `Qwen4-35B-A3B` | `qwen4_moe` | MoE / 40 層 / 256 expert | Block FP8 | 非対応 | 2 / 4（実機未検証） |

- `qwen4_exp` の PP は各ステージが担当する層、QSA state、PLE state を持つ。
  stage 間では HyperConnection の stream 全体（`hc_count * hidden_size`）を
  受け渡す。PP=2 と single-stage で `GENERATED_IDS` が一致することを確認済み。
- EXL3 INT8 の routed expert は N と K が 128 の倍数でなければならない。
  `Qwen3.8-Flash-Next`（`moe_intermediate_size = 640 = 5 × 128`）では、2 GPU の `TP=2`（`--tensor-parallel 2`）において 5 個の 128 要素ブロックをエキスパート番号の偶奇に応じて `3 ブロック / 2 ブロック` 交互に配置し（Mod-2 分割、全 512 エキスパートで両ランク各 1,280 ブロック均等、再量子化不要）、4 GPU の `TP=4`（`--tensor-parallel 4`）では各ランクに 1 個ずつ割り当てた上で残る 1 個を `expert_id % 4` のランクに配置する（Mod-4 分割）。
- MTP は PP と併用できない。モデルごとの条件は [MTP の設定](server.md#mtp-speculative-decoding)を参照。

## 制約

- PP > 1 では prefix cache を無効にする（`--prefix-cache 0`）。server は
  併用をエラーで拒否する。
- PP > 1 は DFlash2、MTP、hidden taps、`--dump-logits` と併用できない。
- PP と TP の組み合わせはモデルが対応する範囲に限る。
- `rotg4` KV（`rotg4` / `rotg4:k4v4` / `rotg4:k5v4`）は PP / TP と併用できる（head_dim=256 の `rotg4` 形式は各ランクの local kv_heads に従って独立に量子化・attention する）。`Qwen4-35B-A3B` の 2× R9700 TP=2 構成における `rotg4:k4v4` 起動例を後述する。

## R9700 2 枚または 4 枚で Flash モデルを実行する

Qwen3.8-Flash-Next EXL3-INT8（3.05 bpw / 4 bpw）は、PLE テーブルを含むモデルディレクトリを指定し、`--device 0,1` または `--device 0,1,2,3` で起動する。
TP=2 および TP=4 では BF16 または RotG4 KV（L2 Host KV オフロード併用を含む）を使用し、実行条件を満たすと永続メガカーネルを使う（TP=4 はデコード 1〜16 行、投機検証 2〜16 行、TP=2 は単一・小バッチデコード 1〜3 行および投機検証 2〜6 行で永続メガカーネル、上限を超える場合は通常の TP 実行に切り替え、条件を満たせば TP Segment Graph を使用）。`SHELF_FLASHNEXT_MEGAKERNEL=0` で無効にできる。
KV 形式は `--kv-cache-dtype bf16`、`fp8` または `rotg4:k4v4` で指定できる（`shelf-server` 最小起動時は既定で `rotg4:k4v4`）。
全方向 P2P が有効な環境では、層間のデバイス側バリアと末尾の `tp_argmax` までを単一の連続
HIP Graph で再生する（`SHELF_TP_CONTINUOUS_GRAPH=0` で従来の分割グラフ経路へ切り替え可能）。

Hy4-Flash EXL3-INT8 4 bpw を 4 枚で使う場合は `shelf-compute hy4 generate` に FP8 Engram 表（`--engram-dir`）と TP=4 用の配置表を渡す。DFly2 を使う場合は `--dfly-dir`
でドラフトモデルを指定する。[配置表の生成と起動例](hy4_flash.md)

## 2 枚の R9700 で Qwen4-35B-A3B を実行する

同じ PCIe スイッチに接続した Radeon AI PRO R9700（32 GiB）を 2 枚使用する。
`MODEL` には PLE テーブルを含む Qwen4-35B-A3B EXL3-INT8 4 bpw のディレクトリを指定する。
`rocm-smi --showtopoaccess` で双方向の P2P 接続を確認する。

```bash
./build/shelf-compute --model-dir "$MODEL" --device 0,1 --tensor-parallel 2 \
  --input-ids-file prompt.ids --max-new-tokens 32 --temperature 0 \
  --kv-cache-dtype bf16 --max-seq-len 32768 --prefill-chunk 2048
```

同時に複数のリクエストを処理する場合は `--serve-stdio` を使う。
KV の容量を優先するときは `--kv-cache-dtype rotg4:k4v4` を指定できる。

```bash
./build/shelf-compute --model-dir "$MODEL" --device 0,1 --tensor-parallel 2 \
  --serve-stdio --max-concurrent-requests 16 --max-num-batched-tokens 2048 \
  --prefill-chunk 2048 --max-seq-len 32768 --kv-cache-dtype rotg4:k4v4 --prefix-cache 0
```

## 4 枚の R9700 で Qwen4-35B-A3B を実行する

4 枚すべての組み合わせで双方向の P2P 接続を確認し、`--device 0,1,2,3 --tensor-parallel 4` を指定する。細粒度 P2P バッファを利用できる場合は Decode、BatchDecode、Verify に融合カーネルを使う。以下は MTP-2 を使う例。

```bash
./build/shelf-compute --model-dir "$MODEL" --device 0,1,2,3 --tensor-parallel 4 \
  --serve-stdio --max-concurrent-requests 16 --max-num-batched-tokens 2048 \
  --prefill-chunk 2048 --max-seq-len 32768 --kv-cache-dtype rotg4:k4v4 --prefix-cache 0 \
  --mtp --mtp-drafts 2
```

単発および継続バッチで MTP を使う場合は `--mtp --mtp-drafts 2` を追加する。融合 Verify の範囲は BF16 KV で 2〜8 行、RotG4 KV で 2〜64 行。バッチ全体の検証行数が上限を超えると標準経路を使う。単発の MTP とツリーを使わない DFlash2 は既定で候補をまとめて検証する。greedy でも通常生成と選択する ID が分岐する場合がある。貪欲生成で候補を 1 行ずつ検証するには `SHELF_MOE_SERIAL_VERIFY=1` を指定する。

単発・継続バッチの速度と greedy ID の比較は [性能記録](../perf/current.md#行数制限を適用した構成での再測定) を参照。

## 4 枚の R9700 で `shelf-server` のマルチレプリカ Data Parallel（`DP=2 × TP=2` / `DP=4`）を実行する

`shelf-server` の `--data-parallel`（別名 `--dp`）を使うと、複数の独立した `shelf-compute` レプリカを並列起動し、単一の OpenAI 互換エンドポイントからプレフィックスの一致と負荷に応じてリクエストを振り分けられる。

- **`DP=2 × TP=2`（大容量 KV・長文 512Ki/1Mi コンテキスト重視）**:
  同一 PCIe スイッチ上のペア（`0,1` と `2,3`）ごとに TP=2 レプリカを 2 基起動する。

```bash
./build/shelf-server \
    --model-dir "$MODEL" \
    --data-parallel 2 --tensor-parallel 2 --device 0,1,2,3 \
    --kv-cache-dtype rotg4:k4v4 --max-seq-len 524288 \
    --max-concurrent-requests 32 --max-num-batched-tokens 2048 --prefill-chunk 2048 \
    --mtp --mtp-drafts 2 --prefix-cache 1 --port 8123
```

- **`DP=4`（4× TP=1、最大スループット重視）**:

```bash
./build/shelf-server \
    --model-dir "$MODEL" \
    --data-parallel 4 --device 0,1,2,3 \
    --kv-cache-dtype rotg4:k4v4 --max-seq-len 32768 \
    --max-concurrent-requests 16 --max-num-batched-tokens 2048 --prefill-chunk 2048 \
    --mtp --mtp-drafts 2 --prefix-cache 1 --port 8123
```

`--max-concurrent-requests` は 1 レプリカあたりの同時実行数であり、クラスタ合計は `data_parallel * max_concurrent_requests` となる。一部のレプリカが停止しても、新しいリクエストは稼働中のレプリカが処理する。各レプリカの稼働状態・負荷・Prefix ヒット数は `GET /health` および `GET /v1/meta` で確認できる。Linux 環境では PLE テーブルの物理ページを匿名 `memfd` 経由でレプリカ間共有する。
