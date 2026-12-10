# マルチ GPU 実行

`shelf-compute` / `shelf-server` は pipeline parallel（PP）、expert parallel（EP）、
tensor parallel（TP）の 3 軸を受け付ける。8 GPU の例では次の割当になる。

```text
GPU 0 1 2 3 4 5 6 7
PP 0 0 0 0 1 1 1 1
EP 0 0 1 1 0 0 1 1
TP 0 1 0 1 0 1 0 1
```

- PP は layer を分割する（例: PP=2 で 0〜23 / 24〜47）。
- EP は routed expert の expert ID を分割する。
- TP は backbone、shared expert、routed expert の matrix 軸を分割する。
- MoE は TP reduce の後に EP reduce を行い、routed expert の部分和を集約する。
  shared expert は TP reduce にだけ参加する。
- EP=1 では全 expert を各 TP rank に複製し、TP が各 expert の行列を分割する。
- EP>1 かつ TP=1 で head 数が EP で割り切れる場合、qwen4exp は backbone も
  EP rank で分割する。Qwen3.8-Flash-Next EXL3 は EP=2 で backbone も分割し、
  EP=4 では既定（`--backbone-tp 0`）で KV head が 4 で割れないため backbone を複製する。
  `--backbone-tp` の明示値 1 と 2 は Qwen4Exp 形式のチェックポイントで使用できる。他の形式では既定値 0 を使う。
  同一 PCIe スイッチ内のペア（例: `0,1` と `2,3`）ごとに backbone を TP=2 分割したい場合は
  `--backbone-tp 2` を指定でき、`--backbone-tp 1` で複製を明示できる。
  EP=4 かつ expert TP=1 では `shared_expert` を層ごとに単一オーナー（`layer_idx % ep_size`）
  へ集約し、`lm_head` を 4 GPU の語彙分割（`248,320 / 4 = 62,080`）で実行する。
  qwen35moe の EP 単独構成は backbone を複製する。

`--device` には `pipeline_parallel * expert_parallel * tensor_parallel` 個の
GPU を、PP → EP → TP の順で指定する。

```bash
./build/shelf-server \
    --model-dir models/Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw \
    --pipeline-parallel 2 --expert-parallel 2 --tensor-parallel 1 \
    --device 0,1,2,3 \
    --prefix-cache 0 --port 8123
```

K128 一括セットを要求する量子化方式（例: EXL3 INT8 3.05bpw）では、
各 TP グループの後ろの rank に重みを多く割り当てる設計である。
これは前半 GPU がデスクトップ表示やマルチモーダル / MTP 層で VRAM を
消費するケースを想定しているが、現状は重み配置の実装まで配線されていない。

## モデルと量子化方式ごとの対応

| モデル | model_type | 構造 | 量子化 | PP | EP | TP |
| --- | --- | --- | --- | --- | --- | --- |
| `Qwen3.8-27B-Quark-AWQ-MXFP4` | `qwen3_5` | dense / 64 層 | MXFP4 | 対応 | — | 2 |
| `Qwen3.8-27B-EXL3-INT8-4bpw` | `qwen3_5` | dense / 64 層 | EXL3 INT8 4bpw | 対応 | — | 2 |
| `Qwen3.8-Flash-Next-Quark-MXFP4` | `qwen4_exp` | MoE / 48 層 / 512 expert | MXFP4 | 対応 | 2 / 4 | 2 |
| `Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw` | `qwen4_exp` | MoE / 48 層 / 512 expert | EXL3 INT8 3.05bpw | 対応 | 2 / 4 | 1 |
| `Qwen3.8-Flash-Next-EXL3-INT8-4bpw` | `qwen4_exp` | MoE / 48 層 / 512 expert | EXL3 INT8 4bpw | 未計測 | 4 | 1 |
| `Qwen3.8-Flash-Next-DFlash2` | `qwen3` | drafter / 5 層 | — | 未対応 | — | 1 |
| `Qwen4-35B-A3B-EXL3-INT8-4bpw` | `qwen4_moe` | MoE / 40 層 / 256 expert | EXL3 INT8 4bpw | 未計測 | 2 | 2 |

- `qwen4_exp` の PP は各 stage が担当地の層、QSA state、PLE state を持つ。
  stage 間では HyperConnection の stream 全体（`hc_count * hidden_size`）を
 受け渡す。PP=2 と single-stage で `GENERATED_IDS` が一致することを確認済み。
- MoE の routed expert は EP で expert ID を分割する。backbone、shared expert、
  および各 routed expert の行列は TP で分割する。EP=1 では全 expert を複製して
  TP で行列を分ける。EP=2 / 4 と EP=2 + TP=2 で生成列が TP=2 と一致することを
  実機で確認済み。
- EXL3 INT8 の routed expert は N と K が 128 の倍数でなければならない。
  `Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw` は routed expert の intermediate が 640 で、
  TP=2 では 320 になり 128 の倍数にならないため、TP>1 では起動できない。
  EP で expert ID を分ける構成（`--expert-parallel 2/4 --tensor-parallel 1`）は使える。
- dense model は EP で何も分割せず、EP グループごとに同じ計算を複製する
  （EP を増やしても高速化しない）。
  ただし QSA checkpoint がリポジトリに無いため実機検証は未実施。
- MTP は PP と併用できない。Qwen3.5 MoE の MTP block は routed expert の online
  MXFP4 再量子化を無効化したため未対応である（`mtp.md` 参照）。

## 制約

- PP > 1 では prefix cache を無効にする（`--prefix-cache 0`）。server は
  併用をエラーで拒否する。
- PP > 1 は DFlash2、MTP、hidden taps、`--dump-logits` と併用できない。
- PP stage 内の EP / TP 展開は配線済みである。routed expert の TP 分割は
  量子化形式の alignment 条件を満たす checkpoint だけが起動できる。
- `rotg4` KV（`rotg4` / `rotg4:k4v4` / `rotg4:k5v4`）は PP / EP / TP と併用できる（head_dim=256 の `rotg4` 形式は各ランクの local kv_heads に従って独立に量子化・attention する）。`Qwen4-35B-A3B` の 2× R9700 TP=2 構成における `rotg4:k4v4` 起動例を次節に示す。

## R9700 4 枚での Flash モデルの生成

Qwen3.8-Flash-Next EXL3-INT8 4 bpw は、PLE テーブルを含むモデルディレクトリを指定し、
`--device 0,1,2,3 --tensor-parallel 1 --expert-parallel 4` で起動する。
各 GPU が 128 個の routed expert と 1/4 の語彙分割 `lm_head` を受け持つ。
同一 PCIe スイッチに接続したペア（`0,1` と `2,3`）で backbone を 2 分割するハイブリッド構成は
`--backbone-tp 2` を追加する（`--backbone-tp 0` は自動、`1` は backbone 複製）。
KV 形式は `--kv-cache-dtype bf16`、`fp8` または `rotg4:k4v4` で指定できる。
ペアがより遠い PCIe 分岐をまたぐ順番であれば、起動時にエラーを返す。
全方向 P2P が有効な環境では、層間のデバイス側バリアと末尾の `tp_argmax` までを単一の連続
HIP Graph で再生する（`SHELF_TP_CONTINUOUS_GRAPH=0` で従来の分割グラフ経路へ切り替え可能）。

Hy4-Flash EXL3-INT8 4 bpw は `shelf-compute hy4 generate` に TP=4・EP=1
または TP=2・EP=2 に対応する配置表を渡す。DFly2 を使う場合は `--dfly-dir`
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

EP=2（`--expert-parallel 2 --tensor-parallel 1`、`axes_overlap` により attention は 2 分割・routed expert は各 GPU に 128 個ずつ配置）も Decode / BatchDecode / Verify Megakernel に対応する。

```bash
./build/shelf-compute --model-dir "$MODEL" --device 0,1 --expert-parallel 2 --tensor-parallel 1 \
  --serve-stdio --max-concurrent-requests 16 --max-num-batched-tokens 2048 \
  --prefill-chunk 2048 --max-seq-len 2048 --kv-cache-dtype bf16 --prefix-cache 0
```

単発および継続バッチで MTP を使う場合は `--mtp --mtp-drafts 2` を追加する。融合 Verify の範囲は BF16 KV で 2～8 行、ROTG4 KV で 2～16 行。バッチ全体の検証行数が上限を超えると標準経路を使う。単発の MTP とツリーを使わない DFlash2 は既定で候補をまとめて検証する。greedy でも通常生成と選択する ID が分岐する場合がある。候補を 1 行ずつ検証するには `SHELF_MOE_SERIAL_VERIFY=1` を指定する。

単発・継続バッチの速度と greedy ID の比較は [性能記録](../perf/current.md#行数制限を適用した構成での再測定) を参照。

## 4 枚の R9700 で `shelf-server` のマルチレプリカ Data Parallel（`DP=2 × EP=2` / `DP=4`）を実行する

`shelf-server` の `--data-parallel`（別名 `--dp`）を使うと、複数の独立した `shelf-compute` レプリカを並列起動し、単一の OpenAI 互換エンドポイントから Prefix アフィニティ認識＋負荷分散ルーティングで処理できる。

- **`DP=2 × EP=2`（大容量 KV・長文 512Ki/1Mi コンテキスト重視）**:
  同一 PCIe スイッチ上のペア（`0,1` と `2,3`）ごとに EP=2 レプリカを 2 基起動する。

```bash
./build/shelf-server \
    --model-dir "$MODEL" \
    --data-parallel 2 --expert-parallel 2 --device 0,1,2,3 \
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
