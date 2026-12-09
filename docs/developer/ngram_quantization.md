# N-gram table 量子化形式

N-gram / Engram / PLE 埋め込み table のモデル非依存の保存形式を定義する。
Qwen4-35B-A3B、Qwen3.8-Flash-Next、Hy4-Flash、DeepSeek-V4.1-Flash などの同等の table 構造を対象とする。
Qwen4 系モデルの PLE は本形式を直接読み込み、head ごとの行を復号する（CPU フォールバックおよび直接 GPU gather の双方で対応）。
Hy4 の Engram は本形式に変換してオフラインで復号できる。Hy4-flash の推論ローダーは専用の FP8 Engram 表を使用する。
既存の線形重み用 `shelf_quantization.json` とは別の形式である。
初期評価の経緯は [offline 評価](../research/20261121/ngram_q_offline_eval.md)、
[Hy4 評価](../research/20261121/ngram_q_step2_hy4.md)、
[PopQA 生成評価](../research/20261121/ngram_q_step3_popqa_gen.md) を参照する。

## プロファイルと codec

識別子は `format = "ngram-q"`、`version = 1` とする。
受理する `(profile, codec, bits)` の組み合わせは次の 5 通りのみに固定し、不一致は fail-closed で拒否する。

| 名称 | manifest の `profile` | manifest の `codec` | `bits` / `group_size` | 契約 |
| --- | --- | --- | --- | --- |
| Ngram4 | `ngram4` | `lloyd-row-f16` | 全 table 4-bit（`group_size` なし） | 1D Lloyd–Max codebook 参照。Hugging Face 公開の既定プロファイル |
| Ngram5 | `ngram5` | `lloyd-row-f16` | 全 table 5-bit（`group_size` なし） | 1D Lloyd–Max codebook 参照。品質重視の 5-bit プロファイル |
| mixed | `mixed` | `lloyd-row-f16` | table / head 単位で 4-bit と 5-bit を混在（`group_size` なし） | 両 bit 幅を少なくとも一つずつ含む |
| Ngram6 | `ngram6` | `int6-w32-f16` | 全 table 6-bit、`group_size = 32` | LUT 不要の 32 要素ブロック対称整数量子化 |
| Ngram8 | `ngram8` | `int8-row-f16` | 全 table 8-bit（`group_size` なし） | LUT 不要の行単位対称整数量子化 |

## コンテナと配置

bundle root の `ngram_manifest.json` と、manifest が参照する safetensors shard で構成する。
各 table / head は元の行順を保持する独立した論理 table とし、固定幅の行を連続して保存する。
行単位の追加 padding はない。SSD の 4 KiB alignment が必要な配置では、行ではなく
shard または転送 block の境界で確保する。safetensors の tensor 内には追加しない。

各 table の一意な `id` を `<table_key>` とし、tensor 名は次の命名規則に固定する。該当 table の tensor はすべてその table の `shard` に置く。

### `lloyd-row-f16`（`ngram4` / `ngram5` / `mixed`）

| 役割 | tensor 名 | dtype と shape | 内容 |
| --- | --- | --- | --- |
| `codes` | `<table_key>.codes` | `U8 [rows, ceil(dim * bits / 8)]` | 行ごとに pack した index |
| `scale` | `<table_key>.scale` | `F16 [rows]` | 行ごとの非負有限 scale |
| `codebook` | `<table_key>.codebook` | `F16 [2^bits]` | table / head ごとに共有する有限かつ単調非減少・最大絶対値 1 の値 |

### `int6-w32-f16`（`ngram6`）

| 役割 | tensor 名 | dtype と shape | 内容 |
| --- | --- | --- | --- |
| `codes` | `<table_key>.codes` | `U8 [rows, ceil(dim * 6 / 8)]` | 行ごとに pack した 6-bit 符号なし整数 `u ∈ [0, 62]`（`u = 63` は不正） |
| `scale` | `<table_key>.scale` | `F16 [rows, ceil(dim / 32)]` | 32 要素ブロックごとの非負有限 `absmax` |

`codebook` tensor は存在しない（manifest に `codebook_tensor` を書かず、shard 内にも `<table_key>.codebook` を置かない）。

### `int8-row-f16`（`ngram8`）

| 役割 | tensor 名 | dtype と shape | 内容 |
| --- | --- | --- | --- |
| `codes` | `<table_key>.codes` | `I8 [rows, dim]` | 符号付き 8-bit 整数 `q ∈ [-127, +127]`（`-128` は不正） |
| `scale` | `<table_key>.scale` | `F16 [rows]` | 行ごとの非負有限 `absmax` |

`codebook` tensor は存在しない（manifest に `codebook_tensor` を書かず、shard 内にも `<table_key>.codebook` を置かない）。

## bit packing と復号

bit packing を伴う codec（4-bit / 5-bit / 6-bit）は、各行の先頭を bit 0 とする little-endian bit stream であり、行をまたいで pack しない。最終 byte の未使用上位 bit は必ず 0 とする。

- **4-bit（`lloyd-row-f16`）**: 1 byte に 2 要素を格納する。偶数列は `byte & 0x0F`、奇数列は `byte >> 4`。
- **5-bit（`lloyd-row-f16`）**: 8 要素を 5 byte に格納し、列 `c` は bit `5*c .. 5*c+4` を使う。
- **6-bit（`int6-w32-f16`）**: 4 要素を 3 byte に格納し、列 `c` は bit `6*c .. 6*c+5` を使う。符号なし値 `u ∈ [0, 62]` が符号付き整数 `q = int(u) - 31 ∈ [-31, +31]` に対応する（`u == 63` は拒否）。
- **8-bit（`int8-row-f16`）**: 1 要素 1 byte の `I8` 配列としてそのまま格納する（`-128` は拒否）。

復号式とゼロ正規表現は次のとおりである。

- **`lloyd-row-f16`**:
  - 通常行: `val[r, c] = fp32(scale[r]) * fp32(codebook[code[r, c]])`。
  - ゼロ行正規表現: `scale[r] == +0.0` かつ行の `codes` 全 byte が `0`。復号時は codebook に関係なく全要素を厳密な `+0.0` とする。
- **`int6-w32-f16`**:
  - ブロック番号 `g = c >> 5`。
  - 通常ブロック: `val[r, c] = (fp32(scale[r, g]) * (1.0f / 31.0f)) * float(int(u[r, c]) - 31)`。
  - ゼロブロック正規表現: `scale[r, g] == +0.0` かつブロック内の全要素が `u == 31`（`q == 0`）。復号時は全要素を厳密な `+0.0` とする。
- **`int8-row-f16`**:
  - 通常行: `val[r, c] = (fp32(scale[r]) * (1.0f / 127.0f)) * float(int8(codes[r, c]))`。
  - ゼロ行正規表現: `scale[r] == +0.0` かつ行の全要素 `codes[r, c] == 0`。復号時は全要素を厳密な `+0.0` とする。

## manifest

`ngram_manifest.json` は JSON object とし、次の項目を必須とする。

| 項目 | 型と意味 |
| --- | --- |
| `format` | 文字列 `ngram-q` |
| `version` | 整数 `1` |
| `profile` | `ngram4`、`ngram5`、`mixed`、`ngram6`、`ngram8` のいずれか |
| `codec` | `lloyd-row-f16`、`int6-w32-f16`、`int8-row-f16` のいずれか（`profile` と一致必須） |
| `source_model` | 元 checkpoint を識別する空でない文字列 |
| `tables` | 空でない table object の配列 |

各 `tables` 要素は次の項目を持つ。

| 項目 | 型と意味 |
| --- | --- |
| `id` | bundle 内で一意な空でない文字列。tensor 名の `<table_key>` |
| `name` | 元 checkpoint の table を識別する空でない文字列 |
| `layer` | 元モデルの layer を示す 0 以上の整数 |
| `ngram_order` | N-gram の次数を示す正の整数 |
| `head` | table 内の head を示す 0 以上の整数 |
| `rows`, `dim` | 正の整数 |
| `bits` | 整数 `4`、`5`、`6`、`8` のいずれか（`profile` / `codec` と一致必須） |
| `group_size` | `int6-w32-f16` のみ必須で整数 `32`。他 codec では省略必須 |
| `shard` | bundle root からの相対 safetensors ファイルパス |
| `codes_tensor`, `scale_tensor` | 上記の命名規則に従う tensor 名 |
| `codebook_tensor` | `lloyd-row-f16` のみ必須（`<table_key>.codebook`）。`int6-w32-f16` / `int8-row-f16` では省略必須 |

## 変換

### `lloyd-row-f16`（`ngram4` / `ngram5` / `mixed`）

head / table ごとに独立した標本から 1D Lloyd–Max で `2^bits` 点の codebook を学習する。
学習した codebook は最大絶対値が 1 になるよう正規化し、F16 に丸めて保存する。
保存後も `max(abs(codebook)) == 1` とする。全標本がゼロなどで正規化できない場合、
変換は失敗する。出力射影重みを使った最適化は行わない。

各行は保存された F16 codebook の値を用い、最近傍 index の割当と行 L2 誤差を最小にする
非負 scale の適合を 3 回反復する。得られた scale を F16 に丸め、丸め後の scale で
最近傍 codebook index を確定して pack する。scale が `+0.0` に丸められた行は
ゼロ行の正規表現を使う。最近傍が同距離なら小さい index を選ぶ。

### `int6-w32-f16`（`ngram6`）

codebook 学習を行わない 1 パス変換である。各行の 32 要素ブロック `g` ごとに
`absmax = max_{c in g} |x[r, c]|` を求め、F16 へ丸めた `s_f16` を保存する。
`s_f16 == +0.0` ならブロック内全要素を `u = 31`（ゼロブロック正規表現）とする。
それ以外は `q = clamp(round_nearest_even(x[r, c] * 31.0f / fp32(s_f16)), -31, 31)`、
`u = uint8(q + 31)` を 6-bit little-endian で pack する。

### `int8-row-f16`（`ngram8`）

codebook 学習を行わない 1 パス変換である。各行ごとに
`absmax = max_c |x[r, c]|` を求め、F16 へ丸めた `s_f16` を保存する。
`s_f16 == +0.0` ならゼロ行正規表現（全要素 `0`）とする。
それ以外は `q = clamp(round_nearest_even(x[r, c] * 127.0f / fp32(s_f16)), -127, 127)` を
`I8` として保存する。

## ロード時の検証

loader は使用前に manifest、参照先、全 tensor の内容を検証し、次の場合は
`Status::invalid_argument` または `Status::unsupported` で拒否する。暗黙の fallback はしない。

- 未知の `format` / `version` / `codec` / `profile`、`profile`・`codec`・`bits`・`group_size` の不一致、必須項目の欠落や不要項目（LUT 不要 codec の `codebook_tensor`、`int6-w32-f16` 以外の `group_size`）の混入、不正な型・値。
- `rows == 0`、`dim == 0`、table ID の重複、tensor 名の規則違反、tensor の欠落、LUT 不要 codec の shard 内における予期しない `<table_key>.codebook` tensor、shape / dtype の不一致またはサイズ計算の overflow。
- scale の NaN / Inf、負値、`-0.0`、またはゼロ行 / ゼロブロックの正規表現違反。
- `lloyd-row-f16`: codebook の NaN / Inf、非単調、または最大絶対値が 1 でない場合。
- `int6-w32-f16`: コード値 `u == 63` の混入、または末尾未使用 bit が非ゼロの場合。
- `int8-row-f16`: コード値 `-128`（`0x80`）の混入。
- `lloyd-row-f16`: codes の末尾未使用 bit が非ゼロの場合。
- 絶対パスや `..`、symbolic link などにより bundle root 外を参照する shard。

## 拡張と変換ツール

新方式は `codec` ID または `version` を追加して表し、既存 codec の契約を変更しない。

変換・検査には `tools/quantize/ngram_quantize.py` の `convert` / `verify` を使う。
`convert --source-model <モデル名>` は公開用のモデル識別子を manifest の `source_model` に記録する。省略時は入力ディレクトリ名を使う。
`--profile` は `ngram4` / `ngram5` / `mixed` / `ngram6` / `ngram8` を指定できる。
`--tensor-spec` は `name`, `layer`, `ngram_order`, `head` を持つオブジェクトの JSON 配列、
`--bits-map` は tensor 名から bit 幅への JSON オブジェクトを指定する。
`--model-family auto|hy4|qwen4exp` は `config.json` と入力ディレクトリ内の safetensors shard 構造から layer、次数、head を自動決定する（PLE 対象 shard と `config.json` のみを含むディレクトリから直接変換できる）。
Hy4 の連結 table と Qwen の shard は head ごとに分割する。ほかの構造は `--tensor-spec` で明示する。
Python には NumPy、実行時には `shelf_ngram_quant_c` 共有ライブラリが必要である。
