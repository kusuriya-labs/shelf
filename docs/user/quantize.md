# EXL3-INT8 量子化と品質確認

`tools/quantize/shelf_quantize.py` は BF16 checkpoint を Shelf の **EXL3-INT8（mul24）** 形式に変換し、出力を自動検査する。元の checkpoint は変更しない。出力先と作業領域には十分な空き容量を用意する。

公開済みの EXL3-INT8（mul24）checkpoint（例: [kusuriya-labs/Qwen3.8-27B-EXL3-INT8 (`--revision 3.05bpw`)](https://huggingface.co/kusuriya-labs/Qwen3.8-27B-EXL3-INT8/tree/3.05bpw)）を利用する場合は、ダウンロードしたディレクトリをそのまま `--model-dir` へ渡せる。

## 形式契約（EXL3-INT8 mul24 と Ngram4 / Ngram5 / Ngram6 / Ngram8）

Shelf の EXL3-INT8 ランタイムおよび `tools/quantize/validate_exl3.py` が受理する形式は次のとおりである。

- **`config.json`**: `quantization_config.quant_method == "exl3"`（または `text_config.quantization_config`）。
- **線形層 tensor**: 各 `<prefix>` に `.trellis`（`I16 [k/16, n/16, 8*rate_x2]`、K と N は 128 の倍数）、`.suh`（`F16 [k]`）、`.svh`（`F16 [n]`）、`.mul1`（`I32` scalar、値は **`0x00DCD12D`**）の 4 つを持つ。
- **非対応・拒否される形式**:
  - `.s0` tensor を含む checkpoint は使用できない（検証・ロードとも拒否）。
  - 旧 int8grid 形式、`.mcg` codebook、`0x00DCD12D`（mul24）以外の multiplier、および旧 `exl3_ngram_trellis`（`ngram_embedding.safetensors`）は拒否される。
- **N-gram table（`Ngram4` / `Ngram5` / `Ngram6` / `Ngram8`）**: PLE / N-gram 埋め込みテーブルを持つ対応モデル（Qwen3.8-Flash-Next、Qwen4-35B-A3B / `Qwen4MoeForConditionalGeneration`）では、bundle root に `ngram_manifest.json`（`format: "ngram-q"`, `profile: "ngram4" | "ngram5" | "mixed" | "ngram6" | "ngram8"`）と対応 safetensors shard を同梱できる。仕様の正本は [../developer/ngram_quantization.md](../developer/ngram_quantization.md)。

## 準備

Linux 環境で、R9700（gfx1201 / ROCm + ROCm 対応 PyTorch）または NVIDIA CUDA GPU（Turing `sm_75` 以降 + CUDA 対応 PyTorch）を用意する。Python 3.10.11 以降と、`tools/quantize/exl3_int8/pyproject.toml` に記載された Python 依存パッケージが必要である。`distill` サブコマンドによる KL 蒸留には `transformers`、品質確認用 `bench` ビルドには [build.md](build.md) の手順が必要である。

対応モデル系統には Qwen3.5 / Qwen3.8 系、Qwen4-35B-A3B（`Qwen4MoeForConditionalGeneration`）、Hy-MT3（`HunYuanDenseV1ForCausalLM`、post-RoPE QK norm および `ntk_alpha` / `dynamic` RoPE 対応）、Inkling-2-Mini、Mistral 5（`Mistral5ForCausalLM` / `params.json` + オンザフライ MXFP4 復元）等が含まれる。

ROCm 環境では、使用する GPU の UUID を `rocminfo` で確認する。以下の UUID は使用する R9700 の値に置き換える。

```bash
export ROCR_VISIBLE_DEVICES=GPU-<R9700のUUID>
export HIP_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8
python tools/quantize/shelf_quantize.py build-ext --backend auto
```

CUDA 環境（NVIDIA T4 `sm_75` 等を含む）でも同じコマンドで `TORCH_CUDA_ARCH_LIST` を自動検出し、ネイティブ `exllamav3_ext` 拡張（`--backend cuda` 明示も可、Triton フォールバックなし）をビルドして mul24 multiplier（`0x00DCD12D`）を検査する。変換時も同じ検査を行う。

## 変換と検査

```bash
python tools/quantize/shelf_quantize.py convert \
  --model /path/to/model-bf16 --output /path/to/output \
  --work /path/to/work --bpw 4.0 --threads 8
```

既定の calibration データと seed 0 を使用する。必要に応じて `--calibration`、`--cal-rows`、`--cal-cols`、`--seed` を指定できる。指定した `--bpw` は主な重みの目標であり、すべての tensor が同じ bit 幅になるわけではない。`--embed-quant int8_w32`（既定）では `embed_tokens` を事前量子化 INT8 W32（`.int8_w32` + `.int8_w32_scales`、約 1.0625 B/elem）として保存し、`--embed-quant bf16` を指定すると従来の BF16 形式で保存する。`--head-bits`（`1..8` または `16`、省略時は `convert.py` の既定値）で `lm_head.weight` のビット幅を指定でき、`--head-bits 16` を指定すると `lm_head.weight` を BF16 のまま保持する。`--hc-no-mixer` を指定すると、Qwen4 の HyperConnection 量子化時にも最終の `hyper_connection_mixer` を BF16 維持とする。入力ディレクトリに Clef-2 等の `joint_head.safetensors` / `joint_head_config.json` / `joint_schema_model.py` が存在する場合は、出力ディレクトリへ自動でパッケージ化し、`quantize_report.json` に `head_bits`、`hc_include_mixer`、`decision_head_files` を記録する。変換後に形式検査（`validate_exl3.py`）が実行され、成功すると出力先に `quantize_report.json` が作られる。後から形式だけを検査するには次を実行する。

```bash
python tools/quantize/shelf_quantize.py validate /path/to/output
```

### 中断した変換を再開する

新規の変換では専用の作業ディレクトリを指定する。中断後は、同じ `--work` に保存された `args.json` とチェックポイントから、最後に保存したモジュールの続きに戻れる。最初のチェックポイントでは校正からやり直す。

```bash
python tools/quantize/shelf_quantize.py convert --resume --work /path/to/work
```

`--model`、`--output`、`--bpw`、`--seed` などは省略できる。入力モデル、ビット幅、出力層や埋め込みの形式、校正条件、Cholesky 分解の精度、シードを変更する場合は新しい作業ディレクトリを使う。GPU 構成は `--devices` で変更できる。変更時に `--device-ratios` を省略すると以前の比率は解除される。作業中に入力ファイルの内容を変更しないこと。

`--no-checkpoint` で始めた変換、ラッパーの設定を保存していない旧形式のジョブ、`--low-disk` で既に正常終了した変換は、このコマンドでは再開できない。

出力先には専用のディレクトリを指定し、作業ディレクトリをその中に置かない。出力先の親ディレクトリに新しいモデルを組み立て、検証とレポート作成が成功してから出力先と切り替える。既存の出力がある場合は新旧両方を保持できる空き容量と、Linux の `renameat2(RENAME_EXCHANGE)` に対応するファイルシステムが必要になる。出力先の直下にシンボリックリンクや `tokenizer-compat` 以外のディレクトリがある場合は別の出力先を使う。旧モデルのシャードや連番付きの INT8 シャードは引き継がない。

### 複数 GPU で変換する

`convert`（別名 `quantize`）は既定で GPU 0 を使う。`--devices auto` は PyTorch から見える全 GPU を選ぶ。特定の GPU を使う場合は、可視デバイス内の番号を `--devices 1,0` のように指定する。先頭が校正結果を集約する GPU になる。ROCm で上記の単体 GPU 用の環境変数を設定した場合は、使用する全 GPU がプロセスから見えるように設定し直す。異なる GPU アーキテクチャを組み合わせる場合は、それぞれを拡張のビルド対象に含める。例えば V620 と R9700 の組み合わせでは、ビルド時に `PYTORCH_ROCM_ARCH="gfx1030;gfx1201"` を指定する。

```bash
python tools/quantize/shelf_quantize.py convert --devices auto \
  --model /path/to/model-bf16 --work /path/to/work --output /path/to/output --bpw 4
```

処理速度が異なる GPU では、例えば `--devices 1,0 --device-ratios 2,1` と指定すると、校正行やタイルをおおむね 2 対 1 に分ける。線形層と MoE expert の量子化では、先に終わった GPU が残りの仕事を引き受ける。比率を省略すると実測速度を利用する。`quantize_report.json` の `devices` は選択した番号の配列、`device_ratios` は指定した比率の配列（自動配分時は `null`）である。

この指定が適用されるのは EXL3 変換工程である。`quantize-embed`、`quantize-qwen4-hc`、N-gram テーブルの変換は、それぞれ独自の処理を使う。

### 既存モデルの `embed_tokens` 高速 INT8 W32 変換（`shelf_quantize.py quantize-embed`）

既存の BF16 `embed_tokens` / `embed.weight` を持つチェックポイント（EXL3-INT8 / FP8 / BF16）に対して、再量子化なしで対象シャードと `model.safetensors.index.json` のみを高速に変換・原子的置換する。

```bash
python tools/quantize/shelf_quantize.py quantize-embed --model /path/to/model --out-dir /path/to/out
python tools/quantize/shelf_quantize.py quantize-embed --model /path/to/model --in-place
```

- `--out-dir`: 未変更シャードをハードリンク（ファイルシステムを跨ぐ場合はコピー）で再利用し、対象シャードのみ書き換えて新規ディレクトリへ出力する。
- `--in-place`: 対象シャードおよび `model.safetensors.index.json` のみを一時ファイル経由で原子的置換する。

### 既存 DFlash2 モデルの `candidate_selector` codebook 高速 INT8 W32 変換（`shelf_quantize.py quantize-dflash2-codebooks`）

既存の BF16 `candidate_selector.predecessor_codebook` / `candidate_selector.successor_codebook` を持つ DFlash2 チェックポイント（BF16 / EXL3-INT8 / FP8 / `shelf_quantization.json` bundle）に対して、codebook のみを事前量子化 INT8 W32（`<base>.int8_w32` (`I8`) + `<base>.int8_w32_scales` (`F16`)、`int8_w32_fp16_g32`）へ高速変換する。`--in-place` / `--out-dir` の原子的置換・ハードリンク・ロールバック保証は `quantize-embed` と同一である。

```bash
python tools/quantize/shelf_quantize.py quantize-dflash2-codebooks --model /path/to/dflash2 --out-dir /path/to/out
python tools/quantize/shelf_quantize.py quantize-dflash2-codebooks --model /path/to/dflash2 --in-place
```

また、BF16 DFlash2 モデルから block128 FP8 の Shelf bundle を生成する `tools/quantize/dflash2_quantize.py --format fp8` は既定で `--codebook-quant int8_w32` を適用する（従来の BF16 codebook を維持する場合は `--codebook-quant bf16` を指定する）。非 EXL3 の `int8_w32` チェックポイントを単独検査する場合は `python tools/quantize/shelf_quantize.py validate --allow-non-exl3 /path/to/out` を使用する。

### 既存 Inkling-2 モデルの `attn.gate_attn`・`controllers` 高速 INT8 W32 変換（`shelf_quantize.py quantize-inkling2-int8`）

既存の BF16 `attn.gate_attn.weight` および `controllers.{attn,k,v,mlp}.{down,gain,forget}_weight` を持つ `inkling2_loop` チェックポイント（EXL3-INT8 / BF16）に対して、EXL3 重みの再量子化なしで対象重みのみを事前量子化 INT8 W32（`<base>.int8_w32` (`I8`) + `<base>.int8_w32_scales` (`F16`)、`group_size=32`、`int8_w32_fp16_g32`）へ変換し、`quantization_config.json`（`tensor_storage`）と `model.safetensors.index.json` を更新する（`attn.wr_du` や `mlp.gate` は BF16 のまま維持される）。`--out-dir` / `--in-place` のハードリンク・原子的置換・ロールバック動作は `quantize-embed` と同一である。

```bash
python tools/quantize/shelf_quantize.py quantize-inkling2-int8 --model /path/to/inkling2 --out-dir /path/to/out
python tools/quantize/shelf_quantize.py quantize-inkling2-int8 --model /path/to/inkling2 --in-place
```

### 既存 Qwen4 モデルの HyperConnection 高速 INT8 W32 ハイブリッド変換（`shelf_quantize.py quantize-qwen4-hc`）

Qwen4（`qwen4_moe` / `qwen4_moe_text` / `qwen4_exp`）の既存チェックポイント（EXL3-INT8 / MXFP4 / BF16）に対し、主幹重みの再量子化なしで各層の `{attn,mlp}_hyper_connection.input_mix_weight_{down,up}` および `hyper_connection_mixer.input_mix_weight_{down,up}` を事前量子化 INT8 W32（`<base>.int8_w32` (`I8`) + `<base>.int8_w32_scales` (`F16`)、`group_size=32`、`int8_w32_fp16_g32`）へ変換し、`quantization_config.json`（`tensor_storage`）と `model.safetensors.index.json` を更新する。

既定の `--hc-quant-min-layer 20` では `L0..L19`（および `mtp.*`）の BF16/FP16 を保持したまま `L20..L39` と `hyper_connection_mixer` のみを `Int8W32` 化する（`--no-mixer` で mixer を除外、`--hc-quant-min-layer` で層境界を変更可能）。`convert` コマンドの既定 `--hc-quant auto` は、40 層・`hc_lowrank=256` の `qwen4_moe` / `qwen4_moe_text` 構成（`Qwen4-35B-A3B`）のみに `int8_w32`（`--hc-quant-min-layer 20`）を自動適用し、それ以外のモデル（48 層・`hc_lowrank=320` の `qwen4_exp` 等）は明示的に `--hc-quant int8_w32` を指定しない限り `bf16` を維持する（`--hc-quant bf16` で常に BF16 維持）。[Qwen3.8-Flash-Next の HC 量子化の品質測定](../perf/current.md#hc-量子化の品質測定)。

```bash
python tools/quantize/shelf_quantize.py quantize-qwen4-hc --model /path/to/qwen4 --out-dir /path/to/out
python tools/quantize/shelf_quantize.py quantize-qwen4-hc --model /path/to/qwen4 --in-place --hc-quant-min-layer 20
```

### Clef-2（`JointSchemaHead` 搭載モデル）の量子化

`Cloudflare/clef-2` などの `JointSchemaHead` 搭載 Qwen4-MoE モデルは、決定ヘッドが `lm_head.weight` の語彙行埋め込み（`lexical_options`）と最終 `hyper_connection_mixer` 出力（`token_hidden`）を参照するため、`--head-bits 16` と `--hc-no-mixer` を指定して量子化する。

```bash
python tools/quantize/shelf_quantize.py convert \
  --model /path/to/clef-2 \
  --output /path/to/clef-2-exl3-4bpw \
  --work /path/to/work \
  --bpw 4.0 --head-bits 16 --hc-no-mixer --embed-quant int8_w32
```

- `--head-bits 16`: `lm_head.weight` を BF16 のまま保持する（`JointSchemaHead` が直接語彙埋め込みを参照するため必須）。ヘッドの重みと設定の片方だけが存在する場合や、搭載モデルでこの指定がない場合は変換前に停止する。変換器が FP16 を出力した場合、原典の同形状の BF16 重みを復元する。アダプター統合で出力層の値が変わった場合は、統合済みの値を BF16 に変換する。
- `--hc-no-mixer` は主幹の最終 `hyper_connection_mixer` を INT8 化の対象から外し、変換器が FP16 で保存した射影と正規化の重みを原典の BF16 から復元する。MTP 側のミキサーは変更しない。
- 自動パッケージ化: 入力ディレクトリに `joint_head.safetensors` / `joint_head_config.json` / `joint_schema_model.py` が存在する場合、出力ディレクトリへ自動で同梱される（`joint_head.safetensors` は同一ファイルシステム上でハードリンク、跨ぐ場合はコピー）。
- `validate_exl3.py`: `joint_head.safetensors` と `joint_head_config.json` のペア存在、122 本の BF16 テンソル名・形状・有限性、`hidden_size` 一致、および BF16 の `lm_head.weight` の存在・語彙行数・列数・有限性を検査する。

主な線形層を交互幅で量子化するには `--bpw 2.5`、`--bpw 3.5`、`--bpw 4.5` のいずれかを指定する。例えば 3.5 bpw のタイルには 3 ビットと 4 ビットのシンボルが各 128 個入る。出力ヘッドや量子化対象外の重みを含む配布ファイル全体の平均は異なる。

- 既定では、低レベル変換器 `exl3_int8/convert.py --recipe` によるテンソル別の配分を除き、`self_attn`（`indexer` / `compressed_indexer` / `index_qk_proj` を除く）および共有エキスパート（`shared_expert` / `shared_experts` / `shared_mlp`）の線形層のうち目標レートが 5 bpw 未満のものを 5 bpw へ底上げする（既存の 5 bpw 以上・`lm_head`・Vision・`linear_attn`（GDN）・ルーテッド expert は変更しない。MTP 層も `mtp_bits <= 8` のときは同様に 5 bpw 未満の対象を保護する）。この既定保護を無効にする場合は `--no-min-attn-shared-5bit` を指定する。
- `--projection-bpw` は `gate`・`up`・`down`・`shared_expert`・`attn`（`indexer` を除く主幹 `self_attn` 全体）・`attn_q`（`q_proj` / `q_a_proj` / `q_b_proj`）・`attn_kvo`（`k_proj` / `v_proj` / `o_proj` / MLA の `kv_a_proj_with_mqa`・`kv_b_proj`）を指定できる（例: `--projection-bpw gate=3 --projection-bpw up=3 --projection-bpw down=4.5` や `--projection-bpw shared_expert=6 --projection-bpw attn_kvo=6`）。`shared_expert`・`attn`・`attn_q`・`attn_kvo` で明示したレートは既定の 5 bpw 底上げより優先される。
- Qwen4 の主幹を 4 bpw、全 Attention 層の `self_attn.{k_proj,v_proj,o_proj}` を 6 bpw にするには `--bpw 4 --projection-bpw attn_kvo=6` を指定する（既定保護により `self_attn.q_proj` と `shared_expert` および MTP の該当層は 5 bpw、QSA indexer・GDN・ルーテッド expert は 4 bpw となる）。出力ヘッド・Vision・MTP には各部の設定を使う。
- `--reuse-exl3 <dir>` には、同じ元チェックポイントから作成した EXL3-INT8（mul24）を指定する。入力・作業・出力とは別のディレクトリを使う。テンソル名と形状だけでは元モデルのリビジョンを識別できない。変換器はアダプターの併用と、再利用元にアダプターの適用記録がある場合を拒否する。
- 再利用元に記録された `out_scales` が今回の設定（既定は `always`）と一致することが必要。ビット幅、格納形式、スケールの形状・型、バイアスが適合し、スケールとバイアスがすべて有限の行列をそのままコピーし、ほかの行列を元モデルから量子化する。校正には両方を組み合わせた層の出力を使う。複数シャードを出力した場合は `model.safetensors.index.json` も生成する。
- 既定の校正データは同梱のウェブ文書、コード、多言語文書、技術文書、百科事典、物語から指定行数・列数を切り出す。Qwen4 の MoE は各 expert に割り当てたトークンで down 射影を校正する。有効行数が 1,024 未満のときは、不足する行数に応じて同じ層の全 expert の平均 Gram 行列を加える。
- Hessian の対角減衰係数は `--sigma-reg 0.025` が既定で、`0.01` も指定できる。入力側のブロック LDL 分解では既定で FP64 を使う。分解に失敗するか Cholesky 因子の対角要素の最大値と最小値の比が大きすぎると、減衰を増やして再試行する。従来の計算に戻すには `--cholesky-precision fp32 --no-svh-refit` を指定する。
- 出力スケールを使う場合、既定で量子化後に `svh` を再計算する。FP16 で保存する `suh` と `svh` を使い、重み付き二乗誤差の増えない候補を採用する。無効にするには `--no-svh-refit` を指定する。
- `--h-out <path>` には、射影の完全名または層名（例 `model.layers.2`、`layers.2`）をキーとする safetensors を渡す。各値は出力次元に合わせた正方行列で、同じ層の射影で共有できる。入力側の校正が有効でキーの一致した射影に両側 LDLQ を適用する。`--two-sided-targets` は `down`、`dense_out`、`down_and_dense_out`（既定）、`all` から選ぶ。出力側の減衰は `--sigma-reg` と同じで、`--h-out-sigma-reg` で 0 以上の値を指定できる。`--rowblk-mixed` との併用はできない。
- `--pack-mode single-doc` は文書をまたがず、短い行の末尾を埋め、埋めた位置を集計から除く。`--calibration` と `--self-calib` は、整形済みの `input_ids` を持つ safetensors または JSON 配列・JSONL（`messages`、`prompt` と `response`、または `text`）を受け付ける。整形済みの行はそのまま使う。`--self-calib-ratio` は自己生成した行の割合で、既定は 0.25。指定行数に掛けて最も近い整数に丸め、最低 1 行を採用する。
- `--assistant-only` は会話の応答位置だけを集計する。整形済みの入力には `kl_mask`、`assistant_mask`、`loss_mask` のいずれか、または外部マスクを用意する。`--kl-mask <path>` は混合後の行順に合わせた非負の重み（行数 × 列数の safetensors または `.pt`）で、既存のマスクに掛け合わせる。同梱文書には応答の区別がないため、応答限定時は外部マスクのない同梱行を集計しない。全行で有効な位置が 0 件なら停止する。
- `--sensitivity-file <path>` には、射影または expert の完全名をキー、感度または `{"kl_probe": 0.12, "kl_base": 0.04, "probe_bpw": 3, "base_bpw": 4}` を値とする JSON オブジェクトを渡す。2 点の KL 差から一定の誤差成分を除き、1 ビットあたりの期待 KL 改善量が大きい順に配分する。`--alloc-mode optimal` を指定すると `--heat-alloc` または `--expert-heat` にも同じ方法を使える。感度と頻度は併用できない。保護対象を含む最小ビット数が予算を超える場合は停止する。
- `--dense-w8` は主幹の Dense 射影を 8 bpw に保護する。ルーティング対象の expert と indexer は除く。`--dense-head-w8` はさらに `--head-bits` 未指定時の出力層を 8 bpw にする。`--ple-q8` は PLE テーブルについて `--ngram ngram8` と同じ行単位の 8 ビット量子化を選択する。
- `--rowblk-mixed` は半ビット指定で出力が 512 行以上の dense 射影を 128 出力行ずつに分ける。入力方向の標本で上下の整数レートの再構成誤差を比較し、改善量の大きい順に上位 4 分の 1 を高レート、同数の下位ブロックを低レートにする。残りは指定レートを使う。
- `--expert-heat heat.json` は、例えば `model.layers.0.mlp.experts.3` のような各 expert の完全名をキー、観測回数を値とした JSON オブジェクトを読み込む。頻度ファイルを持たないときは `--heat-alloc` を指定すると、校正時にルーターが選んだ回数を使う。各層・射影で頻度順にビットを配分する。基準が 3.5 bpw のときは低頻度側を 3 bpw、高頻度側を 4 bpw とし、expert 数が奇数なら中央は 3.5 bpw とする。

目安として、R9700 の `Qwen3.5-2B-BF16` を 4.0 bpw、既定 calibration、8 スレッドで変換した実測では、形式検査まで 16 分 40 秒、VRAM の観測最大約 9.6 GB、作業領域の観測最大約 15.6 GB、出力約 2.6 GB、ホストメモリの最大 RSS 約 33.4 GB だった。使用量は 2 秒間隔の観測値である。出力の整形時には出力先に一時的なコピーも作られるため、出力先にも余裕を持たせる。モデルや環境によって必要量と所要時間は変わる。

### 省ディスク・Hugging Face 直接取得・LoRA マージ

`convert` サブコマンドは次の省ディスク / クラウド向けオプションをサポートする。

- `--low-disk` は出力時に GDN テンソルを正規化し、出力の切り替え後に作業テンソルとチェックポイントを削除する。`--no-checkpoint` を併用すると、シャードの書き出しに合わせて使用済みの作業テンソルを順次削除する。
- `--hf-repo <repo_id>` / `--hf-revision <rev>`: Hugging Face Hub から shard をオンデマンド取得し、最終使用モジュール通過後にローカルキャッシュから自動解放する（`--ngram` との同時指定は不可。ローカル展開後に `ngram_quantize.py` を使用する）。
- `--adapter <path_or_repo>` / `--adapter-revision <rev>`: PEFT LoRA アダプター（`lora_A`/`lora_B`/`modules_to_save`）を量子化前にベース重みへオンザフライ合成する。
- `--checkpoint-dtype fp32|bf16|fp16`: 中間再開 checkpoint の保存 dtype（`--low-disk` 時は既定 `bf16`、通常時は `fp32`）。
- `--no-checkpoint`: 中間再開用 checkpoint を保存しない。
- `--shard-size <MB>`: 出力 safetensors shard の最大サイズ（MiB、既定 `8192`）。

### CUDA 環境での変換と交互幅変換

`tools/quantize/shelf_quantize.py` 同梱の `tools/quantize/exl3_int8` は、`sm_75`（T4）を含む NVIDIA CUDA GPU でも Turing 向け Viterbi / Attention / GDN (`fla`) 互換経路によりネイティブ CUDA C++（`exllamav3_ext`）で整数幅・交互半ビット幅とも直接ビルド・変換できる（Triton フォールバックは無効）。

```bash
python tools/quantize/shelf_quantize.py build-ext --backend cuda
python tools/quantize/shelf_quantize.py convert --backend cuda --bpw 3.5 \
  --model /path/to/bf16 --work /path/to/work --output /path/to/output \
  --low-disk --no-checkpoint
```

### KL 蒸留（`shelf_quantize.py distill`）

Qwen3.5 系 dense BF16 モデルを対象に、固定トレリスを保ったまま各線形層のスケール（`.suh` / `.svh`）と正規化重みを教師 BF16 ロジットとの KL ダイバージェンス最小化で微調整できる。

```bash
python tools/quantize/shelf_quantize.py distill \
  --model /path/to/model-bf16 \
  --bundle /path/to/exl3-bundle \
  --output /path/to/distilled-bundle \
  --seed 52 --device cuda --gpu-linear-gib 8.0
```

`--gpu-linear-gib` を指定すると、上限を超える主幹の線形重みをホスト RAM に置き、ステップごとにストリーミングして VRAM 使用量を抑える。

### Inkling-2-Mini のテキスト重み

`tools/quantize/inkling2_quantize.py` は `thinkingmachines/Inkling-2-Mini` の配布形式を入力に取る。事前に同一環境で `python tools/quantize/shelf_quantize.py build-ext --backend auto`（CUDA 環境は `--backend cuda`）を実行して拡張をビルドしたうえで以下を実行する。

```bash
python tools/quantize/inkling2_quantize.py --model /path/to/Inkling-2-Mini \
  --work /path/to/calibration-work --output /path/to/new-bundle
```

既定の校正は同梱コーパスの 128 行 × 256 トークン。Core は同じ物理層を３回訪問し、各回の実活性を記録する。未訪問の expert が残る場合は同じ標準コーパスから 1,024 トークンの行を追加する。それでも選ばれなかった expert に限り、`w13` は同じ層の実入力を 16 行おきに取り、`w2` はその入力を該当 expert の `w13` と softcap 付き SwiGLU に通した中間活性を使う。後者はルーティング係数を 1 とした校正専用の計算で、モデル本体のルーティングは変更しない。対象と件数は `quantize_report.json` の `fallback` に残る。作業用ディスクには各訪問の活性を一時保存するため、出力サイズより大きな空き容量が必要になる。

出力は Q/K/V/O とインターリーブ済み expert `w13`・`w2` が 4 bpw、`unembed` が 6 bpw で、既定では `attn.gate_attn` と `controllers`（`down`/`gain`/`forget`）を `int8_w32_fp16_g32` へ事前量子化する（従来の BF16 を維持する場合は `--aux-quant bf16` を指定する）。`hf_quant_config.json` は入力のパラメーター名と論理形状を検査するため保持する。実行形式は `config.json` と各射影の `mul1` マーカーおよび `quantization_config.json` の `tensor_storage` で判定する。

### Hy4-flash の量子化と既存 EXL3-INT8 からの部分再量子化（`tools/hy4_flash/quantize.py`）

`tools/hy4_flash/quantize.py` は `HYV4FlashForConditionalGeneration`（`hy_v4_flash`）の BF16 チェックポイントを EXL3-INT8（mul24）へ量子化する。`shelf_quantize.py` の `allocation.py` と同一の役割判定を用いて、`--bpw` が 5 未満のときは既定で全 42 層の `self_attn` 6 射影（`q_a_proj` / `q_b_proj` / `kv_a_proj_with_mqa` / `kv_b_proj` / `o_proj` / `linear_gate`、252 行列）と L1..L41 の `mlp.shared_experts`（`gate_proj` / `up_proj` / `down_proj`、123 行列）の計 375 行列を最低 5 bpw へ保護する。`self_attn.compressed_indexer.*`（`token_key_projection` を含む）、`mlp.experts.*`（62,976 行列）、`mlp.routed_expert_{down,up}_proj`（82 行列）、L0 密 MLP、`engram_layer.*`、および 5 bpw 以上の層（`lm_head=6` 等）は対象外である。既定保護の無効化には `--no-min-attn-shared-5bit`、射影別の個別指定には `--projection-bpw`（`gate` / `up` / `down` / `shared_expert` / `attn` / `attn_q` / `attn_kvo`）を使用する。

同じ BF16 モデルから作成した従来配分の 4 bpw または 3.5 bpw のチェックポイントを `--reuse-exl3` に指定すると、既定ではこの 375 行列を更新する。3.5 bpw の再利用には元の 3/4-bit expert 配分が必要になる。`--projection-bpw` のモジュール指定は既定保護に優先し、`attn_q` と `attn_kvo` は `attn` に優先する。ヘッドは 6 bit 固定である。

変換には mul24 拡張と ROCm 対応 PyTorch を使う。配分と再利用件数は CPU で `--dry-run-plan` を指定して確認できる。再利用時の Engram 表と埋め込みは再利用元から読む。新規変換では FP8 Engram 表を作業ディレクトリに作成する。`--engram` で変換済みの表を指定することもできる。

出力・作業・BF16 元モデル・再利用元には互いに独立したディレクトリを指定する。変更のないシャードは同一ファイルシステム上でハードリンクされる。出力シャードを直接編集する場合は `--copy-reused` を指定する。中断後は同じ引数で再開できる。既定では出力全体の検証後に完成ディレクトリが現れる。Hy4-flash の C++ 推論ランタイムが読み込めるビット配分は、現時点では従来の 4 bpw と 3.5 bpw である。

```bash
python tools/hy4_flash/quantize.py \
  --model /path/to/Hy4-flash \
  --reuse-exl3 /path/to/Hy4-flash-EXL3-INT8-4bpw \
  --work /path/to/work \
  --output /path/to/Hy4-flash-EXL3-INT8-4bpw-protected \
  --bpw 4 --cal-rows 128 --cal-cols 1024 --seed 0
```

### Mistral 5（`NemoChonk-Nano-95B-A7B-Preview` / `Mistral5ForCausalLM`）の EXL3-INT8 量子化

`params.json` + `consolidated.safetensors.index.json` + `PackMxfp4RoutedExperts: true`（`U8` E2M1 + `UE8M0` `weight_scale`）形式の Mistral 5 チェックポイントを、中間 BF16 展開（約 180 GiB）なしで 1 層単位にオンザフライ復元しながら EXL3-INT8（mul24）へ直接変換できる。`qscale_weight` を伴う実値 BF16 層（MQA / Shared / Dense / DSA `wq_b` / MTP）は重みにスケールを再適用しない。テキスト本体と MTP を量子化する。画像重みがある場合、`vision_encoder`、`pre_mm_projector_norm`、`patch_merger`、`vision_language_adapter` は元の精度で保存する。画像設定は `params.json` と `config.json` の `mistral5_params` に残る。画像重みを含まない既存の出力はテキスト専用で使える。校正時には専門家ごとの行列をホストに退避するため、ホストの空きメモリに注意する。既定の 250 行 × 2048 トークンでは、単一層の専門家 `w2` の入力だけで約 39 GiB を使う。

```bash
python tools/quantize/shelf_quantize.py convert \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --output /path/to/NemoChonk-Nano-95B-EXL3-INT8-3.25bpw \
  --work /path/to/work \
  --bpw 3.25 --devices auto --threads 8
```

- **推奨ビット配分プロファイル（`--bpw 3.0` / `3.25` / `3.5`）**:
  - ルーテッド専門家 `experts.<E>.{w1,w2}`（主幹 28 層 + MTP `mtp_layers.0`）: `3.00` は `w1=3, w2=3`、`3.25` は `w1=3, w2=3.5`（厳密平均 `3.25 bpw`・共有 Hessian バッチ量子化）、`3.50` は `w1=3.5, w2=3.5`。
  - 非ルーテッドトランク（GDP 32 層 `wq/wk/wv/wo/wo_gate`・NoPE MQA 8 層+MTP・Shared Expert・Dense FFN 4 層・`mtp_linear`）: 既定 `6.0 bpw` 保護（`--dense-w8` 指定時は `8.0 bpw`）。
  - ボトルネック・インデクサ（`routed_expert_{down,up}_proj`・`attention.indexer.wq_b`）および小射影・正規化・Wide Residual ロジット: 原典 BF16 / F32 保護。
  - 埋め込み（`tok_embeddings`）および出力層（`output`）: 既定で `int8_w32` へ変換。LM Head のみ BF16 比較を行う場合は `--lm-head-quant bf16` を指定する。
- **ライセンス・設定継承**: 出力ディレクトリへ `params.json`・`tekken.json`・`LICENSE.md`（原本そのまま）および `LICENSE_NOTICE.md`（`2026 - Mistral` 表記・Section 2 の MaaS / 年商 10 億 USD 制限の注意）を自動で同梱し、`config.json`（`Mistral5ForCausalLM` + `quantization_config`）および `quantization_config.json` を生成して `validate_exl3.py` で検証する。

### Ngram4 / Ngram5 / Ngram6 / Ngram8（PLE）の正規フロー

Shelf は PLE / N-gram 埋め込みテーブルの正規形式として **`ngram-q`**（`ngram_manifest.json` + `table_*.safetensors`）のみを受理する。旧形式 `exl3_ngram_trellis`（`ngram_embedding.safetensors`）は `convert_model.py` でも既定で無効化されており生成されない。

PLE / N-gram table を持つ対応 checkpoint（Qwen3.8-Flash-Next、Qwen4-35B-A3B / `ple_head_dim=128`）では、変換コマンドに `--ngram ngram4` / `ngram5` / `ngram6` / `ngram8` を追加すると、table も `ngram_quantize.py` で量子化して同じ出力に含めて検査する（`config.json` の `ple_embed_dim` から `ple_head_dim` を自動判定する。N-gram の対象 tensor がない checkpoint には指定しない）。事前に C 共有ライブラリをビルドしておく。Hy4 の Engram はオフラインでこの形式へ変換できる。Hy4-flash の推論には専用の FP8 Engram 表が必要である。

```bash
cmake --build build --target shelf_ngram_quant_c
python tools/quantize/shelf_quantize.py convert \
  --model /path/to/model-bf16 --output /path/to/output \
  --work /path/to/work --bpw 4.0 --ngram ngram4
```

`libshelf_ngram_quant_c.so` が自動検出されない場所にある場合は、環境変数 `SHELF_NGRAM_LIB` に絶対パスを指定する（[env_vars.md](env_vars.md#7-server量子化ツールテスト)）。table 単体の変換・検査には `tools/quantize/ngram_quantize.py` も直接利用できる。

## 品質確認

量子化後モデルや実行経路の品質は、**BF16 基準に対する平均 KLD（KL divergence）と top-1 一致率**で評価する。

### 1. 任意の BF16 モデルとの比較（`shelf_quantize.py quality`）

原本と変換後のモデルを同じ token corpus で比較する。以下の `--bench` は使用する `shelf-bench` のパスに置き換える。

```bash
python tools/quality_gate.py corpus --model-dir /path/to/model-bf16 --out /tmp/corpus.psktok
python tools/quantize/shelf_quantize.py quality \
  --reference /path/to/model-bf16 --model /path/to/output \
  --tokens /tmp/corpus.psktok --context 256 --token-count 128 \
  --bench ./build/shelf-bench
```

比較処理と出力項目の詳細は [bench.md](bench.md#quality) を参照する。

### 2. 固定基準 logits との比較（`tools/quality/kld-vs-bf16.sh`）

Qwen3.8-27B 向けに保存済みの BF16 基準 logits（`cases-v1` の主 8 case・2,632 位置）と突き合わせる場合は `tools/quality/kld-vs-bf16.sh` を使う。このラッパは `/tmp/r9700.lock` を取得して GPU を排他する（すでにロックを取得した環境内では `--already-locked` を付ける）。

```bash
# 現行の prefill 経路で測定する（構成名は JSON のラベルになる）
./tools/quality/kld-vs-bf16.sh prefill --bench ./build/shelf-bench --model /path/to/model

# 2 つの測定 JSON を位置単位で対応比較（case bootstrap 付き）
python3 tools/quality/paired_kld.py docs/perf/quality-bf16/<A>.json docs/perf/quality-bf16/<B>.json
```

### KLD と top-1 一致率の見方

- **平均 KLD（nats）**: `KL(softmax(BF16) ‖ softmax(候補))`（温度 1・FP64）。**0 に近いほど** BF16 の確率分布に近い。
- **top-1 一致率**: BF16 と最上位予測 token が一致した位置の割合。**100% に近いほど**良い。
- 参考目安（Qwen3.8-27B、`cases-v1` 2,632 位置、BF16 KV、詳細は [../perf/exl3-int8-prefill-quality.md](../perf/exl3-int8-prefill-quality.md) および [../perf/quality-bf16/results.md](../perf/quality-bf16/results.md)）:
  - 4bpw: 平均 KLD 約 0.021、top-1 一致率 約 94.8%
  - 3.05bpw: 平均 KLD 約 0.059、top-1 一致率 約 91.2%
- corpus・測定位置数・KV dtype・prefill chunk 分割によって値は変動するため、比較時は必ず条件を揃える（測定原則は [../perf/methodology.md](../perf/methodology.md#10-モデル精度の比較) を参照）。
