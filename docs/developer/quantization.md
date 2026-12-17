# Quantization

source of truth: `include/shelf/quantization/**`,
`src/shelf/quantization/**`, `include/shelf/weights/**`,
`src/shelf/weights/**`, `src/shelf/io/**`。

canonical payload の stream / metadata / size formula / native preshuffle は
[canonical_soa_payload.md](canonical_soa_payload.md) を正本とする。
本ドキュメントは format の概要と runtime の経路を示す。

N-gram / Engram / PLE table 向けの別形式の契約は
[ngram_quantization.md](ngram_quantization.md) を参照。Qwen3.8-Flash-Next の PLE は
同形式（`ngram-q`）を直接ロードする。

実行時ランタイムは量子化 artifact の読込専用であり、HF の FP8 / Quark MXFP4 / EXL3 / 事前量子化 INT8 W32（`<prefix>.int8_w32` + `<prefix>.int8_w32_scales`）および
self-contained quantized safetensors を直接ロードする（on-the-fly 変換はオプション指定時の `lm_head` のみであり、`embed_tokens` のロード時量子化は行わない）。
EXL3-INT8（mul24）および Ngram4 / Ngram5 のオフライン変換・検査ツールは
`tools/quantize/shelf_quantize.py`・`tools/quantize/ngram_quantize.py` として提供する
（利用手順は [../user/quantize.md](../user/quantize.md) を参照）。

EXL3-INT8 変換器は、各層のキャリブレーションで KV キャッシュを使わずに順伝播を行う。量子化済みの線形層を再評価するときはトレリスから重みを復元し、行列積を計算する。ROCm と CUDA の両拡張がこの経路を提供する。

- **既定ビット幅保護と `--projection-bpw`**: `create_q_strategy`（`--recipe` 除く）は既定で `self_attn`（`indexer` / `compressed_indexer` / `index_qk_proj` を除く。`GatedDeltaNet` も除外）および共有エキスパート（`shared_expert` / `shared_experts` / `shared_mlp`）の線形層のうち 5 bpw 未満の対象を 5 bpw へ底上げする（既に 5 bpw 以上の層、`lm_head`、Vision、GDN、ルーテッド expert は変更せず、MTP は `mtp_bits <= 8` のみ対象）。`--projection-bpw` は `gate`・`up`・`down`・`shared_expert`・`attn`・`attn_q`・`attn_kvo` を受け付け、モジュール明示指定（`shared_expert` / `attn` / `attn_q` / `attn_kvo`）と `--no-min-attn-shared-5bit` が既定底上げに優先する。
- [高精度量子化の指定方法](../user/quantize.md)にかかわらず、トレリスの並び、乗数、FP16 の `suh` と `svh` の格納形式は共通である。
  - `cholesky_fp64.py` は対称化した Hessian の Cholesky 因子をブロック単位で右から三角求解し、対角ブロックを単位行列に置き換える。変換時に全体の逆行列は作らない。`hinv_onepass_fp64` は逆行列が必要な場合の独立した関数である。
  - `scale_refit.py` は入力・出力の回転を戻し、量子化前の重みと、保存時の入力スケールを掛けた復元列から出力スケールを求める。片側では列別に、両側では連立方程式を解いて全体で、FP16 に丸めた候補の損失を判定する。メモリ不足で再適合できないときは元のスケールを保つ。
  - `twosided.py` は各層の対象行列だけを読み込み、同じ出力幅の射影ではパディング後の行列も共有する。出力側は FP64 で回転・分解し、16 × 16 タイルを右下から反対角線ごとに処理する。入力側の誤差を加えた残差を出力側に伝播する。
  - `calibration_data.py` が作るマスクは校正行とともに保存する。ルーティング後は元のトークン位置でマスクを選び、重み付き Gram 行列と有効な重みの総和を集計する。
  - `sensitivity_alloc.py` は 2 点の FP32 KL 差を想定二乗誤差の差で割って感度を求める。配分は各テンソルのレートと誤差の凸下包絡を使う貪欲法である。ビット数の増分が異なる場合、離散問題の大域的な最適性は保証しない。出力層などの補助対象は主幹の予算に含めない。
- `--reuse-exl3` は元チェックポイントを共通とする mul24（`0x00DCD12D`）モデルから線形重みを読み込む。シャードと索引、禁止マーカー（`.s0` / `.mcg`）、`out_scales` を検査する。再利用する行列は trellis の型・寸法、F16 の `suh` / `svh`、行ブロック表、バイアスを照合する。`--share-input-su` では同じ層の routed expert の gate/up をまとめて扱い、全候補の `suh` がビット単位で一致する場合に再利用する。共通の変換器と Hy4-flash 専用変換器は、`suh` / `svh` またはバイアスに非有限値がある行列を再利用しない。バイアスはゼロの符号も照合する。`validate_exl3.py` は EXL3 のスケールと付随する浮動小数点バイアスの有限性を検査する。単独のスケールが別の有限値に変わった場合の検出には別途チェックサムなどが必要になる。
- 中間層の線形重みをすべて再利用できる場合は元モデルから非線形テンソルを補い、その層で校正状態を更新する。部分再利用では元の層で Hessian を取得し、新旧の EXL3 を合わせて順伝播する。末尾の再利用可能な出力ヘッドはコピーだけで完了する。主幹・MTP・量子化対象の Vision の格納情報は出力シャードから生成する。チェックポイント付き部分再量子化では `--low-disk` でもコンパイル成功まで復帰用ファイルを保持する。
- 低レベル変換器の `--resume` は作業ディレクトリの保護設定、再利用元の実体パス、出力スケール設定を引き継ぐ。保護機能の導入前に開始したジョブは従来の配分で継続する。
- Hy4-flash の `tools/hy4_flash/quantize.py` は `allocation.py` の役割分類を使う。各層の開始状態から BF16 の Engram・MLA・MLP を通して更新対象の Hessian を集計する。次層に渡す状態は同じ開始状態から再計算し、保存済みの新旧 trellis、128 要素単位の入力 INT8 丸め、Octave KV、HC 残差を適用する。MoE の各射影は個別に再利用を判定する。
- 元モデルと再利用元の構成、実テンソルの型と形状、mul24、出力スケール方針、バイアスを照合する。埋め込みは BF16 または `int8_w32`、FP8 Engram は E4M3FN 符号と BF16 行スケールを扱う。出力の索引、量子化設定、変換レポート、SHA-256 一覧は組み立てたシャードから作成する。既定では一時ディレクトリで `validate_exl3.py` の検査を完了してから出力名に変更する。配分と操作例は[利用者向け手順](../user/quantize.md)を参照する。
- **Mistral 5 (`Mistral5ForCausalLM`) EXL3-INT8 量子化器**: `exllamav3/loader/mxfp4.py` が `src/shelf/quantization/mxfp4/mxfp4.cpp` とビット一致する OCP MXFP4（E2M1 偶=低/奇=高ニブル + UE8M0 バイアス 127・32 要素ブロック）のオンザフライ復元を行い、`exllamav3/architecture/mistral5.py` が `params.json` の `hybrid_layer_pattern` から物理ブロック（実モデル 44 ブロック + オプション `mtp_layers.0`）と共有 Hessian（全ルーテッド専門家 `w1` 共通 `latent_dim × latent_dim`）を構築する。各専門家の `w2` は GPU ごとに校正入力をホストに退避し、集約後に専門家ごとに FP32 Hessian を 1 枚ずつ計算してホストに戻す。出力テンソル命名は Mistral 5 原典の物理キー（`tok_embeddings`, `layers.<sublayer_idx>.*`, `wide_residual_readout.read_logit`, `norm.weight`, `output`, `mtp_*`）を維持し、EXL3 線形層は `.trellis`/`.suh`/`.svh`/`.mul1` (`0x00DCD12D`)、`tok_embeddings`/`output` は `int8_w32`（`output` は `--lm-head-quant bf16` で BF16 比較切替可）として出力し、`config.json`・`quantization_config.json`・`params.json`・`tekken.json`・`LICENSE.md` を同梱する。
- **Mistral 5 (`shelf::mistral5`) 推論ローダー・計算経路**: 原典 Native MXFP4+BF16（`params.json` + `consolidated.safetensors.index.json`）に加え、EXL3-INT8 混在チェックポイント（`config.json` / `quantization_config.json` / `model.safetensors.index.json`、および safetensors ヘッダーからの動的判別）を自動検出してロードする。各射影はハードコードした固定 bpw に依存せず `rate_x2 ∈ {2,4,5,6,7,8,9,10,12,14,16}`（半ビット `2.5/3.5/4.5` および `w1 != w2` や専門家別レート混在を含む）・`int8_w32`・BF16 をテンソル単位で動的選択する。TP=1/2/4 分割では 128 要素 Hadamard ブロック境界上の `trellis` / `suh` / `svh` スライスを行い、主幹線形層は N-major EXL3 mul24 経路（`launch_exl3_mul24_*`）、ルーテッド MoE 専門家は canonical K-major のグループ化 EXL3 経路（`launch_gemm_exl3_int8_grouped`, `nmajor=false`）、埋め込みと出力ヘッドは `int8_w32`（`mistral5_embed_int8_w32_replicate_kernel` / `launch_linear_int8_w32`）または BF16 / EXL3 を使用する。
- **Mistral 5 Stage 3a RDNA4 最適化 ＆ DCP（Decode Context Parallelism）**: `tp_world >= 2` で自動有効化（`--dcp auto|on|off` 切替可）されるページ軸 KV+DSA 分割（`page_owner_rank = page_id % dcp_world`, `page_size=16`）により、MQA KV キャッシュと DSA Indexer K キャッシュを各 GPU へ `tp_world×` 分割（TP=4 で +MTP FP8 時 `1.45 KiB/tok/GPU`）する。分散 DSA Top-2048（自 rank 所有位置のみのベクトル化/FP8 WMMA スコア計算＋並列 4-pass IEEE-754 Radix 選択＋AllGather 厳密統合）および 16Q-WMMA 部分 Attention `(O_r, lse_r)` の厳密 Online-Softmax LSE マージにより、`dcp=0` と数学的等価（`KLD == 0`）を保つ。併せて 1 パス LDS 融合 WideResidual+RMSNorm（`ops.hip`）、Wave32 レジスタ常駐 GDP Decode ＆ 3-step 展開厳密 FP32 Chunked WY/UT Prefill（`gdp.hip`）、Clamped SqReLU 融合＋`latent[768]` AllReduce と Shared Expert のデュアルストリーム重複実行（`moe.hip` / `backend.cpp`）を備え、262,144 語彙の logits ワークスペースもチャンク上限で省メモリ化する。
- **汎用 OCP MXFP8（`1×32 UE8M0`）Native WMMA ＆ Mistral 5 Stage 3b/4（Native-B / HIP Graph / 階層 BAR1 P2P AllReduce / Native MTP `depth=3` + 統一 `Dyn-K`）**: `include/shelf/quantization/mxfp8/`・`src/shelf/quantization/mxfp8/`・`src/shelf/kernels/optimized/linear/mxfp8.hip` に汎用 OCP MXFP8（`F8_E4M3`＋`1×32 UE8M0` バイアス 127、無劣化行基準指数折り畳み対応、`M=1..4` Wave32 `dot4` GEMV および `M>4` gfx12 `16×16×16` FP8 WMMA）を提供する。Mistral 5 では `qscale_weight` 付き非ルーテッド 112 行列（Shared / Dense / MQA / DSA `wq_b` / MTP）に対して `SHELF_MISTRAL5_MXFP8=auto|on|off`（既定 `off`、実 95B KLD 計測前）で Native-B（`-1.18 GiB` VRAM・`9.38 → 8.19 GB/tok`）へ切替可能である。さらに `graph.h` / `graph.cpp` / `tp_team.hip` により、デバイス側 `Mistral5StepDescriptor` を用いる全 44 ブロック固定グリッド HIP Graph 捕捉（`T=1` Decode、`T=2..4` Verify、および `K=1..3` MTP Draft 対応、`SHELF_MISTRAL5_GRAPH=auto|on|off`、失敗時およびホストステージング時は Eager フォールバック）と、通常 `hipMalloc` ピアメモリ上のデバイス側エポック／シグナルフラグを用いた 2-GPU 1-hop・4-GPU 階層 2-stage（同一 PCIe スイッチ内 Reduce → クロススイッチ交換加算 → スイッチ内 Broadcast）BAR1 P2P AllReduce および完全決定論的 Ballot/Prefix-Sum 散布による DSA/DCP Top-K・LSE マージを提供する。Stage 4 では `mtp.h` / `mtp.hip` / `gdp.hip` / `backend.cpp` により、単一残差 `mtp_layers.0`（`depth=3`, `fp8_kv_cache=false` BF16 KV + FP8 Indexer, Shortcut Latent MoE, MXFP4/EXL3-INT8/MXFP8 両対応, TP=1/2/4 & DCP 対応）、4 スロット GDP 状態スナップショットリングによるゼロリプレイ O(1) Verify 巻戻し、無偏 Gumbel-Max 投機サンプリング結合（`spec_sampling_coupling.h`）、および統一ホスト `Dyn-K`（`speculative_budget.h` + Top-2 マージン早期打切り、`SHELF_MISTRAL5_MTP_DRAFTS=0..3`, `SHELF_MISTRAL5_DYN_K=auto|on|off`, `shelf-compute mistral5 --mtp-drafts / --dyn-k`）を統合する。

### 複数 GPU による EXL3 変換

校正と量子化後の順伝播では、各ワーカーが専用の GPU とモジュールの複製を持ち、連続した校正行を処理する。ルーティングされた `down_proj` の Gram 行列はトークンごとの外積の和である。各 expert の和と有効トークン数を先頭 GPU に集約してから、1,024 行に満たない expert に層平均を加える。浮動小数点の加算順序は行の分割で変わるため、一般の入力では丸め誤差が生じ得る。

量子化ワーカーは行列の要素数と GPU の相対速度でグループを割り当て、自分のキューが空くと残りの予測処理時間が最大のキューから次のグループを取得する。共有 Hessian の初期化は Hessian ごとに排他する。入力の符号は校正入力の識別子（`qmap`）、出力の符号は射影の完全名と変換シードから、それぞれ専用の乱数生成器で決める。先行する射影のスケールを引き継ぐ `--share-input-su` では射影グループの処理順を固定する。ワーカーで例外が発生すると新規作業を止め、処理中のワーカーが終了してから呼び出し元へ例外を伝える。

## フォーマット

- `QuantSpecId` / `ComputeSpecId` — 量子化仕様ID（`quantization/quantization_types.h`）。
- `QuantFormatId` — weight storage / compute formatのID（`quantization/quant_format.h`）。
  numeric valueはin-memory専用で、file / manifestには保存しない。
  on-diskのencodingは `shelf_quantization.json` の文字列名で管理する。
- 対応 encoding: BF16 / FP8 K128N128 / FP8 行別 F32 scale / MXFP4 E2M1 + E8M0 group 32 /
  EXL3-INT8 trellis（mul24）/ INT8 W32（group-32 対称 INT8 + FP16 scale、`1.0625 B/elem`。`embed`・DFlash2 codebook・Inkling-2 `gate_attn`/`controllers`・Qwen4 HyperConnection `input_mix_weight_{down,up}` の site 単位混在配置を含む）。
  `manifest/quantized_manifest.h` の `QuantizedEncoding` が唯一の on-disk encoding enum である。
  各formatの canonical stream、metadata、preshuffle は
  [canonical_soa_payload.md](canonical_soa_payload.md) を参照。
- self-contained quantized safetensors — `shelf_quantization.json` manifest 付きの
  quantized safetensors。`shelf-compute` が直接ロード可能。
  各tensorに `QuantSpecId` / `ComputeSpecId` / CRC32 payloadを保持する。
  manifest は V4（`format_version = 4`）で、tensors[x] は
  `domain` / `logical_shape` / `quant`（encoding + scale の `block_shape`）/
  `layout` / `payloads[]`（role ベース: codes / scale / data）で表現する。
  `metadata1..4` の位置依存を持たない。V3 manifest（`format_version = 3`）は
  互換 parser で読み込める。scale の block は既定（FP8 = 128x128）以外でも
  format 受理し、非対応 group は
  runtime の kernel capability で拒否する。
- FP8 の行別 scale は v4 で `per_row` として保存する。行列 `[N, K]` の scale は F32 の `[N]` で、HF 入力では `[N, 1]` も受け付ける。HF の scale は重みと別の shard に配置できる。
- v3/v4 のパラメーター数、payload と padding のバイト数は符号なし 64 ビット整数で保持する。
- codec（e4m3 / ue4m3）の reference math は `shelf_quant_reference`（pure CPU）。

## Weight loading（generic layer）

重みロードは model非依存の `shelf_weights`（`weights/weight_loader.h`）が担当する。

```text
Qwen35 model（tensor name -> Qwen35ModelWeights field の bindingのみ）
    ↓
shelf::weights loader
    safetensors / quantized safetensors の解決
    BF16 / FP8 の format解釈
    canonical payload validation / native preshuffle / GPU upload
    MatrixWeight（quant_spec / compute_spec 含む）の生成
    ↓
quant format / quant bundle / quant reference / io / core / gpu
```

- model側はencodingの分岐を持たない。
- tensor partition（weights 層）と TP execution は
  [tensor_partition.md](tensor_partition.md) / [multi-gpu.md](multi-gpu.md) を参照。
  canonical payload / preshuffle / quantization math は TP の影響を受けない。

### Tensor partition

`WeightLoadOptions.partition_plan` は load 時の logical TP partition を与える。
順序は常に

```text
global canonical → logical partition → rank-local canonical → preshuffle → upload
```

であり、`partition_plan == nullptr` では現行の global load path がそのまま走る
（追加の host copy なし）。manifest（`format_version = 4`。V3 読み込み互換を維持）は global canonical の
ままであり、TP degree を disk artifact へ焼き込まない。
詳細と validation は [tensor_partition.md](tensor_partition.md) を参照。
現行 Qwen35 の top-level load path（`load_qwen35_weights_from_*`）は
partition plan を受け付けない（multi-GPU lowering 未対応のため
`Status::unsupported` で停止する）。
- `tie_word_embeddings` は config.json の root → `text_config` の順に読み、
  どちらにも無ければ false とする（`read_qwen35_tie_word_embeddings` /
  `include/shelf/models/qwen35/model/qwen35_config.h`）。
  tie のとき `Qwen35ModelWeights.lm_head_tied` が true になり、`lm_head` は
  `embed_tokens` を参照する。
- BF16もquantized model内のweight formatの一種として同一経路でロードする
  （量子化されていないことを特別扱いしない）。
- `WeightLoadOptions.preshuffle` が load-time preshuffle のスイッチである。
  format別の native layout と `preshuffle = false` の制約は
  [canonical_soa_payload.md](canonical_soa_payload.md) を参照。

### HF 由来 real-quantized safetensors の直接ロード

`shelf_quantization.json` を持たない model dir のうち、`config.json` の
`quantization_config` が次の条件を満たす場合、Shelf は HF 由来の
real-quantized safetensors を manifest 非依存で直接ロードできる。

- `quant_method == "fp8"` — `fmt == "e4m3"` かつ `weight_block_size == [128,128]`
- `quant_method == "quark"` — `global_quant_config.weight` が
  `dtype == "fp4"` / `qscheme == "per_group"` / `group_size == 32` /
  `scale_format == "e8m0"` / `is_dynamic == false` かつ
  `export.weight_format == "real_quantized"`。
  これ以外（group ≠ 32、`scale_format` が e8m0 以外、fake quant export）は
  `Status::unsupported` で拒否する。
- `quant_method == "exl3"` — `<prefix>.trellis` と `<prefix>.mul1`（値 `0x00DCD12D`）を
  持つ linear を EXL3-INT8（mul24）として読む。`.mcg` や `0x00DCD12D` 以外の marker は `Status::unsupported` で拒否する。

合成は `quantization/bundle/hf_manifest.{h,cpp}` が行う。HF の tensor naming
（codes = `<name>.weight`、FP8 scales = `<name>.weight_scale_inv`（BF16）、
MXFP4 scales = `<name>.weight_scale`（U8 E8M0））から
`QuantizedManifest` を合成し、
[canonical_soa_payload.md](canonical_soa_payload.md) §6 と同じ
canonical payload contract へ流し込む。payload の bit 列は canonical 定義と一致するため、
preshuffle / runtime 経路は self-contained 量子化 model と同一である。

- FP8 の BF16 scale はロード時に F32 へ widen される（metadata1 は F32 contract のまま）。
- MXFP4 の scale は変換せず U8 E8M0 のまま metadata1 へ入れる（staging しない）。
  E8M0 byte 255（MX spec の NaN）を含む tensor は load 時に拒否する。
- MXFP4 の logical K は codes の 2 倍として復元する。K が 32 の倍数でない、または
  64 の倍数でない tensor（activation の 64 K fragment に載らない）は拒否する。
  同様に native の 16 行 tile に載らない rows は拒否する。
- EXL3 の trellis / suh / svh / marker は 4 つの payload plane として manifest に載る。
  dense 重みの trellis はロード時に 16×16 タイル単位で `[n/16, k/16]`（n-major）へ並べ替えて
  GPU へ転送し、MoE expert plane は `[k/16, n/16]` のまま転送する。codebook 復号と Hadamard は
  kernel 内で行う。
- 量子化されていない tensor（norm / embed / lm_head / dt_bias / A_log /
  conv1d.weight など）は BF16 entry として同一経路でロードされる。F16 で保存された
  unquantized tensor は load 時に BF16 へ widen する（EXL3 checkpoint の
  `linear_attn.in_proj_a/b` など）。
- HF payload の K が block size（FP8: 128）の倍数でない場合、
  canonical の padded K contract を満たせないため `Status::unsupported` で拒否する。
- 合成 manifest は `architecture = "qwen35_dense"` を立て、CRC32 は実データから計算される。
  `is_quantized_model_dir` がこの経路を検出し、
  `load_qwen35_weights_from_quantized_safetensors` が合成 manifest 経路へ入る。
- `architecture` の値域は **Shelf の loader family 名**である（現在 `qwen35_dense` と
  `dflash2_draft`）。loader は自分の expected 値と照合する（dense は
  `model_weights.cpp`、drafter は `dflash2/weights.cpp`）。config.json の `model_type` を
  写してはいけない。checkpoint の識別は `qwen_hybrid::check_config_identity` の gate が担う
  （[architecture.md](architecture.md) の Checkpoint識別 節）

### axis-slice ロード

`[E, N, K]` の rank-3 tensor から任意の unit 範囲 `[unit_begin, unit_begin + unit_count)`
だけを取り出して rank-2 の `MatrixWeight` としてロードできる。全体を VRAM に載せない
部分ロードのための API で、unit は tensor の最上位 axis である。

```cpp
Result<MatrixWeight> load_bf16_matrix_axis_slice(
    const SafetensorsCollection& collection, const std::string& name,
    std::uint64_t unit_begin, std::uint64_t unit_count,
    gpu::GpuArena& arena, hipStream_t stream);

Result<MatrixWeight> load_fp8_matrix_axis_slice(
    const SafetensorsCollection& collection, const std::string& codes_name,
    const std::string& scale_name, std::uint64_t unit_begin, std::uint64_t unit_count,
    gpu::GpuArena& arena, hipStream_t stream, const WeightLoadOptions& options = {});
```

- BF16 は rank-3 BF16 tensor のみ受け付ける。結果は `rows = unit_count * N` /
  `cols = K` / `k_padded = K`。
- FP8 は codes が rank-3 の F8_E4M3 / U8、scale が BF16 rank-3
  `[E, ceil(N/128), K/128]`（`<codes_name>_scale_inv` naming）であることを要求する。
- span 解決は `SafetensorsCollection::axis_span` が行う。
- FP8 は slice 後の rank-2 canonical 経路（validation → preshuffle → upload）をそのまま使う。
- **FP8 の rank-3 (N-D) canonical partition / materialization は unsupported**
  （[tensor_partition.md](tensor_partition.md) §5）。
- HF manifest 合成経路（`synthesize_hf_quantized_source`）は rank-2 codes のみ受理する。
  rank-3 tensor はこの loader を直接使う。

現在の production model（Qwen3.8-27B Dense）は rank-3 weight を持たないため、
この経路は generic weights layer の API としてのみ存在し、model 側からの呼び出し元は無い。

MoE routed experts を layer あたり rank-3 の MXFP4 native SoA へ集約するロード経路
（`shelf::qwen35::moe`、`MatrixWeight` の `experts` / batch stride フィールドを含む）は
[qwen35moe.md](qwen35moe.md) を参照。

## Runtime contract

runtime は weight を `MatrixEncoding`（`weights/matrix_weight.h`）として扱い、
`WeightSlot.encoding` で linear launcher を選ぶ。linear の
encoding → compute_spec → KernelId → activation の対応は下節の
contract resolver が正本であり、launch 側の対応は
[qwen35.md](qwen35.md) を参照。

- `QuantSpecId` と `ComputeSpecId` の互換性は `quantization/quantization_types.h` の
  `is_gemm_compute_compatible` が定義し、量子化 storage ごとに実行契約が1つに定まる。
- 量子化 linear は対応 weight が native layout に preshuffle 済みであることを
  dispatch 時に検証する（未 preshuffle なら失敗する）。
- canonical payload を production GPU kernel が直接参照することはない。

### Activation quantization contract

production の Program Builder は linear の activation 量子化方針を
`runtime/program/linear_quant_contract.h` の `resolve_linear_quant_contract`
1箇所で決める。weight encoding と `compute_spec` の不一致は従来どおり
`invalid_argument` で失敗する。

| weight encoding | compute_spec | linear kernel | activation | activation K padding | activation workspace |
| --- | --- | --- | --- | --- | --- |
| `Bf16` | `BF16_F32_BF16` | `LINEAR_BF16` | なし | 32（未使用） | なし |
| `Fp8Finegrained` | `FP8_FINEGRAINED_W8A8_F32_BF16` | `LINEAR_FP8_FINEGRAINED` | E4M3 | 128 | あり |
| `Mxfp4` | `MXFP4_W4A8_F32_BF16` | `LINEAR_MXFP4_W4A8` | E4M3（group E8M0 を行基準へ fold） | 64 | あり |
| `Exl3` | `EXL3_MUL24_INT8_W8A8_F32_BF16` | `LINEAR_EXL3_INT8` | kernel 内で int8 化（EXL3 workspace） | 128（未使用） | EXL3 workspace |

- MXFP4 linear は weight storage が 4-bit でも activation を 4-bit にしない。
  checkpoint が宣言する dynamic MXFP4 activation は使わず、上記の E4M3 spec を
  そのまま共有する（W4A8）。A4 を採用しないことは数値 class の差であり、
  品質比較では [testing_f64_oracle.md](testing_f64_oracle.md) の FP8 と同じ
  扱いで tolerance に反映する。
- MXFP4 weight の scale は 32 K ごとに付く。accumulation は 32 K ごとの
  partial sum に weight scale を掛けて合算し、activation scale は K ループで
  適用しない（下の行基準 fold 形のため）。
  weight scale group が 32 でない weight は kernel capability で拒否する。
- `LINEAR_MXFP4_W4A8` は optimized kernel 群で実行する。weight は native layout
  （[canonical_soa_payload.md](canonical_soa_payload.md) §11）で常駐し、correctness path
  も同じ native layout を読む。E2M1 -> E4M3 展開と E8M0 rescale は register 内で行う。
  variant 選択は `selectors/linear_selector.cpp` が hold し、geometry は allowlist 制
  （`(out_features, k)` ごとに実測値を伴って追加する）。production が使う variant は
  `Gemv`（rows <= 4、rows 5〜8 は out_features <= 2560、かつ weight が L3 以下）、
  `SplitK`（rows <= 64 かつ out_features <= 1024）、`Prefill2D`（rows >= 512 で
  weight tile の再利用が見合う形状）、`RowBlock1 / 2 / 4`（それ以外）。
  `Gemv` は 1 lane = 1 output row の decode 形で、WMMA tile の 16 row のうち
  1〜8 row しか使わない帯を FP8 dot4 で処理する。
- `WeightSlot` の native contract: `codes_row_stride_bytes == (k_padded / 32) * 256`、
  `scale_row_stride_bytes == storage_scale_stride_bytes == k_padded / 32`、
  `preshuffled == true`。満たさない slot は dispatch 側で失敗する。
  native payload は付随平面として `row_ref`（行単位の E8M0 最大値、`rows` byte）と
  フラグ `row_ref_exact`（全行の E8M0 幅が 8 以内 = operand fold が厳密）を持つ。
  Prefill2D は `row_ref_exact` が true の payload でのみ fold を使い、false の場合は
  per-block rescale 側へ戻る。

- activation spec は `kFp8FinegrainedActivationQuantSpec`（codes = `FP8E4M3`、`group_k = 128`、
  scale = `F32`）に固定され、CLI / config による切替は存在しない。平面の**形**は
  family で決まり、spec の切替ではない。
- activation K の padding は block-scaled weight の tile に合わせる。
  FP8 weight は weight tile が 128 幅のため activation も 128 単位で揃える。
  codes の物理配置は WMMA fragment block 順で、block 幅は 64 K である
  （[canonical_soa_payload.md](canonical_soa_payload.md) §11）。
- activation quantize の kernel id は family ごとに 1 つで、Program Builder から
  到達できない代替経路は持たない。
  `Fp8Finegrained` weight は `KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED`、
  `Mxfp4` weight は `KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF` を受け取る。
  両者の codes は E4M3、scale 平面の dtype と layout は同一である。
- MXFP4 の activation 平面は**行基準 fold 形**で、`launch_activation_quantize_mxfp4_rowref`
  （correctness path は `exec_activation_quantize_mxfp4_rowref`）が作る。group 128 の
  scale は E8M0（`448 * 2^e >= group peak` を満たす最小の e）で、その指数を行の最大
  指数 `ref` 基準へ codes 側へ畳む。

  ```text
  codes[i]   = e4m3_rne( e4m3_rne(a[i] / 2^e_g) * 2^-(ref - e_g) )
  scales[row][0] = 2^ref        # scale 平面の column 0 だけを使う
  ```

  GEMM は K ループで activation scale を一切適用せず、epilogue で `2^ref` を 1 回掛ける。
  fold は 2 段丸め（group 量子化してから行基準へ掛け直す）をそのまま再現するのが契約で、
  reference 実装と optimized kernel の作る平面は bit 一致する
  （`test_mxfp4_linear` の producer 比較）。設計と実測は
  [../research/20261103/mxfp4_gate_a_prime.md](../research/20261103/mxfp4_gate_a_prime.md) §13-§16。
- FP8 family の scale は group 128 幅あたり 1 本（`ceil(k_padded / 128)` 本）を row-major に
  書き、linear も同じ位置を読む。MXFP4 の行基準形では column 0 だけを使い、他 column は
  0 で埋める。`Int8ActivationWorkspaceLayout` の scale row stride は
  `align16(ceil(k_padded / 128) * 4)` で、両 family 共通である。
  workspace のバイト数・stride は `ActivationQuantSpec` から導出せず、
  `runtime/program/activation_workspace_layout.h` の
  `make_activation_workspace_layout` が返す layout を正本とする。
  この adapter は production の E4M3 spec に対して
  `Int8ActivationWorkspaceLayout::make(k_padded, max_rows)` と同一の
  `codes_offset` / `scales_offset` / `total_bytes` / `k_padded` /
  `code_row_stride_bytes` / `scale_row_stride_bytes` を返し、
  E4M3 以外（codes dtype 違い、group 指定、scale dtype 違反）は明示的に失敗する。
- activation workspace は入力 ValueId 単位で1つで、同一入力を使う複数 linear は
  1回の quantize と1つの workspace range を共有する。共有の検証は
  K / `k_padded`、activation spec、および producer kernel id（平面の形）の一致で行い、
  食い違う場合は構築時に失敗する。

### FP8 activation producer fusion

FP8 の activation quantize は、次の producer 連鎖を producer と同一 launch で実行する。

- `RESIDUAL_ADD` + `RMS_NORM` + `ACTIVATION_QUANTIZE_FP8_FINEGRAINED`
- `RMS_NORM` + `ACTIVATION_QUANTIZE_FP8_FINEGRAINED`
- `OUTPUT_GATHER` + `RMS_NORM` + `ACTIVATION_QUANTIZE_FP8_FINEGRAINED`
- `SWIGLU` + `ACTIVATION_QUANTIZE_FP8_FINEGRAINED`

RMS norm を含む形は hidden 5120、BF16、RMS norm の `PER_FEATURE` / `ONE_PLUS`、
activation K 5120 のときだけ成立する。`SWIGLU` 側は activation K が down_proj の
入力幅（Qwen3.8-27B は 17408）で、SWIGLU 出力の消費者が activation quantize だけの
ときに成立する。SWIGLU の出力値は単独 kernel と同じ F32 計算と BF16 丸めを使う。

`RMS_NORM` 起点の形は、TP combine が residual add を吸収した後に使われる。
TP 実行中も segment 内で完結する限り適用する。`OUTPUT_GATHER` 側は decode の
rows / outputs が 16 以下で、batch context と output row mapping が使えるときに限る。
いずれも producer の出力を global に materialize せず、residual 出力と gather 出力は
従来どおり書く。生成する codes / scales は単独の
`ACTIVATION_QUANTIZE_FP8_FINEGRAINED` と bit 一致する。

dispatch の無効化は `SHELF_DISABLE_FP8_BOUNDARY` / `SHELF_DISABLE_FP8_FINAL` /
`SHELF_DISABLE_FP8_SWIGLU` で行う。`SHELF_OP_DUMP`、`SHELF_OP_SYNC`、
`SHELF_LINEAR_INPUT_DUMP`、value trace、layer override では融合しない。実装は
`src/shelf/kernels/fused/fp8_activation_producer.hip` と
`try_launch_fp8_residual_norm_quantize` / `try_launch_fp8_norm_quantize` /
`try_launch_fp8_swiglu_quantize` / `try_launch_fp8_final_gather`
（`optimized_dispatch.hip`）にある。

### EXL3-INT8（mul24）

EXL3 は HF checkpoint の `quantization_config.quant_method == "exl3"` を検出し、
`<prefix>.trellis` / `.suh` / `.svh` / `.mul1` から 1 つの
`MatrixWeight`（`MatrixEncoding::Exl3`、`EXL3_MUL24_INT8_V1` /
`EXL3_MUL24_INT8_W8A8_F32_BF16` / `LINEAR_EXL3_INT8`）を作る。重みは trellis のまま常駐し、
INT8 の重み行列は常駐しない。

- コードブックは mul24 のみ。marker（`<prefix>.mul1`、I32 scalar）の値が `0x00DCD12D` の
  checkpoint のみ受理し、それ以外の multiplier と `.s0` tensor はロード時に `Status::unsupported` で拒否する。
- 均一レートの trellis は `<k/16, n/16, 8*rate_x2>` の I16、`suh` は `[k]`、`svh` は `[n]` の
  F16。`k` と `n` は 128 の倍数、`k_padded == k`。
- 半ビット・行ブロック形式のビット順と表の単位は [canonical_soa_payload.md](canonical_soa_payload.md) に記載する。Qwen の単一 GPU 経路は交互幅の GEMM と RB32 prefill を使う。行ブロックごとの設定はワークグループ内で共通である。
- Qwen3.5 MoE の GPU 上の expert 群には射影ごと、expert ごとのレートを指定できる。Qwen4Exp のホスト退避・TP 用 expert plane は、射影内で expert の格納長が一定の形式を使う。
  GPU に渡す引数では可変幅の expert 表を末尾に置き、従来のポインターとストライドの順序・オフセットを保つ。
- 計算式は `Y = (X diag(suh)) H128 W_hat H128 diag(svh)`（`H128` は 128 要素ブロックの
  正規化 Sylvester Hadamard）。入力回転・INT8 量子化・codebook 復号・出力回転はすべて
  GPU 側で行い、出力は `svh` を掛けてから BF16 / F32 で書く。
- 出力行が 0 の linear（MTP の `compute_logits=false` 経路など）は launch せずに成功として扱う。
- tensor partition（TP）は均一レートの EXL3 の trellis / `suh` / `svh` / marker を 128 倍数境界で軸ごとに
  分割できる（`materialize_rank_local_canonical`）。各 rank が同じ経路を実行し、hipBLASLt の
  handle と algorithm cache は thread_local かつ device ごとに保持する。
- DFlash2 drafter の量子化 bundle は対象 linear に EXL3-INT8（mul24）または FP8 を受理する。
  DFlash2 が共有する target `lm_head` も EXL3-INT8（mul24）を受理し、INT8 経路で logits を計算する。

実装は以下の 3 層に分かれる。

- `src/shelf/kernels/optimized/linear/exl3_family/` — `mul24/`（INT8 の decode /
  prefill / prefill_super64 / projection / projection_prefill / split_plan / workspace）および
  variant 制約（`variant.cpp`）。
- `src/shelf/kernels/fused/exl3/` — decode 融合（`decode.hip`, `producer_rotate.hip`,
  `producer_rotate_rows.hip`, `rotate_quantize.hip`, `rotate_out.hip`, `group_gemm.hip`）および
  MoE 用 grouped EXL3（`grouped.hip`）。
- `src/shelf/inference/execution/` — dispatch 選択（`optimized_dispatch.hip`, `moe_dispatch.hip`,
  `exl3_dispatch_decision.h`, `hipblaslt_abi.h`）。

#### 復号と常駐レイアウト

- 復号（GEMM 内、読むたびに）: 重み 1 個の state は、タイルの循環ビット列（word 内は MSB 先頭）から
  `(t * bits + bits - 16 + 256 * bits) mod (256 * bits)` の位置の 16 bit。`q = (B - 509) >> 2`、`B` は
  `state * 0xDCD12D`（uint32、24 bit 定数なので `v_mul_u32_u24` 1 命令）の 4 byte の和で、範囲は −128..127。
  実数値は `q * kExl3Int8GridStep`（`4 * 887 * 2^-17`）。タイル内の並びは WMMA の B フラグメント順で、
  ストリーム位置 `t` は行 `k = 8 * (t / 128) + t % 8`、列 `n = (t / 8) % 16`。lane `l` が復号する 8 個
  （`t = 8l..8l+7`）がそのまま iu8 WMMA の B フラグメントになる。CPU 参照は `exl3_decode_int8`。
  整数 3 bit の `exl3_mul24_gemm_kernel` は、1 wave が 16 行タイルを 1 枚または 2 枚処理するとき（1〜32 行、`MT=1, 2`）、
  連続する 2 個の 32 bit 語から 8 個の state を取り出す。最後の state の終端も先頭語から 64 bit 以内に収まる。
  decode、group GEMM、grouped MoE、prefill、Qwen4 Megakernel の 5 / 6 bit 経路と、`head_screen` の 6 bit 精査では、
  それぞれ連続 4 タイル 160 ワード（1 レーン 5 ワード）および連続 2 タイル 96 ワード（1 レーン 3 ワード）を Wave32 結合読込みし、
  `__shfl` と符号バイアス融合 `udot4` / `v_perm_b32` により分岐ゼロで 8 個の int8 値を直接復元する。
  K 分割の末尾に割り当てるグループがない場合は、その分割の有効行にゼロを書き、重みの先読みを省く。
- 常駐形式: dense 重みの 16x16 タイルはロード時に CPU で `[kt][nt]` から `[nt][kt]`（n-major）へ
  並べ替える（`exl3_tiles_to_nmajor`）。MoE の expert plane は canonical の `[kt][nt]` のまま常駐する。

#### カーネル選択条件（dense prefill A / B と decode 融合）

`try_launch_linear_exl3_mul24`（`optimized_dispatch.hip`）は workspace layout
（`exl3_detail::mul24::make_workspace_layout`）から chunk 行数と `dense_ok` を計算し、
`exl3_mul24_use_dense(dense_ok, n_rows, dense_min_rows, rowsum_bytes)`（既定 `dense_min_rows = 256`、
`SHELF_EXL3_INT8_DENSE` で変更、`0` で無効）で prefill 経路と decode 経路を分岐する。

| 条件 | 選択経路 | 構造・launch 構成 |
| --- | --- | --- |
| `use_dense && n % 256 == 0 && k % 64 == 0` | **Prefill dense（自前 gfx12 iu8 WMMA）** | `rotate_quantize` → `rowscale`（行最大 scale へ再量子化、エネルギー比が `SHELF_EXL3_INT8_FLAG`（既定 0.5）超の行は最大 `rows/8` 行まで flagged 退避）→ `recon_super64`（64-K supertile のフラグメント平面へ INT8 展開）→ `prefill_super64`（出力回転・H128・`svh`・BF16 書き出しを融合）→ flagged 行の融合 GEMM → flagged 行 fixup。出力が BF16 でない場合は `prefill_super64` の int32 出力と `rotate_out_i32` を使う |
| `use_dense && (n % 256 != 0 \|\| k % 64 != 0)` | **Prefill dense（int32 経路）** | 同じ tile を使えない形状は `decode` 経路の `mul24_gemm` で計算する |
| `!use_dense`（decode・verify・小行数） | **Decode / 小・中行数（融合・K-split）** | 3 launch: `rotate_quantize` → `mul24_gemm`（`exl3_mul24_gemm_splits` が `rows <= 64` の K 分割数を決定）→ `rotate_out`。さらに下述の projection group 統合と producer / boundary 融合が条件成立時に適用される |

既定の `SHELF_EXL3_PREFILL_MODE=rb32` では、K と N が 128 の倍数で作業領域が足りる BF16 出力の dense prefill において、均一の 4・5・6 ビット重みを入力回転・量子化と融合 GEMM の 2 回の起動で処理する（K 方向の 128 要素ごとに活性スケールを適用）。均一の 5・6 ビット重みを行単位の再量子化経路へ戻す場合は `SHELF_EXL3_PREFILL_MODE=rb32_4bpw` を指定する。

- **prefill tile の重み平面**: `recon_super64` が `(n tile, 64-K)` ごとに 1 KiB を書き、1 lane の 32 B が
  4 個の k16 フラグメントになる。GEMM は重みを LDS に置かずレジスタへ直読みし、活性だけを 64-K
  tile で LDS に段取りする。
- **Projection group 統合**。共通実装は同じ入力を使う連続した BF16 入出力の投影を最大3個まとめる。
  4・5・6ビットは64行以下、3ビットおよび混在ビット（`half_rate`・`RateBlock` を含む）は16行以下を対象とする。混在時は投影ごとの
  ビット幅で GEMM を実行する。K 分割は 128 要素単位で、末尾の空区間を部分和の加算から除く。producer を同時に融合する場合は全投影のビット幅をそろえる。
  入力回転、GEMM、出力回転で各1回起動する。ワークスペース不足、入出力の重複、出力列の部分書き込み、
  デバッグ設定や対象外の prefill では個別の経路を使う。
- **単一カーネル投影**。明示指定時は32行以下（`rows <= 32`）の3・4・5・6ビット BF16 投影で入力回転から出力回転までをまとめる。
  適用条件と指定方法は [環境変数一覧](../user/env_vars.md) を参照。
- **Decode 融合（`src/shelf/kernels/fused/exl3/`）**: `num_prefill_requests == 0` の Decode/Verify 条件を満たす箇所で、
  前段演算と入力回転・量子化（または後段の `rotate_out` と残差加算・正規化）を 1 launch にまとめる。
  対象は `SWIGLU` → `down_proj`（`rows <= 16`）、`SIGMOID + MUL` → `o_proj`（`rows <= 16`）、GDN gated norm →
  `out_proj`（`rows <= 16`）、`OUTPUT_GATHER + RMS_NORM` → `lm_head`（`actual_rows <= 32` かつ `actual_outputs <= 32`、複数 request の `num_requests > 1` batch を含む）、および boundary I8/I9
  （`rotate_out + RESIDUAL_ADD + RMS_NORM + projection rotate`）。
  個別の無効化環境変数は [../user/env_vars.md](../user/env_vars.md#8-診断計測デバッグ開発者切り分け用) を参照。
- **出力回転と小・中行数 GEMM タイル**: 整列した buffer / stride を満たす小・中行数の出力回転は 128 列単位の
  wave 分割を使い、512 行以上は f4 経路を使う。active rows の device 指定が無い一部 4 / 5-bit 形状
  （`N=512 / 1024`, `K >= 1024`）は専用タイルを選ぶ。
- **workspace**: xrot / dense / accum / rowsum の領域は、EXL3 linear を実際に実行する program に
  対してだけ execution workspace から切り出す（`program_needs_exl3_workspace`）。
  xrot 領域に int8 codes / scales と flagged 行の slot / codes / scales、
  accum 領域に int32 累積器と flagged 行の F32 出力を配置し、入らない行数は
  chunk 分割で実行する。EXL3 重みを持たない model では確保せず、arena の残りを KV pool へ回す
  （executor footprint の見積もりは `qwen35_executor_reserve_bytes` の `exl3_linear_workspace` 引数で制御）。

#### MoE routed experts（grouped EXL3）

rank-3 の grouped EXL3 は `LINEAR_EXL3_INT8_GROUPED`（`moe_dispatch.hip` →
`launch_gemm_exl3_int8_grouped` → `src/shelf/kernels/fused/exl3/grouped.hip`）で実行する。

- **INT8 活性（iu8 WMMA）**: 回転後の活性（`suh` と H128）を 128 要素ごとに int8 化し、
  iu8 WMMA で int32 累積して group scale と `kExl3Int8GridStep` を適用する。
- prefill の pre-rotate 経路（`launch_exl3_grouped_activate` / `launch_exl3_grouped_activate_pair` /
  `launch_exl3_grouped_swiglu_activate` → `gemm_mul24_grouped_kernel_prerot` /
  `gemm_mul24_grouped_kernel_prerot_up_swiglu`）では、入力の `suh` 乗算・H128 回転・INT8 量子化を事前実行し、
  GEMM 側で XOR スウィズルした単一バッファ共有メモリ（入力バッファと 2 グループ出力エピローグを共用、LDS 16 KiB 以下）を用いて
  1 ブロックあたり最大 4 / 6 / 8 グループ（64 / 96 / 128 行）で EXL3 トレリス復号結果を再利用する（4 / 5 / 6 bit では
  Wave32 結合読込み＋`__shfl` 復号および 4 bit `n_tiles == 1` のループ反転・事前フェッチを適用）。
  `launch_exl3_grouped_activate_pair` は 1 グループ（最大 16 行）あたり 1 CTA で `suh` をレジスタ再利用し、
  末尾 CTA で非空チャンクのみを詰めた `Exl3GroupedChunkMap` を同時生成して GEMM の空ブロック起動を省く。
  `k >= 1024` の単体 pre-rotate は 1 行あたり 1 CTA の
  `exl3_grouped_activate_rowblock_kernel` を使用する。既定ではエキスパートあたり平均行数に応じて
  2（16 行未満）・4（16〜27 行）・6（28〜191 行、1 ブロックあたり最大 96 行）・8（192 行以上、1 ブロックあたり最大 128 行）を
  自動選択し、少数行 decode 等の inline 経路は従来どおり GEMM 内回転で融合 group 数 1 または 2（既定 2）を使う。
- prefill の連続する `gate` + `up` + `SWIGLU` + `down`（`actual_rows > 16`、均一 3/4/5/6 bit・非ホスト退避・`n_tiles == 1`）では、
  `try_launch_moe_grouped_prefill_fused`（`moe_dispatch.hip`）が融合経路を選択する。
  4 または 6 グループの非空チャンクを作れ、`gate` と `up` の入力平面を分離し、どちらにも重ならない `down` 活性領域を確保できる場合は、
  `launch_exl3_grouped_activate_pair` → `launch_exl3_mul24_grouped_prerot_gate_up_swiglu_activate` → `down` の 3 起動を使う。
  同時投影では `gate` 出力を保存しないため、その領域も `down` 活性に使える。
  同時投影が使えず、既存の `exl3_accum` または `exl3_dense` が `up` 用 INT8 平面を収容できる場合は、
  `launch_exl3_grouped_activate_pair`（入力 BF16 を 1 回読み `gate`/`up` 双方の INT8 活性・スケールと `Exl3GroupedChunkMap` を生成）→
  `gate` grouped GEMM → `launch_exl3_mul24_grouped_prerot_up_swiglu_activate`（`up` GEMM のエピローグに
  SwiGLU・`down.suh`・H128 回転・INT8 量子化を融合し、`up` / SwiGLU 中間出力の HBM 往復を省略）→ `down` grouped GEMM の 4 起動にまとめる。
  TP=4 Mod-4 等で `exl3_accum` / `exl3_dense` が `up` 用 INT8 平面より小さい場合は、追加 VRAM を確保せず
  `gate` 用の単一活性平面を `gate` GEMM 完了後に `up` 用へ上書き再利用する 2 パス構成（`exl3_grouped_activate_pair_kernel<false>`）へ自動で切り替え、
  `Exl3GroupedChunkMap` および `down` 用の一時 INT8 平面を `exl3_accum` / `exl3_dense` へ配置して融合経路を適用する。
  自動選択で同時投影が有効な場合、または `down` の 2 タイル処理が可能な場合は、平均 16〜96 行（トークン数 256 以上なら 8〜96 行）で 4 グループを優先する。
  このとき `down` の出力幅が 256 の倍数かつ 1,024 以上で、出力列方向の可変ブロック配置を使わない場合は、`down` 側の `n_tiles = 2` で CTA 数を半減する。
  `down` の出力領域が専用の BF16 ワークスペースで、トークン数 × `top_k`（最大 16）の行と、
  256 バイト境界に配置する変換表の全体が収まる場合に限り、同じ領域を再利用できる。
  行数の積は符号付き 32 ビットに収める。容量不足やビューの共有がある場合は通常の grouped 出力を使う。
  さらに同一セグメント内に `down` の出力を排他的に消費する `MOE_COMBINE` が存在し、`SHELF_MOE_DOWN_COMBINE_FUSE`（既定 `1`）が有効な場合は、
  `launch_exl3_grouped_combine_prep` で各トークンの有効スロットをエキスパート昇順に安定整列した変換表（`row_dst_slot`・`packed_weight`・`tok_count`）を未使用の grouped 出力領域末尾に構築し、
  `launch_exl3_mul24_grouped_prerot_down_combine` のエピローグがアトミック演算を使わず 64 bit コアレスド書込みのままトークン順の密パック BF16 領域へ直接出力する。
  後続の `MOE_COMBINE`（および `SIGMOID` / `HYPER_APPLY` / `RMS_NORM` 融合経路）は `launch_moe_combine_from_packed` または `packed_bf16` 経由でソート・間接参照なしに連続行を固定順序で合算するため、非融合経路とビット完全一致を保ちつつキャッシュ局所性を高める（追加 VRAM 確保なし）。
  `down` 側の一時 INT8 平面は既存の未使用ワークスペース領域（`down` 活性平面、未使用の SwiGLU / `up` 出力領域、
  `gate` 完了後の `gate` 活性平面、または `exl3_accum` / `exl3_dense`）を再利用し、ローカルのエキスパート数・行容量・生存中の入出力との非重複を確認できた場合に融合を適用する。
  直後に共有エキスパート（EXL3 `shared_gate` + `shared_up` + `SWIGLU` + `shared_down`、`rb32_gemmd` 適用対象）が続く場合、
  既定では routed experts 完了後に主ストリームで直列実行する。`SHELF_MOE_SHARED_OVERLAP=1` を指定し、かつ
  既存の `exl3_xrot` / `exl3_dense` / `exl3_rowsum` およびワークスペース領域が routed experts と完全に非重複であることを検証できた場合は、
  実行器が所有する補助ストリーム上で共有エキスパートを routed experts と並列実行する（追加 VRAM 確保なし。`shared_down` 出力が routed 中間領域と重なる場合は
  `shared_down` GEMM のみ合流後に主ストリームで実行する）。グラフキャプチャ中は直列実行する。融合は `SHELF_DISABLE_MOE_PREFILL_FUSED`、
  共有エキスパート並列実行は後方互換の `SHELF_DISABLE_MOE_SHARED_OVERLAP` で優先無効化できる。
- 事前回転で 4 グループ以上を指定した場合、n-tile 数の既定は 1。n-tile 数を 2 に固定すると融合は最大 4 グループとなる。
  高再利用経路には INT8 コードの 16 バイト整列と `svh` の先頭および expert 間ストライドの 8 バイト整列が必要で、
  それ以外は最大 2 グループの経路を使う。上書き設定は[環境変数一覧](../user/env_vars.md)を参照。
- loader は各 expert の mul24 marker（`0x00DCD12D`）とビット幅を検査する。GPU の標準レイアウトでは
  1〜8 の整数ビットと 2.5 / 3.5 / 4.5 ビットに対応し、expert ごとに幅が異なる場合はオフセット表を使う。
  host offload は均一幅、CPU MoE の N-major レイアウトは均一の 3 または 4 ビットが条件となる。

## KV quantization

推論時のKVキャッシュは `PagedKVPool` の storage dtype として選択する。CLI では
`--kv-cache-dtype` で指定し、weight 量子化とは独立。

| dtype | code | scale / 構造 | 備考 |
| --- | --- | --- | --- |
| `bf16` | bf16 | なし | 既定。全モデル・TP / PP 対応 |
| `fp8` | fp8_e4m3 | per (token, kv_head) f32 | 長 context decode で split-KV（LDS LUT 経由 dequant） |
| `rotg4` / `rotg4:k4v4` / `rotg4:k5v4` (`[:s0\|s16]`) | RHT-256 + `g=32` 6-bit 階層スケール + Adaptive 2-Mode (`Gauss4`/`MidRise16`) + `Sink-16` | FP16 `s_vec` + 8×6-bit sub-block + 1-bit mode + 既定先頭 16 token FP16 (`k_sink_pool`/`v_sink_pool`) | 16B アライン (`K=136/168 B, V=136 B`)。FP16 WMMA attention・TP/PP/QSA/DFlash2/MTP 対応。容量・性能は [../perf/kv-rotg4.md](../perf/kv-rotg4.md) |

RotG4 は head_dim 256 で使う。KV 入力の NaN と無限大はゼロに置き換え、入力と RHT 後の成分を FP16 の有限範囲に収める。Sink スロットとページ対応表は固定予約量に含まれる。空き KV 容量は追加トークンに割り当てられるページ本体のバイト数で表す。

- `bf16` / `fp8` とも長 context decode で KV split/reduce（flash-decoding 型
  2 kernel、`max_visible >= 2048`）を使う。`rotg4` は decode / tree verify の分割に
  `rotg4_split_wmma`（FP16 WMMA）+ `rotg4_reduce`、prefill に 2048-tok ブロック展開
  （`attention_paged_prefill_rotg4_unpack_block` → `attention_paged_prefill_bf16_hd256_fast`）を使う。
  ヘッド次元 256 の BF16 と展開後の RotG4 は、Q を 64 行、KV を 32 トークンずつ処理する。末尾の不完全なページと因果境界は行ごとに判定し、ブロックマスクの有無でカーネルを選ぶ。
- 未定義の `--kv-cache-dtype` 文字列は起動時に明示エラーで拒否する。

### fp8 KV の paged attention 数値契約

`kPagedAttentionPrefillMinRows` 以上の行数をまとめて処理する prefill は、
QK^T と PV を fp8 WMMA（e4m3）で計算する。契約は次のとおり。

- Q は行単位の `amax/448` を scale として e4m3 化し、score 復元時に scale を掛ける。
  行 `amax` は bf16 を float へ変換して求める（整数化した値を scale にしてはならない）。
- K は保存済みの code と per (token, kv_head) の `k_scale` をそのまま使い、
  score は `q_scale * k_scale * softmax_scale` で復元する。
- V は LDS へ `[head_dim][page_tokens]`（dim 優先）で staging し、PV の B fragment を
  dim 行から読む。KV pool 上の `[token][head_dim]` のまま B fragment を作ってはならない。
- P は page 内の最大値で正規化して e4m3 化し、PV 出力に `p_scale` を掛けて復元する。
  page の最大値が `kPQuantMinScale`（1e-30）未満のときは寄与 0 として扱う。
  逆数が inf になると `0 * inf` が NaN になるため、この下限が必要である。
- Softmax の指数和は量子化せず、そのまま最終正規化に使う。
- 診断は `shelf-bench quality` の `--score-start-position` で採点位置を固定して行う
  （[testing.md](testing.md)）。

## ti8

4 ランクの [2-Shot AllReduce](multi-gpu.md) でスイッチ間を移動する FP32 部分和を 8 要素ずつ 12 バイトに収める。
重みや KV キャッシュは変更しない。絶対値の上位 2 個を `m1`、`m2` とする。

- 通常は `m1 / 508` を BF16 に丸めたスケールと、符号付き 10 ビットの値 8 個を使う。
- `m1 > 6 × m2` では最大要素を符号 1 ビット、指数 8 ビット、仮数 12 ビットに丸め、残り 7 個を符号付き 8 ビットで表す。
  非有限値があれば先頭の非有限値をこの 21 ビット枠に置き、残りの NaN と正負の無限大には専用の符号を割り当てる。
- スケールの下限は BF16 の最小正数とし、非正規化数の逆数を求める前に分子・分母を同じ 2 のべき乗で拡大する。
  全ゼロの入力はゼロに復号する。スイッチ間の圧縮は非可逆であり、生成 ID の一致は保証しない。
