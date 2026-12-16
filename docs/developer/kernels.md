# Kernels

model 非依存の最適化済み kernel は `src/shelf/kernels/optimized/`（public は
`include/shelf/kernels/optimized/`）に置く。Qwen35 が使う。
複数の論理演算を 1 launch で行う融合 kernel は `src/shelf/kernels/fused/`（public は
`include/shelf/kernels/fused/`）に置く。
Qwen35 が使う correctness reference は `src/shelf/kernels/correctness/`、
DFlash2 固有 kernel は `src/shelf/kernels/dflash2/`、
ホスト CPU の AVX2 演算（`--moe-cpu` のコールドエキスパート FFN など）は `src/shelf/kernels/cpu/` に置く。
`src/shelf/models/qwen35/kernels/` は持たない。

```text
shelf/
├── kernels/fused/              # 複数の論理演算を 1 launch で行う融合 kernel
├── kernels/optimized/          # model 非依存の単一演算の gfx1201 向け高速実装
├── kernels/cpu/                # ホスト AVX2 演算（shelf_cpu_moe）
├── kernels/correctness/        # 遅いが正確な参照実装（E2E token exactness の基準）
└── kernels/dflash2/            # DFlash2 固有 kernel
```

`fused/` は最下層で、`optimized/` と `runtime/` からリンクされる。`fused/` から
`optimized/` のシンボルを参照してはならない（公開ヘッダの include は可）。
同じ family でも通常 kernel と融合 kernel が別ファイルになる場合は、通常 kernel を
`optimized/` に、融合 kernel を `fused/` に置く。両者が共有する device ヘルパーは
`include/shelf/kernels/fused/detail/` に置く。

## 分割ルール

- `KernelId` は論理IDであり、ファイル構成を決めない。
- 1 ファイル = 1 実装 family（同じ最適化問題）。複数の `__global__` / launcher を置いてよい。
- dtype は variant。同じ family の BF16 / FP8 は同じファイルに置く。
- `1 KernelId = 1 file` / `1 __global__ = 1 file` / `1 dtype = 1 file` は原則NG。
- 細切れの `silu.hip` / `sigmoid.hip` / `scale.hip` / `mul.hip` / `residual_add.hip` /
  `swiglu.hip` は作らず、`elementwise.hip` にまとめる。
- attention は `attention_paged_bf16.hip` / `attention_paged_fp8.hip` ではなく
  `paged_decode.hip` / `paged_prefill.hip` に BF16 / FP8 variant を内包する。

## Correctness

`correctness/model_dispatch_correctness.hip` が `KernelId` ごとに特殊化された
`__global__` (`model_dispatch_kernel<Id>`) と host switch dispatch + launcher を持ち、
`detail/*.inc` を include して 1 つの HIP translation unit を構成する。

```cpp
#include "detail/dispatch_env.h"
#include "detail/elementwise.inc"
#include "detail/normalization.inc"
#include "detail/linear.inc"
#include "detail/attention.inc"
#include "detail/gdn.inc"
#include "detail/embedding.inc"
#include "detail/output.inc"
```

これにより source 上は分割しつつ、次を満たす。

- KernelId switch は 1 箇所
- device helper の共有が容易
- RDC を要求しない
- correctness reference が 1 つに保たれる

`correctness/standalone/` は kernel 単体テスト用の参照実装
（`silu` / `swiglu` / `rmsnorm` / `gemm_bf16`）。E2E correctness と同じ階層に
二重実装を増やさない。可能なら `DispatchBinding` を作って
`model_dispatch_correctness` 経由で検証し、この階層を縮小する。

correctness path は production と同じ W8A8 contract で動く。activation quantize は
`Int8ActivationWorkspaceLayout` の preshuffle layout、同じ block scale、同じ丸めを
使う。`ValueBinding::row_stride` は要素単位であるため、byte pointer で行を進める
場合は dtype の要素サイズを掛ける。bf16 は `bf16` 型で load し、`uint16_t` を
数値として変換しない。

`test_activation_quantize_fp8_finegrained`（`gpu1;required`）は、production shape と
全入力 pattern で `ACTIVATION_QUANTIZE_FP8_FINEGRAINED` の correctness path が
generic kernel と codes / scales まで一致することを固定する。

`LINEAR_MXFP4_W4A8` の correctness path も同じ activation layout を使い、weight 側は
native layout（16 output x 32 K block、byte b = code[k=b] | code[k+16]<<4、
E8M0 scale は row-major）を読む。activation 平面は行基準 fold 形で、quantize / linear
とも [quantization.md](quantization.md) の activation contract に従う。
`test_mxfp4_linear`（`gpu1;required`）は、correctness path と optimized kernel の全 variant
が double 参照に対して bf16 出力の tolerance 内（bf16 exact >= 99.9%、rel_l2 < 2e-3）に
収まることを固定する。correctness path との bf16 一致率は診断情報として print するだけで
契約にはしない（reference 経路を optimized 側へ合わせ込む形を取らない）。
あわせて reference 側の rowref quantize と optimized 側の quantize が作る平面の bit 一致、
および weight scale group・codes stride・k_padded の contract 違反が dispatch 側で
`INVALID_PROGRAM` になることを固定する。

## Optimized

optimized variantは `src/shelf/kernels/optimized/` に実装する。
対象は RDNA4（`gfx1201` と実験対応の `gfx1200`）で、ファイル名にアーキテクチャの接尾辞は付けない。ソースは
`cmake/targets.cmake` に明示列挙する。

- correctness referenceはarch-independentで1つ。
- public launcher は semantic operator / optimization family ごとに置き、
  shape / dtype / algorithm variant の選択は launcher 内部に閉じ込め、runtime側へ漏らさない。
- WMMA kernelはgfx12 builtin（`_gfx12`）を使う。
- small-M（M=1..16）のbatch-invariant順序は `linear/bf16.hip` の exact-rows
  経路が担う。MTP verify はこの順序に依存する。
- `SmallRows` は 1 block = 1 出力行、256 thread、`kRows=1..16` の accumulator を持つ
  実験用 variant である。K を 8 BF16 ずつ読み、warp shuffle と LDS で 8 warp を
  まとめる。`shelf-bench gemm --impl smallrows` と `test_gemm_bf16_verify_exact` から
  強制できるが、production selector は選ばない。
  - 非投機 decode は EXL3 target で横ばい、FP8 は改善、MXFP4 は横ばいだった。
    DFlash2 の accept は target logits が変わるためプロンプト依存で、
    `run.sh` の en_db では悪化した。既定化の条件を満たさないため selector から外した。
  - 実測と判断は [../research/20261116/bf16_small_rows.md](../research/20261116/bf16_small_rows.md)。
- rows 17〜128 の BF16 は `WmmaSmallM` が担う。K が 64 の倍数、weight と input が
  16 byte 整列、input stride が 8 の倍数のときに選ばれ、満たさないときは従来の WMMA 系を使う。
  K を出力幅で決まる `KP` 個の論理区間に分ける（幅 2048 以下は 8、それ以外は 4）。
  1 block の `KW` 個の wave が `KP / KW` ラウンドで部分和を LDS に書き、担当 wave が
  区間番号の昇順に足す。同じ形状の重みなら、行数で `KW` が変わっても縮約順は変わらない。
  `OT`（出力 tile 数）と `KW` は
  `bf16_smallm_config(rows, out_features)` が決める。`KW × OT × MT` は LDS の 32 KiB で
  制限され、`MT > 4` では `OT = 1` のみ。`ExactRows` を許可した出力幅 257〜512 は従来どおり、
  17〜64 行では chunked `ExactRows` 系、65 行以上では `WmmaWide` を選ぶ。
  target の BF16 linear は 128 行から hipBLASLt を優先する。
  実測と判断は [../research/20261130/issue31_smallm_gemm.md](../research/20261130/issue31_smallm_gemm.md)。

### linear / FP8 W8A8

`src/shelf/kernels/optimized/linear/fp8.hip` は gfx1201 の FP8 WMMA で
E4M3 weight / activation を計算する。weight と activation は
`quantization/fp8/fp8_frag.h` の 16 出力 x 64 K fragment 順で常駐し、
weight scale は 128 x 128（`weight_scale_group` が 64 のときは 128 x 64）タイル、
activation scale は 128 K ごとの行 scale である。

- variant は `RowBlock1 / 2 / 4`（activation 行 tile の数）、`Prefill2D`、
  `SplitK`。
- `SplitK` は 1 block の warps が K の 128 K グループを連続に分担し、
  F32 accumulator を LDS に書いて warp 0 が split 昇順で足す。split は
  2 / 4 / 8 / 16 で、`config.split_k` が選ぶ。行 tile は
  rows > 32 かつ out_features >= 1024 のとき 32 行（MB2）、それ以外は
  16 行（MB1）で、`config.split_mb` が選ぶ。
- selector は `kFp8FinegrainedGemmWaveSlots`(=768) を埋めるように split を選ぶ。
  `base_waves = ceil(out_features/16) * ceil(rows/16)` が 768 未満のときだけで、
  K の 128 K グループが split あたり 4 個以上残ることを条件にする。
- split を使うのは rows <= 16 の全形状と、rows <= 64 かつ out_features <= 1024 の
  形状である。rows > 16 で out_features > 1024 の形状は、実測で RowBlock1 の方が
  速いため split しない。rows 17〜64 で split を使わない形状は、
  out_features <= 8192 なら RowBlock1、それ以外は rows <= 32 で RowBlock2、
  rows > 32 で RowBlock4 を選ぶ。
- split は 128 K グループの区間和を最後に足すため、RowBlock 系と bit 一致しない。
  correctness path との比較は tolerance で行う（`test_gemm_fp8_optimized`）。

### linear / MXFP4 W4A8

`src/shelf/kernels/optimized/linear/mxfp4.hip` は gfx1201 の FP8 WMMA
（`__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`）を E2M1 weight で使う。

- weight は native layout（[canonical_soa_payload.md](canonical_soa_payload.md) §11）。
  `mxfp4_expand` は `v_perm_b32` だけで E2M1 -> E4M3 と sign を展開する。
  sign は selector の bit3 で negative table を選ぶため、shift / or が不要である。
  native layout の (k, k+16) 対が WMMA operand の 8 byte と一致するので、
  展開は byte 再配置なしに operand register へ書ける。
- activation 平面は行基準 fold 形（[quantization.md](quantization.md)）なので、K ループに
  activation scale は現れない。行基準 `2^ref` は epilogue で 1 回掛ける。
- weight scale を E4M3 operand 側へ fold すると 32 K block の rescale も消え、WMMA
  fragment が K 全体を 1 本の accumulator へ chain する。fold しないときは 32 K block
  ごとに `acc = fma(c, weight_scale, acc)` を適用する。
- variant は `SplitK`（rows <= 64 かつ out_features <= 1024 かつ
  k_padded >= 2048、wave で K を分割し LDS で reduce。行 tile は
  rows > 32 かつ out_features >= 1024 のとき MB2、それ以外は MB1）、
  `RowBlock1 / 2 / 4`（activation 行 tile の数）、
  `Prefill2D`（rows >= 512 の prefill。1 block が 256 行 x 64 output、8 wave。
  128 K chunk ごとに weight fragment を展開して LDS へ stage し、4 行 tile で再利用する）、
  `Gemv`（rows <= 8 の decode / verify。1 lane = 1 output row、warp = 32 output row、
  block = 8 warp。native layout の 32 K block を `uint4` 1 回で読み、E2M1 -> E4M3
  展開を `dot4_f32_fp8_fp8` で畳む。K は block 内の 8 warp で分担し LDS で
  warp 昇順に reduce する。activation 行 tile は `kRows` 個の accumulator を持ち、
  weight 16 byte を全 row で共有する）。
- selector は rows <= 16 で RowBlock1、rows 17〜32 で out_features <= 8192 なら
  RowBlock1、それ以外は RowBlock2、rows > 192 は RowBlock4 を選ぶ。
  1 warp/block の RowBlock1 が、狭い N では MB2/4 の重み再利用より速い。
  この判定より前に `Gemv` を選ぶ条件が 2 つある。weight byte が L3
  （`kMxfp4GemmGemvMaxWeightBytes` = 64 MiB）以下で、かつ rows <= 4
  （rows 5〜8 は out_features <= 2560 のときだけ）であること。WMMA 経路が
  650〜1400 GB/s を出す帯（= 命令律速）では GEMV が 1.03x〜9.37x 速く、
  DRAM 天井 568〜595 GB/s に張り付く帯では GEMV が 0.93x〜0.98x で勝てない。
  variant 選択と geometry allowlist は `selectors/linear_selector.cpp` が hold する。
- out_features が 16 の倍数でないとき、RowBlock 系は最後の partial tile を
  column guard で処理する。guard が止めてよいのは out_features を超える
  weight fragment の load だけで、activation fragment は全 lane で読む。
  `Gemv` は out_features を超える lane の output row を最後の行へ clamp し、
  store だけを止める。全 lane が barrier に参加する必要があるためである。
  activation まで止めると valid な column が 0 になる
  （`test_mxfp4_linear` の `out=17/24/100` case）。SplitK と Prefill2D は
  元から activation load を column guard から分離している。
- activation codes / scales は FP8 W8A8 と同一の `Int8ActivationWorkspaceLayout`
  （64 K fragment block、scale row stride `align16(ceil(k_padded/128)*4)`）を読むが、
  scale 平面は column 0 の行基準だけを使う。
- **E8M0 の行基準 fold**（`d = ref[row] - e8m0[row][blk]` で E2M1 仮数を 2^-d 下げて
  E4M3 operand に畳み、`2^(ref-127)` を epilogue で 1 回適用する）は **Prefill2D のみ**
  で使う。RowBlock / SplitK / Gemv は rows == 1 で遅くなった（表参照コストが per-block
  rescale の削減を上回る）ため unfold のまま。variant 別の判定は
  `mxfp4_gemm_folds_row_ref(config.id)`。rows == 1 では fold の損得はほぼゼロに変わった
  （group 平面で観測した fold 損は行基準形では消える）が、採用は Prefill2D のまま据え置く。
- fold は `d <= 8` で E2M1 仮数を厳密に表現する（`d >= 9` は E4M3 subnormal の
  1.5 刻みを丸める）。payload は行単位の E8M0 最大値平面 `row_ref` と、全行の
  E8M0 幅が `kMxfp4FoldExactMaxDistance`(=8) 以内であることを示す `row_ref_exact` を
  持つ。**dispatch は `row_ref_exact` が false の payload で fold しない**
  （`optimized_dispatch.hip`）。厳密帯域の外では fold が E4M3 subnormal の下位を丸める
  ため値そのものが変わる。実測（Qwen3.8-27B MXFP4 の 3,904,000 行のうち幅 > 8 は
  5 行、2 tensor）と判断は
  [../research/20261103/mxfp4_gate_a_prime.md](../research/20261103/mxfp4_gate_a_prime.md)。
- **grouped 形** `launch_gemm_mxfp4_w4a8_grouped`（同ファイル）は rank-3 expert 平面を
  group table（expert index と行数）で読む。1 workgroup = 16 output column × 1 group
  （最大 `kMxfp4GemmRowTile` 行）で、expert base を codes / scales / row_ref の batch
  stride だけずらして使う。activation 平面と出力は **group row** 番号でアドレスする
  （group g は行 [g*16, g*16+16) を占有）。MoE の geometry は out_features が 16 の倍数
  なので column guard は持たず、`group_rows[g]` を超える行は計算するが store しない。
  fold の可否は dense と同じ規則（`weight_ref` を渡すかどうか）で、呼び出し側が
  `row_ref_exact` から決める。contract と test は
  [qwen35moe.md](qwen35moe.md) / `test_moe_grouped_linear`。

### linear / EXL3 family（mul24）

EXL3 カーネル群は通常経路を `src/shelf/kernels/optimized/linear/exl3_family/`（`mul24/`・
`variant.cpp`）に、融合経路および MoE 用 grouped 経路を `src/shelf/kernels/fused/exl3/` に配置する。

- `mul24/`（EXL3-INT8）: INT8 活性・iu8 WMMA のみ（`variant.cpp` が mul24 / INT8 活性以外を拒否）。
  `decode.hip` / `prefill.hip`（recon・rowscale 等）/ `prefill_super64.hip`（prefill の自前 gfx12 iu8 WMMA）/
  `projection.hip` / `projection_prefill.hip` / `split_plan.cpp` / `workspace.cpp` で構成する。
- `fused/exl3/`: `decode.hip` / `rotate_quantize.hip` / `rotate_out.hip` / `producer_rotate.hip` /
  `producer_rotate_rows.hip` / `group_gemm.hip` / `grouped.hip`（MoE routed experts、INT8 活性、
  内部で回転するため事前回転済み入力は不可）。
- prefill A（hipBLASLt INT8）と B（自前 WMMA）の切替条件、decode 融合、grouped 選択の詳細な契約は
  [quantization.md](quantization.md#exl3-int8mul24) を正本とする。

### moe / routing・combine

`src/shelf/kernels/fused/moe/router.hip` と `combine.hip` は standalone launcher で、
まだ `KernelId` も selector も持たない（graph 配線は未実装。
[qwen35moe.md](qwen35moe.md) を参照）。

- `launch_moe_router`: 1 workgroup = 1 token。f32 softmax → top-k（確率降順、同値は小
  index）→ top-k 合計で renormalize。expert 別件数を token tile 単位の histogram へ
  atomicAdd する（値は順序に依存しない）。
- `launch_moe_slot_scan` / `launch_moe_slot_scatter`: tile histogram から expert 別 slot
  範囲・group table・tile 別 base を決め、slot を expert 昇順 / token 昇順で group row
  へ写す。atomic は LDS の per-expert cursor だけで、block ごとに token 昇順を保持する
  ため結果は決定的である。scan は `row_token` を host 容量ぶん `-1` で埋める
  （activation 量子化は group 数ではなく容量ぶん row を launch する）。
  scan は 1 workgroup で、expert 別の合計は全 thread で LDS へ集約してから、prefix の計算を
  thread 0 が行う（thread 0 だけに依存ループを戻すと decode で 27 µs 級に遅い。計算順は
  expert index 昇順のままなので出力は変わらない）
- 連続する `MOE_PLAN_SCAN` と `MOE_PLAN_SCATTER` は 256 行以下で `launch_moe_slot_scan_scatter_split` に融合できる。各 Wave32 が 64 トークンのタイルを担当し、タイルごとに独立した LDS カーソルを使う。
- group は `kMxfp4GemmRowTile`(=16) slot までで、expert をまたがない。host 側の容量は
  `moe_group_count_upper_bound` / `moe_group_row_capacity` が単一の源。
- `launch_moe_combine`: 出力と使用する入力が 16 バイト整列し、特徴数と BF16 行ストライドが 8 の倍数のときは `moe_combine_vec8_kernel`（256 thread × 8 BF16 = 2,048 feature/block、4 ロード先読みパイプライン）、同じ条件を 8 バイト整列・4 の倍数で満たす場合は `moe_combine_vec4_kernel`、非整列または CPU MoE 併用時は `moe_combine_kernel` を起動する。top_k 個の group row を **group row 昇順（= expert 昇順）** に並べ替えて f32 で蓄積し、最後に 1 回 bf16 へ丸めるため、出力は分割前後で bit 一致する。shared expert を渡すと `gate_weight[t * gate_row_stride] * shared[t]` を routed 合計の後に足す。`gate_sigmoid=true` 時はゲートロジットの sigmoid も同時に適用する。さらに `launch_moe_combine_hyper_apply` により、`[SIGMOID ->] MOE_COMBINE -> HYPER_APPLY [-> RMS_NORM]` を 1 launch で実行し中間 `ffn_output` の HBM 往復を省略できる。
- activation 平面の生成は `launch_activation_quantize_mxfp4_rowref` の `row_index`
  間接参照を使う（`row_index[m] < 0` の行は zero operand + scale 1.0 になる）。
  これにより grouped GEMM は常に fragment order の 16 行 tile を連続で読む。

## gfx1201 の引数とタイル形状

GDN の WMMA verify と MoE の B=1 persistent カーネルは、処理段階ごとに
`__builtin_amdgcn_kernarg_segment_ptr()` から必要な引数を読み直す。
GDN は `GdnRecurrenceArgs`（296 バイト）、MoE は `MoePersistentB1Args`（488 バイト）を
単一の値引数として渡す。いずれも kernarg セグメントの先頭に構造体を置く。

Hy4 の prefill WMMA は、256 行以上かつ出力幅が 128 の倍数なら
`MT=2, NT=4, WM=4` を選ぶ。末尾の不完全なタイルでは `MT` を最大 2 に抑え、
残った行を複数のブロックに分ける。PLaMo の EXL3 整数 4 bit 射影では、
wave 内の shuffle で直前の復号語を共有する。

## workgroup barrier のスコープ

LDS のやり取りだけを order する barrier は `detail::lds_barrier()`
（`src/shelf/kernels/optimized/detail/lds_barrier_device.h`）を使う。

`__syncthreads()` は workgroup scope の全 address space に対する acquire-release fence であり、
gfx1201 では両側に `global_inv scope:SCOPE_SE` が emit される。これは次に読む global
（KV stream、activation codes、重み）の L0/L1 行を捨てる。`lds_barrier()` は fence を
`local` address space に限定するため、その invalidate が消える。

- 選択基準: barrier の後に、同一 block の別の thread がその kernel 内で書いた global を
  読む経路が無いか。無いなら `lds_barrier()`。
- atomic・arrival counter・block 間 global 通信を扱う barrier は `__syncthreads()` のまま。
  現状 `src/shelf/kernels/optimized/` で該当するのは `radix_topn.hip` だけである。
- kernel 境界を跨ぐ global の可視性は launch 自体が保証するため、barrier の役割ではない。

## paged attention の不変条件

Hy-MT3 と PLaMo 3 の 128 次元 head では、BF16 KV・BF16 出力・16 token/page の
登録済み形状に対して WMMA prefill を選択する。単一要求と mixed batch 内の
各 prefill 領域で、マスクなしは 128 行、block mask ありは 256 行を下限とする。
tree の祖先情報が付いた領域は専用の可視性判定を使う。BF16 タイルは 128 行以下で
32 行、それを超えると 64 行を処理する。端数タイルの Q 読み出しは同じ領域内に収め、
マスクでページを飛ばした場合も処理したページごとに V の LDS バッファを交互に使う。
FP8 KV の 128 次元タイルは低レベルの kernel 試験と `shelf-bench paged-attention`
から呼び出せる。モデルの実行時に登録されている 128 次元の形状は BF16 KV に限られる。

単一要求の直列 verify で、2〜16 行が同じページ表を共有し、可視位置が行順に増える場合、
24 query head・4 KV head・head dimension 256・16 token/page・F32 出力の長文経路は
`paged_verify.hip` を使う。対象は可視長 2048 以上で、tree と block mask はそれぞれの
専用経路を使う。BF16・FP8・RotG4 のどの形式でも 1 workgroup が 1 KV head と 1 split を担当し、
各 wave は query 行と GQA head の組み合わせを 16 個ずつ処理する。各ページの K/V は
workgroup 内で共有する。各行が device 側の位置で causal mask を適用する。
RotG4 の階層 KV では、物理ページ番号で VRAM とホストの格納先を選び、各領域のページ数を
層ストライドに使う。フル VRAM では格納先の分岐を含まないカーネルを使う。

部分結果は `[行][query head][split]` ごとに最大値・指数和・256 次元の未正規化出力を持つ。
RotG4 は同じ一時領域の末尾に回転済みの Q を置き、split 間で再利用して回転空間で直接計算し、
縮約後に最終出力のみ逆回転する。planner は実際の行数で一時領域の容量を確認し、タイルの選択を Graph の
再利用条件に含める。

`paged_decode.hip` / `paged_prefill.hip` は次を満たす。

- split-KV decode kernel（bf16 split / bf16 split reduce / fp8 split）が起動するのは、
  kv dtype ごとの capability 表に載っている `q_per_kv = q_heads / kv_heads` の geometry だけである。
  正本は `include/shelf/kernels/optimized/attention/paged_attention.h` の
  `paged_attention_bf16_split_supports(q_per_kv)`（4 / 6 / 8）と
  `paged_attention_fp8_split_supports(q_per_kv)`（4 / 6 / 8）で、kernel 側の gate と
  `plan_paged_attention` の split 選択の両方がそれを読む。planner は `split_capability` で
  kv dtype を選び、dtypeに無い instantiation を選ばない。capability の無い geometry は
  非 split decode kernel（1 workgroup / (row, q_head) で可視域を歩む）が受け持つ。
  kernel はこの条件を外れたときに `hipErrorInvalidValue` を返す（`hipErrorNotSupported` では
  ない）。dispatch 側は `hipErrorNotSupported` だけを correctness fallback へ訳すので、
  planner が capability を無視して splits を選べば実行は失敗として終わる。
- split 本体と reduce は `q_per_kv` ごとの別 instantiation で、partials の stride も
  `q_per_kv * (2 + head_dim)` である。片方だけを足すと stride がずれて**launch は成功したまま
  静かに誤った値**になる（`hipErrorInvalidValue` ですらない）。bf16 と fp8 の 8（MoE の 16/2）が
  それで、`tests/kernels/optimized/test_paged_attention.hip` の split16 比較（bf16 / fp8 双方）と
  `tests/unit/test_paged_attention_split_reduce_exact.hip` の q_per_kv 6 / 8 が対にする。

- `rotg4` は `src/shelf/kernels/fused/attention/rotg4.hip` の `rotg4_split_wmma`（FP16 WMMA・`kKBits` 4/5・`kQsa` bool・`q_per_kv` 16 列タイル反復）＋ `rotg4_reduce`（256-dim 逆 WHT 統合）を用いるため、任意の `q_per_kv` に対して同一 split/reduce 経路で動作し、DFlash2 の tree / QSA マスクにも対応する。
- RotG4 の Split-KV prefill では、混在バッチの各要求についてプレフィックスを含む系列長を使う。系列長が未指定ならバッチの最大可視長を使う。バッチの最大可視長がゼロなら最適化経路を選ばない。2,048 トークン単位のブロックで可視範囲までを展開し、範囲外の K と V はゼロとして扱う。TP の Verify グラフでこの経路を使用できる行数では、要求ごとの可視長をグラフの再利用判定に含める。
- QSA の block mask が付いた decode / prefill では、可視 block 数が indexer の
  select budget（`qsa_top_k`）以下なら全 block が選ばれる。このとき planner は
  `PagedAttentionPlan::mask_all_visible` を立て、dense kernel へ渡す mask を外す。
  mask を外すと kernel は page bitmap と token ごとの可視判定を省いた経路になる。
  可視 block が budget を超える場合は mask を保持する。A/B 用に
  `SHELF_DISABLE_QSA_DENSE_NO_MASK` で外す前の挙動へ戻せる。
- 正規化の分母（softmax の指数和）が 0 のときは出力を書かない。
  full decode / split / reduce の全経路で同じ扱いとし、`0/0` を出力へ書かない。
  分母が 0 になるのは可視 token が 1 つも寄与しない場合（範囲外 page のみの
  split、committed prefix も ancestor も無い tree 行）である。
- bf16 prefill は V の LDS を二重バッファ（`v_page[2]`）で持ち、page loop の
  終端 barrier を置かない代わりに、staging が直前 page の PV と別バッファに
  書くことを前提にする。`p_tile` / `s_part` / `row_*` は同じ page 内で
  barrier を挟んで更新する。
- fp8 prefill は V を単一バッファで持つため、page loop の終端で barrier を取る。
- fp8 prefill の量子化契約は [quantization.md](quantization.md) の
  「fp8 KV の paged attention 数値契約」を正本とする。
