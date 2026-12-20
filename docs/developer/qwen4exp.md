# Qwen4Exp (Qwen3.8-Flash-Next) contract

Qwen3.8-Flash-Next の `model_type=qwen4_exp` checkpoint を読み、text-only で実行する
ための仕様である。48 層、PLE 有効のモデルを扱う。MXFP4 の例は `models/Qwen3.8-Flash-Next-Quark-MXFP4`（routed / shared expert は
MXFP4、attention / GDN は per-channel FP8、PLE は `ngram-q` または FP8 shard。
BF16 shard は load-time INT6 量子化の廃止により未対応）。

## 1. identity と起動

`config.json` の `text_config` が `ple_layer_ids`、`hc_count`、`ngram_size` を持つ
checkpoint を Qwen4 系と判定する。`model_type` は allowlist gate であり、
`qwen4_exp` / `qwen4_exp_text` / `qwen4_moe` / `qwen4_moe_text` / `qwen4_moe_vision` を受理する。
`qwen4_moe*` は checkpoint の量子化形式に応じて `probe_model_dir` が振り分け、Block FP8（`128x128`）は `ModelFamily::Qwen4Moe`（`shelf::qwen4::moe` / `models/qwen4/moe`）、EXL3-INT8 / MXFP4 は `ModelFamily::Qwen4Exp`（`shelf::qwen4::exp` / `models/qwen4/exp`）のローダを用いる。共通基盤は `shelf::qwen4`（`models/qwen4/model` / `models/qwen4/weights`）に置く。

`shelf-compute` の自動選択は[量子化方式と GPU 枚数](../user/multi-gpu.md#複数-gpu-での自動選択)に従う。prefix cache は QSA key state と
PLE conv state を shadow slot に保持し（[prefix_cache.md](prefix_cache.md)）、restore 時に
PLE の n-gram history を復元 prefix で再 seed する。DFlash2 は
`--dflash2-model-dir` で有効になる。`--mtp` は checkpoint の MTP block を使う。
単発生成と serve の TP 分割、語彙射影の共有および候補の検証方式は
[mtp.md](mtp.md) を参照。routed expert は
`--tensor-parallel` に従って各行列の軸（gate/up は N、down は K）を分割する。

`## 2. 重みの形式とロード

| 領域 | checkpoint の形式 | rank の持ち方 |
| --- | --- | --- |
| routed expert | EXL3 INT8 / MXFP4 | 全エキスパートの行列を TP ランク間で分割 |
| shared expert | EXL3 / MXFP4 | 128 要素単位で各ランクに配分できるときは分割し、それ以外はランク 0 が担当 |
| attention / GDN | EXL3 / MXFP4 / FP8 | TP rank の local head / feature 幅に分割 |
| PLE table（FP8 shard checkpoint） | FP8 E4M3 per-tensor + BF16 `[1]` | CPU RAM に 1 個を共有 |
| PLE table（Ngram4 / Ngram5 / Ngram6 / Ngram8） | bundle root の `ngram_manifest.json`（`format: "ngram-q"`）と対応 safetensors shard | CPU RAM に 1 個を共有 |
| embed | BF16 / 事前量子化 `Int8W32`（`int8_w32_fp16_g32`） | rank ごとの語彙 shard を pinned host RAM に置く |
| lm_head | EXL3 / BF16（load 時に INT8 W32 化あり） | 全 rank に複製、または語彙分割 |
| hyper / router | HC の down / up は BF16 または `Int8W32`。router、hc_norm、block_inject は BF16。HC の変換条件は [HyperConnection](#hyperconnection) を参照 | 全 rank に複製 |

- routed expert は `preshuffle_mxfp4_native` で 16 出力 x 32 K の 256 バイト block に
  repack する。E8M0 scale は row-major、row reference は行ごとの最大 E8M0 byte。
- Qwen4Exp は 2 の累乗の TP を受け付ける。routed expert の matrix 分割は
  量子化形式の alignment 条件を満たす必要がある。EXL3 INT8 は各ブロックの N と K が
  128 の倍数である必要がある。幅 640 では、TP=2 は 3+2、TP=4 は 2+1+1+1 のブロックに分け、
  先頭を担当するランクをエキスパートごとに交代する。[分割条件](multi-gpu.md)を参照。
  TP=1 では全層を単一 GPU に配置する。
- lm_head は load 時に BF16 から INT8 W32 へオンライン量子化する
  （`--lm-head-int8 0` / `SHELF_LM_HEAD_INT8=0` で無効化）。量子化すると
  vocab-parallel head は `Int8W32`、DFlash2 の sharded proposal も `Int8W32` 経路で
  動く。無効にすると BF16 のままになり、DFlash2 の sharded proposal は
  BF16 用の exact-rows GEMM 経路を使う。
- TP=4 の MTP は単発生成・serve ともに各ランクがドラフト層を分担する。語彙分割時の候補選択とランク間の argmax は [MTP](mtp.md) を参照。
- MTP に wide residual を渡す executor は `normed_token_hidden_width` を
  `hc_count * hidden_size` にする。Qwen4Exp の pre-mixer residual は hidden より広く、
  既定値のままにすると出力 buffer が不足する。
- embed_tokens は VRAM ではなく pinned host RAM に置く。ローダは `PinnedHostArena`
  （`hipHostMallocMapped`）に BF16 または事前量子化 `Int8W32`（`int8_w32_fp16_g32`）表を配置し、
  device テンソルを作らない。`WeightSlot::device_ptr` には host ポインタが入り、
  embedding lookup は GPU から直接読む。tied embedding は扱わないため、常にこの配置になる。量は
  `MEMORY_PLAN host memory` の `embedding` に出る。
- routed expert は既定で全 local expert を VRAM に置く。`--moe-host-experts N`
  （layer あたり）を設定すると、各 layer の N expert を pinned host の plane に置き、
  残りを VRAM の slot に置く。host plane は `hipHostMallocMapped` で、GPU の grouped
  GEMM が PCIe 越しに読む。expert ごとの配置は device の slot map
  `int32 [layers][local_experts]` が持つ（`>= 0` は VRAM slot、`-1 - slot` は host slot）。
  `local_experts` は各 TP ランクで `num_experts` と一致する。
  EXL3 expert も同じ offload を使う。trellis / suh / svh を host の
  `host_codes / host_scales / host_row_ref` に置き、marker は全 expert で共通のため
  VRAM の 1 枚を共有する。grouped GEMM は hit/miss を別 launch にし、miss 側の
  group index は `miss_base` を `group_row_base` として元の group へ写像する。
  group fuse は hit/miss それぞれの `expert_group_begin` を使い、host offload 中も有効である。
- attention / GDN は `preshuffle_fp8_native` で gfx1201 の FP8 WMMA fragment order に
  する。活性は per-token dynamic FP8（`scale = amax / 448`）で、GEMM の epilogue で
  `weight_scale[o] * activation_scale[row]` を 1 回だけ適用する。
- PLE table は checkpoint の形式で 2 経路ある。bundle root に `ngram_manifest.json` を持つ
  checkpoint は `Ngram4` / `Ngram5` / `mixed` / `Ngram6` / `Ngram8`（`ngram-q`、[ngram_quantization.md](ngram_quantization.md)）
  としてロードする。HF shard 内の FP8 E4M3 per-tensor table は E4M3 code × per-tensor
  scale で復号する（`weight_scale` は BF16）。インデックス経路は 128 シャードを最大
  16 worker で読む。すべて起動時は rank の weight load と並行に prefetch する。
  HF shard の BF16 table は load-time INT6 W32 FP16 量子化を廃止したため
  `Status::unsupported` で拒否する。
- `--ple-hot-cache-gib N` を 0 以外にすると、`ngram-q`（`Ngram4` / `Ngram5` / `Ngram6` / `Ngram8`）の table を全量 host RAM
  へ読み込まず、mmap のページキャッシュを Cold 側、pinned host のブロックキャッシュを
  Hot 側として使う（`MADV_RANDOM` を設定）。ブロックは 2048 行である。このとき
  `MEMORY_PLAN host memory` の `PLE table` は Hot ブロックと codebook の実バイトを出し、
  Cold 側の mmap は含まない。0（既定）では `PLE table` にテーブル全体の論理サイズを表示する。
- 全量の事前読み込みは `--ple-prefault 1`（既定）かつ Hot キャッシュ無効時に行う。
  新規確保にはホストの `MemAvailable` がテーブルと安全余白の合計以上必要になる。
  余白は 1 GiB 以上のテーブルでは `max(8 GiB, table_bytes / 4)`、それ未満では
  `max(64 MiB, table_bytes)`。この判定は NUMA ノード別の空き容量やプロセスのメモリ上限を保証しない。
- GPU gather では N-gram の各行を `[codes | scale]` の順に並べ、FP8 はシャード順に連結する。
  非共有時は `hipHostMallocMapped | hipHostMallocPortable` を優先し、KFD の userptr 登録に伴う
  ページ移動時のキュー退避を避ける。メモリ不足なら同じ確保を繰り返さず、空き容量を再確認して匿名マッピングを試す。
  レプリカに有効な `SHELF_PLE_SHARED_FD` が渡された場合は、最初のプロセスが排他ロック下で共有領域を作成し、
  後続プロセスはヘッダーとサイズを照合して再利用する。共有に失敗しても各プロセスで全量を複製しない。
- 匿名・共有マッピングは登録直前に `MADV_NOHUGEPAGE` を設定し、事後の巨大ページへの結合を抑える。
  設定または HIP 登録に失敗したときは、元のファイルから CPU で行を読む。GPU がない場合や
  `SHELF_PLE_GPU_GATHER=0`、`--ple-prefault 0`、Hot キャッシュ有効時も CPU で読む。
  12 GiB 以上と見積もったテーブルは重みのロードとファイルキャッシュ解放後に読み込む。
- ポータブルなマッピングは同一プロセスの GPU ランク間で共有する。デバイスビューはテーブルを参照するため、
  呼び出し側は利用中のストリームとグラフの実行が完了するまでテーブルを保持し、移動後はビューを再取得する。
- MXFP4 / FP8 の preshuffle staging は関数ローカルの buffer を非同期コピーしない。
  同期コピーで device へ移してから buffer を破棄する。

### CPU 併用の routed expert

`--moe-cpu` は単一デバイスの 3bit・4bit mul24 を対象とする。ゲート・up・down の各平面をロード時に 16 × 16 タイルの N-major 順にする。VRAM とホストで同じ順序を使うので、ルート頻度に基づく既存のキャッシュ入れ替えを利用できる。ホストの trellis・入力スケール・出力スケールはページ境界に整列した `mmap` 領域に置き、`MADV_NOHUGEPAGE` を指定して HIP に登録する。

GPU と CPU の受け渡しは mapped-pinned（coherent）ホストメモリ上の Doorbell（`CpuMoeBell`）だけで行う。gate の投入位置で `cpu_moe_doorbell_publish` カーネルが入力 BF16・選択 ID・係数・配置表を Doorbell 領域へ書き、最後のブロックが `request` チケットを 1 進める。チケットは前回値からデバイス側で導くため、カーネル引数は再生ごとに変わらない。CPU の制御スレッドは `request` をスピン待ちし（無負荷が 5 ms 続くと 20 µs 間隔のポーリングへ移る）、コールド側の FFN を計算して `done` を書く。GPU はその間にヒット側と共有エキスパートを計算し、combine の直前の `cpu_moe_doorbell_wait` カーネルで `done` を待つ（60 秒で trap）。層ごとのホスト同期・`hipMemcpyAsync`・`hipEvent` は無い。

GPU は coherent な mapped 領域へ system-scope release で通知し、CPU は acquire で受け取る。CPU の完了通知も同じ順序で GPU へ渡す。キャプチャ中はチケットを進めず、再生ごとに各層が順に進める。投入が層の途中で失敗した場合は、ストリームと発行済みの CPU 処理を待ってから要求を終了する。バッチ完了時には CPU 側のエラーも検査し、終了時は GPU が共有領域を使い終えてからワーカーを止める。

8 トークン以下のバッチはコールド側をすべて CPU で計算する（decode モード）。9 トークン以上は split モードで、制御スレッドがホスト expert ごとのルート数を数え、32 行以上のものをルート数の降順にコールド expert 数の 25% まで GPU 担当に選ぶ（`SHELF_MOE_CPU_GPU_SHARE`・`SHELF_MOE_CPU_GPU_MIN_ROWS`）。GPU は最初のホスト平面の投入前に `cpu_moe_doorbell_split` で `split` チケットを待ち、CPU 担当グループの `miss_rows` を 0 にして、GPU 担当だけをゼロコピーの grouped カーネルで計算する。同じカーネルが CPU 担当だけを負値に残した配置表を作り、combine はそれを使う。分担は入力だけで決まり、実行タイミングに依存しない。CPU 経路が扱う最大バッチは 4096 トークンで、これを超えると従来どおり GPU が全ホスト平面を読む。

共通ライブラリ `shelf_cpu_moe` の入力は N-major の gate・up・down 平面、各平面の FP16 `suh`・`svh`、BF16 入力、expert 昇順のホストスロットとトークン番号と係数の組である。128 要素ごとに入力を回転し、最大絶対値を 127 で割ったスケールで INT8 化する。AVX2 は循環する 16bit 窓を 8 出力ずつ取り出し、乗算結果の 4 バイトの和から正本の INT8 コードを復元する。4 入力分の重みをまとめて符号を活性に移し、整数積和する。`B=1` は単一行専用に展開する。同じ expert に当たった全ルートを 1 バッチにし、2〜8 行は行ごとに、9 行以上は 16 列 × 128 K の重みを 1 回だけ復号して L1 に置き、8 行単位で再利用する。4 KiB ページ境界でハードウェアプリフェッチが止まるため、4 KiB 先の重みをソフトウェアで先読みする。gate・up・down の出力と SwiGLU の積をそれぞれ BF16 に丸める。

1 層は 1 回の起床と合流で処理する。タスク列は「ルートごとの入力回転 → expert × 出力 128 列の gate・up → ルートごとの SwiGLU と回転 → expert × 出力 128 列の down → トークン × 出力 128 列の重み付き合算」の順に並び、ワーカーは単一の原子カウンタで取り合い、先行タスクの完了だけをスピン待ちする。合算はルート番号の昇順に FMA するため、並列化しても結果は 1 スレッドの合算とビット単位で一致する。待機中のワーカーは 2 ms スピンした後に futex で休み、休んでいるワーカーがいる時だけ `notify_all` を発行する。ルート数が 128 以下の層は 32 スレッド、それより大きい層はプール全体（既定 64）を使う。

grouped カーネルは N-major 順を 3bit・4bit 専用のテンプレート実体で読む。canonical 順の実体は CPU 併用の追加前と同じコードになる。combine の加算順序は従来経路と異なる。CPU 側の FFN は R9700 とビット単位で一致するが、ホット側の後にコールド側の FP32 合計を 1 回で足すため、logits は従来経路と一致しない。

AVX2 スレッドプールと Doorbell 領域は executor ごとに保持する。CPU 併用・非併用を問わず PLE 付き executor でも Decode（`1 <= R == N <= 16`）と Verify の HIP Graph キャプチャが有効であり、外部入力ポインタやバッファ切り替え時は `GraphCacheSlot` 無効化と `DispatchStagingPool` の外部ポインタ再同期を行う。PLE 直接 GPU gather が有効な場合はキャプチャ外で毎ステップ行番号だけを double-buffered pinned mapped 領域へ書き、`launch_ple_gather` カーネルを Graph にキャプチャする。CPU フォールバック時はキャプチャ外で毎ステップ pinned staging へ書き、H2D コピーを Graph に入れる。値のトレースと中間活性の差し替えでは、GPU が両平面を計算して各中間値を実体化する。

## 3. TP の contract

TP は attention / GDN の matrix 軸、routed expert の matrix 軸、および
語彙分割に対応する `lm_head` を分割する。

- routed expert は gate/up の N と down の K を TP 分割し、MoE combine の後に
  TP グループ内で合算する。
- `tp_size == 4` では、
  `num_key_value_heads < tp_size`（例: `num_key_value_heads = 2`）の QSA 層で各 KV ヘッドを
  `tp_size / num_key_value_heads` ランクずつ複製し、各ランクがローカル Q ヘッド（6 ヘッド）と
  対応 KV ヘッド（1 ヘッド）を並列計算する。routed expert と shared expert はともに
  128 要素ブロック単位で列分割し、各ランクが部分和を `MoeCombineNode`（`tp_combine = 1`）で
  合流させる。全方向 P2P が有効な 4 GPU デコード（`SHELF_TP_ONESHOT=1`、既定）では、
  `moe_combine + shared_gate (+ sigmoid) + 4-rank P2P one-shot AllReduce + hyper_apply [+ rms_norm]`
  を単一カーネルへ融合して実行する。Prefill では 3 段階階層 ReduceScatter + AllGather（GPU 側原子バリアによる直接実行 `try_direct_sum`）と、
  単一活性平面再利用による Mod-4 対応 MoE 融合 prefill（`prerot_up_swiglu_activate`＋`down` 側 `n_tiles = 2`）を自動適用する。
  条件ごとの比較は [性能測定](../perf/current.md) に記載する。
- 共有行列を分割しない場合はランク 0 が共有エキスパートを計算する。
- TP=4 の語彙分割では各ランクが `lm_head` の語彙行を 1/4 ずつ持つ。
  共有埋め込みを使わず、語彙数を 4 等分できることが前提となる。EXL3 はさらにローカル語彙数が 128 の倍数、
  EXL3 と INT8 W32 は入力幅が 128 の倍数でパディングがない場合に分割する。条件を満たさないヘッドは複製する。
  制約なしの greedy 生成では各 rank の最大値と ID を交換し、全語彙の出力要求では全区間を結合する。
- attention / GDN は local head / feature 幅で lower し、`o_proj` / `out_proj` の
  後に `tp_combine` する。
- hyper-connection、router、embedding は replicated。
- PLE table は同一 process の rank で 1 個を共有する。

### 活性 workspace

同じ入力 `ValueId` を token 行の dense linear と group 行の MoE grouped linear が
読む場合、活性 quantize workspace を共有してはならない。program builder は group 行の
plane を bit 63 で分離し、token 行と group 行それぞれに
`ACTIVATION_QUANTIZE_MXFP4_ROWREF` を出す。group 行 plane の row 数は
`grouped_row_capacity(tokens, {local_experts, top_k})`、token 行 plane は row bucket の
token 行数である。

## 4. 層の構成

```text
embedding -> REPEAT_STREAMS(hc)
for each layer:
  PLE (layer 1 のみ)
  attn HyperConnection mix
  GDN または QSA
  HyperConnection apply
  mlp HyperConnection mix
  MoE
  HyperConnection apply
final hyper_connection_mixer
lm_head (final norm なし)
```

- embedding は hc 個の同一 stream へ複製する。
- GDN の出力ゲートは Qwen4 では sigmoid、Qwen3.5 では SiLU を使う。単一トークンの MoE decode で正規化・ゲート・EXL3 の回転量子化を融合する場合も、指定されたゲートを適用する。Q と K の L2 正規化を融合する場合、Q は逆ノルムを掛けてから投影用のスケールを掛け、個別演算と浮動小数点の積の順序を揃える。
- QSA は indexer の block bitmap を `PagedAttentionNode` の 2 番目の入力にする。
  bitmap がある場合、fp8 KV と行数の少ない chunk は tiled prefill を選ばない。
  `q_per_kv = 12` も QSA block-sparse kernel の対象で、1 CTA が 4 warp で
  12 query head を処理し、decode は split + reduce で実行する。
- MoE は router（global 512、top-10）、gate/up/down の 3 grouped linear、shared expert、
  combine で構成する。shared expert の gate は sigmoid。
- expert の slot map がある場合、router 後の plan scan は元の group を VRAM hit と
  host miss に分ける。gate/up/down はそれぞれ hit 用と miss 用の grouped GEMM を 2 回
  起動し、`group_row_base` で元の group 行へ書く。activation plane と combine の
  group row は 1 本のままである。miss は host plane の重みを PCIe 越しに読む。
- slot の入れ替えは step 間だけで行う。router は local expert ごとの route 数を
  `expert_route_freq` に積み、batch 完了後に累積頻度の順位で host expert と VRAM expert
  を再配置する。route 数が 層×local expert を超える batch（prefill 相当）は計画した交換を
  その step で全数消化し、decode step へ再配置を持ち越さない。それ以外の step は
  `--moe-cache-swap-budget`（既定 96）が 1 step の交換上限で、PCIe 予算
  （`--pcie-frac`）の範囲内で消化する。`--moe-cache-min-gain`（既定 150）が交換を採る
  最小の頻度差、`--moe-cache-rebalance-steps`（既定 4）が再評価の間隔、
  `--moe-cache-decay`（既定 4096）が frequency を 0.7 倍にする閾値である。
  交換は最大 16 組をまとめて実行する。demote（VRAM→host）と promote（host→VRAM）は
  それぞれ全組を非同期転送してから 1 回だけ stream sync し、staging には
  `hipHostMalloc` の pinned 領域を再利用する。slot map は交換後に対象層ごとに
  1 回だけ upload する。
- PLE は layer 1 の attention site の前に注入する。key_proj / value_proj /
  norm_key / norm_query / norm_conv / short conv を使う。

### HyperConnection

`HYPER_MIX` は `mean_h(gate[h] * normed[h])`、`HYPER_APPLY` は
`raw[h] + y * injection[h]` を BF16 で計算する。`HYPER_INJECT` は
`2 * sigmoid(x / hc)` を 1 launch で書く。site 全体は次の順に lower される。

```text
RMS_NORM -> LINEAR(down) -> SILU(1/hc) -> LINEAR(up) -> HYPER_MIX
  -> LINEAR(inject) -> HYPER_INJECT -> HYPER_APPLY
```

本体の `attn_hyper_connection`、`mlp_hyper_connection`、最終 `hyper_connection_mixer` の `input_mix_weight_{down,up}` が対象となる。35B-A3B では合計 162 行列、Qwen3.8-Flash-Next（48 層・97 箇所）では合計 194 行列である。既定では、FP16 入力を BF16 に丸めた後、BF16 行列を K 方向に 32 要素ずつ量子化する。各グループの絶対値の最大値から FP16 スケールを計算し、保存したスケールで符号付き INT8 コードを求める。全要素がゼロのグループはスケール 1、コード 0 とする。非有限の入力と FP16 スケールのオーバーフローはロードエラーとなる。ロード時変換は K が 32 の倍数である場合に行う（`K=320` の `input_mix_weight_up` を含む）。事前量子化済みの行列は保存されたコードとスケールを使う。

`SHELF_HC_KEEP_FP16=1` を指定すると、各行列の従来のロード形式と実行経路を使う。既に INT8 の行列も従来の BF16 活性化で計算する。`mtp.*`、`block_inject`、`hc_norm` はこの切り替えの対象外である。

既定の HC 射影では、16 行を超える BF16 出力に gfx12 の INT8 WMMA を使う。単独の `ONE_PLUS` `RMS_NORM` に続いて W8A8 が有効な本体 HC の `LINEAR_INT8_W32` が連続する場合（TP combine と `HYPER_APPLY` を融合した後のサイトを含む）は、`try_launch_rmsnorm_linear_int8_w32_w8a8` が `rmsnorm_oneplus_quant_int8_g32_kernel` で正規化済み BF16 と同時に `G=32` INT8 活性化コード・FP32 スケールを既設の EXL3 スクラッチへ書き出し、直後に `launch_linear_int8_w32_w8a8_prequant` を起動する（`SHELF_DISABLE_RMSNORM_INT8_W8A8` で無効化可能）。単独の down 射影も既設の EXL3 スクラッチに活性化コードと FP32 スケールを作り、512 行までは 16×128、513 行以上は 32×128 の出力タイルを使う。有効なスクラッチがなければカーネル内で活性化を量子化する。up 射影の前後に SiLU と `HYPER_MIX` が連続し、中間値の用途を融合区間に限定できる場合は、`silu(x / hc)` の量子化と up 射影・混合を 2 回の起動で行う。

単一 GPU の 1 トークン decode で、MoE の合成と HC 更新の直後に EXL3 の HC 射影が続く場合、メガカーネルは各レーンで連続する 8 要素から RMSNorm の平方和を計算する。標準の融合カーネルと同じ加算順を使う。

16 行以下の Decode / 少数行バッチでは、`hc == 4`、`hidden % 32 == 0`、`lowrank % 32 == 0`、`down`・`up` ともに `Int8W32` のサイトに対し、`try_launch_hyper_read_fused` が `[RMS_NORM ->] LINEAR_INT8_W32(down) -> [LINEAR_BF16(inject) ->] SILU -> LINEAR_INT8_W32(up) -> HYPER_MIX [-> HYPER_INJECT]` を 1 回のグリッド起動（`hyper_read_fused_int8_w32_kernel`、HIP Graph 互換、`SHELF_DISABLE_HC_READ_FUSED` で無効化可能）へ融合する。64 ワークグループが正規化と射影の仕事を順に取得し、各段階の仕事がすべて完了してから次段へ進む。実行中のブロックだけが仕事を取得するため、未起動のブロックの到着を待たない。進捗カウンタ 20 B は executor ごとにステータス領域に収め、最後のブロックが次の起動に向けて初期化する。融合はバッチの計算ストリーム上に限り、この領域を持つ executor は非同期解放時にも完了イベントを待つ。非融合フォールバック時は、小出力幅・広 K 向けの `linear_int8_w32_wide_k_kernel` と 8 バイトベクトル読み込み対応の `hyper_up_mix_int8_w32_vec_kernel`（16 行以下）を使う。

`HYPER_APPLY` の直後に `ONE_PLUS`（`Bf16PfOnePlus`）の `RMS_NORM` が連続し、`RMS_NORM` の入力スロットが `HYPER_APPLY` の出力スロットと一致する場合は、`try_launch_hyper_apply_rmsnorm` が `launch_hyper_apply_rmsnorm` へ融合して 1 launch で `apply_output` と `norm_output` の双方を書く。`hc == 4`・`512 < hidden <= 2048` かつ `rows > 16`（または `hc_inject` 融合時）では、1 block あたり 1 行・全 4 ストリームを担当する `hyper_apply_rmsnorm_hc4_single_kernel` を用い、`y` 読み込みを 4 回から 1 回へ削減しつつ、2×4 チャンク（`base = tid * 4` / `tid * 4 + 1024`）の積算順で従来の 1 `(row, stream)` 版（`hyper_apply_rmsnorm_kernel`）と BF16 ビット一致を保つ。

直後に W8A8 が有効な本体 HC の `LINEAR_INT8_W32`（`hc_down`、`rows > 16`、`hidden % 32 == 0`、BF16 出力）が連続し事前確保スクラッチが利用可能な場合は、`G=32` INT8 活性化コードおよび FP32 スケールを 1 パスで書き出す。単一 GPU の Prefill では、後続の `LINEAR_BF16`（`hc_inject`、出力幅が `hc`）も `kWithInject=true` で同一カーネルへ融合できる。正規化後の BF16 と重みの積を FP32 で部分和にしてから wave 内と wave 間で順に還元し、最後に BF16 へ丸める。独立した行列積とは加算順が異なるため、この射影とその後の生成列はビット一致を保証しない。`SHELF_DISABLE_HC_PREFILL_INJECT` で独立した行列積に戻せる。さらに `rows > 512` で `SILU -> LINEAR_INT8_W32(up) -> HYPER_MIX` が連続する場合は、`launch_linear_int8_w32_w8a8_prequant_silu_quant`（`hc_down` の WMMA エピローグで `SiLU + G=32 INT8` 量子化を実行）と `launch_hyper_up_mix` へつなぎ、7 ディスパッチを 3 回の起動にまとめる。事前量子化した入力の GEMM は 1,024 行未満で 64×128、1,024 行以上で 128×64 の出力タイルを使う。

直後の `HYPER_INJECT` が射影出力を排他的に使う場合は、出力先の重なりに応じて、射影の末尾または `hyper_up_mix` でシグモイドを適用する。必要なら SiLU の INT8 コードとスケールをまとめて `hc_down` 出力領域の末尾側へ移し、256 バイト境界に配置する。安全に分離できない場合は独立した `HYPER_INJECT` を残す。この判定は MoE 結合から始まる次の経路にも適用する。

`[SIGMOID ->] MOE_COMBINE -> HYPER_APPLY [-> RMS_NORM]` が同一セグメント内に連続し省略する中間値にビューがなく、次のコマンドの 1 入力だけがそれを読む場合は、`try_launch_moe_combine_hyper_apply` が `launch_moe_combine_hyper_apply` へ融合して中間 `ffn_output` の HBM 往復を省略する（`SHELF_DISABLE_MOE_COMBINE_HYPER_APPLY` で無効化可能）。単一 GPU の Prefill で `hc == 4`・`hidden <= 2048`・`hidden % 32 == 0`・`rows > 16` かつ後続に `hc_down`（および任意で `hc_inject`・`SILU -> hc_up -> HYPER_MIX`）が連続する場合は、`moe_combine_hyper_apply_hc4_single_kernel<true, kQuantInt8G32, kWithInject, kPacked>` により同様に `G=32` INT8 量子化・`hc_inject`・`hc_down` `SiLU+quant` 融合チェーン（先頭に SIGMOID、末尾に HYPER_INJECT がある場合は最大 10 ディスパッチ → 3 物理起動）へ統合する。融合時には入力、出力、作業領域の重なりを検査し、省略する中間値が他から参照されないことを確認する。`SHELF_DISABLE_HYPER_APPLY_RMSNORM` 設定時、トレース / layer override / dump 有効時、またはスパン非分離が成り立たない場合は融合を見送り、RMSNorm を個別に実行する。RMSNorm だけを無効化した場合、条件を満たす `MOE_COMBINE -> HYPER_APPLY` は融合できる。

### PLE

`PleTable::decode_row` は checkpoint の形式に応じて 2 経路を復号する。`Ngram4` / `Ngram5`
checkpoint は `ngram-q`、FP8 shard checkpoint は E4M3 code × per-tensor BF16 scale である。
`ngram_rows` は 16 head（bigram 8 + trigram 8）の行番号を返し、
`PleInputRuntime` が sequence ごとの token history から 16 行を gather する。
1 token あたり 16 行 = 2,560 要素である。

PLE の外部入力は、テーブルを登録した GPU（ポータブル登録成功時は同一プロセス内の全 GPU ランク）の executor が行番号バッファを確保できると、初期化時にデバイスごとのマップ済みポインタを解決し（`PleTable::resolve_gpu_gather_view`）、ホスト側で n-gram ハッシュ行番号だけを
double-buffered pinned mapped 領域（`Executor::external_input_row_ids_staging`、2 スロット、`shutdown` で解放）へ
書き込み、`PleTable::launch_gpu_gather_with_view` がストリームのデバイスを確認して `launch_ple_gather` を起動する。カーネルはピン留めホスト RAM 上の単一共有 PLE テーブルを
PCIe 経由で直接読み出して各ランクの `Executor::input_hidden` へ BF16 復号する（`Ngram4` / `Ngram5` / `mixed` / `Ngram6` / `Ngram8` / `FP8 E4M3` 全対応、
CPU gather とビット一致、HIP Graph キャプチャ互換、ホスト RAM 複製なし）。Graph は形状・入力経路・スロットごとに再利用する。PLE 付きバッチは非同期解放時も完了イベントを待ってから staging の再利用を許す。CPU プリフェッチは CPU 経路を選んだ executor で有効になる。

大容量の PLE は重みと同時にプリフェッチしない。4 ビットの行データと行スケールから見積もった容量が 12 GiB 以上なら、共有ロード時にテーブルを取得する。ページ固定を使う場合、大容量テーブルのロード前に重みファイルのページキャッシュを退避する。8 GiB 以上の N-gram テーブルは最大 4 ワーカーでコピーし、各 head のコピー後に読み取り元のファイルマッピングとページキャッシュを解放する。

CPU フォールバック時（`SHELF_PLE_GPU_GATHER=0`・低 RAM・`--ple-hot-cache-gib > 0`・ピン留め登録失敗時）や
明示的に `ExecuteBatchOptions::prepared_external_input` が渡された場合は、従来どおり gather 結果を
executor が持つ pinned staging（`Executor::external_input_staging`）へ `memcpy` してから
`hipMemcpyAsync` で device へ送る。CPU 経路は executor 初期化時に、直接 GPU 経路は明示的な準備済み入力を初めて受け取ったときに転送用 staging を確保し、shutdown で解放する。

CPU フォールバック時の多チャンク prefill 経路（`ContinuousBatcher::step` の AR prefill、`serve.hip` の
`mtp_prefill_step`、および `mtp_spec_prefill`）では、`PlePrefetchWorker`
（`include/shelf/runtime/ple_prefetch_worker.h`）を用いて GPU が現在チャンクを実行している間に
次チャンクのトークンと n-gram の次数に応じた直前の履歴をワーカーが所有し、PLE 行をバックグラウンドスレッドで `external_input_stateless` により並列 gather し、
`ExecuteBatchOptions::prepared_external_input` 経由で受け渡す（`SHELF_PLE_PREFETCH=0` で無効化可能）。
stateless gather でスキップされたシーケンス側の n-gram history は、prefill 完了時または
非プリフェッチ経路へ遷移する直前に `external_prefix_restore`（TP 時は `on_prefix_restored`）で
処理済みプレフィックスと再同期する。

### QSA

Qwen4Exp の indexer は `qwen_backbone::emit_qsa_indexer` で Q と K をまとめて投影する。
各要求が1トークンの decode では、Q の RMSNorm と RoPE、および未正規化の K の状態更新を
1回のカーネルで実行できる。融合は Q の一時値が RoPE で使い終わり、出力への書き込みが
他の入力を壊さない場合に適用する。prefill と投機検証は各演算を個別に実行する。

`QsaKeyStatePool` は sequence slot ごとに pooled key（既定は対称 `int8` と別配列のブロック単位 FP16 スケール `pooled_scales`、`SHELF_QSA_INDEX_DTYPE=bf16` で非量子化 BF16 へ切替可能）/ partial key / counts、さらに長文（既定で `147,456` ブロック≒576Ki トークン以上、または `SHELF_QSA_TWO_STAGE=1`）時は 16 細ブロック（64 トークン）単位の粗スーパーブロック最小・最大キー（`coarse_base`, BF16）を持つ。`SHELF_QSA_INDEX_DTYPE` は `int8`（未設定時の既定）または `bf16` のみ受理し、不正値は起動エラーとなる。 INT8 化では正規化・回転後の非有限成分を 0 として扱う。全ゼロブロックのスケールは 1 とし、それ以外は正の FP16 表現範囲に収める。2 段階層 Coarse-to-Fine QSA（既定 `top_m=256`, $\lambda_{\text{rope}}=0.5$, $\lambda_{\text{nope}}=1.0$）は `int8`・`bf16` の双方に対応し、Prefill・AR Decode Megakernel・Verify Megakernel（MTP `K=2` のマルチ CTA 並列還元 Top-K 含む）で動作する。既定設定で最大コンテキストが 520 Ki トークン以下なら粗バッファを確保しない。標準の prefill はバッチ内の全要求がしきい値に達してから粗選択を開始する。粗選択は候補を絞り込むため、全ブロックを走査した場合と選択結果が異なることがある。ホスト退避と遠方 LRU は、同じ QSA 設定で選択されたブロックの KV 値をそのまま保持する。
RotG4 の L2 ホストオフロード有効時、Decode / Verify Megakernel は QSA Attention 直前に 100% 無損失の 2 マイクロステップ（Micro-step A: `tag = (host_page_epoch << 32) | phys_blk` の 8-way Set-Associative 照合と `step_pin_mask` 保護、9-way 以上衝突時は `slot_map = -1` として既存の L2 ゼロコピー直読みへフォールバック、MTP `K=2` では厳密な $S_0 \cup S_1 \cup S_2$ の重複排除和集合を対象、Micro-step B: ミス分のみ全 CTA 協調ベクトルコピー）を GPU 完結・HIP Graph 互換・レジスタスピルゼロ（`priv=0`）で実行する。
`QSA_KEY_CACHE` は 4 token が揃った時点で mean → RMSNorm → partial RoPE を行い、
`int8` 時はブロック内の最大絶対値から FP16 スケール（`max_abs / 127`）を求めて対称 INT8 コードとスケールを書き込む。`QSA_SELECT` は score と選択を分ける。`int8` 時の Prefill スコア計算は 128B 整列の INT8 ブロックを exact FP16 フラグメントへ展開して `gfx12` FP16 WMMA で内積を求め、ReLU の正の同次性を利用してブロック末尾で FP16 スケールを 1 回だけ乗算する。Megakernel の Decode / Verify でも同様に FP16 スケールをループ先頭で先読みして 4-head 内積の裏に隠蔽する。Prefix Cache のホストチェックポイントおよび `kv-tier` の状態タグは `index_dtype`（`int8` / `bf16`）を含み、形式間の混線を防ぐ。score は
`kQsaScoreRowTile × kQsaScoreBlockTile`（2048 row × 8192 block）の workspace に
書く。全ブロックが収まる行数でスコアをまとめて計算できる場合は、単一パスの
radix select で上位 k 件を選ぶ。それ以外の場合はブロックをタイルに分け、
各タイルの候補を直前までの上位 k 件と統合する。
`PagedAttentionNode` の第 2 入力は、下位ビットからブロック番号順に選択結果を格納し、
先頭から `position + 1` トークンまでを可視とするビットマスクである。
行バケット `R16`〜`R128`（128 行以下）および QSA Sparse Attention 非対象形状では
行あたり `ceil(blocks / 32) * 4` バイトの全コンテキスト分を確保し、Decode・Verify・Tree Verify・
フォールバック経路がそのままビットマスクを参照できるようにする。
一方、QSA Sparse Attention 対象形状かつ `R256` 以上の行バケットでは、既存の Top-K 作業領域に
全行の密ブロック表とマルチウィンドウ状態が収まる限り、workspace 上のビットマスク幅を
`qsa_workspace_mask_bytes`（短文 Prefill 上限 4,096 トークン＋末尾境界 1 ブロックを覆う
`ceil(1025 / 32) * 4 = 132` バイト、16 バイト整列ストライド `144` バイト）へ上限固定する。
これにより `max_context_tokens` を 1Mi〜6Mi へ拡張しても Prefill 向け `execution_workspace` は
コンテキスト長に比例して膨張しない。

単一パスおよびマルチウィンドウのいずれでも、既存の Top-K 作業領域に全行の表が収まる場合は、
選択済みブロックの `int32` ID と行ごとの件数（`qsa_dense_blocks` / `qsa_dense_counts`）を出力する。
ID は昇順で、各行の件数は未完成の末尾ブロックを含めて最大 `top_k + 1`。
完全なブロック境界でビットマスクに次ブロックのビットが立っていても、
因果境界の先は参照せず、密表にもその ID を含めない。
可視長がマスク容量内（132 バイトでは 4,224 トークン以下）なら選択結果をビットマスクにも書く。
容量を超える場合、タイル化した選択経路では密ブロック表のみを書き、Attention は同じ選択結果に
対応する表を要求ごとの行オフセット付きで参照する。Tree Verify は既存のスコア領域に
行タイル単位でビットマスクを復元し、各行の祖先制約を適用する。
MTP ドラフタのウィンドウマスクは外部入力として全幅で確保し、Executor の外部入力予約に計上する。

通常の単一要求で 256 行以上の Prefill では、選択が必要な場合、可視長
4,096 トークンまではタイル化したマスク付き Attention を使用し、4,097 トークンから
QSA Sparse Attention を使用する。256 行未満のマスク付き要求では別の条件で
Sparse 経路を選ぶ。Sparse 経路では `gfx1200` / `gfx1201`、`rows >= 64`、
`splits == 1` の場合に FP16 入力・FP32 累積の WMMA を使い、1 クエリ行と
1 KV ヘッドを 1 Wave32 で処理する。対応するローカル Q/KV ヘッド比は 6、8、12。
QSA 層は 4 層周期（0 始まりで 3, 7, ..., 47）。

QSA を使う executor は、バッチ内の各要求の可視長（`prefix_tokens + num_tokens`）を、
状態の更新や HIP Graph の再生より前に検査する。上限は `max_blocks × compress_ratio`
トークンで、末尾ブロックが途中でも 1 ブロックを使う。bitmap の末尾の余剰ビットは容量に含めない。
decode・verify・prefill は上限ちょうどまで実行でき、1 トークンでも超えた要求があれば
バッチ全体に `Status::invalid_state` を返す。Qwen4-35B Megakernel を直接起動する場合は、
ホストが `max_visible_tokens` に可視長の上限を指定する。未指定（0）の場合は KV ページ表の
全トークンが QSA プールに収まることを確認する。

## 5. executor

`build_qwen4exp_model_definition` が lowering、QSA/PLE state layout、実行 config、
PLE hook を解決し、共通 `plan_executor(ModelDefinition&&, max_sequences)` が計画を作る。
`create_qwen4exp_model_executor` が QSA key state、PLE conv state、PLE input runtime を
作る。新しい sequence の最初の step（`position == 0`）で QSA / PLE state を zero に
する。prefix cache は無効である。
expert offload が有効な場合、`Executor::after_batch` が batch 完了後に
`shelf::moe::ExpertCache::step` を呼び、routing の収集と slot 交換を行う。

### DFlash2 target tap

`Qwen4LowerOptions::hidden_taps` に target 層を渡すと、各層の完了出力
（hyper stream 4 本）を平均した `[rows, hidden]` を external output の後ろへ追加する。
DFlash2 はこの値を target feature として使う。tap は
`ExecutorConfig::target_hidden_taps` から渡り、`run_dflash2_shot` と serve の
両方が同じ経路を使う。

Qwen4Exp（48 層 `qwen4_exp`）の DFlash2 は `--dflash2-drafts` を 6 以下に制限する。block_size 8 の
8 行 verify は 64 token で target-only と分岐する未解決課題があるため、
7 以上を要求された場合は 6 に cap して stderr に理由を出す。一方、`declared_model_type == "qwen4_moe"` の `Qwen4-35B-A3B` はこの cap の対象外とし、`--dflash2-drafts 7`（`M=8` Verify Megakernel）を受け付ける（host PLE gather のため `dflash2_host_token_ids` は維持する）。

## 6. 数値ダンプ

`SHELF_LAYER_DUMP_DIR=<dir>` を設定すると、層出力と well-known な中間値
（`L<layer>.gdn_*`、`L<layer>.moe_*`、`L<layer>.hidden_tap` など）を
BF16/F32 の raw ファイルと `.meta` に書き出す。ファイル名は
`tp<rank>_run<run>_<name>.bin` で、`.meta` に rows / features / stride / dtype / id を
持つ。デバッグ専用で、通常の実行では何も書かない。

## 7. 検証

```bash
./build/tests/test_qwen4exp_lower
./build/tests/test_qwen4exp_layer
./build/tests/test_qwen4exp_qsa_layer
./build/tests/test_hyper_connection
./build/tests/test_hyper_apply_rmsnorm_program
./build/tests/test_qsa_select
./build/tests/test_qsa_key_path
./build/tests/test_qsa_state_pool
./build/tests/test_qsa_attention_mask
./build/tests/test_qsa_decode_prep_program
./build/tests/test_paged_attention
./build/tests/test_executor_state_reserve
./build/tests/test_program_activation_planes
./build/tests/test_fp8_ptpc
```

`test_qsa_select` は CPU 参照の top-k と block bitmap を、chunk 境界（visible block
64 / 128）と compress_ratio 1 / 2 / 4 で比較する。`test_paged_attention` の
`QSA MASKED` ケースが、bitmap を消費する bf16 tiled prefill と bf16 / fp8 decode を
CPU 参照と突き合わせる。`test_executor_state_reserve` は state pool の予約 byte 数が
arena の実消費と一致することを検証する。

expert offload の E2E（TP=2）:

```bash
./build/shelf-compute --moe-host-experts 96 \
  --model-dir models/Qwen3.8-Flash-Next-Quark-MXFP4 \
  --input-ids-file prompt.ids --max-new-tokens 8 --max-seq-len 128 \
  --device 2,3 --tensor-parallel 2 --prefix-cache 0 --kv-cache-dtype bf16 \
  --temperature 0 --arena-gib 30
```

`--moe-cache-log-interval 1` で step ごとの hit rate と swap 数を stderr に出す。

実 checkpoint の E2E:

```bash
./build/shelf-compute --model-dir models/Qwen3.8-Flash-Next-Quark-MXFP4 \
  --input-ids-file prompt.ids --max-new-tokens 8 --max-seq-len 128 \
  --device 0,1 --tensor-parallel 2 --prefix-cache 0 --kv-cache-dtype bf16 \
  --temperature 0
```

自動選択と明示指定を照合するときは、同じプロンプトで生成 ID と並列構成を比較する。

## 8. Looped Adapter（`alesha_v3` / `ckpt_final.safetensors`）

`sliderforthewin/Looped-Qwen3.8-Flash-Next` などの `version: 3`（`alesha_v3`）アダプタは、`--loop-adapter`・`--loop-depth`・`--loop-gate`・`--loop-cd-alpha` を通じて単一 GPU（`TP=1`、MTP 併用時は `T=1` のみ）で動作する。

- **層分割とゼロオーバーヘッド不変条件**:
  - **Prelude** (`L0..15`): PLE 層（`L1`、`ple_layer_ids=[2]`）を含めて 1 回のみ通過し、PLE 参照コストや Conv 状態を増やさない（Core 区間に PLE 層が含まれる構成は拒否）。
  - **Middle Core** (`L16..31`): 16 層（GDN 12 層 + QSA 4 層）を $T$ 回反復し、論理 GDN 層数 $36 + 12(T - 1)$・論理 KV / QSA 層数 $12 + 4(T - 1)$ を割り当てる。`LoadedModel::effective_attention_layers` と `qwen4exp_state_pool_layouts` が KV / QSA / `MEMORY_PLAN` の予約を整合させる。
  - **Coda** (`L32..47`): `coda_lora_layers = 8` により先頭 8 層（`L32..39`）にのみ Coda LoRA を適用し、`L40..47` は凍結する。
  - `--loop-adapter` 未指定時または `--loop-depth 1` 指定時は単一パスと完全に同一の graph lowering・VRAM 配置・HIP Graph・logits を保つ。
- **4-stream HyperConnection 数式（`hc_count = 4`, `hidden_size = 2560`, 結合幅 `10240`）**:
  - `WorkspaceEntry`（`entry_rank = 128`, `s_hat_mode = "mul_ref_rms"`, $\epsilon = 10^{-6}$）および `CrossPassMixer`（`mixer_source = "core_exit"`, `mixer_rank = 128`, $\epsilon = 10^{-6}$）はいずれも stream ごとに `2560` 要素単位の RMS 正規化を行い、`m_prev` に直前 Core パス末尾出力 $s_{p-1}$ を接続する。
  - Entry と Mixer の投影行列は F32 で保持し、各サブ層の出力で BF16 に戻す。アダプタ側の RMSNorm はベースモデルの設定と独立した固定値 $\epsilon=10^{-6}$ を使う。
  - チェックポイント内の RMSNorm 重み（`norm_s` / `norm_a` / `mixer.norm`）は既に約 `1.0` のスケールを持つため `+1.0` オフセットは加えない。Mixer の `gamma` と `delta_kappa` にはパス番号と残り回数に対応する差分を加える。公開チェックポイントには7スロットあり、範囲外の番号は末尾のスロット6を使う。
- **Pass-Conditioned LoRA と MoE Router LoRA**:
  - rank-16（`lora_alpha = 32.0`）の LoRA を GDN（`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`）、QSA（`q/k/v/o_proj`）、Shared Expert（`gate/up/down_proj`）、および **MoE Router (`mlp.gate`, F32 logits)** に `LINEAR -> LOOPED_LORA_ADD` で重畳する。Router は F32 の A・B と F32 のベース logits で差分を加算する。ほかの LoRA は推論時の BF16 演算順序に合わせ、A 投影の出力、パスゲートの積、B 投影の出力をそれぞれ BF16 に丸める。
- **LoopCD-Hidden と `dflash_bridges.*`**:
  - `--loop-cd-alpha < 0`（既定）の場合はアダプタ JSON の `loop_cd_omega`（`ckpt_final.json` は `0.0`）を採用する。明示的な正値指定時は `loop_wide`（幅 `10240`）に対して global RMS 正規化付き外挿を行う。最終状態を $m$、外挿後の状態を $h$ とすると、補正係数は $\sqrt{(\mathrm{mean}(m^2)+10^{-6})/(\mathrm{mean}(h^2)+10^{-6})}$ である。
  - `ckpt_final.safetensors` に含まれる全 863 テンソル（`dflash_bridges.layer_{25,35,45}.{norm.weight,proj_a,proj_b}` 9 テンソルを含む）について、複数パスでは型・形状・有限値を検証する。各 bridge は同一層の norm・A・B を一組として検証し、通常推論には層番号だけを保持する。深さ 1 ではテンソル名、個数、パススロット数、bridge の型と形状を確認し、重みを GPU へ転送しない。

検証コマンド:

```bash
./build/tests/test_looped_qwen4exp_contract
./build/tests/test_looped_qwen4exp_kernels
```

## 9. Qwen4-35B-A3B（`qwen4_moe` EXL3-INT8 / MXFP4）および Megakernel（Decode / Verify / BatchDecode）

`Qwen/Qwen4-35B-A3B`（`architectures: ["Qwen4MoeForConditionalGeneration"]`、`model_type: "qwen4_moe"` / `"qwen4_moe_text"` / `"qwen4_moe_vision"`）のうち EXL3-INT8 / MXFP4 量子化チェックポイントは `src/shelf/models/qwen4/`（`shelf::qwen4`）を共通基盤としつつ `shelf::qwen4::exp`（`models/qwen4/exp`）経路でロード・実行する（Block FP8 `128x128` チェックポイントは `shelf::qwen4::moe` / `models/qwen4/moe` 経路を維持）。

- **identity とジオメトリ**:
  - `num_hidden_layers=40`（3:1 GDN 30 層 + QSA 10 層）、`hidden_size=2048`、`num_experts=256`、`num_experts_per_tok=8`、`moe_intermediate_size=512`、`shared_expert_intermediate_size=512`、`num_attention_heads=16`、`num_key_value_heads=2`、`head_dim=256`、`linear_num_key_heads=16`、`linear_num_value_heads=32`、`linear_key_head_dim=128`、`linear_value_head_dim=128`、`hc_count=4`、`hc_lowrank=256`、`indexer_budget=2048`、`indexer_compress_ratio=4`、`indexer_head_dim=128`、`indexer_kv_heads=1`、`indexer_n_heads=4`、`vocab_size=248320`、`max_position_embeddings=1048576`、`output_gate_type="sigmoid"`、`mrope_section=[11,11,10]` を受理する。
- **PLE `head_dim` の一般化（`128` / `160` 対応）**:
  - `Qwen4-35B-A3B` は `ple_layer_ids=[2]`（`layers.1.ple.*`）、`ngram_size=3`、`heads_per_ngram=8`、`ple_embed_dim=2048`、`split_ngram_parts=128` を持ち、`ple.head_dim = 2048 / ((3 - 1) * 8) = 128` となる。共通層 `src/shelf/models/qwen4/model/config.cpp`（および `ple_geometry.cpp`）と `PleTable` が任意の `ple.head_dim`（`128` / `160` を含む）に対応する。
- **ROTG4 1M コンテキスト契約と QSA 疎アテンション最適化**:
  - `PagedAttentionSelector` は ROTG4 KV（`F32` 出力、`head_dim=256`、`page_tokens=16`）について `(q_heads=16, kv_heads=2)` および `(q_heads=8, kv_heads=1)` の両方で `max_visible_tokens = 1048576` まで `Optimized` 実装を選択する。
  - `qsa_sparse.hip`（`launch_qsa_sparse_attention_rotg4` / `launch_qsa_sparse_prefill_wmma_*`）は `QPerKv=6/8/12` および直交 ROTG4 変換（token ごとの WHT を廃止し、`q` 事前変換 + 累積後 `acc` 逆変換のみを実行）に対応し、`paged_attention_dispatch.hip` は QSA decode 領域で `PhysicalPagedAttentionVariant::QsaSparseRotG4Compact` + `QsaReduce` を使用する（tree verify は `QsaSparseRotG4` を維持）。通常の Prefill は `gfx1201`、`splits == 1`、64 行以上で WMMA を選ぶ。密な選択ブロック表があり、`QPerKv=6/8` で必要な領域が収まる場合は、連続 8 行の選択ブロックの和集合を 4 Wave32 で処理する。`qsa_sparse_union8_build_kernel` は read-before-CAS によるハッシュ挿入・Wave 集約圧縮・Wave 内シャッフル併用 bitonic ソートで和集合を構築し、Wave アクティブマスク別バケット順（同一バケット内はブロック番号昇順）に並べて非アクティブ Wave の `Q@K^T`・softmax・`P@V` を省略する。ROTG4 は最大 32 トークン分の可視スコアをまとめて調べ、各クエリヘッドのオンライン softmax の基準値を更新する。積和には事前に回転した Q と FP16 WMMA（V 転置 LDS の衝突回避共通スウィズル、および `v_hdr`・V コード・次ステップ K のパイプライン先読み付き）を使い、BF16・FP8 E4M3 は BF16 WMMA を使う。各行の選択マスクと因果境界を適用し、異なる系列を含むタイルや和集合が上限（ROTG4 は 2,048、他は 1,536 ブロック）を超えるタイルは行単位 WMMA で処理する。非有限値などで WMMA が使えない場合は FP32 で再計算する。
  - 和集合の作業領域は `decode_attn_partials` を再利用する。ROTG4 の回転済み Q と行ごとのフラグには Top-K 完了後の `qsa_scores` または和集合の作業領域の未使用部分を使う。`SHELF_DISABLE_QSA_UNION_PREFILL=1` でこの最適化を無効化できる。専用の WMMA 起動 API は 16 行以上で和集合を利用できる。
  - `qsa.hip` と `qsa_dispatch.hip` はレジスタ常駐 0-LDS・0-barrier の WMMA スコア計算（`qsa_score_wmma_kernel` / `qsa_score_slices_kernel`）と単一パス 3-pass Radix Top-K + wave-ballot マスク出力（`qsa_topk_single_pass_kernel`、LDS `8,320 B`、`spill=0`）を実行する。既存の `qsa_scores`（64 MiB）に 16 行以上が収まるときは行を分割し、それ未満では 8,192 ブロック単位の分割・結合を使う。スコアが同じ場合は小さいブロック ID を優先する。有効可視ブロック範囲は `!capturing_graph` 時は厳密上限、`capturing_graph` 時は 8,192-block 単位の `GraphCacheSlot::qsa_window_count` バケットへ制限する。
- **B=1 Decode Megakernel（`gfx1201`）**:
  - EXL3-INT8 射影は K 方向の反復に入る前に重みのレートを判定する。1 行（`gemm_exl3_prequant_f32`）および Verify の 2 行 4/5/6 bpw（`gemm_exl3_prequant_f32_dot2`）はゼロ埋め WMMA を使わず、`__builtin_amdgcn_sudot4` による直接整数内積と `__shfl_xor(..., 16)` の 2 半区間合算で計算する。4/5/6 bpw のトレリス復号は符号バイアス融合 `udot4` と `v_perm_b32` バイトパックで 8 個の int8 値を直接生成する。5 bpw は Wave32 で隣接する 16×16 タイル 4 枚の計 160 ワード（1 レーン 5 ワード）、6 bpw は隣接する 16×16 タイル 2 枚の計 96 ワード（1 レーン 3 ワード）を結合読込みし、各レーンで汎用デコーダーと同じ 8 個の値を復元する（Decode および Verify の `m_sub <= 2` と `kMT = 1, 2, 3` の全タイルに適用）。
  - 実装は `include/shelf/kernels/fused/qwen4_35b/megakernel.h`・`src/shelf/kernels/fused/qwen4_35b/megakernel.hip` および `include/shelf/models/qwen4/model/megakernel_dispatch.h`・`src/shelf/models/qwen4/model/megakernel_dispatch.hip` に置き、`src/shelf/models/qwen4/model/megakernel_eligibility.cpp`（`qwen4_35b_megakernel_capable` が `ExecutorConfig::qwen4_35b_megakernel` を設定）を経て `src/shelf/runtime/executor.hip` の単一リクエスト decode 経路から呼ぶ。
  - 単一リクエスト・`B=1` decode（`actual_rows == 1`、`num_requests == 1`、`num_decode_requests == 1`、`cpu_moe == nullptr`、かつ `TP=1`、細粒度 P2P バッファを備えた `TP=2`、または `fg4` 4-rank P2P リングを備えた `TP=4`）で、`embed_tokens`（`BF16` または `Int8W32` / `int8_w32_fp16_g32` 直接 gather/dequantize）、40 層（PLE 注入 + 層ごとに `BF16` / `Int8W32` 混在可能な HyperConnection `input_mix_weight_{down,up}` 融合 + GDN / QSA + MoE 256E top-8 + shared expert）および final mixer（`BF16` / `Int8W32` 対応）を `128 CTA × 256 threads` の単一 `hipLaunchCooperativeKernel` に統合し、EXL3-INT8（動的 `RateBlock`、`BF16` フォールバック）および `BF16` / `ROTG4`（`k4v4` / `k5v4` + `Sink-16`）KV をサポートする。`TP=2` 時は `<kKvDType, kTpSize>` テンプレート特殊化と、`hipDeviceMallocFinegrained` の 640 KiB 細粒度受信領域を Verify と共有する。各 32 ビット語のビット反転値を到着の目印とし、反転してゼロになる語は書き込まず、該当位置だけを別のマスクで伝える。受信側は全語が非ゼロ、またはゼロの位置とマスクが完全に一致したときに読み取りを完了し、使用領域をゼロに戻す。各 Wave の `s_wait_storecnt 0` とグリッド同期を経て次の交換へ進む。連番の下位 1 ビットで領域を交互に使い、`fg_my_flags[4]` に連番を保存する。相手の中断を検出した場合はエラーを記録して待機を解き、通信領域は再初期化するまで使用しない。この方式で全 40 層の attn/MoE AllReduce を完結する。`TP=2` でも `inline_gdn_pq`・`inline_qsa_pq`・`fused_gdn_ab`・`fused_gdn_p3`・`fused_o_proj_split`・`moe_fused` の 6 融合を解放し、`pc == 10`（`o_proj` split-K 還元＋AllReduce＋HyperApply＋RMSNorm）と `pc == 16`（MoE combine＋AllReduce＋HyperApply＋次層 RMSNorm）では 8 CTA（各 1 Wave）で並列 P2P 交換し、`ctrl->tp_ar_arrived` が前回の値に 8 を加えた値と一致した時点で 4 CTA 並列の HyperApply＋RMSNorm へ引き継ぎ、単一 `grid_barrier` に統合する。GDN/QSA 128/82-CTA split-K、GDN `kVTile=16` 128-CTA 再帰 にも対応し、`lm_head` テール（`out_tail_begin`）以降のみ `execute_program_tp_ranges` へ接続する。
  - `qwen4_35b_decode_megakernel_kernel<kKvDType, kTpSize>` は `amdgpu_waves_per_eu(12, 12)` と単一パス `do { ... } while (false)` ディスパッチにより `12 waves/SIMD` 推論構成で動作し、事前量子化 + 128 CTA split-K 並列の単一 GEMM エンジン（`ConstGlobalPtr` 非時間的ロードと `lds_barrier()` による軽量同期）・LDS ベース引数配置・埋め込み段での `ctrl->qsa_rope_cos/sin` 事前計算・QSA 3 パス Radix Top-K + 並列タイブレークによる `qsa_sel_blocks` 圧縮走査とレジスタ直接 ROTG4 Attention（および HC `up+mix_reduce` 4 系統先読み / `hyper_apply+rmsnorm` / `o_proj` split-K 結合融合 / MoE レジスタソート Top-8 + router・shared-P1 融合 + `combine+hyper_apply+次層 norm` / GDN `conv1d+L2+a,b`・Phase 3 `out_proj` 事前量子化融合 + 非時間的再帰状態アクセス / QSA `o_proj` 事前量子化融合）を採用する。`tools/check_kernel_spills.py` で制御ベクトルの有無を含む全構成（`BF16`/`ROTG4` × `TP=1`/`TP=2`/`TP=4`）ともに `vgpr_spill=0` / `sgpr_spill=0` / `private=0` を契約とし、tail 側の `try_launch_final_gather` / `final_gather_norm_rotate<2048, 2, false>` 融合（`OUTPUT_GATHER` + `lm_head` EXL3-INT8 事前量子化）と合わせて 5 launches/step となる。
  - TP=1 でルータと共有エキスパートを同時に実行する場合も、ルータの内積は入力を 512 要素ずつ 4 区間に分け、各区間の部分和を入力順に加算する。Decode と Verify の `o_proj` 融合では各レーンが 1,024 要素離れた 2 組を担当し、後続の RMSNorm と同じ順序で二乗和を計算する。
  - 適用時は PLE 外部入力（`external_input_preparer`）を含む構成でもステップごとの H2D コピーと cooperative launch を HIP Graph にキャプチャして再利用できる。
  - **TP=2 GPU-MCU 協調ディスパッチ（AR Decode・統合 MTP）**: `TP=2`（2× R9700・同一 PCIe スイッチ内 P2P）かつ `SHELF_MCU=1`/`auto` 有効時、AR Decode（既定 `c=2..16`・`SHELF_MCU_BATCH_DECODE_MIN_ROWS=1` で `c=1` も可、`rotg4`/`bf16` KV、`fp8` KV は `SHELF_MCU_BATCH_DECODE=1` の明示時のみ）および統合 MTP（既定 `c=1..4`・`SHELF_MCU_BATCH_MTP_TP2_MAX_SLOTS` で調整可、Greedy、`rotg4`/`fp8` KV）の双方で GPU-MCU 常駐 FSM 経路を実行できる。
    - 通信プロトコルは LL128 細粒度 P2P 受信領域（`fg_my_inbox`/`fg_peer_inbox`、5 秒相当の `wall_clock64()` ウォッチドッグ付き、`M > 32` 行では `kThreads` ストライド走査）および `o_proj` split-K 融合インライン LL128 AllReduce に加え、16 KiB の専用細粒度 P2P 補助領域（`McuTpAuxSlot` 二重バッファ・最大 64 行・`my_flags[8]` 単調連番）で語彙分割 `lm_head` の `(max_val, global_id)` を 1 CTA で相互交換する（同値時は小さいトークン ID を優先）。受信時に連番と行数を照合し、不一致時は中断する。語彙は両ランクで等分し、Bit3 では各分割を 128 行単位とする。
    - AR Decode は投入前に両ランクの常駐グリッド、ステップ数、語彙処理と PLE の実行方法を照合し、不一致時は通常経路に戻る。`batch_decode_tp2_{single_rotg4,rotg4,bf16,fp8}` と `batch_decode_m16_tp2_{rotg4,bf16,fp8}` の 7 変種を提供し、連続バッチ実行時は、全アクティブ要求を同じデコードに含められるときに限り、ランク間で KV ページ事前確保と PLE 履歴更新を同期して複数ステップの自律バーストを実行する。入力処理の途中で割り込むデコードは 1 ステップでスケジューラーへ戻す。各ランクの語彙分割 Bit3 `head_screen` は GPU-MCU 有効時にのみ構築・使用し、非 MCU の HIP `lm_head` 経路では `!vocab_sharded` ガードで除外して `SHELF_MCU=0` 経路への影響を避ける。
    - 統合 MTP は `McuBatchMtpTeam` が両ランクの常駐セッションを統括し、`batch_mtp_draft_tp2_fp8` と `batch_mtp_verify_tp2_{rotg4,bf16,fp8}` の 4 変種を両 GPU へ同時ドアベル投入する。既定では `c > 4` を通常の MTP 経路へ委ねつつ `c <= 4`（および高並列実行の終盤テール）を常駐 FSM で高速化する。`draft_step` と `accept_step` で P2P argmax を交換して全スロットの採択・ロールバック・N-gram 状態を両ランクで厳密一致させ、タイムアウトや異常時は `tp_barrier->abort()` で対向ランクの待機を即時解除して安全停止する。
  - `SHELF_QWEN4_35B_MEGAKERNEL=0` で標準経路に戻り、`SHELF_QWEN4_35B_MEGAKERNEL_DEBUG=1` で非適用理由を stderr へ出力する。

- **Verify / BatchDecode Megakernel（`gfx1201`）**:
  - 実装は `src/shelf/kernels/fused/qwen4_35b/verify_megakernel.hip`（共通デバイス補助 `run_qsa_core_batch<kKvDType, kTpSize>` 等は `src/shelf/kernels/fused/qwen4_35b/detail/common_device.h`、`kQwen4_35bVerifyMaxM = 64u`、`kQwen4_35bVerifyTileM = 16u`、`kQwen4_35bVerifyQsaTileM = 8u`）に置き、`qwen4_35b_verify_megakernel_kernel<kKvDType, kTpSize, kQsaWmma>`（`128 CTA × 256 threads`、LDS `<= 16 KiB`、`vgpr_spill=0` / `sgpr_spill=0` / `private=0`）を単一 `hipLaunchCooperativeKernel` で起動する（`TP=1` / `TP=2` / `TP=4` を含む）。
  - 融合する行数は BatchDecode では BF16 が 2～16 行・ROTG4 が 2～64 行、Verify では BF16 が 2～8 行・ROTG4 が 2～64 行である（`c=16 × MTP K=2` の `M=48`、`c=8 × DFlash2 K=7` の `M=64`、`c=16 × DFlash2 K=3` の `M=64` を単一 Verify Megakernel で処理する）。BF16 の 9 行以上の Verify は標準経路で処理する。適用条件は単一要求・複数要求で共通で、HIP Graph は BatchDecode で最大 64 要求（ROTG4）、複数要求 Verify で最大 16 要求・64 行をキャプチャして再利用できる。
  - HyperConnection は 4 行以下で非時間的ロードを使う。5 行以上では各 wave が 16 出力行分の重みをストライド 36 の LDS に集め、16 行単位で WMMA を実行する。`Int8W32` は K 方向の 32 要素ごとに出力行のスケールを乗じる。17 行以上では最大 3 タイルが重みを共有する。
  - EXL3 GEMM は 1 行および 2 行（4/5/6 bpw）を `gemm_exl3_prequant_f32` / `gemm_exl3_prequant_f32_dot2` の `sudot4` 直接内積経路で処理し、3～48 行（および 1～2 行の非 4/5/6 bpw）は `gemm_exl3_prequant_f32_mt<1|2|3>` で各 K チャンクの量子化済み活性化（`codes`・`scales`）をストライド 34 の LDS（`Qwen4VerifyQCache`、`kMT <= 2` では 2 面交互ダブルバッファで内ループ末尾バリアを省略）へ協調キャッシュした上で分岐なし `ds_load_b64` により WMMA を実行する。49 行以上は 48 行と残りに分ける。4 bpw の重みの読み出しは各部分の実行行数が 4 以下なら非時間的ロードを使う。
  - QSA は同一要求の連続行をまとめて状態を更新し、最大 4 行で索引キーを共有する。各行の可視範囲でスコアを計算し、完成ブロックが 512 個を超える行では上位 512 個をブロック番号順に出力する。同点では小さい番号を優先する。可視ブロック数が 2,048 以下なら行ごとに 1 CTA でスコアを LDS に保持する。遠方 LRU が有効で同じ要求に複数行がある場合は、要求ごとに同じ深さの行を集めて順に処理する。
  - Attention は最大 8 行を一度に処理する。行と KV ヘッドの組に CTA を均等に割り当て、余りは先頭から 1 CTA ずつ配る。部分和は CTA ごとに 8 ヘッド分の最大値、指数和、256 要素の加重和を持ち、CTA 番号順に統合する。分割数により加算順が変わるため異なる行数でのビット一致は保証しない。RotG4 は FP16 WMMA と FP32 累積を使う。GPU-MCU は部分和の直後に回転済みクエリを置き、索引の制御情報は部分和より前の専用領域に分離する。単一 GPU の通常の Verify / BatchDecode では `SHELF_QWEN4_35B_QSA_WMMA=0` で RotG4 の内積と加重和をスカラー演算に切り替え、各 KV ヘッドを 64 分割して番号順に加算する。
  - 各行の Top-8 は CTA 0 の 256 スレッドでまとめる。エキスパートごとに最初の出現位置と最大 64 行のビットマスクを LDS に記録し、エキスパートを初出順、エキスパート内の行を入力順に配置する。この順序により、K 分割する射影と各出力行の対応が決まる。TP=2 の AllReduce（`tp_allreduce_bf16_rows_f32` および `pc == 10` の `o_proj` split-K 融合・`pc == 16` の MoE combine 融合）は 640 KiB の細粒度受信領域 を 2 スロット（各 256 KiB ペイロード＋64 KiB マスク）で交互に使い、全 128 CTA 分担の relaxed `SCOPE_SYS` 128-bit Flag-in-Data 交換（`global_store_b128`/`global_load_b128 scope:SCOPE_SYS`＋`s_wait_storecnt 0`＋`pc == 9/15` 事前 PCIe リンク起床、MALL フラッシュなし）で `own + peer` を FP32 合算し、標準経路の `tp_sum_hyper_apply_bf16_kernel` と同様に FP32 のまま `hyper_apply` へ渡す。
  - TP=4 では 4 ランクすべてが相互に P2P で読み書きできる場合に、通常の 1 段 AllReduce と同じ受信領域を使う。`Qwen4_35bCtrl::tp4` は通信層が所有する 4 ランク分の受信領域、到着フラグ、自ランクの行別連番を参照する。初期化と再割り当ての際にアドレスの転送完了を確認する。グラフのキャプチャ中は補助ストリームを使う。
  - Decode は CTA 0、Verify と BatchDecode は 1 行につき 1 CTA で交換する。行別連番の下位 2 ビットで 4 スロットを選ぶ。各 Wave が `global_store_b128 scope:SCOPE_SYS` を `s_wait_storecnt 0` で完了してから CTA 内で同期し、スレッド 0 が連番を公開する。受信側は他の 3 ランクすべてについて 32 ビットの連番の一致を確認し、CTA 内の同期後に受信データを読む。フラグとデータの読み取りは `scope:SCOPE_SYS` と `s_wait_loadcnt 0` を使い、MALL 全体はフラッシュしない。連番は符号なしの加算で折り返す。中断時は `tp_ar_aborted` を通じて全 CTA がグリッド同期後に終了し、通信領域は再初期化するまで再利用しない。
  - TP=4 の 1 行 Decode は GDN の QKV を 4 分割、Z を 8 分割、QSA を 4 分割、幅 128 の MoE の第 1 射影を 8 分割して K 方向の部分和を求める。AllReduce はランク 0 から 3 の順に BF16 値を FP32 で加算し、残差への注入後に BF16 に丸める。制御ベクトルが有効な層では MoE の残差更新後、次の正規化の前に射影を適用する。複数行で制御ベクトルを使う場合は標準経路に戻る。
  - DFlash2 用 `target_hidden_taps` 指定時もフォールバックせず、`M=1` Decode Megakernel と `Verify` Megakernel の両カーネルが `MEAN_STREAMS` の 4-stream BF16 平均を `args.tap_outputs[tap_index]` へ書き出す。DFlash2 のチェーン検証では QSA の部分キーと件数を保存する。ツリーのキー再生と行数予算は [DFlash2 の適応制御](dflash2.md#投機の適応制御) を参照。
  - `BF16` / `Int8W32` 混在の HyperConnection を `hc_down + hc_up_mix` 融合で処理し、multi-token EXL3 事前量子化ダブルバッファ GEMM・MoE split-K・リクエスト単位 QSA run 解消（`run_count` / `qsa_batch_sel_blocks`）・spec history（GDN compact log / GDN・PLE conv history / QSA partial history、`ExecutionRole::Verify` のみ）を単一カーネル内に統合する。`SHELF_QWEN4_35B_VERIFY_MEGAKERNEL=0` / `SHELF_QWEN4_35B_BATCH_MEGAKERNEL=0` で個別に無効化できる。

- **MTP（1 層、`mtp_num_hidden_layers=1`）**:
  - 未指定時の `--mtp-drafts` は自動で `2` を選択する（`shelf-compute`・`shelf-server` ともに明示指定で上書き可能）。`defer_state_store=1u` + `gdn_history` conv 復元、device-side draft proposal 連鎖、単一・複数要求 `Verify Megakernel`（ROTG4 では最大 16 要求・64 行を 1 チャンクで検証）、および深さ単位バッチ draft（最大 16 要求 HIP Graph 対応） / Wavefront batch で動作する（[mtp.md](mtp.md)）。

## 10. Qwen3.8-Flash-Next の永続 Megakernel

### 実行条件

`src/shelf/models/qwen4/exp/megakernel_dispatch.hip` は、隠れ幅 2,560、48 層、4 ストリーム、512 エキスパート中 10 個を選ぶ構成で、重み、演算列、状態プール、履歴領域の形状を確認する。TP=2・4 では全ランクの合意と細粒度 P2P 通信が必要になる。TP=1 にも同じ層構成用の実装がある。

| 実行内容 | 対象の行数 M | 実装 |
|---|---:|---|
| 単一要求のデコード | 1 | `qwen4_flashnext/megakernel.hip` |
| 複数要求のデコード、投機検証 | TP=2 はデコード 2～3、検証 2～6。TP=1・4 は 2～16 | `qwen4_flashnext/verify_megakernel.hip` |

M はバッチ内の総トークン行数で、投機検証では要求ごとに先頭の確定行を含む。たとえば K=2 で 4 件を一度に検証すると 12 行、8 件なら 24 行になる。各構成の上限を超える場合は通常の検証経路を使い、条件が整えば HIP Graph を再生する。行数を合わせるためにドラフト数を制限することはない。事前充填、プレフィックス状態の保存、値の追跡、ツリー検証、GDN の厳密計算指定、非対応の KV 形式も通常経路を使う。[環境変数](../user/env_vars.md)で全体または処理別に無効化できる。

### 同期と状態の復元

- 128 ブロック × 256 スレッドを協調起動し、48 層と最終ミキサーを処理する。語彙射影以降は通常の演算列に戻る。作業領域は容量と 256 バイト境界を確認して `decode_attn_partials` を再利用し、不足する場合は専用領域を確保する。キャッシュした記述子や制御領域はグラフが参照するため、実行器の終了まで保持する。
- KV キャッシュは `ROTG4`・`BF16` に加えて `FP8_E4M3`（`<shelf/quantization/codec/e4m3_detail.h>` による対称ページスケーリング）にも対応する。
- TP=2・4 では通常の OneShot と行別の 32 ビット世代番号と 4 面の受信領域を共有する。各ランクは `SCOPE_SYS` のグローバル書込（`global_store_b128` / `global_store_b32` + `s_wait_storecnt 0`）で MALL フラッシュ（`global_wb`/`global_inv SCOPE_SYS`）を伴わずにペイロードと完了通知を書き込み、受信側は同じ世代の通知を取得してからランク順に加算する。単一行の MoE 合成は同一 GPU 内の完了をグリッド同期の 64 ビット世代で識別する。通信の中断や待機上限の超過は実行エラーとして扱う。
- QSA は同一要求の行を順番に処理して圧縮途中のキーと個数を保存し、行ごとの可視範囲で最大 512 ブロックと末尾の部分ブロックを参照する。ROTG4 のページをまたぐ場合はトークンごとに物理ページを引き直す。TP=4 の ROTG4 では 2 クエリヘッドで KV を共有する。
- GDN の先行書き込みと、棄却時に復元する PLE・QSA の履歴は [MTP の確定手順](mtp.md#partial-reject) に従う。

512 エキスパートのルーティングでは、16 行以下のとき `moe_decode_plan_512_kernel` がルーター、スキャン、分配を 1 回の起動で実行する。

## 11. Qwen3.8-Flash-Next の GPU-MCU 協調実行

`src/shelf/models/qwen4/exp/mcu_flashnext.hip` は、Qwen3.8-Flash-Next 永続 Megakernel を AQL GPU-MCU 協調ディスパッチへ統合する（`SHELF_MCU=1` または `SHELF_MCU_FLASHNEXT=1` で有効、`SHELF_MCU=0` / `SHELF_MCU_FLASHNEXT=0` で従来の HIP Graph / Megakernel 経路へ戻す）。

- **HSACO 構成（3 モジュール / 26 バリアント / 20 ノード常駐 FSM）**:
  - `gpu_mcu_qwen4_flashnext_decode.elf.hsaco`（9 バリアント: `BF16` / `ROTG4` / `FP8_E4M3` × `TP=1/2/4`）
  - `gpu_mcu_qwen4_flashnext_verify.elf.hsaco`（9 バリアント: `BF16` / `ROTG4` / `FP8_E4M3` × `TP=1/2/4`）
  - `gpu_mcu_qwen4_flashnext_aux.elf.hsaco`（8 バリアント: `lm_head_int8_w32`・`lm_head_exl3`・`tp_argmax_p2p`・`mtp_batch_rollback`・`mtp_batch_gdn_commit`・`mtp_batch_copy_hidden`・`ple_gather`・`ar_loop_step`）
- **共有 WGP 128-CTA 協調実行と SE バランス隔離フォールバック**:
  - MCU 専用 HSACO（`decode` 9 バリアント・`verify` 9 バリアント）は `amdgpu_waves_per_eu(12, 12)` と LDS ステージングにより全 18 バリアントとも `VGPR <= 120`（`12 waves/EU`、`5 blocks/WGP`）・`spill = 0`・`private = 0`・`waterfall = 0`（`gfx1201`/`gfx1200` 両対応、スタンドアロン `SHELF_MCU=0` 経路のカーネルは非変更）を満たし、共有 WGP モード（既定 `SHELF_MCU_SHARED_WGP=1`、`cap = 31*5 + 3 = 158 >= 128`）で全 32 WGP / 64 CU を使う `active_grid = 128` CTA 協調起動を行う。これにより `SHELF_MCU=0`（128 CTA）と同一の split-K 分割および還元順序を保つ。
  - `SHELF_MCU_SHARED_WGP=0` による専有 1 WGP 隔離モード時は、SE0 が 7 ワーカー WGP となるため `gpu_mcu_query_hsaco_kernel_resource` で全 18 協調バリアントの最小 `max_blocks_per_wgp` を取得し、`min(session.active_grid(), 4 * 7 * min_blocks_per_wgp)` へ自動整合してデッドロックを防止する。
- **TP=2 行数カットオフの共通化**:
  - `TP=2` では `SHELF_MCU=0`/`1` 共通で Decode `M <= 3`・Verify `M <= 6` に Megakernel / GPU-MCU を適用し、それ以上の並列バッチ（`c >= 4` Decode 等）は TP Segment Graph 経路へ自動的に切り替える。
- **4 実行経路**:
  - Path 0（PC 0〜1）: バックボーン単体（非 Greedy・確率サンプリング等）
  - Path 1（PC 2〜6）: 単一ステップ連鎖（バックボーン → `lm_head_int8_w32`/`lm_head_exl3` → `tp_argmax_p2p`）
  - Path 2（PC 7〜14）: 自律マルチステップ AR バースト（GPU 内 `ple_gather` → バックボーン → 語彙射影 → `tp_argmax_p2p` → `ar_loop_step` → `MtpLoopBranch`、doorbell バッチ `8`）
  - Path 3（PC 15〜18）: 単一およびバッチ MTP 確定（`mtp_batch_rollback` → `mtp_batch_gdn_commit` → `mtp_batch_copy_hidden`）

検証コマンド:

```bash
./build/tests/test_qwen4_35b_config
./build/tests/test_qwen4_35b_megakernel
./build/tests/test_qwen4_flashnext_megakernel
./build/tests/test_gpu_mcu_qwen38fn_cpu
./build/tests/test_gpu_mcu_qwen38fn_p2p_gpu
```
