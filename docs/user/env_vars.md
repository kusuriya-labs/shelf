# 環境変数リファレンス

Shelf のビルド・実行・ベンチマーク・量子化ツール・テストで有効な環境変数（主に `SHELF_*`）の一覧である。各機能の詳細な使い方は [compute.md](compute.md)・[server.md](server.md)・[bench.md](bench.md)・[quantize.md](quantize.md) を参照する。

CLI オプションと環境変数の両方が用意されている項目（`--moe-*` / `--ple-*` / `--pcie-*` / `--lm-head-int8` / `--dflash2-prefill-rows` / `--tp-transport` 等）は、CLI 引数が指定された場合に CLI 側が優先される。

R9700 / RX 9070 XT / RX 9060 XT を[画面出力と兼用する場合](README.md#画面出力と兼用する場合)は、表示用の VRAM を残すため `--arena-gib` を固定する。GPU-MCU で描画がカクつく場合は個別指定を解除して `SHELF_MCU=0` にする。RX 9060 XT（実験対応、実機未検証）の 16 WGP では、環境変数で有効にしても常駐型 GPU-MCU は起動しない。

## 1. ビルド・ROCm 関連

| 変数名 | 既定値 | 対象範囲 | 用途 |
| --- | --- | --- | --- |
| `ROCM_PATH` | 未設定 | build | `rocm-sdk` CLI が無い環境で ROCm root を指定する（`-DSHELF_ROCM_ROOT` の代替） |
| `ROCR_VISIBLE_DEVICES` | 未設定 | runtime / quantize | 使用する GPU を UUID または index で絞り込む |
| `HIP_VISIBLE_DEVICES` | 未設定 | runtime / quantize | HIP 側に見える GPU index を指定する |
| `HSA_USERPTR_FOR_PAGED_MEM` | 標準構成では `0` | compute (`--serve-stdio`) / server | ROCr が paged host allocation に USERPTR を使うかを指定する。`1` で有効 |
| `HSA_USE_SVM` | 標準構成では `0` | compute (`--serve-stdio`) / server | ROCr が KFD の SVM API を使うかを指定する。`0` ではホストメモリの一時登録に従来の登録・解除経路を使う |

CMake オプション（`SHELF_ROCM_ROOT` / `SHELF_LIBCXX_LLVM_ROOT` / `SHELF_LOAD_LIBSTDCXX_FIRST` / `SHELF_HIP_GRAPH` / `SHELF_ENABLE_KV_TIER` / `SHELF_KV_TIER_DIR` 等）は [build.md](build.md) を参照する。

`HSA_USERPTR_FOR_PAGED_MEM`、`HSA_USE_SVM`、`HSA_SVM_FOR_PAGED_MEM` のいずれかを
起動環境で設定すると、compute はこの 3 変数を起動時のまま ROCr に渡す。標準構成では、ホストに常駐する
embedding、prefix checkpoint（既定の `--prefix-cache-checkpoints auto` では利用可能ホスト RAM の 12.5% を目安に、最大 16 GiB で自動決定）、offload 用バッファもドライバの GTT 容量を消費する。
各 GPU の `/sys/class/drm/card*/device/mem_info_gtt_total` と `mem_info_gtt_used`
で容量と使用量を確認できる。複数 GPU では、ホストメモリを計上するカードが計算用 GPU と
異なる場合がある。ホストへの大規模な offload で GTT が不足する場合は、
`HSA_USERPTR_FOR_PAGED_MEM=1` で従来の割り当て方式を選べる。この場合、
ホストページの移動中に生成が一時停止することがある。

## Mistral 5

`shelf-compute mistral5` と同コマンドの `serve` で使う。起動時に設定する。

| 変数名 | 既定値 | 用途 |
| --- | --- | --- |
| `SHELF_MISTRAL5_PREFIX_CACHE_MIB` | `8192` | `serve` のプレフィックスキャッシュに使うホストメモリの上限（MiB、正の整数）。1 件分に足りないときは保存しない |
| `SHELF_MISTRAL5_MAX_BATCH_ROWS` | `1024` | 入力を分割する行数の上限。`--max-batch-rows` の指定を優先する |
| `SHELF_MISTRAL5_MK` | `1` | `--mk auto` のとき、`0`、`off`、`false` でデコードの融合を無効にする |
| `SHELF_MISTRAL5_SPLITK_MQA` | `1` | `0` で少数行の MQA のキー分割を止める |
| `SHELF_MISTRAL5_MULTICTA_TOPK` | `1` | `0` で DSA の候補選択を 1 行 1 CTA にする |
| `SHELF_MISTRAL5_DCP_TOPK_PACKED` | `1` | `0` で DCP の候補転送を常に 32 ビットの位置と FP32 スコアにする。パック時の FP16 丸めで、近いスコアの順位が変わる場合がある |
| `SHELF_MISTRAL5_PROFILE` | `0` | `1` でランク 0 のグラフ捕捉外の処理時間を標準エラーに出力する。内訳の調査には `SHELF_MISTRAL5_GRAPH=off` を併用する |

## 2. 実行・メモリ・通信（compute / server / bench / runtime）

| 変数名 | 既定値 | 対象範囲 | 用途 |
| --- | --- | --- | --- |
| `SHELF_ARENA_VMM` | `0` | runtime | `1` で GPU arena に VMM 割り当て経路を使用する |
| `SHELF_INKLING2_EXPERTS` | `fast` | Inkling `compute` / `bench` | `fast` は RDNA4 の native 展開、`reference` はソフトウェア展開による比較用経路 |
| `SHELF_INKLING2_GRAPH` | `1` | Inkling `compute` / `bench` | `1` は 1 トークン decode を HIP Graph で再生する。`0` は同じカーネルを eager で発行する（ビット一致の検証用）。`SHELF_INKLING2_EXPERTS=reference` では decode 融合経路を使わない |
| `SHELF_INKLING2_EXL3_EXPERTS` | `rotated` | Inkling `compute` / `bench` | EXL3-INT8 複数行（32 行以上）の routed expert 経路を `plain`（素の grouped）/ `fused`（2 グループ融合）/ `rotated`（活性を 1 回だけ回転）から選ぶ |
| `SHELF_INKLING2_EXL3_SPLITS` | `3,4,2,3` | Inkling `compute` / `bench` | EXL3-INT8 1 トークン decode の K 分割数を `qkv,o,w13,w2`（各 1〜4）で上書きする |
| `SHELF_INKLING2_GROUPED_MIN` | `16` | Inkling `compute` / `bench` | grouped expert 経路を適用する最小行数（2〜2048） |
| `SHELF_INKLING2_FEATURES` | 未設定 | Inkling `compute` / `bench` | `1` は DSpark 用 4 タップ特徴量をホストへ蓄積、`device` は最新チャンクをデバイスへ保持する |
| `SHELF_INKLING2_SPEC` | `0` | Inkling `bench` (`tg --mode greedy`) | `1` で同梱 DSpark ドラフタによる 8 行 verify 投機デコードを実行する（`SHELF_INKLING2_FEATURES=device` 必須・BF16 語彙射影ターゲットのみ対応） |
| `SHELF_INKLING2_TRACE_FILE` | 未設定 | Inkling `bench` (`tg --mode greedy`) | `SHELF_INKLING2_FEATURES=1` 時に特徴量軌跡（`PSFEAT01`）を書き出すファイルパス |
| `SHELF_KV_VRAM_TOKENS` | `0` | compute / server / bench / runtime | `--kv-vram-tokens` 未指定時の RotG4 VRAM 常駐 KV トークン上限（0 で Full-VRAM、正値で超過分を Pinned Mapped Host RAM へ無損失退避。1-GPU・TP 対応） |
| `SHELF_KV_SINK_TOKENS` | `512` | compute / server / bench / runtime | `--kv-vram-sink-tokens` 未指定時にアクティブな退避から保護する先頭トークン数。保護範囲は VRAM ページ数の 4 分の 1 が上限 |
| `SHELF_KV_L2_CACHE_MB` | `auto` | compute / server / bench / runtime | `--kv-l2-cache-mb` 未指定時の遠方 VRAM 8-way LRU キャッシュ上限（`auto` \| `0` \| `N` MiB） |
| `SHELF_KV_HOST_ALLOW_OVERCOMMIT` | `0` | compute / server / bench / runtime | `1` で RotG4 L2 ホスト KV 確保時のホスト RAM 余裕チェック（`/proc/meminfo` `MemAvailable` 基準・`max(4 GiB, 10%)` 余裕確保）を明示的に無効化する。値が `1` 以外なら保護を維持し、空き容量を取得できない場合は確保を拒否する |
| `SHELF_QSA_TWO_STAGE` | `auto` | Qwen4 compute / server / bench / runtime | 2 段階層 Coarse-to-Fine QSA Indexer の制御（既定 `auto` は `147,456` ブロック以上（576 Ki トークン以上）で自動有効、`1` で 8,192 ブロック以上から強制有効、`0` で 1 段階走査へ固定） |
| `SHELF_QSA_TWO_STAGE_MIN_BLOCKS` | 自動設定 | Qwen4 runtime | 2 段階走査の開始しきい値を 512 以上の細ブロック数で指定する |
| `SHELF_QSA_COARSE_TOPM` | `256` | Qwen4 compute / server / bench / runtime | 2 段階層 QSA の第 1 段階（64 トークン粗スーパーブロック）で選択する上位件数 |
| `SHELF_QSA_COARSE_LAMBDA_ROPE` | `0.5` | Qwen4 compute / server / bench / runtime | 2 段階層 QSA の RoPE 次元に対する粗スコア係数 $\lambda_{\text{rope}}$ |
| `SHELF_QSA_COARSE_LAMBDA_NOPE` | `1.0` | Qwen4 compute / server / bench / runtime | 2 段階層 QSA の NoPE 次元に対する粗スコア係数 $\lambda_{\text{nope}}$ |
| `SHELF_HC_KEEP_FP16` | `0` | Qwen4・Qwen3.8-Flash-Next compute / server / bench | `1` で本体の HyperConnection に従来のロード形式と演算を使う。未量子化の行列は BF16 のまま保持し、事前量子化済みの行列は BF16 活性化で計算する |
| `SHELF_QSA_INDEX_DTYPE` | `int8` | Qwen4・Qwen3.8-Flash-Next compute / server / bench / runtime | QSA Indexer Key の格納形式を選ぶ。既定（未設定・`int8`）はブロック単位 FP16 スケール付き対称 INT8、`bf16` は非量子化 BF16（比較・切り分け用）。`int8`・`bf16` 以外の値は起動エラーになる |
| `SHELF_LM_HEAD_INT8` | `1` | compute / bench / runtime | `1` で BF16 の `lm_head` をロード時に INT8 W32 へ量子化する（`--lm-head-int8` と同等） |
| `SHELF_TP_TRANSPORT` | `auto` | compute / server / bench | TP 通信方式（`--tp-transport` と同等）。`host` は全方向でホスト転送、`auto` と `p2p` は検査を通った方向で peer 転送を使う |
| `SHELF_TP_ARGMAX` | `1` | compute / server / bench | `1`（既定）で、全出力が制約なしの greedy サンプリングであり、最終語彙投影を TP 軸で語彙分割した場合に、各行の最大値とトークン ID を交換する（`0` で無効化） |
| `SHELF_TP_CONTINUOUS_GRAPH` | `1` | compute / server / bench | `1`（既定）で、全方向 peer 書き込みが有効な 2 / 4 GPU 構成において、全層とデバイス間同期バリア・末尾 `tp_argmax` を単一の連続 HIP Graph としてキャプチャ・再生する（`0` で従来の分割グラフ経路へ戻す） |
| `SHELF_TP_P2P_PROBE` | `1` | runtime | 起動時に方向ごとの peer 書き込みを検証する。`0` ではドライバーのアクセス可否を使う |
| `SHELF_TP_FUSE` | `1` | runtime | `0` で HIP peer TP transport の融合を無効にする |
| `SHELF_TP_FUSE_RMSNORM` | `1` | runtime | `0` で TP combine 後の `HYPER_APPLY` と後続 `RMS_NORM` の単一カーネル融合を無効にする |
| `SHELF_TP_PEER_WRITE` | `1` | runtime | `0` で 2 GPU 構成における出力プロデューサ（`exl3_mul24_prefill_8a8_rb32_gemmd` / `moe_combine_vec8_kernel`）から相手ランクの受信領域への直接 P2P 書き込みを無効化し、従来のコピー経由へ戻す |
| `SHELF_MCU_TP_P2P` | `0` | runtime | `1` で TP=2 の BF16 ワンショット AllReduce（1〜4 行、幅 2,048 以下）に GPU-MCU の融合カーネルを使う。Qwen4-35B では条件を満たす行数でメガカーネルを外すため、デコードが遅くなる場合がある。[適用条件](../developer/multi-gpu.md) |
| `SHELF_TP_ONESHOT` | `1` | runtime | `0` で全方向 P2P が有効な 2・4 GPU の 64 行以下の BF16 ワンショット AllReduce とその入力融合を無効にする |
| `SHELF_TP_HIER` | `1` | runtime | `0` で 4 GPU のイベント経路で、全方向 P2P を利用する階層通信を無効にする |
| `SHELF_TP_HIER_MIN_BYTES` | `262144` | runtime | 4 GPU の階層通信を選ぶ最小入力サイズ。各 rank の行数 × 行ストライド × 2 バイトで判定する |
| `SHELF_TP_PREFILL_TI8` | `1` | runtime | 65 行以上の事前充填で 4 GPU の 2-Shot AllReduce を使う。`1` はスイッチ間の部分和を非可逆圧縮し、`fp32` は非圧縮で交換する。どちらも加算順序の違いで生成結果が変わり得る。2 GPU では両設定とも非圧縮。`0` で従来の通信経路に戻す。[適用条件](../developer/multi-gpu.md) |
| `SHELF_TP_PREFILL_SP` | `1` | runtime | 2 GPU 全方向 P2P の事前充填で、トークン独立の非 GEMM 領域（Hyper-Connection 混合・RMSNorm 等）を ReduceScatter + AllGather による Sequence Parallelism で 2 分割する。`0` で従来の複製経路に戻す。[適用条件](../developer/multi-gpu.md) |
| `SHELF_TP_PREFILL_SP_MIN_ROWS` | `1024` | runtime | `SHELF_TP_PREFILL_SP=1` を適用する最小トークン行数（下限 `65`）。未満のバッチ、Decode・投機検証を含むバッチは既存の TP 経路を維持する |
| `SHELF_TP_SIGNAL_BARRIER` | 未設定 | compute / server / bench / tests | `1` で StreamSignal を強制、`0` で Event に固定する |
| `SHELF_TP_DEBUG` | 未設定 | runtime | `1` で TP workspace の reserve / 拡張ログを stderr に出す |
| `SHELF_PCIE_FRAC` | `0.25` | compute / server / bench | ランタイムが使用してよい PCIe 帯域の割合（`--pcie-frac` と同等） |
| `SHELF_PCIE_GBPS` | `25` | compute / server / bench | 想定する PCIe 帯域 GB/s（`--pcie-gbps` と同等） |
| `SHELF_NO_WORKSPACE_REUSE` | `0` | runtime | `1` で executor の workspace 再利用を無効にする（メモリ調査用） |
| `SHELF_CVEC_GGUF` | 未設定 | runtime | Qwen4（`qwen4_moe`）の各層の FFN 後に残差ストリームを補正する GGUF ファイル。層番号は 0 始まりで、`direction.<L>` に同じ長さの 1 次元ベクトルを指定する。F32・F16・BF16 は混在可能。不正な層名、未対応の型、次元の不一致があればファイル全体を無効にする。重複時は警告し、最後の有効なベクトルを使う。 |
| `SHELF_CVEC_LAYERS` | 全対象層 | runtime | 対象層の範囲（両端を含む `12:29` または `12-29`、単一層は `18`）。モデルの範囲外の層は警告して除外する。実行対象に該当する層がなければ GPU に転送しない。 |
| `SHELF_CVEC_SCALE` | `1.0` | runtime | 元のベクトルを `v`、単位ベクトルを `u = v / ‖v‖` とすると、実効倍率は `s = SHELF_CVEC_SCALE × ‖v‖`。各層で `h ← h − s (h・u) u` を適用する。`s = 1` で直交射影、`0` で無効。例えば `v = [3, 4]` の場合、既定の倍率は 5 で、`0.2` を指定すると直交射影になる。 |

## 3. EXL3-INT8（mul24）経路制御

| 変数名 | 既定値 | 対象範囲 | 用途 |
| --- | --- | --- | --- |
| `SHELF_EXL3_PREFILL_MODE` | `rb32`（未設定時） | runtime | EXL3-INT8（mul24）の prefill GEMM 経路を選ぶ。既定はオンデマンド展開・出力回転融合の `8a8_rb32_gemmd`（均一の 4・5・6 ビット対応）。均一の 5・6 ビット重みだけを旧行単位スケール経路へ戻す場合は `rb32_4bpw` を指定する。`super64_gemmd` は旧 `super64` GEMM、`legacy` は旧 `rowprepare` + `recon` + `super64` + `flagged` 経路へ切り替える |
| `SHELF_EXL3_MUL24_FUSED_SMALL_BATCH` | `0` | runtime | `1` で32行以下（`rows <= 32`）の対応形状を単一カーネルで処理する。split-K と加算順が異なるため、形状別の比較計測に使う |
| `SHELF_EXL3_INT8_DENSE` | `256` | runtime | EXL3-INT8（mul24）で dense prefill 経路を使う最小行数。`0` で無効化し全行を融合 decode 経路で実行する |
| `SHELF_EXL3_INT8_FLAG` | `0.5` | runtime | `legacy` dense prefill 経路で行再量子化を避けて group scale 融合経路へ退避する massive activation 行のエネルギー比しきい値 |
| `SHELF_EXL3_ROW_FUSE` | `1` | runtime | `legacy` dense prefill 経路で `rotate_quantize` と `rowprepare` を融合する（`0` または `SHELF_DISABLE_EXL3_ROW_FUSE` で分離） |
| `SHELF_EXL3_INT8_ROTATE_F4` | 未設定 | runtime | EXL3-INT8 出力回転の f4 / 列分割経路の上書き制御（設定時は汎用 projection group 統合も無効化される） |
| `SHELF_EXL3_GROUPED_FUSE` | 自動（inline `2`、prefill `2/4/6/8`） | runtime | grouped EXL3（MoE）の融合グループ数（1 グループ 16 行）。事前回転では `1 / 2 / 4 / 6 / 8`、n-tile が 2 のときは最大 4。inline 経路は最大 2 |
| `SHELF_EXL3_GROUPED_NTILES` | `0`（自動） | runtime | grouped EXL3（MoE）の n-tile 数を `1` または `2` に固定する。出力幅は `128 × n-tile 数` の倍数が必要 |
| `SHELF_MOE_SHARED_OVERLAP` | `0` | runtime | `1` を設定すると MoE prefill 融合経路で補助ストリームによる共有エキスパート並列実行を有効化する（既定は主ストリーム直列実行。`SHELF_DISABLE_MOE_SHARED_OVERLAP` が優先して無効化する） |
| `SHELF_DISABLE_MOE_PREFILL_GU_FUSE` | `0` | runtime | `1` で grouped EXL3 の gate と up の同時投影を無効化する。既定では 4 または 6 グループの処理で、入力と出力の作業領域を分離できる場合に融合する |
| `SHELF_MOE_TOKEN_ACTIVATE` | `0` | runtime | `1` で grouped EXL3 の入力回転をトークン単位に切り替える。CPU エキスパートや可変ブロック配置を使う場合は対象外 |
| `SHELF_MOE_DOWN_COMBINE_FUSE` | `1` | runtime | `0` で MoE prefill における `down_proj` エピローグの決定論的トークン順パック結合および 2 GPU の `PairIntra` と 4 GPU の 2-Shot `ti8` AllReduce への `moe_combine` 融合を無効化する |
| `SHELF_DISABLE_MOE_SHARED_OVERLAP` | 未設定 | runtime | `0` 以外の空でない値を設定すると `SHELF_MOE_SHARED_OVERLAP` の指定より優先して共有エキスパート並列実行を無効化する（後方互換） |
| `SHELF_MOE_PERSISTENT` | `1` | runtime | `0` で MoE の単一行 decode 用 Persistent-M1 経路を無効にする |
| `SHELF_MOE_B1_OPT` | `1` | runtime | `0` で MoE の B=1 最適化経路を無効にする |

## 4. HIP Graph・GDN・RotG4 KV・PLaMo 3 制御

| 変数名 | 既定値 | 対象範囲 | 用途 |
| --- | --- | --- | --- |
| `SHELF_GRAPH_VERIFY` | `1` | runtime | `0` で DFlash2 / MTP の verify HIP graph 実行を無効にする |
| `SHELF_TP_HIP_GRAPH_VERIFY` | 未設定（`M <= 64` で有効） | runtime | マルチ GPU の `ExecutionRole::Verify` に対する TP HIP Graph を制御する。未設定は `actual_rows <= 64` で有効、`1` で行数上限なし、`0` で無効 |
| `SHELF_MCU` | `auto` | compute 単発 / server / runtime | GPU-MCU の統一ポリシーを指定する（`auto` / `1`・`on`・`true` / `0`・`off`・`false`）。既定の `auto` では、対象 GPU が `gfx1201` かつ Linux DRM（`/sys/class/drm/card*/device` の PCI BDF 厳密照合、`*-Writeback-*` コネクタ除外）で非 Writeback コネクタが 1 件以上あり、全件の `enabled` が `"disabled"`（ヘッドレス）と確認できた場合のみ GPU-MCU を既定有効化（`SHELF_MCU_MTP=2`・`SHELF_MCU_BATCH_DECODE=1`・`SHELF_MCU_BATCH_MTP=1`・`SHELF_MCU_SHARED_WGP=1` 相当）する。画面出力ありまたは判定不能（`/sys/class/drm` 不在・照合不可・非 Writeback コネクタ 0 件等）の場合は安全側で無効化し、起動時に stderr へ 1 回案内を出力する。`gfx1200` や非 RDNA4 では `auto` で無効。`1` は画面出力あり GPU でも opt-in 有効化（デスクトップ応答低下の警告を 1 回出力、16 WGP ガードは維持）。`0` または不正値は安全側で全項目無効。個別の `SHELF_MCU_*` が明示指定されている場合はその項目のみ個別指定が優先される |
| `SHELF_MCU_SHARED_WGP` | `SHELF_MCU` に追従（ヘッドレス `gfx1201` で `1`） | runtime | `1`（`on`/`true`）で Qwen4-35B-A3B の単一 GPU の GPU-MCU バッチデコードまたは MTP で制御用 WGP をワーカーと共有する。`0`（`off`/`false`）で明示無効。共有できない場合は 1 WGP を隔離し、隔離時にも常駐容量が不足すれば起動を拒否する。この指定だけでは GPU-MCU は有効にならない |
| `SHELF_MCU_BATCH_DECODE_MIN_ROWS` | `2` | runtime | バッチデコードが有効なとき、`1` を指定すると単一リクエストも対象にする |
| `SHELF_MCU_BATCH_BURST` | `16` | runtime | GPU 内で連続して生成する最大トークン数（1～32）。`1` で毎歩ホストに戻る。キャンセルや新規要求はホストに戻った時点で処理する |
| `SHELF_MCU_BATCH_DECODE` | `SHELF_MCU` に追従（ヘッドレス `gfx1201` で `1`） | runtime | `1`（`on`/`true`）で Qwen4-35B-A3B の単一 GPU または TP=2 で、純粋なデコード 2～16 リクエスト（`SHELF_MCU_BATCH_DECODE_MIN_ROWS=1` で 1～16）に GPU-MCU を使う。`0`（`off`/`false`）で明示無効。RotG4・BF16・FP8 KV に対応。TP=2 の FP8 KV では通常経路と生成 ID が異なる場合があるため、AR で GPU-MCU を使うにはこの変数を明示的に有効にする。`SHELF_MCU_MTP` と同時指定した場合は AR デコード時にバッチデコード、単一 MTP 実行時に MTP 経路へ自動で切り替える。標準の HIP Graph より遅くなる場合がある。[適用条件](../developer/gpu_mcu_formal_verification.md#qwen4-35b-a3b-のバッチデコード) |
| `SHELF_MCU_MTP` | `SHELF_MCU` に追従（ヘッドレス `gfx1201` で `2`） | compute 単発 / server (`c=1`) | Qwen4-35B-A3B の単一 GPU 向け GPU-MCU MTP モードを個別指定する。`0`（`off`/`false`）で明示無効、`1` は検証のみ、`2` は条件を満たす場合にドラフトと検証の反復も GPU で制御する。`shelf-server` では単一アクティブ要求（`c=1`）かつ Prefill 待機なしのときに発火し、`2` では温度付きサンプリング（`temperature>0` / `top_p` / `top_k` / `min_p`）・`presence_penalty`（思考中から解答への切替を含む）・DRY ペナルティにも対応する。`c>=2`・Prefill・非対応条件（文法制約・ロジットバイアス・言語混在ガード等）では自動で既存経路へ切り替える。[使用条件](compute.md#gpu-mcu-による-mtp-の実験) |
| `SHELF_MCU_SERVE_MTP_BURST` | `8` | server (`c=1`) | `shelf-server` で `SHELF_MCU_MTP=2` の自律ループがホストへ戻るまでの最大反復回数（1～256）。新規要求の受付・キャンセル・ストリーム返却の応答性を保つための上限 |
| `SHELF_MCU_BATCH_MTP` | `SHELF_MCU` に追従（ヘッドレス `gfx1201` で `1`） | runtime | `1`（`on`/`true`）で Qwen4-35B-A3B のバッチ MTP を有効にする。TP=2 は下記の同時要求数の上限に従う。以下は単一 GPU の条件。`0`（`off`/`false`）で明示無効。1～16 リクエスト、同じドラフト数が対象で、貪欲生成に加えて全要求が `temperature > 0` かつ同一の `1 <= top_k <= 64` を使う確率的同質バッチ（`presence_penalty` を含む）にも対応する。混在バッチや `top_k == 0` / `top_k > 64` は通常処理へ戻る。サーバーで `SHELF_MCU_MTP` も有効な場合、1 件は単一要求用の経路を優先し、2 件以上でバッチ MTP を試す。AR には `SHELF_MCU_BATCH_DECODE` が適用される。通常の MTP と生成結果や速度が異なることがある。[適用条件](../developer/gpu_mcu_formal_verification.md#qwen4-35b-a3b-のバッチ-mtp) |
| `SHELF_MCU_BATCH_MTP_TP2_MAX_SLOTS` | `4` | runtime | Qwen4-35B-A3B の TP=2 で GPU-MCU バッチ MTP を試す同時要求数の上限（1～16）。両ランクが均等に語彙を分割できる貪欲生成が対象。上限超過時や確率的サンプリングでは通常の MTP を使う。検証行数の上限も適用される |
| `SHELF_MCU_BATCH_MTP_BURST` | `8` | runtime | バッチ MTP 有効時に GPU 内で連続実行するラウンド数の上限（1～16）。この指定単独ではバッチ MTP の有効／無効は切り替わらない。`1` で毎ラウンドホストに戻る。他の処理や Prefill、予熱の待ちがあれば 1 ラウンドへ短縮する。キャンセルと新規要求はホストへ戻った時点で処理する |
| `SHELF_MCU_BATCH_MTP_NGRAM` | 未設定（`SHELF_MCU_MTP_NGRAM` または `--ngram` に連動） | runtime | バッチ MTP 内のスロット別 GPU 内 Shadow N-gram を制御する。未設定時はオンライン N-gram 有効かつ `c<=4` で自動有効化し（`c>=5` は既定無効）、2～4 件で全スロット同時の長尺一致時のみホスト側多ドラフトコピーへ譲る。`0` で明示無効、`1` でオンライン N-gram の履歴がある最大 16 件を GPU 側で照合する（履歴自体は有効化しない） |
| `SHELF_MCU_MTP_NGRAM` | 未設定（`--ngram` に連動） | compute 単発 / server (`c=1`・batch) | GPU-MCU MTP の GPU 内 Shadow N-gram 予測を制御する。未設定時はオンライン N-gram 有効状態に従い、長尺完全一致コピーではホスト側多ドラフト N-gram へ自動切替する。`0` で明示無効、`1` で GPU 内 Shadow N-gram を強制有効 |
| `SHELF_MCU_MTP_NGRAM_MAX_DRAFTS` | 未設定（基本 K） | Qwen4-35B-A3B の単一 GPU、`c=1` 自律 MTP | Greedy で Shadow N-gram が使える場合に、コピー候補を基本 K より長くするための上限（整数 `2..15`）。未設定・範囲外・不正値では Shadow による拡幅を行わない。長い反復やコード編集で試すには `SHELF_MCU_MTP_NGRAM=1 SHELF_MCU_MTP_NGRAM_MAX_DRAFTS=15` を指定する。検証幅が変わると Greedy でも出力が変わることがある。履歴容量と残り長が優先され、Elastic-K を別途有効にした場合はその拡幅も許可する |
| `SHELF_MCU_DRY_MULTIPLIER` | `0` | compute 単発 / server (`c=1`) | GPU-MCU MTP で反復に課すペナルティの倍率。正の有限値で有効 |
| `SHELF_MCU_DRY_BASE` | `1.75` | compute 単発 / server (`c=1`) | DRY の底。1 以上の有限値 |
| `SHELF_MCU_DRY_ALLOWED_LENGTH` | `2` | compute 単発 / server (`c=1`) | 候補を含めてペナルティを課し始める一致長。2〜64 |
| `SHELF_MCU_DRY_LAST_N` | `0` | compute 単発 / server (`c=1`) | DRY に使う直近の生成履歴。1〜4096、0 はリング全体 |
| `SHELF_MCU_JSON_DFA_TOKENIZER` | 未設定 | compute 単発 | [平坦な JSON オブジェクトの生成](compute.md#gpu-mcu-による-mtp-の実験)に使うモデルの tokenizer.json |
| `SHELF_MCU_SAMPLING_CHECK` | `0` | compute 単発 | `1` で制約付き検証の確定行を同じ全語彙ロジットから CPU で再採点する。検証用に GPU メモリを 256 MiB 追加し、結果不一致で停止する |
| `SHELF_MCU_SAMPLING_DUMP_PLAN` | 未設定 | compute 単発 | 制約付き検証時に [Lean 検証用の計画](../developer/gpu_mcu_formal_verification.md)を上書きするファイル名 |
| `SHELF_MCU_MTP_DYN_K`（別名 `SHELF_MTP_DYN_K`） | 自動（`c=1` 自動時 `1` / `--mtp-drafts` 明示時 `0`） | compute 単発 / server (`c=1`) | `SHELF_MCU_MTP=2` の自律ループ（`K=2..4`）で、ドラフト候補の得点差に応じて検証を早める。1 層 Qwen4 の `--mtp-drafts` 未指定時は単一要求（`c=1`）で既定有効（`K=4` + Dyn-K、同時実行 `c>=2` は固定 `K=2` へ自動バイパス）。`0` で無効化し固定 `K=2` に戻せる。検証行数が変わるため、同じシードでも固定長とは生成結果が異なる場合がある |
| `SHELF_MCU_MTP_TH1` / `SHELF_MCU_MTP_TH3` | `1.0` / `3.0` | compute 単発 / server (`c=1`) | Dyn-K で最初のドラフトと 2 個目以降に使うしきい値。上位 2 候補のロジット差がしきい値未満なら検証に進む。各しきい値を 0 以下にすると、その段階での打ち切りを無効にする |
| `SHELF_MCU_DRAFT_HOT` | `16` | compute 単発 | 自律ループのドラフトで再評価する語彙ブロック数の上限。4〜64 を受け付ける |
| `SHELF_MCU_MOE_DYNAMIC` | `0` | runtime | `1` で対応する EXL3 MoE のカーネル起動を GPU に委ねる。通常のメガカーネルが先に選択された場合は使われない |
| `SHELF_MTP_FUSED_VERIFY` | `auto` | compute / server / runtime | 既定は融合検証（K+1 行）。`0` で直列検証に切り替える。Qwen4Exp でエキスパートをホストに退避した場合は、`1` を指定しても要求ごとに 1 行ずつ検証する |
| `SHELF_MTP_WAVEFRONT` | `0` | compute / server / runtime | `1` で qwen4exp MTP の最大 4 request Wavefront verify batch を有効にする |
| `SHELF_MTP_MULTI_RANK_ASYNC` | `1` | compute / server | 分割した MTP ドラフターを各 GPU で非同期に進める。`0` で同期経路を使用する |
| `SHELF_MTP_DRAFT0_GRAPH` | `1` | serve / runtime | `0` で 5 要求以上の共有 MTP バッチ Depth 0（複数行）における HIP Graph キャプチャ・再生を無効化する |
| `SHELF_SPEC_SAMPLING_COUPLING` | `auto` | compute / server / bench | 提案と検証でサンプリング用の乱数を共有する。既定の `auto` では、単一 GPU・非分割出力層の MTP-2 並列検証、および Qwen4-35B-A3B の GPU-MCU 経路（`c=1` 自律ループ MTP と `c=2..16` バッチ MTP）において、バッチ内の全出力要求が正の温度と同一の `top_k`（1〜64）を使う同質バッチだけに適用する。Greedy・`top_k=0`・`top_k>64`・混在バッチ（Greedy や異種 `top_k` の混在）、事前計算した提案、通常の自己回帰生成、DFlash2、Hy4-Flash は既定では対象外。`0` で完全に無効化し（GPU-MCU の確率バッチでは提案だけを貪欲生成に戻し、検証時の確率的な選択は維持する）、`1` で DFlash2 や Hy4-Flash などにも適用する。詳細は[設定と適用条件](../developer/sampling.md#投機サンプリングカップリングshelf_spec_sampling_coupling)を参照 |
| `SHELF_SERVE_WARMUP` | `1` | compute (`--serve-stdio`) / server | `0` で単一 GPU の MTP ドラフターが READY 通知前に行う事前充填を省略する。系列長、KV の空き、ドラフト窓が足りない場合や、状態の退避に 256 MiB を超えるホストメモリが必要な場合も省略する |
| `SHELF_HEAD_SCREEN` | `3bit` | compute / server / runtime | 単一 GPU の非分割、または TP=2 の GPU-MCU で各ランクが均等に 128 行単位で分割した EXL3-INT8 6-bit `lm_head` に対して、起動時に 3-bit テーブルを構築する。1〜64 行の語彙射影で上位ブロックを選び、元の 6-bit 重みで精査する。65 行以上はフル 6-bit を使う。未設定または `1` / `on` / `true` / `3bit` で有効。`0` / `off` / `false` でフル 6-bit 経路へ戻す（`shelf-bench quality` / `pp`・`--dump-logits` 等では自動でフル 6-bit へ切替） |
| `SHELF_HEAD_SCREEN_HOT` | `32`（TP=2 の GPU-MCU AR は `64`） | compute / server / runtime | `SHELF_HEAD_SCREEN` 有効時に元の重みで精査するブロック数（`0..128`）。1 ブロックは 128 語で、TP=2 ではランクごとに適用する。`0` は 3-bit 近似のみを使う |
| `SHELF_MTP_COARSE_HEAD` | `1` | compute / server / runtime | `0` で MTP ドラフト側の語彙空間 screen 経路のみを無効化する（`SHELF_HEAD_SCREEN=off` の場合は常に無効） |
| `SHELF_MTP_DRAFT_HEAD_SCREEN_MODE` | `bit3` | compute / server / bench | `bit2` を明示すると、非分割の MTP ドラフト専用に 2-bit の語彙表を構築する。その他の値は `bit3`。Target には適用しない。`SHELF_HEAD_SCREEN=off`、`SHELF_MTP_COARSE_HEAD=0`、厳密な logits が必要な場合は無効 |
| `SHELF_MTP_DRAFT_HEAD_SCREEN_HOT` | `16` | compute / server / bench | `bit2` 時の精査ブロック数の上限。十進整数を 8〜64 に制限し、不正な入力は 16 とする。既存のドラフト精査数と語彙ブロック数を超えない |
| `SHELF_MTP_COARSE_HEAD_KEEP` | 未設定 | compute / server / runtime | 設定時は MTP ドラフト側の 6-bit 精査ブロック数を `SHELF_HEAD_SCREEN_HOT` より優先して上書きする |
| `SHELF_MTP_KV_DTYPE` | 未設定 | compute / server / runtime | MTP ドラフター専用 KV キャッシュ形式を `bf16` / `fp8` / `rotg4` で上書きする（未設定・空文字・未対応値では target が `rotg4` のとき既定で `fp8`、それ以外は target と同一） |
| `SHELF_MOE_SERIAL_VERIFY` | `0` | compute | `1` で Qwen4-35B-A3B / Qwen4Exp の単発 greedy 生成時に、MTP とツリーを使わない DFlash2 の候補を 1 行ずつ検証する。既定では候補をまとめて検証する |
| `SHELF_PLAMO_HIP_GRAPH` | `1` | runtime | `0` で PLaMo 3 の c=1 decode HIP graph を無効にする |
| `SHELF_PLAMO3_MEGAKERNEL` | `1` | runtime | `0` で PLaMo 3 Translate 2B EXL3-INT8 の単一要求・単一トークン decode を標準経路に戻す。BF16 KV キャッシュのみ対応 |
| `SHELF_PLAMO3_MEGAKERNEL_DEBUG` | 未設定 | runtime | 設定すると PLaMo 3 persistent decode が適用されなかった理由を stderr へ出力する |
| `SHELF_QWEN4_35B_MEGAKERNEL` | `1` | runtime | `0` で Qwen4-35B-A3B（`qwen4_moe` / `qwen4_moe_text` / `qwen4_moe_vision`）の融合 megakernel 経路全体を無効化する（EXL3-INT8 + BF16 / ROTG4 KV 対応） |
| `SHELF_QWEN4_35B_VERIFY_MEGAKERNEL` | `1` | runtime | `0` で Qwen4-35B-A3B の `Verify` megakernel（`BF16` KV は `2 <= M <= 8`、`ROTG4` KV は `2 <= M <= 64`、TP=1 / TP=2 / TP=4 対応）を無効化する |
| `SHELF_QWEN4_35B_QSA_WMMA` | `1` | runtime | `0` で単一 GPU の Qwen4-35B-A3B Verify / BatchDecode Megakernel の RotG4 Attention を 64 分割のスカラー演算に切り替える。GPU-MCU と TP には適用しない。 |
| `SHELF_QWEN4_35B_BATCH_MEGAKERNEL` | `1` | runtime | `0` で Qwen4-35B-A3B のマルチリクエスト `BatchDecode` megakernel（`BF16` KV は `2 <= M <= 16`、`ROTG4` KV は `2 <= M <= 64`、TP=1 / TP=2 / TP=4 対応）を無効化する |
| `SHELF_HY4_TP_TRANSPORT` | `push` | runtime | Hy4-flash の TP 転送方式。`push`、`peer`、`host` から選択する |
| `SHELF_HY4_PROFILE_ENGRAM` | 未設定 | compute / runtime | `1` で Engram の常駐状況とページフォールト数を記録し、エキスパートの処理時間を計測する |
| `SHELF_HY4_CONT_GRAPH` | `1` | runtime | `0` で Hy4-flash マルチ GPU（`tp_size > 1`）の連続 HIP Graph 用デバイス同期領域確保を無効化する |
| `SHELF_HY4_EAGER_GPU_BARRIER` | `1` | runtime | `0` で Hy4-flash マルチ GPU（`tp_size > 1`、全方向 push P2P）の eager 集団通信用 GPU 同期バリアを無効化し、従来の event 同期経路へ戻す |
| `SHELF_HY4_DFLY_SINGLE_GPU` | `0` | compute / server / runtime | `1` を指定すると `TP>1` の Hy4-flash DFly2 でドラフト重みを rank 0 単一 GPU へ非分割配置し集団通信なしで実行する（既定 `0` は TP 分散 DFly2） |
| `SHELF_HY4_DFLY_HEAD_SCREEN` | 自動（`TP<=2` または単一 GPU DFly2 で `1`、`TP=4` で `0`） | compute / server / runtime | Hy4-flash DFly2 の 1 行の語彙射影にロード時構築の 3-bit `head_screen` を使用する（`1` で強制有効、`0` / `off` で無効。TP 分散では語彙分割を使う greedy が対象。Target と複数行は常に 6-bit） |
| `SHELF_HY4_DFLY_HEAD_SCREEN_HOT` | `32` | compute / server / runtime | `SHELF_HY4_DFLY_HEAD_SCREEN` 有効時に 6-bit 精査する総ブロック数（`0..128`、1 ブロック = 128 語、`0` は 3-bit 近似のみ） |
| `SHELF_HY4_DFLY_DRAFTS` | `4` | compute / server / bench (suite) / runtime | Hy4-flash DFly2 の 1 ラウンドあたりの候補数（適応モードでは初期値）。`--dfly-drafts` で候補数を指定するとそちらを優先する。環境変数を使う場合、未設定・空なら `4`、有効な値は `2`〜`5` の整数で、不正な値は起動エラーになる。 |
| `SHELF_HY4_DFLY_ADAPTIVE` | `0` | compute / server / bench (suite) / runtime | `1` で Hy4-flash DFly2 の候補数を受理状況と同時実行数に応じて調整する。`--dfly-adaptive` を指定すると環境変数にかかわらず有効。環境変数を使う場合、未設定・空は `0` と同じで、`0`・`1` 以外の指定は起動エラーになる。`shelf-bench suite` の DFly2 計測では各ケースの `dfly_adaptive` 設定を使う。 |
| `SHELF_HY4_DFLY_ADAPTIVE_AR_MIN` | `0` | compute / server / runtime | Hy4-flash `--dfly-adaptive` で即座に `K=0`（通常 AR decode）へ退避する最小同時実行数（`0..32`、既定 `0` は同時実行数別の受理率しきい値で自動判定） |
| `SHELF_HY4_BATCH_DFLY` | 未設定（有効） | compute / server / bench (suite) / runtime | Hy4-flash でドラフト重みを読み込み、複数スロットを確保した場合、値が `0` のときだけバッチ投機を無効にする。単一スロットの DFly2 は通常どおり動作する。server から compute には環境変数として引き継がれる。 |
| `SHELF_QWEN4_35B_MEGAKERNEL_DEBUG` | 未設定 | runtime | 設定すると Qwen4-35B-A3B megakernel が適用されなかった理由を stderr へ出力する |
| `SHELF_FLASHNEXT_MEGAKERNEL` | `1` | runtime | `0` で Qwen3.8-Flash-Next の永続 Megakernel をすべて無効化する。TP=1・2・4 の BF16 または ROTG4 KV が対象。プレフィックス保存時、値の追跡時、GDN の厳密計算時は通常経路を使う |
| `SHELF_FLASHNEXT_VERIFY_MEGAKERNEL` | `1` | runtime | `0` で投機検証の融合を無効化する。バッチ全体で先頭の確定行を含めて TP=2 では 2～6 行、TP=1・4 では 2～16 行が対象。上限を超える場合は通常の検証経路を使う |
| `SHELF_FLASHNEXT_BATCH_MEGAKERNEL` | `1` | runtime | `0` で通常デコードの融合を無効化する。対象は TP=2 では同時 2～3 件、TP=1・4 では同時 2～16 件。単一要求のデコードと投機検証には影響しない |
| `SHELF_FLASHNEXT_MK_PREFETCH` | `0` | runtime | `1` で TP=4 の通信待ち中に次の演算の重みを 1 回あたり最大 512 KiB まで L3 に先読みする |
| `SHELF_FLASHNEXT_MEGAKERNEL_DEBUG` | 未設定 | runtime | `1` で適用時の行数や要求数、適用しなかった理由を標準エラー出力に記録する |
| `SHELF_GDN_RECURRENCE_EXACT` | `0` | runtime | `0`（既定）で lossy、`1` で exact な GDN recurrence 経路を使う |
| `SHELF_GDN_PREFILL_CHUNKED` | `1` | runtime | `1`（既定）で lossy GDN prefill を並列 `prep` + 逐次 `scan` の chunked 経路で実行する。`0` で従来の v32 経路へ戻す |
| `SHELF_GDN_PREFILL_CHUNKED_MIN_ROWS` | `2` | runtime | chunked GDN prefill を適用する `max_request_rows` の下限 |
| `SHELF_GDN_V32` | `1` | runtime | `0` で GDN lossy v32 経路を無効にする |
| `SHELF_GDN_DECODE_VEC` | `1` | runtime | `0` で GDN decode ベクトル経路を無効にする |
| `SHELF_GDN_VERIFY_FP32` | `1` | runtime | `1`（既定）で非ツリー verify（32行以下）と exact compact commit に `decode_vec` 互換の純粋 FP32 経路を使う（`0` で WMMA 経路へ戻す） |
| `SHELF_GDN_COMMIT_SPEC_WRITE` | `1` | runtime | 4 ランクの Flash-Next のバッチ MTP で、対象ヘッドで確定が保証された先頭 1 行の再帰状態を検証中に書き込む。受理したドラフトはその後に順に適用する。`0` は確定した行を先頭から再生する |
| `SHELF_GDN_VERIFY_CHUNKED` | `1` | compute / server / runtime | `0` で DFlash2 verify の chunked GDN を無効にし、serial verify に戻す |
| `SHELF_GDN_VERIFY_CHUNKED_EXACT` | `0` | runtime | `1` で chunked GDN verify に exact 経路を使う |
| `SHELF_GDN_TREE_CHUNKED` | `1` | runtime | `0` で DFlash2 tree verify の chunked GDN を無効にする |
| `SHELF_GDN_CONV1D_TILE` | 自動 | runtime | GDN causal conv1d の行タイル幅。既定は 32、0 は分割なし、正値は最小 3 行 |
| `SHELF_PAGED_ATTENTION_SPLIT_REDUCE_QH` | 自動 | runtime | paged attention split-KV reduce の query head 処理経路を上書きする |
| `SHELF_GEMM2D_GROUP` | 自動 | runtime | FP8 `Prefill2D` GEMM のグループ幅を上書きする |
| `SHELF_PLAMO_EXL3_LINEAR` | `1` | runtime | `0` で PLaMo 3 の EXL3-INT8 専用線形・統合経路を無効にする |
| `SHELF_HUNYUAN_DENSE_MEGAKERNEL` | `1` | runtime | `0` で Hy-MT3 1.8B / 7B の EXL3-INT8 4 bit・1 行 decode 用 Megakernel / 層融合を無効にする |
| `SHELF_HUNYUAN_DENSE_PERSISTENT` | `1` | runtime | `0` で Hy-MT3 の全層永続協調 Megakernel を無効にし、層内 10 起動融合（BF16 KV）へフォールバックする |
| `SHELF_HUNYUAN_DENSE_QK_FUSION` | `1` | runtime | `0` で Hy-MT3 のバッチ Q/K RoPE + QK-Norm + KV-Append 融合カーネルを無効にする |
| `SHELF_HUNYUAN_DENSE_HIP_GRAPH` | `1` | runtime | `0` で Hy-MT3 の高並列（`c > 16`、最大 2048）HIP Graph キャプチャ拡張を無効にする |
| `SHELF_EXL3_RB32_MIN_ROWS` | `64` | runtime | Hy-MT3 の単一 GPU 用 EXL3 バッチ最適化を選ぶ最小行数。0 で追加経路を無効化。`SHELF_EXL3_INT8_DENSE` 指定時はそちらを優先する |
| `SHELF_PLAMO_EXL3_PREFILL` | `1` | runtime | PLaMo 3 EXL3-INT8 の prefill モード（`0`: 無効、`1`: 既定、`3`: キャッシュ強制） |
| `SHELF_PLAMO_EXL3_PREFILL_ROWS` | `65` | runtime | PLaMo 3 EXL3-INT8 prefill 経路を使う最小行数（下限 65） |
| `SHELF_PLAMO_EXL3_NORM_ROTATE` | `1` | runtime | `0` で PLaMo 3 の `RMS_NORM` + EXL3 入力回転融合を無効にする |
| `SHELF_PLAMO_EXL3_PRODUCER_ROTATE` | `1` | runtime | `0` で PLaMo 3 の `SWIGLU` + EXL3 入力回転融合を無効にする |

## 5. DFlash2 投機デコード

| 変数名 | 既定値 | 対象範囲 | 用途 |
| --- | --- | --- | --- |
| `SHELF_DFLASH2_PREFILL_ROWS` | モデル依存 | compute / server | TP 数にかかわらず block size が 8 または 16 かつ sliding window が 256 以上なら事前充填に 256 行を使う（`--dflash2-prefill-rows` と同等。`8` で従来の容量を使う。block size 16 では `16` も同じ容量を選ぶ） |
| `SHELF_DFLASH2_COARSE_HEAD` | `1` | runtime | `0` で DFlash2 の EXL3 候補の絞り込みを TP 分割時も無効にする。木検証と厳密な logits が必要な場合は常に元の射影を使う |
| `SHELF_DFLASH2_POLICY_MAX_SESSIONS` | `32` | runtime | `--dflash2-adaptive` で同時に投機する session 数の上限（超過分は通常 decode） |
| `SHELF_DFLASH2_SERVE_STATS` | `0` | compute (`--serve-stdio`) | `1` で終了時に `DFLASH2_STAGE` / `DFLASH2_POSITION` 等の内訳を stderr へ出力する |
| `SHELF_DFLASH2_DEVICE_TOKEN_BRIDGE` | `1` | runtime | `0` で legacy host token bridge に戻す |
| `SHELF_DFLASH2_HOST_PROPOSAL_D2H` | `0` | runtime | `1` で proposal を host へ D2H して可視化する（timing 調査用） |
| `SHELF_DFLASH2_TOPK_REFERENCE` | `0` | runtime | `1` で DFlash2 top-k に参照実装を使う |
| `SHELF_DFLASH2_RADIX_TOPN` | 自動 | runtime | `0` / `1` で DFlash2 top-n の Radix 経路選択を上書きする |
| `SHELF_DFLASH2_ATTENTION_REFERENCE` | `0` | runtime | `1` で DFlash2 ring attention に参照実装を使う |
| `SHELF_DFLASH2_TOKEN_TIMESTAMPS` | 未設定 | server | 指定パスへ DFlash2 トークンごとの到着時刻を記録する |
| `SHELF_NGRAM_SHARED_CACHE` | `0` | compute / server / runtime | `1` で `--ngram` 有効時に同一バッチャー内のリクエスト横断 L2 サフィックス共有表（8 トークン完全一致・後続 15 トークン保持・ホスト約 26 MiB）を有効にする |

## 6. MoE・PLE（Qwen4Exp）オフロード・キャッシュ

すべて `shelf-compute` / `shelf-server` / `shelf-bench` の同名 CLI オプションと対応する。

| 変数名 | 既定値 | 対象範囲 | 用途 |
| --- | --- | --- | --- |
| `SHELF_MOE_CPU` | `0` | compute / server / bench | `1` で Qwen4Exp / Hy4-flash の CPU 併用を有効化する（`--moe-cpu`） |
| `SHELF_MOE_CPU_THREADS` | `64` | runtime | CPU 併用時の制御スレッドを含むプールのスレッド数（1〜128、利用可能な CPU 数が上限）。ルート数 128 以下の層はこのうち最大 32 スレッドを使う |
| `SHELF_MOE_CPU_GPU_SHARE` | `0.25` | runtime | 9 トークン以上のバッチで GPU のゼロコピー経路へ回すホスト側エキスパートの上限（その層で発火したコールドエキスパート数に対する比、0〜1） |
| `SHELF_MOE_CPU_GPU_MIN_ROWS` | `32` | runtime | GPU へ回すホスト側エキスパートの最小ルート数 |
| `SHELF_MOE_CPU_RESERVE_MIB` | `4096` | loader | 自動配置時に KV・ワークスペース用に残す VRAM（MiB） |
| `SHELF_MOE_CPU_PROFILE` | `0` | runtime | `1` で CPU 処理時間、GPU の並列区間・待ち時間・直列区間（Doorbell の GPU 時計）、CPU と GPU の担当エキスパート数を集計し、終了時に標準エラーへ出力する |
| `SHELF_MOE_HOST_EXPERTS` | `0` | compute / server / bench / runtime | 層あたり host メモリに退避する routed expert 数（`--moe-host-experts`、Qwen4Exp / Qwen4Moe） |
| `SHELF_MOE_CACHE_SWAP_BUDGET` | `96` | compute / bench / runtime | expert キャッシュの swap 予算（`--moe-cache-swap-budget`） |
| `SHELF_MOE_CACHE_MIN_GAIN` | `150` | compute / bench / runtime | swap を発火する最小頻度利得（`--moe-cache-min-gain`） |
| `SHELF_MOE_CACHE_REBALANCE_STEPS` | `4` | compute / bench / runtime | 再配置の間隔 step 数（`--moe-cache-rebalance-steps`） |
| `SHELF_MOE_CACHE_REBALANCE_ROUTES` | `0`（自動） | compute / bench / runtime | 再配置の間隔 route 数（`--moe-cache-rebalance-routes`） |
| `SHELF_MOE_CACHE_DECAY` | `4096` | compute / bench / runtime | expert 頻度を半減する回数（`--moe-cache-decay`） |
| `SHELF_MOE_CACHE_LOG_INTERVAL` | `64` | compute / bench / runtime | expert キャッシュ hit 率のログ間隔（`--moe-cache-log-interval`） |
| `SHELF_MOE_CACHE_ORACLE` | `0` | compute / bench / runtime | `1` でキャッシュ oracle 判定をログ出力する（`--moe-cache-oracle`） |
| `SHELF_PLE_HOT_CACHE_GIB` | `0`（全量常駐） | compute / server / bench / runtime | PLE 用 pinned host ブロックキャッシュ容量 GiB（`--ple-hot-cache-gib`） |
| `SHELF_PLE_PREFAULT` | `1` | compute / server / bench / runtime | `1` かつ十分な `MemAvailable` 余白がある場合に PLE テーブルを全量常駐化する（`--ple-prefault`、`0` で無効） |
| `SHELF_PLE_GPU_GATHER` | `1` | compute / server / bench / runtime | ポータブル登録に成功すると、全ランクが同じピン留めホスト RAM テーブルから PLE 行を直接読み出す。登録元の GPU だけにマップできた場合、他のランクは CPU で読み出す。`0`、`--ple-prefault 0`、正の `--ple-hot-cache-gib`、空き RAM 不足、ピン留め失敗時は CPU で読み出す。Ngram4・Ngram5・混在・FP8 E4M3 に対応する |
| `SHELF_PLE_PREFETCH` | `1` | compute / server / bench / runtime | CPU フォールバック時に `1` で prefill 中の次 PLE 行を先読みする（`--ple-prefetch`） |

## 7. Server・量子化ツール・テスト

| 変数名 | 既定値 | 対象範囲 | 用途 |
| --- | --- | --- | --- |
| `SHELF_COMPUTE` | 自動探索 | server | `shelf-server` が起動する `shelf-compute` 実行ファイルのパス（`--compute` 未指定時） |
| `SHELF_SERVER_LIB` | 自動探索 | server | `shelf-server-lib` ディレクトリのパスを上書きする |
| `SHELF_COMPUTE_LOG` | 未設定 | server | `shelf-compute` との JSONL 通信ログを書き出すファイルパス |
| `SHELF_SERVER_REQUEST_LOG` | 未設定 | server | 受信した HTTP リクエストログを書き出すファイルパス |
| `SHELF_SERVER_TOKEN_LOG` | 未設定 | server | 生成トークンログを書き出すファイルパス |
| `SHELF_VISION` | 未設定 | compute / server | `1` で Qwen4 Vision（画像入力）を有効化する（既定は OFF、`--no-vision` / `SHELF_DISABLE_VISION=1` が優先） |
| `SHELF_VISION_DEVICE` | `auto` | compute / server | `cpu` で GPU ViT を使わずサーバーの CPU ViT と SHLFMM01 を使う。Qwen4 の `auto` と `gpu` は GPU 経路。Mistral 5 は `auto` と `cpu` のみ対応 |
| `SHELF_VISION_CPU_DTYPE` | `auto` | server | CPU ViT の `auto\|fp32\|int8\|bf16` を指定する。`auto` は Mistral 5 では FP32、Qwen4 では AVX-512 BF16 対応時に BF16、それ以外は FP32 |
| `SHELF_DISABLE_VISION` | 未設定 | compute / server | `1` で Vision を明示的に無効化する（`--vision` と `SHELF_VISION=1` を上書き） |
| `SHELF_VISION_MAX_PIXELS` | `1003520` | server | Vision 前処理リサイズ後の 1 枚あたり最大画素数 |
| `SHELF_VISION_MAX_IMAGES` | `16` | server | 1 リクエストあたりの最大画像枚数（上限 64） |
| `SHELF_VISION_MAX_IMAGE_SOURCE_PIXELS` | `36000000` | server | 1 枚あたりの元画像最大画素数（RGB 展開前にヘッダー検査） |
| `SHELF_VISION_MAX_SOURCE_PIXELS` | `64000000` | server | 1 リクエストあたりの元画像合計最大画素数 |
| `SHELF_VISION_MAX_PATCHES` | `16384` | server | 1 リクエストあたりの Vision パッチ総数（上限 65,536） |
| `SHELF_VISION_PROFILE` | 未設定 | compute | `0` 以外を設定すると GPU ViT の層別タイミングを stderr に出力する |
| `SHELF_NGRAM_LIB` | `build*/libshelf_ngram_quant_c.so` | quantize (`ngram_quantize.py`) | `libshelf_ngram_quant_c.so` の絶対パスを明示指定する |
| `SHELF_QUANTIZE_SEED` | `0` | quantize (`shelf_quantize.py`) | 量子化キャリブレーションの乱数 seed（通常は `--seed` で指定） |
| `SHELF_MODEL_DIR` | 未設定 | tests | 外部モデルを使うテスト（Qwen3.5 系・`tests/server/`）のモデルディレクトリ |
| `SHELF_MODEL_DIR_MTP` | 未設定 | tests | MTP テスト用モデルディレクトリ |
| `SHELF_MODEL_DIR_DFLASH2` | 未設定 | tests | DFlash2 draft モデルディレクトリ |
| `SHELF_MODEL_DIR_DFLASH2_TARGET` | 未設定 | tests | DFlash2 target モデルディレクトリ |
| `SHELF_TP_MODEL_DIR` | 未設定 | tests | TP テスト用モデルディレクトリ |
| `SHELF_QWEN4EXP_MODEL_DIR` | 未設定 | tests | Qwen4Exp テスト・microbench 用モデルディレクトリ |
| `SHELF_BUILD_DIR` | `build` | tests | Python テストランナーが参照するビルドディレクトリ |
| `SHELF_TEST_DEVICE` | `0` | tests | テストで使う GPU device index |

## 8. 診断・計測・デバッグ（開発者・切り分け用）

通常利用では設定しない。ベンチマークや不具合の切り分けに使う。

| 変数名 | 既定値 | 対象範囲 | 用途 |
| --- | --- | --- | --- |
| `SHELF_QWEN35_KERNEL_MODE` | `optimized` | runtime | `correctness` を指定すると参照実装（correctness path）で実行する |
| `SHELF_QWEN35_PERF_STATS` | `0` | bench / runtime | `1` と `--perf-stats-output` の併用で dispatch 統計 JSON を出力する |
| `SHELF_QWEN35_PERF_TIMING` | `0` | bench / runtime | `1`（`PERF_STATS=1`・TP=1 併用）で `semantic_timing.csv` に GPU event 時間を記録する |
| `SHELF_HY4_PERF_STATS` | `0` | compute / server / runtime | `1` で Hy4-flash の単一要求の区間時間と、バッチの draft / verify 時間、Graph の再生状況を stderr へ出力する |
| `SHELF_PP_HOST_TIMING` | `0` | bench (`pp`) | `1` で `shelf-bench pp` の CPU 側区間時間を stderr へ出力する |
| `SHELF_BATCH_TRACE` | 未設定 | compute | 設定すると step ごとの batch・`arena_used` トレースを stderr へ出力する |
| `SHELF_BATCH_STEPWALL` | 未設定 | runtime | 設定すると continuous batcher の step 壁時計時間を出力する |
| `SHELF_GRAPH_DEBUG` | 未設定 | runtime | 設定すると HIP graph の capture / replay 詳細を stderr へ出力する |
| `SHELF_TP_GRAPH_DEBUG` | 未設定 | runtime | 設定すると TP segment graph / continuous graph の replay 詳細を stderr へ出力する |
| `SHELF_MEM_DEBUG` | 未設定 | compute | 設定するとメモリ確保・解放の診断ログを出力する |
| `SHELF_WS_DEBUG` | 未設定 | runtime | 設定すると program workspace 割り当て詳細を出力する |
| `SHELF_GDN_PREFIX_STATE_DTYPE` | `fp32` | runtime | prefix cache のホスト側 GDN checkpoint 格納形式（`fp32` / `int8`）。`int8` では 1 slot サイズが減るため `--prefix-cache-checkpoints auto` の自動算出にも反映される |
| `SHELF_PFXDBG` | 未設定 | runtime | 設定すると prefix cache の検索・保存・復元トレースを出力する |
| `SHELF_OP_DUMP` / `SHELF_OP_SYNC` / `SHELF_OP_FALLBACK_DEBUG` | 未設定 | runtime | 演算単位のダンプ・同期・fallback 診断（設定時は各種融合が無効化され速度が低下する） |
| `SHELF_LINEAR_INPUT_DUMP`（`_MAX_ROWS`, `_MAX_TENSORS`） | 未設定 | runtime | linear 入力テンソルをダンプする |
| `SHELF_DISABLE_QSA_DECODE_PREP` | 未設定 | runtime | `1` で QSA decode の Q 正規化・RoPE と K 状態更新を個別起動に切り替える（比較用） |
| `SHELF_DISABLE_QSA_DENSE_NO_MASK` | 未設定 | runtime | 設定すると QSA の全 block が選択予算内でも dense attention の block mask を外さない（A/B 用） |
| `SHELF_DISABLE_QSA_UNION_PREFILL` | 未設定 | runtime | `0` 以外の値を設定すると RDNA4 QSA Prefill の 8 行 Union WMMA 経路を無効化し、行単位 WMMA 経路へ切り替える（A/B 比較用） |
| `SHELF_DISABLE_BF16_PAIR` | 未設定 | runtime | 設定すると同一入力の BF16 GEMM 2 本を 1 launch にまとめる pair 融合を無効化する（A/B 用） |
| `SHELF_DISABLE_HC_PREFILL_INJECT` | 未設定 | runtime | Qwen4 の単一 GPU Prefill で `hc_inject` を独立した BF16 行列積に戻す。加算順による出力差を調べる場合に設定する。射影をまたぐ後続演算の融合も止まる |
| `SHELF_DISABLE_HYPER_APPLY_RMSNORM` | 未設定 | runtime | Qwen4Exp で `HYPER_APPLY` に続く `RMS_NORM` の融合を無効にする。直前の `MOE_COMBINE` と `HYPER_APPLY` は引き続き融合できる。`SHELF_OP_DUMP`、`SHELF_OP_SYNC`、`SHELF_LINEAR_INPUT_DUMP` のいずれかを設定した場合も両演算を個別に実行する |
| `SHELF_BF16_DISPATCH_DEBUG` | 未設定 | runtime | 設定すると BF16 linear の物理選択（out, k, rows, variant）を stderr へ出力する |
| `SHELF_KV_CALIB_DUMP`（`_MAX_ROWS`） | 未設定 | runtime | KV キャリブレーション用データをダンプする |
| `SHELF_DEBUG_HIDDEN` / `SHELF_DEBUG_HIDDEN_FILE` | 未設定 | compute | `--hidden-taps` で取得した中間 hidden の出力先制御 |
| `SHELF_LAYER_DUMP_DIR` / `SHELF_LAYER_INPUT_DEBUG` / `SHELF_LAYER_INPUT_OVERRIDE` | 未設定 | runtime | 層単位の入出力ダンプ・上書き |
| `SHELF_LINEAR_DEBUG` / `SHELF_TP_SUM_DEBUG` / `SHELF_PLE_TIMING` | 未設定 | runtime | linear selector・TP reduce・PLE 実行時間の詳細ログ |
| `SHELF_DISABLE_*` | 未設定 | runtime | 個別の融合カーネルを無効化して切り分ける（`FP8_BOUNDARY`, `FP8_FINAL`, `FP8_SWIGLU`, `MXFP4_PRODUCER`, `EXL3_PRODUCER`, `EXL3_ROW_FUSE`, `EXL3_GROUPED_PREROTATE`, `ATTN_Q_FUSION`, `ATTN_KV_FUSION`, `ATTN_RQ`, `GDN_CONV_FUSE`, `GDN_RQ`, `SWIGLU_RQ`, `FINAL_RQ`, `LUCEBOX_FUSION`, `HC_READ_FUSED`, `RMSNORM_INT8_W8A8`, `HYPER_UP_MIX`, `HYPER_UP_MIX_WIDE`, `MOE_COMBINE_SIGMOID`, `MOE_COMBINE_HYPER_APPLY`, `MOE_SCAN_SCATTER`, `MOE_GROUPED_GATE_UP_SWIGLU`, `MOE_PREFILL_FUSED`, `MOE_SHARED_OVERLAP`, `SWIGLU_MOE_DOWN`, `BOUNDARY_I1`, `BOUNDARY_I8`, `BOUNDARY_I9`。また `SHELF_BOUNDARY_I9_SERIAL` で I9 を直列実行） |
| `SHELF_DFLASH2_COST_TRACE` / `SHELF_DFLASH2_BATCH_PHASE_TRACE` / `SHELF_DFLASH2_BATCH_PHASE_SYNC` / `SHELF_DFLASH2_VERIFY_TIMING_CSV` / `SHELF_DFLASH_PREFILL_TIMING` / `SHELF_DFLASH2_MEASURE_VERIFY_DRAFTS` / `SHELF_DFLASH2_TREE_*` | 未設定 | runtime | DFlash2 のフェーズ別時間・tree verify 検証・詳細トレース出力 |
