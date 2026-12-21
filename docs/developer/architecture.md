# Architecture

## Toolchain と C++ ABI

host の C++ と HIP は ROCm clang と libc++ のヘッダでビルドする。GCC と libstdc++ のヘッダは使わない。ROCm の C++ ライブラリが実行時に libstdc++ を読み込むため、その依存順を制御する。ROCm 10 以降は `SHELF_LOAD_LIBSTDCXX_FIRST` の既定値を ON とし、libstdc++ を libc++abi より前の直接依存として読み込む。ROCm 10 未満と版が不明な場合は OFF とする。既存の CMake cache の明示値は維持される。

Tensile host が読み込まれている場合、hipBLASLt を使う前に RTTI と `__dynamic_cast` の束縛先を検査し、libstdc++ 以外に解決された場合は初期化エラーとして停止する。この設定を外した ROCm 10 系のビルドでは、hipBLASLt（`libhipblaslt.so.1`）の初期化中に、エラーメッセージなしで SIGSEGV する。libc++abi が先に束縛されると `dynamic_cast` が null を返し、`TensileLite::MasterSolutionLibrary::initLibraryMapping` が null の `this` で落ちる。落ちる場所が原因から離れているため、上記の検査が原因を名指しして止める。hipBLASLt 側で `dynamic_cast` の結果が検査されるようになり、libc++abi 先行でも初期化できると確認できた時点で、この回避策と検査は外せる。この検査は既知の衝突を検出するもので、混在するすべての C++ ABI の互換性を保証しない。C++ オブジェクトや例外を shelf と ROCm の API 境界で受け渡さない。

## Layer構成

apps から下方向への依存のみ。矢印は「参照する」向きで、上位ほど具体的なモデル／実行編成、下位ほど汎用の仕組みを置く。

```text
apps
  shelf-compute / shelf-server / shelf-bench
      ↓
shelf_engine
  ComputeSession / SpeculationRunner / ServeController
  (request lifecycle, execution mode, resource budget, diagnostics)
      ↓                    ↓
shelf_models          shelf_runtime / shelf_inference
  model probe           Executor / Batcher / state / prefix / TP
  weight/load
  family policy
      ↓
family層
  qwen35 (Dense)          qwen4 (model + moe/ + exp/)   plamo3   hunyuan_dense
      ↓                                            ↓
shelf_qwen35_runtime                          shelf_mtp
  dense の model adapter / Definition producer /  family中立の MTP drafter runtime
  tp_rank_model                              (graph / reserve / snapshot / batch step)
      \                                            /
       v                                          v
shelf_runtime (共通 runtime)
  LocalRuntime / Executor / MemoryPlan / ContinuousBatcher / DFlash2 spec decode / Online N-gram /
  spec state / request / token budget / prefix cache / decode backend / TP /
  graph / program / workspace layout
      ↓
shelf_dflash2 + shelf_kernels_dflash2
  DFlash2 runtime (spec batch / session pool / tree / footprint / context state / executor / weights)
  DFlash2 device kernels
      ↓
inference共通層
  inference/state      (SequenceSlotPool / PagedKVPool / GdnStatePool / QsaStatePool /
                        PleConvStatePool / spec state history)
  inference/scheduling (ScheduledBatch / SchedulePlan / SamplingConfig / KV capacity / KV banker)
  inference/execution  (selectors / dispatch / physical_launch / program_executor)
  inference/prefix     (radix tree / refcount 付き page 共有 / eviction)
      ↓
kernel層
  kernels/types      (純粋 POD / enum のみのヘッダオンリー層; shelf_kernels_types INTERFACE)
  kernels/optimized  (汎用プリミティブ; linear / attention / elementwise / rmsnorm / rope / sampling / ...)
  kernels/fused      (汎用融合カーネル; moe / exl3 / rotg4 / ...)
  kernels/arch       (特定アーキテクチャのブロック演算; gdn / qsa / ple / hyper_connection / looped_qwen / mtp; shelf_kernels_arch)
  kernels/cpu        (ホスト AVX2 演算; shelf_cpu_moe)
  kernels/correctness (1 TU + detail/*.inc + standalone/)
      ↓
shelf_weights
  safetensors / quantized safetensors → GPU MatrixWeight / Tensor
      ↓
shelf_quantization
  manifest / bundle / codec / fp8 / mxfp4 / exl3
      ↓
shelf_gpu / shelf_core / shelf_io
```

3 つの entry point は `cmake/apps.cmake` が定義する。

- `shelf-compute`: token ID の入出力のみを行う推論 engine
- `shelf-server`: aiohttp による OpenAI 互換 serving product（後述）
- `shelf-bench`: モデルの事前充填・生成・品質・サービングの計測とカーネル単体の計測

## Namespace

root namespace は `shelf`。`include/shelf/**` と `src/shelf/**` のディレクトリは
次の対応で、public header の `shelf/` prefix include 規則と同じ階層になる。

| directory | namespace |
| --- | --- |
| `shelf/core/**`（Status / 数値型） | `shelf` |
| `shelf/core/memory/**` / `shelf/core/gpu/**` | `shelf::gpu` |
| `shelf/io/**` | `shelf` |
| `shelf/quantization/**` | `shelf::quantization`（下位: `manifest` / `bundle` / `codec` / `fp8` / `mxfp4` / `exl3`） |
| `shelf/weights/**` | `shelf::weights` |
| `shelf/components/**`（sampling / prefix / tp / spec / gpu_mcu） | `shelf::runtime` / `shelf::inference::prefix` / `shelf::gpu_mcu`（薄い共通部品層） |
| `shelf/runtime/**` | `shelf::runtime`（`dflash2` は `shelf::runtime::dflash2`、`mtp` は `shelf::runtime::mtp`、`spec` は `shelf::runtime::spec`） |
| `shelf/kernels/**`（dflash2 を含む） | `shelf::kernel` |
| `shelf/inference/state/**` | `shelf::state` |
| `shelf/inference/scheduling/**` | `shelf::scheduling` |
| `shelf/inference/execution/**` | `shelf::execution` |
| `shelf/inference/prefix/**` | `shelf::inference::prefix` |
| `shelf/models/common/qwen_hybrid/**` | `shelf::qwen_hybrid` |
| `shelf/models/common/qwen_backbone/**` | `shelf::qwen_backbone` |
| `shelf/models/common/moe/**` | `shelf::moe` |
| `shelf/models/qwen35/**` | `shelf::qwen35`（下位: `dflash2`） |
| `shelf/models/qwen4/model/**` | `shelf::qwen4` |
| `shelf/models/qwen4/weights/**` | `shelf::qwen4` |
| `shelf/models/qwen4/moe/**` | `shelf::qwen4::moe` |
| `shelf/models/qwen4/exp/**` | `shelf::qwen4::exp` |
| `shelf/models/plamo3/**` | `shelf::plamo3` |
| `shelf/models/hunyuan_dense/**` | `shelf::hunyuan_dense` |
| `shelf/models/inkling2/**` | `shelf::inkling2`（[テキスト実行](inkling2.md)） |
| `shelf/models/hy4_flash/**` | `shelf::hy4` |
| `shelf/models/mistral5/**` | `shelf::mistral5` |
| `shelf/models/{model_classification,loaded_model,tp_rank_model,tp_group,model_descriptor,backend_factory}.h` | `shelf::models` |
| `shelf/engine/**` | `shelf::engine` |
| `src/apps/**` | `shelf::app` / `shelf::bench::quality` |

共通 runtime は `models/common/qwen_hybrid` の family 中立な部品（config /
stop_tokens / lowered_primitives / weight_loader /
tensor_parallel_context）と `models/tp_rank_model.h`
の family 中立 interface を参照できる。ただし具体 family は参照できない。
これを `tests/unit/test_architecture_boundaries.cpp` が静的に検証する。

### Mistral 5 の実行境界

`shelf_mistral5_model` が重み、GDP の再帰状態、MQA の KV と DSA の索引をランク別に所有する。`shelf-compute mistral5 serve` は最大 32 件を受け付ける。各要求の開始時に割り当てたスロットの GDP と畳み込み履歴を[プレフィックスキャッシュ](prefix_cache.md#mistral-5)から復元し、不一致ならゼロに戻す。複数スロットまたはキャッシュ有効時はプロンプト長と最大生成数からランク別にページを予約し、必要な分だけ割り当てる。終了と取消時にスロットの参照を外し、ほかに参照のないページを返却する。新規要求の prefill は個別に処理し、次の decode で既存の要求とまとめる。キャッシュ無効の単一スロットと全位置を計算する `forward_logits` は連続領域を直接使う。KV と索引は各スロットの有効な因果範囲だけを読み出す。DSA は各行の有効長と設定値（最大 2048）の小さい方を選ぶ。score workspace は 64 MiB 以内で 64 行 alignment の slice を使い、stride が 1 スライスに収まらない構成は起動前に拒否する。`forward_logits` の `all_positions=true` は各ランクの語彙範囲を結合し、位置順、語彙順の FP32 配列を返す。ファイルへの保存には `dump_path` を指定する。

Mistral 5 の MTP は単独でも連続バッチでも最終 RMSNorm 後の `final_hidden` を受け取る。レーン末尾の行を集める作業領域は `mtp_x` を使い、各スロットの確定行数に従って次の下書き用の履歴を残す。前回の履歴の入力行数と今回の検証行数は別々に数える。要求が増えて履歴が 64 行またはバッチの上限に収まらない場合、収まらない要求は以後の下書きを止め、主層だけで生成する。連続バッチでは GDP の再帰状態と畳み込み履歴をスロットごとに 5 組保持する。検証前の状態を残し、入力 1 行と最大 3 行の下書きを順に次の位置へ書く。確定時に現在位置を受理数に 1 を加えた分だけ進める。AR は現在位置を直接更新する。現在位置はグラフ再生のたびに記述子から読み、キャッシュには選択中の状態だけを保存する。復元先は新しいスロットの先頭とする。MTP の履歴 pass は全行の core/index KV を保持し、単一層では proposal 行だけへ indexer の Q・score・select・sparse attention・wo・後続の MoE・final norm・LM head を集約する。core の QKV と indexer の K は全行で計算して KV を保持する。T と P の形状が異なる履歴 pass は HIP Graph の capture を行わない。開発用の A/B と回帰テストでは `SHELF_MISTRAL5_MTP_PRUNING=off` で全行パスへ戻せる（既定は pruning 有効）。MXFP4 の MoE では入力と二乗 ReLU 後の活性値を量子化する際に非有限値を 0 に置き換え、E8M0 の指数を −127 以上に制限して逆数のオーバーフローを防ぐ。

出現ペナルティが非ゼロの行では、確定済みの生成 ID とその行に先行する下書きの和集合を作る。下書きと検証の双方でロジットを補正し、共通の CPU Gumbel-Max サンプラーを同じ生成位置で使う。確定した ID だけが次のラウンドの履歴になる。文法マスクはサンプリング前に不許可のロジットを負の無限大にする。補正も制約もないバッチは従来の GPU 選択条件に従う。

連続バッチの貪欲生成では、各ランクが主層または下書きの最大値と語彙 ID を 64 行分の連続領域に書き込む。上位 2 件が必要な場合を除き、全ランクの投入完了をホストで確認してから各ランクが同じストリームで 1 回の転送と同期を済ませ、ホストが有効行だけを統合する。

貪欲生成で使う Int8W32 の語彙投影は、5〜64 行で入力幅が 128 の倍数かつ整列条件を満たす場合、BF16 WMMA と上位候補の選択を融合する。同点なら小さい語彙 ID を優先する。サンプリングでは全語彙のロジットを保持し、下書きの上位 2 件を求めたときは全ランクで検査した行最大値を再利用する。NaN と正の無限大を拒否し、マスクした負の無限大を選択対象から外す。大語彙のバッチ用ロジット領域は通常 32 行を上限とし、MTP が有効な場合は最大同時要求数の 3 倍まで拡張する。上限は 64 行と最大バッチ行数の小さい方とする。Top-P / Min-P を GPU で処理する場合は、TP=2 で全語彙を rank 0 の遅延確保した作業領域へ集め、ロジット全体をホストへ転送せずに抽選する。詳細は [sampling.md](sampling.md#mistral-5-の抽選) を参照する。

バッチの主層と下書きの HIP Graph は合わせて最大 96 件保持し、満杯のときは最後の使用が最も古いものを置き換える。新規記録と再生の両方で使用順を更新する。

バッチの主層と下書きの語彙投影で FP32 を出力する場合、出力幅 512〜8191 では 8〜64 行、8192 以上では 16〜64 行で Wave32 の `WmmaSmallM` を使う。BF16 に丸めて次の演算に渡す投影では、16 行ずつの処理が 2 回以内に収まる間は加算順を維持し、出力幅 512 以上の 33〜64 行で `WmmaSmallM` を使う。対象は入力幅が 768 以上で 64 の倍数、入力と重みが 16 バイト境界にある BF16 行列。バッチ主層の BF16 投影で 4 行以下の混合出力や減衰・ベータの融合を使うのは、入力幅が 768 以上かつ 256 の倍数の場合に限る。小さい入力幅では行数で端数部分の加算順が変わらないよう通常の投影を使う。WMMA の部分和を足す順序は少数行用の経路と異なる。

入力は既定で 1,024 行ずつ処理する。EXL3 の MoE では、対応する重み形式で 2〜16 行のデコードをエキスパートごとに最大 4 行ずつまとめ、17 行以上の入力を最大 32 行ずつのブロックに分ける。INT8 のスケールが非正規化数または非有限値ならスケールと符号を 0 にする。32 行以上では対応する形状で BF16 WMMA、EXL3 の W8A8 行列積、GDP の WY 表現を使う。GDP のスケール算出では最大絶対値が `1e-30` 以下の行で逆数の発散を防ぐ。最後の位置だけが必要な場合、中間チャンクでは語彙への投影を省く。MXFP4 のエキスパートで W4A8 を使える場合、単独デコードでも同じ活性値の量子化を使う。

EXL3 では融合が有効な 5〜31 行と、バッチ記述子を使う主層の 32 行で、入力を共有する最大 4 本の投影をまとめる。記述子を使わない主層と MTP の 32 行では入力処理用の行列積を維持する。行列ごとの入力回転と INT8 量子化に続き、16 行単位の WMMA で積を求め、出力回転、BF16 への丸め、必要に応じて上限付きの二乗 ReLU を適用する。行列ごとに通常の GEMM と同じ K 軸の分割を選び、必要な領域が足りない場合は通常の投影に戻す。MoE の 2〜16 行では、エキスパートごとに最大 `min(4, 行数)` 行の入力をまとめ、作業領域に収まれば最初の投影の回転を共有する。量子化ではスケールで直接除算してから最近接偶数に丸める。2 番目の投影は 1 行で形状と作業領域に応じて K 軸を 2 分割し、複数行では分割せずに加算順を保つ。

EXL3 の少数行デコードで K 軸を分割するときは、各 CTA が部分和を書いた後で GPU 内の release フェンスとブロック同期を行う。代表スレッドが出力ブロック別のカウンターを acquire-release で加算し、最後の CTA のみがカウンターを 0 に戻して分割番号順に加算する。この領域はランクごとに初期化し、同一ストリームの起動間で再利用する。

TP=2 の残差更新では、最大 32 行で受信待ち、残差更新、次の正規化を融合する。行ごとの同期に必要なバリアが不足する場合や大きい入力では全行を転送してから 1 回同期する。MoE の分割通信では最大 64 行で潜在表現と共有エキスパートの出力に別々の受信スロットを使う。先行転送が有効な場合は潜在表現の受信待ちに入る前に共有出力を送信し、主層の残差更新または最終 MTP 層の加算と正規化でその送信の完了を待つ。MTP の注意機構の後も対応する形状では集約、加算、正規化を融合する。行別の同期には 4,096 個のバリアを巡回して使う。送信と受信待ちを同じカーネルで行う残差更新、MTP、DCP の LSE 統合では、複数行のときに各ランクで実行を開始した CTA から順に行を割り当てる。各ランクのカウンタは最後の行の割り当てで 0 に戻る。すべての行の送信が先行カーネルで済む場合は CTA 番号をそのまま使う。送受信の行数と要素数を一致させる。TP=2 のバッチで主層の全行または下書きの各系列末尾を選択する場合、次のチャンクに入る前に全ランクのストリームを同期して値をホストに集めるため、末尾のデバイス間バリアを省く。ほかの経路では末尾バリアを維持する。グラフの再生でもデバイス上の世代番号は引き継ぐ。

`TpTeam` は所有 GPU 専用のアリーナを他ランクから直接参照しない。TP=2 の AllReduce と DCP では、相手の細粒度メモリにある受信リングへ書き込み、バリアの後に自ランクの入力と受信データを統合する。TP=4 は送信側に通信データを置く。細粒度メモリの確保や起動時の通信検査に失敗した場合は固定ホストメモリで集約する。全ランクが転送を完了してからバッファを再利用する。終了時はワーカーを停止し、全ストリームを同期してから通信領域、ストリーム、アリーナを解放する。CPU 参照との照合には `tools/mistral5_mini_fixture.py --out-dir DIR` で作ったデータと `build/tests/test_mistral5_cpu --verify-reference DIR DIR/reference_logits.bin` を使う。

DCP は 16 トークンのページを `page_id % tp_size` で分配する。各ランクが索引の候補を絞り込み、全体のしきい値で同点なら元の位置が小さい候補を優先する。候補がないランクは部分出力をゼロ、対数正規化項を負の無限大として統合する。16 Q ヘッド、1 KV ヘッド、ヘッド次元 256 の TP=2 では、KV を複製する場合もページを二組に分けて各 GPU 内で WMMA と対数正規化項の統合を行い、DCP と演算順をそろえる。他の構成や疎な候補の順序が異なる場合のビット一致は保証しない。通信領域の見積もりには主幹と MTP のうち大きい方の候補数を使う。

全行の系列長が候補数以下のときは索引キーの保存だけを行い、スコア計算と候補選択を省く。4 ヘッド・各 128 次元の DSA は FP8 または BF16 の WMMA でスコアを計算する。記述子を使う場合と少数行（FP8 索引は 16 行未満、BF16 索引は 32 行未満）では 4 行ずつ同じスロットのキーを共有し、FP8 索引でもクエリを量子化せず BF16 のまま、読み込んだ FP8 キーをレジスタ上で BF16 に展開して BF16 WMMA で計算する。記述子がない場合、FP8 索引の 16 行以上ではクエリも FP8 に量子化し、クエリ用の作業領域があれば 32 行単位、なければ 16 行単位で処理する。BF16 索引の 32 行以上では 32 行単位で処理する。スコア計算では未割り当て・範囲外のページをマスクする。単一 CTA は上位 12 ビットで候補を絞り、同じバケットに 3,584 件を超える候補がある場合は下位ビットを追加で走査する。同点では位置が小さいものを優先する。最大 16 行で作業領域がある場合は、記述子を使うか、ランク内の有効長が 8,192 と候補数の両方を超えるときに複数 CTA を使う。

DCP の P2P 転送では最大系列長が 65,536 未満のとき、位置を uint16、スコアを ±65,504 に制限した FP16 にまとめる。自ランクにも同じ丸めを適用する。疎な選択、パックの有無、ロジット保存の省略はグラフキーで区別する。TP=2 ではパックした候補と件数を一緒に転送する。出力と対数正規化項もまとめて転送し、融合が有効な 1〜4 行では行ごとに異なるバリア番号を使って転送と統合を一つのカーネルで行う。キーを分割する MQA では各行の位置とスロットから参照ページを決め、各分割の対数正規化項で重み付けして統合する。

HIP Graph は単一スロットで 1〜4 行、バッチ処理で最大 64 行を対象とする。行数、レーン数、投機段階、隠れ状態の取得方法、DCP と疎な選択の有無を区別する。スロット番号と行位置は再生ごとにデバイス上の記述子へ転送する。GDP のスナップショットは各スロットに 4 個ずつ持つ。ステップ記述子の転送とグラフの起動を同じストリームに並べる。DSA のスコアを複数回に分けて計算する場合、ホストで通信する場合、捕捉に失敗した場合は通常の実行に戻す。`reset()` でグラフを破棄する。P2P の 4 ランク構成ではスイッチ内で部分和を作り、スイッチ間で交換してから同じスイッチ内に配る。通信リングの再利用前に全ランクの読み取りを終える。ランクの失敗やバリアでの 30 秒の待ち時間超過は、ホストと GPU が共有する中断フラグで通知する。タイムアウト時は待機ランク、相手、バリア番号、期待世代、観測値、割り当て済みバリア数、行数、主層か MTP か、0 起算の層番号、CTA 番号と起動箇所を標準エラーに一度出力する。実行中に中断したチームは再利用しない。

MTP は単一の残差を使い、主幹の WideResidual の読み出しと次のトークンを入力にする。検証時は GDP の再帰状態と畳み込み履歴を各行の更新後に保存する。下書きを `a` 個受理するとスロット `a` の状態と、検証前の長さに `1 + a` を足した主幹の有効長を確定する。MTP 側は確定した入力対まで戻し、残りの対を次のラウンドで処理する。確率的生成では下書きと主幹に同じ位置の Gumbel 乱数を使い、不一致時は主幹の選択を出力する。

### 型 alias ヘッダの廃止

`models/qwen35/runtime/**` と `common/qwen_hybrid/` の forwarding 専用ヘッダは
Gate 9 で削除した。呼び出し側は共通型の正本を直接 include する。

| 削除した facade | 正本 |
| --- | --- |
| `models/qwen35/runtime/executor.h` | `shelf/runtime/executor.h` ほか |
| `models/qwen35/runtime/tensor_parallel.h` | `shelf/runtime/tp/tensor_parallel.h` |
| `models/qwen35/runtime/{dflash2_*,gdn_spec_history,prefix_cache,selector_types,spec_decode,exl3_dense_workspace}.h` | `shelf/runtime/**` |
| `models/common/qwen_hybrid/{block_lowering,emitter,geometry_check,head_lowering,weight_slot}.h` | `models/common/qwen_backbone/**` または `models/common/emitter.h` |

`qwen35::runtime` namespace も廃止し、Dense の builder は `qwen35::build_tp_rank_model` / `qwen35::build_model_definition` を持つ。
`qwen35::qwen35_executor_reserve_bytes` だけは config → geometry の
family adapter として残す（正本は `shelf::runtime::executor_reserve_bytes`）。
`tests/unit/test_architecture_boundaries.cpp` が facade の再出現を拒否する。
実装そのものは `runtime/**` に置き、同じ型を 2 箇所で定義しない。

### ターゲットの対応

CMake target の詳細な一覧は `cmake/targets.cmake` を参照。

- `shelf_core` は public include root と C++ 20 を提供する base INTERFACE target
- `shelf_gpu` / `shelf_io` / `shelf_quant_format` / `shelf_quant_bundle` /
  `shelf_quant_reference` は下位の共有基盤
- `shelf_weights` は model 非依存の weight loader（safetensors → GPU `MatrixWeight` / `Tensor`、`WeightStore` / `IQuantCodec`）。読み取り専用 `mmap` の重みは、CPU で書き込み可能なバッファへコピーしてから GPU に転送する。
  共通の `StagedH2DUploader` は既定で 16 MiB のスロットを 2 個使う。各転送の完了イベントをストリームのデバイスで記録し、完了を確認してからスロットを再利用・解放する。pinned メモリが不足した場合はヒープ上のスロットを使い、転送ごとにストリームを同期する。
  ロードスコープはスレッド単位で外側のアップローダーを再利用する。複数スレッドで共有するアップローダーはスロットの操作を直列化する。
  EXL3 の expert グループではコード列を先行して転送し、各 expert の `suh`、`svh`、マーカーをそれぞれ連続した領域に集めて転送してから重みを返す。
- `shelf_gpu_mcu_abi` は GPU-MCU のデバイス ABI ヘッダ（`mcu_chain.h` / `p2p_protocol_contract.h` / `in_wgp_sampling_engine.h` / `moe_worker_abi.h` 等）を公開するヘッダオンリー INTERFACE target（`shelf_kernels_*` から `shelf_gpu_mcu` 実装ライブラリへの逆リンクを防ぐ）
- `shelf_gpu_mcu` は model 非依存の GPU-MCU 実行基盤。AQL キュー・CU 分割・共有／隔離 WGP 自動選択（`worker_runtime`）・常駐 FSM ライフサイクル共通セッション（`persistent_session`）・P2P リング・実行ポリシー解決（`mcu_policy`）とモデル非依存 HSACO ビューを持つ（具体 family を参照しない。Qwen4 固有 ABI は `models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h`、Qwen4 固有メガカーネル HSACO および動的 MoE 発射器 `mcu_moe_dispatch.hip` は `shelf_qwen4` に置く）
- `shelf_logit_processors` は `ScheduledRequest` や `Executor` に依存しない独立ライブラリ。grammar bitmask・presence penalty・repetition guard・`logit_bias`・`ja_langmix_guard` のホスト側ロジット後処理を提供し、縦切りモデルと共通 `shelf_runtime` の双方から利用できる
- `shelf_prefix_radix` は `PagedKVPool` や GPU に依存しない純粋 CPU ライブラリ。圧縮 Radix 木・ランク別ページ表・参照カウント・CoW 計画・Retention Policy（`prefix_retention`）・Banker 予約判定を提供し、縦切りモデルと `shelf_inference_prefix` の双方から利用できる
- `shelf_tp_host` は TP のホスト側実行基盤（`RankWorkerPool`・`AbortableBarrier`・`CollectiveFatalState`・4-GPU PCIe switch トポロジ検出 `PcieSwitchTopology4`・`ReduceTransport` 選択）を提供する独立ライブラリ
- `shelf_hip_graph_util` は `HipGraphLruCache`・`ScopedGraphCapture`・`OwnedGraphExec` を提供するモデル非依存の HIP Graph ライフサイクル共通ヘッダライブラリ
- `shelf_quant_io` は Safetensors シャード名検証・EXL3 / `int8_w32` 低レベル検証＆スライス整列検査・量子化行列サイズ見積もり・汎用 KV 自動トリム計画を提供するモデル非依存ライブラリ
- `shelf_runtime` は model 非依存の共通 runtime。Executor / ContinuousBatcher /
  DFlash2 spec decode / `ISpecDrafter` / spec state 操作 / request 処理 / token budget /
  prefix cache / decode backend / TP / graph / program / `IProgramPass` /
  workspace layout / TP transport を持つ（`shelf_core` / `shelf_gpu` / `shelf_kernels_fused` / `shelf_kernels_arch` に依存）。外部トークン入力の非同期プリフェッチはモデル非依存の `ITokenPrefetcher`（`shelf/runtime/token_prefetcher.h`）経由で注入し、Qwen4 の `PlePrefetchWorker` は `models/qwen4/model/ple_prefetch_worker.h` に置く
- `shelf_kernels_dflash2` は DFlash2 の device kernel（`shelf_kernels_optimized` に依存）
- `shelf_dflash2` は DFlash2 の runtime（spec batch / session pool / tree /
  footprint / context state / executor / weights）。
  `shelf_runtime` / `shelf_kernels_dflash2` / `shelf_inference_state` に依存する
- `shelf_qwen35_kernels_optimized` は INTERFACE target で、`shelf_dflash2` を
  再公開するだけである
- `shelf_inference_state` / `shelf_inference_scheduling` /
  `shelf_inference_execution` / `shelf_inference_prefix` は model 非依存の
  state / scheduling / execution / prefix cache 層
- `shelf_kernels_types`（INTERFACE）・`shelf_kernels_optimized` / `shelf_kernels_fused` /
  `shelf_kernels_arch` / `shelf_kernels_correctness` / `shelf_cpu_moe` は model 非依存の kernel 層
  （`shelf_kernels_{optimized,fused,arch}` は `shelf_runtime` / `shelf_inference_state` に依存しない。`shelf_kernels_arch` は GDN / QSA / PLE / HyperConnection / LoopedQwen / MTP のブロック演算を独立ターゲット化し、`shelf_mistral5_model`・`shelf_hy4_model` からはリンクしない。`shelf_cpu_moe` は `kernels/cpu/` の AVX2 ホスト MoE 演算を担う）
- `shelf_model_common` は checkpoint identity gate と Graph emitter / shape check を持つ
  家族非依存 target。`Emitter` / `LoraLoweringBinding` / `checked_*` /
  `check_config_identity` の正本で、qwen35 / qwen4 / plamo3 / hunyuan_dense が使う。
- `shelf_qwen_backbone` は `models/common/qwen_backbone` の GDN / GatedAttention /
  RoPE / QSA indexer / PLE / HyperConnection の実装と、共有 block / head lowering、
  `make_weight_slot` を持つ家族非依存 target。
  `shelf_qwen35` / `shelf_qwen4` から link され、
  family や `shelf_models`、`shelf_qwen_hybrid` へは link しない。
- `shelf_qwen_hybrid` は Qwen hybrid backbone の共通部。FFN の形に依存しない config
  geometry（`QwenHybridConfig`）、layer / model-level weight 型
  （`HybridLayerWeights` / `HybridModelLevelWeights`）、FFN 非依存の checkpoint 読み取り
  （`qwen_hybrid::weight_loader`）・共通 Looped アダプタ I/O（`qwen_hybrid::looped_adapter_io`）
  と共通 invariant 検証（`qwen_hybrid::weight_validation`）
  を持つ。具体的な family を参照しない。
  GDN の geometry / lowering は `models/common/qwen_backbone/gdn/`、
  GatedAttention は `qwen_backbone/gated_attention/`、RoPE 設定は
  `qwen_backbone/rope/`、QSA indexer は `qwen_backbone/qsa/`、
  HyperConnection は `qwen_backbone/hyper_connection/`、PLE lowering / table / input は
  `qwen_backbone/ple/` が正本である。`PleTable::load` は `Qwen4TextConfig` ではなく
  解決済みの `PleGeometry` を受け取る。
  lowering の共有部品もここが持つ: 層の block emit（`emit_hybrid_block` = input norm →
  GDN / full attention → attention residual → post norm。FFN は各 family が自分の形を
  emit する）、model head の emit（`emit_hybrid_head` = output gather → final norm →
  lm_head → sampling。外部出力 4 本の順もここで固定する）、family 中立な lowered 保持型
  （`HybridLoweredPrimitives`）、`MatrixWeight` → `runtime::WeightSlot` の写し
  （`make_weight_slot`）。
  層の位相（GDN か full attention か）を決める規則もここで持つ: `layer_is_gdn`
  （`layer_types` → `full_attention_interval` → `layer % 4 < 3`）と、同じ規則で層数を数える
  `count_layer_topology`。GDN state pool・KV pool・TP plan・apps は全部これを使う
- `shelf_qwen35` は dense FFN を持つ Qwen35（config・weight・lowering・TP・MTP）。
  `shelf_qwen_hybrid` と `shelf_dflash2` に依存し、他の family には依存しない
- `shelf_moe` は family 中立な routed expert residency cache。model は
  `moe::ExpertResidency` で自分の expert plane（VRAM と pinned host の対）と
  slot map / route freq を記述し、cache は checkpoint の種類を知らずに
  VRAM と host の間で expert を交換する。Qwen4 系では
  `qwen4::expert_residency` がこれを組み立てる
- `shelf_qwen4` は Qwen4 family の単一 target。`qwen4/model` の
  config・body weights・layer/model lowering（hyper-connection / PLE / QSA / GDN）、
  `qwen4/weights` の rank load / TP plan / validation、`qwen4/moe` の routed-expert
  FFN・rank owner・expert residency を持つ。body の weight view `Qwen4LayerWeights`
  は FFN を持たず、layer 配線は `emit_qwen4_layer_body` と
  `emit_qwen4_layer_apply` に分かれる。`Qwen4MoeLayerLowering` が body と MoE FFN を
  合成する
- `qwen4/exp` と `qwen4/moe` の checkpoint adapter は、router / shared expert の
  読み込みと routed expert の range・projection 順を `qwen4/moe/expert_load.h` で
  共有し、物理 encoding の plane 読み込みだけを分ける。`qwen4/exp` は
  Qwen3.8-Flash-Next（`model_type=qwen4_exp`）の EXL3/MXFP4 loader・`alesha_v3`
  後付け中間層ループ・`--moe-cpu` ホスト併用配置を、`qwen4/moe` の adapter は
  Qwen4-35B-A3B（`model_type=qwen4_moe`）の Block FP8 routed expert loader を持つ。
  どちらも独立 target ではなく `shelf_qwen4` の source list に含まれる
  （詳細は [qwen4exp.md](qwen4exp.md)）
- `shelf_qwen35_runtime` は family 固有の model 接続層である。dense model から共通
  `ModelDefinition` を作る `qwen35::build_model_definition`
  （`model/executor_definition.cpp`）、`qwen35::build_tp_rank_model`（`weights/`）を持つ。
  target Executor の compile / pool 生成 / 起動は `shelf_runtime` の `plan_executor` と
  `LocalRuntime` が担う
- `shelf_mtp` は family 中立な MTP drafter runtime。drafter graph・reserve・
  snapshot・batch step を `runtime/mtp/mtp_drafter`（`shelf::runtime::mtp`）に置く。
  family は MTP block を `MtpDrafterInput` へ lowering するだけで、ここでは dense / Qwen4Exp の
  どれも名指ししない
- `shelf_models` は family 選択と model 接続の入口
  （`shelf::models::classify_model_dir` / `probe_model_dir` / `LoadedModel` / `TpRankModel`）。`plamo3` と `hunyuan_dense` の source もここに置く。
  全 family の loader を link する唯一の target で、`shelf_qwen35_runtime` も link する。
  family 選択は config の構造だけが決め、identity の判定は `shelf_qwen_hybrid` の
  identity gate が担う（後述「Checkpoint識別」）。
  checkpoint の制約・rope profile・private target weight 名もここが持つ
  （`model_policy` / `private_target_weights`）
- `shelf_engine` は `shelf-compute` と `shelf-bench suite` のサービング実行を支える。`ComputeSession` は
  request lifecycle、resource budget、diagnostics を公開し、`SpeculationRunner` と
  `ServeController` は MTP / DFlash2 のセッション制御を担う。単一 GPU のスイートではモデル・アリーナ・ストリームを呼び出し元が所有し、
  借用セッションとコントローラーを破棄した後でアリーナを重みの末尾まで戻す。
  TP では各ランクの実行領域と重みを保持し、要求バッチャーとプレフィックスキャッシュを
  ケースごとに生成する。後始末ではランクを同期し、要求状態とグラフを解放してからアリーナを戻す。

`shelf_kernels_correctness` はテスト検証用として `shelf_runtime` / `shelf_inference_state` に link する一方、製品カーネル層（`shelf_kernels_optimized` / `shelf_kernels_fused` / `shelf_kernels_arch`）は `shelf_core` / `shelf_gpu` / `shelf_kernels_types` / `shelf_gpu_mcu_abi` だけを使う。

Hy4-flash の固有 kernel と実行は `models/hy4_flash` に置き、専用の `shelf_hy4_model` / `shelf_hy4_flash` target と `shelf-compute hy4` から利用する。共通 kernel 層には model 非依存の radix 選択などを置く。

### weight loader の依存

weights loader（`shelf_weights`）の依存は下方向のみ:

```text
shelf_weights        -> shelf_quant_format / shelf_quant_bundle / shelf_quant_reference / shelf_io / shelf_core / shelf_gpu
shelf_qwen_hybrid    -> shelf_weights + shelf_io + shelf_quant_bundle
shelf_qwen35         -> shelf_qwen_hybrid + shelf_dflash2 (+ shelf_weights / shelf_io / shelf_quant_* / shelf_inference_state / shelf_runtime)
shelf_moe            -> shelf_weights / shelf_gpu / shelf_core
shelf_qwen4          -> shelf_moe + shelf_qwen_hybrid + shelf_qwen_backbone (+ shelf_quant_* / shelf_weights / shelf_io / shelf_gpu / shelf_qwen35_runtime / shelf_inference_state / shelf_runtime)
shelf_models         -> 全 family + shelf_qwen35_runtime + shelf_moe
shelf_qwen_backbone  -> shelf_runtime / shelf_model_common / shelf_weights / shelf_io / shelf_quant_*
shelf_model_common   -> shelf_runtime / shelf_weights / shelf_core
```

`models/common/qwen_backbone` の実装は `shelf_qwen_backbone` に 1 回だけ登録し、
`shelf_qwen35` / `shelf_qwen4` が link する。
`shelf_qwen_backbone` から具体 family への link は `test_architecture_boundaries` が
拒否する。

```text
    qwen35 (dense FFN)             qwen4/exp (EXL3/MXFP4)   qwen4/moe (FP8)
              \                    /                  /
               v                    v                  v
                    qwen4 (text config / PLE / body + layer lowering)
                                      |
                                      v
                    common/qwen_hybrid (backbone config / weights / loader / validation)
                                      |
                                      v
                        shelf_weights / shelf_quant_* / shelf_io
```

plamo3 および hunyuan_dense は `shelf_models` の source として配置し、identity で選択する。
hybrid backbone は `shelf_models` が link する family target 経由で利用する。

各 family は互いに参照しない（qwen4/exp と qwen4/moe は qwen4 の body を
介して dense backbone を再利用するが、兄弟 family の loader を直接呼ばない）。
FFN に依存しない layer load 部品は
`shelf/models/common/qwen_hybrid/weight_loader.h` にあり、FFN の tensor 名は各 loader が
自分の module で読む。checkpoint の layer prefix（`qwen_hybrid::layer_tensor_prefix`）
を組み立てる箇所は 1 箇所だけで、TP partition plan もそれを使う。

weight の canonical → partition → preshuffle → upload の順序 contract は
[tensor_partition.md](tensor_partition.md) を参照。

### family をまたぐ境界

`ModelFamily` enum は `Dense` / `Qwen4Exp` / `Qwen4Moe` / `Plamo3` / `HunyuanDense` /
`Inkling2` / `Mistral5` / `Hy4Flash` の各系統を表し、`shelf/models/model_classification.h` の
`classify_model_dir` / `probe_model_dir` / `family_of` が `config.json` 構造からモデル分類を行う。
ここでは GPU 上の実行方法を決めない。

`LoadedModel` は `load` / `borrow`、`family()`、`runs_grouped_experts()`、
`hybrid_config()`、`embed_tokens()` / `lm_head()`、`build_model_definition()`、および
`dense_model()` / `qwen4exp_model()` / `qwen4moe_model()` を提供する。
family 分岐はここに置き、apps は family を知らない。Executor の compile と確保は
`runtime::plan_executor` と `LocalRuntime` が担う。

`TpRankModel` は仮想 interface で、family をまたぐ唯一の層
（`shelf::models`）が実装と選択を担う。dense の実装は
`shelf_qwen35_runtime` の `weights/tp_rank_model.cpp`
（`qwen35::build_tp_rank_model`）に置き、grouped-expert の実装と選択は
`models/tp_rank_model.cpp` に置く。共通 runtime 自身は具体 family を名乗らず、
この interface 経由で model を扱う。`select_tp_rank_model` が checkpoint から builder を選ぶ。

## 層間契約（Cold Path / Hot Path 分離）

起動・ロード・計画・コンパイルを担う Cold Path は自己記述 Descriptor と薄い契約インターフェースで疎結合にし、1 token / 1 batch の推論ループを担う Hot Path はコンパイル済み `Program`・固定レイアウト POD・関数ポインタのみで実行する（Hot Path では仮想ディスパッチ・文字列比較・動的メモリ確保を行わない）。

- **Weight / Quantization 契約（`shelf::quantization` / `shelf::weights`）**:
  量子化表現は 3 つの直交 enum（`WeightFormat` / `ActivationFormat` / `ComputePolicy`）と
  `format_traits(WeightFormat)` に正規化する（`shelf/quantization/weight_format.h`）。
  物理ロード・TP スライス・preshuffle・配置方針は `WeightStore` / `IQuantCodec`（`shelf/weights/weight_store.h`, `quant_codec.h`）に集約し、
  `WeightSlot` はタグ付き payload union と `exl3_layout_flags` を持つ trivially copyable な POD として Hot Path へ渡す。
- **Model 自己記述・Backend 契約（`shelf::models` / `shelf::engine` / `shelf::runtime`）**:
  各モデルの能力・サポート形式・並列制約は `ModelDescriptor` / `ModelCapabilities` / `IModelInstance`（`shelf/models/model_descriptor.h`）で自己記述し、`model_policy` の検証も `validate_session_config` へ集約する。
  独自ループを持つ `inkling2` は `IInferenceBackend`（`shelf/runtime/inference_backend.h`, `shelf/models/backend_factory.h`）で隔離し、
  `shelf::models::LoadedModel` や `apps/compute` に具象モデル型を露出させない。
  実行時チューニングは `RuntimeTuning`（`shelf/core/runtime_tuning.h`）で明示的に受け渡し、CLI からの `setenv` 書き戻しを行わない。
- **State Pool・Spec State 契約（`shelf::state` / `shelf::kernel`）**:
  KV / GDN / QSA / PLE などの状態プールは `IStatePool` と `StatePoolSet`（`shelf/inference/state/state_pool.h`）で統一管理し、
  リクエスト受付（`admit_request`）および Prefix Cache のスナップショット退避・復元をプール非依存に行う。
  投機デコードの QSA / PLE 状態履歴は `SpecStatePools` / `SpecStateHistory`（`shelf/inference/state/spec_state_history.h`）を正本とし、
  DFlash2 と MTP で共有する。Hot Path のディスパッチャ（GDN / QSA / PLE）は固定レイアウト POD の `StateViewTable`（`shelf/kernels/state_view_table.h`）を一次参照先として使用する。
- **Speculative Drafter 契約（`shelf::runtime::spec`）**:
  Online N-gram / DFlash2 は共通インターフェース `ISpecDrafter`（`shelf/runtime/spec/spec_drafter.h`）を通じて、`TargetFeedbackRequirements`・`DraftProposal`・`VerifyFeedback` をやり取りし、
  `SpecDecodeCoordinator`（`shelf/runtime/spec/spec_coordinator.h`）が提案・検証受理・`SpecStateHistorySet` ロールバックおよび `ContinuousBatcher` とのライフサイクルを統一オーケストレーションする。
- **Program コンパイル・Execution 契約（`shelf::runtime` / `shelf::execution`）**:
  `build_program` は Cold Path の `IProgramPass` パイプライン（`QuantLoweringPass` / `GenericFusionPass` /
  モデル固有カスタム Pass / `WorkspacePlanningPass`、`shelf/runtime/program/program_pass.h`）を実行し、
  レイアウト決定性のための `Program::layout_fingerprint` を算出する。
  `GenericFusionPass` はプロデューサ量子化フュージョン（FP8 / MXFP4 の SwiGLU・Norm・ResidualNorm・SiLU）をコンパイル時に O(N) で事前照合して `DispatchBinding` へ注釈し、Hot Path ディスパッチは O(1) で判定する。
  モデル固有の高速化デコード経路（`plamo3`, `qwen4`, `hunyuan_dense`）は各モデル層（`models/<family>/model/`）に配置して `ExecutorConfig::CustomDecodeHooks`（関数ポインタ、`void* custom_decode_cache`、`destroy_cache`）経由で注入し、`shelf_runtime` や `shelf_inference_execution` にモデル固有実装を逆流させない。
  `linear_selector` と `paged_attention_selector` はモデル実寸の allowlist を持たず、アライメント・head dim・dtype 等の数学的制約のみで判定する。

## 依存ルール（enforced by `test_architecture_boundaries`）

```text
runtime core -> 具体 family                : forbidden
generic (kernels / inference / common) -> 具体 family : forbidden
weights / quantization -> 具体 family       : forbidden（models/ の include 不可）
Qwen35 model -> Qwen35 runtime             : forbidden
Qwen35 kernels -> Qwen35 runtime           : forbidden
Qwen35 <-> Qwen35 MoE                      : forbidden（互いに名指ししない）
common/qwen_hybrid -> 具体 family           : forbidden
apps/compute -> 具体 family / LoadedModel  : forbidden
apps/compute -> Executor / TP rank / HIP   : forbidden
engine -> 具体 family                       : forbidden
drafter -> 具体 family                     : forbidden
```

`src/apps/compute` は `shelf/engine/**` と `shelf/models/model_info.h` /
`model_policy.h` のような model-neutral な型だけを参照する。family 名を help 文字列に
書くことはできるが、include と型参照は `test_architecture_boundaries` が落とす。

`src/shelf/engine/**` は model-neutral な実行編成だけを持ち、`nlohmann/json` や
serving schema を参照しない。MTP は `shelf_mtp`（`shelf::runtime::mtp`）、DFlash2 は
`shelf_runtime` の型を使うため、engine に family 固有の例外はない。
新しい family 固有処理を engine に足さず、models または共通 runtime 側へ置く。

`cmake/targets.cmake` の `target_link_libraries` も同じ test が token 単位で読み、
dense / MoE の直接 link、`shelf_qwen_hybrid` の family link、`shelf_weights` /
`shelf_runtime` の family link を拒否する。両 family が `shelf_qwen_hybrid` を
link することも固定する。

- `include/shelf/runtime/**` と `src/shelf/runtime/**` は
  具体 family を参照しない（`qwen35` / `Qwen35` / `shelf/models/qwen35` /
  `shelf/models/qwen` が存在しない）。
  `shelf/models/common/qwen_hybrid` と family 中立 interface は参照してよい
- `include/shelf/kernels/**` / `inference/**` / `models/common/**` も
  同様に `qwen35` / `Qwen35` / `shelf/models/qwen` を含まない
- `include/shelf/weights/**` と `src/shelf/weights/**` も
  具体 family を一切参照しない（model 非依存の weight loader）
- `quantization/manifest/**` / `bundle/**` / `codec/**` / `core/**` / `io/**` は
  `shelf/models/` を include しない
  （manifest schema 上の architecture 文字列は format 契約でありコード依存ではない）
- model layer は weights binding / config / primitive lowering のみ。
  runtime（Executor / ContinuousBatcher）を include しない
- kernels layer は device correctness 実装のみ。
  runtime（HostExecutionContext / Executor）を include しない
- `*_correctness.*` という名前のファイルは `models/qwen35` 配下では
  `kernels/correctness/` に置く。`kernels/correctness` 直下の `.hip` は
  `model_dispatch_correctness.hip` または `standalone/` 配下に限る
- `check_no_server_deps` は `src/shelf` / `include/shelf` に serving 固有技術
  （HTTP / OpenAI schema / protobuf / gRPC / xgrammar）が混ざらないことを検査する
- `shelf_inference_execution` は `src/shelf/models/` 配下のソースを直接コンパイルしない。
  モデル固有の decode dispatch / megakernel は各モデル層に置き、`CustomDecodeHooks` 経由で接続する
- `include/shelf/runtime/executor.h` および `src/shelf/runtime/executor.hip` は具体モデルの megakernel 名やキャッシュ型を持たない
- `src/apps/compute/compute_cli.cpp` は `setenv` による環境変数書き戻しを行わない
- モデル層のローダは量子化物理テンソル suffix や preshuffle 実装を持たず、`shelf_weights` へ委譲する
- `linear_selector.cpp` / `paged_attention_selector.cpp` はモデル実寸の形状テーブル allowlist を持たず、数学的制約で判定する

## New model rule

新モデルが既存 Primitive で表現可能なら、
`include/shelf/runtime/**` と `src/shelf/runtime/**` を変更しない。

Hot Path に新たな汎用抽象を導入せず、Cold Path の層間接続は上記の契約インターフェース（`ModelDescriptor` / `IInferenceBackend` / `IStatePool` / `ISpecDrafter` / `IProgramPass` / `CustomDecodeHooks`）経由で行う。モデル固有の実装は model-local（`include/shelf/models/<model>/**`, `src/shelf/models/<model>/**`）に置く。

## Tensor Parallel

TP の runtime は `shelf_runtime` の `src/shelf/runtime/tp/` に置く。
family 選択は `shelf::models` の interface 経由で注入し、runtime 自身は family を
知らない。scheduler と rank runtime の関係（TP-Exec-1）:

```text
ContinuousBatcher (global 1個)
       |
   TpCoordinator
    /      \
 Rank0    Rank1          (1 rank = 1 device-local runtime: arena / stream /
   |        |              rank-local weight / KV pool / GDN state / Executor)
 Executor Executor
```

詳細は [multi-gpu.md](multi-gpu.md) を参照。

## Checkpoint識別（config identity gate）

safetensors checkpoint をどの契約で読むかは、宣言と構造の別々のキーで決める。

| 決めること | キー | 実装 |
| --- | --- | --- |
| この build が実装するアーキテクチャか | root の `model_type` | `shelf::qwen_hybrid::check_config_identity`。受理集合は `supported_model_identities()`（ビルド時固定の allowlist） |
| family（FFN の形 / attention の形 / identity） | `text_config.num_experts` と config 構造 | 各 family の config reader と `shelf::models::load_model_weights` / `probe_model_dir` |

- gate の入力は root の `model_type` だけである。`text_config.model_type` は
  multimodal wrapper が内包する backbone の名前なので、wrapper の identity が未実装でも
  内側が既知というだけで通してしまう。拒否メッセージには
  `text_config.model_type` と `architectures` を診断として添えるが、判定には使わない
- gate は拒否専用である。集合外・宣言無しは `Status::unsupported` を返すだけで、
  identity が code path を選択しない。ここから仮想ディスパッチや registry は生まれない
- config を読む入口（`read_qwen_hybrid_config` / `read_declared_num_experts` /
  `read_qwen35_rope_parameters`）はすべて gate を先に通るので、未対応アーキテクチャは
  tensor 名探索や rope 解析の失敗ではなく、名指しの拒否として現れる
- dense reader は routed-expert identity を拒否するが、これは `intermediate_size` と
  `num_experts` の検査の後の backstop である（宣言より構造が正本）
- 受理集合の拡張は、そのアーキテクチャの実装と同時だけに限る
- payload の dtype も load 段階で拒否する。BF16 path が想定外の dtype を読むと
  要素サイズ違いで arena へ書き、実行中に意味不明な失敗になるため、
  `shelf_weights` の loader が `Status::invalid_argument` を返す。
  2-D matrix は BF16 / F32（F32 は BF16 へ widen）、1-D vector は BF16 / F32
  （`load_bf16_or_f32_tensor` を使う norm は F32 のまま保持する）。
- speculative decode の drafter は別の識別を持つ
  （`architectures[0] == "DFlash2DraftModel"`、`runtime/dflash2/dflash2_config.cpp`）。
  target の identity gate とは独立である

受理・拒否の境界は `tests/unit/test_model_identity.cpp` が固定する
（対応 identity の受理、集合外と宣言無しの拒否、identity と構造の矛盾、
`read_declared_num_experts` と rope reader が同じ gate を通ること）。
BF16 payload の dtype 検査は `tests/unit/test_weight_load.hip` が固定する。

## Server layer

`shelf-server` は serving product であり、inference engine ではない。
aiohttp で OpenAI Chat Completions の subset を提供し、
`shelf-compute --serve-stdio` へ直接 JSONL stdio で接続する。

```text
OpenAI / SystemOne client
      │ HTTP / SSE
      ▼
shelf-server
      ├── aiohttp
      ├── openai_protocol.py      (OpenAI request validation / wire encoding)
      ├── chat_service.py         (HF messages -> chat template -> compute -> response parser)
      ├── systemone_protocol.py   (SystemOne request validation / encode_record / answer codec)
      ├── systemone_service.py    (/v1/systemone -> tokenize -> clef_decide -> response)
      └── compute_client.py       (asyncio native JSONL client)
      │ persistent JSONL stdio
      ▼
shelf-compute --serve-stdio   (token IDs / clef spans in -> token IDs / question logits out)
```

`JointSchemaHead`（Clef-2 系）の層境界も他のモデル群と同一である。
要求・応答型は `include/shelf/models/qwen4/clef/clef_types.h`、モデル層ファサードは `include/shelf/models/clef_head.h`（`shelf_models`）に置き、Qwen4 向けの重みロード・CPU 参照・HIP カーネル・`ClefHiddenCache` 実装は `include/shelf/models/qwen4/clef/` および `src/shelf/models/qwen4/clef/`（`shelf_qwen4`）へ閉じ込める。`engine` および `apps/compute` は `models/clef_head.h` を経由し、`models/qwen4/clef/` を直接 include しない。

判定では各チャンクの `token_hidden` を正規化する。`compute_logits=false` でもスケジューラーの契約上 `num_output_rows=1` とし、ページの追加予約と確定は `execute_batch` に任せる。Radix のチェックポイントと同じ長さのトークン列を保存し、対応する全ページの隠れ状態がそろった場合だけ復元する。通常生成中は同じ実行領域を使う判定を受け付けない。

実重みを使うテストでは、信頼できる Clef-2 原典のディレクトリを CPU 用の `SHELF_CLEF2_MODEL_DIR` と GPU 用の `SHELF_TEST_CLEF_MODEL_DIR` に指定する。CPU テストは原典の Python コードを実行する。pytest から単独で実行する場合は `SHELF_TEST_CLEF_CPU_BIN` にビルド済みの `test_clef_head_cpu` を指定する。

境界:

- `shelf-compute` は生成時に token ID を入出力し、判定時には token ID と区間を受け取って各選択肢のロジットを返す。HTTP・OpenAI schema・messages・
  roles・tools・JSON Schema・tool parser・chat template・tokenizer を持たない。
- server 側（`src/apps/server/**`）だけが OpenAI schema・tokenizer・chat template・
  tool parser に依存する。
- `src/shelf/**` と `include/shelf/**` は serving 固有の技術
  （HTTP / OpenAI schema / protobuf / gRPC / xgrammar）を参照しない。
  `test_architecture_boundaries` の `check_no_server_deps` がこれを静的に検査する。
- tokenizer と Qwen chat template の唯一の source of truth は model directory の
  Hugging Face processor である。server codec は `src/apps/common/shelf_chat/`
  に置き、server が使う。

### compute control plane

`shelf-compute --serve-stdio` は GPU runtime owner である単一 thread 上で、
`poll(2)` により stdin を non-blocking に読む。generation 中でも `ping` / `cancel` /
`shutdown` を処理でき、1 step ごとに control command を確認する。
`{"op":"cancel","request_id":N}` は対象 request を `finish_reason="cancelled"` で終了させ、
terminal event は `done` の 1 個だけである。GPU runtime を複数 thread から触らない。

複数 request は同一の `ContinuousBatcher` へ投入され、1 回の `runtime.step()` で
`ScheduledBatch` として co-batch される。GPU runtime owner は 1 thread のままである。

```text
aiohttp handlers
     ↓
AsyncComputeClient per-request mailboxes
     ↓
JSONL multiplex (1 stdin writer / 1 stdout reader)
     ↓
single compute service loop (1 owner thread)
     ↓
ContinuousBatcher
     ↓
ScheduledBatch
     ↓
GPU
```

論理 concurrency `N` (`--max-concurrent-requests`) と physical KV budget は別契約である。
`SequenceSlotPool` / `GdnStatePool` / `max_scheduled_requests` は N に一致させ、
physical KV pages は起動時の arena の余りから決める。budget 不足時は KV Banker が
Queued request を Active 完了後に admission する。

server の対応 surface は [../user/server.md](../user/server.md) を参照。
