# Target LM sampling

対象モデルのロジットから次のトークンを選ぶ手順と、投機デコードで提案側と乱数を共有する条件を示す。

## 範囲

- 対象: target logits → token bitmask / logit bias / presence_penalty / ja_langmix_guard → greedy / temperature / top-k / top-p / min-p → next token
- 対象外: typical-p、frequency_penalty、beam search、DFlash2 CandidateSelector
- DFlash2 verify は `SamplingConfig` と `sample_index` を `ScheduledRequest` に渡す。
  stochastic の verify は target の sample 結果と draft を比較する sample-and-compare
  で、round ごとに検証した物理行数だけ `sample_index` を進める
  （[dflash2.md](dflash2.md) を参照）。

## SamplingConfig

`include/shelf/inference/scheduling/sampling_params.h`

| field | default | 意味 |
| --- | --- | --- |
| `temperature` | `0.0f` | `0` は greedy。`> 0` で stochastic |
| `top_p` | `1.0f` | nucleus の累積 mass 閾値。`(0, 1]` |
| `min_p` | `0.0f` | 最大確率に対する相対下限。`[0, 1]`、`0` は無効 |
| `presence_penalty` | `0.0f` | 生成済みトークンへの存在ペナルティ。`[-2, 2]`、`0` は無効 |
| `top_k` | `0` | 上位 k token だけを残す。`0` は無効 |
| `seed` | `0` | RNG seed（C++ `SamplingConfig` 既定値は `0`。`shelf-server` 省略時は `1`〜`2^63 - 1` を自動発行） |

validation:

- `temperature` は finite かつ `>= 0`
- `top_p` は finite かつ `> 0` かつ `<= 1`
- `min_p` は finite かつ `>= 0` かつ `<= 1`
- `presence_penalty` は finite かつ `>= -2` かつ `<= 2`
- `top_k` は任意（`0` が無効。語彙数以上を指定しても `0` と同じ）
- `seed` は 64bit 整数。`shelf-compute` 単体の `SamplingConfig` / CLI 既定値は `0` だが、`shelf-server`（`/v1/chat/completions`・`/v1/responses`）では省略または `null` 時にリクエストごとに暗号学的乱数（`1`〜`2^63 - 1`）を発行し、`seed=0` を含む明示指定時はその正確な値をそのまま渡す

CLI、stdio、HTTP は `temperature`、`top_p`、`min_p` の範囲を単精度への変換前に検査する。単精度の最大値を超える温度と、単精度で 0 に丸められる正の値（`2^-150` 以下）も拒否する。`presence_penalty` は負の値を含む範囲内で 0 への丸めを許す。

`temperature == 0` のとき `top_p` / `min_p` / `top_k` は結果に影響しない。`presence_penalty` は greedy（`temperature == 0`）と stochastic（`temperature > 0`）の両方でサンプリング前にロジットへ適用する。

## mode 決定

`make_sampling_request(config, sample, sample_index)` が次のように決める。

| sample | temperature | mode |
| --- | --- | --- |
| false | 任意 | `None` |
| true | `0` | `Greedy` |
| true | `> 0` | `Stochastic` |

`SamplingMode` は `DeviceSamplingParams::mode` にそのまま入る
（`None = 0` / `Greedy = 1` / `Stochastic = 2`）。

## sample_index

通常の自己回帰生成では、要求ごとに生成済みのトークン数を使う。最初のサンプルは `0` から始める。
MTP と DFlash2 は検証に使った物理行数だけ進め、棄却した行の乱数も再利用しない。
同一ラウンドの提案と検証は、同じステップで共通のインデックスを参照する。

## RNG contract

`include/shelf/kernels/optimized/sampling_rng.h`

counter-based hash（SplitMix64 系）で、key は

```
(seed, sample_index, attempt, token_id)
```

だけ。**batch index、sequence slot、kernel partition id、block index は key に入れない。**
同じ抽出方式、パラメーター、ロジット、`(seed, sample_index)` を使う限り、バッチ内の位置で結果は変わらない。

一様乱数は `(uint32_bits + 0.5) * 2^-32` で求め、FP32 の上限を 1 の直前の表現可能値
（`1 - 2^-24`）とする。これにより Gumbel 変換の入力は常に開区間 `(0, 1)` に入る。
整数ハッシュと一様乱数はホストとデバイスでビット単位で一致する（`test_qwen35_sampling_rng`）。

## Gumbel-Max

stochastic では full vocab sort を使わない。各 token について

```
u_i = RNG(seed, sample_index, attempt, i)
g_i = -log(-log(u_i))
s_i = (l_i - max_logit) / temperature + g_i
candidate = argmax_i(s_i)
```

とする。`argmax` は score が同値なら token id が小さい方を選ぶ。これで
`softmax(logits / temperature)` からの categorical sample と厳密に同じ分布になる。

## top-k / top-p membership

logit の降順、同点では token ID の昇順に並べる。上位 `top_k` 個の集合を `K` とし、
`top_k = 0` または語彙数以上では全語彙を `K` とする。温度適用後の重みを使う。

```
w_i = exp((l_i - max_logit) / temperature)
Z_K = Σ_{i ∈ K} w_i
```

`top_p < 1` のとき、`K` の先頭から重みを加算し、累積が初めて
`top_p * Z_K` に達する token までを残す。`top_p = 1` のときは `K` 全体を残す。
たとえば確率が `[0.60, 0.25, 0.10, 0.05]` なら、
`top_k=2` と `top_p=0.7` の閾値は `0.7 × 0.85 = 0.595` で、先頭の 1 語が残る。

## min-p membership

全語彙の重みの和を `Z` と置き、`p_i = w_i / Z`、`p_max = 1 / Z` とすると、
min-p の条件 `p_i >= min_p * p_max` は `w_i >= min_p` に等しい。`Z` は不要である。

```
min_p_membership(c) = (min_p == 0) || (w_c >= min_p)
```

- `min_p = 0` は条件を無効化
- `min_p = 1` は最大確率の token（同値の tie を含む）だけを残す
- top-k、top-p の順で残った候補に min-p の条件を適用する
- min-p は `top_p` の prefix mass 順序に影響しない。rank 上位から積み上げる `prefix` は
  min-p で除外された token の mass も含めて計算する

## active-set top-k path

`top_k > 0` の stochastic row で、全 output row が次の条件を満たす batch は
active-set path を使う。

- stochastic かつ sampled rows == output rows
- `top_k` が全 row で同じ値で `1 <= top_k <= 128`
- radix workspace が確保済み

このとき `DeviceSamplingParams.reserved[0]` の top-k path フラグが立つ。
correctness backend もこのフラグを見て同じ方式に切り替えるため、
両 backend は同じ token を返す。

処理は次の順。

```
exact F32 Top-K                 (score 降順、同値なら token id 昇順)
    ↓
top_p prefix mass と min_p membership で active set を決定
    ↓
active set 上で 1 回だけ Gumbel-Max   (attempt = 0)
```

`1 <= top_k <= 64` で作業領域が足りる場合、`launch_stochastic_partitioned_topk_sampling_f32` が
2 個のカーネルを起動する。第 1 段は出力行ごとに語彙を最大 64 分割し、各区間の上位候補、最大値、NaN の有無を求める。
第 2 段は 8 個の Wave32 で区間の候補を統合し、フィルタと抽出を行う。語彙数が K 未満の場合や
一部のロジットをマスクした場合、`-Inf` の埋め草は有効候補数に含めない。
分割できない場合や `65 <= top_k <= 128` では Radix Top-K を使う。どちらも
`sampling_topk_active_from_stats` で候補を絞る。

- `top_p` を指定しないときは `Z` を計算しない。`lmax` は row max の finite 検査と
  NaN 検査に使い、full vocab の `exp` scan は行わない。min_p は `w_i` の比較だけで
  判定できるため `Z` を必要としない。
- `top_p` を指定したときは Top-K 内の重みを加算して `Z_K` を求め、
  Top-K 内の prefix が `top_p * Z_K` 未満の位置までを active set にする。
  prefix が 0 の token は常に active に入る。
- `min_p` を指定したときは `w_i >= min_p` の token だけを active set に残す。
  `top_p` との併用時は両方を満たす token だけが active になる。
- active set の各 token の Gumbel score は
  `(logit - lmax) / temperature + gumbel(RNG(seed, sample_index, 0, token_id))`。
  score が同値なら token id が小さい方を選ぶ。
- Top-K selection は常に exact F32。

全行で同じ Top-K を使えない場合は、各行を 1 ブロックで処理する。
`kSamplingPreFilterGumbelFlag` が立つ行では、Top-K の境界の同点をトークン ID 順に解決し、
浮動小数点数の順序を保つ整数キーを二分探索して Top-P の境界を求める。
他の確率的な行では [棄却サンプリング](#rejection-sampling) を使う。

## Mistral 5 の抽選

AR と MTP は要求ごとのシード、出力位置、語彙全体でのトークン ID から同じ Gumbel 乱数を生成する。
投機では一致した先頭部分と、最初に異なる検証トークン（全件一致なら次のトークン）を返し、
出力位置は実際に返した個数だけ進める。バッチ内の位置や TP の分割数を乱数に使わない。

確率的な行がすべて `top_k=0`、`top_p=1` なら、各 GPU で有限値の最大値を求め、
全ランクの最大値を共有してから各ランクで Gumbel スコアを縮約する。同点では小さい ID を選ぶ。
最大値と状態、スコアと ID のみをホストへ戻す。NaN と正の無限大、全ランクで有限値のない行はエラーとする。
`min_p` の下限は、参照実装の倍精度の指数関数を単精度に丸めた重みがしきい値以上になる
最小の単精度ロジット差を二分探索で求める。CPU と GPU で同じ下限を使う。

`top_p < 1` の行は、マスク、存在ペナルティ、`top_k > 0` を含まない場合に GPU の Top-P / Min-P 経路を使う。
TP=1 では既存の全語彙ロジット領域を使う。TP=2 で P2P が有効なときは、各ランクが自分の語彙範囲を
ランク 0 の専用領域に書き込む。受信領域は必要時に `hipDeviceMallocFinegrained` で確保する。
各送信元でシステムスコープの書き込みを行い、両ストリームの完了後にランク 0 が読み取る。
P2P 無効の TP=2 と TP=4 では Top-P に CPU 参照経路を使う。
262,144 語彙でも GPU gather 時はロジット全体をホストへダウンロードせず、行最大値・状態・初回 ID と
最終的な選択 ID だけをホストへ戻す。Top-P は Wave32 ごとに重みを倍精度で集計し、ロジット降順、同点は ID 昇順で境界を決める。Min-P の
条件を適用した後、同一の `(seed, sample_index, 0, token_id)` で Gumbel-Max を実行する。
負のロジットも同じ単調な整数キーで順序付けし、`+0` と `-0` は同値として ID 昇順で解決する。
Top-P と従来経路が混在するバッチでは、連続する物理行の区間ごとにオフセットを指定して読み、
元の行へ結果を書き戻す。マスク、存在ペナルティ、Top-K が必要な行は従来のホスト参照経路へフォールバックする。
`serve-stdio` の `done.generated_ids` は終了理由にかかわらず送出済みのトークン列で、待機中の取り消しでは空配列になる。

## 投機サンプリングカップリング（`SHELF_SPEC_SAMPLING_COUPLING`）

提案側と検証側はそれぞれのロジットに Top-K、Top-P、Min-P を適用した後、
同じ `(seed, sample_index, 0, token_id)` から生成した Gumbel 乱数を使う。
提案と一致した先頭部分を採用し、不一致の位置では検証側のトークンを返す。
このため、提案の分布が異なっても各ステップの出力は検証側の分布に従う。
乱数を共有しても両者のトークンが常に一致するわけではない。

- `auto`（未設定、空文字列を含む）では、単一 GPU、非分割の出力層、並列検証を使う MTP-2 に加え、
  Qwen4-35B-A3B の GPU-MCU 経路（`c=1` 自律ループ MTP および `c=2..16` バッチ MTP）のうち、
  バッチ内の全出力要求が `temperature > 0` かつ同一の `1 <= top_k <= 64` を使う同質バッチに限り有効になる。
  非 MCU 経路では提案側・検証側の双方が 2 カーネル分割 Top-K 経路を通るバッチに限定し、
  `MtpDraftResult::coupled` を検証側の `ScheduledRequest::mtp_coupled` に渡し、
  検証側も `stochastic_topk_eligible` が成立する同質バッチでのみ事前フィルタフラグを付与する
  （単一ブロックの棄却経路へフォールバックする混在バッチには `auto` で事前フィルタフラグを流さない）。
  GPU-MCU 経路では、`c=1` 自律ループ MTP のドラフト出力層（カップリング有効時は Top-K 再現率確保のため
  検証側と同等の精査ブロック数へ自動拡張）およびバッチ MTP のドラフト・検証段で
  検証側と同一の `(seed, sample_index + step, 0, token_id)` Gumbel-Max を共有する
  （`presence_penalty` 有効時は O(1) ビット集合と投機先頭トークンを含めて採点し、バッチ MTP の検証段は
  全語彙 6-bit 精査と 16 分割 Top-K を使う）。ペナルティがない場合は各行の HeadScreen 候補内で検証する。
  無偏性は検証側で実際に使う候補集合とフィルタが定める分布に対して成り立つ。
  提案の選択を終えてから同じロジット領域に検証結果を書き、分割用の作業領域は必要になった時点で確保する。
  バッチ用ロジット領域は検証行数に応じて拡張し、縮小時は再利用する。GDN と同様に、拡張前に常駐処理を止める。
  バッチの抽選用カーネルは提案と同じ HSACO から解決し、作業領域を確保できない場合は解放後に通常処理へ戻る。
  乱数を共有する間は GPU 内の Shadow N-gram による提案の置き換えと履歴の転送を省く。
  Greedy（`temperature == 0`）・`top_k == 0`・`top_k > 64`・`K=20` と `K=40` の異種 `K` 混在・
  Greedy と確率的生成の混在・通常デコード行・事前計算した提案・DFA / DRY 制約付き実行は対象外となる。
  停止済みの要求を除き、通常デコード行も含めて検証の分割前に判定する。共有ドラフターで一部の要求だけを
  N-gram の提案に差し替える場合も、そのバッチ全体で乱数の共有を無効にする。
  DFlash2、Hy4-Flash はそれぞれの既定方式を使う。
- `0`、`off`、`none`、`false`、未知の値は非 MCU・GPU-MCU の双方で乱数の共有を無効にする
  （GPU-MCU ではドラフト側が従来の貪欲 argmax となり、Greedy や `coupling=0` の挙動と一致する）。
- `1`、`on`、`true`、`gumbel`、`gumbel_max`、`gumbel-max` は確率的な行の事前フィルタを強制する。
  非分割の MTP、GPU-MCU MTP（対象範囲内）、DFlash2 の候補選択、Hy4-Flash の DFly2 で乱数を共有する。
  Hy4-Flash は独自の位置とシードを用いる。

HIP Graph は出力行数、確率的な行数、全行共通の K、ステージングスロットなどを照合する。
分割数は出力行数と実行器の語彙数、作業領域、K から決まる。各行の `top_p`、`min_p`、
乱数のキーとフラグは毎回デバイスへ転送する。

### seed と生成列の互換性

active-set path と従来の rejection path は最終的な確率分布を同じにできるが、
**同じ seed でも返す token 列は一致しない**。従来 path は reject された attempt の
RNG を消費してから次の attempt に進むが、active-set path は `attempt = 0` だけで
決まるため。

維持される互換性は次の範囲だけである。

- 同じ実装 + 同じ seed + 同じ sample_index + 同じ logits なら bit exact
- batch 内の位置が変わっても同じ（RNG key に batch index を入れない）
- 分布は top-k / top-p の現在の意味論と同じ

Gate 導入前との historical な seed → token 列の一致は保証しない。

## rejection sampling

事前フィルタを使わない確率的な行は full softmax から
sample して accept 集合に外れた token を却下する。

accept されなければ `attempt` を 1 増やして Gumbel-Max をやり直す。full softmax から
sample して accept 集合に含まれる token だけを残すので、accept 後の分布は
「softmax を accept 集合に制限して再正規化したもの」になる。sort は不要。

accept 確率は accept 集合の mass なので、top-p 単独では `>= top_p`。期待試行回数は
`<= 1 / top_p` 程度（`top_p = 0.9` で約 1.11）。`top_k` を小さくすると accept 確率は
top-k 集合の mass まで下がるため、試行回数が増える。`top_k = 50` の random logits は
これが顕著で、active-set path はこの rejection loop を無くすために使う。
`min_p` も accept 集合を狭めるため、`min_p` を 1 に近づけると試行回数が増える。

上限は `kMaxSamplingAttempts = 4096`。到達した場合は
`ProgramStatus::DISPATCH_FAILED` を `error_word` に書き、token は `-1` にする
（閾値を緩めて別の token を返すことはしない）。

## 数値

- logits は F32
- scaled logits と Gumbel score は F32
- `expf` を使う
- mass（`Z`、`better_mass`、active-set の prefix）の accumulation は F64

## invalid logits

row max が finite でない、`Z` が finite でない、`Z <= 0` のいずれかなら
`DISPATCH_FAILED` を書き、token は `-1`。NaN / Inf を黙って sample しない。

active-set path も同じ結果になる。row max の finite 検査と NaN 検査は full vocab を
1 回走査して行い、`top_p < 1` のときだけ候補の質量 `Z_K` を計算する。`top_k` だけで
`Z` を計算しない場合も、NaN を含む row・全 `-Inf` の row・`+Inf` を含む row は
`DISPATCH_FAILED` になる。

## greedy fast path

`temperature == 0` は既存の partitioned argmax をそのまま使う。stochastic 用の
kernel には入らない。tie break は従来どおり「logit が大きい方、同値なら token id が
小さい方」。

stochastic が 1 row でも含まれる batch では、sampling 対象の全 row を
generic な stochastic kernel（1 workgroup = 1 output row）で処理する。
stochastic が 0 なら従来の greedy path を使う。

## Device contract

- `DeviceSamplingParams`（48 byte）が `DeviceRequestDescriptor`（80 byte）に入る
- `DeviceBatchContext::output_sampling_params` に per-output の sampling params が並ぶ
- `prepare_batch_descriptor_kernel` が `output_index + j` へ書き、multi-output では
  `sample_index + j` とする。ペナルティが有効なバッチでは、係数・履歴の参照先・投機検証の行位置を別の配列で渡す
- logits は device に留まる。host は logits を読まないし sort もしない
- host に戻るのは sampled token（I32）だけ

`SamplingSelectorInput::stochastic_outputs` は host 側で数えた値を使う。selector の
判断のために sampling params を D2H しない。

`stochastic_topk_eligible` / `stochastic_top_k` も host 側（`submit_co_batch` が持つ `RuntimeRequest::sampling`）で計算し、`HostExecutionContext` を通して渡す。
device 上の params を D2H して eligibility を判断することはない。

## 実装の配置

| 役割 | ファイル |
| --- | --- |
| public contract | `include/shelf/inference/scheduling/sampling_params.h` |
| device helper / row sampler | `include/shelf/kernels/optimized/sampling_common.h` |
| top-k path の定数 | `include/shelf/kernels/optimized/sampling_limits.h` |
| optimized kernel | `include/shelf/kernels/optimized/stochastic_sampling.h` / `src/shelf/kernels/optimized/stochastic_sampling.hip` |
| greedy kernel | `include/shelf/kernels/optimized/sampling.h` / `src/shelf/kernels/optimized/sampling.hip` |
| Top-K selection | `src/shelf/kernels/optimized/stochastic_sampling.hip` / `src/shelf/kernels/optimized/radix_topn.hip` |
| correctness backend | `src/shelf/kernels/correctness/detail/output.inc` |
| dispatch | `include/shelf/inference/execution/sampling_dispatch.h` / `src/shelf/inference/execution/sampling_dispatch.hip` |
| selector | `include/shelf/inference/execution/selectors/sampling_selector.h` / `src/shelf/inference/execution/selectors/sampling_selector.cpp` |
| 投機サンプリングカップリング | `include/shelf/components/spec/spec_sampling_coupling.h` / `src/shelf/components/spec/spec_sampling_coupling.cpp` |

correctness backend と optimized kernel が同じ方式を使うときは
`sampling_sample_row` / `sampling_topk_active_row` / `sampling_topk_select_reference`
のいずれかを共有するため、RNG と数学は 1 か所にしかない。

## token bitmask

`ScheduledRequest::token_bitmask` は device 上の `uint32_t` 配列を指し、
token ID の下位 5 bit が word 内の bit を表す。bit が 0 の token は
sampling 前に logit を `-Inf` にする。`ScheduledRequest::token_bitmask_row_stride`
は複数出力行（verify など）における行間の word ストライドであり、`0` のときは
単一 mask を共有する。呼び出し元は語彙数に応じた word 数（`ceil(vocab_size / 32)`）
と、実行完了までのメモリ寿命を保証する。bitmask がない batch では追加の device kernel
を起動しない。tensor parallel では bitmask を拒否する。

HIP graph 対応:

- executor は固定の device 領域 `Executor::graph_token_bitmask_staging`
  （`words * max_scheduled_output_rows` word）を遅延確保し、graph 実行前に
  `hipMemcpy2DAsync`（device-to-device）で各 request の bitmask を固定アドレスへ
  転送したうえで、graph 内の sampling へその固定アドレスと `words` ストライドを渡す。
- `GraphCacheSlot::has_token_bitmask` および `request_shape_sig` で bitmask 有無・形状をキャッシュキーとして分離する。
  非制約 batch は従来のマスクなし graph をそのまま再利用する。
- これにより、`batch_graph_cache`（Decode `R == N <= 16`、非 DFlash Verify `R <= 16, N <= 64`）および単一行 Decode（`R == 1, N == 1`）・DFlash2 Verify（8 / 10 / 16 行）の bitmask 付き batch で HIP graph capture / replay が有効になる。

## 構造化出力の mask 待ち

stdio の制約付き request は最初の prefill sample より前に device mask を受け取る。
通常 decode では token event ごとに次の `mask` コマンドを待つ。scheduler は待機中の
request を飛ばし、他 request を batch に含める。bitmask は request ごとで、
通常 request は null のまま。GPU 上の logits への適用は greedy / stochastic 共通の
sampling 前に行う。

DFlash2 有効時の制約付き request は通常 decode へ退避せず、round ごとに `draft` /
`draft_masks` の 1 往復で行別 bitmask を交換して verify する。DFlash2 で採用された
`token` event には `"need_mask": false` が付き、不要な単一行 `mask` 往復を抑止する
（詳細は [dflash2.md](dflash2.md) を参照）。MTP 有効時は引き続き通常 decode へ
フォールバックする。

strict tool は Qwen XML structural tag を使用する。`auto` は `<tool_call>` で
dispatch し、`required` / 名前指定は先頭から強制する。XGrammar の `excludes` で
文字列の生の `<` を禁止し、parameter 終了タグとの衝突を防ぐ。型変換前の本文は
空白を保持するが、enum 値の外側に XGrammar が許可する空白は宣言値へ対応付ける。
非 strict のみの場合は従来の parser を使う。

## Post-`</think>` 日本語他言語混入抑止ガード（`--ja-langmix-guard`）

起動時に `--ja-langmix-guard` が明示指定された場合のみ有効になる opt-in 機能である（既定 `false`）。未指定時は語彙分類表の構築・GPU メモリ確保・FSM 更新・ガードカーネル起動のいずれも一切行わない。

- **外部ファイル不要の語彙分類**: 起動時に `<model_dir>/tokenizer.json`（および `config.json` の `vocab_size`）から全語彙をインメモリ分類し、静的 JIS X 0208（第 1・第 2 水準）＋拡張常用漢字テーブル、JIS 漢字のみで構成される純中国語多文字語彙テーブル、および Unicode スクリプト範囲表を用いて 5 クラス表 `uint8_t[vocab_size]` を構成内の全 GPU デバイスへ 1 回転送する（`hipGetDevice()` で各ランクのテーブルを参照）。なお SentencePiece の `ByteFallback` トークン（`<0xE4>` 等）は `Neutral` として扱う。
  - `0 = Neutral`（ASCII / 記号 / 数字 / ラテン語彙 / 特殊・予約トークン / `µ` U+00B5 等の単位記号 / `ℓ ℝ ℕ ℤ ℏ` 等 Letterlike Symbols / `ª º` / IPA 修飾文字 / `〻 〼` / CP932 内の単一ギリシャ文字数式記号 `α, β, μ, π, Σ, Ω` 等）
  - `1 = JisJa`（JIS 漢字・ひらがな・カタカナ・`々〆〇ーヽヾゝゞ`）
  - `2 = NonJisHanzi`（JIS 外の簡体字・繁体字等、および 前後の ASCII 空白を除いて中国語の語彙表に完全一致するトークン）
  - `3 = Hangul`（ハングル音節・字母）
  - `4 = CyrillicOther`（キリル・アラビア・タイ・多文字ギリシャ語等）
- **CoT 無介入・think 非搭載モデル・マルチターンの扱い**: `tokenizer.json`（または `thinking.close_token`）から `<think>` / `</think>` トークン ID を解決する。思考領域内（`</think>` 到達前）は `active_flags = 0` を維持し、マルチターン会話で再度 `<think>` を検出すると `</think>` 到達まで `post_think = false` および保護領域 FSM 状態をリセットする。`enable_thinking=false` 等でプロンプト側が既に `</think>` で閉じられている場合、および `</think>` トークンを持たないモデル（`close_token < 0`）では生成開始時からアクティブ状態となる。一方、`</think>` を語彙に持つ非 thinking Instruct モデルではプロンプトに `</think>` が含まれない限り pre-think 扱いで安全側に倒れ発動しない。
- **保護領域 FSM（`JaLangMixRequestState`）**: `</think>` 以降も、フェンスコードブロック（```` ``` ```` / `~~~`）、インラインコード（`` ` ``）、URL（`http://`, `https://`, `ftp://`, `file://`）、引用符（`"..."`, `“...”`）、ブロック数式（`$$...$$`）の内部では `active_flags = 0` を返しロジットを変更しない。単一 `$` によるインライン数式トグルは行わないため、`$20$` 等の通貨表記で状態が反転しない。
- **GPU マージンゲートカーネル（Preset 1 `hanzi_only`）**: `apply_ja_langmix_guard_impl` が `sampling_dispatch.hip` の optimized `SAMPLING` 経路で token bitmask 適用後・サンプリング前に実行される（通常バッチ decode・MTP・DFlash2 verify に加え、`Correctness` 実装へのフォールバック時も `presence_penalty` 適用後に起動する。デバイステーブル未構成時は 1 回だけ警告を出してスキップする）。TP では `DeviceSamplingParams::reserved[1] != 0` のとき `SHELF_TP_ARGMAX` 高速パスをバイパスして通常 `SAMPLING` 経路を通し、MTP / n-gram / DFlash2 の `K+1` 行検証では全行がステップ開始前の FSM 状態を共有して採択トークンでのみ FSM を進める。`DeviceSamplingParams::reserved[1]` 経由でフラグを受け取るため HIP Graph のキャプチャ形状は不変である。
  - 発火条件: `best_ja >= top1 - tau` かつ候補窓 `top1 - 16.0` 以内に `NonJisHanzi`（`tau_hanzi = 6.0`, `delta_hanzi = 12.0`）または `Hangul` / `CyrillicOther`（`tau_other = 8.0`, `delta_other = 12.0`）が出現した場合にのみ、該当クラスの全ロジットから `delta` を減算する（`temperature > 0` の stochastic サンプリング時は実効ロジット差が `delta / T` となる）。

TP decode Graph の再利用には、出力数、sampling の実装と分割数、top-k、トークンマスクの適用有無が一致する必要がある。日本語 langmix の分類表は同じモデルとデバイスを使うセッションで共有し、各セッションは自分の Graph と worker の終了まで参照を保持する。

## カスタムロジットバイアスファイル（`--logit-bias-file`）

起動時に `--logit-bias-file <path>` が指定された場合のみ有効になる opt-in 機能である（既定未指定）。未指定時および有効エントリ数が 0 のときは、GPU メモリ確保とバイアス適用カーネルの起動を行わない。

- **ファイル形式と検証**: `load_logit_bias_file` が起動時に 1 回ファイルを読み込み、テキスト形式（各行 `token_id:bias` または `token_id bias`、`#` コメントと空行を無視）および JSON オブジェクト形式（`{"12345": -12.0}`）を受理する。重複する `token_id` は後出の値で上書きし、`0.0` エントリは除外したうえで `token_id` 昇順のスパース配列 `LogitBiasEntry{uint32_t token_id, float bias}` へ正規化する。値が `-100.0f` 以下のエントリは `-INFINITY`（ハード禁止）として扱い、語彙範囲外の ID・不正な構文・`NaN` / `Inf`（FP32 オーバーフローを含む）は起動時エラーで拒否する。
- **GPU スパース適用と実行順**: 有効なエントリがあるときは単一 GPU のターゲットで LM head の候補絞り込みを無効にし、全語彙のロジットにバイアスを適用する。起動時に構成内の全 GPU デバイスへ 1 回転送し、`sampling_dispatch.hip` の optimized `SAMPLING` 経路で token bitmask 適用後・`presence_penalty`・`--ja-langmix-guard` およびサンプリング前に `apply_logit_bias_impl` を起動する（`--ja-langmix-guard` と合成適用でき、HIP Graph キャプチャ形状を維持する）。`sampling[row].mode != 0` の行のみ対象とし、投機デコードのドラフトが分割語彙を使う場合はそのローカル ID への適用を省く。ターゲット検証では全語彙を使う。カーネルでも `token_id >= vocab_size` は安全にスキップし、既に `-INFINITY`（bitmask 禁止等）の要素は有限加算で復元しない。有効時は `Correctness` サンプリングへのフォールバックを `unsupported` とし、TP の `SHELF_TP_ARGMAX` 高速パスをバイパスして通常 `SAMPLING` 経路を通す。

## `presence_penalty`

OpenAI 互換の生成トークン存在ペナルティ（`[-2.0, 2.0]`）。`shelf-compute` 単体（CLI および `--serve-stdio` JSONL）の既定値は常に `0.0` であり、低レベルベンチマークや決定論的パリティ検証は不変である。`shelf-server` では Qwen4 系統（`model_type` が `qwen4`、`qwen4_moe`、`qwen4_moe_text`、`qwen4_moe_vision`、`qwen4_exp`、`qwen4_exp_text` のいずれか）に限り省略時既定を `1.5` とし（`--default-presence-penalty` でサーバー全体を上書き可能）、その他のモデル系統は `0.0` とする。リクエストで `presence_penalty: 0.0` を明示指定した場合は常に `0.0` を尊重する。

- **数理定義**: 当該リクエストで既に生成されたトークン集合 $G$（プロンプトトークンは含めない）に 1 回以上出現したトークン $t \in G$ に対し、サンプリング前のロジットを $\text{logit}[t] \leftarrow \text{logit}[t] - \text{presence\_penalty}$ と更新する。正の値は再利用を抑止し、負の値は再利用を促進する。同一トークンが複数回生成されても減算は 1 回のみであり、既に `-INFINITY`（token bitmask や禁止バイアス）の要素は `-INFINITY` のまま維持する。
- **適用順**: `token_bitmask` → `logit_bias` → `presence_penalty` → `ja_langmix_guard` → `temperature` / `top_k` / `top_p` / `min_p` の順に適用する。
- **ゼロオーバーヘッド既定経路**: バッチ内に `presence_penalty != 0.0` の要求がない場合、ビットセット用 VRAM 確保、H2D 転送、追加カーネル起動のいずれも一切行わず、`head_screen`・`SHELF_TP_ARGMAX`・HIP Graph キャッシュキーも未変更のままである。
- **GPU スロット管理と HIP Graph / 投機 / 並列対応**:
  - `Executor` は `presence_penalty != 0.0` の初回バッチで `max_sequences × ceil(vocab_size / 32)` の固定アドレス GPU ビットセット（1 スロット約 31 KiB）を遅延確保し、`RequestHandle::generation` の変化を検知してスロット再利用・キャンセル・prefix cache 復元時に自動でゼロ初期化する。
  - 各ステップの Graph 実行前に、未反映の新規確定トークンのみを `mark_presence_tokens_impl` で差分更新し、Graph 内では固定アドレスのビットセットから `apply_presence_penalty_impl`（ビットセットワード走査）で対象トークンのみを更新する。`GraphCacheSlot::has_presence_penalty` および `TpSegmentGraphKey::has_presence_penalty` でキャッシュキーを分離する。
  - `presence_penalty != 0.0` を含むバッチでは、そのバッチに限り `head_screen`（LM head 候補絞り込み）と TP の `SHELF_TP_ARGMAX` 高速パスをバイパスし、全語彙ロジットに対して正確に適用する。TP では各ランクの `Executor` がホスト側の確定済みトークン列から独立して同期する。
  - MTP・DFlash2（チェーン検証／ツリー検証／逐次検証）・Online N-gram の並列検証では、確定済みビットセット $G$ に加えて、`SPEC_VERIFY` 行 $j \ge 1$ の入力トークン列（チェーンでは `token_ids[row_begin + 1 .. row_begin + j]`、ツリーでは `tree_row_parent` の非ルート祖先列）のうち $G$ 未登録かつ重複しないトークンにも 1 回だけペナルティを適用し、非投機 AR デコードと同じロジット意味論を保つ。次のステップでビットセットに追加するのは、受理トークンとターゲットが確定した補正・ボーナストークンである。並列検証と単一行デコードでターゲットのロジットに数値差がある場合、同じ補正を適用しても選択する ID が異なることがある。

## 思考終了後のサンプリング

`post_thinking` を指定すると、思考終了トークンの次のトークンから回答用の
`temperature`、`top_p`、`min_p`、`presence_penalty`、`top_k` を使用する。省略した項目はベース設定を引き継ぐ。
`seed` は要求全体で共通とし、日本語ガードにはその時点の `langmix_guard_flags` を渡す。
`presence_penalty` の対象となる生成済みトークン集合は思考領域と回答領域を通じて要求全体で共有し、フェーズ切替時に適用係数のみを切り替える。

`shelf-server` でサーバー既定の非ゼロ `presence_penalty`（Qwen4 既定 `1.5` や `--default-presence-penalty` 指定）が適用され、かつ thinking が有効でクライアントが `presence_penalty` および `post_thinking.presence_penalty` を明示指定していない場合、サーバーは自動的に `post_thinking.presence_penalty = 0.0` を設定する。これにより思考領域内の過思考ループを抑止しつつ、回答フェーズでの数式記号・変数・コード識別子の再利用を阻害しない。クライアントが `presence_penalty` または `post_thinking.presence_penalty` を明示指定した場合は通常の継承・上書き規則に従う。

開始時の設定はプロンプト内の最後の思考タグで決まる。終了タグなら最初の生成トークンから
回答用の設定を使う。開始タグの場合とタグがない場合はベース設定で始める。
生成中に終了タグが確定すると回答用に切り替わり、開始タグが再び確定するとベース設定に戻る。
通常デコードおよび投機デコード（MTP / DFlash2 / Online N-gram）の思考予算による `hard` 終了または `soft_close` 注入で末尾の終了タグが確定した場合も、次のトークンから回答用の設定を使う。

DFlash2、MTP、Online N-gram は要求ごとに現在のフェーズを保持する。一括検証では
受理列を最初のフェーズ境界までに切り詰めてから KV とモデル状態を確定する。
逐次検証ではその境界を次の入力として保持し、同じ要求の後続行を実行する前にラウンドを終える。
棄却されたドラフトはフェーズを変更しない。

未指定時はプロンプトのタグ走査を省略し、既存のサンプリング設定を使う。
この機能はデバイス側のパラメータ配置とカーネルを共有する。
フェーズ間で greedy と stochastic を切り替える場合や `top_k` を変える場合は、
サンプリング経路に応じて別の HIP Graph が必要になることがある。
