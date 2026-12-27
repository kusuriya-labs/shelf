# Prefix Cache

prefix cache は `shelf-compute` の runtime が所有する GPU-resident cache である。
radix tree 上の page 単位で、prefix の paged KV は active KV pool の page を共有して
保持し、running state（GDN / QSA / PLE / DFlash2 ring）は checkpoint として
pinned host memory に保持する。`ContinuousBatcher` が request の
admission / prefill / decode / 出力末尾で lookup・restore・save を行う。
共有 prefix への extension と multi-turn の会話で prefill を省略する。

## Mistral 5

Mistral 5 では `Executor` の `SlotPagePool` が DCP のランク別ページ表と圧縮 radix 木を管理する。主層と MTP の MQA KV・DSA の K とスケールには同じ物理ページ番号を使う。入力末尾までの完全なページと指定間隔の境界で保存し、次の入力より短い最長のチェックポイントから再開する。最後の 1 トークン以上はロジットの計算に使う。全位置のロジットを要求した場合と入力が系列長の上限に達した場合は状態を初期化して全体を処理する。

[画像付き入力](server_status.md#mistral-5-vision-と-stdio-ペイロード契約)では同じ ID 列でも画像の内容が異なり得るため、検索と保存をともに省略する。他の要求が保存したテキストのチェックポイントは保持する。

ホストには各ランクの GDP の FP32 再帰状態と BF16 の Q・K・V 畳み込み履歴、RotG4 のスロット別先頭保護領域、MTP 使用時は最後の主層の隠れ状態を保存する。転送はランクごとのストリームで完了を確認してから公開する。同じトークン列・位置の状態が残っているときは最終利用時刻だけを更新する。容量上限による削除時は、同じサイズのホスト領域を次の保存に再利用する。MTP の位置 `P-1` は次の入力 ID `tokens[P]` に依存する。保存時にこの ID がない場合や分岐で変わった場合は、共有中の末尾 1 ページを複製し、隠れ状態と新しい ID からその行を再計算する。入力末尾から投機を開始するスロットも同じ規則で書き込み先を分ける。

予約判定は共有による節約を見込まず、各要求の最大長をランクごとに合計する。ページ不足時は古いチェックポイントから参照を外し、実行中のスロットを含む最後の参照が外れた時点でページを返す。保持件数とホスト予算の両方で LRU を適用し、状態のほかトークン列とページ番号も計上する。再設定と終了時には全件を破棄する。

以下は共通ランタイムの方式を説明する。

## strategy

`--prefix-cache-strategy` が entry の管理方式を選ぶ。KV の保存形式（`PrefixKVStore` の
radix tree / page 共有）と family state の保存・復元は共通である。

- `radix`（既定）: prefix ごとに entry を作り、保持ポリシー（`--prefix-cache-policy`、既定 `geometric`）に従って管理する。
  save 点は 3 種類である（[save](#save)）。
- `slot`: request ごとに固定 slot を予約し、**1 slot に付き entry 1 個**だけを保持する。
  保存位置は入力末尾の直前の page 境界
  `align_down(input_len - 1, --page-tokens)` の 1 点だけである。scheduler は prefill を
  この位置で区切るため、state はその位置で確定する。出力末尾は保存しない（rolling
  capture も使わない）。slot 数は `--max-concurrent-requests`、checkpoint slot は
  `slot + 1`（更新中の旧 entry を保持するため）を確保する。
  eviction は slot 単位の LRU で、更新は「新しい entry を保存してから旧 entry を解放」の
  順に行い、保存に失敗した場合は旧 entry を残す。

slot は、エージェントが同じ会話を延長し続ける workload（自分の prefix を何度も再利用する）
に向く。radix は、複数 request が先頭の system prompt だけを共有する workload に向く。

## Radix tree

- node は KV page（`--page-tokens` の既定 16 token）単位の token edge を保持する。
  入力末尾の端数 page は tree に保持しない。
- edge は `edge_tokens` / `edge_pages` の path compression である。
  insert で既存 edge の中間まで一致した場合は node split して分岐点を作る。
- page は entry 単位の refcount で管理する。restore 中の page は refcount が
  増えるため eviction の対象外になる。
- entry は radix node ごとに 1 つずつ対応し、page 揃え後の position と
  checkpoint slot を持つ。

## KV page sharing

KV は model-independent な `shelf::inference::prefix::PrefixKVStore` が管理する。
store は `PagedKVPool` の物理 page を refcount 付きで共有し、shadow KV pool を持たない。

- save は active sequence の page ID を radix entry に登録するだけで、D2D copy をしない。
- restore は entry の page ID を新しい sequence の block table に map するだけで、
  D2D copy をしない。
- page は sequence 参照と cache 参照の両方を持ち、どちらも 0 になったときだけ free list に戻る。
- cache は KV pool の全 page を追跡できる。cache 専用の VRAM 予約は存在しない。
- 物理 page が不足した場合、`PagedKVPool` は cache の reclaimer を呼び、
  LRU entry を evict して page を返却する。

## checkpoint store

KV 以外の running state は `FamilyPrefixState`が管理する。

- 対象は GDN state と DFlash2 drafter ring（Qwen3.5 / 3.8）、および GDN state、
  QSA key state、PLE conv state（Qwen4Exp）。PLE の n-gram history は state では
  なく token 列から作るため、restore 時に `Executor::external_prefix_restore` が
  復元 prefix の token を family adapter へ渡し、history を再 seed する（TP では
  `TpBatchHook::on_prefix_restored` が全 rank へ配る）。
- checkpoint slot は pinned host memory に確保する（`hipHostMalloc`）。
  slot 数は `--prefix-cache-checkpoints`、1 slot は全 rank 分の
  GDN conv history / recurrent state + QSA state + PLE conv state + ring である。
  TP でも各 rank の shard をまとめて 1 slot に入る。
- save は active slot から checkpoint slot への D2H copy、restore は H2D copy である。
- `SHELF_GDN_PREFIX_STATE_DTYPE=int8` では、各 rank の GDN 再帰状態を GPU 上で
  value 軸の行ごとに対称量子化する。転送する配列は行ごとの FP32 絶対最大値、続いて
  行優先の符号付き 8 ビット値（−127～127）である。非有限値は 0 として扱い、全要素が
  0 の行の絶対最大値は 0 とする。復元は rank の stream 上で FP32 に展開する。
  圧縮転送用の GPU 作業領域（圧縮後の再帰状態と同じサイズ）は初回転送時に rank ごとに確保して再利用し、イベントで stream 間の順序を保ち、`shutdown` 時に解放する。
  GPU の一時キャプチャは元の精度で保持する。畳み込み履歴、QSA、PLE、ring は同じ形式で転送する。
- 単一 rank の kv-tier では FP32 のヘッダーは version 1、INT8 は version 2 である。
  状態と KV ページの名前空間は保存形式ごとに分ける。INT8 モードでも INT8 側で状態が
  ヒットしない場合は以前の FP32 エントリを検索して復元する（INT8 ヒット時や L1 完全一致時は
  不要な再検索を行わない）。`lookup_prefix` で算出したチャンクキー列は `restore_from_tier` へ
  引き継ぎ、復元時の再ハッシュを省略する。L3 から多数の KV ページを読むときは、
  4 KiB にそろえた各ページがステージング領域と L2 の容量に収まる単位で読み出す。
- rolling capture は GDN、PLE、QSA の部分ブロック（`partial`）とカウンタを
  ページ境界で GPU 上に退避する。通常の decode と prefill のインライン capture は
  同じ状態を保存する。capture slot 数は `--max-concurrent-requests`（slot 方式では 0）である。
- QSA の確定済みキー（`pooled`）は各 rank の active slot に追記する。checkpoint を
  保存するときは、同じ要求がその slot を所有している間に、各層の先頭から
  `min(max_blocks, boundary / compress_ratio)` ブロックを rank の stream でホストに転送する。
  除算は切り捨てで、端数は境界時点の部分ブロックとカウンタから再開する。
  投機検証で棄却された行は確定済みの境界より後ろにあり、再実行で上書きできる。
- 復元は保存位置までのブロックだけを同じ層間隔で GPU に戻す。
  ホスト上の各層は `max_blocks` 分の固定長で、KV tier への書き出し時は未使用の末尾をゼロにする。
- entry 用 checkpoint slot が不足すると、LRU entry を evict して slot を回収する。

arena の予約に入るのは capture slot 分だけであり、checkpoint 本体は host memory を
使う。したがって `--prefix-cache-checkpoints` を増やしても VRAM は増えず、
`--max-concurrent-requests` を増やしたときだけ capture slot が増える。

## retention policy と eviction

`--prefix-cache-policy` が `radix` 戦略時のチェックポイント保持と追い出し優先順位を決める（`slot` 戦略は固定 1-entry-per-slot 管理のため影響を受けない）。

- `geometric`（既定・`GeometricBackoff`）:
  - 同一枝の先端（`tip`）が伸びて新しい checkpoint が保存された際、各スケール $S = \text{interval} \times 2^k$ の先端バケットおよび直前バケットの最も浅い checkpoint と `tip` だけを保持し、それ以外の過去の中間 checkpoint を即座に間引く（`entries_pruned` に計上）。
  - 等間隔で保存し、容量追い出しがない単一枝の保持数はコンテキスト長の対数で増える。既定の `interval=4096` で `512Ki / 1Mi / 2Mi` に達した時点の自動算定の目安はそれぞれ 9 / 10 / 11 枠。実際の再 prefill 長は、保存に成功した境界と復元可能な先祖の位置で決まる。
  - **先端・最新プロンプト末尾・共通分岐点保護**: 誘導 checkpoint 木上で複数の生きた枝が分岐するノード（子 checkpoint 数 $\ge 2$）、最頻 hit で pin されたノード、各セッションの最新先端（子 checkpoint 数 $0$）、および各枝の最新プロンプト末尾（`prompt_end`）は幾何間引きから保護する。同一枝で新しいプロンプト末尾が保存されると祖先の `prompt_end` 保護は新しい末尾へ引き継がれ、枝を伸ばしたときの間引きは最も近い共通分岐点で止めて兄弟枝も利用する祖先を保持する。
- `tip-only`: 共有分岐点・pin されたノード以外の過去 checkpoint を間引き、各枝の最新先端だけを保持する。
- `keep-all`: 幾何間引きを行わず、従来の単純 LRU + 単一 pin 追い出しを行う（比較・切り分け用）。

グローバル枠満杯時の eviction 優先順位:

- `geometric` / `tip-only` では、checkpoint slot 不足時にまず保存対象の同一枝上で間引き予定の過去中間 checkpoint を回収し（ただし `prompt_end` は新しい `prompt_end` 保存時のみ置換回収対象とする）、該当がなければ **Tier 0（`prompt_end` 以外の過去の中間 checkpoint）→ Tier 1（非 pin 先端および `prompt_end`）→ Tier 2（非 pin 共通分岐点）→ Tier 3（pin 済み）** の順に LRU 追い出しを行う。長文 prefill の途中保存が他セッションの最新先端や共有システムプロンプトを追い出すスラッシングを防ぐ。
- prefix cache は page quota を持たない。KV pool の page を active request と共有し、
  物理 page が不足したら `PagedKVPool` の reclaimer が
  `PrefixKVStore::reclaim_pages` を呼ぶ。
- `reclaim_pages` は entry を持たない refcount 0 の leaf node を削除し、
  それでも不足すれば物理ページを即座に回収できる非 pin 先端（`keep-all` では LRU）から entry を evict する。
- save は page を新規 allocate しない。したがって容量不足で save を fail-closed にはしない。

### pin

entry は lookup で hit した回数を数え、最も hit された entry を pin する
（同数なら position が小さい方）。pin した entry は LRU の victim にしない。
`--prefix-cache-checkpoints` が 2 以下のときは pin しない（pin が slot を
1 個占有すると entry が 1 個しか残らないため）。pin 以外が無い場合は
pin した entry も evict する。

## hit / restore

`lookup(tokens, max_position)` は radix walk で page 単位の最長一致 M を求め、
`position <= max_position` を満たす最深の entry を返す。walk は
`position > max_position` に達した時点で打ち切る。

`ContinuousBatcher` は request admission 時に
`max_position = input_len - 1` で lookup する。この 1 token の余白は、復元位置の
最初のサンプル forward を残すためである。したがって入力長に一致する entry は
それより長い入力の extension では使われるが、同一入力の再実行では 1 page 手前の
entry にフォールバックする。

入力境界の entry は、次の request の input が同じ token 列で延長される限り一致する。
出力末尾の entry は、client が返した assistant メッセージを再レンダリングした token 列が
生成時の raw token 列と一致する場合だけ一致する。reasoning の trim、answer の lstrip、
強制 close の挿入などでテキストが正規化されると、出力末尾の entry は使われず、
入力境界の entry まで戻る。

restore は entry の KV page を新規 sequence の block table に map し（copy なし）、
family adapter が GDN / QSA / ring などの state を active slot へ復元する。
restore 後の token 数は `done.restored_tokens` に入る。

## save

save は page 揃え位置でのみ発生する。radix では次の位置を保存する。

- 分岐点: lookup が返した一致ページの末端が復元位置より先、かつ入力末尾より手前にあり、
  最小保存長を満たす場合、その位置で prefill を区切る。同じ prefix に別の suffix を
  続ける次の要求がここから復元できる。MTP でも target と drafter を対で保存する。
- 入力末尾の直前の page 境界（tail）: `align_down(input_len - 1, page_tokens)`。
  同一入力の再実行を restore できるようにするための点である。
  radix かつ capture slot がある場合（`capture_slots > 0`）、scheduler はこの位置で
  prefill チャンクを分割せず一括実行し、`Executor` の `ExecuteBatchOptions::prefix_capture`
  （`PrefixBoundaryCapturePlan`）を用いて状態更新オペレーション
  （`STATEFUL_CAUSAL_CONV1D`・`GDN_RECURRENCE`・`QSA_KEY_CACHE`・`PLE_CONV`）のみ
  境界前後の 2 相で実行する。各相では状態を更新する 1 演算までを実行範囲とし、
  後続の SiLU や正規化との融合は範囲外になる。相の間で層ごとに capture slot へ D2D コピーし、
  `save_captured_boundary` で保存する。射影・正規化・RoPE・KV 書込み・Attention は
  1 チャンク分のバッチ全体で 1 回のみ実行される。
  `capture_slots == 0` または slot 方式では、scheduler がこの位置でチャンクを区切り
  `save_input_boundary` / `save_slot_boundary` で保存する。
- 入力末尾（input end）: sequence position が入力長と一致し、page 揃えである場合。
  同じ prompt を延長する request の restore 点になる。
- 境界ヒント（`prefix_cache_save_hint`）: Radix モード時に JSONL の `prefix_cache_save_hint` が
  指定され、`page_tokens` 切り下げ位置が `min_prefix_tokens` 以上かつ復元位置より先・入力末尾より手前の場合、
  その位置で prefill を区切って保存する（`shelf-server` は先頭 `system`/`developer` + `tools` 末尾を送る）。
- 定期 checkpoint: 直前の save から `--prefix-cache-save-interval`（既定 4096）以上
  進んだ chunk 末端。分岐位置が入力末尾から遠い会話の再読みを短くする。
  prefill chunk 末端でしか作らないため、間隔は下限として働く。restore 位置が
  間隔の倍数でなくても発火する。`0` を指定すると定期 checkpoint を作らない。

`capture_slots == 0` かつ通常の radix で出力上限が 1 token 以下の場合、既存の entry から
復元して新しい枝に進む要求では、ページに揃わない入力の tail 分割を見送る。
枝の再利用は「復元した entry と次の 1 ページ」の指紋を直近の 64 枠で判定し、
同じ枝が再び現れた場合に tail を保存する。
指紋は保存の要否だけに使い、復元時の token 照合や state の位置判定には使わない。

decode では最終 prefill の完了時に capture を開始し、各 step 後に position が
page 境界を新しく通過するたびに family state を capture slot へ copy する。
出力末尾は EOS / `max_new_tokens` で終了し、capture 位置が最終 page 境界と一致するとき、
`sequence.position` が commit 済みの token 列を `save_output_tail` で entry 化する。
cancel などで境界が一致しない場合は capture を解放して保存しない。
通常生成で出力上限が 1 token 以下の場合は decode がなく、rolling capture を開始しない。

save の失敗で entry を作らない場合も、既存 entry は残す。`min_prefix_tokens`（64）未満は
保存しない。

## options

option の一覧と既定値は [../user/compute.md](../user/compute.md) の options を正本とする。
`--prefix-cache` は ON/OFF のみで、KV 容量は指定しない。
`--prefix-cache-checkpoints` は host memory に保持する checkpoint 数を決める
（既定 `auto`、明示指定 `1..65535`）。`auto` ではモデルの 1 slot あたりの実測バイト数
（全 rank の GDN / QSA / PLE + `spec_ring_bytes`、`SHELF_GDN_PREFIX_STATE_DTYPE=int8` 圧縮も反映）と
`want = max_concurrent_requests × (held_per_seq + 1)`（最小実用目標 `max(16, want)`）を計算し、
利用可能ホスト RAM の 12.5% を目安とし、予算に 8 枠が収まらない場合は 8 枠を目指す。
16 GiB と空き容量から求めた上限を優先し、1 枠も収まらない場合は初期化エラーを返す。
`MemAvailable` が得られない場合は `MemTotal` または `sysconf` の物理 RAM の 75% を使い、両方とも取得できない場合は 16 GiB を利用可能量とする。
全ランク合計の状態サイズが 0 の場合、ホスト状態バッファの確保は不要である。KV tier 使用時は既存の保存形式と互換の 1 バイトを各空スロットに持つ。
保存間隔が 0 のときは定期保存を停止し、`geometric` は入力境界などの間引きに既定間隔を使う。`stats.prefix.pruned` は幾何間引きおよび `tip-only` による間引き件数を示す。
capture slot 数は `--max-concurrent-requests` から決まり、CLI では指定しない
（slot strategy は 0）。
`--prefix-cache-policy` は保持ポリシーを `geometric`（既定）/ `keep-all` / `tip-only` から選ぶ。
`--prefix-cache-save-interval` は定期 checkpoint の間隔を決める（既定 4096）。
短くすると分岐からの再 prefill は減るが、checkpoint の生成数と copy が増える。

作成に失敗したときは compute の初期化エラーを返す。
`--serve-stdio` の stdout（JSONL protocol）には混ぜない。

## protocol

`ping` の応答:

```json
{
  "event": "pong",
  "protocol_version": 1,
  "capabilities": {
    "prefix_cache": true,
    "prefix_cache_checkpoints": 32,
    "prefix_cache_checkpoints_auto": true,
    "prefix_cache_policy": "geometric",
    "prefix_cache_host_bytes": 2516582400
  }
}
```

`capabilities.prefix_cache` は `PrefixCache::create` の成功時のみ `true` である。
`capabilities` は map であり、将来の capability はここへ追加する。
未知の key は client が無視してよい。

`stats` の応答には `prefix` object が入る。`enabled`、`reuse_slots`（slot strategy の
slot 数、radix では 0）、`entries`、`saves`、`hits`、`misses`、`restores`、`evictions`。

`generate` の `prefix_cache_checkpoint_position` は `0` のみ受理する。
非 `0` は `event=error` / `code=invalid_argument` で拒否し、silent ignore はしない。
prefix の再利用位置は compute 側の radix lookup に一元化されており、
server は `prefix_cache_checkpoint_position = 0` を送る。この validation は serve protocol 境界で行い、
Qwen runtime や GPU へこの値は渡さない。
任意の `prefix_cache_save_hint`（uint32、既定 `0`）を指定すると、Radix モードの prefill 中に
入力長未満の正の位置をページ境界へ切り下げ、保存候補に加える。負数、入力長以上の正の値、整数以外は拒否する。
分岐点・入力末尾直前の境界と一致するときは一度だけ保存する。DFlash2 の次チャンクの先読みと実行には同じ境界を使う。
サーバーは結合したシステム指示、順序を保ったツール定義、テンプレート設定の SHA-256 をキーとして最大 64 件の境界を保持し、再利用時は該当する全トークンの SHA-256 も照合する。
このヒントは復元するエントリーの選択には使わない。

`done` event:

```json
{
  "event": "done",
  "request_id": 1,
  "generated_ids": [...],
  "finish_reason": "stop",
  "prompt_tokens": 123,
  "prefill_tokens": 45,
  "restored_tokens": 78,
  "cache_checkpoint_tokens": 0
}
```

`restored_tokens` は restore された token 数の実値、
`prefill_tokens` は `input - restored_tokens`、
`cache_checkpoint_tokens` は常に `0` である。

## 既知の制限

- KV page sharing は Tensor Parallel の rank shards に対応する。
- 物理 page が枯渇したときは LRU entry を evict する。
- RotG4 Sink-16 の保護枠が埋まると、新しい先頭ページは量子化本体で推論を継続する。この状態で計算した系列はチェックポイントへの保存を見送り、同じトークン列の FP16 保護ページと再帰状態が混在することを防ぐ。
- checkpoint は pinned host memory を `--prefix-cache-checkpoints × 1 slot` 分だけ
  起動時に確保する。slot 1 個は GDN 48 layer の 27B で約 75 MiB（DFlash2 の ring を
  含めると約 115 MiB）。16 個で 1.2 GiB / 1.8 GiB、32 個で 2.3 GiB / 3.6 GiB。
- slot strategy は reuse slot 数 + 1 個の checkpoint を確保し、capture slot を持たない。

## DFlash2 経路

DFlash2 も通常 decode と同じ `ContinuousBatcher` の `prefix_*` ヘルパを通る。entry には
paged KV と GDN state に加えて drafter の `DFlash2ContextState` ring（
`SpecRingRef` / `SpecRingOut`）を保存する。ring は model-specific state であり、
checkpoint slot の末尾に置く。generic な `PrefixKVStore` は
entry ごとの opaque payload だけを持ち、ring の意味を知らない。
restore では ring も復元し、`dflash2_spec_prefill` は残り suffix のみを prefill する
（`prefix_tokens` 引数）。ring を保存できないときは suffix prefill が長くなるだけで、
挙動は正しい。

restore / save の入力は次のとおりである。

- admission の restore は request の `DFlash2ContextState` を先に作成し、
  `SpecRingOut` に ring buffer を渡す。restore 後の `length` / `next_position` が
  ring の状態になる。
- 出力末尾の save（`prefix_finish_capture`）は request の ring を `SpecRingRef` として
  渡す。ring は commit-only であり `sequence.position` と常に一致する。
- 単一 GPU で追加の QSA / PLE state がない場合、radix の rolling capture は
  ページをまたいで提案・検証できる。受理経路が境界を通過すると、GDN の compact log を
  境界まで反映し、その行の conv 履歴と recurrent state を保存してから残りの受理行を反映する。
  tree verify では受理経路上の行を使う。最終位置が境界と一致した場合は request の終了処理前に
  その状態を保存する。TP または QSA / PLE state を使う場合は境界までで検証を区切る。
- output tail の entry は page 揃えした position の prefix である。ring の
  `length` / `next_position` は **entry position へ clamp して** 保存する
  radix 用の物理 ring は、境界後に最大 `page_tokens - 1` 行巻き戻せる容量を持つ。
  追加行数は系列長が sliding window を超える分までとし、attention の可視長は sliding window に保つ。
- DFlash2 の prefill は `--max-num-batched-tokens` の chunk で進む。radix かつ
  `capture_slots > 0` の場合、`dflash2_spec_prefill` は target 本体の prefill を
  `tail` 境界で分割せず一括実行し（`prefix_capture` で family state を境界保存）、
  `dflash2_append_target_taps` のみを `tail` 前後で分けて実行して
  `on_tail_captured` により `tail` 時点の drafter ring を `save_captured_boundary` へ
  渡す。chunk 末端の callback も `input_end` 等を保存する。
- 入力境界の entry は assistant の再レンダリングに依存しないため、強制 close や
  trim で出力末尾の token 列が変わる場合でも restore できる。
- DFlash2 request は **ring を持つ entry だけ** を restore する。`lookup` は entry の
  ring 情報（`PrefixHit::ring_length` / `ring_next_position`）を返し、
  `ring_covers_state()`（`ring_length != 0` かつ `ring_next_position == state_position`）を
  満たさない entry は restore せず full prefill する。ring は DFlash2 request の
  save だけが作るため、通常 decode が作った entry は DFlash2 では restore されない。

### spec ring pool

drafter ring の保存先は `PrefixCacheConfig::spec_ring_bytes` で指定する。

- 1 checkpoint slot の ring 領域は `spec_ring_bytes`（K と V の合計）である。
  compute は DFlash2 有効時に `DFlash2Config::context_ring_bytes()`
  （`2 × num_hidden_layers × ring_capacity() × attention_kv_rows() × 2` bytes。
  27B では 40 MiB）を渡す。
- ring 領域は checkpoint slot の host memory に含まれる。ring を保存できなかった
  entry も KV page と family state は保存する。その entry は DFlash2 request からは
  restore されない（`ring_covers_state()` を満たさないため full prefill に戻る）が、
  非 DFlash2 request からは restore できる。ring の失敗で entry 自体を捨てない。
- `spec_ring_bytes == 0`（既定）のときは ring 領域を確保しない。ring を渡した save は
  `invalid_argument` で失敗し、ring を持たない entry になるため DFlash2 の restore は
  起きない。compute は DFlash2 有効時に必ず設定する。

## kv-tier 連携（オプショナル L2 RAM / L3 NVMe オフロード）

`-DSHELF_ENABLE_KV_TIER=ON -DSHELF_KV_TIER_DIR=<path>` 指定時のみ、外部 Rust クレート `kv-tier`（`target/release/libkv_tier.a` / `include/kv_tier.h`）を `shelf_runtime` へリンクし、`SHELF_HAS_KV_TIER=1` を定義する。既定の `OFF` では外部 Rust 依存をリンクせず、`KvTierAdapter::is_compiled_in()` は `false` を返す。

### `ColdPageCodec`

実装は `include/shelf/inference/state/cold_page_codec.h`・`src/shelf/inference/state/cold_page_codec.hip`（`shelf_inference_state`）。

- `PagedKVPool` の Layer-Major 配置（`k_pool` / `v_pool`、FP8 時は `k_scale_pool` / `v_scale_pool` を含む）と、1 論理ページ単位の連続バイト列（Page-First）を相互変換する HIP カーネル `cold_page_transfer_kernel<kPack>` を提供する。
- `BF16`・`FP8_E4M3`・`ROTG4` の量子化本体を転送する。RotG4 は `SinkStorage::Separate` で量子化本体だけをページ単位で転送し、先頭 16 トークンの FP16 K/V は状態の末尾に保存する。保護領域はチェックポイントごとに `16 × 層数 × KV ヘッド数 × ヘッド次元 × 4` バイトを計上する。復元時は新しいページに割り当てたスロットへ書き戻す。16 バイト境界に整列したデータは `uint4` で転送する。
- `pack_pages_device` / `unpack_pages_device` / `pack_pages_to_host` / `unpack_pages_from_host` および 2 スロット非同期転送用の `pack_pages_to_host_async` / `unpack_pages_from_host_async` を提供し、内部のデバイス・ページ ID ステージング領域（2 スロット）は `shutdown()` で明示解放する。非同期 API の呼び出し側は指定ストリームで転送が完了するまでホストバッファを保持する。転送の途中でエラーが発生した場合は、投入済みの処理を同期してからエラーを返す。

### `KvTierAdapter` と `PrefixCache` 統合

実装は `include/shelf/runtime/kv_tier_adapter.h`・`src/shelf/runtime/kv_tier_adapter.cpp`・`src/shelf/runtime/prefix_cache.cpp`。

- `KvTierAdapter` は `kv_tier_handle*`（L1/L2/L3 + 連鎖 SHA-256 Radix 索引、L3 は `O_DIRECT` + `io_uring`）と再利用可能なホスト側ステージング（2 スロットの pinned host 転送バッファ最大 32 MiB/スロットおよび状態バッファ、`io_mutex_` で排他制御）を所有し、VRAM を保持しない。オフロードおよび復元では 2 スロットの pinned バッファと `ColdPageCodec` の非同期 API により L2/L3 読み書きと GPU H2D/D2H・パック／アンパックをパイプライン化する。オフロード時は L2 SLRU Protected 昇格済みページと L3 既存ページへの重複書き込みを抑止し（未昇格の L2 Probation ページのみ 2 回目のタッチで Protected 昇格）、復元時は未読チャンクと状態ブロブを RAII ピンガードで保護して分割読込中の自己追い出しを防止する。`PrefixCacheConfig::shared_kv_tier` として渡すことで、`ComputeSession` 破棄後も複数セッション間で L2/L3 ストアを共有できる。
- `lookup_prefix` は先頭チャンクの即時プローブでミス時の全チャンク再ハッシュを避け、256 チャンク単位の段階照合と単一チャンク単位の状態バックトラックで一致長とチャンクキー列を返す。
- MTP サービング（`ServeController`）で Prefix Cache が有効な場合、`mtp_admit` では同期 prefill を行わず lookup / restore のみを完了して `pending_prefill` へ積み、バッチ prefill（`mtp_prefill_step`）側で入力境界保存とドラフタウォームアップを実行する（同一ウェーブ内の L1 自己追い出しを防止）。デコード中は 16 トークンごとの `desired_k` 0 クランプおよび同期 D2H スナップショット取得を行わず、`capture_target_boundary` でターゲット側 GDN/状態のみ非同期 D2D キャプチャし、リクエスト終了時（`mtp_finish_prefix`）に `mtp_save_draft_snapshot_at_boundary`（pinned ステージング経由）で 1 回だけドラフタリングを保存する。保持件数と容量は[既定ポリシー](default_policies.md)を参照。
- ドラフタが境界の 1 行手前まで処理済みの場合は、保存した隠れ状態と今回の後続トークンで最後の行を補う。境界まで処理済みの場合、最後の行には後続の先頭トークンが含まれるため、そのトークンも一致するときだけ再利用する。欠損や不一致がある場合は入力から再計算する。
- `PrefixCache::try_restore` は、L2/L3 の読み出し時に CRC 不一致、追い出し、容量不足を検出した場合、転送を同期し、一時ページと状態スロットを解放して `false` を返す。AR と MTP は復元トークン数と階層を 0 として入力を再計算する。GPU エラーや復元先の状態を書き換えた後の失敗は呼び出し側に伝える。復元を必須とする `restore` はミスもエラーとして扱う。
- 共有 tier のページと checkpoint は、テナント、共有名前空間、KV の形状、状態サイズ、RoPE とループの設定、モデルおよびアダプターのファイル識別情報で区別する。識別にはファイルのパス、デバイス番号、inode、サイズ、変更時刻（ctime）を使うため、同じ場所で重みを置き換えた場合も新しい名前空間を使う。
- テナント分離（`KvTierTenantScope {tenant_id, shared_namespace}`）、プール形状と状態サイズから算出するレイアウト識別 `state_tag`（`compute_kv_tier_state_tag`）、`SpecRing` メタデータ（`ring_length` / `ring_next_position`）を含む `StateBlob` ヘッダ直列化、および RAII ガードによるリース即時解放を備える。
- `PrefixCacheConfig` の `kv_tier_dir` / `kv_tier_l2_bytes` / `kv_tier_l3_bytes`（CLI: `--kv-tier-dir` / `--kv-tier-l2-mib` / `--kv-tier-l3-mib`、既定無効）または `shared_kv_tier` が有効なとき、checkpoint 保存時に `offload_checkpoint` で L2/L3 へ退避し（失敗時はホットキャッシュを阻害しない fail-open）、ホットキャッシュミス時は `lookup_prefix` → `restore_from_tier` で KV ページとハイブリッド状態（GDN / DFlash2 ring 等）を復元する。
- **RotG4 L2 ホスト KV オフロード（`kv_pool_.is_tiered()`）との同時運用**:
  - `PagedKVPool` が統一ページ ID 空間（`[0, vram_num_pages)` = VRAM、`[vram_num_pages, total_num_pages)` = Host L2）で動作している場合でも、定期保存（`save_interval`）、境界保存、出力末尾保存を利用できる。外部ストア（`--kv-tier-dir`）への退避と復元は単一 GPU に限る。TP の複数ランクで共有するのは実行中の KV プールと連携するプレフィックス索引である。
  - `PrefixKVStore` は階層 KV のときだけランクごとの逆引きリスト（`phys_head_` / `logical_next_`）と `page_migrator_` コールバックを `PagedKVPool` へ登録する。アクティブ要求の拡張時（`reserve_sequence_append`）に Prefix Cache 参照中の VRAM ページ（`cache_refs > 0`, `seq_refs == 1`）が Host L2 へ退避された場合、`migrate_active_cache_refs` がキャッシュ参照と Radix 索引を新しいホストページ ID へ張り替える。リストの先頭は定数時間で見つかり、更新時間はその物理ページを参照する論理ページ数に比例する。複数要求で共有中（`seq_refs > 1`）のページは兄弟の `block_table` を壊さないよう退避をスキップする。
  - 新規要求や投機リング（MTP / DFlash2 `ring_blocks`）で空き VRAM が不足した場合は、`demote_cached_vram_pages` がキャッシュ専用 VRAM ページ（`seq_refs == 0, cache_refs > 0`）を Prefix Cache エントリごと破棄せず Host L2 へ降格させて VRAM を確保する。Host L2 枯渇時は `KVReclaimTarget::Host` を指定して 使用中でないホストページを含む経路から回収する。同じ経路にある VRAM ページも解放される場合がある。
  - `ColdPageCodec` と DFlash2/N-gram の `gather_spec_kv_path` はページ ID の閾値（`vram_num_pages`）で VRAM 側・Host L2 側のポインタおよび層ストライドを切り替え、Host 宛書込後に `host_page_epoch` を更新・同期する。`restore_from_tier` は階層プール有効時に先頭 Sink と末尾ホットページを VRAM へ、中間ページを直接 Host L2 へ配置して復元する。複数 GPU のホットキャッシュ復元時は `PrefixSequenceAdapter` がランクごとのデバイスコンテキスト（`ScopedDevice`）とストリームへ切り替えて操作する。
- `PrefixCacheStats` に `tier_offloads` / `tier_hits` / `tier_restores` を記録し、`PrefixCache::drain_tier_l2_to_l3()` / `kv_tier_stats()` を公開する。標準入出力の `stats` は外部ストアが有効なときに `kv.active_leases` と `kv.crc_failures` を返す。実機 L3 復元 E2E 検証の詳細は [../research/20261202/kv_tier_shelf_adapter_e2e.md](../research/20261202/kv_tier_shelf_adapter_e2e.md) を参照。

## 検証

`tests/unit/test_prefix_cache.hip` が radix tree、page 共有、checkpoint の save / restore、
eviction、pin、slot、ring を GPU 上で固定する。
`tests/unit/test_prefix_cache_batcher.hip` が 1 chunk に収まる prompt でも tail が
保存され、次の request が restore することを固定する。
`tests/unit/test_a302_tp_l2_prefix_cpu.cpp`（`cpu;required`）と `tests/unit/test_a302_tiered_prefix_gpu.hip`（`gpu1;required`）が、TP 階層 KV メモリ計画・Host RAM 安全ガード・`ColdPageCodec` 混在ページ転送・アクティブ/アイドル VRAM→Host マイグレーション・共有分岐/ロールバック・2 ランク移行・L2/L3 階層復元と `leases=0` を固定する。
`tests/unit/test_kv_tier_adapter.cpp`（`cpu;required`）、`tests/unit/test_cold_page_codec.hip`（`gpu1;required`）、および `tests/unit/test_kv_tier_e2e.hip`（`SHELF_ENABLE_KV_TIER=ON` 時 `gpu1;optional;external_files`）が `kv-tier` アダプタと `ColdPageCodec` の契約を固定する。
セッション間の L3 復元試験では、キャッシュ無効時と保存時で入力の分割位置をそろえる。プレフィックスを余りなく処理できるページ単位のチャンク幅を選び、最後の 16 トークンを別に処理する。入力の分割に伴う数値差を切り分けた上で、キャッシュ無効時と L1、L1 と L2、L1 と別セッションの L3 の間で、先頭のロジットのビット列と全生成 ID の一致を確認する。
階層別プレフィックス再利用およびマルチターン負荷の再現ベンチマークは `shelf-bench kv-tier` / `shelf-bench multi-turn`（`src/apps/bench/kv_tier_common.{h,cpp}`, `kv_tier.hip`, `multi_turn.hip`、CPU 単体テスト `tests/unit/test_bench_kv_tier_multi_turn.cpp`）で提供する。
`tests/server/test_compute_prefix_contract.py` が JSONL contract を固定する。

マルチターン計測では、復元した KV ページと状態が実際に読まれた最深の階層をリクエストごとに記録する。ホット復元は L1、L2 と L3 が混在する復元は L3 として集計する。
