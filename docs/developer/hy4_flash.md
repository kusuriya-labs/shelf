# Hy4-flash の実装

Hy4 は専用の checkpoint loader と decoder を使用する。MLA・sliding attention・EXL3 線形・WMMA の Hy4 固有実装は `models/hy4_flash` に置く。radix 選択は model 非依存の `kernels/fused/detail` を共有する。checkpoint の model_type、層数、形状、量子化形式を検証してから実行する。TP=1 では attention、KV、DFly と shared expert を rank 0 に置き、routed expert を配置表に従って各 rank に置く。FP8 Engram はホストに保持し、必要行だけを取得する。GPU の一覧は ROCr の可視 device 順を使用し、`gfx1201` と実験対応の `gfx1200` を受け付ける。

expert の転送は peer access を有効にし、送信側 rank の kernel から受信側 rank の領域へ書く push を既定とする。宛先バッファの再利用と転送完了は event で順序付ける。peer access を利用できない場合は pinned host buffer を使用する。`SHELF_HY4_EP_TRANSPORT=host` で host 経由、`peer` で受信側 rank の kernel による peer 読み出しを選べる。各 rank は expert ID 順に BF16 で部分和を計算し、rank 0 が rank 順に BF16 で合算する。配置表や EP 数を変えると加算の括り方が変わり、greedy ID が変わることがある。予約時に各 rank の実空き容量と配置表を照合する。収まらない場合は `Status::unsupported` を返す。配置作成手順は[操作方法](../user/hy4_flash.md)を参照する。

`--expert-parallel` と `--tensor-parallel` で EP × TP の構成を選ぶ（`TP=1, EP=1..4`、`TP=2, EP=1..2`、`EP=1 × TP=4` に対応）。rank は `ep * tp_size + tp` の順で並ぶ。`TP=2` では配置表の値が exact EP group、`EP=1 × TP=4` では `moe_group(rank) = rank` として配置表が指定する 1 rank に各 routed expert の重み全体を配置する（実質 `Attention TP=4 + MoE EP=4`）。TP では次の matrix axis を分割する。

- N 分割: `q_b_proj`、`kv_b_proj`、`linear_gate`、Layer 0 MLP・DFly2 の `gate_proj` / `up_proj`、`lm_head`、および `TP=2` 時の expert の `gate_proj` / `up_proj`（`SHELF_HY4_DFLY_SINGLE_GPU=1` 時は DFly2 を rank 0 非分割へ切替）
- K 分割: `o_proj`、Layer 0 MLP・DFly2 の `down_proj`、および `TP=2` 時の expert の `down_proj`（`SHELF_HY4_DFLY_SINGLE_GPU=1` 時は DFly2 を rank 0 非分割へ切替）
- replicated: `q_a_proj`、`kv_a_proj_with_mqa`、indexer、router、embedding、norm、hyper-connection、`routed_expert_down_proj` / `up_proj`、`mtp_fusion.eh_proj`
- TP 内ラウンドロビン 1-rank 配置（`TP>1` 時）: `shared_experts`（各 MoE 層 `layer = 1..41` を TP グループ内の 1 rank `(layer - 1) % tp_size` のみに配置して実行）
- rank 0 専用（`TP>1` かつ `SHELF_HY4_DFLY_SINGLE_GPU=1` 指定時）: DFly2 全 5 層・`mtp_fusion`・`hidden_correction`（非分割で rank 0 のみに配置し、draft ラウンド全体を rank 0 単一 GPU の単独 HIP Graph で実行して TP collective を省き、生成した候補 ID のみを他 rank へ配信する）

モデル設定から論理射影形状を読み、変換用の `tensor_storage` はホストに保持しない。重みの index は shard ごとに tensor 名を分類した時点で解放する。非 expert 線形のビット幅は各 `.trellis` テンソルの末尾次元（`shape[2] / 16`）から動的に解決し、`linear_storage` や `quantization_config.json` にビット幅が記載されている場合は一致を検証する（非 expert 線形は 3・4・5・6 bit、`lm_head` は 6 bit、routed expert は通常 4 bit、3.5 bpw 構成では 3・4 bit を受理する）。3.5 bpw 構成では routed expert の 3 射影が同じビット幅であることを確認し、実テンソルの論理要素数と加重平均ビット幅を変換レポートと照合する。ヘッドと DFly はこの平均から除く。

N / K の分割境界は 128 要素単位に揃える。`Split::N` の `.trellis` 重みはホスト側へ複製せず strided view のまま GPU へ転送し、`Residency::upload()` では各シャードの転送完了時およびアップロード完了後に `madvise(MADV_DONTNEED)` と `posix_fadvise(POSIX_FADV_DONTNEED)` で非 Engram 重みのページキャッシュを解放するよう OS に通知する。Engram の `lookup_table` はロード時にホストメモリへ複製して保持する。attention は head を TP lane に割り当て、`learnable_sink_param` は lane ごとの head 範囲を使う。`shared_experts` の重みは TP グループごとに 1 rank が持つ。16 行以下で gate と up が同じ 3・4・5 bit のとき、所有 rank が両射影と SwiGLU を融合する。Graph と小さな eager バッチでは routed の TP 合算と同じ同期で shared の BF16 出力を配る。大きな eager prefill（256 行以上、全方向 push P2P と GPU バリアが有効）では別 stream で配信する。TP4 ではルーターの前に共有 FFN を起動し、TP2 では routed expert の計算後に起動する。TP2/EP2 の連続 Graph では、所有 rank が routed 部分和と shared 出力を同じ TP peer にまとめて送る。各 rank は FP32 の TP 部分和を加算して BF16 に丸めた値を自身と EP peer に同時に書き、EP 内で routed の値だけを合算する。各 rank は 1,536 要素の routed 部分和を所定の順で FP32 合算して BF16 に丸め、3,072 要素に射影した後に shared を一度加えて正規化する。

row-parallel 射影も FP32 で合算してから BF16 に丸める。全方向 push P2P が利用できる物理 GPU では eager の同期にシステムスコープの GPU バリアを使う。TP4 で転送元が 2 MiB を超える場合は reduce-scatter と all-gather を行う。FP32 入力を均等な 4 区間に分けられるときは、3 宛先への異なる区間の転送を一つのカーネルで実行する。整列した区間は rank 順の FP32 加算と丸めを一つのカーネルで行い、各 rank の出力へ直接書き込む。greedy argmax 時は各 rank で局所 argmax を求めて `(val, id)` 8 byte/行 のみ集約する。TP（`tp_recv`）、`lm_head` / `tp_argmax`（`lm_head_recv` 32 KiB/rank と `lm_*` event）、EP（`ep_recv`）はそれぞれ独立した受信バッファと同期 event を使う。TP lane は全 rank が attention と KV を持つため、workspace は TP 時に 1 GiB、KV と index は全 rank に確保する。TP 時の prefill チャンク上限 `tp_prefill_rows` は 4096 行である。

Attention は展開前の KV latent を用い、query と value に fold 済みの KV 射影（3・4・5・6 bit の `kv_b_proj` をロード時に FP16 へ展開）を適用する。KV レコード（294 バイト）の展開は latent の WHT-256 復元＋FWHT-128 量子化と rotary の WHT-64 復元を 1 カーネル（1 トークン = 256 スレッド）に融合して行う。Full MLA の連続 prefill（16 行以上、`heads <= 16`）は複数 query 行で KV タイルを共有しつつ causal 上三角をスキップする `QK^T` カーネルと、正規化（BF16 確率丸めを含む）と `PV` 集約を融合した単一カーネルで実行する。疎な長文 prefill で作業域に収まる場合は、チャンク内の全疎行が参照する一意トークン集合の KV 展開と query / value 射影をチャンク全体で 1 回にまとめる。SWA は窓の先頭を起点に行ごとに 16 要素ずつ値を集約し、WMMA の加算順を保つ。SWA・疎な prefill・16 行未満および Graph 実行でも正規化と `PV` 集約を 1 カーネルに融合し（16 行未満は列方向 4 分割）、中間の `probs` HBM 読み書きと独立した正規化カーネル起動を省く。線形射影の K 方向の分割数も行列の形状から決める。4 bpw の 3072 → 1536 射影は、6 行では K の各分割が使う 3 グループの符号とスケールを LDS に置く。3・4・5 bpw の共有 FFN（`3072 → 1536`）は 16 行以下で同じ入力に対する gate と up をまとめて起動し、出力回転と SwiGLU を融合する。部分和の加算順序、ゲートと up の BF16 丸め位置は個別の射影と同じである。

Prefill の固定 EXL3 射影は 256 行以上で、3・4・5・6 bit の K-major trellis を N-major の INT8 タイルへ作業域内で展開する。出力次元が 128 の倍数かつ入力・重みが整列した形状では、入力行を LDS 経由で連続ロードし重みタイルを二重バッファ先読みするタイルカーネル（`128×128` または `64×128`）のエピローグへ FWHT-128・`svh` スケール・BF16/FP32 書き出しを直接融合し、中間の FP32 部分和と別カーネルの出力回転を省く（それ以外は直接読み込みのタイルカーネルと出力回転へフォールバックする）。128 個の K 要素ごとに INT32 の積和へ入力スケールを掛ける。K 分割ごとに格子幅を掛けて FP32 に丸め、分割順に加算した後で出力回転を行う。

TP > 1 の eager 実行では、共有 expert を持つ rank が別ストリームで共有 FFN を実行する。共有 FFN の作業域の末尾より後ろを routed expert に割り当て、合流まで一時領域と出力を保護する。大きな prefill で共有出力を非同期に配信する場合は、その配信経路が共有 FFN を起動する。HIP Graph の capture 中は、各 rank の compute ストリームで routed expert に続いて共有 FFN を実行する。これにより共有 FFN の分岐に伴う内部ストリームの割り当てを避ける。

`SHELF_HY4_MOE_PERSISTENT=1` は、EP=TP=1 の 1 行 MoE で有効になる実験用の経路である。既定値は無効。共有 expert の gate/up が同じビット幅で、gate/up/down が所定形状の 3・4・5 bit の場合に使う。expert の個別計時中は従来の経路を使う。
ルーターは重みの正規化後に expert ID の昇順で書き出す。共有 expert と routed expert は、同じストリーム上で gate/up/SwiGLU と down の二段に分けて処理する。各段は固定数の CTA で出力タイルを分担する。down 完了後、各列の加重和を expert ID 順に BF16 で計算する。外側の latent 射影と hyper-connection は既存の経路を使う。

`test_hy4_graph BODY persistent` は第 1 MoE 層で選択される 16 expert と共有 expert、router、語彙射影のみを転送する。固定入力で従来経路と実験経路を直接起動および Graph 再生し、層出力とそこから求めた全語彙 logits のビット列を比較する。表示する時間には語彙射影を含めない。

Prefill MoE の routed expert は最大 2048 入力行ずつ処理する。GPU で top-16 を expert 順に並べ、rank ごとのビットマスク、expert ごとの件数と開始位置を 64 ビット prefix scan で求める。入力タイルが 512 行以下なら同じ expert への経路を最大 64 件ずつ、それを超える場合は最大 96 件ずつまとめ、LDS ステージングと重み先読みで WMMA を実行する。gate と up の入力回転は前段で融合し、gate 出力回転の BF16 書き出し、up 出力回転＋SwiGLU（上限 10.0、BF16 丸め）＋down 入力回転・INT8 量子化、down 出力回転の BF16 書き出しを各 GEMM のエピローグへ融合することで中間の FP32 部分和バッファを省く。routed expert の融合経路は checkpoint で検証した 3・4 ビットの重みを扱い、入力回転後のスケールがゼロまたは非有限のグループはゼロに量子化する。`sum_prefill` / `add_prefill` は 16 バイト整列の固定幅 1536 の行を 8 BF16 要素（`uint4`）ずつ加算し、expert ID 順と加算ごとの BF16 丸め順序を維持する。expert 内の作業行と元の加算位置の対応を GPU に保持する。push と peer では宛先に経路を持つ行の latent と、その rank の選択情報だけを転送する。戻りは push では送信側が rank 0 の領域へ直接書き、peer では rank 0 が受信側の部分和を直接読んで加算する。host 転送には方向ごとの pinned buffer と event を使う。

疎な層の Indexer は各 query の直前までに完了した 4-token グループから 511 個を選び、現在グループの causal な末尾を加える。位置 2047 までは全履歴を使う。位置 4096 以降の prefill では 16 ヘッドと 16 グループの BF16 内積を WMMA で求め、8 行以上のバッチでは 64 グループ分のキーを LDS に 1 度読み込んで最大 16 query 行で共有する。スコアの上位 16 ビットから 511 位を含む区間を決め、query と key の最大絶対値、head weight の絶対値和から求めた丸め誤差の余裕を両端に加える。この区間のスコアを scalar 経路と同じ順序で再計算してから、同点をグループ番号順に扱う radix 選択を行う。decode、verify と 6 行以下の入力は scalar 経路を使う。

EP の prefill は最大 4096 行を受け付ける。attention の一時行列は最大 1024 query 行ずつ再利用し、疎な長文では通常 64 行ずつ処理する。KV 展開をチャンク内で共有でき、各 rank の head 数が 16 以下なら、一度に最大 256 行を処理する。疎な選択結果の領域は予約長と実行できるチャンク長の小さい方に合わせて作業域内に確保する。EP の作業域は rank 0 が 2 GiB、peer が 512 MiB である。TP は `tp_prefill_rows = 4096` まで受け付け、1 GiB の作業域内でチャンク処理する。

TP の生成とバッチセッションは rank 0 を呼び出し元のスレッドで実行する。他の rank が失敗すると collective と Graph capture の待ち合わせを中断し、全 rank の終了を待ってから呼び出し元に rank 番号とエラーの内容を通知する。

Target の Graph は各 MoE 層で scatter、rank ごとの expert、合流の順に実行する。scatter と expert の完了はホスト側で event を記録し、受信側の stream が待つ。合流後は同じ作業域を次の層で再利用し、最終層では head の正規化結果を DFly2 用の state に保存する。Graph キャッシュのキーには行数、verify、2048 境界までの行数、KV のバケット、作業域の開始位置を含める。単一 DFly2 は受理した行、位置、seed、入力 ID を起動ごとに更新する。サンプリング設定は DFly2 のキャッシュキーに含める。

単一 GPU の `test_hy4_graph` は本体と DFly2 の checkpoint ディレクトリを引数に取る。42 層の計算を VRAM に収めるため、第 1 層の routed expert 重みを各層から参照する。各層の router と共有 expert、Attention、Engram、head、DFly2 は元の重みを使う。3・4 論理 rank の試験では rank ごとに stream と作業域を用意し、同じ物理 GPU 内で転送と event 同期を実行する。 `test_hy4_graph BODY DRAFT physical-tp 2` または `physical-tp 4` は 4 枚の物理 GPU に全重みを配置し、Target と DFly2 の eager・Graph の一致および capture 失敗時の復帰を照合する。

`test_hy4_graph BODY DFLY transport` は転送方式、DFly2、Graph 設定、バッチ件数による greedy ID の一致と、作業域を異なる値で埋めたときのチャンク別 logits を検査する。末尾に配置表を渡すと、可視 GPU に全重みを実配置して同じ検査を行う。`test_hy4_graph BODY DFLY upload OWNERS` は実機の配置表で重みを予約・転送し、全 payload、expert 配置・射影表、fold 済み KV 射影をホストの基準と照合する。BODY に FP8 Engram の 4 表が必要である。1 GPU で OWNERS に `-` を渡すか省略すると、上記の expert 共有による検証を行う。末尾に `INPUT_IDS CHUNK LOGITS_FILE` を追加すると、同じプロセスで初回 prefill の全 logits を保存し、eager で再実行した各層の hidden state のハッシュ、rank の PCI アドレスと重み・作業域のアドレス、初回 logits との一致を出力してからアップロード内容を照合する。

`test_hy4_graph BODY DFLY layers OWNERS INPUT_IDS LOGITS_FILE` は 1 台の GPU に各層固有の全 expert を順次転送し、指定の配置表で論理 EP を構成する。1〜32 token の入力についてチャンク間の各層出力のビット一致を検査し、全入力位置の logits を FP32 で保存する。

`tests/unit/test_hy4_flash.py` は CPU の Octave、Engram と expert 配置を検査し、`tests/unit/test_hy4_flash_quantize.py` は `tools/hy4_flash/quantize.py` の既定 5-bit 保護・除外・`--reuse-exl3` 部分再量子化・中断復帰・BF16 校正入力・各層の隠れ状態と CPU 基準の一致・出力メタデータおよび `SHA256SUMS.txt` 整合を CPU で検査する。実 checkpoint の層照合では `tools/hy4_flash/check_layer.py` で CPU 基準 fixture を作り、`test_hy4_flash_layer` に渡す。`tools/hy4_flash/check_linear.py` と `check_chain.py` は量子化線形と decoder の CPU 基準照合に使用する。本体の EXL3-INT8 量子化・部分再量子化には `tools/hy4_flash/quantize.py`（詳細契約は [quantization.md](quantization.md)）、DFly checkpoint の生成には `tools/hy4_flash/quant_dfly.py` を使う。

eager 実行では各 forward の開始時に 4 つの Engram 層の行を非同期に先読みする。`SHELF_HY4_ENGRAM_PREFETCH=0` で無効化できる。TP=1 の Graph 実行では第 0 層を起動した後、ホストで必要な Engram 行を集め、第 1 層の前に同じ stream で転送する。TP>1 の単一リクエストでは各 rank がステップ情報と 4 層分の Engram 行をまとめて転送し、全 rank の入力が揃ってから Graph を起動する。`TP>1` では 4 つの Engram 層の gather を rank 間で 1 層 1 回に分担して共有し、全 rank で同一の Engram 行を重複収集しない。Engram は既定で populate しない。`SHELF_HY4_ENGRAM_POPULATE=1` を指定すると、GPU への重み転送後に 4 表を populate する。server の既定動作は GPU への重み転送および重みページキャッシュ解放の後に Engram の mmap に `MADV_POPULATE_READ`を適用する。非ロック時は `MADV_RANDOM` を適用し、`mincore` で非常駐のページ範囲だけを再読み込みする。全表の常駐ページ数が増えている間に限り、最大 3 回まで補う。各表の常駐ページ数を記録してから request を受け付ける。`SHELF_HY4_ENGRAM_POPULATE=0` では遅延 mmap を使用する。`SHELF_HY4_ENGRAM_MLOCK=1` は全表の memlock 上限を検査し、各 mmap を `mlock` して全ページの常駐を検証する。上限不足、システムコール失敗または固定後の常駐不足は起動を失敗させる。mmap の解除時に固定も解除される。固定なしでは populate 後の常駐は保証されない。起動時間と操作方法は[利用者向け手順](../user/hy4_flash.md)を参照する。

`SHELF_HY4_PROFILE_EP=1` では request 前後の Engram 常駐ページとプロセスの page fault 数を記録する。Hy4 server の compute 起動待ちは 900 秒である。

## 複数リクエストの実行

TP=1、EP=1〜4 では、SWA 30 層の固定長リングバッファと生成履歴をスロットごとに持ち、DSA 12 層の KV（294 B/tok/layer）と圧縮 index（64 B/tok/layer、4-token グループ単位）は `kv_page_tokens = 256` の共有ページプールとスロット別 `page_table` を介して参照する。DFly2 の隠れ状態と疎な attention の選択行もスロットに対応付ける。均一な幅のバッチでは decode と verify が同じ rank 別 Graph 実装を使う。EP=1 では層 0 と残りの層をまとめた 2 個の Graph を順に起動する。EP が複数の場合は rank 0 の routed expert と共有 FFN を別々の stream で実行し、合流後に部分和を加える。候補数が均一なバッチでは、DFly2 は各スロットの候補を 1 回の Graph 起動で生成する。Target は最大 4 件、DFly2 は最大 2 件の Graph を予約単位で保持する。バッチのキーには稼働中の件数と候補数 `draft_tokens` を含め、上限を超えた場合は順番に入れ替える。疎な attention を使う行ではスロット番号と 2048 境界までの行数を区別し、draft ではスロットごとのサンプリング設定も区別する。位置、seed、受理行、token ID、Engram 入力は再生ごとに更新する。対応する転送構成と切替方法は[操作方法](../user/hy4_flash.md)を参照する。

DFly2 の設定候補数 `K` は 2〜5（既定 4）、適応制御時の下限 `min_draft_tokens` は 0 である。`--dfly-adaptive` を有効にすると、各要求の `Hy4DflyAdaptiveController` が投機ラウンドごとにその要求の受理数（anchor を除く）の指数移動平均（EMA、係数 0.25）を更新する。`SHELF_HY4_DFLY_ADAPTIVE_AR_MIN`（既定 `0` = 受理率ベース、`1..32` で明示的な強制退避）以上の同時実行ステップは即座に `K=0`（通常 AR decode）へ退避し、しきい値未満へ戻ると投機を再開する。受理率ベースでは同時実行数に応じた下降しきい値（`1〜7`: `0.10` 未満、`8〜15`: `0.55` 未満、`16〜`: `0.85` 未満）を `K=2` で下回ると `K=0` へ退避し、16 トークンごとに `K=2` を再試行する。AR と投機が同じバッチに混在するときは、そのステップだけ全レーンで候補を 2 個検証する。AR 中だったレーンは再試行に入り、8 ラウンド後に表の上昇しきい値を適用する。スロットを割り当てるたびに初期 K、EMA、切替回数を初期化する。開始時と切り替え直後は最初の観測値で EMA を初期化し、同じ `K` で 8 ラウンド観測してから次の切り替えを許可する。上昇は一度に 1 段とし、下降時は受理数に見合う段まで下げる。17 スロット以上で投機する場合は検証の前に上限 4 を適用する。

| 稼働中のスロット数 | 切り替えの境界 | 上昇する平均受理数 | 下降する平均受理数 |
| --- | --- | --- | --- |
| `>= AR_MIN`（`AR_MIN > 0`） | 0 固定 | — | 即座に 0（AR 退避） |
| 1〜7 | 0 / 2 | 0.20 以上（16 AR ステップごとに再試行） | 0.10 未満 |
| 8〜15 | 0 / 2 | 0.70 以上（16 AR ステップごとに再試行） | 0.55 未満 |
| 16〜32 | 0 / 2 | 1.05 以上（16 AR ステップごとに再試行） | 0.85 未満 |
| 1〜16 | 2 / 3 | 0.90 以上 | 0.70 未満 |
| 1〜16 | 3 / 4 | 1.95 以上 | 1.65 未満 |
| 1〜16 | 4 / 5 | 3.35 以上 | 3.05 未満 |
| 17〜32（上限 4） | 2 / 3 | 1.50 以上 | 1.20 未満 |
| 17〜32（上限 4） | 3 / 4 | 2.55 以上 | 2.25 未満 |

TP=1（EP=1〜4）で `max_concurrent_requests=1..32`、TP=2（EP=1〜2）および TP=4（EP=1）で `max_concurrent_requests=1..16` を受け付け、`generate_batch`、`Hy4BatchSession`、および `batch_draft` を利用できる。物理 GPU 間の TP では Target・DFly2・Batch を rank ごとに capture する。各 collective の参加 rank はシステムスコープの release/acquire で再生世代を同期し、TP・EP 用の受信領域を交互に使う。連続 Graph を無効にした場合は collective 境界で Graph を分割し、peer の完了 event で連鎖再生する。

`generate_batch` は TP=1 で 1〜32 件、TP>1 で 1〜16 件を受け付ける。prefill は入力ごとに実行し、decode では処理中のスロットと位置を GPU に渡す。通常の dense・sliding decode は各層で 8 wave 並列のスコア計算・wave 並列 Softmax・LDS タイル集約を 1 つのカーネルで行い、KV と index を一括更新する。疎な attention の対象になる位置はスロットごとに処理する。

バッチ decode と verify で各 EP rank の GPU 計画は所有 expert、入力行、重み、元の加算順を保持する。複数行は expert ごとにまとめ、最大 16 行の `Hy4ExpertBatch` を全 rank で gfx1201 WMMA に渡す。部分和は各入力行の expert 順で計算し、rank 0 が rank 順に加算する。転送には通常経路と同じ方向別の peer 判定と 2 組の event を使用する。

`Hy4BatchSession` は要求を FIFO で空きスロットに割り当て、Prefix Cache の完全ページをページ参照カウントで共有し、末尾の部分ページのみコピーまたは引き継ぎで再利用する。ページプールの空きが不足する場合は未使用 Prefix Cache エントリを LRU 順に解放し、それでも不足する要求は `waiting` キューで Admission Control を行う。1 回の `step()` で prefill の 1 チャンク、または準備が済んだ要求の decode を進め、`prefill_decode_interval`（既定 `1`）ごとに完了前の長文 prefill チャンク間に decode ステップを優先割り込みさせる。キャンセルは指定した要求だけを完了させ、解放したスロットに待機中の要求を割り当てる。

DFly2 はスロット `s` の anchor と候補を `K_s + 1` 行に詰める。共通の Verify 行予算アロケータ（`include/shelf/runtime/speculative_budget.h`）により `--spec-verify-budget B`（既定 `0` = ハードウェア上限 192 行）と `--spec-budget-policy auto|concentrate|balanced`（既定 `auto`: 余剰行が最小有効幅 `2` を全スロットへ配分できる間は `balanced`、不足時は自動的に `concentrate`）に従って各スロットの `K_s` を決定し、`Σ(1 + K_s) <= B` を満たすように配分する。アクティブな要求数だけで予算を超える場合は、全要求を 1 行の AR に切り替える。単一要求の生成でも明示予算にアンカー 1 行を含める。`K_s > 0` のスロットだけを DFly2 ドラフタへ渡し、`K_s = 0` のスロットはドラフト計算を省いて 1 行アンカーとして同一 Target Verify バッチへ混載する。検証バッチは `K_s` 降順に並べて先行スロットの行数の和を開始行とし、Target は合計最大 192 行を一度の forward で検証する。幅が異なるラウンドは eager で実行する。attention の KV 展開と疎索引の計算は連続する同じ幅のスロットをまとめ、MoE と出力射影には全検証行を渡す。受理後はスロットの開始行から確定した分だけ履歴を進め、最後の確定行から次の隠れ状態と疎索引を選ぶ（`K_s = 0` の 1 行スロットも同様に隠れ状態を更新するため、次ステップ以降の再昇格に欠落が生じない）。DFly2 の状態領域と SWA リングは最大 6 行の書き込みに対応する。KV 残量が不足するスロットや生成残数が 1 トークンのスロットは自動的に `K_s = 0`（1 行）として同一バッチで実行する。`SHELF_HY4_BATCH_DFLY=0` でバッチ投機を無効にできる。

`Hy4BatchSession::slot_stats(slot)` は使用中のスロットの要求統計を返し、空きスロットでは `std::nullopt` を返す。`last_request_stats()` は完了通知の対象となった要求の統計を返す。`draft_tokens()` は使用中の最小番号のスロットの K、`acceptance_ema()` は使用中のスロットの EMA の算術平均である。空きスロットのみのときは最後の要求の値を返す。`k_switches()` は完了した要求を含む累計である。`set_draft_tokens(K)` は現在の全要求の K と今後の既定値を変更する。`Hy4Request::options.draft_tokens` を指定すると、その要求の初期値を変更できる。

`test_hy4_graph BODY DRAFT batch` は単一 R9700 上で 1〜4 論理 rank を使い、バッチの greedy 生成 ID を B=1 と照合する。単一 rank では B=2〜32 の各件数を検査する。位置 2047・2053 の混在は各 EP 構成で検査する。4 スロットのセッションではキャンセル後の再利用、FIFO、KV 残量が異なる要求、capture 失敗後の eager 復帰を検査する。

`test_hy4_graph BODY microbench` は 4 bpw の共有 expert の線形射影と routed expert の 3 射影を測る。`test_hy4_graph BODY moebench` は router、共有 expert、加重和を含む MoE 全体を測る。`test_hy4_graph BODY DRAFT stepbench B [EP]` は指定した論理 EP（既定は 3）で同じ入力に対して Graph 有効・無効の step 時間と生成 ID を照合する。投機なしの計測では DRAFT に `-` を渡す。

`test_hy4_graph BODY prefillbench LENGTH CHUNK EP OUTPUT` は第 1 MoE 層の expert を共有して指定長の prefill を実行し、最終位置の FP32 logits を OUTPUT に保存する。OUTPUT に `moe` を渡すと共有 FFN と MoE 全体、`index` を渡すと Indexer のスコアと選択集合を測定する。`capacity` はすべての経路を 1 rank に集中させ、rank 0 と末尾の peer で出力と経路数を照合する。

## `lm_head` 複数 GPU 語彙分割

`lm_head`（`[120832, 3072]`）は、総物理 rank 数 `ranks = ep * tp > 1` かつ `120832 % (ranks * 128) == 0`（例: `ranks = 2, 4`）で `SHELF_HY4_LM_HEAD_TP` が `0` 以外のとき、TP=1 / TP>1 双方で語彙方向（128 列タイル単位）に全 rank へ均等分割してロード・実行する。端数により割り切れない rank 数（例: `ranks = 3`）および `SHELF_HY4_LM_HEAD_TP=0` では rank 0（TP>1 では各 rank）に全語彙を維持する。

greedy 生成時は各 rank が担当語彙のローカル最大値とグローバル語彙 ID を計算し、`tp_argmax_pack` / `tp_argmax_reduce`（8 B/row）で集約する。sampling / logits 出力時は `tp_scatter_logits` で全語彙 logits へ組み立てる。`lm_hidden_buf` / `lm_head_recv` / `lm_logits_recv` / `lm_staging` と `lm_ready` / `lm_done` / `lm_arrived` / `lm_consumed` は、`tp_recv` / `ep_recv` / `reduce_staging` / `tp_*` / `ep_*` から物理的・論理的に完全に分離し、MoE reduction との WAR ハザードを防止する。HIP Graph 経路では `GraphHeadStep` を介して `scatter` / rank 別 `rank_exec` / reduction をイベント同期で再生する。
DFly2 の 3-bit `head_screen` は 1 行のドラフト射影に限って使用する。複数行のドラフト、Target の全射影、`--dump-logits` は 6-bit を使う。TP 分散時は各 rank が 128 語単位の担当範囲を変換し、greedy の局所最大値と語彙 ID を集約する。分散時のサンプリングは全語彙の 6-bit logits を使用する。各 rank の精査ブロック数は指定値を rank 数で割って切り上げる。

単一 GPU のドラフトでは rank 0 に全語彙の表を置く。`HOT=0` では転置した重みの置き場所として起動時の作業域を再利用する。`HOT>0` では任意のブロックを精査できるように全担当語彙の N-major 重みを保持する。Target の語彙が分割されているとき、単一 GPU モードで複数スロットを使う場合、または粗射影を無効にした場合は、rank 0 に厳密射影用の K-major 重みも置く。必要な表は重みの転送時に構築し、各 stream の完了後に作業域を推論へ返す。

`test_hy4_graph BODY DRAFT lmhead` は `SHELF_HY4_LM_HEAD_TP=0` と `1` の出力（prefill logits、greedy/sample、K=2..5、batch、Graph ON/OFF、push/peer/host）の一致と rank 0 の重み削減を検証する。

## CPU 併用 MoE（`--moe-cpu`）

`EP=1, TP=1` かつ routed expert のビット幅が一様な EXL3-INT8（mul24）checkpoint では、`--moe-cpu`（`SHELF_MOE_CPU=1`）と `--moe-host-experts N`（`SHELF_MOE_HOST_EXPERTS`）により 41 層の routed expert（層 `1..41`、各層 512 expert、top-16、中間次元 `1536`、`swiglu_limit = 10.0f`）を VRAM とホストメモリに分割配置できる。

- **配置とレイアウト**: `Checkpoint` が `hot = 512 - host_experts`、`cold = host_experts` を決定する（`--moe-host-experts` 省略時は `SHELF_MOE_CPU_RESERVE_MIB` 既定 `4096` MiB の空き予算から自動算出、GPU 側に最低 2 expert を残す）。`Residency` はコールド側 41 層分の `gate_proj` / `up_proj` / `down_proj` を層ごとの `mmap`（`MADV_NOHUGEPAGE`）へ `exl3_tiles_to_nmajor` で変換・格納し、`hipHostRegister(..., hipHostRegisterMapped)` で GPU ゼロコピー可能にする。`--moe-cpu` 有効時は VRAM 側 expert と `shelf_hy4_wmma_decode` も `nmajor = true` で統一し、`persistent_moe` は無効化する。
- **Doorbell 同期と split 制御**: 層ごとの `CpuMoe` job に `swiglu_limit = 10.0f` を登録する。`decode_moe`（HIP Graph capture/replay 対応）および `prefill_moe`（最大 `expert_tile_rows = 2048` 行単位）は `extract_hy4_routes` で `(expert, weight)` を抽出し、`CpuMoe::publish` 後に `rows > CpuMoe::decode_rows`（`split_mode`）なら `CpuMoe::split` で高負荷コールド expert を GPU ゼロコピーへ逃がす。GPU が hot / split 対象 expert と `shared_experts` を実行する間に CPU は残りの expert を AVX2 で計算する。Hy4 の CPU 射影は活性値をスケールで除算して整数化し、出力では mul24 の格子幅を乗じてから逆 Hadamard 変換を行う。CPU は各 expert の重み付き出力を BF16 に丸め、トークンごとに expert ID 昇順の top-16 バッファへ書く。GPU は `CpuMoe::wait` 後に同じ順序で全 16 項を足し、各加算で BF16 に丸める。このバッファは 2048 行 × 16 × 1536 要素で 96 MiB を使う。
- **異常時の安全停止**: `Target::forward` および `decode_batch` は forward 前後に `cpu_moe->status()` を確認し、例外送出時にはローカル expert のストリームを同期し、`cpu_moe->drain(op.stream)` で通知済みの処理を回収する。また `host_experts > 0` で Engram の populate と mlock がともに未指定の場合、server 起動時の既定 `populate_engram` はスキップし、ホスト RAM 圧迫を避けて遅延 mmap を使う。

語彙分割時の `--dump-logits` は全 rank で最終 prefill の logits を集約し、rank 0 が保存する。KV の圧縮レコードは 294 バイトで、各サブブロックの符号をバイト単位で読み取る。
