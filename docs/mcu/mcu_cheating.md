# GPU-MCU アーキテクチャ専売チート集（`shelf` / RDNA4 `gfx1201`）

## 前提となるアーキテクチャの非対称性

PR #62 時点の `SHELF_MCU_MTP`（1× R9700: 1 WGP / 2 CU MCU + 31 WGP / 62 CU Worker、`Qwen4-35B-A3B-EXL3-INT8-4bpw`、`280.03 tok/s`）は、通常のカーネル最適化とは異なる 2 つの構造的優位性を持つ。

1. **ホスト往復 0 µs の制御プレーン**: MCU WGP 上の FSM が AQL パケット書換え・分岐・ループ・ハードウェアドアベル起動を GPU 完結で実行できる。
2. **Verify 裏の「約 7〜8 ms/rnd の無料シャドウ実行枠」**: 31 WGP が Target Verify を回している間、MCU の 1 WGP（256 スレッド + 128 KB LDS）はほぼ `WaitChain` で待機しており、クリティカルパスに 0 µs で並行作業を差し込める。

以下は、この 2 つの非対称性を前提に、通常 HIP 経路では実現が困難またはコスト過大な「GPU-MCU 専売チート」を整理したものである。

## 一覧と優先度マトリクス

| # | 状態 | アイデア | 主な狙い | 対象構成 | 実装難易度 | 期待インパクト |
|---|---|---|---|---|---|---|
| 1 | 一部実装（TP=2 P2P AllReduce 済） | 0-Host P2P Tensor / Expert Parallel | TP 同期ジッタ消滅・通信隠蔽 | マルチ GPU | 高 | 特大（マルチ GPU 構造変化） |
| 2 | 済 | Verify 裏 Shadow N-gram / SAM | ホスト同期なし N-gram 投機 | 1 GPU〜 | 中 | 大（コード・定型文で即効） |
| 3 | 済 | 低マージン Top-2 ミニツリー Verify | 重み帯域の余りで受理率底上げ | 1 GPU〜 | 中 | 中〜大（難所トークン救済） |
| 4 | 済 | In-WGP DRY / JSON 文法ゲート | 280 tok/s 維持のまま制約生成 | 1 GPU〜 | 中 | 大（実用・Thinking 対策） |
| 5 | 未着手 | MCU 主導 MALL プリウォーム | 小型高再利用テンソル先読み | 1 GPU〜 | 低〜中 | 小〜中（帯域端の底上げ） |
| 6 | 未着手 | GDN 裏での QSA スパース KV 選別 | 長文コンテキスト時の QSA 圧縮 | 1 GPU〜 | 中〜高 | 大（16K〜128K 長文向け） |
| 7 | 未着手 | PLE / Cold Expert PCIe ゼロコピー先読み | 32 GB 超モデルのオフロード隠蔽 | 1 GPU〜 | 高 | 特定用途で大 |
| 8 | 一部実装（`c=1..16` 自律複数歩済） | GPU 側 Continuous Batching スケジューラ | 常駐ループ無停止のマルチリクエスト | 1 GPU〜 | 高 | サービング用途で大 |

---

## 1. GPU 自律 Tensor Parallel / Expert Parallel（0-Host P2P 通信委託）

### 課題
通常のマルチ GPU Tensor Parallel（TP）は、40 層 × 2 回 = 80 回/step の RCCL 起動・ストリーム同期が発生し、小バッチ推論ではホスト起動ジッタと同期レイテンシが支配的になる。

### GPU-MCU によるチート
- [x] **0-Host P2P AllReduce**: `M=3..4, H=2048` の FP16 ペイロードは **12〜16 KB** と極めて小さい。各 GPU の MCU WGP に相手 GPU の P2P マップ領域（BAR1 直接書込 / fine-grained P2P）を持たせ、Worker が部分和を吐いた瞬間に **MCU 同士が P2P フラグをスピン待ち → In-WGP SIMD で Reduce → 次層の AQL を即起動** させることで、ホスト介在を完全に排除する。（TP=2 選択式融合経路 `SHELF_MCU_TP_P2P=1` として `p2p_allreduce_mcu.hip` / `mcu_tp_p2p.hip` に実装済み）
- [ ] **独立ブランチ裏での通信完全隠蔽**: `Qwen4-35B-A3B` は各層に Routed MoE と独立した `Shared Expert` や `hc` 経路を持つ。Worker がローカル完結ブランチを計算している裏で **MCU WGP だけが相手 GPU の部分和を回収・加算** すれば、TP の通信レイテンシを見かけ上ほぼ消滅させられる。
- [ ] **動的 Expert Parallel（EP）への展開**: ルーター結果が確定した瞬間に MCU がリモート GPU 向けトークンだけを P2P プッシュし、Worker 側の計算 occupancy を一切削らずに EP 通信を捌ける。

---

## 2. Verify 裏の「7〜8 ms シャドウ枠」を使った投機チート

### 2-A. GPU 完結 Shadow N-gram / Suffix Automaton（SAM）
- [x] **実装済み**: MTP 合意型コピーモード（`full_skip` / `replace` / `extend`、`McuShadowNgramState`）として `mcu_mtp_verify.hip` / `micro_fsm_in_wgp_router.h` に実装済み（全 HSACO `spill=0`）。
- **課題**: 通常の N-gram 投機（Prompt Lookup Decoding）は CPU 側で辞書引きを行うため、GPU 自律マルチラウンドループを毎ラウンド中断してしまう。
- **設計**: VRAM 上のコンパクトなリングハッシュ（または Suffix Table）と MCU の 128 KB LDS ホットテーブルを使い、**31 WGP が Verify を実行している裏で MCU が直前ラウンドの受理トークンを登録・次候補列を先行探索**する。
- **効果**: クリティカルパス加算 0 µs。コード編集・リファクタ・JSON・反復構造では、MTP Draft を回さず（あるいは補完して）一気に `K=4..6` を供給できる。

### 2-B. 低マージン時の「Top-2 ミニツリー Verify」
- [x] **実装済み**: `M<=4` 統一葉分岐・GDN / QSA / PLE 厳密対応（`McuTop2TreeState`）として `mcu_mtp_verify.hip` / `micro_fsm_in_wgp_router.h` に実装済み（全 HSACO `spill=0`）。
- **課題**: 現行の動的 `K=1/2/3` では、`refine_argmax` の top-2 マージン `Δ = bv1 - bv2` が小さい不確実箇所で `K=1` に引くことで無駄打ちを防いでいるが、1 位が外れた場合はそこで 1 ラウンド終了する。
- **設計**: `Δ` が閾値未満のポジションで、MCU が **`tok1` と `tok2` の両方を Verify に並べて投入する 2 分岐ミニツリー（計 `M=4..5`）** を動的に組み立て、対応する極小 Attention マスクと GDN 状態分岐を渡す。
- **根拠**: EXL3 Verify は重み読込帯域律速であり、`M=3` と `M=5` の重み読込量は同一。帯域の余剰を計算に転用し、難所トークンの受理率だけを押し上げられる。

---

## 3. ホスト同期ゼロの In-WGP 制約付きサンプリング（DRY / JSON 文法）

### 課題
Thinking モードの反復ループを抑える **DRY サンプラー** や、Tool-Calling 向けの **JSON Schema / Regex 文法制約（xgrammar / llguidance 等）** を入れると、通常は 1 トークンごとに CPU 同期が強制され、GPU-MCU の自律ループ優位が崩れる。

### GPU-MCU によるチート
- [x] **In-WGP DRY ペナルティ計算**: MCU の 128 KB LDS に直近トークンのリングバッファを常駐させ、Verify 実行中に裏で N-gram 一致とペナルティ対象トークン集合を先行計算する。（`include/shelf/runtime/gpu_mcu/sampling/in_wgp_dry.h` / `in_wgp_presence_penalty.h` / `in_wgp_sampling_engine.h` に実装済み）
- [x] **圧縮 DFA 文法ゲート**: 状態数の小さい JSON / ツール呼び出し用 DFA 遷移表を VRAM/LDS に置き、次ステップで許可されるトークン集合（または `HeadScreen` 上位候補に対する許可マスク）を MCU が先回り計算し、`HeadScreen` / `refine_argmax` の直前に適用する。（平坦な JSON オブジェクト向け圧縮 DFA を `include/shelf/runtime/gpu_mcu/sampling/in_wgp_json_dfa.h` に実装済み。配列・入れ子・JSON Schema / Regex 一般化は今後の拡張対象）
- **効果**: ホスト往復ゼロのまま、280 tok/s 帯を落とさずに DRY ループ抑止と厳密な構造化出力を両立できる。

---

## 4. MALL（64 MB）と KV キャッシュの非同期メモリ・コレオグラフィ

### 4-A. MCU 主導の能動的 MALL プリウォーム
- [ ] **未着手**
- PR #62 では Draft 重みを `RT`、Verify/HeadScreen の非再利用 `84.2 MB` を `TH_LOAD_NT` に分離することで受動的に MALL を保護している。
- 発展形として、Worker がメモリ帯域を使い切らない区間（GDN recurrence 終盤やバリア待ち直前）に、**MCU WGP が次層・次ラウンドの小型高再利用テンソル（Router、`Shared Expert`、`PLE`、Draft 重み）へ `RT` ダミーロードを打って MALL へ先読み**する。

### 4-B. GDN 30 層の裏で走る「QSA スパース KV 選別（Quest / ページ集約）」
- [ ] **未着手**（※ Worker 側の Hoisted Parallel QSA Indexer は `qsa_indexer_batch.h` に実装済みだが、MCU WGP が GDN 層の裏で非同期実行する経路は未実装）
- `Qwen4-35B-A3B` は 30 層が GDN（固定サイズ状態）、10 層が QSA（KV キャッシュ参照）というハイブリッド構造を持つ。
- 長文コンテキスト（16K〜128K）では QSA 層の KV 読込が支配的になるが、**GDN 層を回している最中は QSA の KV を使わない**。この空き時間を使い、MCU WGP が QSA 層の KV ページ要約（block min/max key 等）を裏で走査し、注目ページだけのインデックス表を動的生成しておくことで、長文でも QSA 帯域コストを大幅に圧縮できる。

### 4-C. PLE / Cold Expert の PCIe ゼロコピー先読み
- [ ] **未着手**
- 32 GB VRAM をわずかに超えるモデルや巨大 PLE テーブルをホスト固定メモリ（pinned host memory）に逃がす場合、MCU がトークン確定直後（あるいは Top-2 予測時点）に PCIe 経由で直接リード・ステージングすることで、CPU スレッド起床なしでオフロード遅延を隠蔽できる。

---

## 5. GPU 側マイクロスケジューラ（常駐ループ無停止 Continuous Batching）

### 設計
- [x] **複数リクエスト自律複数歩デコード基盤（部分実装）**: `SHELF_MCU_BATCH_DECODE=1` / `SHELF_MCU_SHARED_WGP=1` / `SHELF_MCU_BATCH_BURST` により、`c=1..16` 同時リクエストの GPU-MCU 自律複数歩デコードと欠番スロット終了処理を `mcu_batch_decode.hip` / `mcu_batch_decode*_megakernel.hip` に実装済み。
- [ ] **無停止リングバッファ差し込み・動的バッチ伸縮**: ホストと GPU 間にロックフリーリングバッファを 1 本だけ張り、MCU が各ラウンド末尾に 1 回だけポーリングする。新規リクエスト到着時の空レーン差し込み、EOS 到達シーケンスの即時解放、バッチサイズ `B` の動的伸縮を、**永続メガカーネルを一度も止めずに GPU 完結で処理**する。

---

## 次に試す場合の切り口

- **1 GPU で 300 tok/s 超えを最短で狙う**: 「Verify 裏 Shadow N-gram（2-A）」＋「低マージン Top-2 ミニツリー（2-B）」の組み合わせが、既存 `SHELF_MCU_MTP` パイプラインへの接続コスト最小で伸びしろが大きい。
- **実用性と独自性を同時に引き上げる**: 「In-WGP DRY / 文法ゲート（3）」は、`shelf` 側で検討中の Thinking ループ対策と直結し、ベンチマーク専用ではない実戦価値が高い。
- **アーキテクチャの次の跳躍を狙う**: 複数枚の R9700 環境があるなら、「0-Host P2P TP ＋ 独立ブランチ裏通信（1）」が GPU-MCU コンセプトの真骨頂になる。
