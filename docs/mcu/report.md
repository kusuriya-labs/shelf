# GPU-MCU 導入後（`2af750a9` 以降）の変更詳細レポート

本レポートは、起点コミット `2af750a9e5b6b00474d4b6cd34a35ff4241cb77d`（2026-12-14 12:41 +0900）から現在の `main`（`51c11795bcf2494531a46e02cab52ea4909ff87f`、2026-12-15 09:14 +0900）までの全 30 コミット（`2af750a9` 自身＋後続 29 コミット）の変更内容を、領域別および時系列で整理したものである。

---

## 1. エグゼクティブサマリー

- **対象範囲**: `2af750a9^..main`（`2af750a9` 〜 `51c11795`）
- **コミット数**: 30 コミット（`2af750a9` 自身 1 件＋後続 29 件）
- **変更規模（`2af750a9..main`）**: **154 ファイル変更、+40,416 行 / -1,962 行**
- **主な方向性**:
  1. **安全契約の機械証明（Lean 4）と回帰ゲート整備**: GPU-MCU の AQL リング・周回算術・CU 分割・P2P バリア・マルチリクエストスロット・WGP 内サンプリングを Mathlib 不使用の Lean 4 で形式検証（公開定理 108 件）し、柱 A〜D の信頼性契約テストを大幅拡充。
  2. **GPU-MCU の適用範囲を「単発 MTP」から全面拡張**:
     - TP=2 の P2P AllReduce 融合経路（`SHELF_MCU_TP_P2P=1`）
     - In-WGP 制約サンプリング（presence / DRY / 圧縮 JSON DFA）
     - 単一 GPU 複数リクエストの GPU-MCU バッチデコード（`c=1..4` → WGP 共有 64 CU → 自律複数歩ループ → `c=1..16`）
     - `shelf-server` での単一要求（`c=1`）GPU-MCU MTP と通常/バッチ経路の安全な動的切替
  3. **Qwen4-35B コア演算と配信経路の高速化**:
     - Lane-C: MTP ドラフト専用 Bit2 HeadScreen、Bit2 ドラフト向け HC Split-K / WMMA、`stdio` `batch_frames` とサーバー側バッチデコード配信
     - QSA / Attention: RotG4 FP16 WMMA Attention、物理分割（`phys_splits`）、Hoisted Parallel QSA Indexer

```mermaid
flowchart TD
    A["2af750a9: GPU-MCU 起動制御・寿命修正・HSACO spill 検査"] --> B["Lean 4 形式検証 Stage A/B (108 定理・shelf-mcu-cert)"]
    A --> C["信頼性契約ゲート (柱 A/B/C/D)・ワークスペース寿命保証"]
    A --> D["GPU-MCU Qwen4 Verify 数値整合・常駐容量検査 (a0842ab4)"]
    D --> E["GPU-MCU P2P AllReduce / TP=2 (c256efb6)"]
    D --> F["In-WGP 制約サンプリング: presence / DRY / JSON DFA (30ee59f0)"]
    D --> G["GPU-MCU バッチデコード c=1..4 (b0bdc13c)"]
    G --> H["WGP 共有 64-CU / 128-CTA (f1ca2e9d)"]
    H --> I["自律複数歩ループ + INT8-W32 lm_head 連鎖 (ad7051bf)"]
    I --> J["バッチデコード c=1..16 拡張 (d37f0aa5〜794f1a8c)"]
    D --> K["Lane-C: Draft Bit2 HeadScreen / HC / batch stdio・SSE (f60b2669〜af8ba94b)"]
    J --> L["RotG4 WMMA Attention・phys_splits・Parallel QSA Indexer (ade67521〜14da4aac)"]
    L --> M["shelf-server c=1 GPU-MCU MTP 動的切替ブリッジ (51c11795)"]
```

---

## 2. 起点コミット `2af750a9` の内容

- **`2af750a9`**（2026-12-14 12:41）: *GPU-MCU の起動制御と MTP の代替経路、実行状態の寿命を修正*（33 ファイル、+597 / -383）
  - **Executor ごとの実行状態管理**: 制御ループの停止時や AQL キュー周回時の状態上書きを防止。終了時は制御ループ停止を確認してから作業領域を解放し、停止未確認時は領域を保持してエラーを返す契約を明確化。
  - **未実行 MCU 検証の安全フォールバック**: MCU が検証を引き受けなかった場合は系列の確定件数を 0 で呼び出し元へ戻し、仮予約を切り詰めて通常検証を 1 回だけ実行（実行後の異常時は通常経路で再試行しない）。
  - **協調起動との競合回避**: 単一 GPU で MCU 動的 MoE や MTP が有効な間は、通常の複数行協調起動（全ブロック常駐前提）を使わず個別カーネルに切替。
  - **単発 MTP 一時領域の再利用**と、**組み込み HSACO のレジスタ退避（spill）検査対象化**（`tools/check_kernel_spills.py`, `cmake/gpu_mcu/embed.cmake`）。

---

## 3. 領域別の詳細変更内容

### Track 1: GPU-MCU の Lean 4 形式検証（Stage A / Stage B）と CI ゲート

**該当コミット**: `4e3d1c33`, `4632dade`, `a467fb3e`（および後続の `f1ca2e9d`, `d37f0aa5` でのモデル拡張）

GPU-MCU の実行契約を CPU のみ・Mathlib 不使用の **Lean 4 v4.36.0** で機械証明し、ネイティブ実行可能な計画検査 CLI `shelf-mcu-cert` と静的監査ゲートを `formal/gpu_mcu/` に構築した。

- **Stage A（`4e3d1c33`, `4632dade`）**: A-376 で特定された 4 つのバグクラスを形式化・証明。
  - `ShelfMcu.Constants`: C++ ヘッダと同期する ABI・ランタイム定数（`test_gpu_mcu_lean_verify.py` が C++ ↔ Lean 間の定数ドリフトを自動検査）。
  - `ShelfMcu.AqlRingSafety`: `1 <= queue_ahead_depth <= ring_cap < 2^32` の下での進行性・デッドロック不在、停止観測後の書き込み禁止、終了前の未通知 Doorbell ゼロ不変条件、および `depth=128, cap=64` での反例証明。
  - `ShelfMcu.WraparoundArith`: 32 ビット epoch 周回の一致/不一致検出定理と、64 ビット `chain_counter` の半周境界（符号なし差の最上位ビット）健全性。
  - `ShelfMcu.CuPartitionCoop`: RDNA4 WGP 分割（R9700 32 WGP / 64 CU）、隔離時の協調起動容量 124 ブロック（`31 WGP × 4`）と 128 ブロック拒否証明、64-CU WGP ペアマスクの排他性。
  - `ShelfMcu.PlanAndAbiChecker` + `Main.lean`（`shelf-mcu-cert`）: 実行可能チェッカー（`verify`, `verify-batch`, `constants`）と、受理 ⇒ 安全性を保証する `checkPlan_sound` 定理。`4632dade` でキー重複禁止・未知フィールド拒否・20 桁十進整数制限・16 MiB 上限など入力検査と連鎖契約（`McuChainRec` の `[384, 416)` 保護）を強化。
- **Stage B（`a467fb3e`）**: 3 モジュール・3 コマンドを追加（+4,324 行）。
  - `ShelfMcu.P2pBarrierSafety`（`check-p2p`、22 定理）: TP=2 / TP=4 のホスト非介入 P2P 分散バリア。世代差保存、32/64 ビット周回到達判定、未アボート時の前進可能性（同世代から高々 `4R` ステップ）、アボート後の全経路有限ステップ停止（高々 `R-1` ステップ）、ローカル/通信バッファ非重複、スロット数要件。
  - `ShelfMcu.MultiReqSlotSafety`（`check-multireq`、22 定理）: 最大 16 スロット・最大 64 行での `seq_id` / `gdn_state_slot` / `output_ring_slot` / `kv_pages` 一意性・非共有、二重解放拒否、解放・圧縮・再利用時の生存スロット保存。
  - `ShelfMcu.InWgpSamplingSafety`（`check-sampling`、16 定理）: 128 KiB LDS 予算内での履歴リング・ペナルティ表・圧縮 DFA 遷移表の収容境界、有限候補の保存、DFA 遷移先境界と候補空時のホスト退避義務。
- **公理監査・衛生チェック**:
  - `ShelfMcu.AxiomAudit` + `tools/check_lean_hygiene.py`: 全 8 モジュール・**公開定理 108 件**（および自動生成補題を含む全宣言）について `sorry=0`, `native_decide=0`, `unsafe/extern/implemented_by=0`, 許可公理 `{propext, Classical.choice, Quot.sound}` のみを強制。
  - CMake テストとして `test_gpu_mcu_lean_static`（必須 CPU）および `lake` 存在時の `test_gpu_mcu_lean_verify` を登録。

---

### Track 2: 信頼性・契約回帰ゲート強化（柱 A / B / C / D）とロードマップ

**該当コミット**: `9d7c10d3`, `4ad9aa74`, `661a87e9`, `a419d551`

GPU-MCU 外を含む推論基盤全体の境界条件・寿命・障害耐性テストを大幅に強化した（計 +5,497 行）。

- **柱 D（サンプリング・ストリーミング契約: `9d7c10d3`, `4ad9aa74`）**:
  - CLI (`compute_cli.cpp`) と stdio (`stdio_request_parse.h`) の両方で、`temperature` / `top_p` / `min_p` の範囲外値や **FP32 変換で 0 に潰れる正の小数値** を丸め前に統一的に拒否。
  - 乱数端点・障害注入・ストリーム終了の契約テストを追加（`test_pillar_d_sampling_guard_contracts.cpp`, `test_pillar_d_stream_parser_contracts.py`, `test_post_thinking_sampling.cpp`）。
- **柱 C（量子化・EXL3 整合契約: `9d7c10d3`, `4ad9aa74`）**:
  - `validate_exl3.py` / `exllamav3/conversion/reuse.py` / `tools/hy4_flash/quantize.py` で非有限値・スケール・バイアスの照合を強化。Hy4 の再利用計画ではシャードごとにスケールを読み、破損行列を自動で再量子化へ回すよう修正。
  - `test_pillar_c_quantizer_contracts.py`（+967 行）、`test_hy4_flash_quantize.py` を追加。
- **柱 A / B（状態ロールバック・ワークスペース寿命・P2P 契約: `661a87e9`）**:
  - `program.cpp` / `program_executor.hip` で、SiLU + FP8 量子化融合候補のワークスペース開始位置を補正し、ビュー・融合列・MoE の計画領域の寿命重なりを検査。診断用初期化を HIP Graph 再利用条件へ含めた。
  - `kv_tier_adapter.h/.cpp` の L3 状態形式と `include/shelf/runtime/tp/p2p_protocol_contract.h` の P2P 符号化規則を製品コードとテストで共有。
  - 新規大規模テスト群を追加：`test_pillar_a_state_rollback_gpu.hip`（1,017 行、投機ロールバック・複数要求再生）、`test_pillar_b_p2p_protocol_cpu.cpp`（327 行）、`test_pillar_b_poison_p2p_gpu.hip`（760 行、2 GPU 交換・中断・再構築）、`test_pillar_b_workspace_lifetime_cpu.cpp`（432 行）。
- **ロードマップ追記（`a419d551`）**:
  - `docs/developer/roadmap.md` に階層 KV キャッシュ（`kv-tier`）の 2 段非同期 I/O（`submit_batches` / `finish_batches` + グラフ不変リプレイ）と、疎アクセス向け 4〜16 KiB 細粒度ランダムアクセス経路の拡張候補を追記。

---

### Track 3: GPU-MCU Qwen4 Verify の数値整合・レジスタ削減・常駐容量検査

**該当コミット**: `a0842ab4`（8 ファイル、+1,097 / -959）

- **標準 Verify との数値整合**:
  - `mcu_exl3_dotm.h` で EXL3 4 行積和の入力を 16 チャンクずつ読み込み LDS を再利用。
  - `mcu_verify_megakernel.hip` と `mcu_qsa_batch.h` で、HC の BF16 活性、QSA の 64 分割（空分割は重み 0）、GDN・線形層・MoE の分割/加算順を通常の 128 ブロック検証カーネルと整合。
- **レジスタ削減と実機常駐容量検査**:
  - CTA 番号・重み参照のレジスタを削減し、組み込み HSACO ごとに HIP から同時常駐数を取得して 31 WGP へ収まることを実機検査する単体テスト `test_gpu_mcu_exl3_dotm.hip` / `test_gpu_mcu_qsa_split.hip` を追加。

---

### Track 4: GPU-MCU P2P AllReduce と Qwen4 TP=2 選択式融合経路

**該当コミット**: `c256efb6`（15 ファイル、+3,866 / -1）

- **選択式 TP=2 ワンショット融合経路（`SHELF_MCU_TP_P2P=1`、既定 `0`）**:
  - 実装: `include/shelf/runtime/gpu_mcu/p2p/{p2p_allreduce_mcu.h,p2p_barrier_abi.h}`, `src/shelf/runtime/gpu_mcu/p2p/{p2p_allreduce_mcu.hip,p2p_ring_setup.hip}`, `src/shelf/models/qwen4/model/mcu_tp_p2p.{h,hip}`。
  - TP=2 の BF16 ワンショット AllReduce（1〜4 行、幅 8〜2,048 の 8 の倍数）を 1 行 1 ブロックで実行。受信領域、4 スロット通番、全ランク共通の中断フラグを従来経路と共有し、各行の通番完全一致・システムスコープ release/acquire で保護。タイムアウト時は通信グループを破棄して再作成。
  - MoE の格納行順積和と正規化順を標準経路に一致させた（なお Qwen4-35B では該当行数でメガカーネルを外すため、デコードが遅くなる場合があり既定無効）。
- **独立検証リング `GpuMcuP2pRing`**:
  - 連続 AllReduce と CU 分割の検証用リングを実装（スロット数は 2 以上の 2 の累乗、タイムアウト上限・全ランク破棄・`reset_controls` による再利用同期）。
  - 単体テスト: `test_gpu_mcu_p2p_barrier_gpu.hip`（818 行）、`test_gpu_mcu_p2p_tp2_qwen4_gpu.hip`（459 行）。

---

### Track 5: GPU-MCU In-WGP 制約サンプリング（presence / DRY / 圧縮 JSON DFA）

**該当コミット**: `30ee59f0`（26 ファイル、+4,001 / -224）

単発の GPU-MCU MTP 自律ループ（`SHELF_MCU_MTP=2`、greedy）上で、ホストへ戻らずに制約付きサンプリングを実行する In-WGP エンジンを実装。

- **新規モジュール（`include/shelf/runtime/gpu_mcu/sampling/`）**:
  - `in_wgp_sampling_abi.h`（366 行）: ABI・履歴リング・フォールバック理由コード。
  - `in_wgp_presence_penalty.h`（180 行）: presence / frequency / repetition ペナルティ。
  - `in_wgp_dry.h`（285 行）: DRY 反復ペナルティ（`SHELF_MCU_DRY_MULTIPLIER`, `BASE`, `ALLOWED_LENGTH`, `LAST_N`）。
  - `in_wgp_json_dfa.h`（408 行）: ByteLevel 形式の `tokenizer.json` から平坦な JSON オブジェクト（値は文字列・数値・真偽値・null、配列/入れ子/JSON Schema は非対応）を強制する圧縮 DFA を構築（`SHELF_MCU_JSON_DFA_TOKENIZER`）。出力上限内に閉じられる候補のみ許可。
  - `in_wgp_sampling_engine.h`（570 行）: WGP 内での全語彙 128 語単位ブロック再評価とペナルティ適用（DFA 許可かつ有限値のみ対象、repetition → presence → frequency → DRY 順、同点は小さい ID）。
- **安全機構と検証**:
  - ドラフト側（`micro_fsm_in_wgp_router.h`）も DFA 遷移可能な候補を優先選択。
  - 先頭トークンや DFA デッドエンド等の MCU 未処理行はホストへ退避し `MTP_HOST_SAMPLING_STEPS` に計上。
  - `SHELF_MCU_SAMPLING_CHECK=1` で全語彙ロジットから CPU 再採点して一致検証（GPU メモリ +256 MiB）、`SHELF_MCU_SAMPLING_DUMP_PLAN` で Lean 検証用 JSON を出力可能。
  - テスト: `test_gpu_mcu_in_wgp_sampling_cpu.cpp`（377 行）、`test_gpu_mcu_in_wgp_sampling_gpu.hip`（620 行）。

---

### Track 6: 単一 GPU 複数リクエスト GPU-MCU バッチデコード（`c=1..16`・WGP 共有・自律複数歩ループ）

**該当コミット**: `b0bdc13c`, `b3b2b06a`, `f1ca2e9d`, `48a38e89`, `ad7051bf`, `c65c1d1f`, `d37f0aa5`, `d3f156b7`, `0e0e8785`, `794f1a8c`（計 10 コミット、約 +13,300 行）

本期間で最大の機能群。4 段階で段階的に拡張された。

#### 段階 1: `c=1..4` 隔離 31 WGP バッチデコード基盤（`b0bdc13c`, `b3b2b06a`）
- `multi_req_batch_abi.h`（434 行）、`mcu_batch_decode_megakernel.hip`（2,784 行）、`mcu_batch_decode.{h,hip}`（893 行）を新設。
- `SHELF_MCU_BATCH_DECODE=1`（既定 `0`）で、単一 GPU・純粋デコード（RotG4 / BF16 / FP8 KV、固定 4/5/6 bpw EXL3）の 2〜4 リクエストを GPU-MCU の 1 WGP 隔離 + ワーカー 31 WGP（124 ブロック）で実行。
- 連続デコード中のみ制御用 WGP を再利用し、Prefill / Verify / 非対象バッチ / キャンセル / 終了時にはグラフ選択前に制御ループを停止。

#### 段階 2: WGP 共有モード 64 CU / 128 ブロック（`f1ca2e9d`, `48a38e89`）
- `SHELF_MCU_SHARED_WGP=1`（既定 `0`）を追加。制御用 1 WGP を含む全 32 WGP（64 CU・128 ブロック）へワーカーを配置可能にした。
- **保守的な常駐容量検査（`cu_partition.hip`, `worker_probe.hip`, `CuPartitionCoop.lean`）**:
  - 組み込み HSACO の各シンボルについて、256 スレッド＝SIMD 当たり 2 wave、制御側動的 LDS 2 KiB 加算（LDS 1 KiB 切上げ、VGPR 24 単位切上げ）、SIMD 当たり 16 wave / VGPR 1536、WGP 当たり LDS 128 KiB から常駐分を差し引いて残量を計算。
  - 専用 WGP 上限 5、同居 WGP 上限 3（5 ブロック構成上限 158、4 ブロック構成上限 127）で判定し、128 ブロック不可なら自動で 1 WGP 隔離（バッチデコードは 124 ブロック再検査、MTP は 128 ブロック維持で不可なら起動拒否）。
  - デバイス側の `started=1` 公開確認後に実行要求を送る起動ハンドシェイクを導入。
  - 実機テスト `test_gpu_mcu_shared_wgp_gpu.hip`（567 行）を追加。

#### 段階 3: 自律複数歩デコードループと `lm_head` 連鎖（`ad7051bf`, `c65c1d1f`）
- `mcu_batch_lm_head.hip`（580 行）、`multi_req_batch_options.h` を追加し、`continuous_batcher.cpp`（+281 行）を統合。
- `SHELF_MCU_BATCH_BURST`（1〜32 歩、既定 16）の範囲で、GPU-MCU がホストに戻らず最大 16 トークン連続生成（いずれかの行が EOS・生成上限・予約末尾に達したら全行停止し、未使用ページ返却と PLE 履歴反映を実行）。
- 貪欲生成では、6 bpw 出力層 + Bit3 HeadScreen または INT8-W32 出力層を GPU-MCU に直接連鎖。

#### 段階 4: `c=1..16` 拡張と境界・同期・数値一致の堅牢化（`d37f0aa5`, `d3f156b7`, `0e0e8785`, `794f1a8c`）
- `mcu_batch_decode_m16_megakernel.hip`（2,905 行）を新設し、1〜4 行用の軽量経路（1〜2 行 dot 積、3〜4 行 WMMA）と **5〜16 行用の 16 行 WMMA 経路**を分離。
- `mcu_batch_lm_head.hip`（+522 行）も 5〜16 行 WMMA 化（Bit3 HeadScreen は再評価上限 1,024 ブロック、INT8-W32 は hidden が 256 の倍数かつ語彙ブロック 32 以上で WMMA）。
- `SHELF_MCU_BATCH_DECODE_MIN_ROWS=1` で単一リクエストも対象化。共有 WGP 時の単一リクエストは隔離時と同じ 124 ブロックカーネルを使い、到着数・世代カウンタを分離（`794f1a8c`）。
- バッチ行数・再評価領域境界チェック、欠番スロット終了処理（`d3f156b7`）、複数歩候補に限定した作業領域初期化（`0e0e8785`）を追加。

#### 実測ベンチマーク結果（`docs/perf/current.md` より）

**Qwen4-35B-A3B 単一 GPU バッチデコード**（R9700 × 1、ROCm 10.2、EXL3-INT8 4 bpw、RotG4 k4v4、入力 128 tok、EOS 無視・greedy、`ad7051bf`、全 6 条件で 3 設定の出力 ID SHA-256 完全一致・終了後リーク 0）:

| 同時数 | 生成長 | 標準 HIP Graph (tok/s) | 隔離 62 CU (tok/s) | 共有 64 CU (tok/s) | 対標準（隔離 / 共有） | 最大 VRAM GiB（標準 / 隔離 / 共有） |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 137.58 | 137.60 | 138.69 | 標準経路 | 31.46 / 31.46 / 31.46 |
| 2 | 128 | 227.25 | 208.19 | 230.44 | -8.38% / **+1.41%** | 31.47 / 31.47 / 31.47 |
| 4 | 128 | 325.74 | 315.01 | 346.28 | -3.29% / **+6.31%** | 31.47 / 31.47 / 31.47 |
| 1 | 256 | 135.46 | 135.06 | 134.46 | 標準経路 | 31.47 / 31.47 / 31.47 |
| 2 | 256 | 223.62 | 210.32 | 231.56 | -5.95% / **+3.55%** | 31.47 / 31.47 / 31.47 |
| 4 | 256 | 320.62 | 315.03 | 344.62 | -1.74% / **+7.49%** | 31.48 / 31.47 / 31.47 |

**同一 GPU での MTP（`--mtp-drafts 2`, `c=1`, `f1ca2e9d`）における WGP 隔離 vs 共有**:

| KV 形式 | 生成長 | 標準 (tok/s) | MCU 隔離 (tok/s) | MCU 共有 (tok/s) | 共有の変化率（対隔離） | 出力一致 |
|---|---:|---:|---:|---:|---:|---|
| RotG4 | 192 | 316.51 | 239.10 | 244.47 | +2.25% | 隔離＝共有（標準とは差あり） |
| RotG4 | 256 | 322.93 | 245.91 | 244.03 | -0.77% | 隔離＝共有（標準とは差あり） |
| FP8 | 192 | 307.28 | 268.89 | 269.32 | +0.16% | 3 設定とも SHA-256 完全一致 |
| FP8 | 256 | 308.91 | 271.23 | 270.84 | -0.14% | 3 設定とも SHA-256 完全一致 |

（※ 速度は同時数や経路で変化するため、GPU-MCU および WGP 共有は既定無効のままとしている。）

---

### Track 7: Lane-C（MTP ドラフト Bit2 HeadScreen / HC 融合・WMMA / バッチ stdio・SSE 配信）

**該当コミット**: `f60b2669`, `aaba7e49`, `af8ba94b`

- **MTP ドラフト専用 Bit2 HeadScreen**:
  - `SHELF_MTP_DRAFT_HEAD_SCREEN_MODE=bit2`（既定 `bit3`）および `SHELF_MTP_DRAFT_HEAD_SCREEN_HOT`（8〜64、既定 16）を追加。
  - 非分割 MTP ドラフト Executor のみ初期化時に 2-bit 語彙表をアリーナへ構築し、Target での 2-bit 起動は明示的に拒否。確保失敗時は共有 3-bit 表へフォールバック。
  - テスト: `test_head_screen_bit2_draft_gpu.hip`（424 行）。
- **ドラフト限定 HyperConnection 最適化と既定経路の保全（`aaba7e49`, `af8ba94b`）**:
  - 既定の BF16 ドラフトおよび Target は従来のカーネル選択・加算順序・引数配置を完全に維持。
  - Bit2 ドラフトに限定して、INT8-W32 融合読み出し（1〜16 行、3〜8 行は出力領域再利用 Split-K）および BF16 上向き射影・混合の小バッチ WMMA（3〜32 行）を有効化。
- **バッチ stdio フレームと SSE 配信最適化**:
  - `stdio_server.hip` / `compute_client.py` / `chat_service.py` 間で、`ping` の `batch_frames: true` ネゴシエーションを追加。
  - 連続トークンイベントを最大 4,096 件ずつ JSON 配列 1 行で送信可能にし、サーバー側は受信済みトークンをリクエストごとに最大 64 件まとめてデコード（停止文字列・文法制約がある場合は安全のため 1 トークンずつ処理）。
  - compute 終了時の `SERVE_POOL_USAGE` で配信制御解放後の残存 KV ページ・シーケンス・GDN スロットを報告。
  - テスト: `tests/python/test_compute_client_batch_frame.py`（394 行）。

---

### Track 8: Qwen4-35B RotG4 WMMA Attention・`phys_splits`・Hoisted Parallel QSA Indexer

**該当コミット**: `ade67521`, `5093148e`, `32d5eb50`, `a6c1a0a7`, `14da4aac`

Qwen4-35B の Verify / BatchDecode（通常メガカーネルおよび GPU-MCU 共有 QSA コア）の Attention・QSA 経路を全面刷新（+2,775 行）。

- **Hoisted Parallel QSA Indexer（`src/shelf/kernels/fused/qwen4_35b/detail/qsa_indexer_batch.h`、899 行新設）**:
  - 同一要求の連続行をまとめて状態更新し、最大 4 行で索引キーを共有。
  - 可視ブロック数 <= 2,048 なら行ごとに 1 CTA でスコアを LDS に保持して上位 512 ブロックをブロック番号順（同点は小さい番号優先）に高速選別。遠方 LRU 有効時は要求ごとに同深度の行を集めて処理。
- **RotG4 FP16 WMMA Attention と `phys_splits`（`common_device.h`, `mcu_qsa_batch.h`, `verify_megakernel.hip`）**:
  - `rotg4_wmma_attn_cta<kLowVgpr>` を追加し、RotG4 Attention を FP16 WMMA + FP32 累積で実行（GPU-MCU 側は低 VGPR モード `kLowVgpr=true` で回転済みクエリを部分和直後の L1 領域へ配置）。
  - `qsa_phys_split` により、行と KV ヘッドの組へ CTA を均等配分（余りは先頭から 1 CTA ずつ）。
  - `SHELF_QWEN4_35B_QSA_WMMA=0`（既定 `1`）で、単一 GPU の通常 Verify / BatchDecode を 64 分割スカラー経路へ切替可能。
- **安全性・決定性・テスト強化（`5093148e`, `32d5eb50`, `a6c1a0a7`, `14da4aac`）**:
  - QSA の分岐・制御情報を部分和領域より前の専用領域へ分離（`5093148e`）。
  - 単一要求の GPU-MCU（1 行専用 RotG4 カーネル）とスカラー経路では、62 CTA（先頭 2 CTA が 2 分割ずつ担当）で KV ヘッドごとに 64 分割の加算順を維持（`32d5eb50`）。
  - 大規模 GPU テスト `test_qwen4_35b_qsa_wmma_indexer_gpu.hip`（約 1,000 行）で、疎ブロック・複数ヘッド・ヘッド別入力・スパイクスコア・低 VGPR 出力の有限性と一致を検証。

---

### Track 9: `shelf-server` 単一要求（`c=1`）GPU-MCU MTP ブリッジ

**該当コミット**: `51c11795`（21 ファイル、+1,230 / -70）

これまで `shelf-compute` 単発実行専用だった GPU-MCU MTP を、`--serve-stdio` / `shelf-server` のサービングループ（`src/shelf/engine/serve.hip`, +465 行）へ安全に統合した。

- **発火条件と自動切替**:
  - `SHELF_MCU_MTP=1` または `2`（既定 `0`）を指定したサーバーにおいて、**アクティブ要求が 1 件（`c=1`）、Prefill 待機列が空、貪欲生成、文法制約なし、検証行予算・ドラフトリング容量（`--mtp-window`）内**の条件を満たすときに GPU-MCU MTP を自動実行。
  - 新規要求の到着（`c>=2`）・Prefill 発生・キャンセル・非対応条件では、AQL の完了確認（`aql.hip` に完了待機補助を追加）と制御ループの安全な停止（`g_active_mcu_mtp_fsms` 管理）を行った上で、共有履歴と系列を再利用して既存バッチデコード／通常経路へ切替。
  - `SHELF_MCU_BATCH_DECODE=1` と `SHELF_MCU_MTP` の併用時も、AR デコード時はバッチデコード、単一 MTP 時は MTP 経路へ自動切替し、同一 Executor で両制御ループが同時常駐しない契約を徹底。
- **応答性制御と観測性**:
  - `SHELF_MCU_SERVE_MTP_BURST`（1〜256、既定 `8`）で、自律ループがホストへ戻るまでの最大反復回数を制御し、新規要求受付・キャンセル・SSE 返却の応答性を確保。
  - 標準エラーの `SERVE_MCU_MTP` に自律反復数・生成数・検証のみ反復数を出力。
- **検証テスト**: `tests/unit/test_serve_c1_mcu_mtp_bridge_gpu.hip`（571 行）を新設。

---

## 4. 新規追加・更新された環境変数一覧

| 環境変数 | 既定値 | スコープ | 内容 |
|---|---:|---|---|
| `SHELF_MCU_TP_P2P` | `0` | runtime | `1` で TP=2 の BF16 ワンショット AllReduce（1〜4 行、幅 8〜2,048）に GPU-MCU 融合カーネルを使用 |
| `SHELF_MCU_BATCH_DECODE` | `0` | runtime | `1` で Qwen4-35B 単一 GPU の純粋デコード（2〜16 要求、RotG4/BF16/FP8 KV）に GPU-MCU を使用 |
| `SHELF_MCU_BATCH_DECODE_MIN_ROWS` | `2` | runtime | バッチデコード有効時、`1` で単一リクエストも対象に含める |
| `SHELF_MCU_BATCH_BURST` | `16` | runtime | GPU-MCU バッチデコードの連続生成上限（1〜32 歩）。`1` で毎歩ホスト復帰 |
| `SHELF_MCU_SHARED_WGP` | `0` | runtime | `1` で GPU-MCU バッチデコード / MTP の制御用 WGP をワーカーと共有（64 CU / 128 ブロック） |
| `SHELF_MCU_MTP` *(拡張)* | `0` | compute / server (`c=1`) | 従来の単発生成に加え、`shelf-server` / `--serve-stdio` の単一要求（`c=1`）でも動作可能に拡張 |
| `SHELF_MCU_SERVE_MTP_BURST` | `8` | server (`c=1`) | `shelf-server` で `SHELF_MCU_MTP=2` がホストへ戻るまでの最大反復回数（1〜256） |
| `SHELF_MCU_DRY_MULTIPLIER` | `0` | compute 単発 | In-WGP DRY 反復ペナルティの倍率（正の有限値で有効） |
| `SHELF_MCU_DRY_BASE` | `1.75` | compute 単発 | In-WGP DRY の底（1 以上の有限値） |
| `SHELF_MCU_DRY_ALLOWED_LENGTH` | `2` | compute 単発 | In-WGP DRY のペナルティ開始一致長（2〜64） |
| `SHELF_MCU_DRY_LAST_N` | `0` | compute 単発 | In-WGP DRY の参照履歴長（1〜4096、`0` はリング全体） |
| `SHELF_MCU_JSON_DFA_TOKENIZER` | 未設定 | compute 単発 | In-WGP 平坦 JSON オブジェクト制約に使う ByteLevel `tokenizer.json` のパス |
| `SHELF_MCU_SAMPLING_CHECK` | `0` | compute 単発 | `1` で制約付き検証の確定行を全語彙ロジットから CPU 再採点し不一致で停止（+256 MiB VRAM） |
| `SHELF_MCU_SAMPLING_DUMP_PLAN` | 未設定 | compute 単発 | 制約付き検証時に Lean 検証用 JSON 計画を書き出す出力ファイルパス |
| `SHELF_MTP_DRAFT_HEAD_SCREEN_MODE` | `bit3` | compute / server / bench | `bit2` で非分割 MTP ドラフト専用の 2-bit 語彙表を構築（Target には非適用） |
| `SHELF_MTP_DRAFT_HEAD_SCREEN_HOT` | `16` | compute / server / bench | `bit2` 時のドラフト精査ブロック数上限（8〜64） |
| `SHELF_QWEN4_35B_QSA_WMMA` | `1` | runtime | `0` で単一 GPU の通常 Verify / BatchDecode の RotG4 Attention を 64 分割スカラーへ切替 |

---

## 5. 新設されたテスト・検証基盤

| カテゴリ | ファイル | 検証対象 |
|---|---|---|
| Lean 4 形式検証 | `formal/gpu_mcu/` 一式, `tools/check_lean_hygiene.py`, `tests/unit/test_gpu_mcu_lean_verify.py` | Stage A/B 108 定理、C++↔Lean 定数一致、公理監査、`shelf-mcu-cert` CLI 回帰 |
| 信頼性（柱 A〜D） | `tests/unit/test_pillar_a_state_rollback_gpu.hip`, `test_pillar_b_p2p_protocol_cpu.cpp`, `test_pillar_b_poison_p2p_gpu.hip`, `test_pillar_b_workspace_lifetime_cpu.cpp`, `test_pillar_c_quantizer_contracts.py`, `test_pillar_d_sampling_guard_contracts.cpp`, `test_pillar_d_stream_parser_contracts.py`, `test_hy4_flash_quantize.py` | 投機ロールバック、2 GPU 中断/再構築、融合ワークスペース寿命、EXL3 有限性/再利用、丸め前サンプリング境界、ストリーム終了 |
| GPU-MCU Verify / P2P | `tests/unit/test_gpu_mcu_exl3_dotm.hip`, `test_gpu_mcu_qsa_split.hip`, `test_gpu_mcu_p2p_barrier_gpu.hip`, `test_gpu_mcu_p2p_tp2_qwen4_gpu.hip` | EXL3 4 行積和、QSA 64 分割・常駐容量、P2P バリア、TP=2 融合経路 |
| In-WGP サンプリング | `tests/unit/test_gpu_mcu_in_wgp_sampling_cpu.cpp`, `test_gpu_mcu_in_wgp_sampling_gpu.hip` | presence / DRY / 圧縮 JSON DFA、CPU 再採点一致、デッドエンド退避 |
| バッチデコード / WGP 共有 | `tests/unit/test_gpu_mcu_multireq_cpu.cpp`, `test_gpu_mcu_multireq_gpu.hip`, `test_gpu_mcu_shared_wgp_gpu.hip` | `c=1..16` スロット管理・Lean 計画ダンプ・複数歩バースト・欠番終了・WGP 共有常駐判定 |
| Lane-C | `tests/unit/test_head_screen_bit2_draft_gpu.hip`, `tests/python/test_compute_client_batch_frame.py` | ドラフト専用 Bit2 HeadScreen、`stdio` `batch_frames` 配列配信・停止処理 |
| QSA / RotG4 WMMA | `tests/unit/test_qwen4_35b_qsa_wmma_indexer_gpu.hip` | Hoisted Parallel Indexer、RotG4 WMMA 疎ブロック・複数ヘッド・スパイクスコア・低 VGPR 有限性 |
| Server c=1 MTP | `tests/unit/test_serve_c1_mcu_mtp_bridge_gpu.hip` | サーバー `c=1` GPU-MCU MTP と `c>=2` / Prefill 間の動的切替・状態再利用 |

---

## 6. 全 30 コミット時系列リファレンス

| # | SHA | 日時 (+0900) | 領域 | 概要 | 変更規模 |
|---:|---|---|---|---|---|
| 0 | `2af750a9` | 12-14 12:41 | 起点 / MCU 基盤 | GPU-MCU の起動制御と MTP 代替経路・実行状態寿命修正、HSACO spill 検査対象化 | 33 files, +597/-383 |
| 1 | `4e3d1c33` | 12-14 13:30 | Lean 形式検証 | Mathlib 不使用 Lean 4 Stage A 証明と `shelf-mcu-cert` CI ゲート追加 | 22 files, +2585 |
| 2 | `4632dade` | 12-14 13:44 | Lean 形式検証 | リング・連鎖契約の強化と JSON 入力・公理監査の検査漏れ修正 | 12 files, +618/-460 |
| 3 | `9d7c10d3` | 12-14 14:36 | 信頼性 (柱 C/D) | CPU 契約回帰ゲートと入力・スケール有限性ガード追加 | 7 files, +1962/-4 |
| 4 | `4ad9aa74` | 12-14 14:47 | 信頼性 (柱 C/D) | サンプリング丸め前検査統一、EXL3 非有限値/バイアス照合・Hy4 再利用強化 | 15 files, +182/-34 |
| 5 | `661a87e9` | 12-14 15:05 | 信頼性 (柱 A/B) | 融合時ワークスペース寿命保証、ロールバック・P2P 回帰試験追加 | 18 files, +3333/-81 |
| 6 | `a419d551` | 12-14 15:32 | Docs / Roadmap | 階層 KV の 2 段非同期 I/O・疎アクセス細粒度候補を追記 | 1 file, +20 |
| 7 | `a0842ab4` | 12-14 15:41 | MCU Verify | Qwen4 検証の 4 行積和・分割順修正、レジスタ削減、常駐容量検査 | 8 files, +1097/-959 |
| 8 | `a467fb3e` | 12-14 16:14 | Lean 形式検証 | Stage B（P2P バリア・マルチリクエスト・制約サンプリング）証明と 3 コマンド追加 | 24 files, +4324/-35 |
| 9 | `c256efb6` | 12-14 17:00 | MCU P2P | GPU-MCU P2P AllReduce と Qwen4 TP=2 選択式融合経路追加 | 15 files, +3866/-1 |
| 10 | `30ee59f0` | 12-14 17:11 | In-WGP Sampling | presence / DRY / 圧縮 JSON DFA の In-WGP 制約サンプリング追加 | 26 files, +4001/-224 |
| 11 | `b0bdc13c` | 12-14 17:36 | MCU Batch | 単一 GPU 最大 4 リクエスト GPU-MCU バッチデコード追加 | 22 files, +5111/-12 |
| 12 | `b3b2b06a` | 12-14 18:20 | Perf Docs | GPU-MCU バッチデコード（`c=1..4` 隔離）の速度・一致条件を記録 | 1 file, +12 |
| 13 | `f1ca2e9d` | 12-14 21:36 | WGP 共有 | 常駐容量検査付きの GPU-MCU / ワーカー WGP 共有（64 CU）を追加 | 16 files, +1253/-67 |
| 14 | `ad7051bf` | 12-14 21:48 | MCU Batch Loop | 複数リクエスト GPU-MCU 自律複数歩ループと INT8-W32 `lm_head` 連鎖追加 | 18 files, +2639/-176 |
| 15 | `48a38e89` | 12-14 21:53 | Perf Docs | WGP 共有時のバッチデコード・MTP 実測値と出力一致条件を記録 | 1 file, +25/-7 |
| 16 | `c65c1d1f` | 12-14 22:18 | Perf Docs | 複数歩バッチデコード（`ad7051bf`）の実測値・一致範囲を更新 | 1 file, +14/-12 |
| 17 | `f60b2669` | 12-15 00:07 | Lane-C | Draft Bit2 HeadScreen、HC 融合/WMMA、バッチ stdio/SSE を追加 | 9 files, +2706/-270 |
| 18 | `aaba7e49` | 12-15 00:16 | Lane-C | MTP 語彙表・HC 演算をドラフトへ分離し、バッチ配信停止処理を修正 | 20 files, +420/-948 |
| 19 | `af8ba94b` | 12-15 01:08 | Lane-C | 既定 HC カーネル選択・引数配置を復元、Bit2 専用起動条件をホスト分離 | 6 files, +26/-34 |
| 20 | `d37f0aa5` | 12-15 02:57 | MCU Batch c=16 | WGP 共有 64-CU バッチデコードを `c=1..16`（16 行 WMMA）へ拡張 | 13 files, +4181/-137 |
| 21 | `d3f156b7` | 12-15 03:06 | MCU Batch c=16 | バッチ行数・再評価領域境界チェック、欠番スロット終了処理検証 | 7 files, +39/-15 |
| 22 | `0e0e8785` | 12-15 03:09 | MCU Batch c=16 | 複数歩デコード候補に限って作業領域を初期化 | 2 files, +15/-11 |
| 23 | `794f1a8c` | 12-15 03:14 | MCU Batch c=16 | 共有 WGP の単一リクエストで隔離時と同じデコードカーネルを使い同期分離 | 3 files, +48/-13 |
| 24 | `ade67521` | 12-15 04:48 | QSA / WMMA | RotG4 WMMA Attention、`phys_splits`、Hoisted Parallel QSA Indexer 追加 | 6 files, +2266/-304 |
| 25 | `5093148e` | 12-15 04:58 | QSA / WMMA | QSA 分岐情報を部分和から分離し、物理分割・境界条件を検証 | 9 files, +107/-78 |
| 26 | `32d5eb50` | 12-15 05:29 | QSA / WMMA | 単一要求 GPU-MCU とスカラー経路で 64 分割の加算順を維持 | 11 files, +170/-149 |
| 27 | `a6c1a0a7` | 12-15 06:38 | QSA / WMMA | RotG4 WMMA 疎ブロック・複数ヘッド・スパイクスコア一致テスト追加 | 1 file, +302 |
| 28 | `14da4aac` | 12-15 06:41 | QSA / WMMA | 疎 RotG4 のヘッド別入力と低 VGPR 出力の有限性検査を追加 | 1 file, +17/-14 |
| 29 | `51c11795` | 12-15 09:14 | Server c=1 MTP | `shelf-server` で単一要求 GPU-MCU MTP とバッチデコードを安全に動的切替 | 21 files, +1230/-70 |

---

## 7. 参考: `feat/mcu-cheating` ブランチ（`main` 未マージ分）

`feat/mcu-cheating` ブランチは上記 `main`（`51c11795`）の上に以下の 2 コミットを rebase 済みで積んでいる状態である。

1. `ccd6d94c` — **GPU-MCU MTP: Verify 裏 Shadow N-gram**（MTP 合意型コピーモード・`full_skip` / `replace` / `extend`、全 HSACO `spill=0`）
2. `d8c27512` — **GPU-MCU MTP: 低マージン Top-2 ミニツリー Verify**（`M<=4` 統一葉分岐・GDN / QSA / PLE 厳密対応、RotG4 WMMA / スカラー経路対応・In-WGP 制約サンプリング非競合ガード・全 HSACO `spill=0`）
