# 既定ポリシー正本表（Default Policies）

本ドキュメントは、`shelf` の推論・投機デコード・並列実行における **既定ポリシー値の正本** である。
Verify / AllReduce / Megakernel / KV / Prefix Cache の性能改善を行った際は、本表の既定値・最終チューニング SHA・見直し候補を確認し、再評価が必要かを判断する。

> [!NOTE]
> 本表に記載する SHA と日付は、各既定値が最後にチューニング・確定された時点を追跡する基準契約（ドリフト監査用ベースライン）である。コード上の既定値を変更した場合は本表も同一コミットで同期する。

---

Qwen4-35B-A3B の単一 GPU で使う GPU-MCU の選択は [環境変数の設定](../user/env_vars.md) に従う。既定の `SHELF_MCU=auto` はヘッドレスと確認できる `gfx1201` が対象で、常駐容量の検査を通った場合に使う。`--mtp-drafts` 未指定かつ `SHELF_MCU_MTP=2` 有効時、単一要求（`c=1`）の自律ループは既定で `K=4`（`M==5` 高速 Verify）+ `Dyn-K`（`th1=1.0` / `th3=3.0`）を選び、同時実行（`c >= 2`）は自動的に固定 `K=2`（`Dyn-K` バイパス）で動作する。`--mtp-drafts N` の明示指定または `SHELF_MCU_MTP_DYN_K=0`（別名 `SHELF_MTP_DYN_K=0`）で固定幅へ戻せる。

Mistral 5 は [連続バッチ処理](architecture.md#mistral-5-の実行境界) で各要求の状態を独立して管理する。内蔵 MTP は単独のデコードで最大 3 個まで動的に選ぶ。受理率による縮小は 4 ラウンド目の完了後、先読みの停止は 8 ラウンド目の完了後から判定する。複数要求の同時デコードでは最大 2 個に固定する。Dyn-K が無効なときは現在設定されている上限に従う。生成可能な長さと作業領域の上限は常に適用する。

Mistral 5 の KV 形式は主層の RotG4 と MTP の FP8 を組み合わせる（対応条件は下表、`b7f9043b` ベース、2026 年 12 月 19 日）。再評価では長文での出力品質、同時要求数ごとの生成速度、先頭保護領域を含むメモリ使用量を確認する。

Mistral 5 の `serve` は[プレフィックスキャッシュ](prefix_cache.md#mistral-5)を既定で有効にする（`e83cb3aa` ベース、2026 年 12 月 19 日）。保存間隔は 4096 トークン、保持上限は 128 件かつホスト側で 8 GiB。モデルや同時会話数を変更した際は、再利用率、初回入力の処理時間、ホストの空き容量を再評価する。

Mistral 5 の入力処理は既定で最大 1,024 行（`afa46130`、2026 年 12 月 19 日）、デコードの融合は `--mk auto` で有効。少数行の MQA のキー分割、DSA の複数 CTA による選択、系列長 65,536 未満の DCP 候補のパックを既定で使う（`4326dfd8`、2026 年 12 月 18 日）。再評価では重み形式別に単独生成と混合長バッチの一致、長文での速度と候補の丸めによる差を確認する。

## 1. モデル系統 × GPU 数 × 並列構成ごとの既定値一覧

| モデル系統 | GPU 数 / 構成 | `default_mtp_drafts (K)` | `auto_verify_budget (B)` | `k1_min / ar_min`（既定） | DFlash2 / DFly2 `B` 上限・`K` 上限 | `SHELF_TP_HIP_GRAPH_VERIFY` / Graph 既定 | Megakernel 既定 | 最終チューニング SHA・日付 | 今後の見直し候補 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** (`qwen4`) | **1 GPU** (`TP=1, EP=1`) | `2`（1 層 MTP・バッチ `c >= 2` 固定）<br>単一要求 `c=1` GPU-MCU 自動時: `K=4`（`M==5`）+ `Dyn-K`（`th1=1.0, th3=3.0`） | MTP: `64`（ROTG4 かつ Verify MK ON 時、`c >= 33` で自動 AR）<br>BF16 KV / MK OFF 時: `0` | `wide_verify=true`: `17 / 25`（ROTG4 時、`B=64` 予算が優先）<br>`wide_verify=false`: `3 / 7` | DFlash2: `B = min(hw, max_batch)`（ROTG4 Verify MK 上限 `64`、`c >= 22` で自動 AR へ移行）<br>コスト認識 Geometric-MLE Adaptive-K 既定 ON（`K_max(c)`: `c=1: 6`, `c=2..4: 3`, `c=5..21: 2`、`--no-dflash2-adaptive` で固定幅）<br>`dflash2_max_drafts = 6`（EXL3/BF16、FP8 MoE は `0`＝無制限）、`verify_draft_cap = 7` | TP Graph: N/A（1 GPU）<br>単一 GPU Verify Graph: `qwen3_5_qsa` の DFlash2 target で既定 ON（`SHELF_GRAPH_VERIFY` で上書き可） | **ON**（`SHELF_QWEN4_35B_MEGAKERNEL=1`・`BATCH=1`・`VERIFY=1`）<br>ROTG4: Decode/Batch/Verify `M <= 64`<br>BF16: Batch `M <= 16`・Verify `M <= 8` | `98754a17` ベース / 2026-12-18（1-GPU `c=1` GPU-MCU `K=4 + Dyn-K` 既定 ON・`c >= 2` 自動 `K=2` 固定）<br>`a48e0532` ベース / 2026-12-17（DFlash2 `B=64`・`K_max(c)`・Geometric-MLE Adaptive-K 既定 ON） | Radix Prefix Cache 併用時の DFlash2 境界スナップショット頻度最適化 |
| **Qwen4-35B-A3B** (`qwen4`) | **2 GPU** (`TP=2, EP=1`) | `2`（1 層 MTP） | MTP: `64`（ROTG4 時、`tp_size * ep_size <= 4` 許可、`c >= 33` で自動 AR）<br>BF16 KV 時: `0` | `wide_verify=false`, `multi_rank_async=true` (`Extended`, `world=2`):<br>`K >= 2`: `17 / 17`（`B=64` 有効時は予算優先）<br>`K = 1`: `9 / 9` | DFlash2: `B = min(hw, max_batch)`（ROTG4 時最大 `64`、`c >= 22` で自動 AR）、コスト認識 Geometric-MLE Adaptive-K 既定 ON（`K_max(c)` 適用）、`dflash2_max_drafts = 6`、per-shard coarse head・最適 Top-K・`sampled_ids_only` 既定 ON | **ON（既定 `64` 行まで）**<br>`SHELF_TP_HIP_GRAPH=1` | **ON**（2 GPU P2P fine-grained inbox 経由で Decode/Batch/Verify 対象、ROTG4 `M <= 64` / BF16 Batch `M <= 16`・Verify `M <= 8`） | `a48e0532` ベース / 2026-12-17（DFlash2 `B=64`・Adaptive-K 既定 ON 同期）<br>`4e868905` (2026-12-12) | `c=24..32` 帯での `Concentrate` / `Balanced` 切替点と EP2 との比較継続 |
| **Qwen4-35B-A3B** (`qwen4`) | **2 GPU** (`TP=1, EP=2`) | `2`（1 層 MTP） | MTP: `64`（ROTG4 時、`ep_size == 2` 許可、`c >= 33` で自動 AR）<br>BF16 KV 時: `0` | `wide_verify=false`, `multi_rank_async=true` (`Extended`, `world=2`):<br>`K >= 2`: `17 / 17`（`B=64` 有効時は予算優先）<br>`K = 1`: `9 / 9` | DFlash2: `B = min(hw, max_batch)`（ROTG4 時最大 `64`、`c >= 22` で自動 AR）、コスト認識 Geometric-MLE Adaptive-K 既定 ON（`K_max(c)` 適用）、`dflash2_max_drafts = 6` | **ON（既定 `64` 行まで）**<br>`axes_overlap_` により TP Segment Graph 経路を使用 | **ON**（`ep2` 分岐＋2 GPU P2P fine-grained inbox、ROTG4 `M <= 64`） | `a48e0532` ベース / 2026-12-17（DFlash2 `B=64`・Adaptive-K 既定 ON 同期）<br>`4e868905` (2026-12-12) | EP2 vs TP2 の高同時数（`c=8..16`）比較と `B=64` 下での `Concentrate` / `Balanced` 切替点の再確認 |
| **Qwen4-35B-A3B** (`qwen4`) | **4 GPU** (`TP=4, EP=1`) | `2`（1 層 MTP） | MTP: `64`（ROTG4 時、`fg4` 4-rank P2P 許可、`c >= 33` で自動 AR）<br>BF16 KV 時: `0` | `wide_verify=false`, `multi_rank_async=true` (`Extended`, `world=4`):<br>`K >= 2`: `17 / 17`（`B=64` 有効時は予算優先）<br>`K = 1`: `9 / 9` | DFlash2: `B = min(hw, max_batch, 16)`（ROTG4 時最大 `16`、`c >= 6` で自動 AR）、`dflash2_max_drafts = 6` | **ON（既定 `64` 行まで）**<br>`axes_overlap_` により TP Segment Graph 経路を使用 | **ON**（4-rank P2P `fg4` 4-slot ゼロ MALL フラッシュリング経由で Decode/Batch/Verify 対象、ROTG4 `M <= 64` / BF16 Batch `M <= 16`・Verify `M <= 8`） | `2026-12-17`（4-rank TP=4 一体型 Decode/Verify Megakernel・DFlash2 予算解禁） | `a48e0532` / 2026-12-17（4 ランクの一体型 Decode/Verify と DFlash2 の自動予算）
| **Qwen3.8-Flash-Next** (`qwen4`) | **2 GPU** (`TP=2, EP=1`, EXL3 Mod-2) | `2`（1 層 MTP） | MTP: `64`（ROTG4 時、`qwen4_flashnext_verify_batch_row_budget` 登録済み、`c >= 33` で自動 AR）<br>BF16 KV 時: `0` | `wide_verify=false`, `multi_rank_async=true` (`FlashNext`, `world=2`):<br>`K = 2, 3`: `17 / 17`（`B=64` 有効時は予算優先）<br>その他 `K`: `9 / 9` | DFlash2 は ROTG4 かつ TP 通信条件を満たす場合に最大 64 行。6 行を超えると通常の TP 実行を使う。`dflash2_max_drafts = 6`、`verify_draft_cap = 0` | **ON（既定 `64` 行まで）**<br>（`Decode M >= 4` / `Verify M >= 7` で自動適用） | **ON**（`SHELF_FLASHNEXT_MEGAKERNEL=1`・`BATCH=1`・`VERIFY=1`）<br>2-rank P2P (`fg4`) 永続 MK、ROTG4/BF16 とも Decode `1 <= M <= 3`・Verify `2 <= M <= 6`（上限を超える場合は通常の TP 実行に戻り、条件を満たせば TP Segment Graph を使用） | `c6bd9f73` / 2026-12-13（`exl3_mod2` + 2-GPU 永続 MK・`TP=2` カットオフ最適化） | `Verify M=3` 時の MoE P1 尾波解消と `TP=2` Prefill さらなる高速化 |
| **Qwen3.8-Flash-Next** (`qwen4`) | **4 GPU** (`EP=4, TP=1` / `--backbone-tp 2`) | `2`（1 層 MTP） | MTP: `64`（ROTG4 時、`qwen4_flashnext_verify_batch_row_budget` 登録済み、`c >= 33` で自動 AR）<br>BF16 KV 時: `0` | `wide_verify=false`, `multi_rank_async=true` (`FlashNext`, `world=4`):<br>`K = 2, 3`: `17 / 17`（`B=64` 有効時は予算優先）<br>その他 `K`: `4 / 4` | DFlash2 は 4 ランクで自動予算なし（`hw = 0`）。`dflash2_max_drafts = 6`、`verify_draft_cap = 0` | **ON（既定 `64` 行まで）**<br>`SHELF_TP_HIP_GRAPH=1` | **対象外（OFF）**（Flash-Next 永続 MK は `tp_size == 1, 2, 4` が対象） | `aab1f0e8` / 2026-12-13（MTP `B=64` 適用）<br>`4e868905` / `93a800b7` (2026-12-12) | `TP=4` 永続 MK との比較・推奨トポロジ見直しおよび `c=24..32` での予算上限再評価 |
| **Qwen3.8-Flash-Next** (`qwen4`) | **4 GPU** (`TP=4, EP=1`) | `2`（1 層 MTP） | MTP: `64`（ROTG4 時、`qwen4_flashnext_verify_batch_row_budget` 登録済み、`c >= 33` で自動 AR）<br>BF16 KV 時: `0` | `wide_verify=false`, `multi_rank_async=true` (`FlashNext`, `world=4`):<br>`K = 2, 3`: `17 / 17`（`B=64` 有効時は予算優先）<br>その他 `K`: `4 / 4` | DFlash2 は 4 ランクで自動予算なし（`hw = 0`）。`dflash2_max_drafts = 6`、`verify_draft_cap = 0` | **ON（既定 `64` 行まで）**<br>（MK 対象外 `M > 16` やフォールバック時に適用） | **ON**（`SHELF_FLASHNEXT_MEGAKERNEL=1`・`BATCH=1`・`VERIFY=1`）<br>4-rank P2P (`fg4`) 永続 MK、ROTG4/BF16 とも `M <= 16` | `aab1f0e8` / 2026-12-13（MTP `B=64` 適用）<br>`5f697658` (2026-12-13) | **TP4 永続 MK の `M <= 16 → 64` 拡張**および `c >= 24` 高並列帯での自動 AR 移行点再評価 |
| **Hy4-Flash** (`hy4_flash`) | **4 GPU** (`EP=4` / `TP=4` / `EP=2, TP=2`) | DFly2 既定 `4`（設定可能範囲 `2..5`） | DFly2: `192`（`Hy4GroupedPlan::max_rows`、`c >= 97` で自動 AR） | `default_adaptive_ar_min = 0`（同時数による強制 AR 無効、`SHELF_HY4_DFLY_ADAPTIVE=1` で受理率 EMA による動的 K / AR 切替＋`c > 16` で `K <= 4` クランプ） | DFly2: `B = 192`（`default_dfly2_auto_verify_budget(192)`）、`max_draft_tokens = 5` | TP Segment Graph: N/A<br>専用 HIP Graph: **ON**（`SHELF_HY4_GRAPH=1`・`SHELF_HY4_DRAFT_GRAPH=1`、全 peer P2P かつ `tp in {1,2}` または `tp=4,ep=1`） | なし（専用 HIP Graph + `Hy4GroupedPlan` 融合カーネル、`SHELF_HY4_DFLY_HEAD_SCREEN` は `tp <= 2 \|\| dfly_single_gpu` で既定 ON） | `2e6e1c7b` / `db55ac7a` (2026-12-11)<br>`158af78e` (2026-12-08) | 高同時数（`c=16..32`）での `adaptive_ar_min`・`B=192` 上限（`B=64/96/128` 比較）および `EP4` vs `TP4` トポロジ再評価 |

### 単一要求の Shadow N-gram

| 設定 | 既定値 | 適用条件と見直しの目安 | 基準 SHA・日付 |
| --- | --- | --- | --- |
| [Shadow の提案上限](mtp.md) | 基本 K | Qwen4-35B-A3B の単一 GPU 自律 MTP。明示指定で拡幅できる。検証幅の変更前後で Greedy の出力が一致するか、部分受理後とバースト境界を含めて再評価する | `ad6adc97`（2026-12-17） |

### 自動予算の適用条件

- MTP はモデルの行数フックが 64 以上を返し、`PP=1` で並列検証が有効な場合に適用する。TP と EP はそれぞれ 1、2、4 のいずれかで、積は 4 以下とする。`--backbone-tp` はこの積に含めない。CPU MoE、値のトレース、非 ROTG4 KV は対象外となる。Qwen4-35B-A3B は Verify Megakernel の有効化も必要とする。Flash-Next の 64 行はスケジューラーの予算で、永続カーネルの行数上限とは独立している。
- DFlash2 はチェーン検証で Executor が返す行数上限とバッチ上限の最小値（Qwen4 ROTG4 Verify Megakernel 構成では最大 64 行）を自動予算として使う。複数ランクでは TP 実行フックとランク間の共有通信領域が必要となる。TP=4 ではモデルの対応宣言、全ランクの受信領域とフラグ、同期用の連番と中断通知が必要で、EP との併用は対象外となる。既定でコスト認識 Geometric-MLE Adaptive-K が有効であり、並列度連動の上限 `K_max(c)`（`c=1`: 設定値、`c=2..4`: 最大 `3`、`c >= 5`: 最大 `2`）を適用する。行予算がある場合は、同じバッチで検証する各要求の `1 + K_i` の合計を予算内に収める。実効予算が 0 の場合は予算による自動 AR 移行を行わない。`--no-dflash2-adaptive` で固定幅へ切り替えられる。
- 正の `--spec-verify-budget` はバッチの上限まで優先する。DFlash2 のチェーン検証では、Executor が正の上限を返す場合、明示予算にもこの上限を適用する。自動 AR 移行には予算指定が 0 かつ `--spec-budget-policy auto` であることが必要となる。

### 事前充填の通信と MoE

| 設定 | 既定値 | 適用条件 | 最終調整 |
| --- | --- | --- | --- |
| `SHELF_TP_PREFILL_TI8` | `1` | 全方向 P2P、BF16、65 行以上。4 ランクは対称な 2 ペア間で ti8 圧縮、2 ランクは非圧縮。[通信条件](multi-gpu.md) | `af4abb96`（2026-12-13） |
| `SHELF_MOE_DOWN_COMBINE_FUSE` | `1` | [EXL3 grouped の出力領域再利用](quantization.md)と、4 ランクの 2-Shot および 2 ランクの `PairIntra` への MoE 入力融合。PairIntra では 65 行以上で、ローカルの部分和領域がエキスパート出力、共有出力、ゲート、選択重み、行番号と重ならない場合に融合する | `c6bd9f73` / 2026-12-13 |

### 確率的サンプリング

| 設定 | 既定値 | 適用条件と見直しの目安 | 最終調整 |
| --- | --- | --- | --- |
| [語彙を分割する Top-K](sampling.md#active-set-top-k-path) | 自動 | 全出力が確率的で同一の `1 <= top_k <= 64` を使い、作業領域に収まるときに 2 カーネルで処理する。語彙数や出力行数ごとの分割方法が変わったときに再評価する | `a299956f`（2026-12-16） |
| [`SHELF_SPEC_SAMPLING_COUPLING`](sampling.md#投機サンプリングカップリングshelf_spec_sampling_coupling) | `auto` | 単一 GPU・非分割出力層の MTP-2 並列検証および Qwen4-35B-A3B の GPU-MCU 経路（`c=1` 自律ループ MTP・`c=2..16` バッチ MTP）で、バッチ内の全出力要求が同一の `1 <= top_k <= 64` を使う確率的同質バッチに限り、提案と検証で乱数を共有する。Greedy や `K=0`・`K>64`、異種 `K` や Greedy との混在バッチ、事前計算した提案、DFA / DRY 制約、他の提案方式や複数 GPU は既定で対象外とし、経路変更時に適用範囲を再評価する | `25938e73`（2026-12-17） |

### 補足: その他のモデル系統（Qwen3.5 Dense / Qwen3.5 MoE 等）

- `default_mtp_drafts (K)`: `7`（`include/shelf/models/model_descriptor.h:68`）。Qwen4 系統で `mtp_num_hidden_layers != 1` の場合も `7`。
- `auto_verify_budget (B)`: `0`（`verify_batch_row_budget` フック未登録）。
- `k1_min / ar_min`（`AsyncVerifyProfile::Standard`）:
  - 1 GPU（`wide_verify=false`）: `k1_min = 3`, `ar_min = 7`。
  - 複数 GPU（`multi_rank_async=true`）: `world_size >= 4` は `5 / 5`、`world_size < 4` は `K >= 3` で `17 / 17`・`K < 3` で `9 / 9`。
- `dflash2_max_drafts`: `0`（モデル側の上限なし）。

---

## 2. 実装上の参照元（Single Source of Truth）

各既定値は以下のソースファイルで定義されている。既定値を変更する際は該当箇所と本表を必ず同期すること。

- **Verify 行数予算 (`auto_verify_budget`)・自動 AR フォールバック（MTP `B < 2 * active_sessions`、DFlash2 `B < 3 * active_sessions`）・`SpecBudgetPolicy`**:
  - `src/shelf/runtime/speculative_budget.cpp`（`default_mtp_auto_verify_budget`・`default_dflash2_auto_verify_budget`・`default_dfly2_auto_verify_budget`・`spec_auto_ar_fallback_triggered`）
  - `src/shelf/engine/serve.hip`（`MtpServeContext::wide_verify`・`auto_verify_budget`・`mtp_effective_verify_budget`）
  - `src/shelf/runtime/continuous_batcher.cpp`・`src/shelf/runtime/dflash2_spec_decoder.cpp`（DFlash2 予算適用・`pure_decode_mode` AR フォールバック・自動リシード復帰）
  - `src/shelf/models/hy4_flash/generate.hip`（DFly2 `Hy4GroupedPlan::max_rows = 192` 適用）
- **MTP 適応しきい値 (`k1_min` / `ar_min`)・`AsyncVerifyProfile`**:
  - `src/shelf/runtime/mtp/mtp_drafter.cpp`（`mtp_adaptive_drafts`・`SHELF_MTP_ADAPTIVE_K` / `SHELF_MTP_ADAPTIVE_K1_MIN` / `SHELF_MTP_ADAPTIVE_AR_MIN`）
  - `include/shelf/models/qwen4/model/mtp_verify.h`（`mtp_async_verify_profile`: `hidden=2560, layers=48, experts=512, topk=10` を `FlashNext`、他 Qwen4 を `Extended` へ分類）
- **モデル別 MTP / DFlash2 / DFly2 ドラフト長既定値**:
  - `src/shelf/models/model_descriptor.cpp`（`make_qwen4_capabilities`: `default_mtp_drafts`, `dflash2_max_drafts`）
  - `include/shelf/models/hy4_flash/residency.h`・`src/shelf/models/hy4_flash/residency.cpp`（`default_draft_tokens = 4`, `default_adaptive_ar_min = 0`）
- **HIP Graph 既定値**:
  - `src/shelf/runtime/executor.hip`（`tp_segment_graph_enabled`: `SHELF_TP_HIP_GRAPH` 既定 ON、`tp_segment_graph_verify_max_rows`: `SHELF_TP_HIP_GRAPH_VERIFY` 既定 `64`、`default_verify_graph_cache`）
  - `src/shelf/models/qwen4/exp/executor_definition.cpp`（`default_verify_graph_cache = (identity == "qwen3_5_qsa")`）
  - `src/shelf/models/hy4_flash/generate.hip`・`include/shelf/models/hy4_flash/graph.h`（`SHELF_HY4_GRAPH`・`SHELF_HY4_DRAFT_GRAPH`・`graph_topology`）
- **Megakernel 既定値・対象行数上限**:
  - `src/shelf/models/qwen4/exp/executor_definition.cpp`・`src/shelf/models/qwen4/moe/executor_definition.cpp`（`verify_batch_row_budget`・`verify_draft_cap`・`max_decode_graph_requests`）
  - `src/shelf/models/qwen4/model/megakernel_dispatch.hip`（`qwen4_35b_verify_batch_row_budget`・`qwen4_35b_megakernel_eligible`・`kQwen4_35bVerifyMaxM = 64`）
  - `src/shelf/models/qwen4/exp/megakernel_dispatch.hip`（`qwen4_flashnext_verify_batch_row_budget`・`qwen4_flashnext_megakernel_eligible`・`kQwen4FlashNextVerifyMaxM = 16`）
- **2 カーネル・64-CU 並列分割 Top-K および投機サンプリングカップリング (`SHELF_SPEC_SAMPLING_COUPLING`)**:
  - `include/shelf/kernels/optimized/sampling_limits.h`（`kStochasticPartitionedTopKMaxK = 64`・`kSamplingPreFilterGumbelFlag`）
  - `src/shelf/kernels/optimized/stochastic_sampling.hip`・`src/shelf/inference/execution/sampling_dispatch.hip`（2 カーネル並列分割 Top-K＋サンプリングディスパッチ）
  - `include/shelf/runtime/spec_sampling_coupling.h`・`src/shelf/runtime/spec_sampling_coupling.cpp`（`SpecSamplingCouplingMode::Auto` 既定・`parse_spec_sampling_coupling_mode`・`spec_coupling_active_for_request`・`target_row_needs_pre_filter_gumbel`）
  - `src/shelf/runtime/executor.hip`・`src/shelf/runtime/mtp/mtp_drafter.cpp`・`src/shelf/runtime/dflash2_spec_decoder.cpp`・`src/shelf/models/hy4_flash/generate.hip`・`src/shelf/models/qwen4/model/mcu_mtp_verify.hip`・`src/shelf/models/qwen4/model/mcu_batch_mtp.hip`・`include/shelf/runtime/gpu_mcu/sampling/in_wgp_sampling_engine.h`（系統別適用・GPU-MCU 連携および行単位フラグ設定）

---

## 3. 環境変数オーバーライド優先順位の要点

- **MTP 適応制御 vs `auto_verify_budget`**:
  - `SHELF_MTP_ADAPTIVE_K=0`、または `SHELF_MTP_ADAPTIVE_K1_MIN` / `SHELF_MTP_ADAPTIVE_AR_MIN` を明示指定した場合、`mtp_effective_verify_budget()` は `0` を返し、自動 `auto_verify_budget` は無効化される（明示 `--spec-verify-budget` 指定時はそちらを優先）。
- **TP Segment Graph Verify**:
  - `SHELF_TP_HIP_GRAPH_VERIFY` 未設定時は `64` 行まで ON。`0` で無効、`0` 以外の非空文字列で上限解除（`UINT32_MAX`）。
- **Hy4-Flash DFly2**:
  - `--spec-verify-budget` または `--spec-budget-policy`（`auto` 以外）を明示指定した場合、`adaptive_ar_min` は `0` として扱われ予算制御が優先される。

---

## 4. Prefix Cache / KV-Tier・マルチターンベンチ既定値

| 項目 | 既定値 | 参照元 | 備考 |
| :--- | :--- | :--- | :--- |
| `--prefix-cache-save-interval` | 4,096 トークン（`0` で定期保存を停止） | [保存と保持の条件](prefix_cache.md)・`0bb08b7e`（2026-12-13） | 長文でのホスト使用量、保存時のコピー量、分岐後に再計算するトークン数を併せて見直す |
| `shelf-bench multi-turn --mtp` | **OFF**（`--mtp` / `--mtp-drafts N` 指定時のみ ON、`N` 省略時はモデルの `default_mtp_drafts`） | `src/apps/bench/kv_tier_common.h`・`src/apps/bench/multi_turn.hip` | 既存 AR ベンチ CLI 互換を維持。MTP ドラフト長（Qwen4-35B-A3B `K=2`）・`auto_verify_budget`（`B=64`）は第 1 節の正本値から変更なし |
| `ColdPageCodec` バッチ上限（`PrefixCache` 経由） | `256` ページ／回（2 スロット非同期ステージング） | `src/shelf/runtime/prefix_cache.cpp`・`src/shelf/inference/state/cold_page_codec.hip` | `kv-tier` L2/L3 オフロード・復元での GPU パック／アンパックと D2H/H2D を二重バッファ化 |
| `KvTierAdapter` pinned 転送バッファ | 2 スロット × 最大 `32 MiB`（遅延確保・復元間再利用、`shutdown()` で解放） | `src/shelf/runtime/kv_tier_adapter.cpp` | 復元ごとのページング可能一時バッファ確保と二重 `lookup_prefix` を排除 |
| MTP Prefix Cache 併用時 `MtpSnapshotCache` 上限 | 最大 256 件かつ保存データ合計 1 GiB | `src/shelf/engine/serve.hip`・`src/shelf/runtime/mtp/mtp_drafter.cpp` | KV リング、隠れ状態、トークン列の合計で判定する。件数か容量が上限を超えると、最後の参照が古いものから削除する |
| RotG4 L2 ホスト KV 併用時の Prefix Cache 定期保存 | 通常の `prefix_cache_->save_interval()` に従う | `src/shelf/runtime/continuous_batcher.cpp`・`src/shelf/inference/prefix/prefix_kv_cache.cpp` | ホストへの退避時にキャッシュ索引を更新する。階層 KV の有無で保存間隔を変えない |
| RotG4 L2 ホスト KV メモリ余裕ガード | `MemAvailable` に対し `max(4 GiB, 10%)` を確保（`SHELF_KV_HOST_ALLOW_OVERCOMMIT=1` で解除可） | `src/shelf/runtime/memory_plan.cpp`・`src/shelf/runtime/tp/tensor_parallel.cpp` | TP/EP 全ランクの合計と PP ステージの累計を検査する。空き容量が不明な場合も確保を拒否する |

---

## 5. サーバーと計算プロセスの既定値

以下は標準入出力で通信する実行経路に適用する。位置引数で単発生成する `inkling2` は対象外で、`pong` を返さない。Qwen の内蔵 MTP の判定では、必須テンソルと量子化用の付随データがそろい、ヘッダーに記載された範囲がファイル内に収まることを確認する。

既定構成の解決は **C++ `shelf-compute` を単一の正本（Single Source of Truth）** とし、`shelf-server` はユーザー明示の上書きのみを転送して `pong.capabilities` から解決結果を受け取る薄いパススルーとして動作する。最小引数起動（`--model-dir` のみ）で `shelf-compute`・`shelf-server` とも同一の推奨構成へ解決され、無損失 KV や AR 単独実行が必要な開発・検証・ベンチ比較では `--kv-cache-dtype bf16 --no-mtp`（`--no-mtp` は `--mtp-drafts 0` でも可）で確実に切り替えられる。ベンチマーク用 CLI の `shelf-bench` は従来どおり明示 AR / BF16 互換（`multi-turn` は `--mtp` オプトイン、`pp` / `tg` / `quality` は既定 `bf16`）を維持する。

| 項目 | 統一既定値（`shelf-compute` / `shelf-server`） | 解決ルールと開発者オプトアウト | 参照元 |
| :--- | :--- | :--- | :--- |
| `--kv-cache-dtype` | **`auto`** | `auto` は RotG4 対応かつ `head_dim=256` のモデル（`Qwen4` / `Qwen3.8-Flash-Next` / `Qwen3.8` / `Qwen3.6` / `Qwen3.5`）で `rotg4:k4v4`（`--kv-tier-dir` 併用時は `rotg4:k4v4:s0`）、`Hy4-Flash` で `octave`、`Mistral 5` で `rotg4:k4v4:s16`（DSA 有効かつ `dsa.fp8_kv_cache=true`、`head_dim=256` の場合、それ以外は `bf16`）、非対応モデル（`PLaMo-3` / `Hy-MT3` 等）で `bf16` を選択。オプトアウト: `--kv-cache-dtype bf16` / `fp8` / `rotg4[:...]` を明示。解決値は `pong.capabilities.kv_cache_dtype` へ出力 | `src/apps/compute/compute_cli.cpp`・`src/shelf/models/mistral5/config.cpp`・`src/apps/compute/hy4_compute.cpp`・`src/shelf/models/model_descriptor.cpp` |
| `--mtp-kv-cache-dtype`（Mistral 5） | **`auto`** | 主層が RotG4 なら FP8、BF16 なら BF16、FP8 なら MTP の DSA 設定に従う。`fp8`、`bf16`、`rotg4[:k4v4\|k5v4][:s0\|s16]` で上書き可能。確保した形式は `pong.capabilities.mtp_kv_cache_dtype` で確認できる。 | `src/shelf/models/mistral5/config.cpp` |
| `--mtp` / `--no-mtp` / `--mtp-drafts` | **`auto`**（3 値: `Auto` / `ForceOn` / `ForceOff`） | `Auto` 時は競合投機（`--dflash2-model-dir` / `--dfly-dir` / `--ngram` 単独 / `--ngram-cache` / `--dump-logits`）および非対応構成（`PP>1` / `loop-depth!=1` / `qwen35` の Dense・MoE で TP または EP が 2 以上）でなく、C++ の safetensors / マニフェスト検査で有効な内蔵 MTP 重みを確認できた場合に自動有効化（モデル既定提案数: 1 層 Qwen4 は 2・単一 GPU c=1 GPU-MCU は `K=4+Dyn-K`、その他 Qwen は 7、Mistral 5 は `min(depth, 3)`）。重みがない場合はエラーにせず AR へフォールバック。`ForceOn`（`--mtp` / `--mtp-dir` / `--mtp-drafts N > 0`）は重み欠落時に明確なエラーを返す。`ForceOff`（`--no-mtp` / `--mtp-drafts 0`）は内蔵重みがあっても MTP を無効化。解決値は `pong.capabilities`（`mtp_enabled` / `mtp_auto` / `mtp_drafts` / `spec_mode` 等）へ出力 | `src/apps/compute/compute_cli.cpp`・`src/apps/compute/mistral5_compute.cpp`・`src/apps/compute/stdio_server.hip`・`src/shelf/models/model_descriptor.cpp` |
| `--max-seq-len` | **`auto`** | `auto` は `min(モデルネイティブ上限, 131072)` を目標とし（`PLaMo-3` は `2048`、`Mistral 5` は最大 `4096`）、VRAM 逼迫時は利用可能 KV 容量に収まる範囲へ自動縮小（原則 1024 トークン単位。これ未満はページ単位または残りの範囲内）。明示 `--max-seq-len N` は常に最優先。解決値は `pong.capabilities.max_seq_len` を経由して `/v1/meta`・`/v1/models`・起動バナーへ反映 | `src/apps/compute/compute_cli.cpp`・`src/apps/compute/mistral5_compute.cpp`・`src/apps/compute/hy4_compute.cpp`・`src/shelf/runtime/memory_plan.cpp`・`src/shelf/engine/compute_session.hip` |
| マルチ GPU 並列構成 | `shelf-compute` が自動解決（`shelf-server` は `--resolve-parallel` へ問い合わせ） | 並列フラグがすべて未指定の場合のみ [モデル別の自動選択表](../user/multi-gpu.md#複数-gpu-での自動選択) を適用。サーバーは解決済みの非既定値を子に渡し、再選択を防ぐ。TP、EP、PP、DP、BB-TP のいずれかを明示すると既存の明示指定経路を使う | `src/shelf/models/model_descriptor.cpp`・`src/apps/compute/compute_cli.cpp`・`src/apps/compute/hy4_compute.cpp`・`src/apps/server/shelf_server.py` |


統一既定解決器（C++ Single Source of Truth）の基準は 2026-12-18（旧最小起動基準 `453f2ea4`・複数 GPU 自動選択基準 `4191e695` を統合）。モデルの重み構成や並列ローダーの対応範囲が変わった場合は自動選択の条件を見直す。MTP の判定は C++ のモデルプローブ（`src/shelf/models/model_descriptor.cpp`）が索引に記載されたシャード、または単一の `model.safetensors` のヘッダーを参照し、量子化マニフェストがある場合は論理名と物理テンソルを照合する。

通常の KV プールでは予約ページと末尾 1 トークンの余裕を確保する。自動設定の TP・EP は各ランクが確保できるページ数の最小値にそろえる。PP は先頭段から後段へページ番号を複製するため、後段から順に容量を決め、先頭段の割り当てを全段で利用可能な範囲に収める。DP はレプリカごとの確定値の最小値を公開する。RotG4 のホスト退避時は VRAM 枠とホスト容量を別々に検査する。PLaMo 3 ではモデルの窓幅と位置上限を考慮し、最大 2048 の固定枠を確保する。
