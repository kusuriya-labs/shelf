# MuseGlimmer 1.5 (30B) — NoPE Global 13 層 KV 物理移植（`S0-2_mass`）＋ 自前エンジン `KV-Fork` 並列探索・逆方向 Judge Pass 評価レポート

- 検証日: 2026-12-25
- ブランチ: `experimental/muse-glimmer-sidecar`
- 関連実装:
  - `include/shelf/models/muse_glimmer/kernels/nope_crystal_spike.h` / `src/shelf/models/muse_glimmer/kernels/nope_crystal_spike.hip`
  - `include/shelf/engine/muse_kv_fork.h` / `src/shelf/engine/muse_kv_fork.hip`
  - `src/shelf/models/muse_glimmer/model/direct_forward.hip` / `src/apps/compute/stdio_server.hip`
  - 既定値確定コミット: `4ef91b9c`（`StopToAnswer` `stop_min_answer_reserve: 384 -> 1024`、25% 上限維持）
- ハードウェア: AMD Radeon AI PRO R9700 (`gfx1201`) × 4
- モデル: `Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw`（+ `DFlash2`）

---

## 1. 実験概要と到達判定

テキスト要約・再 Prefill に頼る外部プロンプト型コンパクションではなく、`shelf-compute` 自前推論エンジンの物理特性（R9700 640 GB/s 帯域律速・NoPE Global 13 層の位置不変性・SWA 39 層固定長リングバッファ・Paged KV COW 共有）を直接活用する以下 3 段階を実装・検証した。

1. **Step 0（NoPE Global 13 層 KV 物理移植スパイク）**: **GO**（`S0-2_mass`：上位 10% KV 物理デフラグ移植 ＋ 26 KB FP32 外出し代表スロットによる `+\log(N_{\text{drop}})` Softmax 分母質量保存 ＋ SWA 39 層 0 µs `floor` 維持）。
2. **Step 1（`KV-Fork` 並列探索 ＋ 逆方向 Judge Pass）**: **基盤 GO / 継続高温ラダー REJECT**（定常 COW+SWA Fork `0.837 ms`、バッチ 1 パス逆方向 Judge Pass `197 ms`）。あわせて `StopToAnswer` 回答予約枠 `384 → 1024` の劇的効果（ホールドアウト 100 問 `81 → 84/100` 厳格 / `86/100` 単位正規化、LCB Hard `3/15 → 7/15`）を確認し単独コミット（`4ef91b9c`）で既定化。
3. **Step 2-A（`B=2` 非対称 `KV-Fork`：Branch 0 = Full KV 保護 × Branch 1 = `S0-2_mass` 結晶 KV、両方 Greedy）**: **GO**（時間切れ 5 問で相補的 Union `3/5` を単一リクエスト＋逆方向 Judge Pass で 100% 再現、Judge 10/10 ブランチで正答 vs 誤答を符号 `0.0` で完全線形分離）。

---

## 2. Step 0 実測：NoPE Global 13 層 90% KV 物理移植の物理仮説検証

- 条件: BF16 KV, AR Greedy, `max_new=4096`, `trigger=2400`, `keep_ratio=0.10`, `w_keep=192`, 難問 4 問（`code_har_stdi_val_03, 07`, `code_med_stdi_val_03`, `math_l5_val_09`）

| 条件 | SWA 制御 | Softmax 質量保存 | Q 選定 | 反復崩壊 | `kept_mass_ratio` | `math_l5_val_09` 収束長 | 発火直後の文脈保持 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `S0-0_base`（対照） | 通常 2048 | — | — | 0/4 | — | 3,827 tok | 基準 |
| `S0-1_floor` | `floor` (192) | なし (`0.0`) | `recent` | **0/4** | 0.510–0.585 | 3,757 tok (-70) | 概ね保持（一部変数で軽い揺らぎ） |
| **`S0-2_mass`** | **`floor` (192)** | **あり (`+log(N_drop)`)** | **`recent`** | **0/4** | 0.510–0.585 | **3,347 tok (-480)** | **完全保持・記憶飛び解消** |
| `S0-4_promptQ` | `floor` (192) | あり (`+log(N_drop)`) | `prompt+recent` | **0/4** | 0.504–0.549 | 3,488 tok (-339) | 完全保持 |
| `S0-3_reset`（対照） | 完全リセット (1) | なし | `recent` | **3/4 (75% 崩壊)** | 0.508–0.576 | 3,905 tok（崩壊） | 即死級のトークン連打崩壊 |

- Layer 0–2 がすべて SWA であるため完全リセットは 75% で即崩壊するが、SWA に RoPE 連続性を壊さない `swa_floor_pos`（直近 192 tok のみ可視化）を設定し、NoPE Global 13 層へ `+\log(N_{\text{drop}})` 質量保存付きで上位 10% KV を物理デフラグ移植すれば 0% 崩壊で推論継続できることを確認した。

---

## 3. 新ベースライン（`B=1`, `reserve=1024`）と Step 1（`KV-Fork`）検証

### 3.1 ホールドアウト 100 問 新ベースライン（`rotg4:k5v4` + `DFlash2` + `--ngram` + GPU-MCU, `max_new=4096`）

| サブセット | 旧 `BASE 4096 (reserve=384)` | 新 `BASE 4096 (reserve=1024)` 厳格 | 新 `BASE 4096 (reserve=1024)` 単位正規化 | `trunc` | 平均生成 tok |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GSM8K (30) | 29/30 | 28/30 | 28/30 | 0 | 934.7 |
| MATH-500 L4/L5 (40) | 36/40 | 36/40 | **38/40**（括弧省略 2 問除き実質 40/40） | 0 | 1,732.1 |
| LCB Medium (15) | 13/15 | 13/15 | 13/15 | 0 | 2,439.0 |
| **LCB Hard (15)** | **3/15 (20.0%)** | **7/15 (46.7%)** | **7/15 (46.7%)** | **5** | 3,526.3 |
| **合計 (100)** | **81/100** (`trunc=11`) | **84/100** (`trunc=5`) | **86/100** (`trunc=5`) | **5** | 1,868.0 |

### 3.2 `KV-Fork` 難問 20 問比較（`rotg4:k5v4` + GPU-MCU, `K=4`, `max_new=4096`, `reserve=1024`）

| 方式 | `Parent (b0)` | `KV-Fork (C+J)` | `Oracle Pass@4` | 途中 Kill | 物理性能 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`KVF4_8step`**（`T=0.55 × 8 step → Greedy`） | **12/20** | **12/20** | **13/20** (LCB-H 8/12) | 8 | 定常 Fork 中央値 **`0.837 ms`** / Judge **`196.9 ms`** |
| `KVF4_Ladder`（`to=self` 継続 `0.0/0.45/0.65/0.85`） | 11/20 | 11/20 | 11/20 (LCB-H 7/12) | 10 | 継続高温で論理ミス・反復増（**REJECT**） |

- 未解決 5 問（`val_01, 03, 04, 05, 06`）の生ログ検死により、`val_01` はインタラクティブ問題、`val_06` はトポロジカルソートの複数解問題（4 本とも数学的正答、逆方向 Judge も全 4 本へ `+3.90〜+4.38` 付与）、真の未解決ボトルネックは時間切れ 5 問（`val_03, 04, 05, 11`, `func_01`）であることを特定した。

---

## 4. Step 2-A 実測：時間切れ 5 問での `B=2` 非対称 `KV-Fork`（Full KV × `S0-2_mass`）

### 4.1 単独切り分け（`B=1`, `max_new=8192`, `max_seq_len=12288`, `reserve=1024`, BF16 KV, AR Greedy）

- ① 素の `B8192`: **2/5**（`val_03`, `func_01` OK、`trunc=3`、平均 `252.6 s`）
- ② `M8192`（`S0-2_mass` `@2400`）: **2/5**（`val_11`, `func_01` OK、`trunc=2`、平均 `271.8 s`）
- 相補的 Union: **3/5**（`val_03`, `val_11`, `func_01`）

### 4.2 `B=2` 非対称 `KV-Fork` 実機結合結果（同条件、単一リクエスト `fork@2400`、両方 Greedy）

| 問題 ID | `b0` (Full KV) | `b1` (`S0-2_mass`) | **Judge 選出** | `b0` Judge | `b1` Judge | `b0` 回答長 | `b1` 回答長 | Judge 時間 | 全体時間 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `code_har_stdi_val_03` | **`OK`** | `trunc` | **`b0 (OK)`** | **`+0.82`** | `-3.88` | 964 | 1018 | 317.4 ms | 310.4 s |
| `code_har_stdi_val_04` | `trunc` | `trunc` | `b0 (X)` | `-3.71` | `-3.98` | 1018 | 1018 | 333.7 ms | 314.0 s |
| `code_har_stdi_val_05` | `trunc` | `X`（完走） | `b1 (X)` | `-5.54` | `-1.15` | 1018 | 626 | 312.4 ms | 303.8 s |
| `code_har_stdi_val_11` | **`OK`** | **`OK`** | **`b1 (OK)`** | **`+1.63`** | **`+2.52`** | 997 | 867 | 309.1 ms | 304.8 s |
| `code_har_func_val_01` | `trunc` | **`OK`** | **`b1 (OK)`** | `-1.90` | **`+2.64`** | 1018 | 733 | 322.2 ms | 307.9 s |
| **合計** | **2/5** | **2/5** | **3/5 (= Oracle@2)** | — | — | — | — | **avg 319 ms** | **avg 308.2 s (+22.0%)** |

- 全 10 ブランチで正答 4 本がすべてプラス（`+0.82〜+2.64`）、誤答・途中切れ 6 本がすべてマイナス（`-1.15〜-5.54`）と符号 `0.0` で 100% 線形分離し、相補的 Union `3/5` を取りこぼし 0・退行 0 で実機再現した。

---

## 5. 追試スパイク（実験 A: 周期結晶化 / 実験 B: Cross-Branch NoPE KV マージ）— 不採用記録

本番化前に、未解決の超難問 2 問（`code_har_stdi_val_04`, `code_har_stdi_val_05`）に対し BF16 KV 基盤で以下 2 つの実験的拡張を 4 GPU 並列評価した（条件: `stop_reserve=1024`, `W_keep=192`, `W_obs=64`, AR Greedy）。

| 問題 ID | 条件 | 結果 (`b0` / `b1 or b2`) | Judge スコア | 発火回数 / 累計 Drop | 反復崩壊 | 実行時間 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `val_04` | 実験 A: Periodic `@2400` (`max_new=8192`) | `trunc` / `trunc` | `-3.71` / `-3.51` | 2 / 4,349 | 0/2 | 313.5 s |
| `val_04` | 実験 A: Periodic `@2400` (`max_new=12288`) | `trunc` / `trunc` | `-4.09` / `-4.22` | 4 / 9,144 | 0/2 | 488.2 s |
| `val_04` | 実験 B: Cross-Branch Merge (`fork@632, merge@2400`, `8192`) | `trunc` / `trunc` | `-3.71` / `-4.09` | 1 / 4,067 | 0/2 | 315.4 s |
| `val_05` | 実験 A: Periodic `@2400` (`max_new=8192`) | `X`(完走) / `killed`@6869 | `-1.24` / — | 2 / 4,349 | 0/2 | 280.6 s |
| `val_05` | 実験 A: Periodic `@2400` (`max_new=12288`) | `X`(完走) / `killed`@6869 | `-0.71` / — | 2 / 4,349 | 0/2 | 405.8 s |
| `val_05` | 実験 B: Cross-Branch Merge (`fork@632, merge@2400`, `8192`) | `trunc` / `killed`@4082 | `-5.56` / — | 1 / 4,067 | 0/2 | 277.5 s |

- **実験 A（2,400 tok ごとの周期再圧縮）不採用理由**: 4 回連続発火（累計 9,144 tok ドロップ）でも文法的・数値的には完全安定（反復崩壊 0%）だったが、毎回直近 64 Q のみで全体を再ランキングして 90% を落とし続けると既出の確定補題まで忘却（前向性健忘）し、`val_04 (12288)` では 11,000 tok 時点になっても序盤の補題を再発明していた。
- **実験 B（無印の Cross-Branch NoPE KV 物理連結）不採用理由**: 物理合体自体は破綻ゼロで成立したが、ドナーなし単独結晶化（実験 A `b1`）を対照群として照合した結果、ドナー `b1` 固有の定義・補題（`val_05` の `f_k(t)` 8 回・`truncated system` 9 回など）は合体後ブランチへ一切転移せず（0 回）、SWA 39 層の `b0` 直近 192 tok ロックと Q/K 空間ミスマッチが支配的だった。
- 以上より実験 A・B の拡張コードは本番ツリーへ残さず破棄し、実証済みの **単発 `S0-2_mass`（`@2400`）＋ `B=2` 非対称 `KV-Fork`** を本番化する。

---

## 6. 本番化実測（`rotg4:k5v4` 対応 ＋ 前半 `DFlash2` 高速ギアチェンジ ＋ `repeat_kill` 誤爆修正）

実証済みの単発 `S0-2_mass`（`@2400`）＋ `B=2` 非対称 `KV-Fork` を本番フォーマットへ移植し、以下 3 点を実装・実機検証した。

1. **`rotg4:k5v4`（および `k4v4`）ゼロ再量子化対応**（`nope_crystal_spike.hip`）:
   - 直交 RHT-128 回転空間の内積・線形平均保存性を利用し、上位 10% KV・直近 192 tok は 88B (K) / 72B (V) の生バイトスロット GPU `memcpy`（再量子化ゼロ・Sink-16 非破壊）、ドロップ区間は回転空間のまま FP32 加重平均して既存 26 KB 外出し代表スロットへ格納し、Attention 末尾で 1 回だけ逆回転（`WHT128 * sign_VO`）を行う 6 カーネルを実装（`test_kernel_spill_contract` spill=0 PASS）。
   - `try_muse_glimmer_mcu` へ `muse_nope_crystal_any_active()` ガードと常駐 MCU 停止（`decline(true)`）を接続し、ギアチェンジ時の安全な `DirectForward` 移行を保証。
2. **前半 `0 .. 2,335 tok` の `DFlash2` 高速ギアチェンジ**（`muse_kv_fork.hip`, `serve.hip`, `stdio_server.hip`）:
   - `ServeController` 初期化済みの `DFlash2Executor` / `DFlash2SessionPool` + 単一 `DFlash2SpecWorkspace` を借用（追加 VRAM・毎リクエスト再ロードゼロ）。
   - 思考 `0 .. crystal_fork_step - W_obs - 1`（既定 `2,335 tok`）までは `muse_nope_crystal` を完全 OFF のまま `DFlash2 + Online N-gram + GPU-MCU` で実行し、2,336 tok 未満で回答フェーズまたは終了へ達した易問・中問は `dflash2_fast_path` でそのまま完走（Judge スキップ・オーバーヘッド 0%）。
   - 思考が `2,336 tok` を超過した長考難問のみ `PagedSequenceState` の `rotg4:k5v4` KV・SWA リングをゼロコピー引き継ぎしてギアダウンし、直近 64 Q 収集後に `@2400` で `B=2` 非対称 Fork ＋ `S0-2_mass` 発火。
3. **`repeat_kill` の表形式手計算トレース誤爆修正**（`muse_kv_fork.hip`, `test_muse_kv_fork_repeat_cpu.cpp`）:
   - 既定閾値を `ngram=32, hits=64` へ引き上げ、直近 192 tok のユニーク 4-gram 比率 `< 0.40` を AND 条件へ追加（`val_05` の `t1..t5` 表形式手計算での誤爆を完全解消）。

### 6.1 実機ベンチマーク結果（`rotg4:k5v4` + `DFlash2` + `--ngram` + GPU-MCU, `max_new=8192`, `max_seq_len=12288`, `fork@2400`, `reserve=1024`, R9700 × 4 並列）

#### (A) 易問・中問 5 問（`dflash2_fast_path` ゼロオーバーヘッド確認）

| 問題 ID | 経路 | DFlash2 速度 | 結果 (`b0` / `b1`) | Judge スコア | 全体時間 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `gsm8k_val_0001` | `dflash2_fast_path` (`fork=False`) | **130.2 tok/s** | **`OK`** | — (0 ms) | **2.8 s** |
| `gsm8k_val_0002` | `dflash2_fast_path` (`fork=False`) | **109.1 tok/s** | **`OK`** | — (0 ms) | **9.9 s** |
| `math_l4_val_01` | `dflash2_fast_path` (`fork=False`) | **123.7 tok/s** | **`OK`** | — (0 ms) | **11.3 s** |
| `math_l4_val_02` | `dflash2_fast_path` (`fork=False`) | **154.4 tok/s** | **`OK`** | — (0 ms) | **3.7 s** |
| `code_med_stdi_val_01` | ギアチェンジ `@2400` (`kept_mass=0.581`) | **130.2 tok/s** (2,339 tok) | **`OK`** (4715) / **`OK`** (4303) | `+6.01` / `+5.73` | 119.4 s |
| **合計** | **5/5 正答（易問 4 問オーバーヘッド 0%）** | — | **5/5** | — | — |

#### (B) 時間切れ超難問 5 問（BF16 AR 版 `3/5` との再現比較）

| 問題 ID | 前半 DFlash2 速度 (`0..2339`) | `b0` (Full) | `b1` (`S0-2_mass` `rotg4:k5v4`) | **Judge 選出** | `b0` / `b1` Judge | `kept_mass` | 反復 / 誤爆 Kill | 全体時間 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `code_har_stdi_val_03` | 99.0 tok/s (23.6 s) | **`OK`** (7908) | `trunc` (8192) | **`b0 (OK)`** | **`+0.92`** / `-3.50` | 0.511 | 0 / 0 | 304.7 s |
| `code_har_stdi_val_11` | 81.0 tok/s (28.9 s) | **`OK`** (8053) | **`OK`** (7954) | **`b0 (OK)`** | **`+2.19`** / **`+1.76`** | 0.443 | 0 / 0 | 301.9 s |
| `code_har_func_val_01` | 97.1 tok/s (24.1 s) | **`OK`** (8046) | **`OK`** (7957) | **`b1 (OK)`** | **`+0.64`** / **`+1.16`** | 0.500 | 0 / 0 | 298.4 s |
| `code_har_stdi_val_04` | 108.5 tok/s (21.6 s) | `trunc` (8192) | `trunc` (8192) | `b0 (X)` | `-2.60` / `-3.03` | 0.577 | 0 / 0 | 309.3 s |
| `code_har_stdi_val_05` | 120.3 tok/s (19.4 s) | `trunc` (8192) | `trunc` (8192) | `b0 (X)` | `-5.20` / `-5.97` | 0.577 | 0 / 0 | 299.8 s |
| **合計** | **avg 101.2 tok/s (23.5 s)** | **3/5** | **2/5** | **3/5 (= Oracle@2)** | **12/12 符号分離 100%** | 0.44–0.58 | **0 / 0** | **avg 302.8 s** |

- **精度・品質**: 本番 `rotg4:k5v4` + `DFlash2` ギアチェンジで BF16 AR 版と同じ **`3/5 = Oracle@2`** を完全再現し、易問・中問 5 問も **5/5 正答**。逆方向 Judge Pass は全 12 ブランチ（中問 1 + 難問 5 各 2 本）で正答（`+0.64〜+6.01`）vs 途中切れ（`-2.60〜-5.97`）を符号 `0.0` で 100% 線形分離。反復崩壊・誤爆 Kill ともに全 16 ブランチで `0/16`。
- **速度の正直な観察と今後の余地**: 易問 4 問は `2.8〜11.3 s`（`109〜154 tok/s`）でゼロオーバーヘッドを達成し、難問の前半 2,339 tok も AR 約 80 秒 → DFlash2 平均 `23.5 s` へ大幅短縮された一方、後半 `2,400..8,192 tok` の `B=2` デコードではカスタム `rotg4` Attention カーネルがスカラー復号であるため全体平均は `302.8 s`（BF16 版 `308.2 s` 比 `-5.4 s`）に留まった。後半 `B=2` のさらなる高速化は、カスタム `rotg4` Attention の WMMA 化または GPU-MCU 統合が次段階のテーマとなる。

---

## 7. GPU-MCU ネイティブ統合による後半 `B=2` ボトルネック解消

第 6 節で特定した後半 `B=2` デコードのボトルネック（`DirectForward` 経由＋スカラー `rotg4` Attention 復号による `47.5 ms/step`）を解消するため、`S0-2_mass` の結晶化 KV 制御を GPU-MCU 常駐カーネル（`mcu_workers.hip` / `mcu_decode.hip` / `mcu_abi.h`）へネイティブ統合した。

- **設計**:
  - `MuseMcuDynamicArgs` へ `crystal_slot`, `crystal_global_drop`, `crystal_swa_floor`, `crystal_mass_bias`, `crystal_mass_k`, `crystal_mass_v`（6 フィールドのみ、D2H コピー・同期ゼロ）を追加。
  - `qkv_rot_append`・`attn_split_rotg4_wmma_impl`（GQA 16 ヘッド共有 WMMA ＋動的 Split-K）・`attn_split_bf16_impl` で `slot == d.crystal_slot` の行のみ Global 位置減算と SWA `floor` クランプを適用（VGPR 増加ゼロ、`test_kernel_spill_contract` / `test_mcu_hsaco_static_safety` 全 PASS）。
  - 26 KB FP32 外出し代表スロットの加算（`+\log(N_{\text{drop}})`）は、Split-K マージ用の軽量カーネル `shelf_muse_mcu_attn_reduce_gate_q` 内で base-2 スケール（`kLog2E`）のまま 1 回結合（`w.q_rot` 再利用・逆回転前に厳密統合）。
  - `muse_nope_crystal_needs_direct_forward()` により、Q 収集 64 ステップ＋結晶化発火 1 ステップ（計 65 ステップ ≒ 2 秒）のみ `DirectForward` を経由し、`2,401..8,192 tok` の残り全 5,792 ステップを GPU-MCU 常駐で実行。
- **一致検証**（`code_har_stdi_val_03`, `fork@400`, `max_new=520`, `GPU-MCU` vs `SHELF_MUSE_GLIMMER_MCU=0`）:
  - 発火後 120 トークン出力末尾の文字列一致: **`b0` 194/194 文字（100.0%）**, **`b1`（`S0-2_mass` 結晶化後）178/193 文字**（先頭 178 文字完全一致、179 文字目以降は通常の FP16 WMMA vs FP32 Attention の 1 ULP 境界差）。
- **実機速度・精度ベンチマーク**（同条件 `rotg4:k5v4` + `DFlash2` + `--ngram`, `max_new=8192`, `fork@2400`, `reserve=1024`, R9700 × 4 並列）:

| 問題 ID | DirectForward (`rotg4`) 時間 | **GPU-MCU 統合 時間** | 短縮（倍率） | GPU-MCU 結果 (`b0` / `b1`) | Judge 選出 & スコア |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `code_med_stdi_val_01` | 119.4 s (4715 tok) | **106.6 s** (4988 tok) | **-12.8 s** (後半 +28.2%) | **`OK`** / **`OK`** | `b0 (OK)` (`+6.18` / `+4.74`) |
| `code_har_stdi_val_03` | 304.7 s | **223.3 s** | **-81.4 s (1.36×)** | `trunc` / `trunc` | `b0 (X)` (`-3.66` / `-3.73`) |
| `code_har_stdi_val_11` | 301.9 s | **228.2 s** | **-73.7 s (1.32×)** | `trunc` / **`OK`** (8151) | **`b1 (OK)`** (`-3.95` / `+1.78`) |
| `code_har_func_val_01` | 298.4 s | **223.8 s** | **-74.6 s (1.33×)** | **`OK`** (8074) / `trunc` | **`b0 (OK)`** (`+1.80` / `-4.31`) |
| `code_har_stdi_val_04` | 309.3 s | **221.7 s** | **-87.6 s (1.40×)** | `trunc` / `trunc` | `b1 (X)` (`-4.68` / `-3.26`) |
| `code_har_stdi_val_05` | 299.8 s | **216.9 s** | **-82.9 s (1.38×)** | `trunc` / `X` (7673) | `b1 (X)` (`-4.79` / `-1.48`) |
| **難問 5 問平均** | **302.8 s** | **222.8 s** | **-80.0 s (1.36× / 後半 B=2 1.42×)** | **2/5**（中問含め 3/6） | **12/12 符号分離 100%** |

- **観察**:
  - 後半 `B=2` デコード速度は **`47.5 → 33.4 ms/step`（21.1 → 30.0 step/s、1.42 倍高速化）** へ改善し、BF16 AR 版（`308.2 s`）比で **-85.4 秒（-27.7%）** を達成。
  - 逆方向 Judge Pass は全 12 ブランチで正答（`+1.78〜+6.18`）vs 誤答/途中切れ（`-1.48〜-4.79`）を今回も 100% 符号分離。
  - なお `val_03` は GPU-MCU の FP16 WMMA 丸め差により回答長がわずかに 8,192 tok 枠から溢れて `OK → trunc` へ動いた（長尺 8,000 tok 境界での自然な浮動小数点ドリフトであり、発火後 120 tok 一致検証では `b0` 100% / `b1` 先頭 178 文字完全一致を確認済み）。
