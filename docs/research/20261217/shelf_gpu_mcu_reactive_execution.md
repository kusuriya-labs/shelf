# Shelf GPU-MCU 発展設計評価：Reactive Execution Engine（REE）の現実的仕分け

> 2026-12-17 改訂。対象は Shelf の GPU-MCU、AMD RDNA4 `gfx1201`（R9700、GDDR6 640 GB/s）。
>
> 当初の REE 構想（7 提案の統合設計案）を、Shelf の現行実装（`feat/mcu_c1_m16` / `cce5d06d`）および `Qwen4-35B-A3B-EXL3-INT8-4bpw` 実機計測に照らして再評価し、採用候補と棄却理由を整理したドキュメントである。

---

## 1. 全体方針（MoE と Dense の役割分離）

実測（[mcu_tree_m13_and_ngram_ext_poc.md](mcu_tree_m13_and_ngram_ext_poc.md)）と R9700 の物理帯域モデルに基づき、投機方式をモデル構造で明確に分離する。

- **MoE（例: `Qwen4-35B-A3B`, 256 experts top-8）**:
  - 行数増加（`M=3 → 7 → 13`）がそのまま発火ユニーク Expert の DRAM 読み込み量へ直結し、ラウンド時間が `9.9 ms → 13.0 ms → 15.8 ms` へ増加する。
  - **現行の Chain DynK + 動的判断 Shadow N-gram を維持**し、固定幅のツリー拡張や巨大な統合制御（REE 全体）は採用しない。
- **Dense（例: `Qwen3.8-27B` 等）**:
  - WMMA M16 タイル内（`M=1..16`）で全行が重み読み込みを完全共有できるため（仮説: 行数増加による帯域ペナルティが極めて小さい）、**Tree M13（`1+3+9`）を Dense 専用機能として展開**する。

---

## 2. REE 7 提案の査定結果

| 提案 | 評価 | Shelf 現行実装との重複 | R9700 での現実的な伸び代 | 採否・理由 |
| --- | :---: | --- | --- | --- |
| **⑥ RAT**（乱数先確定 + 動的制御） | **A（最有望）** | 中核は実装済（`SHELF_SPEC_SAMPLING_COUPLING` / Tree Top-3） | Stochastic 会話で **+3〜8%**（仮説） | **部分採用**: 未実装の「Gumbel 後の 1 位–2 位マージンを使った確率版 DynK / Elastic K」を現行 MoE Chain 経路へ抽出する。 |
| **⑤ CVH**（早期 LM Head 停止） | **B（Tree 方向のみ採用） / C（語彙上界は棄却）** | HeadScreen + Hot-Vocab 実装済 | Dense Tree M13 で Head コスト **約 1/4**（13 行 → 3 行） | **部分採用**: 2048 次元の量子化残差 Cauchy–Schwarz 上界は緩すぎて厳密証明が成立しにくいが、**深さ順の Tree Head 枝刈り**は数式上界なしで 100% 厳密かつ低コストに実装可能。 |
| **④ BRS**（QSA 上界枝刈り + KV 共有） | **B-（長文の共有ロードのみ）** | 2-stage coarse-to-fine 実装済 | 短文 **0%**、長文 64K〜128K で **+2〜5%**（仮説） | **部分採用（長文向け）**: 4K 以下は `all_vis` で Indexer 自体スキップ済。128 次元の Cauchy–Schwarz 上界は緩いため、**複数行・Tree 間の選択 KV ブロック共有ロード**のみを長文向け候補とする。 |
| **① RIV**（Router 後の動的枝刈り） | **B-（条件付き）** | 未実装 | MoE M13 比 +5〜15% 止まり（Chain K=2 を下回れない） | **MoE 汎用は見送り**: 256-expert top-8 では Coupon Collector 則により別トークン候補 1 行ごとに全 40 層一様で +5〜6 Expert 増える。1 層の外れ枝だけ切る前提が弱く、M13 を途中で M6〜M7 へ刈っても `Pure M7`（`13.0 ms`）近辺が下限となり `Chain K=2`（`9.9 ms`）を超えにくい。採用するとしても小木（`M=4..8`）の末尾ガードに限定し、GPU-MCU ではなくメガカーネル内の CTA 0 で完結させる。 |
| **② DC-GDN**（複数ラウンド State 遅延） | **C（頭打ち）** | **1 ラウンド遅延＋次 Verify 融合は実装済**（`gdn_defer_state_store` + `gdn_pp`） | **< +1〜2%** | **棄却**: 30 層の FP32 GDN State 全体は 60 MiB（R+W = 120 MiB ≈ `0.19 ms/rnd`）。すでに次ラウンド Verify へ融合済のため、複数ラウンド持ち越しても物理上限が 0.1 ms 未満であり、Journal 再生計算と丸め差のリスクに見合わない。 |
| **⑦ DCS**（空きリソース動的取引） | **C（帯域制約）** | 静的シャドウ実行は実装済（`bg0_step`） | **+0〜2%** | **棄却**: Verify 実行中は GDDR6 624 GB/s がほぼ飽和しているため、裏で Expert 先読みや次ラウンド Draft 先走りを走らせると本体帯域を奪って減速する。裏で無料実行できるのは ALU / LDS 中心の制御処理のみであり、現行の `bg0_step` で十分。 |
| **③ PRV**（Park & Resume） | **D（赤字確定）** | 未実装 | **マイナス（悪化見込み）** | **棄却**: Layer 16 で一時停止した 1 枝を後から再開すると残り 24 層の重みを DRAM から再ロード（約 4〜5 ms）して高々 1〜2 トークンしか増えない。棄却して次ラウンド（`9.9 ms` で新 Draft 込み 2.0〜2.5 tok）を実行する方が常に速い。 |

---

## 3. 実用に値する 3 つの抽出施策

巨大な統合フレームワーク（REE）は組まず、レジスタ制約（`spill=0` / `private=0`）と単純さを維持したまま以下の 3 つを個別に展開する。

### 施策 1（MoE 向け・最優先）：確率サンプリング版 DynK / Elastic K（提案⑥ RAT の抽出）

- **背景**: 現行の `micro_fsm_in_wgp_router.h` では、確率サンプリング（`use_coupled_draft == true`）時に `dyn_k_enabled` と `elastic_max_drafts` が無効化されている。
- **手法**: すでに実装済みの Gumbel-Max Coupling を使い、Draft 側で Target と同一の Gumbel 乱数を加算したスコアの上位 2 候補マージン（$g_1 - g_2$）を算出する。
  - $g_1 - g_2$ が大きい（乱数込みで 1 位が圧倒的）ときは `K=3..4` へ延伸する。
  - $g_1 - g_2$ が小さい（乱数込みで拮抗）ときは `K=1` で早期 Verify に切り替える。
- **厳密性**: 乱数キーはラウンドごとに消費した検証行数分だけ進めて再利用を防いでおり（`sample_index += rows`）、枝長（$K$）の変更は Target のサンプリング分布を歪めない。
- **期待効果**: 現行 Chain 経路のまま実装コスト極小で Stochastic 会話の `tok/s` を改善できる（要実測）。

### 施策 2（Dense Tree M13 向け・高優先）：深さ順の Tree Head 枝刈り（提案⑤の Tree 方向のみ抽出）

- **背景**: Dense モデルでは Verify 本体が M16 タイル 1 パスで重みを完全共有できる一方、LM Head（`vocab = 248,320`）の精査は行数に比例してコストが増える。
- **手法**: 語彙方向の近似上界証明（CVH）は使わず、Tree の深さ順に LM Head を実行する。
  1. まず **Root（1 行）** のみ LM Head + サンプリングを実行し、確定トークンに一致する D1 枝（最大 1 枝）を特定する。
  2. 一致した **D1 ノード（1 行）** のみ LM Head + サンプリングを実行し、残り 2 つの D1 枝とその子孫（計 8 行）の Head 計算を丸ごとスキップする。
  3. さらに一致した **D2 葉（1 行）** のみ LM Head + サンプリングを実行する。
- **厳密性**: 未採用の兄弟枝の Head 計算を省略するだけであり、Greedy・Stochastic ともに **100% 厳密（ビット一致）**。
- **期待効果**: Tree M13 の LM Head 計算量を **13 行 → 最大 3 行（約 1/4）** へ削減。

### 施策 3（長コンテキスト向け・中優先）：行間 / Tree 間の QSA 選択 KV ブロック共有ロード（提案④の後半のみ抽出）

- **背景**: コンテキスト長 32K〜128K では、複数行（Dense Tree M13 や長鎖 N-gram Verify）が同じ KV ブロックを重複して選択・ロードする比率が高くなる。
- **手法**: Cauchy–Schwarz による上界検索は使わず、既存の 2-stage Indexer が各行に対して選んだ KV ブロック集合の和集合（Unique Blocks）を取り、KV ロードを共有して各行の Attention マスク・累積のみ独立計算する。
- **適用条件**: 長コンテキストかつ選択ブロックの重複率が高い場合のみ有効化（短〜中コンテキストや重複率が低い場合は従来の行単位 Attention を維持）。

---

## 4. 実装・検証の進め方と通過ゲート

1. **施策 1（確率版 DynK / Elastic K）**: `micro_fsm_in_wgp_router.h` の `in_wgp_sample_screened_topk_gumbel_wgp` から上位 2 位の Gumbel マージンを返し、`use_coupled_draft` 時の `dyn_k_enabled` / `elastic_max_drafts` を解禁して `Qwen4-35B-A3B` の Stochastic ケースで計測する。
2. **施策 2（深さ順 Tree Head 枝刈り）**: Dense モデル（`Qwen3.8-27B` 等）への Tree M13 展開時に、GPU-MCU ルーター側の 3 段階 Head ディスパッチ（1 行 → 1 行 → 1 行）として組み込む。
3. **施策 3（QSA KV ブロック共有ロード）**: 長コンテキスト（64K〜128K）のプロファイルで QSA Attention 比率が支配的になる条件を確認してから着手する。

すべての実装は以下の既存ゲートを必須とする。

- `tools/check_kernel_spills.py`: 全カーネル `vgpr_spill=0, sgpr_spill=0, private=0`。
- `scripts/check_mcu_hsaco_static_safety.py`: 全 HSACO PASS。
- `SHELF_MCU_SAMPLING_CHECK=1`: サンプリング不一致 0 件。
- `gfx1201` 実機で既定経路に対する非劣化・出力一致・VRAM・再現条件を計測し、必要に応じて [default_policies.md](../../developer/default_policies.md) を同期する。
