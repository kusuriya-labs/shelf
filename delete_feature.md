# 機能削除予約リスト（`delete_feature.md`）

最終更新: 2026-12-25

本ドキュメントは、新アーキテクチャへの移行完了後に削除を予定している機能・ファイル・CLI・RPC を予約記録するためのものである。

---

## 1. MuseGlimmer 最終層（Layer 52 出口直前）差し込み系 PLE 一式

### 削除理由

- 最終層（Layer 52 出口直前）で残差を直接差し込む方式（L1 Delta-PLE / Mode A Qwen4 PLE 移植 / 出口 L2 Semantic）は、**「1 か 0 の出口パッチ」** の性質が強く、記憶と本体推論が統合されない。
  - 例：「先のポートは？」は丸暗記出力できても、**「先のポートに `+1` すると？」** のような算術・比較・複合推論や代名詞参照ができない。
  - Qwen4 PLE 移植（Mode A）はすでに Gate 4 で `REAL_HASH` vs `SHUFFLED_HASH` に統計的有意差なしと不採用確定済み。
- 代替となる **NoPE Global 13 層 × QSA 長期 KV バンク（`.sfkvbank`）**（[nope_global_qsa_kv_memory_design.md](docs/research/20261225/nope_global_qsa_kv_memory_design.md)）が、学習ゼロ・コード改造極小で **Gate 0 / Gate 1 ともに `20/20 (100%)`（`+1` 算術・2 記憶合成・Tombstone 上書き・1 文字 Foil 拒否 `5/5`・DFlash-2 `105.43 tok/s`）** を実証済みであり、出口差し込み PLE を維持する理由がなくなった。

### 削除予約スコープ

| カテゴリ | 対象 | 備考 |
| :--- | :--- | :--- |
| **ランタイム本体（出口 L52 差し込み経路）** | `include/shelf/models/muse_glimmer/franken_ple.h`<br>`src/shelf/models/muse_glimmer/model/franken_ple.hip` | 以下の出口差し込み機能一式を削除対象とする：<br>・L1 Delta-PLE（`SFDPLE01` / `SFDPLE02`, `delta_ple_*`, `eval_delta_ple*`, `muse_delta_ple_add_kernel`）<br>・Qwen4 PLE ドナー移植（Mode A: `load_qwen4_donor`, `load_bridge_file`, `CausalUtf8SuffixBridge`）<br>・出口 L52 Semantic Memory（`SFL2M001`, `semantic_l2_*`, `muse_l2_semantic_inject_kernel`, `ple_feedback`）<br>※ 浅層 PLE（`shallow_ple_*`）の存廃は `.sfkvbank` Gate 2〜3 の結果を見て同時判断する。 |
| **推論呼び出しフック** | `src/shelf/models/muse_glimmer/model/direct_forward.hip`（`run_muse_glimmer_direct_tail` の `apply_readout_injection`）<br>`src/shelf/models/muse_glimmer/model/mcu_decode.hip`（`prepare_step_for_mcu` / `StagedPleGuard` / `ple_needs_tail`） | `can_run_lm` の強制フォールバック条件や `global_muse_franken_ple()` 呼び出しを削除し、ホットパスを簡素化する。 |
| **stdio RPC** | `src/apps/compute/stdio_server.hip`（`sidecar_v7` の `ple_set` / `ple_stats` / `ple_feedback` / `ple_reset`） | 出口 PLE 向け RPC アクションを削除。 |
| **server CLI・管理 API** | `src/apps/server/shelf_server.py`（`--sidecar-v7-ple-dir`, `--sidecar-v7-ple-bridge`, `--sidecar-v7-delta-ple`, `--sidecar-v7-semantic-l2`, `/v1/sidecar_v7/reload` の `ple_keys`） | CLI ドキュメント（`tools/gen_cli_docs.py`）も同時同期する。 |
| **オフライン／睡眠ツール** | `tools/sidecar_v7_sleep_distill.py`<br>`tools/sidecar_v7_sleep_consolidate.py`<br>`tools/sidecar_v7_online_trainer.py`（Delta-PLE / L2 蒸留関連経路） | `.sfkvbank` コンパクション／管理ツールへ置き換え後に削除。 |
| **テスト** | `tests/unit/test_muse_glimmer_franken_ple_cpu.cpp`<br>`tests/python/test_sidecar_v7_poison_and_v2.py`<br>`tests/python/test_sidecar_v7_sleep_consolidate.py` | 対象機能削除と同一コミットで削除し、`cmake/targets.cmake`・`cmake/tests.cmake` を整理する。 |

### 削除実行の条件（安全ゲート）

- **トリガー**：NoPE Global 13 層 × QSA 長期 KV バンク（`.sfkvbank`）の **Gate 2（永続化・多数チャンク QSA 検索・ゼロ発火ゲート・`shelf-server` 自動接続）** が 30B 実機で完了・合格したタイミングで一括削除を実施する。
- **残す機能（削除しない）**：
  - NoPE Global 13 層 KV バンク（`kv_bank.{h,hip}`）
  - QSA 長文スパース注意（`qsa_sidecar.{h,hip}`）
  - SidecarV6 監視・`abstain_after16_mean` ガード（`sidecar_v6.{h,cpp}`）
  - 推論制御ガード `StopToAnswer` / `ROLLBACK`（`muse_reasoning_guard.{h,cpp}`）
  - 後半 4 層 SwiGLU-LoRA（手順・スタイル汎化用途、`sleep_lora`）
