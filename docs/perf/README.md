# docs/perf

このdirectoryは **現在の性能値・再現条件・測定方法** のみを置く。

- [current.md](current.md) — 現在再現可能な performance baseline（未計測の場合はその状態を書く）
- [engine-compare-qwen38-27b-r9700.md](engine-compare-qwen38-27b-r9700.md)（[English](engine-compare-qwen38-27b-r9700.en.md)） — AMD Radeon AI PRO R9700 単体での Qwen3.8-27B 推論エンジン比較レポート（2026-11-23）
- [methodology.md](methodology.md) — 今後も使う測定原則・4 トラック統一ベンチマーク仕様（A/B/C/D）・GPU 排他（`/tmp/*.lock`）・品質比較手順
- [exl3-int8-prefill-quality.md](exl3-int8-prefill-quality.md) — EXL3-INT8 mul24 prefill の品質比較（A/B 経路削除前の記録）
- [quality-bf16/README.md](quality-bf16/README.md) — Qwen3.8-27B の BF16 基準品質測定と [結果一覧](quality-bf16/results.md)
- [kv-rotg4.md](kv-rotg4.md) — RotG4 KV cache の容量・品質・decode / prefill / DFlash2 性能（旧 Octave KV 比較含む）
- [qwen-embed-host.md](qwen-embed-host.md) — 16 GiB VRAM での Qwen3.8-27B 3.05bpw / 128Ki 実測
- [prefill-chunk-reference.md](prefill-chunk-reference.md) — prefill chunk の参考測定
- [exl3-prefill-selection-table.md](exl3-prefill-selection-table.md) — EXL3 dense prefill の kernel 別 share・実効帯域・occupancy・律速分類（`d4fae4a2` 時点の基準スナップショット、TP=1。`4c6effca` 以降の更新は下記参照）

## 直近のマージ済み最適化・実測記録（2026-12-01〜06、R9700 / ROCm 10.2）

- **Qwen4-35B-A3B 継続バッチ（`BatchDecode`/`Verify` `M <= 16`）・長文脈 `rotg4` QSA 最適化**（`fcbc7698`）: `bf16 NO-MTP c=2` `140.83 → 174.62 tok/s`（`1.24x`）、`rotg4+MTP c=16` `384.60 tok/s`、非 Megakernel `rotg4` 長文 `32K 2.89x / 128K 2.18x`、Megakernel `128K 103.77 tok/s` → [current.md](current.md)
- **Qwen4-35B-A3B DFlash2（Verify Megakernel `M=8` 直結）+ Hybrid N-gram**（`6c519c6b`）: `--serve-stdio` 定常 `DFlash2 FP8 + adaptive + ngram` `gsm8k 187.1` / `verbatim 309.0`（`rotg4 292.1`）`tok/s` → [current.md](current.md)
- **Qwen4-35B-A3B `--mtp` Verify Megakernel・既定 `K=2`**（`221af08a`）: `bf16` 単発 `prose_128` `140.46 tok/s`（`1.18x`）、`--serve-stdio c=1/2/4` `162.45 / 214.20 / 280.80 tok/s`、`rotg4` `c=1/2/4` `157.72 / 199.43 / 248.69 tok/s` → [current.md](current.md)
- **Qwen3.6-35B-A3B EXL3-INT8 少数行 MoE 検証融合＆spill 解消**（`bc029fb4`）: DFlash2 EXL3 `124.51 → 145.77 tok/s`（`+17.07%`）、DFlash2 BF16 `120.78 → 140.16 tok/s`（`+16.05%`）、逐次 `148.40 → 155.41 tok/s`（`+4.72%`）→ [current.md](current.md) / [qwen36_exl3_verify_moe_fusion.md](../research/20261204/qwen36_exl3_verify_moe_fusion.md)
- **Qwen3.8-27B Prefix Cache インライン境界キャプチャ**（`5b209e67`）: `--prefix-cache 1` `pp2048` `2,715.0 → 2,849.6 tok/s`（`+4.96%`）、`pp2048 + DFlash2` `+4.97%` → [current.md](current.md)
- **Qwen3.8-Flash-Next 4bpw AVX2 CPU+GPU ハイブリッド MoE（`--moe-cpu`）**（`bed1984c`、R9700 + 3995WX 32 スレッド）: Decode ctx0 64 tok `11.11 → 19.79 tok/s`（`1.78x`）、ctx2048 16 tok `13.19 → 20.26 tok/s`（`1.54x`）、pp2048 `131.33 → 159.18 tok/s`（`1.21x`）→ [current.md](current.md#qwen38-flash-next-4bpw-の-cpu-併用2026-12-02) / [cpu_moe_hybrid_impl.md](../research/20261202/cpu_moe_hybrid_impl.md)
- **Looped-Qwen3.8-Flash-Next（`alesha_v3`）**（`67c21ead`、`qwen4exp` 後付け中間層ループ）: `T=1` F32 logits 完全一致、`T=2` 思考長短縮（`math_crt -98 tok`・`coding_parens -21.8%`・`logic_knights -8.7%`）→ [looped_qwen4exp_adapter_impl.md](../research/20261202/looped_qwen4exp_adapter_impl.md)
- **Looped Qwen3.8-27B（`v3.1`）+ 無改造 DFlash2 並列ツリー Verify**（`ab3e9b3b`、`<think>` ゲート付き `LoopCD-Hidden`、`octave:c5v5`）: `T=2` `93.37 tok/s`（AR 23.96 比 `3.90x`、追加重み `+0.11 GiB`）、`T=3` `78.40 tok/s`（AR 19.42 比 `4.04x`、`τ=6.16`）→ [looped_qwen_adapter_impl.md](../research/20261202/looped_qwen_adapter_impl.md)
- **Qwen3.6-35B-A3B EXL3 投機デコード基盤**（`6b07d33d`、外部 BF16 MTP・DFlash2 8-tap・B=8 verify・純粋 FP32 GDN）: DFlash2 EXL3-INT8-4bpw 平均 `170.13 tok/s`（`1.169x`、数学・JSON `342 tok/s` / `2.39x`）、Native MTP (BF16) 平均 `138.15 tok/s`（数学・JSON `258 tok/s` / `1.80x`）→ [qwen36_spec_clean_verify.md](../research/20261202/qwen36_spec_clean_verify.md)
- **Qwen3.8-27B EXL3-INT8 Prefill 高速化**（`4c6effca`、`8a8_rb32_gemmd` + A3 融合 + chunked GDN recurrence）: `pp512 +32.2%`（2,595 tok/s）、`pp2048 +19.3%`（2,974 tok/s）、`pp4096 +20.1%`（3,005 tok/s）、`pp8192 +18.6%`（2,828 tok/s）→ [prefill_ab_merged_verify.md](../research/20261202/prefill_ab_merged_verify.md)（個別内訳: [exl3_prefill_core_opt.md](../research/20261202/exl3_prefill_core_opt.md) / [qwen38_gdn_prefill_opt.md](../research/20261202/qwen38_gdn_prefill_opt.md)）
- **Online N-gram 投機デコード v2**（`2f0649fc`、GDN `compact_log` −2.27 GiB VRAM・品質ゲート・動的 K・木検証・オプトイン L2 共有キャッシュ）→ [ngram_spec_v2_opt.md](../research/20261202/ngram_spec_v2_opt.md)
- **`kv-tier` L3 NVMe 冷復元 E2E**（`bc49e3bb` / `ff5b44e9`、Qwen3.5-35B-A3B 8,192 token 復元・TTFT 6.07x 短縮・lossless）→ [kv_tier_shelf_adapter_e2e.md](../research/20261202/kv_tier_shelf_adapter_e2e.md)
- **モデル別 decode / prefill 最適化**:
  - PLaMo 3 Translate 2B Persistent Megakernel（`6df4d8bc`）→ [issue53_plamo3_megakernel.md](../research/20261201/issue53_plamo3_megakernel.md)
  - Hy-MT3 1.8B / 7B B=1 層内融合（`f5ea0ad9`）→ [issue54_hymt3_megakernel.md](../research/20261201/issue54_hymt3_megakernel.md)
  - Qwen3.5 / 3.6 MoE 単一リクエスト AR decode 融合（`4b72efb2`）→ [issue65_qwen36_ar_fusion_fast.md](../research/20261201/issue65_qwen36_ar_fusion_fast.md)
  - Inkling-2-Mini EXL3-INT8 + DSpark 統合検証（`8832b715`）→ [issue66_inkling2_phase2_exl3_dspark.md](../research/20261201/issue66_inkling2_phase2_exl3_dspark.md)


統一ベンチマークスイート（`tools/bench/shelf_bench_suite.py`）と凍結実タスクコーパス（`tools/bench/real_v1/`）の仕様・トラック別契約は [methodology.md](methodology.md#9-統一-4-トラック体系と-shelf_bench_suitepy) を正本とする。
実験の経緯・採否判断・棄却根拠の正本は [../research/README.md](../research/README.md) を参照する。
`shelf-bench` および統一ベンチマークスイートの使い方は [../user/bench.md](../user/bench.md) を参照する。

## ルール

- ここに置くのは「現行の再現可能な値」だけ。日付・revision・commit・計測コマンドを必ず併記する。
- 新しい benchmark を実行していない場合、数値を更新しない。
- 過去 baseline / Gate / 採否判断 / 実験ログはここへ置かない（Git history を参照）。
- 「latest」と書く場合は revision または日付を必ず添える。
- 個別の最適化経緯や試行錯誤をここへ持ち込まない。
