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

## 直近のマージ済み最適化・実測記録（2026-12-01〜15、R9700 / ROCm 10.2）

- **Qwen4-35B-A3B 単一 GPU `SHELF_MCU=auto` 既定化**（`6c6949d7`、2026-12-15、ヘッドレス `gfx1201` 自動有効化・画面出力あり GPU 自動回避）: `shelf-server` 多プロンプト日次ベンチ（`rotg4:k4v4`・MTP-2）で `c=1` `222.88 tok/s`（AR `132.81` 比 `1.68×`）、`c=2` `325.52`、`c=4` `444.59`、`c=8` `547.92`、`c=16` `687.36 tok/s`、長文 `2Ki` `245.12 / 8,516 pf`・`16Ki` `215.13 / 8,360 pf`・`128Ki` `207.69 / 8,012 pf`、対 BF16 参照 KLD `0.0269` / Top-1 `95.9%` → [current.md](current.md)

- **Qwen4-35B-A3B QSA Sparse Prefill 再設計（密 `int32` ブロック表・1 Wave32 FP16 WMMA・統一 `v_perm_b32`・閾値 4097）**: `rotg4:k4v4` チャンク 4,096 で `16Ki` `7,347.46 tok/s`（`+12.57%`）、`128Ki` `7,110.45 tok/s`（`+19.97%`）、`bf16` 参照 KLD `0.027744`（`rotg4`）/ `0.026337`（`bf16`）、全 4 条件 32/32 ID 一致 → [current.md](current.md)
- **Qwen4-35B-A3B MoE Grouped Prefill 高再利用タイル化**（`f4574082..6e794d46`）: `rotg4:k4v4` `2Ki Prefill` `6,834.17 → 8,733.38 tok/s`（`+27.8%`）、`16Ki +13.3%`、`128Ki +8.9%`、BF16 参照 KLD `0.027442` → [current.md](current.md)
- **Qwen4-35B-A3B 長文脈 Prefill（`qsa_sparse` WMMA・単一パス QSA Indexer）**（`08e2a319..153cc1fa`）: `rotg4:k4v4` `128Ki Prefill` `3,966.08 → 6,218.77 tok/s`（`+56.8%`、境界修正後 `5,929.81 tok/s`）、`64Ki +40.2%`、`32Ki +21.4%`、32/32 ID 一致、BF16 参照 KLD `0.027644` → [current.md](current.md)
- **Qwen4-35B-A3B Verify / BatchDecode Megakernel `M <= 64` 拡張・DFlash2 適応バッチ制御**（`3b22c66f`）: `rotg4:k4v4` TP=1 `MTP K=2 c=16` `398.35 → 505.58 tok/s`（`+26.9%`）・`DFlash2 c=2` `147.38 → 214.47`（`+45.5%`）/ `c=8` `306.19 tok/s`（`+16.6%`）、EP=2 `MTP K=2 c=16` `314.56 → 434.81 tok/s`（`+38.2%`）→ [current.md](current.md)
- **Qwen3.8-Flash-Next 4 GPU 連続 HIP Graph・語彙 4 分割・`--backbone-tp 2`**（`a74fa003`）: 4× R9700 `rotg4:k4v4` `c=1 ctx=128` `27.67 → 52.25`（p50 `55.33 tok/s`, `2.00x`）、`32K` `23.36 → 41.64`（p50 `43.54`, `1.86x`）、`c=4` `177.79 tok/s`（`+23.1%`）→ [current.md](current.md)
- **Qwen4-35B-A3B QSA Prefix Cache 確定済みキー直接転送**（`56edf9ae..570a6694`）: 同時 4 要求 VRAM `128K` `0.55 → 0.24 GiB`（`-320 MiB`）、`512K` `1.49 → 0.24 GiB`（`-1,280 MiB`）→ [current.md](current.md)
- **Qwen4-35B-A3B TP=1 / TP=2 / EP=2 Megakernel 最適化**（`e6088afe`・`501c72c4`）: TP=1 `c=16` `536.47`（`+29.3%`）/ `rotg4 523.46`（`+45.1%`）、TP=2 `c=16` `707.92`（`+61.9%`）、EP=2 `c=1` `133.86`（`3.00x`）/ `c=16` `718.17 tok/s`（`1.83x`）→ [current.md](current.md)
- **Hy4-Flash・Qwen3.8-Flash-Next 4 GPU 推論高速化**（`8833fad3`）: Hy4 `TP4/EP1` 32K prefill `267.42 → 180.72 s`・decode `+16.6%`、DFly2 `TP2/EP2` `+88.6%`（64/64 ID 一致）→ [current.md](current.md)
- **Qwen4-35B-A3B 継続バッチ（`BatchDecode`/`Verify` `M <= 16`）・長文脈 `rotg4` QSA 最適化**（`fcbc7698`）: `bf16 NO-MTP c=2` `140.83 → 174.62 tok/s`（`1.24x`）、`rotg4+MTP c=16` `384.60 tok/s`、非 Megakernel `rotg4` 長文 `32K 2.89x / 128K 2.18x`、Megakernel `128K 103.77 tok/s` → [current.md](current.md)
- **Qwen4-35B-A3B DFlash2（Verify Megakernel `M=8` 直結）+ Hybrid N-gram**（`6c519c6b`）: `--serve-stdio` 定常 `DFlash2 FP8 + adaptive + ngram` `gsm8k 187.1` / `verbatim 309.0`（`rotg4 292.1`）`tok/s` → [current.md](current.md)
- **Qwen4-35B-A3B `--mtp` Verify Megakernel・既定 `K=2`**（`221af08a`）: `bf16` 単発 `prose_128` `140.46 tok/s`（`1.18x`）、`--serve-stdio c=1/2/4` `162.45 / 214.20 / 280.80 tok/s`、`rotg4` `c=1/2/4` `157.72 / 199.43 / 248.69 tok/s` → [current.md](current.md)
- **Qwen3.6-35B-A3B EXL3-INT8 少数行 MoE 検証融合＆spill 解消**（`bc029fb4`）: DFlash2 EXL3 `124.51 → 145.77 tok/s`（`+17.07%`）、DFlash2 BF16 `120.78 → 140.16 tok/s`（`+16.05%`）、逐次 `148.40 → 155.41 tok/s`（`+4.72%`）→ [current.md](current.md) / [qwen36_exl3_verify_moe_fusion.md](../research/20261204/qwen36_exl3_verify_moe_fusion.md)
- **Qwen3.8-27B Prefix Cache インライン境界キャプチャ**（`5b209e67`）: `--prefix-cache 1` `pp2048` `2,715.0 → 2,849.6 tok/s`（`+4.96%`）、`pp2048 + DFlash2` `+4.97%` → [current.md](current.md)
- **Qwen3.8-Flash-Next 4bpw AVX2 CPU+GPU ハイブリッド MoE（`--moe-cpu`）**（`bed1984c`、R9700 + 3995WX 32 スレッド）: Decode ctx0 64 tok `11.11 → 19.79 tok/s`（`1.78x`）、ctx2048 16 tok `13.19 → 20.26 tok/s`（`1.54x`）、pp2048 `131.33 → 159.18 tok/s`（`1.21x`）→ [current.md](current.md#qwen38-flash-next-4bpw-の-cpu-併用2026-12-03) / [cpu_moe_hybrid_impl.md](../research/20261202/cpu_moe_hybrid_impl.md)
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
