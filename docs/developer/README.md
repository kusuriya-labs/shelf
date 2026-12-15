# docs/developer

現在実装されている architecture / runtime / server / kernel contract のみを置く。
過去の PoC・Gate・採否判断は Git history、現在の性能値は `docs/perf/` を参照。

## workflow

- [workflow.md](workflow.md) — 変更種別ごとの推奨開発・検証ゲート、CPU-First 検証順序、性能・品質計測指標、独立クロス監査パターン、既知の落とし穴

## roadmap

- [roadmap.md](roadmap.md) — 今後の作業予定

## architecture / runtime

- [architecture.md](architecture.md) — layer 構成と依存ルール、Server を含む責務境界
- [runtime.md](runtime.md) — execution path と state ownership
- [default_policies.md](default_policies.md) — モデル系統 × GPU 数 × 並列構成ごとの既定ポリシー正本表（`K`・`B`・`k1_min / ar_min`・Graph・Megakernel・見直し候補）
- [multi-gpu.md](multi-gpu.md) — PP / EP / TP の座標、所有構造、collective、比較条件
- [debug-ring.md](debug-ring.md) — GPU 側状態を同期なしで観測する診断 ring
- [qwen35.md](qwen35.md) — Qwen3.5 runtime family の配線（source path / KernelId / execution order / EXL3 prefill・chunked GDN・`loopedqwen v3.1`・`<think>` ゲート付き `LoopCD-Hidden`）
- [qwen35moe.md](qwen35moe.md) — Qwen3.5 MoE の config / routed expert weight 集約 / AR decode 融合 / 少数行 MoE 検証融合 / 外部 BF16 MTP・DFlash2 8-tap・純粋 FP32 GDN verify contract
- [qwen4exp.md](qwen4exp.md) — Qwen4Exp（Qwen3.8-Flash-Next）および Qwen4-35B-A3B（Block FP8 / EXL3-INT8 / MXFP4・Prefill・Decode / Verify / BatchDecode Megakernel `ROTG4 M <= 64` / `BF16 BatchDecode M <= 16・Verify M <= 8`・QSA バッチ並列 Top-K / 128-CTA・WMMA `qsa_sparse` Prefill・MoE grouped prefill 高再利用タイル・ハイブリッド Int8W32 HyperConnection・2 GPU TP=2/EP=2 統合 AllReduce・4 GPU 語彙分割 / `--backbone-tp 2`・PLE 並列 mmap prefault）の config / PLE / QSA / TP・EP / `Looped-Qwen3.8-Flash-Next (alesha_v3)` / AVX2 CPU+GPU ハイブリッド MoE（`--moe-cpu`）contract
- [plamo3.md](plamo3.md) — PLaMo 3 Translate（BF16 / EXL3-INT8 / B=1 Persistent Megakernel）の実行契約
- [hunyuan_dense.md](hunyuan_dense.md) — `hunyuan_v1_dense`（Hy-MT3-1.8B / 7B）の config gate / Post-RoPE QK norm / NTK-Alpha RoPE / EXL3・B=1 層内融合契約
- [hy4_flash.md](hy4_flash.md) — Hy4-flash の専用ローダ・MLA / sliding attention・EP / TP 並列・FP8 Engram・AVX2 CPU+GPU ハイブリッド MoE（`--moe-cpu`）契約
- [inkling2.md](inkling2.md) — Inkling-2-Mini（`inkling2_loop`）のテキスト実行・EXL3-INT8・`attn.gate_attn` / `controllers` 事前量子化 `Int8W32`・1 トークン decode 融合・DSpark 投機契約
- [sampling.md](sampling.md) — target LM sampling（temperature / top-k / top-p / min-p / seed・`--ja-langmix-guard`・思考終了後サンプリング切り替え `post_thinking`）
- [prefix_cache.md](prefix_cache.md) — prefix cache の radix tree / KV page sharing / QSA 確定済みキー直接転送 / state store / `kv-tier`・`ColdPageCodec` と JSONL protocol contract

## speculative decode

- [dflash2.md](dflash2.md) — DFlash2 speculative decoding（`candidate_selector` codebook の事前量子化 `Int8W32`・`Qwen4-35B-A3B` Verify Megakernel `ROTG4 M <= 64` 直結・複数要求適応制御・確定行の履歴保存省略・ハイブリッド N-gram を含む）の現在の設計仕様
- [mtp.md](mtp.md) — checkpoint の MTP block を drafter にする compute / serve 経路（Qwen4 1 層 MTP の既定 `--mtp-drafts 2` 自動設定・単一 GPU・greedy 時の 3-bit 粗ヘッドと要求ごとの 6-bit 上位精査・バッチ適応 K・バッチ Prefill / 41 層遅延ウォームアップ・Verify Megakernel 連携を含む）
- [online_ngram.md](online_ngram.md) — Online N-gram / Suffix 投機的デコードの設計・統合・統計契約

## server

- [server_status.md](server_status.md) — Server の開発者向け入口（surface と詳細 contract へのリンク）
- [reasoning.md](reasoning.md) — Reasoning（Thinking）の分離・予算制御契約
- [stop_conditions.md](stop_conditions.md) — request 停止条件と zero-work の意味論契約

## quantization / formats

- [quantization.md](quantization.md) — 量子化フォーマット（EXL3-INT8・FP8・MXFP4・事前量子化 `Int8W32`）と offline pipeline の overview
- [ngram_quantization.md](ngram_quantization.md) — Ngram4 / Ngram5 table の形式契約
- [canonical_soa_payload.md](canonical_soa_payload.md) — canonical payload の binary/layout 仕様
- [tensor_partition.md](tensor_partition.md) — TP tensor partition と canonical → partition → preshuffle の weight materialization contract

## kernels

- [kernels.md](kernels.md) — active kernel 一覧と variant ルール
- [kernel_optimization_and_fusion.md](kernel_optimization_and_fusion.md) — RDNA4 カーネル最適化・計測・融合の標準手順

## testing

- [testing.md](testing.md) — required acceptance / optional E2E / quality regression / server regression group
- [testing_f64_oracle.md](testing_f64_oracle.md) — f64 oracle による token 監査
