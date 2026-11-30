# Inkling-2-Mini：ループの GPU 実行と合成重みの数値検証

[Issue #36](https://github.com/jyohukuchan/shelf-swarm-lab/issues/36) の Milestone 2。実験 ID は `exp-issue36-inkling2-m2`、実行 ID は `run-20261130T160223Z-1c55df54`。判定は **ACCEPT（合成重み）**。[Milestone 1](issue36_inkling2_m1.md) の重み契約と CPU オラクルを使用した。

## 実装と比較方法

- `LoadedModel` と重みファクトリーを単一 GPU・単一シーケンスの実行経路に接続した。実行契約は [Inkling-2-Mini テキスト実行](../../developer/inkling2.md) に記載した。
- [vLLM `5aea3057`](https://github.com/vllm-project/vllm/tree/5aea30579ad672c3c35be43112b7a1f7b293a09e/vllm/models/inkling2/nvidia) のループ、attention、short conv、MoE を確認した。特に、Full の位置依存 log-scaling、相対バイアスの範囲外でのゼロ補完、short conv 出力の BF16 丸め後の残差加算、SwiGLU 内でのルート重み乗算を参照に合わせた。RoPE / YaRN はテキスト本体には適用しない。
- 合成チェックポイントは hidden 256、物理 24 層、論理 48 ビジット、9 expert から top-8。NVFP4 と MXFP8、SWA と Full、静的・動的 short conv を混在させた。SWA 窓を 3、相対バイアス範囲を 4 とし、7 トークンでリングの周回と Full の範囲外バイアスを通した。
- CPU オラクルは GPU のビジット計画やリングを使わず、Prelude・Core・Coda の個別ループと全履歴で実行する。内積と softmax は倍精度で集計し、AttnRes・コントローラー・展開には Milestone 1 の参照を使用した。GPU の prefill 3 トークン＋ decode 4 ステップについて、全 logits 行のコサイン類似度・KL ダイバージェンス・最大絶対誤差・top-1 を比較する。

## 検証結果

Class 0 は Release ビルド、CPU CTest 164/164（スキップ 0）、カーネル spill 検査に合格した（`job-20261130T173037Z-e63d8f0a`）。デバイス専用 ISA を検査し、既存を含む 64 カーネルの VGPR・SGPR spill と private segment がすべて 0。Inkling-2-Mini の新規カーネルは 15 件。

Class 1 は R9700（`gfx1201`）で `test_inkling2_gpu` が合格した（`job-20261130T173025Z-1767c38c`、スキップ 0）。

| 比較 | 結果 |
|---|---|
| Block AttnRes | FP32 混合の最大絶対誤差 `2.3842e-7`。RMSNorm 後の BF16 はビット一致 |
| rank-64 メッセージコントローラー | 4 ストリームすべてで BF16 がビット一致 |
| top-8 と SwiGLU | ID と同点の順序が一致。ルート重みの最大絶対誤差 `4.7684e-7`。SwiGLU の BF16 はビット一致 |
| NVFP4・MXFP8 展開 | 合計 5,184 要素が CPU 展開とビット一致 |
| GPU logits 対 CPU | 7 行すべて top-1 一致。最小コサイン類似度 `0.9999338589`、最大 KL `8.6051e-5`、最大絶対誤差 `0.0310252` |
| GPU 再現性 | prefill＋逐次 decode と一括入力が reset 後もビット一致。新規状態の最終行も一致。`shelf-compute inkling2` の greedy 4 ステップが成功 |

初期の合成重みでは最初の行のコサイン類似度が `0.9933225385` で不合格だった（`job-20261130T163023Z-91b796f8`）。層別トレースでは論理層 4 の attention 出力から BF16 の丸め差が現れ、論理層 19 で 8 位の expert が入れ替わった（`job-20261130T164839Z-803a8e7d`）。受入用の合成重みでは射影の振幅を調整し、ルーターバイアスを層ごとに循環させて選択境界に余裕を持たせた。判定閾値は変更していない。僅差や同点でのルーターの挙動は単体試験で別に確認しており、実モデルで選択境界が不安定な場合の一致は主張しない。

## 再現条件

- ROCm 10.2、Release、`gfx1201`、Ninja。C++/HIP コンパイラは `/opt/rocm/core/lib/llvm/bin/clang++`、`SHELF_LIBCXX_LLVM_ROOT=/tmp/shelf-libcxx23/root/usr/lib/llvm-23`。実行時の `LD_LIBRARY_PATH` には同 libc++ の `lib` と `/opt/rocm/core/lib` を指定。
- CPU: `cmake --build build -j24`、`ctest --test-dir build -L '^cpu$' --output-on-failure -j6`、`python3 tools/check_kernel_spills.py --build-dir build --list`。既存の外部モデルテストには Milestone 1 と同じ PLaMo 3 と Ngram4 版 Qwen4Exp の参照先を使用。
- GPU: `ctest --test-dir build -R '^test_inkling2_gpu$' -V`。ビルドと検証は `shelf-lab submit` 経由。最終 GPU ジョブは `--class shared --gpus r9700 --vram-gb 1`、`ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55`。

## Milestone 3 への引き継ぎ

合成試験は BF16 KV・BF16 活性化の数値契約を対象とする。配布重み 18.78 GiB（Vision と DSpark を含む）は取得せず、実モデルの logits、VRAM 消費、スループットは未確認。次はテキスト重みを実機に読み込み、短い入力を参照とトークンごとに比較したうえで、長文と FP8 KV の検証へ進む。活性化量子化を伴う W4A8 / FP8 の expert 経路は、今回の BF16 展開経路を比較先として追加する。共有スケジューラ・prefix cache・DSpark の統合は別に検証する。
