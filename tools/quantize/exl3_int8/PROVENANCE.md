# 由来

`jyohukuchan/rocm_exl3_forme` の commit `b922ccbd558237b13cc2e3bb25b87bc7cb2cbfe3` から変換器、実行に必要な Python パッケージ、ROCm 拡張のソースおよび calibration データを取り込んだ。元のライセンスは [EXLLAMAV3-LICENSE.txt](EXLLAMAV3-LICENSE.txt) に保存する。

example、test、評価、文書、画像、推論サーバー専用サブシステム（`generator/`・`cache/`・`diffusion/`・`integration/`・`rocm_py/`・TP 並列ランタイム）、Shelf 非対象アーキテクチャ、および推論専用の EXL3 GEMM/GEMV/MoE・KV キャッシュカーネルは含めない。量子化とキャリブレーション順伝播に必要なモジュール・拡張カーネル・標準 calibration データ・Hadamard データのみを保持する。変換の入口で拡張の multiplier を検証し、mul1 codebook（`0x00DCD12D`）以外を拒否する。calibration の乱数 seed は環境変数から指定できる。
