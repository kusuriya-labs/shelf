# Inkling-2-Mini：テキスト重みとループの CPU 検証

[Issue #36](https://github.com/jyohukuchan/shelf-swarm-lab/issues/36) の Milestone 1。
実験 ID は `exp-issue36-inkling2-m1`、実行 ID は `run-20261130T154835Z-cd6dbef5`。判定は **ACCEPT（CPU）**。

## 確認した範囲

`HostCheckpoint::open` は外側と内側の model type を検査し、量子化グループから作ったテキストの重み計画と各 shard のヘッダーを照合する。`bytes` はチェックポイントが所有する読み取り専用 mmap のビューを返す。インデックスで Vision または MTP のみに割り当てられた shard は開かない。実行系のモデル判定は Inkling を識別するが、GPU 実行の要求には `unsupported` を返す。

| 検証対象 | 結果 |
|---|---|
| 公開モデルのメタデータ | 本体 1,244 テンソルのうちテキスト 822 個（18,889,358,496 バイト）の名前・格納形状・dtype が一致。残りは `model.visual.*` の 422 個 |
| 合成チェックポイント | 単一ファイルと 2 分割の両方で読み込み成功。テキストの欠損・余剰、shape・dtype の不一致、量子化グループの重複・欠損、誤った shard 割り当てを検出 |
| Expert の展開 | `expert_row` で指定した expert の格納順の 1 行だけを BF16 に展開。NVFP4 のニブル順・ブロックスケール・expert 別 amax・共通分母、MXFP8 の E8M0 スケールを既知値で検証 |
| 論理層と CPU 数値参照 | 全 48 ビジットの物理層・パス・独立キャッシュ番号・ブロック境界を検証。AttnRes の値正規化の有無、4 ストリームのクエリ順、rank 64 のゲートと BF16 丸め、2 回の Prelude 復元を確認 |
| Release / CPU CTest | ROCm 10.2、gfx1201 向け Release ビルド。既存 162 件と新規 2 件が合格。スキップなし |
| カーネル spill | `tools/check_kernel_spills.py` 合格。通常のコンパイル DB では検査行が空になるため、同じ DB に `--offload-device-only` を付けて再確認。対象 49 行すべてで VGPR spill・SGPR spill・private segment が 0 |

公開モデルとの照合には [Inkling-2-Mini のメタデータ](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195) を使用した。公開ヘッダーと同じデータ長の疎ファイルで格納契約を確かめ、実際のバイト値の読み込みと数値比較には合成重みを使った。実モデルの logits はこの検証には含まない。

## 再現条件

すべてのビルド・CTest・ISA 検査は `shelf-lab submit --class cpu --exp-id exp-issue36-inkling2-m1 --run-id <RUN_ID> --` に続けて実行した。GPU 割り当てはない。
最終ビルド・公開ヘッダー照合・全 CPU テストのジョブは `job-20261130T155937Z-bb3c4a45`、デバイス ISA の検査は `job-20261130T155524Z-67ee4f1f`。

- CMake: Ninja、`CMAKE_BUILD_TYPE=Release`、`SHELF_BUILD_TESTS=ON`、`CMAKE_HIP_ARCHITECTURES=gfx1201`、`SHELF_ROCM_ROOT=/opt/rocm/core`。ホスト・HIP とも ROCm clang を使用。
- libc++: `SHELF_LIBCXX_LLVM_ROOT=/tmp/shelf-libcxx23/root/usr/lib/llvm-23`。テスト実行時もこのディレクトリの `lib` と `/opt/rocm/core/lib` を `LD_LIBRARY_PATH` に指定した。
- 既存の外部モデルテストには `SHELF_PLAMO3_MODEL_DIR=~/datapool/ai_models/safetensors/plamo-3-translate-0.8b` と `SHELF_QWEN4EXP_MODEL_DIR=~/datapool/ngram4-staging/qwen4exp-e2e-link` を指定した。後者は `ngram_manifest.json` を含む Ngram4 版が必要。
- `cmake --build build -j20` の後、`ctest --test-dir build -L '^cpu$' --output-on-failure -j6` を実行し、終了コードとスキップがないことを確認した。

## Milestone 2 への引き継ぎ

1. [vLLM のループ](https://github.com/vllm-project/vllm/blob/5aea30579ad672c3c35be43112b7a1f7b293a09e/vllm/models/inkling2/nvidia/loop.py) と同様に、重みは物理層、KV と conv state は `Visit::cache_slot` で引く。論理層 18・30 では Core の 2 ブロックを前パスのメッセージ用に残し、Prelude の partial から再開する。Coda には最終パスの状態を渡す。
2. CPU の `attn_res` には未スケールのクエリを渡す。`attn_queries.i` の利用先は物理層 `i+1`。`cross_pass_messages` の出力は attn / k / v / mlp の順。`blend` は dest と message の RMS を個別に計算する。CPU 参照は高精度で内積を集計し、pair・低ランク射影後・出力で BF16 に丸める。GPU 比較はビット一致と数値許容差を区別する。
3. Expert の方式は層番号から推測せず、`hf_quant_config.json` の対応表を使う。MXFP8 の宣言は `[32,32]` だが、格納された scale は行ごとに K 方向 32 列をまとめる。NVFP4 は K 方向 16 列。GPU では packed のまま常駐させ、選択した expert の展開結果を CPU の `expert_row` と比較できる。
4. 最初の GPU 比較は BF16 KV、固定バッチ、テキスト単体とし、AttnRes → controller → 層出力 → logits の順に比較する。DSpark と Vision は別工程とする。
