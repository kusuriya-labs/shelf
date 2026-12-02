# Qwen3.6 投機デコード基盤のクリーン統合検証（W4A8 / MXFP4 除外版）

- **対象コミット**: `95271324`（base `cf8e710e`）
- **作業ブランチ**: `exp/a05-qwen36-spec-clean`
- **検証環境**: Radeon AI PRO R9700（`gfx1201`、`ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55`）、ROCm 10.2、Release ビルド。全ジョブは `shelf-lab submit` 経由で実行し、すべて `contamination_flag=0`。

## 1. 統合範囲

二つの実験ブランチ（Qwen3.6 BF16 MTP / DFlash2 8-tap 接続、qwen35moe バッチ verify）から、次の部分だけを 1 コミットに統合した。

| 取り込んだもの | 主な場所 |
| --- | --- |
| 外部 BF16 MTP ロード（`--mtp-dir`）と qwen35moe ネイティブ MTP 投機経路 | `qwen35moe_model_load.cpp`、`compute_cli.cpp`、`mtp_drafter.cpp` |
| DFlash2 target tap の最大 8 本化（`incoai` 8-tap drafter） | `feature_concat.hip`、`dflash2_spec_decoder.cpp`、`dflash2/executor.hip` |
| qwen35moe の K+1 行 `SPEC_VERIFY` 一括 verify と verify HIP graph | `speculation.hip`、`runtime/executor.hip` |
| 純粋 IEEE FP32 GDN verify / compact commit | `recurrence_decode.hip`、`gdn_recurrence_dispatch.hip`、`recurrence.hip` |
| FP8 drafter bundle（`DFlash2DraftModel`）の受理と FP8 変換ツール | `dflash2/weights.cpp`、`tools/quantize/dflash2_quantize.py`（`--format fp8` のみ） |
| 回帰テストと正本ドキュメント | `test_qwen35moe_spec_verify_rollback`、`docs/developer/{qwen35moe,dflash2,mtp}.md`、`docs/user/{compute,env_vars}.md` |

除外したもの（判断 A-05: 2）:

- W4A8-INT4 一式: `int4_w4a8` カーネル、`int4_native` コーデック、マニフェスト / `QuantSpecId` / `MatrixEncoding` の Int4 系、`activation_quantize_int8_g128`、weight loader / canonical partition の Int4 分岐、`test_int4_w4a8_{canonical,linear}`。
- MXFP4 drafter 一式: drafter `quantized_linear` の Mxfp4 / Int4 分岐、`SHELF_MTP_QUANT=mxfp4` によるロード時 MXFP4 化、DFlash2 weights の Mxfp4 / Int4 受理、linear selector への `kFamilyMxfp4` 追加。
- 量子化ツールとベンチの MXFP4 / INT4 モード、およびそれらを記述した研究ドキュメント。

追加差分（`cf8e710e..95271324`）に `w4a8` / `int4` / `MTP_QUANT` は含まれない。残る `mxfp4` の出現は、既存の target 側 MXFP4 経路への参照だけである。

main との競合は次のように解消した。

- `speculation.hip`: prefill の `tail_position` は、main の n-gram 条件と qwen35moe の全量 prefill 条件の両方を満たすようにした。
- `dflash2_spec_decoder.cpp`: main の `gather_tree_path` を採用し、tap 数を `target_hidden_tap_count` にした。
- `check_kernel_spills.py`: 両方の監視対象を残した。

## 2. ビルドと回帰ゲート

| ゲート | 結果 | ジョブ |
| --- | --- | --- |
| Release ビルド（`gfx1201`、795 ターゲット） | 成功 | `job-20261202T085754Z-8600e5e8` |
| `tools/check_kernel_spills.py --build-dir build --list` | 契約 OK。新規の `feature_concat_kernel`、`bf16_expert_gemv`、`shelf_gdn_recurrence_decode_vec_{,verify_,commit_}v32_t128` も含め全カーネルで spill 0、private 0 | `job-20261202T090247Z-79a46282` |
| CPU CTest（`-L "^cpu$" -LE optional`） | 162/162 PASS | `job-20261202T085953Z-c5c8c758` |
| GPU CTest（`-L "^gpu1$" -LE optional`、`test_moe_layer_e2e` と `test_qwen35_gdn_gate_reference` は除外） | 106/106 PASS、skip 0。`test_qwen35moe_spec_verify_rollback` を含む | `job-20261202T090411Z-47cfd53e` |

## 3. Qwen3.6-35B-A3B 実機 E2E（AR / DFlash2 EXL3 / Native MTP）

- Target: `Qwen3.6-35B-A3B-EXL3-INT8-4bpw-mul24`（VRAM 常駐、`MEMORY_PLAN target weights` は 16,599 MiB）
- DFlash2 drafter: `Qwen3.6-35B-A3B-DFlash2-EXL3-INT8-4bpw`（`draft weights` 450.6 MiB）
- Native MTP: `--mtp --mtp-dir Qwen-Qwen3.6-35B-A3B`（BF16 の `mtp.*`。target 側の占有は 18,207 MiB）
- 条件: 6 ドメイン × 各 2 問（issue64 監査と同一の 12 問）、`--max-new-tokens 256`、`--temperature 0`、`--prefix-cache 0`、`--dflash2-drafts 7` / `--mtp-drafts 7`
- コマンド: `tools/bench_qwen36_spec.py --target <target> --prompts-dir <prompts_dir> --modes ar dflash2_exl3 mtp_bf16 --out-dir <out_dir>`（`job-20261202T090735Z-c019dbd8`、857 秒。生の JSON / gzip 出力は公開リポジトリから除外）

### 3.1 全体（12 問）

| 方式 | 完走 | AR と完全一致 | 平均 τ | 平均 tok/s（AR 比） | 時間加重 tok/s | draft GPU / round | verify / round | KV budget (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AR | 12/12 | — | — | 145.49（1.000×） | 145.04 | — | — | 14,766 |
| DFlash2 EXL3-INT8-4bpw | 12/12 | **12/12** | 2.582 | **170.13（1.169×）** | 138.65 | 2.69 ms | 20.43 ms | 13,793 |
| Native MTP（BF16） | 12/12 | **12/12** | 2.616 | 138.15（0.950×） | 122.23 | 8.85 ms | 17.06 ms | 12,667 |

投機 2 方式の 24 実行（計 6,096 生成トークン）はすべて、Greedy AR と生成トークン ID 列が完全に一致した（lossless）。τ は 1 ラウンドあたりの平均受理 draft 数である。時間加重 tok/s は、τ が低く所要時間の長い日本語自然文の比重が大きくなるため、12 問の単純平均より低い。

### 3.2 ドメイン別（各 2 問の平均）

| ドメイン | AR tok/s | DFlash2 tok/s（AR 比、τ） | MTP tok/s（AR 比、τ） |
| --- | ---: | ---: | ---: |
| 日本語解説 | 139.5 | 86.5（0.62×、0.73） | 91.8（0.66×、1.33） |
| 翻訳 | 149.0 | 110.8（0.74×、1.26） | 96.4（0.65×、1.47） |
| 日本語仕様コード | 150.5 | 150.1（1.00×、2.04） | 122.3（0.81×、2.13） |
| 英語説明 | 143.6 | 127.0（0.88×、1.62） | 109.6（0.76×、1.85） |
| 英語コード | 147.3 | **204.3（1.39×、3.34）** | 151.2（1.03×、2.93） |
| 数学・JSON（推論） | 143.2 | **342.2（2.39×、6.51）** | 257.6（1.80×、5.99） |

### 3.3 個別値（tok/s、括弧内は τ）

| case | AR | DFlash2 EXL3 | MTP BF16 | 生成長 | 一致 |
| --- | ---: | ---: | ---: | ---: | :---: |
| `ja-explain-1` | 152.1 | 89.9 (0.80) | 89.1 (1.26) | 256 | ✓ |
| `ja-explain-2` | 126.8 | 83.0 (0.66) | 94.6 (1.41) | 256 | ✓ |
| `ja-translate-1` | 149.0 | 93.5 (0.86) | 100.6 (1.55) | 256 | ✓ |
| `ja-translate-2` | 148.9 | 128.1 (1.66) | 92.1 (1.38) | 232 | ✓ |
| `ja-code-1` | 151.9 | 162.3 (2.27) | 132.5 (2.40) | 256 | ✓ |
| `ja-code-2` | 149.1 | 137.9 (1.80) | 112.2 (1.87) | 256 | ✓ |
| `en-prose-1` | 151.8 | 133.4 (1.74) | 110.3 (1.87) | 256 | ✓ |
| `en-prose-2` | 135.3 | 120.5 (1.50) | 108.9 (1.83) | 256 | ✓ |
| `en-code-1` | 142.8 | 186.0 (3.05) | 136.2 (2.54) | 256 | ✓ |
| `en-code-2` | 151.8 | 222.6 (3.64) | 166.1 (3.32) | 256 | ✓ |
| `math-json-1` | 141.9 | 352.6 (6.73) | 259.1 (6.08) | 256 | ✓ |
| `math-json-2` | 144.5 | 331.8 (6.29) | 256.0 (5.89) | 256 | ✓ |

所見:

- 構造化出力（コード・数学・JSON）では、DFlash2 EXL3 drafter が AR 比 1.39〜2.39× になる。
- 日本語の自然文と翻訳は、`incoai` 重みの τ が 1 未満〜1.3 程度と低く、AR より遅い。日本語負荷では、投機を無効にするか、日本語対応の drafter を検証する必要がある。この傾向は BF16 監査（[issue64](../20261201/issue64_qwen36_spec_mtp_dflash2.md)）と同じである。
- Native MTP は τ では DFlash2 と同程度だが、7 ステップ逐次の draft（8.85 ms/round）が重く、全体では AR 比 0.95× にとどまる。
- ベンチの `draft_ms/rnd` 列（DFlash2 0.11 ms）はホスト側 enqueue 時間である。上表の draft GPU / round は `DFLASH2_DRAFT_GPU_MS / DFLASH2_ROUNDS` から求めた。

## 4. Qwen3.8-27B EXL3-INT8-4bpw 非退行（`pp2048` / `tg`）

- Model: `~/datapool/rocm-exl3-rdna2/models/qwen38-27b-exl3-4bpw-mul24`（`hf-stage/Qwen3.8-27B-EXL3-INT8-4bpw` の実体。stage 側はシャードが symlink で、bundle root の外を指すため loader が拒否する）
- 比較: base `cf8e710e` と本コミットのビルドを、同じジョブ内で交互に実行した。順序の影響を除くため、rep 1〜2 は base を先、rep 3〜4 は new を先に測った（`job-20261202T095006Z-960fdbdc`、`job-20261202T104825Z-0821d76d`）。
- `pp`: `shelf-bench pp --prompt-tokens 2048 --runs 3 --warmup 1`（各 rep の median、GPU tok/s）
- `tg`: `shelf-bench tg --mode greedy --context 128 --tokens 128 --warmup 2`（GPU tok/s）

| 指標 | rep1 base / new | rep2 base / new | rep3 new / base | rep4 new / base | 平均 base | 平均 new | 差 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| pp2048 (tok/s) | 3029.99 / 3002.86 | 2980.03 / 2956.67 | 3032.44 / 2997.45 | 2982.94 / 2951.82 | 2989.82 | 2993.73 | +0.13% |
| tg (tok/s) | 33.93 / 33.86 | 33.80 / 33.79 | 33.89 / 33.85 | 33.82 / 33.76 | 33.84 | 33.84 | ±0.0% |

- pp は、各 rep で先に実行した側が 0.8〜1.2% 速い（温度の影響）。順序をそろえて平均すると、差は計測誤差の範囲に収まる。
- tg の `GREEDY_TOKEN_SUM` は全 8 回で `1052363` と一致し、生成内容も変わっていない。

## 5. 結論

- W4A8-INT4 と MXFP4 drafter の配線を完全に除いたうえで、Qwen3.6 投機デコード基盤を `cf8e710e` の上に統合した。ビルド、spill 契約、CPU 162 件、GPU 106 件のテストはすべて通過した。
- 実機の Qwen3.6-35B-A3B EXL3 target で、DFlash2（EXL3-INT8-4bpw）と Native MTP の 24 実行すべてが Greedy AR と完全一致した。DFlash2 は 12 問平均で AR 比 1.169×、数学・JSON では 2.39× だった。
- Qwen3.8-27B EXL3-INT8-4bpw の `pp2048` と `tg` は base と同等で、退行はない。
