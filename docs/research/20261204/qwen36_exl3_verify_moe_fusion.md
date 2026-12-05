# Qwen3.6-35B-A3B EXL3 8 行 verify の grouped MoE 最適化記録

- 融合単独の初期基準は `8508dfef`。spill 修正を含む比較では `255e8dfc` を使用した。
- 実機・条件: R9700（`gfx1201`、`ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55`）、ROCm 10.2、Release、BF16 KV、`shelf-lab` による排他実行
- 対象モデル: `Qwen3.6-35B-A3B-EXL3-INT8-4bpw-mul24`（`hidden=2048, moe_inter=512, experts=256, top_k=8, layers=40`）、DFlash2 drafter（BF16 および EXL3-INT8 4bpw）

**結論: ACCEPT。** `SWIGLU` 重複起動・`Skipped` 判定漏れの修正、`gate+up+SwiGLU` 単一カーネル融合（`n_tiles = 1`）、および `tokens <= 16` の `kGroups = 1` 化により、8 行 verify の routed MoE カーネル合計を `~197.2 ms`（`~7.58 ms/round`）から `118.55 ms`（`4.56 ms/round`、**−39.9%**, `−3.03 ms/round`）へ削減し、DFlash2 E2E 速度は BF16 drafter で **+16.27%**（`118.74 → 138.06 tok/s`）、EXL3 drafter で **+16.69%**（`133.74 → 156.06 tok/s`、AR `150.85 tok/s` を上回る）へ向上した。独立監査でも生成 ID が一致し、速度向上を再現した。融合単独の候補には既存の spill が残った。続いて GDN、Hy4、PLaMo、MoE と参照 attention を修正し、Release の製品カーネルで全件ゼロを確認した。

## 1. 基準（`8508dfef`）の原因分析とトレース結果

ROCm 10.2 `rocprofv3 --kernel-trace`（`prompt_prose` 64 tok・DFlash2 BF16・26 verify rounds + prefill 1 回）およびソース解析により、次の 3 つのボトルネックを特定した。

1. **`SWIGLU` スキップ漏れと重複起動**:
   - `optimized_dispatch.hip` の `KernelId::SWIGLU` 分岐が `moe_down.value().kind == OptimizedLaunchKind::Launched` のみを判定しており、`try_launch_swiglu_moe_down` が返す `OptimizedLaunchKind::Skipped` でスキップされなかった。
   - `moe_dispatch.hip` の `try_launch_moe_grouped_exl3` が `if (swiglu.found && !fused_swiglu) launch_swiglu_bf16(...)` を呼んでいたため、後続 `SWIGLU` の通常ディスパッチと合わせて同一の `shelf_swiglu_bf16` が 2 重起動されていた（トレース上で `3,201` 起動 / `12.21 ms`）。
2. **`gate` / `up` 分離起動による 8 重入力回転と中間 VRAM 往復**:
   - 8 行 verify 時（`tokens * top_k = 64 < 128`）は `moe_pre_rotate_plane` が無効なため、`gate`・`up` それぞれ 4 個の N ブロックが独立に入力 `suh` + FWHT128 + INT8 量子化を繰り返し（計 8 回）、さらに `gate_rows` / `up_rows` を VRAM 経由で `SWIGLU` へ渡していた。
3. **`tokens <= 16` における不要な `kGroups = 2` 強制**:
   - `tokens <= 16` では各 expert が 1 トークンに最大 1 回しか選ばれないため、`group_rows[g] <= 16`（expert 当たり最大 1 グループ）で融合が発生しないにもかかわらず `expert_group_begin` が渡され、`decode.hip` が `kGroups = 2` テンプレートを選択して VGPR・LDS 増加と occupancy 低下を招いていた。

## 2. 実験ラウンドとアブレーション

### Round 1（`n_tiles=1` 融合 `gate_up_swiglu` + `kGroups=1` + `SWIGLU` 修正）

- `gemm_mul24_grouped_kernel_gate_up_swiglu`（16 warp を `gate` 8 warp / `up` 8 warp に分割、LDS 上で `xbuf` と `out_bf16` を union 共有、並列 warp 入力回転・レジスタ上 SwiGLU）を実装し、`tokens = 1..16` で適用。
- `tokens <= 16` では `expert_group_begin = nullptr` を渡して `down` 等を `kGroups = 1` に統一。
- `prompt_prose` 128 tok 単回計測: DFlash2 BF16 で `VERIFY_GPU_MS` `841.88 → 695.44 ms`（`118.14 → 137.39 tok/s`）、EXL3 で `792.20 → 652.62 ms`（`132.91 → 155.90 tok/s`）、出力 ID は AR と完全一致。

### Round 2（`prompt_prose` 128 tok アブレーション）

| 構成 | DFlash2 BF16 `VERIFY_GPU_MS` / `tok/s` | DFlash2 EXL3 `VERIFY_GPU_MS` / `tok/s` | 判定 |
| --- | ---: | ---: | --- |
| `r2_default`（`gu_nt=1, down_nt=2, prerot_min=128`） | `695.50 ms` / — | `651.21 ms` / `156.39` | **ACCEPT（最良）** |
| `r2_gu_nt2`（`gu_nt=2`） | `699.08 ms` / `137.36` | `654.87 ms` / `155.69` | REJECT（+3.6 ms 悪化） |
| `r2_down_nt1`（`down_nt=1`） | `694.90 ms` / `137.96` | `652.41 ms` / `156.24` | REJECT（既定と誤差範囲） |
| `r2_prerot64`（`prerot_min=64`） | `732.54 ms` / `132.71` | `687.47 ms` / `149.71` | REJECT（起動増により +37 ms 悪化） |
| `r2_prerot64_down_nt1` | `732.17 ms` / `132.52` | `688.01 ms` / `149.51` | REJECT（同上） |

## 3. Round 3 最終確定検証

一時チューニング用環境変数を除去したクリーンビルドで、AB/BA 交互 5 ペア、多プロンプト、他経路非回帰、全 CPU テスト・スピル検査・GPU テストを実施した。

### `rocprofv3` カーネル起動・時間比較（`prompt_prose` 64 tok DFlash2 BF16, 26 verify rounds + prefill）

| カーネル種別 | 基準版（起動数 / 合計 ms） | 確定版（起動数 / 合計 ms） | 備考 |
| --- | ---: | ---: | --- |
| `gemm_mul24_grouped_kernel_gate<2,1>` | 2,160 / 152.67 | 80 / 11.69 | 80 は prefill 分のみ残存 |
| `gemm_mul24_grouped_kernel_gate_up_swiglu<1>` | — | 1,040 / 81.11 | verify `gate+up+swiglu` 融合 |
| `shelf_swiglu_bf16` | 3,201 / 12.21 | 1,081 / 1.80 | verify/prefill routed `SWIGLU` 重複解消 |
| `gemm_mul24_grouped_kernel`（`down`） | 1,080 / 50.78 (`kGroups=2`) | 1,040 / 37.44 (`kGroups=1`) + 40 / 4.95 (`kGroups=2` prefill) | `down` verify `-18.3%` |
| 全起動合計（トレース全体） | 137,435 / 825.17 | 134,275 / 749.01 | −3,160 起動 |

### 正しさ・スピル・他経路非回帰

- **カーネルスピル検査**: `tools/check_kernel_spills.py` の既定の検査対象で `vgpr_spill=0`, `sgpr_spill=0`, `priv=0` PASS（`gemm_mul24_grouped_kernel_gate_up_swiglu` は 77〜153 VGPR / 48 SGPR / 24,704〜25,344 LDS）。
- **CPU CTest**: `166/166` PASS（`138.14 sec`）。
- **GPU MoE / EXL3 テスト（`gpu1;required`）**: 新規 `gu-swiglu` 4 ケース（3/4 bpw、`n_tiles` 1/2、`bf16_intermediate` 有無、`token_rows` / `group_row_base`、padding 不変検査、全 4 ケース `diff=0 max_err=0`）を含む `test_exl3_mul24_grouped` など 14/14 PASS。なお `test_moe_layer_e2e` は本 worktree 内の `tests/fixtures/qwen35moe/oracle.safetensors` が未取得 `git-lfs` ポインタであるためファイル読込で失敗した（MXFP4 単層参照用、今回変更外の既知環境制約）。
- **多プロンプト Greedy AR 一致（128 tok）**: `prompt_prose` / `prompt_code` / `prompt_ja` の全 3 入力において AR・DFlash2 BF16・DFlash2 EXL3 全件で基準 AR と生成 ID 完全一致（`code` DFlash2 EXL3 で `259.08 tok/s`）。
- **他経路非回帰**: `pp2048` は `221.86 → 218.54 ms`（prefill の `SWIGLU` 冗長起動解消により `-1.50%` 短縮）、`tg128`（AR `M=1`）は `852.72 → 854.97 ms`（誤差範囲、`prompt_prose` AR は `842.4 → 841.9 ms`）。

## 融合単独の独立監査

公開版 `2386dc92` と統合候補 `9dc800e1` の Release ビルドを比較した。R9700 で英語散文を 128 トークン生成し、交互実行 6 組の中央値で BF16 ドラフターは 118.91 → 137.85 tok/s、EXL3 ドラフターは 133.87 → 156.34 tok/s だった。12 問を 3 モードで実行した全 36 条件で基準の逐次生成と ID が一致した。計測中は別のサーバーが GPU に常駐し、ブローカーの混入フラグは全ジョブで 0 だった。

正規の LFS オブジェクトを復元し、CPU テスト 166 件と必須受け入れテスト 279 件がすべて通過した。全件検査では基準 1,103 カーネル、候補 1,111 カーネルのうち、同じ 12 件で spill または private 領域が非ゼロだった。新規の融合カーネル 8 件は両方ともゼロだった。


## spill 修正を含む独立比較

公開版 `255e8dfc`、融合単独 `57ec5947`、spill 修正を含む `b51bee58` を比較した。製品の Release オブジェクトで非ゼロだった 13 カーネルは、最終候補の 1,143 カーネルではすべてゼロになった。従来のアセンブリ再生成検査は PLaMo persistent decode の SGPR spill を検出できなかったため、判定対象を実オブジェクトに移した。

英語散文256トークンの交互測定で、MoE 融合は投機生成の高速化の大半を占めた。GDN verify の全13条件と Hy4 prefill の256行以上でも所要時間が短縮した。PLaMo の4 bit decode 射影は49〜64行で8〜14 µs 遅くなった。局所的な損失を記録し、生成全体での速度向上と全製品カーネルの spill 解消を採用根拠とした。結果の内訳は[性能記録](../../perf/current.md)を参照。

7入力・3生成モードを基準と候補で実行した全42条件で、生成 ID が基準の逐次生成と一致した。採否用の速度・ID 比較の最終180ジョブは混入フラグ0。旧基準上の必須受け入れテスト279件は通過したが、一括実行2回の混入フラグはどちらも1だった。
