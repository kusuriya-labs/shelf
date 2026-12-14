# GPU-MCU の形式検証（Lean 4 Stage A）

`formal/gpu_mcu/` では、AQL リング、完了番号の周回、協調起動の容量、連鎖カウンタと引数領域の契約を検証する。使用するのは `lean-toolchain` に固定した Lean 4 v4.36.0 と同梱ライブラリで、Mathlib や GPU は不要。実行ファイル `shelf-mcu-cert` は、入力した線形プランがこのモデルの条件を満たすかを判定する。

## 実行手順

以下はすべてリポジトリのルートから実行する。`lake` と `lean` は PATH に追加しておく。

```bash
(cd formal/gpu_mcu && lake clean && lake build)
python3 tools/check_lean_hygiene.py --axioms --verbose
cert=formal/gpu_mcu/.lake/build/bin/shelf-mcu-cert
"$cert" constants
"$cert" verify formal/gpu_mcu/fixtures/qwen4_35b_mtp_k2_valid.json
"$cert" verify-batch formal/gpu_mcu/fixtures/qwen4_35b_mtp_*.json
"$cert" verify - < formal/gpu_mcu/fixtures/qwen4_35b_mtp_k3_valid.json
pytest tests/unit/test_gpu_mcu_lean_verify.py
```

`verify` は受理時に標準出力へ `VERIFIED` を出し、終了コード 0 を返す。契約違反は標準エラーへ `REJECTED` を出して 1、引数、読み込み、JSON 構文、スキーマのエラーは 2 を返す。`verify-batch` は指定順に各入力を検査し、最大の終了コードを返す。

## 入力するプラン

[正例](../../formal/gpu_mcu/fixtures/qwen4_35b_mtp_k2_valid.json)は手作りの検証用データである。ファイルと標準入力に共通で、上限は 16 MiB、文字コードは UTF-8。オブジェクトのキーは重複不可で、未知のフィールドも拒否する。整数は符号、小数部、指数のない 20 桁以内の十進表記に限る。

| 必須フィールド | 条件 |
|---|---|
| `ring_cap`, `queue_ahead_depth` | `1 ≤ queue_ahead_depth ≤ ring_cap < 2^32`。JSON には解決済みの深さを指定する。 |
| `total_wgps`, `mcu_wgps`, `max_coop_per_wgp` | `0 < mcu_wgps < total_wgps`。WGP 当たりの常駐上限は正。総 CU 数、常駐上限、ワーカー容量は各 32 ビットに収める。 |
| `kernarg_slot_stride` | 正の 16 バイト倍数。最大スロット数を掛けたバイト数が 64 ビットに収まること。連鎖使用時は 416 バイト以上。 |
| `nodes` | 実行順の配列で 1～16384 件。`end` は末尾の 1 件だけ。 |

各ノードには `kind`、真偽値の `barrier`、`chain_capable`、`coop_launch`、自然数の `grid_blocks`、`kernarg_bytes` が必要。任意の文字列 `name` は表示用で、識別子として使わない。同じディスパッチを繰り返してもよい。

- `dispatch` と同期処理を伴う `sync_chain` はディスパッチとして扱う。ブロック数は 1～4294967295。協調起動時はワーカー容量以下とする。
- `wait`、`wait_chain`、`in_wgp`、`end` はブロック数と引数サイズを 0、`barrier` を真、ほかのフラグを偽とする。`wait` は有効なディスパッチを消費し、`in_wgp` でも通常の待機対象を解除する。`wait_chain` には先行する連鎖加算が必要。
- 単一レーンかつ通常のバリア設定を想定する。`chain_capable` は行数や強制バリアなどを解決した後に実際にカウンタへ加算するディスパッチを示す。`barrier=false` は自ノードが連鎖対象で、先行する連鎖状態が有効な場合だけ許す。先頭、通常の `wait` 直後、非連鎖ディスパッチ直後では許さない。
- `kernarg_bytes` はメタデータ追加前の引数セグメント長。上限は 384 バイトで、16 バイトに切り上げてさらに 16 バイト加えた領域がスロットに収まること。プラン中に連鎖があれば、非連鎖を含む全ディスパッチでこの領域を 384 バイト以内に収め、`McuChainRec` の区間 `[384, 416)` を空ける。

## 証明の範囲

| モジュール | 公開定理数 | 主な保証 |
|---|---:|---|
| `Constants` | 5 | 引数領域の境界とレコードの整列。 |
| `AqlRingSafety` | 14 | `ringStep_preserves_wellFormed`、`ring_global_progress`、停止観測後の書き込み禁止、終了後の未通知 Doorbell ゼロの保存。 |
| `WraparoundArith` | 8 | 32 ビットの非零差が 1 周未満なら不一致を検出できる。64 ビットの `mcu_chain_pending` は符号なし差の最上位ビットで、差が半周ちょうどなら未達と判定する。 |
| `CuPartitionCoop` | 7 | CU 数の保存、R9700 の既定マスクの排他性、申告した常駐上限に対する容量判定。32 WGP のうち 1 WGP を隔離し各 4 ブロックなら上限は 124。 |
| `PlanAndAbiChecker` | 9 | `checkPlan_sound` は受理から `PlanSafe` を導く。`checkPlan_prefix_counter` は任意の先頭部分について、64 ビットの逐次発行値と基準値に連鎖ブロック総数を足した値の一致を示す。`checkPlan_accepts_chain` は連鎖を含む受理例。 |

リングモデルは `micro_fsm_run_once.h` の通知判定と `micro_fsm_kernarg.h` の空き待ち判定を分ける。実装で深さ 0 は `max(1, ring_cap - 1)` を意味する。空き待ち側はさらに容量で上限を切る。ホスト側の検査を外して深さ 128、容量 64 とすると、未通知 64 件で満杯でも通知されない反例が成立する。進行性は通知をまとめるモードで読み取り位置を更新した時点から次の操作が可能という性質である。読み書き位置は自然数で表し、停止はプロデューサが停止を観測した時点とする。

## 監査と信頼境界

`lake build` では `ShelfMcu/AxiomAudit.lean` が読み込んだ証明モジュールの宣言を列挙し、非公開定理や自動生成された補題も含めて `Lean.collectAxioms` を実行する。許可公理は `propext`、`Classical.choice`、`Quot.sound` のみ。`--axioms` は再ビルド後、`Main` を含む全モジュールで監査を再実行し、ソース上の公開定理 43 件を `#print axioms` で個別に照合する。

Lean のカーネルと許可公理が証明の信頼基盤である。CLI の判定にはコンパイラ、ランタイム、JSON から `PlanSpec` への変換も関わる。入力した機器構成や実効フラグが実機と一致すること、各ブロックがちょうど 1 回完了を通知することは仮定する。C++ 全体との同値性、分岐や複数レーン、完了スロットの識別、実アドレスや HSACO、GPU のメモリ順序、スケジューリングや実行完了時間は検証範囲外である。

通常のテスト構成では `test_gpu_mcu_lean_static`（CPU・必須）が Python で禁止構文と C++ ヘッダの 8 定数を照合する。`lake` と `lean` の両方が CMake 構成時に見つかる場合に限り、`test_gpu_mcu_lean_verify`（CPU・必須・formal）を追加する。単独実行には次のコマンドを使う。

```bash
python3 tests/unit/test_gpu_mcu_lean_verify.py --static-only
python3 tests/unit/test_gpu_mcu_lean_verify.py --require-lake
```
