# `shelf` GPU-MCU 側 実装タスクリスト（現行常駐＋共有 WGP ベース）

対象アーキテクチャ: AMD RDNA4 (`gfx1201` / 32 WGP, 共有 WGP 0 常駐モデル)  
前提方針: 現行の常駐 MCU＋共有 WGP（`SHELF_MCU_SHARED_WGP=1`）を維持し、`docs/idea/mcu_cheating.md` 未記載の発展施策を優先度順に段階実装する。

## 優先度サマリ

| Priority | テーマ | 主な対象ファイル | 期待効果 |
| :--- | :--- | :--- | :--- |
| **P0** | 共有 WGP 0 の制御優先度化＆同居枠最適化 | `aql.hip`, `micro_fsm.hip`, `cu_partition.hip` | 共有 WGP での制御遅延低減と高密度化 |
| **P1** | `SCOPE_SYS` 即時配信＋マルチトークン Stop マッチャ | `micro_fsm_in_wgp_router.h`, `mcu_mtp_verify.hip`, `serve.hip` | 長バースト維持のまま SSE 低遅延化・即停止 |
| **P1** | In-WGP 確率的サンプリング＋厳密 Rejection Sampling | `include/shelf/runtime/gpu_mcu/sampling/*`, `mcu_mtp_verify.hip` | `temp > 0 / top_p / min_p` で MCU-MTP を無損失解放 |
| **P1** | Paged KV のオンデマンド・ページ確保（GPU 側フリーリスト管理） | `continuous_batcher.cpp`, `mcu_batch_decode.hip`, `micro_fsm_in_wgp_router.h` | 過剰予約による VRAM 浪費と予約切れバースト打ち切りを同時解消 |
| **P1** | `ja_langmix_guard` と `logit_bias` の In-WGP 常駐化 | `ja_langmix_guard.cpp`, `logit_bias.cpp`, `include/shelf/runtime/gpu_mcu/sampling/*`, `mcu_batch_decode.hip` | 混入ガード・バイアス有効時でも 280+ tok/s 帯の MCU 自律ループを維持 |
| **P2** | `wall_clock64()` オンライン自己チューニング | `micro_fsm_run_once.h`, `micro_fsm_in_wgp_router.h` | コード・散文・Thinking 混在での固定閾値ロス解消 |
| **P2** | LPT 事前ソート＋動的 Split-K タスク記述子表 | `micro_fsm_in_wgp_router.h`, `mcu_batch_decode*_megakernel.hip` | `B=4..16`・混在長での `grid_barrier` テール遅延削減 |
| **P2** | Thinking 予算強制＆フェーズ別サンプリング動的切替（Reasoning State Machine） | `include/shelf/runtime/gpu_mcu/sampling/*`, `micro_fsm_in_wgp_router.h`, `mcu_mtp_verify.hip` | 0-Host で `</think>` 強制注入とフェーズ別サンプリング切替を 0 µs 完結 |
| **P2** | `logprobs` / `top_logprobs`・エントロピーの 0-Copy 抽出 | `include/shelf/runtime/gpu_mcu/sampling/*`, `mcu_mtp_verify.hip`, `mcu_batch_decode.hip` | 全語彙 D2H コピーを排除し `logprobs` 有効時の減速をほぼゼロ化 |
| **P2** | バッチ内の動的「強制トークン注入（Forced Prefill / Tool Output 差し込み）」 | `in_wgp_json_dfa.h`, `micro_fsm_in_wgp_router.h`, `mcu_mtp_verify.hip` | 定型構文・JSON キー名を一括消化し Tool Calling の実効速度を向上 |
| **P3** | Verify 裏ローリング KV 量子化（→RotG4）＆非同期 GDN 退避 | `micro_fsm_in_wgp_router.h`, `mcu_mtp_verify.hip`, `aql.hip` | 長文品質維持＋4bit 帯域圧縮、Prefix Cache 退避隠蔽 |
| **P3** | 非 MTP モデル向け投機制御の MCU 化（DFlash2 / 外部小型ドラフター・Draft Forest） | `dflash2_spec_decoder.cpp`, `speculative_budget.cpp`, `micro_fsm_run_once.h`, `micro_fsm_in_wgp_router.h` | MTP 非搭載モデル（Qwen3.8-27B 等）でも GPU 完結の 0-Host 投機ループを実現 |
| **P3** | Verify 裏での Prefix Cache 用チャンクハッシュ事前計算 | `prefix_cache.cpp`, `micro_fsm_in_wgp_router.h`, `mcu_mtp_verify.hip` | リクエスト終了時の Prefix Cache 登録・次リクエスト照合の CPU 負荷を削減 |

---

## P0: 共有 WGP（WGP 0）の制御優先度化＆同居枠の最適化

- [ ] **Control 用 AQL キューのハードウェア優先度引き上げ**
  - `src/shelf/runtime/gpu_mcu/infrastructure/aql.hip` の `GpuMcuAqlQueue::create` にオプションのキュー優先度指定を追加し、Control キューへ `hsa_amd_queue_set_priority(..., HSA_AMD_QUEUE_PRIORITY_HIGH)` を設定する。
  - `aql.hip` 起動ログ／エラー処理で非対応環境時のフォールバックを確認する。
- [ ] **MCU 側の動的 Wave 発行優先度（`s_setprio`）導入**
  - `src/shelf/runtime/gpu_mcu/execution/detail/micro_fsm_run_once.h` および `micro_fsm_in_wgp_router.h` で、AQL パケット構築・Doorbell 発行・`In-WGP` 処理の直前に `__builtin_amdgcn_s_setprio(3)` を発行する。
  - `WaitChain` の `s_sleep` ループ突入直前に `__builtin_amdgcn_s_setprio(0)` へ戻し、待機中に WGP 0 同居 Worker の SIMD 発行を阻害しないことを実機計測で確認する。
- [ ] **常駐 FSM の VGPR / LDS 棚卸しと同居上限の検証**
  - `shelf_gpu_mcu_fsm_kernel` の `vgpr_count` / 静的＋動的 LDS バイト数を精査し、`spill=0` を維持したまま WGP 0 の Worker 同居上限（現行 `3 CTA`）を `4 CTA` へ引き上げ可能か検証する。
  - 変更がある場合は `cu_partition.hip` および `formal/gpu_mcu/ShelfMcu/CuPartitionCoop.lean` の容量モデルを同期更新する。

---

## P1: `SCOPE_SYS` 即時トークンストリーミング＋In-WGP マルチトークン Stop マッチャ

- [ ] **Pinned Host 出力リングへの `SCOPE_SYS` 即時プッシュ**
  - `mcu_mtp_verify.hip` / `mcu_batch_decode.hip` の出力リングをホスト可視 Pinned Memory（または fine-grained 領域）へ接続し、各ラウンド／ステップ確定直後に MCU から `scope:SCOPE_SYS` で確定トークンと生成長を即時書き出す。
  - ホスト→MCU の 1-word キャンセル／新規要求割り込みフラグ（`host_abort_flag`）を MCU の毎ラウンド分岐点で確認し、クライアント切断時に 1 ラウンド以内で停止させる。
- [ ] **LDS 常駐マルチトークン Stop-Sequence マッチャ実装**
  - 複数トークンにまたがる停止列（例: `</tool_call>`, `\nUser:` 等）をホスト側でコンパクトなローリングハッシュ表（または小規模 Aho-Corasick 遷移表）にコンパイルして MCU へ渡す。
  - `mcu_in_wgp_mtp_accept` およびバッチ確定ステップ内で LDS 常駐マッチャを評価し、一致時に即座にバースト終了フラグを立てる。
- [ ] **サービング連携と長バースト計測**
  - `shelf-server` 側でバースト完了を待たずに Pinned 出力リングをポーリングして SSE 配信する経路を実装する。
  - `SHELF_MCU_SERVE_MTP_BURST` を 8 → 64〜128 へ引き上げた際の TTFT・1 トークン配信ジッタ・実効 `tok/s` を比較する。

---

## P1: In-WGP 確率的サンプリング＋厳密 Speculative Rejection Sampling

- [ ] **MCU WGP 向け PRNG と決定論的シード契約**
  - `include/shelf/runtime/gpu_mcu/sampling/` に Philox（または SplitMix64）のデバイス／ホスト共通実装を追加し、ラウンド番号・位置インデックスから再現可能な乱数列を生成する。
- [ ] **Wave32 並列 Softmax＋Top-K / Top-P / Min-P フィルタ**
  - 128 KB LDS 予算内で動作する `temperature` スケーリング・Softmax・`top_k` / `top_p` / `min_p` フィルタを `in_wgp_sampling_engine.h` へ実装する。
  - `InWgpSamplingLayout` の LDS 予算計算と `formal/gpu_mcu/ShelfMcu/InWgpSamplingSafety.lean` の境界検査を更新する。
- [ ] **Draft / Target 確率比による厳密 Rejection Sampling**
  - Draft ステップ側で採用トークンの確率 $q(x)$ を保存し、Accept ステップ（`mcu_in_wgp_mtp_accept`）で Target 確率 $p(x)$ と比較して $\min(1, p(x)/q(x))$ で受理判定する。
  - 拒絶時は残差分布 $\mathrm{norm}(\max(0, p - q))$ から MCU WGP 内で再サンプリングし、`SHELF_MCU_MTP` の Greedy 専用制限を解除する。
- [ ] **CPU オラクル一致テスト**
  - 既存の `SHELF_MCU_SAMPLING_CHECK=1` を拡張し、同一シード・同一ロジット下で CPU 側リファレンスとトークン列が完全一致することを検証する。

---

## P1: Paged KV のオンデマンド・ページ確保（GPU 側フリーリスト管理）

- [ ] **GPU 側ロックフリー空き KV ページ・スタックの導入**
  - `src/shelf/runtime/continuous_batcher.cpp` の `SHELF_MCU_BATCH_BURST` で行っている事前 Banker 過剰予約（`reserve_sequence_append` による最悪ケース分の空きページ確保と終了後回収）を置き換え、GPU 上にロックフリーの空き KV ページ・スタックを配置する。
- [ ] **ページ境界跨ぎ時の MCU 完結 `pop` とページ表の直接更新**
  - `micro_fsm_in_wgp_router.h` / `mcu_batch_decode.hip` で、ページ境界（例: 16 トークン）を跨いだ瞬間に MCU が 1 命令で空きページを `pop` し、デバイス側 KV ページ表（`block_table`）を直接更新する。
- [ ] **空きページ閾値通知によるホスト補充連携**
  - 空きページ残数が低水位閾値を割った時のみ `SCOPE_SYS` 経由でホストへ補充通知を行い、過剰予約による VRAM 浪費と予約切れによるバースト強制終了を同時に解消する。

---

## P1: `ja_langmix_guard`（他言語混入ガード）と `logit_bias` の In-WGP 常駐化

- [ ] **語彙クラス表・疎ハッシュ表のデバイス常駐化**
  - `src/shelf/runtime/ja_langmix_guard.cpp`（`ja_langmix_tables.h`）の語彙クラス表（`uint8_t* classes` を数 bit 圧縮して数十 KB 規模に格納）と `src/shelf/runtime/logit_bias.cpp` の疎ハッシュ表を、MCU から直接参照できるデバイスバッファへ配置する。
- [ ] **In-WGP Accept / 候補採点経路での一括適用とフォールバック解除**
  - `include/shelf/runtime/gpu_mcu/sampling/in_wgp_sampling_engine.h`、`mcu_in_wgp_mtp_accept`、`mcu_batch_decode.hip`（`batch_greedy_sampling_eligible` の `logit_bias_enabled()` 除外等）を拡張し、候補採点・Accept 時に語彙クラスガードとトークン別バイアスを一括適用する。
  - 日本語生成の簡体字混入ガードや API の `logit_bias` を有効にしても通常 HIP 経路へ落とさず、280+ tok/s 帯の MCU 自律ループを維持できることを実機計測する。

---

## P2: `wall_clock64()` 自律テレメトリによるオンライン自己チューニング

- [ ] **LDS 内軽量 EMA テレメトリの実装**
  - `micro_fsm_run_once.h` で `wall_clock64()` を用いて 1 ラウンドの経過サイクル・受理トークン数・実効 `tok/ms`・`d0/d1` 受理率を LDS の EMA 変数へ記録する（ホスト同期なし）。
- [ ] **閾値・パラメータのオンライン適応制御**
  - 実効 `tok/ms` を報酬とするヒステリシス付き EMA 制御（または軽量バンディット）を MCU 内に追加し、`DynK` 閾値（`th1`, `th3`）や `draft_hot`、MoE 疎密閾値をワークロード変化（散文 ↔ コード ↔ Thinking）に応じて自動調整する。
- [ ] **診断出力と A/B 評価**
  - 終了時にのみ統計サマリをホストへ書き出すオプトイン環境変数（例: `SHELF_MCU_AUTOTUNE_STATS=1`）を用意し、固定閾値との E2E `tok/s` 差を計測する。

---

## P2: Straggler 対策（LPT 事前ソート＋動的 Split-K タスク記述子表）

- [ ] **MoE / QSA 向け LPT タスク記述子生成の In-WGP 実装**
  - `B=4..16` の MoE で各 Expert の割り当て行数（`hit_rows[]`）、または混在長バッチの QSA で各リクエストの KV 長を MCU WGP が読み取り、重いタスクが先頭に来る LPT 順のタスク記述子配列を生成する。
  - 平均より突出して重いタスクのみ Split-K 分割エントリへ展開する。
- [ ] **Worker ワークスティーリングとの接続**
  - `mcu_batch_decode*_megakernel.hip` の `queue_p1` / `queue_p2` 取得先を LPT タスク記述子配列へ切り替え、Worker 側に条件分岐を増やさずに負荷平準化する。
  - `rocprofv3` で `grid_barrier` 待機時間（テール遅延）の削減量を確認する。

---

## P2: Thinking 予算強制＆フェーズ別サンプリング動的切替（Reasoning State Machine）

- [ ] **LDS 常駐 Reasoning State Machine の実装**
  - MCU の LDS に小さな状態機械（`IN_THINKING` → `FORCE_CLOSE_INJECT` → `IN_ANSWER`）を持たせ、`<think>` / `</think>` の通過・思考トークン数（`reasoning_budget`）・思考ループ検知を GPU 完結でカウント・監視する。
- [ ] **思考予算超過時の 0-Host `</think>` 強制注入**
  - 思考トークン上限到達または思考ループ検知時に、ホスト同期ゼロで `FORCE_CLOSE_INJECT` 状態へ遷移し、`</think>` トークン列を強制注入して回答フェーズへ移行させる。
- [ ] **フェーズ別サンプリングパラメータの 0 µs 動的切替**
  - `in_wgp_sampling_abi.h` / `in_wgp_sampling_engine.h` にフェーズ別サンプリング設定を持たせ、「Thinking 中は DRY 強め＋高温度、回答フェーズ移行後は自動で DRY 弱め＋低温度」のような切替を 0 µs で完結させる。

---

## P2: `logprobs` / `top_logprobs`・エントロピーの 0-Copy 抽出

- [ ] **確定タイミングでの In-WGP `logsumexp`・上位 N 抽出**
  - `mcu_in_wgp_mtp_accept`（および `mcu_batch_decode.hip` の確定ステップ）で、MCU の 256 スレッドが `logsumexp` と上位 N 個の `(token_id, logprob)`（必要に応じてシャノンエントロピー）のみを算出し、全語彙ロジット（約 15 万語彙 × FP16 ≒ 300 KB/tok）の CPU コピーおよび追加カーネル起動を排除する。
- [ ] **Pinned 出力リングへの相乗り転送と API 連携**
  - 算出した上位 N 件の `(token_id, logprob)` とエントロピーを Pinned 出力リングへトークン ID と一緒に格納し、OpenAI 互換 API（`logprobs=true, top_logprobs=5`）および評価ベンチマーク実行時のスループット低下をほぼゼロに抑える。

---

## P2: バッチ内の動的「強制トークン注入（Forced Prefill / Tool Output 差し込み）」

- [ ] **DFA / Stop マッチャによる一意確定区間の In-WGP 検知**
  - `include/shelf/runtime/gpu_mcu/sampling/in_wgp_json_dfa.h` の DFA や Stop マッチャで、Tool Calling の構造化タグ（例: `{"name": "` などの確定プレフィックス）など次に出るトークン列が 1 通りに一意確定した区間を MCU が検知する。
- [ ] **サンプリング省略＋`verify_tokens` への一括流し込み**
  - 一意確定区間ではサンプリングをスキップし、ホストへ戻って Prefill をやり直さずに、その確定トークン列をそのまま次ラウンドの `verify_tokens`（複数トークン一括処理）へ流し込んで GPU 完結で一括消化する。
  - JSON キー名や定型構文を多く含む Tool Calling ワークロードで、実効生成速度の向上と出力一致を検証する。

---

## P3: Verify 裏ローリング KV 量子化（→RotG4）＆非同期 GDN チェックポイント退避

- [ ] **Verify 裏のオンライン・ローリング KV 量子化（BF16/FP8 → RotG4）**
  - 先頭 Sink＋直近ウィンドウ（例: 256 トークン）を BF16/FP8 で維持し、ウィンドウ外へ押し出された古いページを Verify 実行中（`pc=29..36` 間）に MCU WGP（256 threads + 128 KB LDS）が 1 ページずつ FWHT 回転＋4bit `RotG4` 変換する。
  - 変換完了後に KV ページ表のポインタと精度フラグを原子的に差し替え、長文時の品質維持と帯域削減を評価する。
- [ ] **非同期 GDN Recurrent State チェックポイント退避（Prefix Cache 向け）**
  - 指定トークン境界（256 トークン境界やツール呼び出し境界）の GDN FP32 State を、Verify / LM Head 裏で MCU WGP が `FP32 → BF16/FP8` 圧縮しながらチェックポイント領域へコピーする。
  - 退避負荷が 1 WGP に収まらない場合は、Worker を Main / Aux の 2 本の AQL キューへ分割して MCU から独立制御する拡張を設計する。

---

## P3: 非 MTP モデル向け投機制御の MCU 化（DFlash2 / 外部小型ドラフター・Draft Forest）

- [ ] **MTP 専用 FSM プランの一般化**
  - `micro_fsm_run_once.h` / `micro_fsm_in_wgp_router.h` の MTP 専用ループを一般化し、「ドラフター起動 → 候補木（Draft Forest）／マスク生成 → ターゲット Verify → 受理・状態更新」のループ制御自体を MCU に持たせる。
- [ ] **DFlash2 / 外部小型ドラフターおよび投機予算判定の GPU 移管**
  - `src/shelf/runtime/dflash2_spec_decoder.cpp` と `src/shelf/runtime/speculative_budget.cpp` が CPU 側で回しているブロック拡散ドラフト反復・木構造構築・予算判定を MCU 側へ移管し、MTP ヘッドを持たないモデル（Qwen3.8-27B 等）でも GPU 完結の 0-Host 投機ループを展開する。

---

## P3: Verify 裏での Prefix Cache 用チャンクハッシュ事前計算

- [ ] **Verify 実行裏での 64bit ローリングハッシュ事前計算**
  - KV ページが満杯になったタイミングで、Verify 実行裏の空き時間を使って MCU WGP が 64bit ローリングハッシュ（xxHash / FNV-1a 等）を算出し、ページメタデータへ書き込んでおく。
- [ ] **`prefix_cache.cpp` の Radix Tree 登録・照合との接続**
  - `src/shelf/runtime/prefix_cache.cpp` の生成完了後・チャンク確定時の CPU 側トークン列走査ハッシュ計算を、MCU 事前計算済みハッシュの参照へ切り替え、リクエスト終了時の Prefix Cache 登録および次リクエスト照合の CPU 負荷を削減する。

---

## 全タスク共通の通過ゲート

- [ ] **レジスタスピルゼロ**: `shelf_gpu_mcu_fsm_kernel` および全 MTP / BatchDecode HSACO で `private_segment_fixed_size == 0`（`spill=0`）を維持する。
- [ ] **形式検証と単体テスト**: `formal/gpu_mcu` の `shelf-mcu-cert`（Stage A / Stage B）と `tests/unit/test_gpu_mcu_*` が全件 PASS すること。
- [ ] **正当性と非劣化**: 既存 Greedy 経路でのビット一致、および `gfx1201` 実機での E2E `tok/s` 計測で既存デフォルト経路に対して性能劣化がないこと。
