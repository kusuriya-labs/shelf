# Inkling-2-Mini テキスト実行

`model_weights_factory` は `inkling2_loop` を検出し、`HostCheckpoint` が照合したテキストテンソルだけを GPU arena に転送する。Vision と MTP は読み込まない。expert の量子化方式は `hf_quant_config.json` のテンソル別指定で選択する。

`LoadedModel::create_inkling2_executor` は、単一 GPU 上の単一シーケンス用 executor を作る。executor は重みのハンドルを保持し、重みと推論状態の arena と HIP ストリームは呼び出し元が executor より長く保持する。`forward` は入力トークン列を既存シーケンスに追加し、同期して unpadded 語彙の FP32 logits を返す。既定では全行、`Output::Last` では最終行のみを返す。`reset()` は読み取り位置を先頭に戻し、次の入力で状態を上書きする。GPU 実行に失敗した executor では状態を再利用しない。

Prelude 6 層、Core 12 層を 3 パス、Coda 6 層の順で実行する。Core の第 2・第 3 パスは Prelude の状態を復元し、直前パスの Core 2 ブロックを 4 ストリームのメッセージに使う。重みは物理層で共有し、KV と K/V・attention・MLP の short conv 状態は論理 48 ビジットごとに独立する。SWA は固定長の BF16 KV リングを使い、Full は設定された長さまで BF16 KV を保持する。

位置情報は学習済み相対バイアスと Full 層の log-scaling であり、テキスト本体に RoPE / YaRN は適用しない。MoE は `sigmoid(logit) + bias` で選択し、同点では小さい expert ID を優先する。選択した expert の重みだけを GPU で BF16 値へ展開し、BF16 入力との内積を FP32 で集計する。expert 入力の量子化は行わない。AttnRes の混合とコントローラーのゲートは FP32 で計算し、正規化した出力を BF16 で格納する。

NVFP4 と MXFP8 は配布時の格納形式のまま使う。高速経路は E4M3 の展開に `gfx1201` の命令を使い、E2M1 の値と E8M0 のスケールをビット演算で復元する。BF16 に丸める箇所と内積の加算順は比較用経路と同じに保つ。

共有バッチスケジューラ、prefix cache、並列分割、投機デコードはこの経路の対象外。単発の呼び出し方は [shelf-compute](../user/compute.md#inkling-2-mini-テキスト実行実験的) を参照。
