# Inkling-2-Mini テキスト実行

`model_weights_factory` は `inkling2_loop` を検出し、`HostCheckpoint` が照合したテキストテンソルだけを GPU arena に転送する。Vision と MTP は読み込まない。expert の量子化方式は `hf_quant_config.json` のテンソル別指定で選択する。

`LoadedModel::create_inkling2_executor` は、単一 GPU 上の単一シーケンス用 executor を作る。executor は重みのハンドルを保持し、重みと推論状態の arena と HIP ストリームは呼び出し元が executor より長く保持する。`forward` は入力トークン列を既存シーケンスに追加し、同期して unpadded 語彙の FP32 logits を返す。既定では全行、`Output::Last` では最終行のみを返す。`reset()` は読み取り位置を先頭に戻し、次の入力で状態を上書きする。GPU 実行に失敗した executor では状態を再利用しない。

Prelude 6 層、Core 12 層を 3 パス、Coda 6 層の順で実行する。Core の第 2・第 3 パスは Prelude の状態を復元し、直前パスの Core 2 ブロックを 4 ストリームのメッセージに使う。重みは物理層で共有し、KV と K/V・attention・MLP の short conv 状態は論理 48 ビジットごとに独立する。SWA は固定長の BF16 KV リングを使い、Full は設定された長さまで BF16 KV を保持する。

Prefill は最大 2,048 トークンをチャンクとし、各論理層をチャンク全体に適用する。作業域は arena に先行確保し、収まらない場合はチャンク上限を下げる。short conv はチャンク内の入力から過去行を参照し、チャンク境界の履歴だけをリングに残す。Attention は既存 KV と新しいチャンクの KV を分けて読み、各行の因果範囲を保つ。SWA のリングは Attention がチャンクを読み終えてから更新する。単一トークンと小バッチは KV を分割して Attention を並列化する。対応する大バッチでは BF16 WMMA でクエリ行をタイル化し、GQA の 3 ヘッドで KV タイルを共有する。部分結果は外部メモリへ書かない。

位置情報は学習済み相対バイアスと Full 層の log-scaling であり、テキスト本体に RoPE / YaRN は適用しない。MoE は `sigmoid(logit) + bias` で選択し、同点では小さい expert ID を優先する。選択した expert の重みだけを GPU で BF16 値へ展開し、BF16 入力との内積を FP32 で集計する。expert 入力の量子化は行わない。AttnRes の混合とコントローラーのゲートは FP32 で計算し、正規化した出力を BF16 で格納する。

NVFP4 と MXFP8 は配布時の格納形式のまま使う。多行の BF16 射影は WMMA GEMM を使い、大バッチでは LDS を介して入力と重みを再利用する。MoE は選択結果を expert ごとにまとめ、対応する大バッチでは 64 または 128 行の WMMA タイルを使う。gate/up の出力に SwiGLU と経路係数を適用し、down の出力を BF16 で経路スロットに書く。経路スロットは top-k 順に FP32 で加算する。単一行の主な BF16 射影は ExactRows、expert は wave32 GEMV を使う。BF16 に丸める箇所は保つが、計算順序が経路ごとに異なるため、チャンク分割や異なるカーネル間のビット一致は保証しない。

共有バッチスケジューラ、prefix cache、並列分割、投機デコードはこの経路の対象外。単発の呼び出し方は [shelf-compute](../user/compute.md#inkling-2-mini-テキスト実行実験的) を参照。
