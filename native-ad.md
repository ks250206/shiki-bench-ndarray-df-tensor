# native 自動微分のコストと改修案

対象は [Shiki v0.14.1](https://github.com/ks250206/shiki-lang/tree/c90b9dfd02d8335489911a15bf6c119b1c81bf7d) の CPU 実装。損失は `p.matmul(p).sum()` または `(p*p).sum()`。全要素が微分対象の F32 正方行列を使い、入力を両辺で共有している。

## 1. 勾配追跡を有効にすると何が変わるか

1. [collections.c の分岐](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-rt/c/collections.c#L1203-L1248) で、通常の行列積は dense_matmul に進む。テープがある場合は手前で ad_tensor に入る。[sum も同じ分岐](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-rt/c/collections.c#L1148-L1165) があり、dense_sum の代わりに ad_reduce を呼ぶ。
2. [ad_tensor](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-rt/c/collections.c#L1053-L1118) は追跡中の出力要素を Slot に保持する。内積の各項で左右を logical_field から取得し、乗算と加算の 2 回 ad_math を呼ぶ。最初の 0 + product も含む。二乗は要素ごとに 1 回。出力で ad_round_lane が型に応じた丸めを行う。
3. [ad_math と ad_reduce](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-rt/c/collections.c#L1011-L1049) はスカラー計算後に ad_record を呼ぶ。sum も入力要素ごとに加算を記録する。[ad_record](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-rt/c/collections.c#L464-L499) は両親とも定数なら省略するが、今回は全項が追跡対象。[局所微分](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-rt/c/collections.c#L287-L301) を求め、有限性と上限を検査し、親 ID と傾きを保存する。[容量拡張](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-rt/c/collections.c#L248-L260) は幾何級数的で、毎回の再確保ではない。
4. [ad_reverse](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-rt/c/collections.c#L542-L575) が逆順に各ノードを読み、到達可能性を確認して親へ勾配を加算する。順方向の密行列カーネルが使えず、逆方向でも大量のスカラー記録をたどる。[data()](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-rt/c/collections.c#L1130-L1134) 自体は retain と種別の変更なので、毎回全勾配をコピーするという説明は当てはまらない。

## 2. 速度差と失敗境界

[初回測定](baseline/results.csv) の 32×32 では native の行列積＋総和が 11.46 µs、勾配込みが 6,168 µs。二乗和は 2.10 µs と 391 µs。どちらも勾配の取り出しまでを含む比較で、差分は逆伝播単独の時間ではない。プロファイラで個別関数の時間配分を測った値でもない。

各辺 n のとき二乗和の入力以外の記録は 2n²、行列積の総和では 2n³+n²。矩形の (m,k)×(k,n) では mn(2k+1)。一次微分の [AdNode](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-rt/c/collections.c#L7-L18) はこの ABI で親の情報 8 B と double 3 個の計 32 B と見積もれる。

| n | 二乗和 | 行列積＋総和の必要記録 | 必要なノード領域の概算 | native 行列積の微分 |
|---:|---:|---:|---:|---|
|32|2,048|66,560|2.03 MiB|成功|
|50|5,000|252,500|7.71 MiB|成功|
|51|5,202|267,903|8.18 MiB|上限超過|
|128|32,768|4,210,688|128.5 MiB|上限超過|

領域は上限を外した仮定での必要量。入力、余剰容量、Slot などを除き、実測 RSS とは異なる。上限は 262,144 記録。51 では行列積だけで 265,302 に達する。[境界試験](diagnosis/probe.shiki) で全要素 1 の入力を使い、50 では損失 125,000 と先頭勾配 100 を確認し、51 では [SHK-R011](diagnosis/native.err) を再現した。interpreter は両方成功した。これは当該式の境界で、一般的な Tensor のサイズ制限ではない。

## 3. interpreter が有利な理由

[product](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-interpreter/src/autodiff.rs#L493-L529) は左右の値と親 ID、寸法をまとめて Op::Product に保存する。行列積が消費する出力枠は mn、保存する入力要素は mk+kn で、両者に別々の上限がある。[pullback](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-interpreter/src/autodiff.rs#L856-L895) は出力勾配 G から dA = G Bᵀ と dB = Aᵀ G を計算して親へ足す。積の算術量は引き続き O(mkn) だが、記録と逆走のためのメモリを O(mn+mk+kn) に抑えられる。32×32 で interpreter の勾配込みは 35.53 µs。PyTorch との差には呼び出しとグラフ構築も含まれる。

## 4. 実装を分ける順序

1. **先に計測と回帰テストを追加する。** テープごとに入力数、演算記録数、保存要素数、再確保回数、ピーク容量を診断用に出力する。時間測定はカウンタを無効にした別走行で行う。50/51 と 128 の失敗を変更前の対照とする。上限だけ広げても立方増加は残る。
2. **一次微分の行列積をまとめて記録する。** collections.c の ad_tensor 入口で、非ネスト・一次・対応 dtype の場合だけ分岐する。出力 ID の連続範囲、形状、追跡する側の親 ID、逆伝播に必要な相手の値を保存する。Slot をそのまま dense_matmul に渡さず、数値を連続領域に取り出す。既存の dense_matmul を順伝播に再利用し、出力ごとに親へ戻れる ID を付ける。保存値はフレーム終了まで所有し、正常・異常終了の両方で解放する。
3. **スカラーとの混在を扱う。** 出力 ID 範囲を終端順に管理し、ad_reverse が範囲の末尾で一括処理して先頭の直前まで進む。G の到達不能要素は数値 0 と別のマスクで保持する。片側定数なら不要な積を省く。A と B が同一入力でも両寄与を加算する。現行の加算順を守る参照実装から始める。行列単位の加算で丸めが変わる場合は互換条件を確認し、必要なら従来順で直接加算する。特に F32 出力の丸めと内部の F64 勾配を区別する。
4. **sum と要素積も専用化する。** sum は入力 ID 列に上流勾配を配る。要素積は相手の値を掛けて各親に加算する。二乗和の記録と分岐を減らす。二階微分、HVP、ネスト、未対応のビューは当初スカラー経路を維持する。外側の微分中に内側を開始するケースも含め、再生データが必要な場合に新経路を混ぜない。
5. **受け入れ条件。** 51/128 が完走し、積の保存量が上式に従うこと。非対称行列、矩形、片側定数、共有入力、転置、未使用出力、到達するゼロ勾配、非有限値、特異な微分をテストする。全成分を解析解と比較する。今回の式なら ∂L/∂pᵢⱼ は p の第 j 行の和と第 i 列の和の合計。既存の二階微分テストも通す。最初の性能目標は同一環境の 32×32 勾配込みで従来の 1/10 以下。これは改修後の目標値である。
