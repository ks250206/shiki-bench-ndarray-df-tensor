# ndarray の時間はどこで使われるか

[前回の比較](baseline/README.md) で「二乗和」と呼んだ式は `np.values(np.sum(np.multiply(x,x)?, None)?)[0]`。行列積にも同じ全要素の総和が含まれる。NumPy に対する 390 倍、63 倍という比率を multiply や matmul 単独の性能差として扱うと、優先順位を誤る。

## 1. 時間を分離する

[追加コード](diagnosis/probe.shiki) で 128×128 の同一入力を使い、演算の間に単調時計を入れた。型は Tensor 比較も含め F64。初回と同じ Linux 環境で CPU 2 に固定し、11 回中先頭 2 回を除いた。値は µs の中央値。総時間は各回で足してから中央値をとった。[四分位範囲](diagnosis/summary.csv) も参照。初回とは別の走行なので絶対値には差がある。

| 処理 | native | interpreter |
|---|---:|---:|
| multiply | 183 | 750 |
| 直後の sum とスカラー取得 | 2,934 | 71,515 |
| 二乗和全体 | 3,117 | 72,664 |
| 同じ multiply と専用の総和 | 240 | 1,925 |
| 二乗から加算まで単一ループ | 55 | 1,123 |
| matmul | 5,449 | 129,867 |
| 直後の sum とスカラー取得 | 3,562 | 45,615 |
| 行列積と総和の全体 | 9,347 | 171,529 |
| Tensor F64 の行列積と総和 | 363 | 539 |

各回の二乗和に占める sum の比率の中央値は native 94.1%、interpreter 98.7%。専用の総和を使うと二乗和全体の中央値はそれぞれ約 1/13、1/38 になった。専用ループは既存の Array を受け取る試作で、標準ライブラリへの組み込み後の速度は未測定。行列積では積自体も重い。同じ F64 の Tensor で総和まで取ると native で約 1/26 の時間だった。これは異なる API を使った比較であり、数値チェックの仕様や変換費用も異なる。

## 2. ソースと対照実験

### 連続配置でも汎用の reduce を通る

- [NDArray と layout](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-syntax/std/numpy.shiki#L7-L53) は Array[F64] と shape、strides、offset、size を持つ。[values](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-syntax/std/numpy.shiki#L93-L110) は今回のように連続かつ全域なら storage を返す。非連続ビューでの添字復元や配列の実体化は今回の主因として扱えない。
- [multiply](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-syntax/std/numpy.shiki#L280-L300) は同形かつ連続なら offset を足すだけで読み、積を push する。broadcast_to は通らない。中間配列は残るが、push ごとに全体コピーが起きると示す証拠はない。
- [sum → reduce](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-syntax/std/numpy.shiki#L428-L472) は軸なしでも Sum、Mean、Largest、Smallest、Argmax 共通。今回の出力は 1 個で、base の除算・剰余は外側で 1 回。内側では 16,384 回、動的な位置計算、[checked](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-syntax/std/numpy.shiki#L302-L304) の Result 処理、演算種別の判定を記述している。Sum では Mean 側の除算を実行しない。ソース上の操作が最適化後も全部残るとは限らない。

### 同じ積配列の総和だけを変えた結果

| 対照 | native µs | interpreter µs |
|---|---:|---:|
| 標準 sum | 2,934 | 71,515 |
| inline_sum で有限性をその場で確認 | 57 | 776 |
| result_sum で checked と ? を使用 | 66 | 43,136 |
| enum_sum でさらに Sum 判定を追加 | 56 | 60,880 |
| stride_sum で動的な base と stride を使用 | 101 | 32,043 |

全て入力各項と最終和の有限性を検査する。interpreter は要素ごとに関数と Result を使う形で大きく悪化した。native では単独の変更で汎用 reduce の遅さを再現できなかった。単一の enum 比較や有限性検査に全コストを帰す根拠はない。専用化で回避できる差は大きいが、関数の複雑さ、最適化の適用条件、ランタイム呼び出しのどれが何割を占めるかは未確定。各試作は同じ順に実行し、データがキャッシュに残る影響もある。

### 行列積はアクセス順が異なる

[std.numpy.matmul](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-syntax/std/numpy.shiki#L385-L424) は i,j,k の三重ループ。128² の各出力で k を 128 回進める。左は 1 要素、右は 128 要素おきに読む。F64 の連続データなら右の間隔は 1,024 B 相当。ストライド計算を伴う積和を 2,097,152 回実行する。一方、[dense_matmul](https://github.com/ks250206/shiki-lang/blob/v0.14.1/crates/shiki-rt/c/dense.c#L333-L362) は複数列をまとめて dense_panel に渡す。隣接列で左の値を再利用できる。キャッシュミスの寄与率は計測していない。

## 3. 改修順と合格条件

1. **std.numpy.sum で axis=None かつ連続の場合を分ける。** offset から size 個を添字順に読む。checked の代わりにループ内で直接 is_finite を確認し、最終和も検査する。空入力の 0.0、出力の shape=[]、既存のエラー文字列と加算順を維持する。非連続や軸指定は既存経路に残す。公開 API の二乗和で同一マシンの旧版比 5 倍以上を最初の目標にする。
2. **native の原因をさらに絞る。** reduce の本体をコピーした検証用関数から、出力ループ、複数演算の分岐、Result、動的 stride を一つずつ除く。最適化後の逆アセンブルで内側ループの呼び出し、境界検査、参照管理を照合する。SHIKI_NATIVE_COUNTS は別走行で反復数を変え、プロセス全体のカウント差を取る。実行順を入れ替え、同じ傾向が残るかも確認する。
3. **行列積を既存の密行列処理へ接続する。** まず連続な 2 次元 F64、offset=0、空でない入力に限定する。標準ライブラリ内部の専用関数を設け、native で dense_matmul を扱えるアダプターに接続する。配列の格納形式を確認し、必要な変換と出力の有限性検査を計測に含める。interpreter にも密行列用の経路を設ける。ベクトル、負ストライド、ゼロ次元長、未対応形状は当初の経路を保持する。積と総和を別々に記録し、積単体で 3 倍を目標にする。
4. **中間配列の削減はその後。** 専用総和を入れた後は multiply の相対コストが上がる。連続配列の一括確保や二乗和専用処理を比較する。融合には同一入力、途中結果に他の利用先がないこと、丸め、非有限値、加算順の互換性を条件とする。
5. **テスト。** 0 要素、スカラー、長さ 1 の軸、途中 offset、転置、逆順、ブロードキャスト、NaN、±Inf、有限入力からのオーバーフロー、桁落ち、矩形積を旧版と照合する。性能測定は 32、128、512 で行い、実行方式、データ型、入力生成と変換の扱いを記録する。512 は今後の測定候補。
