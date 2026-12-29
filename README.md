# Shiki v0.14.1 の数値計算ベンチマーク

NumPy、pandas、PyTorch と Shiki の CPU 性能を比較し、ndarray と native 自動微分の遅さをソースと追加実験から調べた。対象は [v0.14.1 の公式配布版](https://github.com/ks250206/shiki-lang/releases/tag/v0.14.1)。本体への変更は含まない。

| 調査 | 主な結果 | 資料 |
|---|---|---|
| Python 比較 | 1 万行のグループ平均は pandas と同程度。32×32 の Tensor 二乗和では Shiki が優位。128×128 では PyTorch が優位 | [全14ケース](baseline/README.md) · [中央値](baseline/results.csv) · [生データ](baseline/samples.csv) |
| ndarray | native の 128×128 二乗和は総和処理が約 94%。有限性検査付きの専用ループで全体が 3.12 ms から 0.24 ms に短縮 | [ソース分析と改修手順](ndarray.md) · [追加計測](diagnosis/summary.csv) |
| native 自動微分 | 行列積の総和が 2n³+n² 件の記録を要求。50×50 で成功、51×51 で上限超過 | [原因と実装案](native-ad.md) · [境界試験](diagnosis/probe.shiki) |

## 再現方法

Linux x86_64 で公式版 shiki、C コンパイラ、taskset、Python 3.12 を用意する。追加調査は Python 標準ライブラリのみ。初回比較には [依存パッケージ](baseline/README.md) も必要。各コマンドは対応する測定ファイルを上書きする。レポート本文の表は初回掲載時のスナップショット。

```bash
bash diagnosis/run.sh
bash baseline/run.sh
```

CPU 番号は環境変数 CPU で指定できる。掲載値は CPU=2。起動、ビルド、入力準備を除外。共有仮想環境のため小さな差は慎重に解釈する。両スクリプトで v0.14.1 の native は最後の行列積の微分で既知のエラーを出す。想定した位置とエラーを検査して集計する。

追加試験の [native](diagnosis/native.txt) と [interpreter](diagnosis/interpreter.txt) の先頭 11 行は各区間の ns。列は [集計コード](diagnosis/summarize.py) の columns 順。先頭 2 行を除き、各回の区間を足した結果も集計した。残りの行は 50、51 の順で成功時の損失値。テストは二乗和、行列積の総和、勾配の先頭要素も検査する。
