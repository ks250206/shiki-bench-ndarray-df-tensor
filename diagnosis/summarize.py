"""Run from diagnosis/. Timings in ns, summary in microseconds."""
import csv
import json
from pathlib import Path
from statistics import median, quantiles

columns = ["multiply", "sum_after_mul", "inline_sum", "fused", "matmul",
           "sum_after_mm", "tensor_mm_sum_f64", "result_sum", "enum_sum", "stride_sum"]
with open("summary.csv", "w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["target", "operation", "median_us", "q1_us", "q3_us"])
    for target in ("native", "interpreter"):
        lines = Path(target + ".txt").read_text().splitlines()
        boundary = list(map(float, lines[11:]))
        if target == "native" and "gradient tape limit exceeded" in Path("native.err").read_text():
            assert boundary == [125000]
            print("native: 50 OK, 51 tape limit")
        else:
            assert boundary == [125000, 132651]
            print(target, "50 and 51 OK")
        rows = [json.loads(line) for line in lines[2:11]]
        for row in rows:
            assert len(row) == 10 and min(row) > 0
            row.extend([row[0]+row[1], row[0]+row[2], row[4]+row[5]])
        labels = columns + ["square_total", "square_inline", "mm_total"]
        for label, values in zip(labels, zip(*rows), strict=True):
            a, b, c = quantiles(values, n=4, method="inclusive")
            writer.writerow([target, label, b/1000, a/1000, c/1000])
        print(target, "median sum share", median(r[1]/r[10] for r in rows))
