import csv
import math
import os
import platform
import statistics
import time
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
import torch
from generate import samples, sizes

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
print(platform.python_version(), np.__version__, pd.__version__, torch.__version__)


def python_cases(d, rows):
    x = (np.arange(d*d, dtype=np.float64) % 7 / 8).reshape(d, d)
    p = torch.tensor(x, dtype=torch.float32)
    q = p.detach().requires_grad_()
    df = pd.DataFrame(dict(key=np.arange(rows) % 100, v=np.arange(rows, dtype=float) % 17))

    def grad(mm):
        loss = (q @ q if mm else q * q).sum()
        g, = torch.autograd.grad(loss, q)
        return loss.item() + g[0, 2].item()

    return {
        "nd_square": lambda: (x*x).sum().item(),
        "nd_mm": lambda: (x@x).sum().item(),
        "group_mean": lambda: df.groupby("key", sort=False)["v"].mean().iat[7],
        "tensor_square": lambda: (p*p).sum().item(),
        "tensor_mm": lambda: (p@p).sum().item(),
        "grad_square": lambda: grad(False),
        "grad_mm": lambda: grad(True),
    }


def measure(fn, batch):
    total = 0.
    start = time.perf_counter_ns()
    for _ in range(batch):
        total += fn()
    return (time.perf_counter_ns()-start)/batch/1000, total/batch


def read_shiki(target):
    lines = iter(Path(target+".txt").read_text().splitlines())
    results = {}
    for header in lines:
        name, d, batch = header.split()
        n = int(batch)
        if target == "native" and name == "grad_mm" and d == "128" and "gradient tape limit exceeded" in Path("native.err").read_text():
            continue
        runs = [(int(next(lines))/n/1000, float(next(lines))/n) for _ in range(samples+2)]
        results[name, int(d)] = n, runs
    return results


def main():
    data = {t: read_shiki(t) for t in ("native", "interpreter")}
    with open("samples.csv", "w") as raw, open("results.csv", "w") as out:
        detail = csv.writer(raw)
        detail.writerow(["case","size","target","sample","batch","us","check"])
        summary = csv.writer(out)
        summary.writerow(["case","size","python_us","native_us","interpreter_us","native_over_python","interpreter_over_python"])
        for d in sizes:
            rows = 10000 if d == 32 else 100000
            for name, fn in python_cases(d,rows).items():
                size = rows if name == "group_mean" else d
                ref = fn()
                batch = max(3, min(5000, int(5000/measure(fn,5)[0])))
                runs = {"python": (batch, [measure(fn,batch) for _ in range(samples+2)])}
                runs.update({t: values[name,d] for t,values in data.items() if (name,d) in values})
                medians = dict(native=float("nan"))
                for target,(n,values) in runs.items():
                    for i,(us,check) in enumerate(values):
                        if not math.isclose(check, ref, rel_tol=2e-6, abs_tol=1e-7):
                            raise ValueError((name,d,target,check,ref))
                        detail.writerow([name,size,target,i-2,n,us,check])
                    medians[target] = statistics.median(us for us,_ in values[2:])
                py, native, interp = (medians[t] for t in ("python","native","interpreter"))
                summary.writerow([name,size,*[round(x,4) for x in (py,native,interp,native/py,interp/py)]])


if __name__ == "__main__":
    main()
