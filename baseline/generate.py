from pathlib import Path

sizes = (32, 128)
samples = 9
cases = {
    "nd_square": "np.values(np.sum(np.multiply(x, x)?, None)?)[0]",
    "nd_mm": "np.values(np.sum(np.matmul(x, x)?, None)?)[0]",
    "group_mean": 'data.group_mean(df, "key", "v")?.float_values("v")?[7]',
    "tensor_square": "(p * p).sum()",
    "tensor_mm": "p.matmul(p).sum()",
    "grad_square": "pair.0 + pair.1.data()[2]",
    "grad_mm": "pair.0 + pair.1.data()[2]",
}


def source(native):
    code = 'import std.numpy as np\nimport std.data as data\n'
    body = ''
    for d in sizes:
        rows = 10000 if d == 32 else 100000
        typ = f"Tensor[F32, {d}, {d}]"
        code += f"""
fn square{d}(p: {typ}) -> F64 {{ (p * p).sum() }}
fn mm{d}(p: {typ}) -> F64 {{ p.matmul(p).sum() }}
"""
        body += f"""
  for _ in 0..<1 {{
    let a = Array.from_fn({d*d}, fn(i: Int) {{ (i % 7).to_f64() / 8.0 }})
    let x = np.array(a, [{d}, {d}])?
    let p = {typ}(a)
    let df = data.frame([
      data.Ints(data.series("key", Array.from_fn({rows}, fn(i: Int) {{ i % 100 }}))),
      data.Floats(data.series("v", Array.from_fn({rows}, fn(i: Int) {{ (i % 17).to_f64() }})))
    ])?
"""
        for name, expr in cases.items():
            batch = (20 if d == 32 else 3) if native else (3 if d == 32 else 1)
            if name == "nd_mm" and d == 128:
                batch = 1
            before = ""
            if name.startswith("grad_"):
                before = f"let pair = p.value_and_grad({name[5:]}{d})?"
            body += f"""
    println("{name} {d} {batch}")
    for _ in 0..<{samples + 2} {{
      let mut check = 0.0
      let start = await Clock.monotonic_nanos()?
      for _ in 0..<{batch} {{
        {before}
        check += {expr}
      }}
      let elapsed = await Clock.monotonic_nanos()? - start
      println(elapsed)
      println(check)
    }}
"""
        body += "  }\n"
    return code + """
async fn main() -> Result[Unit, String] effects { Console, Async, Clock } {
""" + body + "  Ok(())\n}\n"


if __name__ == "__main__":
    for target in ("native", "interpreter"):
        Path(target + ".shiki").write_text(source(target == "native"))
