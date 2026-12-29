#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
core=${CPU:-$(python -c 'import os; print(min(os.sched_getaffinity(0)))')}
shiki --version
python generate.py
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
shiki build native.shiki --target native --release --explain -o "$tmp/bench"
taskset -c "$core" shiki run interpreter.shiki --target interpreter > interpreter.txt
if ! taskset -c "$core" "$tmp/bench" >native.txt 2>native.err; then
    cat native.err >&2
    grep -q 'gradient tape limit exceeded' native.err
    tail -1 native.txt | grep -q '^grad_mm 128 '
fi
taskset -c "$core" python compare.py
cat results.csv
