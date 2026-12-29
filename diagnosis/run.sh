#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
cpu=${CPU:-$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
shiki --version
shiki build probe.shiki --target native --release --explain -o "$tmp/probe"
if ! taskset -c "$cpu" "$tmp/probe" >native.txt 2>native.err; then
    cat native.err >&2
    grep -q 'gradient tape limit exceeded' native.err
fi
taskset -c "$cpu" shiki run probe.shiki --target interpreter >interpreter.txt
python3 summarize.py
