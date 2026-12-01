#!/bin/bash
# usage: quality.sh <bench binary> <model dir> <out dir> <suffix> [arena GiB]
# 6 文書 x (ctx + 256 位置) の dump を作る。SHELF_INKLING2_EXPERTS=fast。
set -euo pipefail
bench=$1; model=$2; out=$3; suffix=$4; arena=${5:-16}
ids=${IDS_DIR:-/home/homelab1/coding-local/shelf-swarm/.worktrees/exp-issue47-inkling2-opt/build/r3}
export LD_LIBRARY_PATH=/tmp/shelf-libcxx23/root/usr/lib/llvm-23/lib:/opt/rocm/core-10.2/lib
export SHELF_INKLING2_EXPERTS=fast
mkdir -p "$out"
for name in design perf compute server spec cache; do
    ctx=512
    if [[ $name == perf || $name == server || $name == cache ]]; then ctx=1024; fi
    "$bench" quality --model-dir "$model" --arena-gib "$arena" --tokens-file "$ids/$name.ids" \
        --context "$ctx" --positions 256 --dump "$out/$name.$suffix" > "$out/$name.$suffix.log"
done
