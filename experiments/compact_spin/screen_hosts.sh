#!/usr/bin/env bash
# Run from the verifier root with TRANSFER set as in README.md.
set -eu
: "${TRANSFER:?set TRANSFER to the frozen transfer directory}"
V=$PWD
out=$1
mkdir "$out"
out=$(cd "$out" && pwd)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE
cd "$TRANSFER/full"
for n in 64 96; do
    case $n in
        64) cell=pyrochlore-2x2x4_64; seed=3012064; modes="dense compact" ;;
        96) cell=shuriken_96; seed=3012096; modes="compact dense" ;;
    esac
    for mode in $modes; do
        arg=()
        if [ "$mode" = compact ]; then arg=(--spin-compact); fi
        base="$out/$n-$mode"
        status=0
        python "$V/op_verify.py" score --instance-file "../instances/Heisenberg/${cell}_P.json" \
          --state c:host.so --params "$n/state.dat" --host-chunk 8192 --chunk-size 512 \
          --seed "$seed" --second --spin-chains 16 --spin-burn 64 --min-samples 512 \
          --abort-report "$base.diagnostics.json" --out "$base.json" "${arg[@]}" > "$base.log" 2>&1 || status=$?
        tail -n 3 "$base.log"
        if [[ $status != 0 && $status != 3 ]]; then exit "$status"; fi
    done
done
