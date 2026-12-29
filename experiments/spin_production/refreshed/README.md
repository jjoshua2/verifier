# Additional physical moves on square 196

The [first diagnostic](../FULL_WIDTH.md) failed the short-history log-amplitude
R-hat threshold even though the energy mixed well. Nearest-neighbor
correlations, diagonal correlations and Néel order also showed longer memory.
The first 256-chain run remains available with its original inputs and warnings.

## Protocol and decision

The [second protocol](../README.md) runs four additional corrected guide
paths, each followed by a direct exchange, at β = 1 in every chain. It keeps
the PT step and the 196 full physical exchange attempts. The additional paths
increase the first production amplitude budget by 3.9%. They are fixed before
sampling and keep the existing target, checks, warm-up and energy estimators.

The [predeclared test](https://github.com/jjoshua2/open-problems/blob/52d956c25d11443bd165353f546f02b631d87081/claims/X-spin-634-physical-refresh.md)
uses precisely the same 256 starting configurations and translated hot
ladders, fresh seed 9634022, 16 temperatures and two blocks of 16 draws.
No scoring warm-up. Require no failed diagnostic gate, energy and log-amplitude
split R-hat at most 1.05, no frozen chain, probability and energy checks
within 1e−8, energy agreement within three combined SE of the separate
hold-81233 archive and improved log-amplitude ESS per second. Preserve all
warnings. This screen does not establish the precision of a full pair.

## Reproduce

Follow the [square build](../README.md#reproduce), use the same environment
and start from an empty directory. V is the absolute path of the revised
verifier checkout. ENTRY is the frozen transfer/entry directory.

```sh
D="$V/experiments/spin_production"
A="$ENTRY/../../acceptance/out"
export PYTHONPATH="$V" OMP_NUM_THREADS=8
python "$D/mixing.py" "$ENTRY" "$A/hold-57013.npz" full --seed 9634022 --hot "$D/hot.npz"
for i in 0 1; do
  python "$D/diagnose.py" "$ENTRY" full.npz "control$i.npz" --block "$i"
done
OMP_NUM_THREADS=1 python "$D/logabs.py" "$ENTRY" "$A/hold-81233.npz" held-log.npz
python "$D/diagnose.py" "$ENTRY" full.npz diagnostics.json \
  --controls control0.npz control1.npz --heldout "$A/hold-81233.npz" --held-log held-log.npz
python "$D/netket_check.py" "$ENTRY" full.npz control0.npz control1.npz > netket.json
OMP_NUM_THREADS=1 python "$D/signed.py" > signed.json
```

The controls run outside the scorer. The diagnostics reuse the first
protocol's [comparisons and group uncertainty calculation](../FULL_WIDTH.md#frozen-setup).
The event timer named `guide` measures the ladder step. The block timer
includes all physical refreshes and exchanges. Sampling timings exclude
the offline energy checks. Use the total time of both blocks for ESS/s.
