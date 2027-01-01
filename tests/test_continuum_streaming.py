"""Open and periodic sampling respect deadlines and bound coordinate storage."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from qrec_verify import continuum as C, molecule as M, quantum_dot as QD, progress, resume


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("spin", [False, True])
@pytest.mark.parametrize("nuclei", [False, True])
def test_streamed_compression_preserves_map_order_and_per_chain_fractions(periodic, spin, nuclei):
    # Chunk size 11 crosses chain boundaries, including chains with a
    # different number of probes after the nearest-pair and anchor strides.
    # BLAS multiplies the last rows of a batch in another way on some processors. Coordinates and
    # a cell in powers of two make each product and sum with the cell come out the same there too.
    x = np.round(np.random.default_rng(6).normal(size=(19, 7, 15)) * 2 ** 20) / 2 ** 20
    cell = replace(C.make_cell(3, "fcc", 3, 2, 2), A=4. * (1 - np.eye(3)))
    opt = dict(centre=np.zeros(3), cell=cell if periodic else None,
               anchors=np.eye(3) if nuclei else None, n_up=3 if spin else None, seed=23)
    def check(chunk):
        visited = []
        def density(y):
            assert len(y) <= chunk
            if not np.shares_memory(y, x):
                storage = y
                while isinstance(storage.base, np.ndarray):
                    storage = storage.base
                assert storage.nbytes <= chunk * x.shape[-1] * x.itemsize
            visited.append(y.copy())
            return -6 * np.sum(y * y, axis=1)
        gate = C.compression_gate(density, x, 5, 3, chunk=chunk, **opt)
        return gate, np.concatenate(visited)
    reference, rows = check(len(x) * x.shape[1])
    gate, streamed = check(11)
    assert not gate["pass"] and "on one sample" in gate["detail"]
    assert gate == reference
    np.testing.assert_array_equal(streamed, rows)


class Model:
    def apply(self, variables, x):
        return -0.25 * (x * x).sum(axis=1)


@pytest.mark.parametrize("kind", ["hydrogen", "dot"])
@pytest.mark.parametrize("second", [False, True])
def test_open_space_timeout_in_first_burn_chunk(kind, second, monkeypatch):
    inst, score = ((M.small_instance("h2:1.4"), M.evaluate) if kind == "hydrogen" else
                   (QD.small_instance(1, 1, 0.5), QD.evaluate))
    def forbidden(*a, **kw):
        pytest.fail("a burn timeout must skip production and closing checks")
    monkeypatch.setattr(C, "_energy_batches", forbidden)
    monkeypatch.setattr(C, "compression_gate", forbidden)
    ticks = iter([0., 2., 3.])
    monkeypatch.setattr(M, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    card = score(inst, Model(), {}, seed=8, n_chains=4, n_burn=500, max_hours=1/3600, second=second)
    assert (card["stop"], card["failed_stage"], card["n_burn"], card["n_samples"]) == ("time", "burn", 100, 0)
    assert card["incomplete"] and not card["qualified"] and card["energy_per_site"] is None
    assert card["partial_energy_rows"] == 0 and card["status"] == "fail"


@pytest.mark.parametrize("periodic", [False, True])
def test_timeout_in_last_bookkeeping_cannot_be_a_budget_success(periodic, monkeypatch, tmp_path):
    clock = [0.]
    monkeypatch.setattr(C if periodic else M, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    args = dict(seed=5, n_chains=4, n_burn=50, thin=1, block=4, min_samples=16, max_seconds=1, method="revrev")
    if periodic:
        # Cross the cap while committing the forced save after the last complete block.
        keeper = resume.Checkpoint(tmp_path / "card", {})
        save = keeper.save
        def slow(vs, scalars, *rest):
            save(vs, scalars, *rest)
            if scalars["b"]:
                clock[0] = 2.
        monkeypatch.setattr(keeper, "save", slow)
        ser = C.collect(Model(), {}, C.make_cell(2, "square", 1, 1, 2), checkpoint=keeper, **args)
    else:
        monkeypatch.setattr(progress, "report", lambda *a: clock.__setitem__(0, 2.))
        ser = M.collect(Model(), {}, M.molecule_of(M.small_instance("h1")), **args)
    assert ser["incomplete"] and ser["stop"] == "time" and ser["failed_stage"] == "block"
    assert ser["n_samples"] == 16 and ser["wall_s"] == 2. and "e_loc" not in ser


def test_hydrogen_keeps_only_selected_coordinates_and_replays_recorded_kinetic_energy(monkeypatch):
    # A short last subset of the quarter-block slices, with many blocks to release.
    import weakref
    blocks, coordinates = [], []
    def record(xs, *args):
        assert not any(ref() is not None for ref in blocks)
        blocks.append(weakref.ref(xs.base))
        coordinates.append(xs.reshape(4, 7, -1).copy())
        kinetic = xs[:, 0].copy()
        return (kinetic, kinetic, kinetic), None, len(xs)
    monkeypatch.setattr(C, "_energy_batches", record)
    ser = M.collect(Model(), {}, M.molecule_of(M.small_instance("h1")), seed=4, n_chains=4,
                    n_burn=50, block=7, thin=1, min_samples=300, max_seconds=300, method="revrev")
    assert not any(ref() is not None for ref in blocks)
    ref = C._spread(coordinates)
    np.testing.assert_array_equal(ser["compression_samples"], ref)
    np.testing.assert_array_equal(ser["compression_t_lap"][:, :, 0], ref[:, :, 0])
