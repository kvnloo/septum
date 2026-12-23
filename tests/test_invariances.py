from __future__ import annotations

import numpy as np
import pytest
import septum
from conftest import canonicalize, make_two_type_fixture


def test_exact_symmetries_and_thread_determinism():
    x, y, g, pr, _, G = make_two_type_fixture(seed=11, n_cells=8, tx_per_cell=90)
    rng = np.random.default_rng(12)

    r1 = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=1)
    r4 = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=4)
    assert np.array_equal(r1.cell_id, r4.cell_id)
    assert np.allclose(r1.posterior, r4.posterior, atol=1e-15)
    base = canonicalize(r1.cell_id)
    assert r1.assigned_fraction > 0.7

    # Translation
    rt = septum.segment(x + 1.23e5, y - 4.56e4, g, prior_cell_id=pr, backend="cpu")
    assert np.array_equal(base, canonicalize(rt.cell_id))

    # Scale 100x and 0.01x
    for sf in (100.0, 0.01):
        rs = septum.segment(x * sf, y * sf, g, prior_cell_id=pr, backend="cpu")
        assert np.array_equal(base, canonicalize(rs.cell_id))

    # 37 deg rotation
    ang = np.deg2rad(37.0)
    rx = x * np.cos(ang) - y * np.sin(ang)
    ry = x * np.sin(ang) + y * np.cos(ang)
    rr = septum.segment(rx, ry, g, prior_cell_id=pr, backend="cpu")
    assert np.array_equal(base, canonicalize(rr.cell_id))

    # Row permutation
    perm = rng.permutation(len(x))
    inv = np.argsort(perm)
    rp = septum.segment(x[perm], y[perm], g[perm], prior_cell_id=pr[perm], backend="cpu")
    assert np.array_equal(base, canonicalize(rp.cell_id[inv]))

    # Gene-ID permutation
    gperm = rng.permutation(G).astype(np.int32)
    rg = septum.segment(x, y, gperm[g], prior_cell_id=pr, backend="cpu")
    assert np.array_equal(base, canonicalize(rg.cell_id))

    # Prior-ID relabeling
    up = np.unique(pr[pr > 0])
    lut = np.zeros(int(pr.max()) + 1, dtype=np.int32)
    lut[up] = rng.permutation(up) + 1000
    rpr = septum.segment(x, y, g, prior_cell_id=lut[pr], backend="cpu")
    assert np.array_equal(base, canonicalize(rpr.cell_id))

    # All-zero prior equals None prior
    sf_none = septum.segment(x, y, g, prior_cell_id=None, backend="cpu")
    sf_zero = septum.segment(x, y, g, prior_cell_id=np.zeros_like(pr), backend="cpu")
    assert np.array_equal(sf_none.cell_id, sf_zero.cell_id)
    assert np.array_equal(sf_none.posterior, sf_zero.posterior)


def test_so2_rotation_above_probe_target():
    import math
    # N > 4,000 triggers radial-rank striding in correlation radius & local null
    x, y, g, pr, _, _ = make_two_type_fixture(seed=91, n_cells=20, tx_per_cell=350, G=24)
    assert len(x) > 4000
    th = math.radians(37.0)
    xr = x * math.cos(th) - y * math.sin(th)
    yr = x * math.sin(th) + y * math.cos(th)
    r0 = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=2)
    r37 = septum.segment(xr, yr, g, prior_cell_id=pr, backend="cpu", n_threads=2)
    assert np.array_equal(canonicalize(r0.cell_id), canonicalize(r37.cell_id))


@pytest.mark.parametrize("pitch", [0.1, 0.5], ids=["pixel", "bin"])
@pytest.mark.parametrize("mode", ["prior", "stain_free", "weighted_3d"])
def test_axis_flips_and_quarter_turns_exact_on_tied_grid(mode, pitch):
    # Grid coordinates make many neighbor distances exactly equal; continuous fixtures never reach those ties.
    x, y, g, pr, _, _ = make_two_type_fixture(seed=11, n_cells=12, tx_per_cell=90)
    x, y = np.round(x / pitch), np.round(y / pitch)
    kw = {"backend": "cpu"}
    if mode != "stain_free":
        kw["prior_cell_id"] = pr
    if mode == "weighted_3d":
        rng = np.random.default_rng(12)
        kw["z"] = rng.integers(0, 5, size=len(x)).astype(np.float64)
        kw["weights"] = rng.integers(1, 4, size=len(x)).astype(np.float64)
    base = septum.segment(x, y, g, **kw)
    assert base.diagnostics["n_cells"] > 0
    for a, b in ((x, y), (y, x)):
        for sa in (1.0, -1.0):
            for sb in (1.0, -1.0):
                r = septum.segment(sa * a, sb * b, g, **kw)
                assert np.array_equal(base.cell_id, r.cell_id), (a is y, sa, sb)
                assert np.array_equal(base.posterior, r.posterior), (a is y, sa, sb)
