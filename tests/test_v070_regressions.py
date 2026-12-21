"""Permanent v0.7.0 regression tests: signal-weighted global scales, regional background, cell-vs-cell KDE, O(n) weighted quantile, and io.py cleanup."""
from __future__ import annotations

import numpy as np
import pytest

import septum
from septum import reference as _ref, solver as _solver


def test_v070_wquant_1d_exact_and_permutation_invariant() -> None:
    from septum import _core

    rng = np.random.default_rng(7)
    for n in (50, 5000):
        v = rng.normal(size=n)
        w = rng.uniform(0.1, 2.0, size=n)
        for q in (0.5, 0.95):
            o = np.argsort(v, kind="mergesort")
            cs = np.cumsum(w[o])
            ref = float(v[o[min(int(np.searchsorted(cs, q * float(np.sum(w)))), o.size - 1)]])
            got = _solver._wquant_1d(v, w, q, 0.0, _core)
            assert got == ref
    vt = rng.integers(0, 5, size=2000).astype(np.float64)
    wt = rng.uniform(0.1, 2.0, size=2000)
    p = rng.permutation(2000)
    assert _solver._wquant_1d(vt, wt, 0.5, 0.0, _core) == _solver._wquant_1d(vt[p], wt[p], 0.5, 0.0, _core)
    assert _solver._wquant_1d(vt, np.zeros_like(wt), 0.5, 1.23, _core) == 1.23


def test_v070_compute_kde_support_and_cell_vs_cell_affinities_parity() -> None:
    from septum import _core

    rng = np.random.default_rng(13)
    n, kp1, kc, nc, ng, kt = 40, 8, 4, 5, 10, 2
    nn = rng.integers(0, n, size=(n, kp1), dtype=np.int64)
    d_nn = rng.uniform(0.1, 2.0, size=(n, kp1))
    w = rng.uniform(0.5, 1.5, size=n)
    cand = np.array([rng.choice(np.arange(1, nc + 1, dtype=np.int32), size=kc, replace=False) for _ in range(n)], dtype=np.int32)
    pfg = rng.uniform(0.0, 0.25, size=(n, kc))
    pfg /= np.maximum(pfg.sum(axis=1, keepdims=True) + 0.2, 1e-12)

    kf_c, kz_c = _core.compute_kde_support(nn, d_nn, w, cand, pfg, 1.0, 2)
    kf_r, kz_r = _ref.compute_kde_support(nn, d_nn, w, cand, pfg, 1.0, 1)
    assert float(np.max(np.abs(kf_c - kf_r))) <= 1e-13
    assert float(np.max(np.abs(kz_c - kz_r))) <= 1e-13

    kf_small = np.full((n, kc), 0.01, dtype=np.float64)
    kf_small[:, 0] = 0.05
    kz_big = np.full(n, 5.0, dtype=np.float64)
    coords = rng.normal(size=(n, 2))
    g = rng.integers(0, ng, size=n, dtype=np.int32)
    pr = np.zeros(n, dtype=np.int32)
    lam = rng.uniform(0.5, 4.0, size=n)
    ds = rng.uniform(0.1, 2.0, size=(n, kc))
    pp = np.zeros((n, kc), dtype=np.float64)
    act = np.ones(nc, dtype=bool)
    mu = rng.normal(size=(nc, 2))
    prec = np.tile(np.eye(2), (nc, 1, 1))
    ld = np.zeros(nc, dtype=np.float64)
    ip = np.arange(nc + 1, dtype=np.int32)
    ix = np.arange(nc, dtype=np.int32) % ng
    da = np.ones(nc, dtype=np.float64)
    cmn = np.ones(nc); cmc = np.ones(nc); czn = np.ones(nc); czc = np.ones(nc)
    qt = np.full((nc, kt), 0.5); pt = np.full((kt, ng), 1.0 / ng)
    mng = np.ones(ng); mcg = np.ones(ng); pbg = np.full(ng, 1.0 / ng)
    seta = np.full(nc, 0.5); soff = np.ones(nc); sw = np.full(nc, 2.0); stau = np.full(nc, 0.4)
    lbg = np.full(n, 0.5); bfg = np.zeros(n); pavg = pbg.copy(); bg = np.ones(ng)
    args_on = (coords, g, w, pr, lam, cand, ds, pp, kf_small, kz_big, True, act, mu, prec, ld, 0.0,
               ip, ix, da, cmn, cmc, czn, czc, qt, pt, mng, mcg, pbg, 1.0, False,
               seta, soff, sw, stau, 0.9, 3.0, 0.0, lbg, 0.5, bfg, 0.1, pavg, bg, 1.0, 1.0, 1)
    args_off = (coords, g, w, pr, lam, cand, ds, pp, kf_small, kz_big, False, act, mu, prec, ld, 0.0,
                ip, ix, da, cmn, cmc, czn, czc, qt, pt, mng, mcg, pbg, 1.0, False,
                seta, soff, sw, stau, 0.9, 3.0, 0.0, lbg, 0.5, bfg, 0.1, pavg, bg, 1.0, 1.0, 1)
    _, lc_on = _core.compute_log_affinities(*args_on)
    _, lc_off = _core.compute_log_affinities(*args_off)
    assert float(np.max(np.abs(lc_on[:, 0] - lc_off[:, 0]))) <= 1e-13
    assert float(np.max(lc_on[:, 1:] - lc_off[:, 1:])) < 0.0

    torch = pytest.importorskip("torch")
    from septum.cuda_backend import CudaKernels

    ck = object.__new__(CudaKernels)
    ck._torch = torch
    ck._dev = torch.device("cpu")
    kf_g, kz_g = ck.compute_kde_support(nn, d_nn, w, cand, pfg, 1.0, 1)
    assert float(np.max(np.abs(kf_c - kf_g))) <= 1e-13
    assert float(np.max(np.abs(kz_c - kz_g))) <= 1e-13
    _, lg_on = ck.compute_log_affinities(*args_on)
    assert float(np.max(np.abs(lc_on - lg_on))) <= 1e-13


def test_v070_class5b_stainfree_noisebox_decoupling() -> None:
    """Appending a 4x-area i.i.d. uniform noise box beside real tissue yields 0 noise cells and preserves SF cell count."""
    rng = np.random.default_rng(21)
    n_cells = 49
    gx, gy = np.meshgrid(np.linspace(15.0, 135.0, 7), np.linspace(15.0, 135.0, 7))
    cx, cy = gx.ravel(), gy.ravel()
    xs, ys, gs = [], [], []
    for k in range(n_cells):
        ct = k % 3
        m = 70
        ang = rng.uniform(0.0, 2.0 * np.pi, m)
        rad = np.sqrt(rng.uniform(0.0, 1.0, m)) * 4.5
        xs.append(cx[k] + rad * np.cos(ang))
        ys.append(cy[k] + rad * np.sin(ang))
        gs.append(rng.integers(ct * 10, (ct + 1) * 10, size=m, dtype=np.int32))
    xs.append(rng.uniform(0.0, 150.0, 400))
    ys.append(rng.uniform(0.0, 150.0, 400))
    gs.append(rng.integers(0, 30, size=400, dtype=np.int32))
    xA = np.concatenate(xs); yA = np.concatenate(ys); gA = np.concatenate(gs)
    nA = xA.size

    rA = septum.segment(xA, yA, gA, n_threads=2)
    assert rA.n_cells >= 35

    xB = rng.uniform(350.0, 650.0, nA)
    yB = rng.uniform(0.0, 300.0, nA)
    gB = rng.integers(0, 30, size=nA, dtype=np.int32)
    rAB = septum.segment(np.r_[xA, xB], np.r_[yA, yB], np.r_[gA, gB], n_threads=2)
    cA = rAB.cell_id[:nA]
    cB = rAB.cell_id[nA:]
    assert int(np.count_nonzero(cB > 0)) == 0
    n_real_AB = int(np.unique(cA[cA > 0]).size)
    rel_drop = abs(n_real_AB - rA.n_cells) / max(rA.n_cells, 1)
    assert rel_drop <= 0.15, f"SF cell count shifted by {rel_drop:.3f} ({rA.n_cells} -> {n_real_AB})"


def test_v070_io_string_overlaps_nucleus_cleanup(tmp_path) -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    from septum.io import load_transcripts

    df = pd.DataFrame({
        "x_location": [1.0, 2.0, 3.0, 4.0],
        "y_location": [1.0, 2.0, 3.0, 4.0],
        "feature_name": ["G1", "G2", "G1", "G2"],
        "overlaps_nucleus": ["1", "0", "true", None],
        "cell_id": ["c1", "c1", "c2", "c2"],
    })
    p = tmp_path / "tx.parquet"
    df.to_parquet(p)
    d = load_transcripts(p)
    assert list(d["prior_cell_id"]) == [1, 0, 2, 0]


def test_v070_wquant_1d_edge_cases_and_equal_weight_dup_invariance() -> None:
    import math
    from septum import _core

    assert _solver._wquant_1d(np.empty(0), np.empty(0), 0.5, 9.9, _core) == 9.9
    assert _solver._wquant_1d(np.array([1.0, 2.0]), np.array([np.inf, 1.0]), 0.5, 9.9, _core) == 9.9
    assert _solver._wquant_1d(np.array([1.0, 2.0]), np.array([np.nan, 1.0]), 0.5, 9.9, _core) == 9.9
    rng = np.random.default_rng(17)
    for n in (1, 2, 10, 65, 200):
        v = rng.integers(0, max(2, n // 4), size=n).astype(np.float64)
        for is_eq in (True, False):
            w = np.full(n, 1.3, dtype=np.float64) if is_eq else rng.uniform(0.0, 2.0, size=n)
            if float(np.sum(w)) <= 1e-12:
                w[0] = 1.0
            o = np.argsort(v, kind="mergesort")
            cs = np.cumsum(w[o])
            tot = float(np.sum(w))
            for q in (0.0, 0.5, 0.95, 1.0):
                got = _solver._wquant_1d(v, w, q, -99.0, _core)
                if q == 0.0:
                    ref = float(np.min(v[w > 0]))
                elif is_eq:
                    ref = float(np.sort(v)[max(0, min(int(math.ceil(q * n)) - 1, n - 1))])
                    assert got == _solver._wquant_1d(np.repeat(v, 10), np.repeat(w, 10), q, -99.0, _core)
                else:
                    ref = float(v[o[min(int(np.searchsorted(cs, q * tot)), n - 1)]])
                assert got == ref


def test_v070_exact_dup_binned_grid_and_noisebox_prior_r0_invariance() -> None:
    rng = np.random.default_rng(7)
    gx, gy = np.meshgrid(np.linspace(15.0, 135.0, 7), np.linspace(15.0, 135.0, 7))
    cx, cy = gx.ravel(), gy.ravel()
    xs, ys, gs, prs = [], [], [], []
    for k in range(49):
        ang = rng.uniform(0.0, 2.0 * np.pi, 60)
        rad = np.sqrt(rng.uniform(0.0, 1.0, 60)) * 4.5
        xs.append(cx[k] + rad * np.cos(ang))
        ys.append(cy[k] + rad * np.sin(ang))
        gs.append(rng.integers((k % 3) * 10, (k % 3 + 1) * 10, 60, dtype=np.int32))
        prs.append(np.where(rad < 2.2, k + 1, 0).astype(np.int64))
    x0, y0, g0, p0 = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), np.concatenate(prs)
    r1 = septum.segment(x0, y0, g0, prior_cell_id=p0, n_threads=2)
    for dup in (2, 10):
        rd = septum.segment(np.repeat(x0, dup), np.repeat(y0, dup), np.repeat(g0, dup), prior_cell_id=np.repeat(p0, dup), n_threads=2)
        assert abs(rd.diagnostics["r0"] - r1.diagnostics["r0"]) / r1.diagnostics["r0"] < 1e-6
    rb = septum.segment(np.round(x0 / 2.0) * 2.0, np.round(y0 / 2.0) * 2.0, g0, prior_cell_id=p0, n_threads=2)
    assert rb.diagnostics["r0"] > 2.5 and rb.n_cells == 49
    nA = x0.size
    xB = rng.uniform(400.0, 800.0, nA); yB = rng.uniform(0.0, 400.0, nA); gB = rng.integers(0, 30, nA, dtype=np.int32)
    rAB = septum.segment(np.r_[x0, xB], np.r_[y0, yB], np.r_[g0, gB], prior_cell_id=np.r_[p0, np.zeros(nA, dtype=np.int64)], n_threads=2)
    assert int(np.count_nonzero(rAB.cell_id[nA:] > 0)) == 0
    assert abs(rAB.diagnostics["r0"] - r1.diagnostics["r0"]) / r1.diagnostics["r0"] < 0.05
    assert abs(rAB.diagnostics["kappa_prior"] - r1.diagnostics["kappa_prior"]) < 0.05
