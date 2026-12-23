from __future__ import annotations

import numpy as np
import pytest
import septum
from septum import tiling
from septum.solver import _segment_single
from septum.tiling import segment_tiled
from conftest import canonicalize, make_two_type_fixture


def _zipf(G: int, alpha: float = 1.1) -> np.ndarray:
    p = np.arange(1, G + 1, dtype=np.float64) ** (-alpha)
    return p / p.sum()


def test_homogeneous_poisson_nulls_2d_3d_and_small_n():
    for N in (300, 1000, 5000):
        rng = np.random.default_rng(314 + N)
        x = rng.uniform(0, 300, N)
        y = rng.uniform(0, 300, N)
        g = rng.integers(0, 50, N, dtype=np.int32)
        r2 = septum.segment(x, y, g, backend="cpu", n_threads=2)
        assert r2.assigned_fraction == 0.0 and r2.n_cells == 0
    z = rng.uniform(0, 15, 5000)
    r3 = septum.segment(x, y, g, z=z, backend="cpu", n_threads=2)
    assert r3.assigned_fraction == 0.0 and r3.n_cells == 0


def test_inhomogeneous_adversarial_nulls_return_zero_cells():
    """Ramp, Gaussian bump, pure Gaussian, heavy-tailed t3, flat 2-zone, smooth gradient, and ramp+fake nuclei."""
    rng = np.random.default_rng(11)
    n = 15000
    p1 = _zipf(100, 1.1)
    p2 = p1[::-1].copy()

    # Linear density ramp 1x -> 6x
    u = rng.uniform(0, 1, n * 3)
    xr = u[rng.uniform(0, 1, n * 3) < (1 + 5 * u) / 6][:n] * 500
    yr = rng.uniform(0, 500, n)
    gr = rng.choice(100, size=n, p=p1).astype(np.int32)
    assert septum.segment(xr, yr, gr, backend="cpu", n_threads=2).n_cells == 0

    # Ramp + random fake nuclei
    pr = np.zeros(n, dtype=np.int32)
    cid = 1
    for _ in range(150):
        cx, cy = rng.uniform(15, 485), rng.uniform(15, 485)
        m = ((xr - cx) ** 2 + (yr - cy) ** 2 <= 36.0) & (pr == 0)
        if m.sum() >= 3:
            pr[m] = cid
            cid += 1
    assert septum.segment(xr, yr, gr, prior_cell_id=pr, backend="cpu", n_threads=2).n_cells == 0

    # Broad Gaussian bump, pure Gaussian cloud, heavy-tailed t3 cloud
    nb = n // 2
    assert septum.segment(
        np.concatenate([rng.uniform(0, 500, n - nb), rng.normal(250, 60, nb)]),
        np.concatenate([rng.uniform(0, 500, n - nb), rng.normal(250, 60, nb)]),
        rng.choice(100, n, p=p1).astype(np.int32), backend="cpu", n_threads=2,
    ).n_cells == 0
    assert septum.segment(
        rng.normal(0, 100, n), rng.normal(0, 100, n),
        rng.choice(100, n, p=p1).astype(np.int32), backend="cpu", n_threads=2,
    ).n_cells == 0
    assert septum.segment(
        rng.standard_t(3, n) * 50, rng.standard_t(3, n) * 50,
        rng.choice(100, n, p=p1).astype(np.int32), backend="cpu", n_threads=2,
    ).n_cells == 0

    # Flat density, 2 expression zones & smooth gradient
    xe, ye = rng.uniform(0, 500, n), rng.uniform(0, 500, n)
    assert septum.segment(
        xe, ye, np.where(xe < 250, rng.choice(100, n, p=p1), rng.choice(100, n, p=p2)).astype(np.int32),
        backend="cpu", n_threads=2,
    ).n_cells == 0
    assert septum.segment(
        xe, ye, np.where(rng.uniform(0, 1, n) < xe / 500, rng.choice(100, n, p=p1), rng.choice(100, n, p=p2)).astype(np.int32),
        backend="cpu", n_threads=2,
    ).n_cells == 0


def test_binned_duplicate_coords_row_permutation_invariance():
    rng = np.random.default_rng(77)
    x, y, g, _, _, _ = make_two_type_fixture(seed=77, n_cells=12, tx_per_cell=120, G=24)
    xg = np.round(x / 2.0) * 2.0
    yg = np.round(y / 2.0) * 2.0
    w = rng.integers(1, 4, len(xg)).astype(np.float64)
    r0 = septum.segment(xg, yg, g, weights=w, backend="cpu", n_threads=2)
    base = canonicalize(r0.cell_id)
    for sd in (1, 2, 3):
        pm = np.random.default_rng(sd).permutation(len(xg))
        inv = np.argsort(pm)
        rp = septum.segment(xg[pm], yg[pm], g[pm], weights=w[pm], backend="cpu", n_threads=2)
        assert np.array_equal(base, canonicalize(rp.cell_id[inv]))


def test_binned_duplicate_coords_with_prior_row_permutation_invariance():
    # Binning makes rows identical in (x, y, gene, weight) yet different in prior label.
    x, y, g, pr, _, _ = make_two_type_fixture(seed=7, n_cells=10, tx_per_cell=120, G=24)
    xg, yg = np.round(x), np.round(y)
    key = np.column_stack([xg, yg, g])
    _, site = np.unique(key, axis=0, return_inverse=True)
    site = site.ravel()
    assert np.any(np.bincount(site, weights=pr > 0) % np.bincount(site) != 0)
    r0 = septum.segment(xg, yg, g, prior_cell_id=pr, backend="cpu", n_threads=2)
    for sd in (1, 2, 3):
        pm = np.random.default_rng(sd).permutation(len(xg))
        inv = np.argsort(pm)
        rp = septum.segment(xg[pm], yg[pm], g[pm], prior_cell_id=pr[pm], backend="cpu", n_threads=2)
        assert np.array_equal(r0.cell_id, rp.cell_id[inv])
        assert np.array_equal(r0.posterior, rp.posterior[inv])


def test_real_2x2_tiling_preserves_stainfree_and_prior_seam_cells():
    rng = np.random.default_rng(555)
    xs, ys, gs, yt, pr = [], [], [], [], []
    cid = 1
    for ix in range(22):
        for iy in range(22):
            cx, cy = 4.0 + ix * 16.0, 4.0 + iy * 16.0
            rad = 4.8 * np.sqrt(rng.uniform(0, 1, 55))
            ang = rng.uniform(0, 2 * np.pi, 55)
            xs.append(cx + rad * np.cos(ang))
            ys.append(cy + rad * np.sin(ang))
            ct = (ix * 3 + iy) % 4
            gs.append(rng.integers(ct * 10, (ct + 1) * 10, 55, dtype=np.int64))
            yt.append(np.full(55, cid, dtype=np.int64))
            pr.append(np.where(rad <= 2.6, cid, 0).astype(np.int64))
            cid += 1
    n_bg = 3500
    xs.append(rng.uniform(0, 360, n_bg))
    ys.append(rng.uniform(0, 360, n_bg))
    gs.append(rng.integers(0, 40, n_bg, dtype=np.int64))
    yt.append(np.zeros(n_bg, dtype=np.int64))
    pr.append(np.zeros(n_bg, dtype=np.int64))
    x = np.concatenate(xs); y = np.concatenate(ys); g = np.concatenate(gs)
    y_true = np.concatenate(yt); prior = np.concatenate(pr); w = np.ones(len(x))
    xm, ym = 0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max())
    seam_fg = (y_true > 0) & ((np.abs(x - xm) <= 3.5) | (np.abs(y - ym) <= 3.5))

    # Stain-free real 2x2 tiling
    ct, pt, dg = segment_tiled(x, y, g, None, None, w, "cpu", 2, target_core_tx=7000)
    assert dg["tiled"] is True
    assert dg["n_tiles_x"] >= 2 and dg["n_tiles_y"] >= 2
    assert isinstance(dg["n_tiles_grid"], str)
    assert dg["nan_count"] == 0
    assert np.mean(ct[seam_fg] > 0) > 0.85
    # Verify 1t == 4t determinism on tiled path
    ct4, pt4, _ = segment_tiled(x, y, g, None, None, w, "cpu", 4, target_core_tx=7000)
    assert np.array_equal(ct, ct4)
    assert np.allclose(pt, pt4, atol=1e-12)

    # Prior-assisted real 2x2 tiling
    cp, pp, dgp = segment_tiled(x, y, g, None, prior, w, "cpu", 2, target_core_tx=7000)
    assert dgp["tiled"] is True
    assert np.mean(cp[seam_fg] > 0) > 0.90
    assert np.all((pp[cp == 0] >= 0.0) & (pp[cp == 0] <= 1.0))
    assert np.all((pt[ct == 0] >= 0.0) & (pt[ct == 0] <= 1.0))
    assert np.all(np.isfinite(pt)) and np.all(np.isfinite(pp))


def test_tile_seams_do_not_drop_whole_cells():
    # The cells at ix == 11 sit on a tile seam, so small differences between the two tiles'
    # versions of a cell can put each centroid in the other tile's core.
    rng = np.random.default_rng(13)
    xs, ys, gs, yt, pr = [], [], [], [], []
    for ix in range(23):
        for iy in range(23):
            rad = 4.8 * np.sqrt(rng.uniform(0, 1, 55))
            ang = rng.uniform(0, 2 * np.pi, 55)
            ct = (ix * 3 + iy) % 4
            cid = ix * 23 + iy + 1
            xs.append(4 + ix * 16 + rad * np.cos(ang))
            ys.append(4 + iy * 16 + rad * np.sin(ang))
            gs.append(rng.integers(ct * 10, (ct + 1) * 10, 55))
            yt.append(np.full(55, cid))
            pr.append(np.where((rad <= 2.6) & (ix != 11) & (iy != 11), cid, 0))
    n_bg = 3500
    xs.append(rng.uniform(0, 360, n_bg))
    ys.append(rng.uniform(0, 360, n_bg))
    gs.append(rng.integers(0, 40, n_bg))
    yt.append(np.zeros(n_bg, dtype=np.int64))
    pr.append(np.zeros(n_bg, dtype=np.int64))
    x, y, g, y_true, prior = (np.concatenate(v) for v in (xs, ys, gs, yt, pr))
    w = np.ones(len(x))
    for pr_arr in (None, prior.astype(np.int64)):
        cid, post, diag = segment_tiled(x, y, g.astype(np.int64), None, pr_arr, w, "cpu", 2, target_core_tx=7000)
        assert diag["tiled"] is True
        assigned = np.bincount(y_true, weights=cid > 0)[1:] / np.bincount(y_true)[1:]
        assert assigned.min() > 0.5, np.flatnonzero(assigned <= 0.5) + 1
        assert np.all((post >= 0.0) & (post <= 1.0))


@pytest.mark.parametrize("has_prior", [False, True])
def test_seam_cell_disowned_by_both_tiles_is_kept_once(monkeypatch, has_prior):
    # Cell transcripts at x = 49.6 and 50.4 around the x = 50 seam. The left tile misses one left
    # transcript and the right tile misses one right transcript, so each centroid crosses over.
    bx, by = (v.ravel() for v in np.meshgrid(np.linspace(0.0, 100.0, 101), np.linspace(0.0, 50.0, 26)))
    cx = np.repeat([49.6, 50.4], 10)
    x = np.concatenate([bx, cx])
    y = np.concatenate([by, np.full(20, 25.5)])
    is_cell = np.arange(len(x)) >= len(bx)
    g = np.where(is_cell, np.arange(len(x)) - len(bx) + 1, 0)
    prior = np.where(np.arange(len(x)) == 0, 7, 0) if has_prior else None

    def two_views(xt, yt, gt, *args, **kwargs):
        missed = 1 if xt.min() < 10.0 else 20
        cid = np.where((gt > 0) & (gt != missed), -1 if has_prior else 1, 0)
        return cid, np.full(len(xt), 0.9), np.full(len(xt), 0.8), {"converged": True}

    monkeypatch.setattr(tiling, "_estimate_global_scale", lambda *a: 5.0)
    monkeypatch.setattr(tiling, "_segment_single", two_views)
    cid, post, diag = segment_tiled(x, y, g, None, prior, np.ones(len(x)), "cpu", 1, target_core_tx=1400)
    assert diag["n_tiles_grid"] == "2x1"
    assert diag["n_cells"] == 1
    assert np.array_equal(np.flatnonzero(cid), np.flatnonzero(is_cell)[:-1])
    assert np.all(post[cid > 0] == 0.9) and np.all(post[cid == 0] == 0.8)

    # Row-permutation invariance: reversing or shuffling input rows keeps the same winning proposal.
    rng = np.random.default_rng(123)
    for perm in (np.arange(len(x))[::-1], rng.permutation(len(x))):
        pr_p = prior[perm] if prior is not None else None
        cid_p, post_p, diag_p = segment_tiled(
            x[perm], y[perm], g[perm], None, pr_p, np.ones(len(x)), "cpu", 1, target_core_tx=1400
        )
        assert diag_p["n_tiles_grid"] == "2x1"
        assert diag_p["n_cells"] == 1
        assert np.array_equal(cid_p, cid[perm])
        assert np.array_equal(post_p, post[perm])


@pytest.mark.parametrize("has_prior", [False, True])
def test_single_tile_disowned_halo_proposal_is_not_promoted(monkeypatch, has_prior):
    # Left tile proposes a seam-crossing cell whose centroid lies in the right tile, while the
    # centroid-owning right tile calls those transcripts background. Must not be promoted.
    bx, by = (v.ravel() for v in np.meshgrid(np.linspace(0.0, 100.0, 101), np.linspace(0.0, 50.0, 26)))
    cx = np.concatenate([np.full(4, 49.6), np.full(16, 50.4)])
    x = np.concatenate([bx, cx])
    y = np.concatenate([by, np.full(20, 25.5)])
    is_cell = np.arange(len(x)) >= len(bx)
    g = np.where(is_cell, np.arange(len(x)) - len(bx) + 1, 0)
    prior = np.where(np.arange(len(x)) == 0, 7, 0) if has_prior else None

    def left_only_proposal(xt, yt, gt, *args, **kwargs):
        if xt.min() < 10.0:
            cid = np.where(gt > 0, -1 if has_prior else 1, 0)
        else:
            cid = np.zeros(len(xt), dtype=np.int64)
        return cid, np.full(len(xt), 0.9), np.full(len(xt), 0.85), {"converged": True}

    monkeypatch.setattr(tiling, "_estimate_global_scale", lambda *a: 5.0)
    monkeypatch.setattr(tiling, "_segment_single", left_only_proposal)
    cid, post, diag = segment_tiled(x, y, g, None, prior, np.ones(len(x)), "cpu", 1, target_core_tx=1400)
    assert diag["n_tiles_grid"] == "2x1"
    assert diag["n_cells"] == 0
    assert np.all(cid == 0)
    assert np.all(post == 0.85)


def test_disowned_seam_candidates_sorted_largest_weight_first(monkeypatch):
    # Tile 0 (left) disowns a smaller 20-tx proposal (g=1..20, centroid > 50); tile 1 (right)
    # disowns a larger overlapping 55-tx proposal (g=1..55, centroid < 50). Largest-weight-first
    # keeps the 55-tx proposal once and is invariant to mirroring left/right scan order.
    bx, by = (v.ravel() for v in np.meshgrid(np.linspace(0.0, 100.0, 101), np.linspace(0.0, 50.0, 26)))
    # g=1..9 at 49.6, g=10..20 at 50.4 (20-tx centroid > 50); g=21..55 at 49.6 (55-tx centroid < 50)
    cx = np.concatenate([np.full(9, 49.6), np.full(11, 50.4), np.full(35, 49.6)])
    x = np.concatenate([bx, cx])
    y = np.concatenate([by, np.full(55, 25.5)])
    is_cell = np.arange(len(x)) >= len(bx)
    g = np.where(is_cell, np.arange(len(x)) - len(bx) + 1, 0)

    def asymmetric_views(xt, yt, gt, *args, **kwargs):
        is_small_side = bool(np.any(xt < 10.0)) if float(x[-1]) < 50.0 else bool(np.any(xt > 90.0))
        if is_small_side:
            cid = np.where((gt >= 1) & (gt <= 20), 1, 0)
        else:
            cid = np.where(gt >= 1, 1, 0)
        return cid, np.full(len(xt), 0.9), np.full(len(xt), 0.8), {"converged": True}

    monkeypatch.setattr(tiling, "_estimate_global_scale", lambda *a: 5.0)
    monkeypatch.setattr(tiling, "_segment_single", asymmetric_views)
    cid1, post1, diag1 = segment_tiled(x, y, g, None, None, np.ones(len(x)), "cpu", 1, target_core_tx=1400)
    assert diag1["n_tiles_grid"] == "2x1"
    assert diag1["n_cells"] == 1
    assert np.array_equal(np.flatnonzero(cid1), np.flatnonzero(is_cell))

    # Mirror x -> 100 - x so the 55-tx proposal comes from tile 0 and 20-tx from tile 1
    x = 100.0 - x
    cid2, post2, diag2 = segment_tiled(x, y, g, None, None, np.ones(len(x)), "cpu", 1, target_core_tx=1400)
    assert diag2["n_tiles_grid"] == "2x1"
    assert np.array_equal(cid1, cid2)
    assert np.array_equal(post1, post2)


def test_disowned_seam_candidate_respects_min_cell_mass(monkeypatch):
    # Two mutually disowned proposals share 4 unclaimed transcripts (g=4..7) after owned cells
    # claim g=1..3 and g=8..9. With unit weights, w_free = 4.0 clears > 0.5 of w_tot (7 and 6)
    # but falls below min_cell_mass = 5.0 and must not be promoted. Doubling weights clears 5.0.
    bx, by = (v.ravel() for v in np.meshgrid(np.linspace(0.0, 100.0, 101), np.linspace(0.0, 50.0, 26)))
    # Owned left anchor (g=100, 10 tx at x=46), owned right anchor (g=200, 10 tx at x=54),
    # g=1..3 at 50.4, g=4..7 (2 at 49.6, 2 at 50.4), g=8..9 at 49.6.
    # D_L = g=1..7 (2 at 49.6, 5 at 50.4 -> centroid > 50); D_R = g=4..9 (4 at 49.6, 2 at 50.4 -> centroid < 50).
    cx = np.concatenate([
        np.full(10, 46.0), np.full(10, 54.0),
        np.full(3, 50.4), np.array([49.6, 49.6, 50.4, 50.4]), np.full(2, 49.6),
    ])
    cg = np.concatenate([
        np.full(10, 100), np.full(10, 200),
        np.arange(1, 10),
    ])
    x = np.concatenate([bx, cx])
    y = np.concatenate([by, np.full(len(cx), 25.5)])
    g = np.concatenate([np.zeros(len(bx), dtype=np.int64), cg.astype(np.int64)])

    def partial_overlap_views(xt, yt, gt, *args, **kwargs):
        cid = np.zeros(len(xt), dtype=np.int64)
        if xt.min() < 10.0:
            cid[(gt == 100) | (gt == 8) | (gt == 9)] = 1
            cid[(gt >= 1) & (gt <= 7)] = 2
        else:
            cid[(gt == 200) | ((gt >= 1) & (gt <= 3))] = 1
            cid[(gt >= 4) & (gt <= 9)] = 2
        return cid, np.full(len(xt), 0.9), np.full(len(xt), 0.8), {"converged": True}

    monkeypatch.setattr(tiling, "_estimate_global_scale", lambda *a: 5.0)
    monkeypatch.setattr(tiling, "_segment_single", partial_overlap_views)

    cid_lo, post_lo, diag_lo = segment_tiled(x, y, g, None, None, np.ones(len(x)), "cpu", 1, target_core_tx=1400)
    shared_mask = (g >= 4) & (g <= 7)
    assert diag_lo["n_tiles_grid"] == "2x1"
    assert diag_lo["n_cells"] == 2
    assert np.all(cid_lo[shared_mask] == 0)
    assert np.all(post_lo[shared_mask] == 0.8)

    cid_hi, post_hi, diag_hi = segment_tiled(x, y, g, None, None, np.full(len(x), 2.0), "cpu", 1, target_core_tx=1400)
    assert diag_hi["n_cells"] == 3
    assert np.all(cid_hi[shared_mask] > 0)
    assert np.all(post_hi[shared_mask] == 0.9)


def test_unseen_null_shapes_exponential_ramp_and_step():
    rng = np.random.default_rng(2026)
    n = 15000
    p = _zipf(100, 1.1)
    # Exponential ramp 1x -> 50x
    u = rng.uniform(0, 1, n * 10)
    xe = u[rng.uniform(0, 1, n * 10) < (50.0 ** (u - 1.0))][:n] * 500
    ye = rng.uniform(0, 500, n)
    ge = rng.choice(100, n, p=p).astype(np.int32)
    assert septum.segment(xe, ye, ge, backend="cpu", n_threads=2).n_cells == 0

    # Sharp 1x|4x density step (must stay <= 5% assigned)
    n1 = n // 5
    n2 = n - n1
    xs = np.concatenate([rng.uniform(0, 250, n1), rng.uniform(250, 500, n2)])
    ys = rng.uniform(0, 500, n)
    gs = rng.choice(100, n, p=p).astype(np.int32)
    assert septum.segment(xs, ys, gs, backend="cpu", n_threads=2).assigned_fraction < 0.05


def test_v020_curved_gaussian_fake_nuclei_and_extreme_panels():
    rng = np.random.default_rng(19)
    n = 15000
    p1 = _zipf(100, 1.1)
    # Curved Gaussian cloud with fake circles centered on random transcripts
    xg, yg = rng.normal(0, 100, n), rng.normal(0, 100, n)
    gg = rng.choice(100, n, p=p1).astype(np.int32)
    pr = np.zeros(n, dtype=np.int32)
    cid = 1
    for idx in rng.choice(n, 200, replace=False):
        m = ((xg - xg[idx]) ** 2 + (yg - yg[idx]) ** 2 <= 36.0) & (pr == 0)
        if m.sum() >= 3:
            pr[m] = cid
            cid += 1
    assert septum.segment(xg, yg, gg, prior_cell_id=pr, backend="cpu", n_threads=2).n_cells == 0
    # Extreme panel sizes G=8 and G=5000
    xe, ye = rng.uniform(0, 500, n), rng.uniform(0, 500, n)
    assert septum.segment(xe, ye, rng.choice(8, n, p=_zipf(8, 2.5)).astype(np.int32), backend="cpu", n_threads=2).n_cells == 0
    assert septum.segment(xe, ye, rng.choice(5000, n, p=_zipf(5000, 1.2)).astype(np.int32), backend="cpu", n_threads=2).n_cells == 0


def test_small_prior_cells_survive_in_dense_tissue():
    """Regression test: small prior-anchored cells must not be pruned by the unanchored mass floor."""
    rng = np.random.default_rng(42)
    xs, ys, gs, yt, pr = [], [], [], [], []
    centers = []
    while len(centers) < 35:
        cx, cy = rng.uniform(15, 245), rng.uniform(15, 245)
        if all((cx - ax) ** 2 + (cy - ay) ** 2 >= 26 ** 2 for ax, ay in centers):
            centers.append((cx, cy))
    for i, (cx, cy) in enumerate(centers):
        cid = i + 1
        ntx, r, rn, ct = (700, 6.0, 4.0, 0) if i < 25 else (30, 3.0, 2.4, 1)
        rad = r * np.sqrt(rng.uniform(0, 1, ntx))
        ang = rng.uniform(0, 2 * np.pi, ntx)
        xs.append(cx + rad * np.cos(ang))
        ys.append(cy + rad * np.sin(ang))
        gs.append(rng.integers(ct * 20, (ct + 1) * 20, ntx, dtype=np.int32))
        yt.append(np.full(ntx, cid, np.int64))
        pr.append(np.where(rad <= rn, cid, 0))
    xs.append(rng.uniform(0, 260, 2500))
    ys.append(rng.uniform(0, 260, 2500))
    gs.append(rng.integers(0, 40, 2500, dtype=np.int32))
    yt.append(np.zeros(2500, np.int64))
    pr.append(np.zeros(2500, np.int64))
    x, y, g = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)
    y_true, prior = np.concatenate(yt), np.concatenate(pr)
    res = septum.segment(x, y, g, prior_cell_id=prior, backend="cpu", n_threads=2)
    rec = sum(1 for c in range(26, 36) if np.mean(res.cell_id[y_true == c] > 0) >= 0.5)
    assert rec == 10


def test_out_of_section_cytoplasm_cells_found_with_dense_nuclei():
    """Regression test: cytoplasm-only cells (no nucleus in section) survive when nuclei are 2.3x-5.5x denser."""
    for nuc_ratio in (2.3, 5.5):
        rng = np.random.default_rng(77)
        xs, ys, gs, yt, pr = [], [], [], [], []
        ctrs = []
        while len(ctrs) < 80:
            cx, cy = rng.uniform(12, 248), rng.uniform(12, 248)
            if all((cx - ax) ** 2 + (cy - ay) ** 2 >= 18 ** 2 for ax, ay in ctrs):
                ctrs.append((cx, cy))
        r_cell, r_nuc = 5.5, 2.6
        n_cyto = 120
        n_nuc = int(round(n_cyto * (r_nuc ** 2 / (r_cell ** 2 - r_nuc ** 2)) * nuc_ratio))
        for i, (cx, cy) in enumerate(ctrs):
            cid = i + 1
            ct = i % 4
            if i < 60:
                rc = np.sqrt(rng.uniform(r_nuc ** 2, r_cell ** 2, n_cyto))
                ac = rng.uniform(0, 2 * np.pi, n_cyto)
                rn = r_nuc * np.sqrt(rng.uniform(0, 1, n_nuc))
                an = rng.uniform(0, 2 * np.pi, n_nuc)
                xs.extend([cx + rc * np.cos(ac), cx + rn * np.cos(an)])
                ys.extend([cy + rc * np.sin(ac), cy + rn * np.sin(an)])
                ntot = n_cyto + n_nuc
                gs.append(rng.integers(ct * 15, (ct + 1) * 15, ntot, dtype=np.int32))
                yt.append(np.full(ntot, cid, np.int64))
                pr.extend([np.zeros(n_cyto, np.int64), np.full(n_nuc, cid, np.int64)])
            else:
                n_oo = int(round(n_cyto * (r_cell ** 2 / (r_cell ** 2 - r_nuc ** 2))))
                rc = r_cell * np.sqrt(rng.uniform(0, 1, n_oo))
                ac = rng.uniform(0, 2 * np.pi, n_oo)
                xs.append(cx + rc * np.cos(ac))
                ys.append(cy + rc * np.sin(ac))
                gs.append(rng.integers(ct * 15, (ct + 1) * 15, n_oo, dtype=np.int32))
                yt.append(np.full(n_oo, cid, np.int64))
                pr.append(np.zeros(n_oo, np.int64))
        n_bg = int(0.18 * sum(len(a) for a in xs))
        xs.append(rng.uniform(0, 260, n_bg))
        ys.append(rng.uniform(0, 260, n_bg))
        gs.append(rng.integers(0, 60, n_bg, dtype=np.int32))
        yt.append(np.zeros(n_bg, np.int64))
        pr.append(np.zeros(n_bg, np.int64))
        x, y, g = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)
        y_true, prior = np.concatenate(yt), np.concatenate(pr)
        res = septum.segment(x, y, g, prior_cell_id=prior, backend="cpu", n_threads=2)
        pr_cids = set(np.unique(res.cell_id[prior > 0]).tolist())
        found = 0
        for c in range(61, 81):
            cm = y_true == c
            vals, cnts = np.unique(res.cell_id[cm][res.cell_id[cm] > 0], return_counts=True)
            best_f1 = 0.0
            for v, k in zip(vals, cnts):
                if int(v) in pr_cids:
                    continue
                pm = res.cell_id == v
                f1 = 2.0 * float(k) / float(int(cm.sum()) + int(pm.sum()))
                if f1 > best_f1:
                    best_f1 = f1
            if best_f1 >= 0.5:
                found += 1
        assert found == 20, f"nuc_ratio={nuc_ratio} found only {found}/20"


def test_optical_redetection_and_sharp_step_nulls_zero():
    """v0.3.0 multi-scale Fano-ratio + pair-excluded MMD^2 rejects optical re-detection and 1x->4x step."""
    import numpy as np
    import septum
    rng = np.random.default_rng(31)
    p = np.arange(1, 101, dtype=float) ** (-1.1)
    p /= p.sum()
    n0 = 20000
    x0 = rng.uniform(0, 500, n0)
    y0 = rng.uniform(0, 500, n0)
    g0 = rng.choice(100, n0, p=p).astype(np.int32)
    nd = n0 // 5
    pick = rng.choice(n0, nd, replace=False)
    ang = rng.uniform(0, 2 * np.pi, nd)
    rad = 0.3 * np.sqrt(rng.uniform(0, 1, nd))
    r_dup = septum.segment(
        np.concatenate([x0, x0[pick] + rad * np.cos(ang)]),
        np.concatenate([y0, y0[pick] + rad * np.sin(ang)]),
        np.concatenate([g0, g0[pick]]),
        backend="cpu",
        n_threads=2,
    )
    assert r_dup.n_cells == 0, f"expected 0 cells on 20% same-gene re-detection, got {r_dup.n_cells}"

    xs = np.concatenate([rng.uniform(0, 250, n0 // 5), rng.uniform(250, 500, n0 - n0 // 5)])
    ys = rng.uniform(0, 500, n0)
    gs = rng.choice(100, n0, p=p).astype(np.int32)
    r_step = septum.segment(xs, ys, gs, backend="cpu", n_threads=2)
    assert r_step.n_cells == 0, f"expected 0 cells on 1x->4x step null, got {r_step.n_cells}"


def test_sparse_out_of_section_cells_recovered_via_local_contrast():
    """v0.3.0 Gamma(k_d) local peak contrast recovers out-of-section cells at 0.5x and 0.35x cytoplasmic density."""
    import numpy as np
    import septum
    for oo_ratio, min_found in [(0.7, 18), (0.5, 12), (0.35, 10)]:
        rg = np.random.default_rng(77)
        xs, ys, gs, yt, pr, ctrs = [], [], [], [], [], []
        while len(ctrs) < 80:
            cx, cy = rg.uniform(12, 248), rg.uniform(12, 248)
            if all((cx - ax) ** 2 + (cy - ay) ** 2 >= 18 ** 2 for ax, ay in ctrs):
                ctrs.append((cx, cy))
        r_cell, r_nuc, n_cyto = 5.5, 2.6, 120
        n_nuc = int(round(n_cyto * (r_nuc ** 2 / (r_cell ** 2 - r_nuc ** 2)) * 2.3))
        for i, (cx, cy) in enumerate(ctrs):
            cid, ct = i + 1, i % 4
            if i < 60:
                rc = np.sqrt(rg.uniform(r_nuc ** 2, r_cell ** 2, n_cyto))
                ac = rg.uniform(0, 2 * np.pi, n_cyto)
                rn = r_nuc * np.sqrt(rg.uniform(0, 1, n_nuc))
                an = rg.uniform(0, 2 * np.pi, n_nuc)
                xs.extend([cx + rc * np.cos(ac), cx + rn * np.cos(an)])
                ys.extend([cy + rc * np.sin(ac), cy + rn * np.sin(an)])
                nt = n_cyto + n_nuc
                gs.append(rg.integers(ct * 15, (ct + 1) * 15, nt, dtype=np.int32))
                yt.append(np.full(nt, cid, np.int64))
                pr.extend([np.zeros(n_cyto, np.int64), np.full(n_nuc, cid, np.int64)])
            else:
                n_oo = max(20, int(round(n_cyto * (r_cell ** 2 / (r_cell ** 2 - r_nuc ** 2)) * oo_ratio)))
                rc = r_cell * np.sqrt(rg.uniform(0, 1, n_oo))
                ac = rg.uniform(0, 2 * np.pi, n_oo)
                xs.append(cx + rc * np.cos(ac))
                ys.append(cy + rc * np.sin(ac))
                gs.append(rg.integers(ct * 15, (ct + 1) * 15, n_oo, dtype=np.int32))
                yt.append(np.full(n_oo, cid, np.int64))
                pr.append(np.zeros(n_oo, np.int64))
        n_bg = int(0.18 * sum(len(a) for a in xs))
        xs.append(rg.uniform(0, 260, n_bg))
        ys.append(rg.uniform(0, 260, n_bg))
        gs.append(rg.integers(0, 60, n_bg, dtype=np.int32))
        yt.append(np.zeros(n_bg, np.int64))
        pr.append(np.zeros(n_bg, np.int64))
        xa, ya, ga, yta, pra = map(np.concatenate, (xs, ys, gs, yt, pr))
        res = septum.segment(xa, ya, ga, prior_cell_id=pra, backend="cpu", n_threads=2)
        pr_cids = set(np.unique(res.cell_id[pra > 0]).tolist())
        found = 0
        for cid in range(61, 81):
            cm = yta == cid
            vals, cnts = np.unique(res.cell_id[cm][res.cell_id[cm] > 0], return_counts=True)
            best_f1 = max(
                (2.0 * float(k) / float(int(cm.sum()) + int(np.sum(res.cell_id == v)))
                 for v, k in zip(vals, cnts) if int(v) not in pr_cids),
                default=0.0,
            )
            if best_f1 >= 0.5:
                found += 1
        assert found >= min_found, f"oo_ratio={oo_ratio}: found {found}/20 < {min_found}"


def test_packed_confluent_out_of_section_cells_and_dense_split():
    """v0.3.0 recovers nucleus-less cells on packed hex grids (84%/66%) and avoids splitting rich 700-1500 tx cells."""
    import numpy as np
    import septum
    for spacing_fac, min_found in [(1.0, 8), (1.15, 16)]:
        rng = np.random.default_rng(81)
        r = 6.5
        sp = 2.0 * r * spacing_fac
        cen = [
            (sp * (i + 0.5 * (j % 2)) + rng.uniform(-0.5, 0.5) + r, sp * 0.866 * j + rng.uniform(-0.5, 0.5) + r)
            for i in range(9) for j in range(9)
        ]
        xs, ys, gs, yts, prs, nonuc = [], [], [], [], [], []
        for rank, i in enumerate(rng.permutation(len(cen))):
            cx, cy = cen[i]
            cid = i + 1
            ct = int(rng.integers(0, 4))
            no = (rank % 4 == 3)
            m = int(rng.poisson(150))
            rad = r * np.sqrt(rng.uniform(0, 1, m))
            ang = rng.uniform(0, 2 * np.pi, m)
            xs.append(cx + rad * np.cos(ang))
            ys.append(cy + rad * np.sin(ang))
            gs.append(rng.integers(ct * 15, (ct + 1) * 15, m, dtype=np.int32))
            yts.append(np.full(m, cid, np.int64))
            if no:
                prs.append(np.zeros(m, np.int64))
                nonuc.append(cid)
            else:
                prs.append(np.where(rad <= 2.5, cid, 0))
                k = int(rng.poisson(30))
                r2 = 2.5 * np.sqrt(rng.uniform(0, 1, k))
                a2 = rng.uniform(0, 2 * np.pi, k)
                xs.append(cx + r2 * np.cos(a2))
                ys.append(cy + r2 * np.sin(a2))
                gs.append(rng.integers(ct * 15, (ct + 1) * 15, k, dtype=np.int32))
                yts.append(np.full(k, cid, np.int64))
                prs.append(np.full(k, cid, np.int64))
        xa, ya, ga, yta, pra = map(np.concatenate, (xs, ys, gs, yts, prs))
        res = septum.segment(xa, ya, ga, prior_cell_id=pra, backend="cpu", n_threads=2)
        pr_cids = set(np.unique(res.cell_id[pra > 0]).tolist())
        found = 0
        for cid in nonuc:
            cm = yta == cid
            vals, cnts = np.unique(res.cell_id[cm][res.cell_id[cm] > 0], return_counts=True)
            best_f1 = max(
                (2.0 * float(k) / float(int(cm.sum()) + int(np.sum(res.cell_id == v)))
                 for v, k in zip(vals, cnts) if int(v) not in pr_cids),
                default=0.0,
            )
            if best_f1 >= 0.5:
                found += 1
        assert found >= min_found, f"spacing_fac={spacing_fac}: found {found}/{len(nonuc)} < {min_found}"


def test_sub_poisson_square_lattice_and_depth_preserving_null():
    """Hyper-uniform 5%-missing 2D square lattice and depth-preserving Poisson gene-share redraw return 0 cells."""
    import numpy as np
    import septum
    gx, gy = np.meshgrid(np.arange(100) * 2.0, np.arange(100) * 2.0)
    gx, gy = gx.ravel(), gy.ravel()
    rng = np.random.default_rng(5)
    km = rng.random(len(gx)) >= 0.05
    lx = np.repeat(gx[km], 2)
    ly = np.repeat(gy[km], 2)
    lg = rng.integers(0, 100, len(lx), dtype=np.int32)
    assert septum.segment(lx, ly, lg, backend="cpu", n_threads=2).n_cells == 0

    # Depth-preserving rising-depth null (1x -> 10x across x) with per-site Poisson counts
    ns = 12000
    sx = rng.uniform(0, 500, ns)
    sy = rng.uniform(0, 500, ns)
    depth = 1.0 + 9.0 * (sx / 500.0)
    ct = rng.poisson(depth)
    kp = ct > 0
    pg = np.arange(1, 101, dtype=float) ** (-1.1)
    pg /= pg.sum()
    assert septum.segment(
        sx[kp], sy[kp], rng.choice(100, int(kp.sum()), p=pg).astype(np.int32),
        weights=ct[kp].astype(float), backend="cpu", n_threads=2,
    ).n_cells == 0
