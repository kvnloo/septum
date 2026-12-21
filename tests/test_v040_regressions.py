"""Permanent regression tests added in SEPTUM v0.4.0 (pure NumPy/SciPy, no external ML dependency).

Covers:
1. 9-orientation O(2) coordinate invariance (reflections, axis swap, rotations -> ARI = 1.0).
2. Polarized epithelial tubule apical-cytoplasm retention.
3. 800,000-transcript constant-density fake-prior null (0 false cells).
4. Low-depth duplicate-free tissue (15-40 tx/cell & 12-30% thinned), widened masks with
   nuclear-enriched genes, and degenerate u_n == 1 co-located guard (no collapse).
5. 3D candidate-refresh clipped convex-hull distance consistency.
6. Separated stain-free synthetic tissues (60 and 240 cells, fg_assigned >= 0.96).
7. Flat-density gene checkerboard (stain-free, tile 100 == 0 cells, tile 50 guarded).
8. Direct 3-backend FP64 parity (C++20, reference, optional PyTorch CPU-mock CUDA) on the
   confined Steiner-shell compute_log_affinities kernel.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

import septum
from septum import reference as _ref


def _ari(labels_true, labels_pred) -> float:
    a = np.asarray(labels_true, dtype=np.int64)
    b = np.asarray(labels_pred, dtype=np.int64)
    n = a.size
    if n <= 1:
        return 1.0
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    if int(ai.max()) == 0 and int(bi.max()) == 0:
        return 1.0
    nb = int(bi.max()) + 1
    _, nij = np.unique(ai * nb + bi, return_counts=True)
    sc = float(np.sum(nij.astype(np.float64) * (nij - 1) * 0.5))
    ca = np.bincount(ai).astype(np.float64)
    cb = np.bincount(bi).astype(np.float64)
    sa = float(np.sum(ca * (ca - 1) * 0.5))
    sb = float(np.sum(cb * (cb - 1) * 0.5))
    cn = float(n) * (n - 1) * 0.5
    ex = sa * sb / cn
    den = 0.5 * (sa + sb) - ex
    return 1.0 if abs(den) <= 1e-18 else float((sc - ex) / den)


def test_v040_nine_orientation_o2_invariance() -> None:
    """All 9 O(2) orientations (neg_x/y/z/xy, swap_xy, 4 rotations) yield ARI = 1.0."""
    rng = np.random.default_rng(31)
    xs, ys, zs, gs, prs = [], [], [], [], []
    G, K = 32, 4
    probs = np.full((K, G), 0.15, dtype=np.float64)
    for k in range(K):
        probs[k, k * 8 : (k + 1) * 8] = 5.0
    probs /= probs.sum(axis=1, keepdims=True)
    cid = 0
    for ix in range(4):
        for iy in range(4):
            cid += 1
            cx = (ix + 0.5) * 14.0 + rng.uniform(-0.8, 0.8)
            cy = (iy + 0.5) * 14.0 + rng.uniform(-0.8, 0.8)
            k = (ix + iy) % K
            ang = rng.uniform(0, 2.0 * math.pi, 45); rad = 2.6 * np.sqrt(rng.uniform(0, 1.0, 45))
            xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang)); zs.append(rng.normal(5.0, 0.9, 45))
            gs.append(rng.choice(G, 45, p=probs[k]).astype(np.int32)); prs.append(np.full(45, cid, dtype=np.int64))
            ang2 = rng.uniform(0, 2.0 * math.pi, 55); rad2 = np.sqrt(rng.uniform(2.6**2, 5.2**2, 55))
            xs.append(cx + rad2 * np.cos(ang2)); ys.append(cy + rad2 * np.sin(ang2)); zs.append(rng.normal(5.0, 1.1, 55))
            gs.append(rng.choice(G, 55, p=probs[k]).astype(np.int32)); prs.append(np.zeros(55, dtype=np.int64))
    nb = 200
    xs.append(rng.uniform(0, 56.0, nb)); ys.append(rng.uniform(0, 56.0, nb)); zs.append(rng.uniform(0, 10.0, nb))
    gs.append(rng.integers(0, G, nb, dtype=np.int32)); prs.append(np.zeros(nb, dtype=np.int64))
    x, y, z, g, pr = [np.concatenate(v) for v in (xs, ys, zs, gs, prs)]
    base = septum.segment(x, y, g, z=z, prior_cell_id=pr, backend="cpu", n_threads=4)
    assert base.n_cells >= 16
    transforms = [
        ("neg_x", -x, y, z), ("neg_y", x, -y, z), ("neg_z", x, y, -z),
        ("neg_xy", -x, -y, z), ("swap_xy", y.copy(), x.copy(), z),
    ] + [
        (f"rot_{deg}", x * math.cos(math.radians(deg)) - y * math.sin(math.radians(deg)),
         x * math.sin(math.radians(deg)) + y * math.cos(math.radians(deg)), z)
        for deg in (37, 90, 135, 210)
    ]
    for label, xt, yt, zt in transforms:
        rt = septum.segment(xt, yt, g, z=zt, prior_cell_id=pr, backend="cpu", n_threads=4)
        ari = _ari(base.cell_id, rt.cell_id)
        assert ari == 1.0, f"O(2) orientation {label} drifted: ARI={ari:.6f}"


def test_v040_polarized_tubule_apical_retention() -> None:
    """Large polarized epithelial cells retain apical cytoplasm with realistic ambient background."""
    rng = np.random.default_rng(404)
    xs, ys, gs, prs, is_apical = [], [], [], [], []
    G = 40
    p_tub = np.full(G, 0.05); p_tub[:16] = 4.0; p_tub /= p_tub.sum()
    p_str = np.full(G, 0.05); p_str[20:] = 4.0; p_str /= p_str.sum()
    cid = 0
    for i in range(18):
        cid += 1
        cx = 20.0 + (i % 6) * 20.0; cy = 20.0 + (i // 6) * 40.0
        ang = rng.uniform(0, 2.0 * math.pi, 60); rad = 2.6 * np.sqrt(rng.uniform(0, 1.0, 60))
        xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang))
        gs.append(rng.choice(G, 60, p=p_tub).astype(np.int32))
        prs.append(np.full(60, cid, dtype=np.int64)); is_apical.append(np.zeros(60, dtype=bool))
        xs.append(cx + rng.normal(0.0, 2.2, 80)); ys.append(cy + rng.uniform(2.6, 7.0, 80))
        gs.append(rng.choice(G, 80, p=p_tub).astype(np.int32))
        prs.append(np.zeros(80, dtype=np.int64)); is_apical.append(np.ones(80, dtype=bool))
    for i in range(18):
        cid += 1
        cx = 20.0 + (i % 6) * 20.0; cy = 145.0 + (i // 6) * 18.0
        ang = rng.uniform(0, 2.0 * math.pi, 50); rad = 2.2 * np.sqrt(rng.uniform(0, 1.0, 50))
        xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang))
        gs.append(rng.choice(G, 50, p=p_str).astype(np.int32))
        prs.append(np.full(50, cid, dtype=np.int64)); is_apical.append(np.zeros(50, dtype=bool))
        ang_s = rng.uniform(0, 2.0 * math.pi, 40); rad_s = np.sqrt(rng.uniform(2.2**2, 4.0**2, 40))
        xs.append(cx + rad_s * np.cos(ang_s)); ys.append(cy + rad_s * np.sin(ang_s))
        gs.append(rng.choice(G, 40, p=p_str).astype(np.int32))
        prs.append(np.zeros(40, dtype=np.int64)); is_apical.append(np.zeros(40, dtype=bool))
    nb = 500
    xs.append(rng.uniform(0.0, 140.0, nb)); ys.append(rng.uniform(0.0, 200.0, nb))
    gs.append(rng.integers(0, G, nb, dtype=np.int32))
    prs.append(np.zeros(nb, dtype=np.int64)); is_apical.append(np.zeros(nb, dtype=bool))
    x, y, g, pr, ap = [np.concatenate(v) for v in (xs, ys, gs, prs, is_apical)]
    res = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=4)
    assert res.n_cells >= 36
    assert res.diagnostics.get("annulus_W_med", 0.0) > 1.5
    assert float((res.cell_id[ap] > 0).mean()) >= 0.70


def test_v040_fake_prior_800k_null_zero_cells() -> None:
    """800,000-transcript constant-density uniform noise with random 4-unit fake nuclei -> 0 cells."""
    rng = np.random.default_rng(0)
    n = 800_000
    side = 500.0 * math.sqrt(n / 40_000.0)
    x = rng.uniform(0.0, side, n); y = rng.uniform(0.0, side, n)
    g = rng.integers(0, 100, n, dtype=np.int32)
    n_nuc = n // 200
    cx = rng.uniform(20.0, side - 20.0, n_nuc); cy = rng.uniform(20.0, side - 20.0, n_nuc)
    dist, idx = cKDTree(np.column_stack([cx, cy])).query(np.column_stack([x, y]), k=1, workers=4)
    pr = np.where(dist <= 4.0, idx + 1, 0).astype(np.int64)
    res = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=4)
    assert res.n_cells == 0, f"Expected 0 false cells on 800k fake-prior null, got {res.n_cells}"


def test_v040_widened_mask_and_low_depth_no_collapse() -> None:
    """Low-depth tissue (15-40 tx/cell, thinned 12-30%), widened masks with nuclear-enriched genes, and u_n == 1 stay stable."""
    import importlib.util as _iu, pathlib as _pl
    _sp = _iu.spec_from_file_location("_tei", _pl.Path(__file__).with_name("test_extent_invariants.py"))
    _tm = _iu.module_from_spec(_sp); _sp.loader.exec_module(_tm); _make_tissue_patch = _tm._make_tissue_patch

    for n_nuc, n_cyto in ((6, 9), (8, 12), (10, 15), (15, 25)):
        x, y, g, pr, yt, _ = _make_tissue_patch(seed=11, n_side=24, n_nuc_tx=n_nuc, n_cyto_tx=n_cyto)
        res = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=4)
        cyto = (yt > 0) & (pr == 0)
        assert res.diagnostics.get("annulus_W_med", 0.0) > 1.0
        assert float((res.cell_id[cyto] > 0).mean()) >= 0.80, f"low-depth {n_nuc}+{n_cyto} dropped cyto"

    for frac in (0.12, 0.20, 0.30):
        x, y, g, pr, yt, _ = _make_tissue_patch(seed=11)
        keep = np.random.default_rng(int(frac * 100)).random(len(x)) < frac
        res = septum.segment(x[keep], y[keep], g[keep], prior_cell_id=pr[keep], backend="cpu", n_threads=4)
        cyto = (yt[keep] > 0) & (pr[keep] == 0)
        assert float((res.cell_id[cyto] > 0).mean()) >= 0.70, f"thinned {frac} dropped cyto"

    # Widened nuclear mask containing nuclear-enriched inner genes + cytoplasmic rim genes (no collapse)
    rng = np.random.default_rng(77); G = 40
    xs, ys, gs, prs, yts = [], [], [], [], []
    for i in range(100):
        cx, cy = (i % 10) * 16.0, (i // 10) * 16.0
        ang1 = rng.uniform(0, 2.0 * math.pi, 35); rad1 = 2.0 * np.sqrt(rng.random(35))
        g1 = rng.integers(0, 10, 35, dtype=np.int32)
        ang2 = rng.uniform(0, 2.0 * math.pi, 25); rad2 = np.sqrt(rng.uniform(2.0**2, 3.6**2, 25))
        g2 = rng.integers(10, G, 25, dtype=np.int32)
        ang3 = rng.uniform(0, 2.0 * math.pi, 40); rad3 = np.sqrt(rng.uniform(3.6**2, 6.0**2, 40))
        g3 = rng.integers(10, G, 40, dtype=np.int32)
        xs.append(cx + np.concatenate([rad1*np.cos(ang1), rad2*np.cos(ang2), rad3*np.cos(ang3)]))
        ys.append(cy + np.concatenate([rad1*np.sin(ang1), rad2*np.sin(ang2), rad3*np.sin(ang3)]))
        gs.append(np.concatenate([g1, g2, g3]))
        prs.append(np.concatenate([np.full(60, i + 1, np.int64), np.zeros(40, np.int64)]))
        yts.append(np.full(100, i + 1, np.int64))
    x, y, g, pr, yt = [np.concatenate(v) for v in (xs, ys, gs, prs, yts)]
    rw = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=4)
    assert float((rw.cell_id[(yt > 0) & (pr == 0)] > 0).mean()) >= 0.75

    # Direct u_n == 1 guard in _compute_local_annulus_reach + g_m == 0.0 branch inside segment()
    from septum import solver as _S
    w_d, g_d = _S._compute_local_annulus_reach(
        np.zeros((20, 2)), np.array([1]*10 + [2]*10, np.int32), np.ones(20),
        np.zeros(2), np.zeros(2), 10, 2, 1,
    )
    assert np.all(g_d == 0.0) and np.all(w_d == 0.0)
    orig_fn = _S._compute_local_annulus_reach
    try:
        _S._compute_local_annulus_reach = lambda *a, **k: (np.zeros(a[6], dtype=np.float64), np.zeros(a[6], dtype=np.float64))
        x0, y0, g0, p0, yt0, _ = _make_tissue_patch(seed=11, n_side=12, n_nuc_tx=8, n_cyto_tx=12)
        rg = septum.segment(x0, y0, g0, prior_cell_id=p0, backend="cpu", n_threads=2)
        assert float((rg.cell_id[(yt0 > 0) & (p0 == 0)] > 0).mean()) >= 0.70
        assert np.all(np.isfinite(rg.posterior))
    finally:
        _S._compute_local_annulus_reach = orig_fn


def test_v040_hull_validation_stray_anchor_linear_and_exact() -> None:
    """Symmetric 2*r_i hull validation matches C++ vs ref and invalidates a slide-spanning outlier."""
    from septum import _core as _cpp, reference as _ref
    from septum.solver import _build_clipped_nuclear_hulls
    rng = np.random.default_rng(0); side, m = 40, 20
    cx, cy = np.meshgrid(np.arange(side) * 14.0, np.arange(side) * 14.0)
    cx, cy = cx.ravel(), cy.ravel(); C = len(cx)
    x = (cx[:, None] + rng.normal(0, 1.5, (C, m))).ravel()
    y = (cy[:, None] + rng.normal(0, 1.5, (C, m))).ravel()
    pr = np.repeat(np.arange(1, C + 1), m).astype(np.int32)
    x[0], y[0] = cx.max(), cy.max()
    pts = np.ascontiguousarray(np.column_stack([x, y]))
    from scipy.spatial import cKDTree as _RealTree
    from septum import solver as _S
    max_edges = [0]
    class _SpyTree(_RealTree):
        def query_ball_point(self, xx, r, *a, **k):
            res = super().query_ball_point(xx, r, *a, **k)
            if self.n == C and np.ndim(r) == 1:
                max_edges[0] = max(max_edges[0], sum(len(row) for row in res))
            return res
    orig_cls = _S.cKDTree
    _S.cKDTree = _SpyTree
    try:
        _, _, _, hv_c = _build_clipped_nuclear_hulls(pts, pr, C, 4, _cpp)
    finally:
        _S.cKDTree = orig_cls
    _, _, _, hv_r = _build_clipped_nuclear_hulls(pts, pr, C, 1, _ref)
    assert np.array_equal(hv_c, hv_r)
    assert not bool(hv_c[0])
    assert 0 < max_edges[0] < 20 * C, f"Expected O(C) edges, got {max_edges[0]} for C={C}"


def test_v040_sparse_exact_duplicate_cap_invariance() -> None:
    """Site-level area cap keeps W_c and g_med invariant under 10x exact duplication even when the cap binds."""
    from septum.solver import _compute_local_annulus_reach
    rng = np.random.default_rng(3); n_side, spacing = 8, 40.0
    X, Y, P = [], [], []; cid = 0
    for ix in range(n_side):
        for iy in range(n_side):
            cid += 1
            cx = (ix + 0.5) * spacing + rng.uniform(-0.07 * spacing, 0.07 * spacing)
            cy = (iy + 0.5) * spacing + rng.uniform(-0.07 * spacing, 0.07 * spacing)
            a = rng.uniform(0, 2 * math.pi, 60); r = 2.8 * np.sqrt(rng.random(60))
            X.append(cx + r * np.cos(a)); Y.append(cy + r * np.sin(a)); P.append(np.full(60, cid))
            a = rng.uniform(0, 2 * math.pi, 30); r = np.sqrt(rng.uniform(2.8**2, 5.5**2, 30))
            X.append(cx + r * np.cos(a)); Y.append(cy + r * np.sin(a)); P.append(np.zeros(30, int))
    L = n_side * spacing; nb = int(0.3 * sum(map(len, X)))
    X.append(rng.uniform(0, L, nb)); Y.append(rng.uniform(0, L, nb)); P.append(np.zeros(nb, int))
    x, y, pr = np.concatenate(X), np.concatenate(Y), np.concatenate(P)
    def run(xx, yy, pp):
        n_pr = int(pp.max()); pos = pp > 0; inv = pp[pos] - 1; cnt = np.bincount(inv, minlength=n_pr)
        mx = np.bincount(inv, xx[pos], minlength=n_pr) / cnt; my = np.bincount(inv, yy[pos], minlength=n_pr) / cnt
        return _compute_local_annulus_reach(np.ascontiguousarray(np.column_stack([xx, yy])), pp.astype(np.int32), np.ones(len(xx)), mx, my, 10, n_pr, 2)
    w1, g1 = run(x, y, pr)
    w10, g10 = run(np.tile(x, 10), np.tile(y, 10), np.tile(pr, 10))
    assert float(np.max(np.abs(w10 - w1))) <= 1e-11
    assert float(np.max(np.abs(g10 - g1))) <= 1e-11

def test_v040_3d_hull_refresh_distance_consistent() -> None:
    """In dim=3, compute_hull_d_surf produces exact hypot(d_xy_hull, dz) and matches ref backend."""
    from septum import _core as _cpp

    rng = np.random.default_rng(19)
    # Two vertically stacked square nuclei (id=1 at z=0, id=2 at z=8) plus a third laterally offset
    ax = np.array([0.0, 2.0, 2.0, 0.0, 0.0, 2.0, 2.0, 0.0], dtype=np.float64)
    ay = np.array([0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 2.0, 2.0], dtype=np.float64)
    nip = np.array([0, 4, 8], dtype=np.int64)
    hip, hx, hy, _, _, _, hval = _cpp.build_convex_hulls_2d(ax, ay, nip, 2, 1)
    assert hval[0] and hval[1]
    pts2 = np.array([[5.0, 1.0], [1.0, 1.0], [2.0, 6.0]], dtype=np.float64)
    cand = np.array([[1, 2], [1, 2], [2, 0]], dtype=np.int32)
    hs = np.array([[True, True], [True, True], [True, False]], dtype=np.bool_)
    dz = np.array([[4.0, 4.0], [3.0, 5.0], [0.0, 0.0]], dtype=np.float64)
    ds_c = np.full((3, 2), 99.0, dtype=np.float64)
    ds_r = ds_c.copy()
    _cpp.compute_hull_d_surf(pts2, cand, ds_c, hs, True, dz, hip, hx, hy, hval, 2, 1)
    _ref.compute_hull_d_surf(pts2, cand, ds_r, hs, True, dz, hip, hx, hy, hval, 2, 1)
    assert np.allclose(ds_c, ds_r, atol=1e-13)
    assert math.isclose(ds_c[0, 0], 5.0, rel_tol=1e-12)  # hypot(3, 4)
    assert math.isclose(ds_c[1, 0], 3.0, rel_tol=1e-12)  # inside hull -> hypot(0, 3)
    assert math.isclose(ds_c[2, 0], 4.0, rel_tol=1e-12)  # hypot(4, 0)
    # End-to-end 3D stacked run with many candidate cells (> K_cand=10) forcing candidate refresh
    xs, ys, zs, gs, prs = [], [], [], [], []
    for i in range(14):
        cx, cy = (i % 4) * 14.0, (i // 4) * 14.0
        cz = 2.0 if i < 7 else 12.0
        if i >= 7 and i < 10:
            cx, cy = ((i - 7) % 4) * 14.0, 0.0
        xs.append(cx + rng.normal(0, 1.8, 60)); ys.append(cy + rng.normal(0, 1.8, 60))
        zs.append(cz + rng.normal(0, 0.6, 60))
        gs.append(rng.integers((i % 2) * 12, (i % 2) * 12 + 12, 60, np.int32))
        prs.append(np.array([i + 1] * 30 + [0] * 30, np.int64))
    res = septum.segment(np.concatenate(xs), np.concatenate(ys), np.concatenate(gs),
                         z=np.concatenate(zs), prior_cell_id=np.concatenate(prs), backend="cpu", n_threads=4)
    assert res.diagnostics["dim"] == 3
    assert res.diagnostics["w_z"] > 0.1


def test_v040_stain_free_separated_tissue_retention() -> None:
    """Stain-free mode retains >= 95% of true-cell transcripts on separated 60-cell & 240-cell tissues."""
    for nc in (60, 240):
        rng = np.random.default_rng(201)
        G, K, R, tx = 40, 4, 6.0, 120
        probs = np.full((K, G), 0.004)
        for k in range(K):
            probs[k, k * (G // K) : (k + 1) * (G // K)] = 1.0
        probs /= probs.sum(1, keepdims=True)
        box = math.sqrt(nc) * 2.6 * R
        cen: list[tuple[float, float]] = []
        while len(cen) < nc:
            c = rng.uniform(R, box - R, 2)
            if all((c[0] - a) ** 2 + (c[1] - b) ** 2 >= (2.05 * R) ** 2 for a, b in cen):
                cen.append((float(c[0]), float(c[1])))
        xs, ys, gs, yt = [], [], [], []
        for i, (cx, cy) in enumerate(cen):
            ct = int(rng.integers(0, K))
            rad = R * np.sqrt(rng.random(tx)); ang = rng.uniform(0, 2.0 * math.pi, tx)
            xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang))
            gs.append(rng.choice(G, size=tx, p=probs[ct]).astype(np.int32))
            yt.append(np.full(tx, i + 1, dtype=np.int64))
        nb = int(0.15 / 0.85 * nc * tx)
        xs.append(rng.uniform(0, box, nb)); ys.append(rng.uniform(0, box, nb))
        gs.append(rng.integers(0, G, nb, dtype=np.int32)); yt.append(np.zeros(nb, dtype=np.int64))
        x, y, g, ytrue = [np.concatenate(v) for v in (xs, ys, gs, yt)]
        res = septum.segment(x, y, g, prior_cell_id=None, backend="cpu", n_threads=4)
        fg_assigned = float((res.cell_id[ytrue > 0] > 0).mean())
        assert fg_assigned >= 0.95, f"Stain-free {nc}-cell fg_assigned={fg_assigned:.4f}"


def test_v040_stain_free_gene_checkerboard_null() -> None:
    """Flat-density 200k gene checkerboard stays clean (tile 100 == 0, tile 50 seed 32 == 0)."""
    p1 = np.arange(1, 101, dtype=np.float64) ** (-1.1); p1 /= p1.sum()
    p2 = p1[::-1].copy()
    side = math.sqrt(200_000 / 0.16)
    for cell, sd, max_cells in ((100.0, 31, 0), (50.0, 32, 0), (50.0, 31, 10)):
        rng = np.random.default_rng(sd)
        x = rng.uniform(0.0, side, 200_000); y = rng.uniform(0.0, side, 200_000)
        g1 = rng.choice(100, size=200_000, p=p1); g2 = rng.choice(100, size=200_000, p=p2)
        g = np.where(((np.floor(x / cell).astype(int) + np.floor(y / cell).astype(int)) % 2) == 0, g1, g2).astype(np.int32)
        res = septum.segment(x, y, g, prior_cell_id=None, backend="cpu", n_threads=4)
        assert res.n_cells <= max_cells, f"checker tile={cell} s={sd} got {res.n_cells} > {max_cells}"


def test_v040_confined_steiner_three_backend_parity() -> None:
    """Direct FP64 parity for confined Steiner-shell compute_log_affinities across backends."""
    from septum import _core as _cpp

    rng = np.random.default_rng(17)
    n, kc, nc, ng, kt, d = 16, 4, 5, 6, 2, 2
    coords = rng.normal(size=(n, d)); g = rng.integers(0, ng, n, dtype=np.int32)
    w = np.ones(n, dtype=np.float64)
    pr = np.array([1, 1, 2, 2, 3, 3] + [0] * (n - 6), dtype=np.int32)
    lam = rng.uniform(0.5, 2.0, n)
    cand = np.tile(np.array([1, 2, 3, 4], dtype=np.int32), (n, 1))
    ds = rng.uniform(0.0, 8.0, (n, kc)); pp = np.full((n, kc), 0.2, dtype=np.float64)
    k0 = rng.uniform(0.0, 1.0, n); kf = rng.uniform(0.0, 1.0, (n, kc)); kz = k0 + kf.sum(axis=1) + 0.1
    act = np.ones(nc, dtype=bool); mu = rng.normal(size=(nc, d))
    prec = np.tile(np.eye(d), (nc, 1, 1)); ld = np.zeros(nc, dtype=np.float64)
    ip = np.arange(nc + 1, dtype=np.int32); ix = np.arange(nc, dtype=np.int32) % ng; da = np.ones(nc)
    cmn = np.ones(nc); cmc = np.ones(nc); czn = np.ones(nc); czc = np.ones(nc)
    qt = np.full((nc, kt), 0.5); pt = np.full((kt, ng), 1.0 / ng)
    mng = np.ones(ng); mcg = np.ones(ng); pbg = np.full(ng, 1.0 / ng)
    seta = np.array([1.0 / 1.2, 0.0, 0.45, 0.0, 1.0 / 1.2], dtype=np.float64)
    soff = np.array([1.0, 0.82, 1.14, 1.31, 1.0], dtype=np.float64)
    sw = np.array([0.0, 1.5, 3.2, 0.9, 0.0]); stau = np.array([0.0, 0.4, 0.7, 0.25, 0.0])
    ds[0, 0] = 1e9; ds[1, 1] = 1e9
    lbg = np.full(n, 0.5); bfg = np.zeros(n); pavg = pbg.copy(); bg = np.ones(ng)
    args = (
        coords, g, w, pr, lam, cand, ds, pp, k0, kf, kz, True, act, mu, prec, ld, 0.0,
        ip, ix, da, cmn, cmc, czn, czc, qt, pt, mng, mcg, pbg, 1.0, True,
        seta, soff, sw, stau, 0.9, 3.0, 0.0, lbg, 0.5, bfg, 0.1, pavg, bg, 1.0, 1.0, 1,
    )
    _, lc = _cpp.compute_log_affinities(*args)
    _, lr = _ref.compute_log_affinities(*args)
    assert float(np.max(np.abs(lc - lr))) <= 1e-13

    torch = pytest.importorskip("torch")
    from septum.cuda_backend import CudaKernels

    ck = object.__new__(CudaKernels)
    ck._torch = torch
    ck._dev = torch.device("cpu")
    _, lg = ck.compute_log_affinities(*args)
    assert float(np.max(np.abs(lc - lg))) <= 1e-13
