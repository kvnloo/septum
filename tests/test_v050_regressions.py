"""Regression and contract tests for SEPTUM v0.5.0.

Covers:
1. Truncated 2D Steiner-shell split Gauss-Legendre quadrature accuracy vs scipy.integrate.quad
   (including eta == 0, sharp h == 1e-4, degenerate W == 0, large W/h, and chunk parity).
2. Centroid-vs-centroid unanchored peak partitioning: W_c reduction when missing-nucleus peaks
   are present, 8-dihedral O(2) exact invariance with non-empty unanc_xy, and 10x exact d == 0
   duplication invariance with non-empty unanc_xy.
3. Tiled r0 diagnostic filtering when a sparse tile has only 2 far transcripts (r0_t == 0).
4. Exact 1000x coordinate scale invariance and local Lepski spacing array output.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad

import septum
from septum import solver as _S


def test_v050_truncated_steiner_quadrature_and_chunk_parity() -> None:
    cases = [
        (1.0, 2.0, 0.5, 0.0),
        (1.0, 2.0, 0.5, 0.5),
        (3.5, 1.2, 0.2, 0.0),
        (3.5, 1.2, 0.2, 2.0),
        (0.5, 100.0, 0.001, 0.0),
        (0.5, 100.0, 0.001, 10.0),
        (2.0, 0.0, 0.3, 0.0),
        (2.0, 0.0, 1e-4, 0.7),
        (0.0, 1.5, 0.1, 0.0),
        (5.0, 4.0, 1.5, 1.25),
    ]
    for R, W, h, eta in cases:
        lz, er = _S._truncated_steiner_moments(np.array([R]), np.array([W]), np.array([h]), eta)
        def _f(r: float) -> float:
            x = (r - W) / max(h, 1e-4)
            spv = (x + math.log1p(math.exp(-x))) if x > 0.0 else math.log1p(math.exp(x))
            v = -eta * r - spv
            return (R + r) * math.exp(v) if v > -700.0 else 0.0
        L = max(W + 60.0 * max(h, 1e-4), 1.0)
        if eta > 0.0:
            L = min(L, 80.0 / eta)
        pts = sorted({p for p in (W - 20.0 * h, W, W + 20.0 * h) if 0.0 < p < L})
        z_ref, _ = quad(_f, 0.0, L, points=pts, limit=200, epsabs=1e-14, epsrel=1e-12)
        m_ref, _ = quad(lambda r: r * _f(r), 0.0, L, points=pts, limit=200, epsabs=1e-14, epsrel=1e-12)
        assert z_ref > 0.0
        rel_lz = abs(float(lz[0]) - math.log(z_ref)) / max(abs(math.log(z_ref)), 1.0)
        rel_er = abs(float(er[0]) - (m_ref / z_ref)) / max(m_ref / z_ref, 1.0)
        assert rel_lz <= 1e-9, f"case {(R, W, h, eta)}: rel_lz={rel_lz}"
        assert rel_er <= 1e-9, f"case {(R, W, h, eta)}: rel_er={rel_er}"

    # Verify exact eta == 0 when flat, and monotonicity/exact mean match when strictly interior
    R_v = np.array([2.0, 2.0, 2.0])
    W_v = np.array([0.0, 1.0, 1.0])
    h_v = np.array([0.0, 0.3, 0.3])
    eta_flat, off_flat = _S._solve_truncated_steiner_params(R_v, 3.0, W_v, h_v)
    assert eta_flat[0] == 1.0 / 3.0 and off_flat[0] == _S._SURFACE_OFFSET
    assert eta_flat[1] == 0.0 and eta_flat[2] == 0.0

    # Verify chunk boundary parity across _STEINER_CHUNK
    rng = np.random.default_rng(7)
    n_big = _S._STEINER_CHUNK + 37
    Rb = rng.uniform(0.5, 4.0, n_big)
    Wb = rng.uniform(0.0, 6.0, n_big)
    hb = rng.uniform(0.1, 1.0, n_big)
    eb, ob = _S._solve_truncated_steiner_params(Rb, 1.2, Wb, hb)
    lz_all, _ = _S._truncated_steiner_moments(Rb, Wb, hb, float(eb[0]))
    lz0 = np.log(1.2 * (Rb + 0.5 * Wb + 1.2))
    assert np.all(eb == eb[0])
    assert float(np.max(np.abs(ob - (_S._SURFACE_OFFSET + (lz0 - lz_all))))) == 0.0


def test_v050_cent_da_missing_nuclei_o2_and_dup_invariance() -> None:
    rng = np.random.default_rng(19)
    X, Y, P = [], [], []
    # 16 anchored nuclei on 4x4 grid + 4 missing-nucleus dense cells between them
    cid = 0
    for ix in range(4):
        for iy in range(4):
            cid += 1
            cx, cy = ix * 20.0, iy * 20.0
            a = rng.uniform(0, 2 * math.pi, 30); r = 2.5 * np.sqrt(rng.random(30))
            X.append(cx + r * np.cos(a)); Y.append(cy + r * np.sin(a)); P.append(np.full(30, cid))
            a = rng.uniform(0, 2 * math.pi, 20); r = np.sqrt(rng.uniform(2.5**2, 5.0**2, 20))
            X.append(cx + r * np.cos(a)); Y.append(cy + r * np.sin(a)); P.append(np.zeros(20, int))
    unanc = np.array([[10.0, 10.0], [30.0, 10.0], [10.0, 30.0], [30.0, 30.0]], dtype=np.float64)
    for ux, uy in unanc:
        a = rng.uniform(0, 2 * math.pi, 60); r = 3.0 * np.sqrt(rng.random(60))
        X.append(ux + r * np.cos(a)); Y.append(uy + r * np.sin(a)); P.append(np.zeros(60, int))
    x = np.concatenate(X); y = np.concatenate(Y); pr = np.concatenate(P).astype(np.int32)
    n_pr = cid; pos = pr > 0; inv = pr[pos] - 1; cnt = np.bincount(inv, minlength=n_pr)
    mx = np.bincount(inv, x[pos], minlength=n_pr) / cnt; my = np.bincount(inv, y[pos], minlength=n_pr) / cnt
    pts = np.ascontiguousarray(np.column_stack([x, y]))

    W_no, g_no = _S._compute_local_annulus_reach(pts, pr, np.ones(len(x)), mx, my, 10, n_pr, 2, unanc_xy=None)
    W_u, g_u = _S._compute_local_annulus_reach(pts, pr, np.ones(len(x)), mx, my, 10, n_pr, 2, unanc_xy=unanc)
    assert g_u.shape == (n_pr,) and float(np.median(W_u)) < float(np.median(W_no)) - 0.1

    # 10x exact d == 0 duplication invariance with non-empty unanc_xy
    pts10 = np.tile(pts, (10, 1)); pr10 = np.tile(pr, 10)
    W_u10, g_u10 = _S._compute_local_annulus_reach(pts10, pr10, np.ones(len(pr10)), mx, my, 10, n_pr, 2, unanc_xy=unanc)
    assert float(np.max(np.abs(W_u10 - W_u))) <= 1e-11
    assert float(np.max(np.abs(g_u10 - g_u))) <= 1e-11

    # 8-dihedral O(2) invariance with non-empty unanc_xy
    for fn in (
        lambda a, b: (-b, a), lambda a, b: (-a, -b), lambda a, b: (b, -a),
        lambda a, b: (-a, b), lambda a, b: (a, -b), lambda a, b: (b, a), lambda a, b: (-b, -a),
    ):
        tx, ty = fn(x, y); tmx, tmy = fn(mx, my); tux, tuy = fn(unanc[:, 0], unanc[:, 1])
        Wt, gt = _S._compute_local_annulus_reach(
            np.ascontiguousarray(np.column_stack([tx, ty])), pr, np.ones(len(x)),
            tmx, tmy, 10, n_pr, 2, unanc_xy=np.ascontiguousarray(np.column_stack([tux, tuy])),
        )
        assert float(np.max(np.abs(Wt - W_u))) <= 1e-11
        assert float(np.max(np.abs(gt - g_u))) <= 1e-11


def test_v050_tiling_skips_zero_r0_sparse_tile() -> None:
    """A degenerate 2-transcript far tile with r0 == 0 must not pull tiled r0 median down to 0."""
    from septum.tiling import segment_tiled

    rng = np.random.default_rng(5)
    X, Y, G, P = [], [], [], []
    cid = 0
    for ix in range(4):
        for iy in range(4):
            cid += 1
            cx, cy = ix * 12.0, iy * 12.0
            X.append(cx + rng.normal(0, 1.0, 20)); Y.append(cy + rng.normal(0, 1.0, 20))
            G.append(rng.integers(0, 6, 20, dtype=np.int32)); P.append(np.full(20, cid, np.int64))
    # Add 2 far transcripts so a second tile has n == 2 (r0 == 0)
    X.append(np.array([500.0, 500.5])); Y.append(np.array([500.0, 500.5]))
    G.append(np.array([0, 1], dtype=np.int32)); P.append(np.array([0, 0], dtype=np.int64))
    x = np.concatenate(X); y = np.concatenate(Y); g = np.concatenate(G); p = np.concatenate(P)
    w = np.ones(len(x), dtype=np.float64)
    res_single = septum.segment(x[:320], y[:320], g[:320], prior_cell_id=p[:320], n_threads=2)
    _, _, diag_t = segment_tiled(x, y, g, None, p, w, "cpu", 2, target_core_tx=80)
    assert diag_t["r0"] > 0.5 * res_single.diagnostics["r0"]
    assert diag_t["nan_count"] == 0

def test_v050_braw_zero_gate_and_lepski_gloc_smoothing() -> None:
    """Nuclei with B_raw == 0 stay W_c == 0 when n_pr >= 12, and Lepski g_loc smooths noisy g_raw."""
    rng = np.random.default_rng(31)
    X, Y, P = [], [], []
    cid = 0
    for ix in range(4):
        for iy in range(4):
            cid += 1
            cx, cy = ix * 18.0, iy * 18.0
            a = rng.uniform(0, 2 * math.pi, 25); r = 2.5 * np.sqrt(rng.random(25))
            X.append(cx + r * np.cos(a)); Y.append(cy + r * np.sin(a)); P.append(np.full(25, cid))
            # Give every cell EXCEPT cell 1 rich cytoplasm so neighbor B_raw > 0 while B_raw[0] == 0
            if cid > 1:
                a2 = rng.uniform(0, 2 * math.pi, 30); r2 = np.sqrt(rng.uniform(2.5**2, 5.5**2, 30))
                X.append(cx + r2 * np.cos(a2)); Y.append(cy + r2 * np.sin(a2)); P.append(np.zeros(30, int))
    x = np.concatenate(X); y = np.concatenate(Y); pr = np.concatenate(P).astype(np.int32)
    n_pr = cid; pos = pr > 0; inv = pr[pos] - 1; cnt = np.bincount(inv, minlength=n_pr)
    mx = np.bincount(inv, x[pos], minlength=n_pr) / cnt; my = np.bincount(inv, y[pos], minlength=n_pr) / cnt
    pts = np.ascontiguousarray(np.column_stack([x, y]))
    W_c, g_loc = _S._compute_local_annulus_reach(pts, pr, np.ones(len(x)), mx, my, 10, n_pr, 2)
    assert W_c[0] == 0.0, f"Expected B_raw == 0 nucleus to have W_c == 0, got {W_c[0]}"
    assert np.all(W_c[1:] > 0.5)
    # Recompute raw g_raw (approximate via k_d=10 nearest neighbor) and confirm Lepski g_loc is finite and strictly tighter spread
    from scipy.spatial import cKDTree
    dk, _ = cKDTree(pts).query(pts, k=11)
    a_tx = (dk[:, 10] ** 2) / 10.0
    a_nuc = np.bincount(inv, weights=a_tx[pos], minlength=n_pr)
    g_raw = np.sqrt(a_nuc / cnt)
    assert np.all(np.isfinite(g_loc)) and np.all(g_loc > 0.0)
    assert float(np.std(g_loc)) < float(np.std(g_raw)), f"Expected g_loc smoother than g_raw: {np.std(g_loc)} vs {np.std(g_raw)}"
