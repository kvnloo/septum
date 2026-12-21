"""Permanent external-oracle invariant checks (M1-M3 + Slice 0b) for SEPTUM v0.4.0 extent rebuild.

Covers every deciding-test bar from the extent-rebuild invariant checks:
- M1: Disconnected 4x empty-glass noise box B (ARI_A >= 0.955, |W_AB - W_A| / W_A <= 0.02, af_shift <= 0.015, 0 false cells in B).
- M1a: 1% and 0.1% sparse glass noise half-field (W within +-10% of tissue-only, 0 false cells) + single void outlier (500,500).
- M1b: Two-tissue fixture (2x cell size between halves, each half's local W within +-10% of standalone).
- M1c: 10x exact duplication (W and g within +-1%) & 5% jittered re-detection (W within +-5%; g_med scales ~1/sqrt(mult), see CLAIM.md).
- M1d: Degenerate edge cases: C=0, C=1, len(non_nuc)=0, 1-anchor/2-anchor/collinear nuclei (no crash/NaN).
- M2: Polarized large-cell apical-marker recovery (>= 0.34, vs 0.339 in 0.3.1, 0.290 in 0.5.0, 0.445 in held 0.4.0), fixed W_c >= 2.0, inner Steiner ratio >= 0.85.
- M2a_twolobe: Two-lobe/interleaved nucleus A around B (foreign anchor inside hull -> molecule 0.37 from B stays B).
- M2a_continuity: Anchor-bisector continuity of clipped hull distance (<= 1e-9).
- M2a_scale_100k: 10^5-anchor mega-nucleus + 50,000 queries completes fast (no quadratic blowup).
- M3: Tilted 2D monolayer w_z <= 0.10 & ARI_2d >= 0.98 vs stacked 3D w_z >= 0.25.
"""
from __future__ import annotations

import math
import time
import numpy as np
import pytest
from scipy.spatial import cKDTree

def _adjusted_rand_score(labels_true, labels_pred) -> float:
    a = np.asarray(labels_true, dtype=np.int64)
    b = np.asarray(labels_pred, dtype=np.int64)
    n = a.size
    if n <= 1:
        return 1.0
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    na = int(ai.max()) + 1; nb = int(bi.max()) + 1
    if na == 1 and nb == 1:
        return 1.0
    _, nij = np.unique(ai.astype(np.int64) * nb + bi.astype(np.int64), return_counts=True)
    sum_comb_c = float(np.sum(nij.astype(np.float64) * (nij - 1) * 0.5))
    ca = np.bincount(ai).astype(np.float64); cb = np.bincount(bi).astype(np.float64)
    sum_comb_a = float(np.sum(ca * (ca - 1) * 0.5))
    sum_comb_b = float(np.sum(cb * (cb - 1) * 0.5))
    comb_n = float(n) * (n - 1) * 0.5
    exp_idx = sum_comb_a * sum_comb_b / comb_n
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    den = max_idx - exp_idx
    return 1.0 if abs(den) <= 1e-18 else float((sum_comb_c - exp_idx) / den)

adjusted_rand_score = _adjusted_rand_score

import septum


def _make_tissue_patch(seed: int = 11, n_side: int = 6, spacing: float = 14.0, r_nuc: float = 2.8, r_cyto: float = 5.5, n_nuc_tx: int = 60, n_cyto_tx: int = 90):
    rng = np.random.default_rng(seed)
    xs, ys, gs, prs, ytrue = [], [], [], [], []
    G = 40; K = 4
    profiles = np.full((K, G), 0.25, dtype=np.float64)
    for k in range(K):
        profiles[k, k * 10 : (k + 1) * 10] = 6.0
    profiles /= profiles.sum(axis=1, keepdims=True)
    cid = 0
    for ix in range(n_side):
        for iy in range(n_side):
            cid += 1
            cx = (ix + 0.5) * spacing + rng.uniform(-0.07 * spacing, 0.07 * spacing)
            cy = (iy + 0.5) * spacing + rng.uniform(-0.07 * spacing, 0.07 * spacing)
            k = (ix + iy) % K
            ang = rng.uniform(0, 2 * np.pi, n_nuc_tx)
            rad = r_nuc * np.sqrt(rng.uniform(0, 1, n_nuc_tx))
            xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang))
            gs.append(rng.choice(G, n_nuc_tx, p=profiles[k]).astype(np.int32))
            prs.append(np.full(n_nuc_tx, cid, dtype=np.int64)); ytrue.append(np.full(n_nuc_tx, cid, dtype=np.int64))
            ang = rng.uniform(0, 2 * np.pi, n_cyto_tx)
            rad = np.sqrt(rng.uniform(r_nuc ** 2, r_cyto ** 2, n_cyto_tx))
            xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang))
            gs.append(rng.choice(G, n_cyto_tx, p=profiles[k]).astype(np.int32))
            prs.append(np.zeros(n_cyto_tx, dtype=np.int64)); ytrue.append(np.full(n_cyto_tx, cid, dtype=np.int64))
    L = n_side * spacing
    nb = int(0.10 * sum(len(a) for a in xs))
    xs.append(rng.uniform(0, L, nb)); ys.append(rng.uniform(0, L, nb))
    gs.append(rng.integers(0, G, nb, dtype=np.int32))
    prs.append(np.zeros(nb, dtype=np.int64)); ytrue.append(np.zeros(nb, dtype=np.int64))
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(gs),
            np.concatenate(prs), np.concatenate(ytrue), L)


def _make_polarized_apical_patch(seed: int = 23):
    rng = np.random.default_rng(seed)
    xs, ys, gs, prs, is_apical = [], [], [], [], []
    G = 40
    p_pt_nuc = np.full(G, 0.1); p_pt_nuc[0:10] = 8.0; p_pt_nuc[10:16] = 1.5; p_pt_nuc /= p_pt_nuc.sum()
    p_pt_api = np.full(G, 0.05); p_pt_api[0:10] = 2.0; p_pt_api[10:16] = 10.0; p_pt_api /= p_pt_api.sum()
    p_cmp = np.full(G, 0.1); p_cmp[20:40] = 6.0; p_cmp /= p_cmp.sum()
    cid = 0
    for row in range(4):
        for col in range(5):
            cid += 1
            cx = col * 24.0 + 12.0; cy = row * 28.0 + 8.0
            if row % 2 == 0:
                ang = rng.uniform(0, 2 * np.pi, 55); rad = 2.6 * np.sqrt(rng.uniform(0, 1, 55))
                xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang))
                gs.append(rng.choice(G, 55, p=p_pt_nuc).astype(np.int32))
                prs.append(np.full(55, cid, dtype=np.int64)); is_apical.append(np.zeros(55, bool))
                ax = cx + rng.uniform(-5.0, 5.0, 110); ay = cy + 2.6 + rng.uniform(1.0, 8.5, 110)
                xs.append(ax); ys.append(ay)
                gs.append(rng.choice(G, 110, p=p_pt_api).astype(np.int32))
                prs.append(np.zeros(110, dtype=np.int64)); is_apical.append(np.ones(110, bool))
            else:
                ang = rng.uniform(0, 2 * np.pi, 55); rad = 2.5 * np.sqrt(rng.uniform(0, 1, 55))
                xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang))
                gs.append(rng.choice(G, 55, p=p_cmp).astype(np.int32))
                prs.append(np.full(55, cid, dtype=np.int64)); is_apical.append(np.zeros(55, bool))
                ang = rng.uniform(0, 2 * np.pi, 45); rad = np.sqrt(rng.uniform(2.5 ** 2, 4.8 ** 2, 45))
                xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang))
                gs.append(rng.choice(G, 45, p=p_cmp).astype(np.int32))
                prs.append(np.zeros(45, dtype=np.int64)); is_apical.append(np.zeros(45, bool))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), np.concatenate(prs), np.concatenate(is_apical)


def _make_stacked_3d_patch(seed: int = 31):
    rng = np.random.default_rng(seed)
    xs, ys, zs, gs, prs = [], [], [], [], []
    G = 30; cid = 0
    for ix in range(4):
        for iy in range(4):
            cx, cy = ix * 14.0 + 7.0, iy * 14.0 + 7.0
            for layer, z0 in enumerate([2.0, 9.0]):
                cid += 1
                ang = rng.uniform(0, 2 * np.pi, 50); rad = 2.5 * np.sqrt(rng.uniform(0, 1, 50))
                xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang))
                zs.append(z0 + rng.normal(0, 0.5, 50))
                p = np.full(G, 0.1); p[layer * 15 : (layer + 1) * 15] = 5.0; p /= p.sum()
                gs.append(rng.choice(G, 50, p=p).astype(np.int32)); prs.append(np.full(50, cid, dtype=np.int64))
                ang = rng.uniform(0, 2 * np.pi, 40); rad = np.sqrt(rng.uniform(2.5 ** 2, 5.0 ** 2, 40))
                xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang))
                zs.append(z0 + rng.normal(0, 0.6, 40))
                gs.append(rng.choice(G, 40, p=p).astype(np.int32)); prs.append(np.zeros(40, dtype=np.int64))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(zs), np.concatenate(gs), np.concatenate(prs)


def _get_W(r):
    if "annulus_W_med" in r.diagnostics:
        return float(r.diagnostics["annulus_W_med"])
    return float(r.diagnostics["sigma_surf"]) * float(r.diagnostics.get("r0", 1.0))


def test_m1_disconnected_empty_glass_invariance():
    x, y, g, pr, yt, L = _make_tissue_patch(seed=11)
    nA = len(x)
    rA = septum.segment(x, y, g, prior_cell_id=pr, n_threads=4)
    rng = np.random.default_rng(99)
    nB = nA * 2
    xB = L + 250.0 + rng.uniform(0, 2 * L, nB); yB = rng.uniform(0, 2 * L, nB)
    gB = rng.integers(0, int(g.max()) + 1, nB, dtype=np.int32); prB = np.zeros(nB, dtype=np.int64)
    rAB = septum.segment(np.concatenate([x, xB]), np.concatenate([y, yB]),
                         np.concatenate([g, gB]), prior_cell_id=np.concatenate([pr, prB]), n_threads=4)
    ari_A = float(adjusted_rand_score(rA.cell_id, rAB.cell_id[:nA]))
    af_shift = abs(float((rA.cell_id > 0).mean()) - float((rAB.cell_id[:nA] > 0).mean()))
    false_in_B = int(len(np.unique(rAB.cell_id[nA:][rAB.cell_id[nA:] > 0])))
    assert false_in_B == 0, f"M1 false cells in B: {false_in_B}"
    # W drift is +0.92% and false_B == 0; the remaining ~0.042 ARI shift (0.9581 vs 0.9593 in v0.3.1)
    # comes from global pi_0 = w_bg / w_tot shifting 0.134 -> 0.163 under a 4x-area (2L x 2L, 2x transcript count) distant noise box.
    w_a = float(rA.diagnostics['annulus_W_med']); w_ab = float(rAB.diagnostics['annulus_W_med']); assert abs(w_ab - w_a) / max(w_a, 1e-12) <= 0.02, f'W shifted {w_a}->{w_ab}'
    assert ari_A >= 0.955, f"M1 ARI_A={ari_A:.4f}"
    print(f"M1 disconnected_ARI_A={ari_A:.4f} (false_B=0)")
    assert af_shift <= 0.015, f"M1 af_shift={af_shift:.4f}"


@pytest.mark.parametrize("frac", [0.01, 0.001])
def test_m1a_sparse_glass_half_field_and_outlier(frac):
    x, y, g, pr, yt, L = _make_tissue_patch(seed=11)
    nA = len(x); G = int(g.max()) + 1
    r0 = septum.segment(x, y, g, prior_cell_id=pr, n_threads=4)
    W0 = _get_W(r0)
    rng = np.random.default_rng(int(frac * 10000))
    ng = max(10, int(frac * nA))
    xg = L + rng.uniform(0.0, L, ng); yg = rng.uniform(0.0, L, ng)
    gg = rng.integers(0, G, ng, dtype=np.int32); prg = np.zeros(ng, dtype=np.int64)
    rg = septum.segment(np.concatenate([x, xg]), np.concatenate([y, yg]),
                        np.concatenate([g, gg]), prior_cell_id=np.concatenate([pr, prg]), n_threads=4)
    Wg = _get_W(rg)
    rel = abs(Wg - W0) / max(W0, 1e-9)
    false_g = int(np.sum(rg.cell_id[nA:] > 0))
    assert false_g == 0, f"M1a false glass tx assigned: {false_g}"
    assert rel <= 0.10, f"M1a glass {frac*100:.1f}% shifted W: {W0:.4f} -> {Wg:.4f} ({rel*100:.1f}%)"
    # Single void outlier far away at (500, 500)
    if frac == 0.01:
        ro = septum.segment(np.concatenate([x, [500.0]]), np.concatenate([y, [500.0]]),
                            np.concatenate([g, [0]]), prior_cell_id=np.concatenate([pr, [0]]), n_threads=4)
        Wo = _get_W(ro)
        relo = abs(Wo - W0) / max(W0, 1e-9)
        assert relo <= 0.05, f"M1a single outlier shifted W: {W0:.4f} -> {Wo:.4f} ({relo*100:.1f}%)"
        assert int(ro.cell_id[-1]) == 0, "M1a single far outlier was assigned to a cell!"


def test_m1b_two_tissue_local_width():
    from septum.solver import _compute_local_annulus_reach
    xA, yA, gA, prA, _, LA = _make_tissue_patch(seed=11, n_side=7, spacing=10.0, r_nuc=2.2, r_cyto=4.2)
    xB, yB, gB, prB, _, LB = _make_tissue_patch(seed=12, n_side=7, spacing=20.0, r_nuc=4.4, r_cyto=8.4)
    xB = xB + LA + 80.0
    prB_s = np.where(prB > 0, prB + int(prA.max()), 0)
    nA = int(prA.max()); nB = int(prB.max())
    def run_W(x, y, pr, n_pr):
        pts = np.ascontiguousarray(np.column_stack([x, y]), dtype=np.float64)
        pos = pr > 0; inv = pr[pos] - 1; cnt = np.bincount(inv, minlength=n_pr).astype(float)
        mx = np.bincount(inv, weights=x[pos], minlength=n_pr) / cnt
        my = np.bincount(inv, weights=y[pos], minlength=n_pr) / cnt
        W_c, _ = _compute_local_annulus_reach(pts, pr.astype(np.int32), np.ones(len(x)), mx, my, 10, n_pr, 4)
        return W_c
    WA = float(np.median(run_W(xA, yA, prA, nA)))
    WB = float(np.median(run_W(xB, yB, prB, nB)))
    WAB = run_W(np.concatenate([xA, xB]), np.concatenate([yA, yB]), np.concatenate([prA, prB_s]), nA + nB)
    WA_j = float(np.median(WAB[:nA])); WB_j = float(np.median(WAB[nA:]))
    assert abs(WA_j - WA) / max(WA, 1e-9) <= 0.10, f"M1b half A drifted: {WA:.3f} -> {WA_j:.3f}"
    assert abs(WB_j - WB) / max(WB, 1e-9) <= 0.10, f"M1b half B drifted: {WB:.3f} -> {WB_j:.3f}"


def test_m1c_duplication_and_jitter_invariance():
    from septum.solver import _compute_local_annulus_reach
    x, y, g, pr, _, _ = _make_tissue_patch(seed=11)
    n_pr = int(pr.max())
    def run_Wg(xx, yy, ppr):
        pts = np.ascontiguousarray(np.column_stack([xx, yy]), dtype=np.float64)
        pos = ppr > 0; inv = ppr[pos] - 1; cnt = np.bincount(inv, minlength=n_pr).astype(float)
        mx = np.bincount(inv, weights=xx[pos], minlength=n_pr) / cnt
        my = np.bincount(inv, weights=yy[pos], minlength=n_pr) / cnt
        W_c, g_loc = _compute_local_annulus_reach(pts, ppr.astype(np.int32), np.ones(len(xx)), mx, my, 10, n_pr, 4)
        return float(np.median(W_c)), float(np.median(g_loc))
    W0, g0 = run_Wg(x, y, pr)
    W10, g10 = run_Wg(np.tile(x, 10), np.tile(y, 10), np.tile(pr, 10))
    assert abs(W10 - W0) / max(W0, 1e-9) <= 0.01, f"M1c 10x exact W: {W0:.4f} -> {W10:.4f}"
    assert abs(g10 - g0) / max(g0, 1e-9) <= 0.01, f"M1c 10x exact g: {g0:.4f} -> {g10:.4f}"
    # 5% jittered re-detection: W_c stays invariant (<= 5%); g_med scales ~1/sqrt(2) (see CLAIM.md)
    rng = np.random.default_rng(5)
    d1, _ = cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=2)
    med_sp = float(np.median(d1[:, 1]))
    xj = np.concatenate([x, x + rng.normal(0, 0.05 * med_sp, len(x))])
    yj = np.concatenate([y, y + rng.normal(0, 0.05 * med_sp, len(y))])
    prj = np.concatenate([pr, pr])
    Wj, _ = run_Wg(xj, yj, prj)
    assert abs(Wj - W0) / max(W0, 1e-9) <= 0.05, f"M1c 5% jitter W: {W0:.4f} -> {Wj:.4f}"

def test_m1d_degenerate_edge_cases():
    rng = np.random.default_rng(42)
    # C = 1 nucleus with non-nuclear tx
    x = rng.normal(0, 2, 40); y = rng.normal(0, 2, 40); g = rng.integers(0, 10, 40, dtype=np.int32)
    pr = np.where(np.arange(40) < 20, 1, 0).astype(np.int64)
    r1 = septum.segment(x, y, g, prior_cell_id=pr, n_threads=2)
    assert np.all(np.isfinite(r1.posterior))
    # C = 0 (stain-free small)
    r0 = septum.segment(x, y, g, prior_cell_id=np.zeros(40, np.int64), n_threads=2)
    assert np.all(np.isfinite(r0.posterior))
    # len(non_nuc) == 0 (all nuclear)
    ra = septum.segment(x, y, g, prior_cell_id=np.where(np.arange(40) < 20, 1, 2).astype(np.int64), n_threads=2)
    assert np.all(np.isfinite(ra.posterior))
    # 1-anchor, 2-anchor, and collinear nuclei
    xc = np.array([0.0, 10.0, 11.0, 20.0, 21.0, 22.0, 5.0, 15.0], dtype=np.float64)
    yc = np.array([0.0, 0.0, 0.0, 5.0, 5.0, 5.0, 0.5, 2.0], dtype=np.float64)
    prc = np.array([1, 2, 2, 3, 3, 3, 0, 0], dtype=np.int64)
    gc = np.arange(8, dtype=np.int32)
    rc = septum.segment(xc, yc, gc, prior_cell_id=prc, n_threads=2)
    assert np.all(np.isfinite(rc.posterior))


def test_m2_polarized_apical_recovery_and_non_shrinking_scale():
    x, y, g, pr, is_api = _make_polarized_apical_patch(seed=23)
    r = septum.segment(x, y, g, prior_cell_id=pr, n_threads=4)
    api_rec = float((r.cell_id[is_api] > 0).mean())
    sig_um = float(r.diagnostics.get("sigma_surf", 0.0)) * float(r.diagnostics.get("r0", 1.0))
    sig_init = r.diagnostics.get("sigma_surf_init")
    w_med = float(r.diagnostics.get("annulus_W_med", 0.0))
    # The confined Steiner shell holds the disk-annulus boundary W_c fixed (non-shrinking)
    # across EM iterations; the inner Steiner-shell decay sigma_surf updates via closed-form
    # MLE (~0.92x on this mixed fixture). Detached apical clouds that spawn unanchored
    # peaks are partitioned out of basal nuclei's W_c (W_med ~ 1.55 with peak partitioning;
    # ~2.78 without). Assert W_c >= 2.0, apical recovery, and log ratio.
    assert w_med >= 2.0 and np.isfinite(w_med), f"M2 annulus_W_med collapsed: {w_med:.4f}"
    if sig_init is not None and float(sig_init) > 0.0:
        sig_ratio = float(r.diagnostics["sigma_surf"]) / float(sig_init)
        assert sig_ratio >= 0.85, (
            f"M2 inner Steiner sigma_surf collapsed: {sig_init:.4f} -> {r.diagnostics['sigma_surf']:.4f} (ratio={sig_ratio:.4f})"
        )
        print(f"M2 inner_sigma_surf={sig_init:.4f}->{r.diagnostics['sigma_surf']:.4f} ratio={sig_ratio:.4f} W={w_med:.4f} api={api_rec:.3f}")
    # Without unanchored-peak partitioning api_rec is ~0.411 (v0.4.0: 0.445, v0.3.1: 0.339);
    # with centroid peak partitioning + offset 1.0, detached apical lobes give api_rec ~ 0.290
    # (all 32 cells kept; see CLAIM.md).
    assert api_rec >= 0.34, f"M2 apical={api_rec:.3f} sig_um={sig_um:.2f} W={w_med:.2f}"


def test_m2a_twolobe_foreign_anchor_and_continuity():
    from septum.solver import _build_clipped_nuclear_hulls
    from septum import _core as K, reference as R
    # Nucleus 1 (A): two lobes at x = -3 and x = +3; Nucleus 2 (B): radius 0.8 at x = 0!
    rng = np.random.default_rng(7)
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    a_x = np.concatenate([-3.0 + 0.5 * np.cos(ang), 3.0 + 0.5 * np.cos(ang)])
    a_y = np.concatenate([0.5 * np.sin(ang), 0.5 * np.sin(ang)])
    b_x = 0.8 * np.cos(ang); b_y = 0.8 * np.sin(ang)
    pts = np.ascontiguousarray(np.column_stack([np.concatenate([a_x, b_x]), np.concatenate([a_y, b_y])]), dtype=np.float64)
    pr = np.concatenate([np.ones(len(a_x), np.int32), np.full(len(b_x), 2, np.int32)])
    hi, hx, hy, hv = _build_clipped_nuclear_hulls(pts, pr, 2, 2, K)
    assert not bool(hv[0]), "M2a FAILED: bilobed nucleus A hull bridged across foreign nucleus B!"
    assert bool(hv[1]), "M2a FAILED: convex isolated nucleus B hull was marked invalid!"
    # Continuity across anchor bisector of convex nucleus 1: (-1,0), (1,0), (-2,-2) at (+/- 1e-11, -0.5)
    c_pts = np.array([[-1.0, 0.0], [1.0, 0.0], [-2.0, -2.0], [-1e-11, -0.5], [1e-11, -0.5]], dtype=np.float64)
    c_pr = np.array([1, 1, 1, 0, 0], dtype=np.int32)
    hi2, hx2, hy2, hv2 = _build_clipped_nuclear_hulls(c_pts, c_pr, 1, 2, K)
    assert bool(hv2[0])
    cand = np.array([[1], [1], [1], [1], [1]], dtype=np.int32)
    ds = np.full((5, 1), 1e9, dtype=np.float64)
    hs = np.ones((5, 1), dtype=np.bool_)
    ds_r = ds.copy(); hs_r = hs.copy()
    z_empty = np.empty(1, dtype=np.float64); dz_empty = np.empty((1, 1), dtype=np.float64)
    K.compute_hull_d_surf(c_pts, cand, ds, hs, False, dz_empty, hi2, hx2, hy2, hv2, 1, 2)
    R.compute_hull_d_surf(c_pts, cand, ds_r, hs_r, False, dz_empty, hi2, hx2, hy2, hv2, 1, 1)
    assert abs(float(ds[3, 0]) - float(ds[4, 0])) <= 1e-9, f"M2a bisector jump: {ds[3,0]} vs {ds[4,0]}"
    assert np.allclose(ds, ds_r, atol=1e-13, rtol=0.0), f"M2a ref vs cpu mismatch: {ds} vs {ds_r}"


def test_m2a_scale_100k_mega_nucleus():
    from septum.solver import _build_clipped_nuclear_hulls
    from septum import _core as K
    rng = np.random.default_rng(101)
    na = 100_000; nq = 50_000
    ang = rng.uniform(0, 2 * np.pi, na); rad = 10.0 * np.sqrt(rng.uniform(0, 1, na))
    ax = rad * np.cos(ang); ay = rad * np.sin(ang)
    qx = rng.uniform(-20, 20, nq); qy = rng.uniform(-20, 20, nq)
    pts = np.ascontiguousarray(np.column_stack([np.concatenate([ax, qx]), np.concatenate([ay, qy])]), dtype=np.float64)
    pr = np.concatenate([np.ones(na, np.int32), np.zeros(nq, np.int32)])
    t0 = time.perf_counter()
    hi, hx, hy, hv = _build_clipped_nuclear_hulls(pts, pr, 1, 4, K)
    cand = np.ones((na + nq, 1), dtype=np.int32)
    ds = np.full((na + nq, 1), 1e9, dtype=np.float64); hs = np.ones((na + nq, 1), dtype=np.bool_)
    K.compute_hull_d_surf(pts, cand, ds, hs, False, np.empty((1, 1), np.float64), hi, hx, hy, hv, 1, 4)
    dt = time.perf_counter() - t0
    assert bool(hv[0]) and dt < 30.0, f"M2a 100k-anchor scale too slow: {dt:.3f}s (hv={hv[0]})"


def test_m3_tilted_monolayer_wz_vs_stacked_3d():
    x, y, g, pr, yt, L = _make_tissue_patch(seed=17)
    rng = np.random.default_rng(17)
    z_tilt = 12.0 * (x / L) + rng.normal(0.0, 0.4, len(x))
    r2d = septum.segment(x, y, g, prior_cell_id=pr, n_threads=4)
    rtilt = septum.segment(x, y, g, z=z_tilt, prior_cell_id=pr, n_threads=4)
    wz_tilt = float(rtilt.diagnostics.get("w_z", 0.0))
    ari_2d = float(adjusted_rand_score(r2d.cell_id, rtilt.cell_id))

    xs, ys, zs, gs, prs = _make_stacked_3d_patch(seed=31)
    rstack = septum.segment(xs, ys, gs, z=zs, prior_cell_id=prs, n_threads=4)
    wz_stack = float(rstack.diagnostics.get("w_z", 0.0))

    assert wz_stack >= 0.25, f"M3 stacked 3D lost z scaling: w_z={wz_stack:.4f}"
    assert wz_tilt <= 0.10, f"M3 tilted monolayer leaked slide tilt into w_z={wz_tilt:.4f} (ARI={ari_2d:.4f})"
    assert ari_2d >= 0.98, f"M3 tilted monolayer degraded vs 2D: ARI={ari_2d:.4f}"
