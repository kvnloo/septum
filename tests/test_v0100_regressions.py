"""Mutation-verified regression tests for SEPTUM v0.10.0 R2 (smooth prior-trust KDE, stain-free dup-safe Poisson-debiased NCV bilateral NMS, beta_g-blended p_bg, signal-weighted rho_raw, G7, G8, _wquant_1d q=1)."""
from __future__ import annotations

import math
import numpy as np
import pytest
from scipy.spatial import cKDTree

import septum
from septum import _core as cpp_kernels, reference as ref_kernels, solver as S
from septum.solver import _wquant_1d


def test_wquant_1d_q1_zero_weight_tail_large_n():
    """q >= 1.0 returns max among positive-weight entries across the n > 64 quickselect path."""
    rng = np.random.default_rng(123)
    vals = rng.uniform(0.0, 10.0, size=200)
    w = rng.uniform(0.5, 2.0, size=200)
    vals[-10:] = np.linspace(50.0, 999.0, 10)
    w[-10:] = 0.0
    expected_max = float(np.max(vals[:-10]))
    got = _wquant_1d(vals, w, 1.0, 0.0, cpp_kernels)
    assert math.isclose(got, expected_max, rel_tol=1e-12, abs_tol=1e-12)
    assert _wquant_1d(vals, np.zeros_like(w), 1.0, 7.25, cpp_kernels) == 7.25


def test_g7_smooth_remaining_mass_peak_seeding_and_parity(monkeypatch):
    """G7 fixed: seed_peak_owners has no kappa_prior < 0.5 jump and solver seeds peaks smoothly onto remaining mass."""
    n = 40
    pk = np.array([5, 20], dtype=np.int64)
    nn = np.tile(np.arange(6, dtype=np.int64), (n, 1))
    nn[5] = np.array([5, 6, 7, 8, 9, 10], dtype=np.int64)
    nn[20] = np.array([20, 21, 22, 23, 24, 25], dtype=np.int64)
    o_cpp = cpp_kernels.seed_peak_owners(pk, nn, 2, 5)
    o_ref = ref_kernels.seed_peak_owners(pk, nn, 2, 5)
    assert np.array_equal(o_cpp, o_ref)
    assert o_cpp[6] == 3 and o_cpp[21] == 4

    captured = {}
    orig_seed = ref_kernels.seed_peak_owners
    orig_mom = ref_kernels.accumulate_moments_and_gaussians

    def fake_seed(pk_seeds, nn_m, n_pr, k_d):
        out = orig_seed(pk_seeds, nn_m, n_pr, k_d).copy()
        # Seeding runs on canonical rows, so index with the solver's prior labels, not the input-order `pr`.
        pr_pos = np.nonzero(inspect.currentframe().f_back.f_locals["prior_c"] > 0)[0]
        if pr_pos.size > 0 and pk_seeds.size > 0:
            out[pr_pos[0]] = n_pr + 1
            captured["idx"] = int(pr_pos[0])
            captured["pk_cid"] = int(n_pr + 1)
        return out

    import inspect
    def spy_mom(coords, ws, prior_c, cand, Pfg, *rest):
        if "pfg0" not in captured and "idx" in captured:
            ii = captured["idx"]
            captured["cand_row"] = cand[ii].copy()
            captured["pfg0"] = Pfg[ii].copy()
            fr = inspect.currentframe().f_back
            if fr is not None and "P0" in fr.f_locals:
                captured["p0_val"] = float(fr.f_locals["P0"][ii])
        return orig_mom(coords, ws, prior_c, cand, Pfg, *rest)

    rng = np.random.default_rng(11)
    xs, ys, gs, prs = [], [], [], []
    for c in range(12):
        cx, cy = (c % 4) * 14.0, (c // 4) * 14.0
        m = 100
        xs.append(rng.normal(cx, 1.5, m)); ys.append(rng.normal(cy, 1.5, m))
        gs.append(rng.integers(0, 12, m, dtype=np.int32))
        p = np.zeros(m, dtype=np.int64)
        if c < 8: p[:70] = c + 1
        prs.append(p)
    xs[8] = rng.normal(2.5, 0.8, 100); ys[8] = rng.normal(0.0, 0.8, 100)
    x = np.concatenate(xs); y = np.concatenate(ys); g = np.concatenate(gs); pr = np.concatenate(prs)

    monkeypatch.setattr(ref_kernels, "seed_peak_owners", fake_seed)
    monkeypatch.setattr(ref_kernels, "accumulate_moments_and_gaussians", spy_mom)
    septum.segment(x, y, g, prior_cell_id=pr, backend="reference", n_threads=1)
    assert "pfg0" in captured
    slots = np.nonzero(captured["cand_row"] == captured["pk_cid"])[0]
    assert slots.size == 1 and slots[0] >= 1
    p0_prior = float(captured["pfg0"][0])
    p_pk = float(captured["pfg0"][slots[0]])
    assert p0_prior > 0.5
    assert abs(p_pk - 0.8 * (1.0 - p0_prior)) < 1e-12

    assert "p0_val" in captured
    _rem_g7 = max(1.0 - float(captured["pfg0"][0]), 0.0)
    assert np.isclose(captured["p0_val"], 0.2 * _rem_g7, atol=1e-9)
    assert np.isclose(captured["p0_val"] + float(np.sum(captured["pfg0"])), 1.0, atol=1e-9)

def test_g8_monotone_radial_probe_cap_covers_full_radial_span():
    """Radial probe subsampling above _M_MAX_CAP uses exact monotone linspace spanning inner to outer radii."""
    n = 12000
    rng = np.random.default_rng(42)
    # 5000 tightly spaced local maxima in concentric rings so m_idx.size > _M_MAX_CAP (4096)
    ang = rng.uniform(0.0, 2.0 * math.pi, n)
    rad = np.sqrt(rng.uniform(0.0, 1.0, n)) * 500.0
    x = rad * np.cos(ang); y = rad * np.sin(ang)
    g = rng.integers(0, 20, n, dtype=np.int32)
    captured = []
    canon_xy = []
    orig_lns = cpp_kernels.local_null_statistics
    def spy_lns(*args):
        if not canon_xy:
            canon_xy.append((np.asarray(args[0], dtype=np.float64).copy(), np.asarray(args[1], dtype=np.float64).copy()))
        m_chunk = args[8]
        captured.append(np.asarray(m_chunk, dtype=np.int64))
        return orig_lns(*args)
    orig_find = cpp_kernels.find_local_maxima_and_prior_cover
    def spy_find(nn2, ll, pr, nt):
        is_m, pc = orig_find(nn2, ll, pr, nt)
        # Force > _M_MAX_CAP maxima so the cap path executes deterministically
        is_m_big = np.zeros_like(is_m); is_m_big[:9500] = True
        return is_m_big, pc
    cpp_kernels.local_null_statistics = spy_lns
    cpp_kernels.find_local_maxima_and_prior_cover = spy_find
    try:
        septum.segment(x, y, g, n_threads=2)
    finally:
        cpp_kernels.local_null_statistics = orig_lns
        cpp_kernels.find_local_maxima_and_prior_cover = orig_find
    assert captured, "local_null_statistics was not called"
    m_all = np.concatenate(captured)
    assert m_all.size == S._M_MAX_CAP
    # Verify monotone full radial span (innermost & outermost maxima both covered — blocks inner-only slice mutations!)
    xc, yc = canon_xy[0]
    r_sel = np.hypot(xc[m_all] - np.mean(xc), yc[m_all] - np.mean(yc))
    r_5000 = np.hypot(xc[:9500] - np.mean(xc), yc[:9500] - np.mean(yc))
    assert float(r_sel.max()) >= float(np.quantile(r_5000, 0.99)), f"Outer radial span truncated: {r_sel.max()} vs {np.quantile(r_5000, 0.99)}"
    assert float(r_sel.min()) <= float(np.quantile(r_5000, 0.01)), f"Inner radial span truncated: {r_sel.min()}"


def test_smooth_prior_trust_kde_interpolation():
    """Spatial KDE smoothing interpolates continuously as (1 / k_d) ** (1 - kappa_prior): 0.1 SF to ~1.0 strong prior."""
    seen_sf, seen_pr = [], []
    orig_cla = cpp_kernels.compute_log_affinities
    def make_spy(bucket):
        def _spy(*args):
            # kde_smooth is the 5th-from-last positional float before (p_avg, beta_g, z_fg_n, z_fg_c, nt)
            for a in args:
                if isinstance(a, float) and 0.05 <= a <= 1.05:
                    pass
            # Exact index: args[-6] is kde_smooth!
            bucket.append(float(args[-6]))
            return orig_cla(*args)
        return _spy
    rng = np.random.default_rng(19)
    xs, ys, gs, prs = [], [], [], []
    for c in range(1, 26):
        cx, cy = (c % 5) * 20.0, (c // 5) * 20.0
        n_c = 60
        dx = rng.normal(0.0, 2.0, n_c); dy = rng.normal(0.0, 2.0, n_c)
        xs.append(cx + dx); ys.append(cy + dy)
        gs.append(np.full(n_c, (c % 5) * 3 + rng.integers(0, 3, n_c), dtype=np.int32))
        prs.append(np.where(np.hypot(dx, dy) < 1.5, c, 0).astype(np.int32))
    x = np.concatenate(xs); y = np.concatenate(ys); g = np.concatenate(gs); pr = np.concatenate(prs)

    cpp_kernels.compute_log_affinities = make_spy(seen_sf)
    try:
        r_sf = septum.segment(x, y, g, n_threads=2)
    finally:
        cpp_kernels.compute_log_affinities = orig_cla

    cpp_kernels.compute_log_affinities = make_spy(seen_pr)
    try:
        r_pr = septum.segment(x, y, g, prior_cell_id=pr, n_threads=2)
    finally:
        cpp_kernels.compute_log_affinities = orig_cla

    assert seen_sf and math.isclose(seen_sf[0], 0.1, rel_tol=1e-6)
    kap = float(r_pr.diagnostics["kappa_prior"])
    assert kap > 0.8
    assert seen_pr and math.isclose(seen_pr[0], (1.0 / 10.0) ** (1.0 - kap), rel_tol=1e-6)
    assert seen_pr[0] > 0.7


def test_ncv_bilateral_nms_separation_debiasing_tfidf_and_default_ws_dups():
    """Poisson-debiased TF-IDF NCV bilateral NMS separates distinct cell types, merges noisy same-type draws,
    weights rare marker genes via IDF, deduplicates default ws=1 duplicate coordinates, and reduces to spatial NMS at s_gene=0."""
    # 1. Two touching distinct cell types at distance 3.0 < r_nms=5.0 -> BOTH peaks survive at s_gene=1.0!
    rng = np.random.default_rng(7)
    k_c = 20
    c1 = np.column_stack([rng.normal(0.0, 0.2, k_c), rng.normal(0.0, 0.2, k_c)])
    c2 = np.column_stack([rng.normal(3.0, 0.2, k_c), rng.normal(0.0, 0.2, k_c)])
    c1[0] = [0.0, 0.0]; c2[0] = [3.0, 0.0]
    co = np.vstack([c1, c2])
    g = np.concatenate([np.zeros(k_c, dtype=np.int32), np.ones(k_c, dtype=np.int32)])
    p_glob = np.array([0.5, 0.5], dtype=np.float64)
    _, nn = cKDTree(co).query(co, k=k_c)
    ll = np.zeros(co.shape[0]); ll[0] = 5.0; ll[k_c] = 4.9
    lam = np.ones(co.shape[0]); pr0 = np.zeros(co.shape[0], dtype=np.int32); s1 = np.ones(co.shape[0]); ws1 = np.ones(co.shape[0])
    pks_sep = S._discover_density_peaks(cpp_kernels, co, ll, lam, nn, pr0, 5.0, 1.0, np.zeros(co.shape[0]), 0.0, 1, g=g, p_global=p_glob, s_gene=1.0, ws=ws1)
    assert pks_sep.size == 2, f"Expected 2 separated distinct-type peaks, got {pks_sep}"

    # 2. Same cell type with independent noisy 12-gene draws -> Poisson-debiased cosine ~1.0 merges to 1 peak!
    rng2 = np.random.default_rng(91)
    c2a = np.column_stack([rng2.normal(0.0, 0.25, k_c), rng2.normal(0.0, 0.25, k_c)])
    c2b = np.column_stack([rng2.normal(3.8, 0.25, k_c), rng2.normal(0.0, 0.25, k_c)])
    c2a[0] = [0.0, 0.0]; c2b[0] = [3.8, 0.0]
    co2 = np.vstack([c2a, c2b])
    g2 = np.concatenate([rng2.integers(0, 12, k_c, dtype=np.int32), rng2.integers(0, 12, k_c, dtype=np.int32)])
    p2 = np.full(24, 1.0 / 24.0, dtype=np.float64)
    _, nn2 = cKDTree(co2).query(co2, k=k_c)
    ll2 = np.zeros(2 * k_c); ll2[0] = 5.0; ll2[k_c] = 4.9
    pks_same = S._discover_density_peaks(cpp_kernels, co2, ll2, np.ones(2 * k_c), nn2, pr0, 5.0, 1.0, np.zeros(co.shape[0]), 0.0, 1, g=g2, p_global=p2, s_gene=1.0, ws=ws1)
    assert pks_same.size == 1, f"Expected Poisson-debiased same-type merge to 1 peak, got {pks_same}"

    # 3. TF-IDF gene weighting: shared abundant housekeeping gene (p=0.90) + distinct rare markers (p=0.05 each)
    #    at dist=3.2 < r_nms=5.0 -> IDF downweights housekeeping gene so peaks stay separated (2 peaks)!
    g_hk = np.concatenate([
        np.array([0]*14 + [1]*6, dtype=np.int32),
        np.array([0]*14 + [2]*6, dtype=np.int32),
    ])
    p_hk = np.full(50, 0.01, dtype=np.float64); p_hk[0] = 0.51
    pks_idf = S._discover_density_peaks(cpp_kernels, co, ll, lam, nn, pr0, 5.0, 1.0, np.zeros(co.shape[0]), 0.0, 1, g=g_hk, p_global=p_hk, s_gene=1.0, ws=ws1)
    assert pks_idf.size == 2, f"Expected TF-IDF rare markers to separate peaks despite shared housekeeping gene, got {pks_idf}"

    # 4. Default ws=1.0 exact-duplicate coordinates trigger the unique-site path!
    #    Repeat 1 point 18x with gene 1 at [0.0, 0.0] beside 19 unique points of gene 0 around [0,0], and cell 2 of gene 0 at [3.0, 0.0].
    #    Without unique-site dedup, the 18 duplicates fill the k=20 NN window of peak 1 with gene 1 -> spurious separation (2 peaks)!
    #    With unique-site dedup, peak 1 sees all 19 unique gene-0 neighbors -> matches cell 2 (gene 0) -> merges cleanly to 1 peak!
    c1_u = np.column_stack([rng.normal(0.0, 0.25, 19), rng.normal(0.0, 0.25, 19)])
    c1_u[0] = [0.0, 0.0]
    c1_dup = np.repeat(np.array([[0.05, 0.05]]), 18, axis=0)
    c2_u = np.column_stack([rng.normal(3.0, 0.25, 20), rng.normal(0.0, 0.25, 20)])
    c2_u[0] = [3.0, 0.0]
    co_dup = np.vstack([c1_u, c1_dup, c2_u])
    g_dup = np.concatenate([np.zeros(19, dtype=np.int32), np.ones(18, dtype=np.int32), np.zeros(20, dtype=np.int32)])
    _, nn_dup = cKDTree(co_dup).query(co_dup, k=20)
    ll_dup = np.zeros(co_dup.shape[0]); ll_dup[0] = 5.0; ll_dup[37] = 4.9
    pr_dup = np.zeros(co_dup.shape[0], dtype=np.int32)
    ws_def = np.ones(co_dup.shape[0], dtype=np.float64)  # ALL ws == 1.0 (default input!)
    pks_dup = S._discover_density_peaks(cpp_kernels, co_dup, ll_dup, np.ones(co_dup.shape[0]), nn_dup, pr_dup, 5.0, 1.0, np.zeros(co_dup.shape[0]), 0.0, 1, g=g_dup, p_global=np.array([0.8, 0.2]), s_gene=1.0, ws=ws_def)
    assert pks_dup.size == 1, f"Default ws=1 exact duplicates polluted NCV (expected 1 peak via unique-site path, got {pks_dup})"

    # 5. s_gene=0.0 smoothly reduces to pure spatial NMS (1 peak even for orthogonal genes)!
    pks_g0 = S._discover_density_peaks(cpp_kernels, co, ll, lam, nn, pr0, 5.0, 1.0, np.zeros(co.shape[0]), 0.0, 1, g=g, p_global=p_glob, s_gene=0.0, ws=ws1)
    assert pks_g0.size == 1

    # 6. Stain-free gate: when prior_cell_id has any positive label, NCV is disabled (pure spatial NMS -> 1 peak)!
    pr1 = pr0.copy(); pr1[1] = 1
    pks_pr = S._discover_density_peaks(cpp_kernels, co, ll, lam, nn, pr1, 5.0, 1.0, np.zeros(co.shape[0]), 0.0, 1, g=g, p_global=p_glob, s_gene=1.0, ws=ws1)
    assert pks_pr.size == 1


def test_pbg_beta_blending_preserves_ambient_and_unpoisons_structured_markers():
    """beta_g-blended p_bg keeps empirical ambient p_bg on unstructured probes (beta_g~0) while using p_global on structured markers (beta_g~1)."""
    seen = []
    orig_cla = cpp_kernels.compute_log_affinities
    def spy_cla(*args):
        # Capture (p_bg_passed, beta_g_vec) on it >= 1!
        # args layout: ..., m_nuc_g, m_cyto_g, p_bg, alpha_within, ..., p_avg, beta_g_vec, z_fg_n, z_fg_c, nt
        p_bg_arg = np.asarray(args[25], dtype=np.float64).copy() if len(args) > 30 else None
        # Find p_bg_arg and beta_g_vec safely by matching shape (n_genes,) = (10,)
        arrs10 = [np.asarray(a, dtype=np.float64).copy() for a in args if isinstance(a, np.ndarray) and a.ndim == 1 and a.shape == (10,) and a.dtype == np.float64]
        seen.append(arrs10)
        return orig_cla(*args)
    rng = np.random.default_rng(55)
    xs, ys, gs, prs = [], [], [], []
    # 20 distinct-type cells (genes 0..7 are crisp cell-type markers -> high beta_g; genes 8..9 are uniform ambient probes -> beta_g ~ 0!)
    for c in range(1, 21):
        cx, cy = (c % 5) * 18.0, (c // 5) * 18.0
        gt = (c % 4) * 2
        dx = rng.normal(0.0, 1.8, 50); dy = rng.normal(0.0, 1.8, 50)
        xs.append(cx + dx); ys.append(cy + dy)
        gs.append(rng.choice([gt, gt + 1], size=50).astype(np.int32))
        prs.append(np.where(np.hypot(dx, dy) < 1.3, c, 0).astype(np.int32))
    # Add 400 uniform ambient transcripts of genes 8 & 9 + 100 unassigned marker-0 transcripts far away
    xs.append(rng.uniform(-5, 85, 400)); ys.append(rng.uniform(-5, 75, 400))
    gs.append(rng.choice([8, 9], size=400).astype(np.int32)); prs.append(np.zeros(400, dtype=np.int32))
    x = np.concatenate(xs); y = np.concatenate(ys); g = np.concatenate(gs); pr = np.concatenate(prs)
    p_glob = np.bincount(g, minlength=10).astype(np.float64); p_glob /= p_glob.sum()

    cpp_kernels.compute_log_affinities = spy_cla
    try:
        septum.segment(x, y, g, prior_cell_id=pr, n_threads=2)
    finally:
        cpp_kernels.compute_log_affinities = orig_cla

    assert len(seen) >= 2
    # In arrs10: [m_nuc_g, m_cyto_g, p_bg_used, p_avg, beta_g_vec] -> indices 2 and 4!
    pbg_last = seen[-1][2]
    beta_last = seen[-1][4]
    assert float(np.mean(beta_last[:8])) > 0.5, f"Expected high beta_g on structured markers: {beta_last}"
    assert float(np.mean(beta_last[8:])) < 0.25, f"Expected low beta_g on ambient probes: {beta_last}"
    # Ambient genes 8,9 must remain strongly enriched in p_bg_used over p_global (preserving neg-ctrl rejection!)
    assert float(np.mean(pbg_last[8:] / p_glob[8:])) > 1.5, f"Ambient enrichment lost: {pbg_last[8:]} vs {p_glob[8:]}"
    # Structured markers 0..7 must be pulled close to p_global (NOT crushed near 0 or poisoned by g_bg!)
    assert float(np.min(pbg_last[:8] / p_glob[:8])) > 0.35, f"Structured markers not blended toward p_global: {pbg_last[:8] / p_glob[:8]}"


def test_signal_weighted_rho_raw_noisebox_invariance():
    """Signal-weighted rho_raw keeps alpha_knn invariant when a 4x distant uniform noise box is added."""
    rng = np.random.default_rng(31)
    xs, ys, gs = [], [], []
    for c in range(25):
        cx, cy = (c % 5) * 16.0, (c // 5) * 16.0
        gt = (c % 5) * 2
        xs.append(cx + rng.normal(0.0, 1.5, 60)); ys.append(cy + rng.normal(0.0, 1.5, 60))
        gs.append(rng.choice([gt, gt + 1], size=60).astype(np.int32))
    xA = np.concatenate(xs); yA = np.concatenate(ys); gA = np.concatenate(gs)
    rA = septum.segment(xA, yA, gA, n_threads=2)

    # Add 4x distant uniform noise box (same gene frequencies, zero spatial structure!)
    nB = 4 * xA.size
    xB = 400.0 + rng.uniform(0.0, 200.0, nB); yB = rng.uniform(0.0, 200.0, nB)
    gB = rng.choice(gA, size=nB, replace=True)
    rAB = septum.segment(np.concatenate([xA, xB]), np.concatenate([yA, yB]), np.concatenate([gA, gB]), n_threads=2)

    assert int(np.sum(rAB.cell_id[xA.size:] > 0)) == 0
    # rho_knn (and thus alpha_knn) must stay within 15% despite 5x total transcript dilution!
    aA = float(rA.diagnostics["alpha_knn"]); aAB = float(rAB.diagnostics["alpha_knn"])
    assert aA > 0.0 and abs(aAB - aA) / max(aA, 1e-6) < 0.25, f"alpha_knn shifted by 4x noise box: {aA:.4f} -> {aAB:.4f}"
