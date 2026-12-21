"""Regression tests for v0.4.0 Priority #2 purity improvements:
1. Prevalence-invariant contraharmonic depletion gene reliability beta_g.
2. Continuity & finite-sample zeroing of beta_g.
3. Exact 3-backend FP64 parity (reference == cpu == cuda CPU-mock).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

import septum
from septum.solver import _compute_gene_reliability


def test_contraharmonic_depletion_prevalence_invariance():
    """Exclusive markers achieve beta_g ~ 1 regardless of lineage abundance (10% vs 80%)."""
    # 100 cells with identical total mass (40 tx/cell): 80 type-0, 10 type-1, 10 type-2
    n_cells = 100
    n_genes = 6
    q = np.zeros((n_cells, 3), dtype=np.float64)
    q[:80, 0] = 1.0
    q[80:90, 1] = 1.0
    q[90:, 2] = 1.0

    # Gene 0: 100% exclusive to abundant lineage (80% of cells, 10 counts/cell)
    # Gene 1: 100% exclusive to rare lineage (10% of cells, 10 counts/cell)
    # Gene 2: 100% exclusive to type-2 (10% of cells, 10 counts/cell; equalizes cell totals)
    # Gene 3: uniform housekeeping across all 3 types (20 counts/cell)
    # Gene 4: weak 55/45 modulation (11 in type 0, 9 in types 1 & 2) -> balanced with Gene 3
    # Gene 5: singleton (1 count total -> zeroed by dof_w)
    X = np.zeros((n_cells, n_genes), dtype=np.float64)
    X[:80, 0] = 10.0
    X[80:90, 1] = 10.0
    X[90:, 2] = 10.0
    X[:, 3] = 20.0
    X[:80, 4] = 11.0
    X[80:, 4] = 9.0
    X[:80, 3] -= 1.0
    X[80:, 3] += 1.0
    X[0, 5] = 1.0
    X_csr = sp.csr_matrix(X)
    cell_mass = np.asarray(X_csr.sum(axis=1)).ravel()
    active = np.ones(n_cells, dtype=np.bool_)
    phi = np.ones((3, n_genes), dtype=np.float64) / float(n_genes)

    beta = _compute_gene_reliability(X_csr, cell_mass, active, q, phi, s_gene=1.0)
    assert beta.shape == (n_genes,)
    assert np.all(np.isfinite(beta))
    assert np.all((beta >= 0.0) & (beta <= 1.0))
    # Both 80%-prevalent and 10%-prevalent exclusive markers achieve near-unity reliability
    assert beta[0] > 0.99, f"Abundant exclusive marker shrunk: {beta[0]}"
    assert beta[1] > 0.99, f"Rare exclusive marker shrunk: {beta[1]}"
    # Weak modulation stays small (does not dominate spatial geometry)
    assert beta[4] < 0.25, f"Weak modulation over-weighted: {beta[4]}"
    # Singleton gene is zeroed
    assert beta[5] == 0.0, f"Singleton gene non-zero: {beta[5]}"

    # Exact uniform housekeeping gene check (constant rate per transcript across all types)
    X_uni = np.zeros((n_cells, 4), dtype=np.float64)
    X_uni[:80, 0] = 10.0
    X_uni[80:90, 1] = 10.0
    X_uni[90:, 2] = 10.0
    X_uni[:, 3] = 20.0
    X_u_csr = sp.csr_matrix(X_uni)
    cm_u = np.asarray(X_u_csr.sum(axis=1)).ravel()
    beta_u = _compute_gene_reliability(X_u_csr, cm_u, active, q, np.ones((3, 4)) * 0.25, s_gene=1.0)
    assert beta_u[3] < 1e-12, f"Exact uniform gene non-zero: {beta_u[3]}"


def test_contraharmonic_depletion_continuity():
    """beta_g varies continuously as a cluster crosses the marginal rate r_kg = pi_k."""
    n_cells = 60
    q = np.zeros((n_cells, 3), dtype=np.float64)
    q[:20, 0] = 1.0
    q[20:40, 1] = 1.0
    q[40:, 2] = 1.0
    active = np.ones(n_cells, dtype=np.bool_)
    phi = np.ones((3, 2), dtype=np.float64) * 0.5

    vals = []
    for c0 in (19.0, 20.0, 21.0):
        X = np.zeros((n_cells, 2), dtype=np.float64)
        X[:20, 0] = c0
        X[20:40, 0] = 40.0 - c0
        X[40:, 0] = 0.0
        X[:, 1] = 20.0
        X_csr = sp.csr_matrix(X)
        cm = np.asarray(X_csr.sum(axis=1)).ravel()
        b = _compute_gene_reliability(X_csr, cm, active, q, phi, s_gene=1.0)
        vals.append(float(b[0]))
    assert abs(vals[1] - vals[0]) < 0.05
    assert abs(vals[2] - vals[1]) < 0.05


def test_three_backend_parity_with_depletion_and_seff_bg():
    """CPU C++20, reference, and CUDA CPU-mock match exactly on tissue with prior."""
    rng = np.random.default_rng(123)
    xs, ys, gs, prs = [], [], [], []
    centers = [(30.0 * (i % 4), 30.0 * (i // 4)) for i in range(12)]
    for idx, (cx, cy) in enumerate(centers):
        t = idx % 3
        n_nuc, n_cyto = 18, 28
        ang = rng.uniform(0, 2 * np.pi, n_nuc + n_cyto)
        rad = np.concatenate([rng.uniform(0, 3.0, n_nuc), rng.uniform(3.0, 7.5, n_cyto)])
        xs.append(cx + rad * np.cos(ang))
        ys.append(cy + rad * np.sin(ang))
        g_cell = rng.choice(np.arange(t * 5, (t + 1) * 5), size=n_nuc + n_cyto)
        gs.append(g_cell)
        prs.append(np.concatenate([np.full(n_nuc, idx + 1, dtype=np.int64), np.zeros(n_cyto, dtype=np.int64)]))
    n_bg = 120
    xs.append(rng.uniform(-10, 100, n_bg))
    ys.append(rng.uniform(-10, 70, n_bg))
    gs.append(rng.integers(0, 15, n_bg))
    prs.append(np.zeros(n_bg, dtype=np.int64))

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    g = np.concatenate(gs).astype(np.int32)
    pr = np.concatenate(prs).astype(np.int64)

    r_cpu = septum.segment(x=x, y=y, gene_id=g, prior_cell_id=pr, backend="cpu", n_threads=4, compute_polygons=False)
    r_ref = septum.segment(x=x, y=y, gene_id=g, prior_cell_id=pr, backend="reference", n_threads=1, compute_polygons=False)
    assert np.array_equal(r_cpu.cell_id, r_ref.cell_id)
    assert np.allclose(r_cpu.posterior, r_ref.posterior, atol=1e-12, rtol=0.0)

    # Verify CUDA backend CPU-mock parity when torch is installed
    try:
        import torch
    except Exception:
        return
    from septum import cuda_backend
    ck = object.__new__(cuda_backend.CudaKernels)
    ck._torch = torch
    ck._dev = torch.device("cpu")
    ck._cpu = septum.solver._cpp_mod
    orig_sel = septum.solver._select_kernels
    septum.solver._select_kernels = lambda backend, n: (ck, "cuda_cpu_mock")
    try:
        r_cu = septum.segment(x=x, y=y, gene_id=g, prior_cell_id=pr, backend="cpu", n_threads=1, compute_polygons=False)
    finally:
        septum.solver._select_kernels = orig_sel
    assert np.array_equal(r_cpu.cell_id, r_cu.cell_id)
    assert np.allclose(r_cpu.posterior, r_cu.posterior, atol=1e-12, rtol=0.0)
