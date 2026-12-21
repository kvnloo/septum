"""Regression tests for chunked kNN queries and bounded peak memory in SEPTUM."""
from __future__ import annotations

import math
import tracemalloc
import warnings

import numpy as np
import pytest
from scipy.spatial import cKDTree

import septum
from septum import solver as _solver
from conftest import make_two_type_fixture


def test_query_knn_and_shell_log_r2_bit_exact_with_main(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunked kNN and shell log-r2 match main's unchunked formula bit-for-bit, including edge cases."""
    rng = np.random.default_rng(101)
    pts = rng.normal(size=(157, 2))
    # Inject 6 coincident points (k_s + 1) to exercise zero-distance shell entries
    pts[10:16] = pts[10]

    # Exact edge semantics matching the unchunked v0.3.0/v0.3.1 formula
    expected_zero = np.log(np.full(3, 1e-12, dtype=np.float64))
    assert np.array_equal(_solver._shell_log_r2(np.zeros((3, 4), dtype=np.float64), 1.0), expected_zero)

    special = np.array(
        [
            [1.0, np.nan, 2.0, 3.0],
            [1.0, np.inf, 2.0, 3.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    expected_special = np.array([np.nan, np.inf, 0.0], dtype=np.float64)
    expected_special[2] = expected_zero[0]
    assert np.array_equal(_solver._shell_log_r2(special, 2.0), expected_special, equal_nan=True)

    empty = np.empty((3, 0), dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        empty_got = _solver._shell_log_r2(empty, 1.0)
    assert np.array_equal(empty_got, np.full(3, np.nan, dtype=np.float64), equal_nan=True)

    k_g, k_s, k_b = 20, 5, 40
    d_full, nn_full = cKDTree(pts).query(pts, k=k_b + 1, workers=1)
    r0 = float(np.median(d_full[:, 10]))
    d_full_n = d_full / r0
    ref_ys = np.log(np.maximum(np.mean(d_full_n[:, k_s // 2 + 1 : k_s + 1] ** 2, axis=1), 1e-12))
    ref_yb = np.log(np.maximum(np.mean(d_full_n[:, k_b // 2 + 1 : k_b + 1] ** 2, axis=1), 1e-12))

    monkeypatch.setattr(_solver, "_KNN_CHUNK", 37)
    tree = cKDTree(pts)
    d_out, nn_out, b_raw = _solver._query_knn_with_shell_buf_chunked(tree, pts, k_g, k_b, 4)
    assert b_raw is not None and b_raw.shape == (pts.shape[0], k_b - k_b // 2)
    d_out_scaled = d_out.copy()
    ys, yb = _solver._compute_shell_log_r2_chunked(
        d_out_scaled, b_raw, k_s, k_b, r0, n_threads=4, scale_d_out=True
    )

    assert np.array_equal(d_out, d_full[:, : k_g + 1])
    assert np.array_equal(d_out_scaled, d_full[:, : k_g + 1] / r0)
    assert np.array_equal(nn_out, nn_full[:, : k_g + 1])
    assert np.array_equal(ys, ref_ys)
    assert np.array_equal(yb, ref_yb)

    # Verify contained (n <= 21), partial-overlap (22 <= n <= 40), and exact boundary (n = 41) big-shell regimes
    for n_sub, expect_buf, chunk_sz in (
        (12, False, 11),
        (21, False, 11),
        (22, True, 11),
        (30, True, 11),
        (40, True, 11),
        (41, True, 1),
    ):
        pts_sub = pts[:n_sub]
        k_g_s = min(_solver._K_GRAPH, n_sub - 1)
        k_d_s = min(_solver._K_DENS, k_g_s)
        k_s_s = min(max(2, k_d_s // 2), k_g_s)
        k_b_s = min(2 * k_g_s, n_sub - 1)
        df_s, nnf_s = cKDTree(pts_sub).query(pts_sub, k=k_b_s + 1, workers=1)
        r0_s = float(np.median(df_s[:, k_d_s]))
        dfn_s = df_s / r0_s
        ref_ys_s = np.log(np.maximum(np.mean(dfn_s[:, k_s_s // 2 + 1 : k_s_s + 1] ** 2, axis=1), 1e-12))
        ref_yb_s = np.log(np.maximum(np.mean(dfn_s[:, k_b_s // 2 + 1 : k_b_s + 1] ** 2, axis=1), 1e-12))
        monkeypatch.setattr(_solver, "_KNN_CHUNK", chunk_sz)
        do_s, nno_s, br_s = _solver._query_knn_with_shell_buf_chunked(cKDTree(pts_sub), pts_sub, k_g_s, k_b_s, 1)
        assert (br_s is not None) is expect_buf
        if expect_buf:
            assert br_s is not None and br_s.shape == (n_sub, k_b_s - max(k_b_s // 2 + 1, k_g_s + 1) + 1)
        ys_s, yb_s = _solver._compute_shell_log_r2_chunked(
            do_s, br_s, k_s_s, k_b_s, r0_s, n_threads=4, scale_d_out=True
        )
        assert np.array_equal(do_s, df_s[:, : k_g_s + 1] / r0_s)
        assert np.array_equal(nno_s, nnf_s[:, : k_g_s + 1])
        assert np.array_equal(ys_s, ref_ys_s)
        assert np.array_equal(yb_s, ref_yb_s)

    # Power-of-two extreme scale leaves (d / r0) strictly bit-exact against unscaled reference
    sc_pow2 = math.ldexp(1.0, -530)
    s_slice = d_full[:, k_s // 2 + 1 : k_s + 1]
    b_slice = d_full[:, k_b // 2 + 1 : k_b + 1]
    assert np.array_equal(_solver._shell_log_r2(s_slice * sc_pow2, r0 * sc_pow2), ref_ys)
    assert np.array_equal(_solver._shell_log_r2(b_slice * sc_pow2, r0 * sc_pow2), ref_yb)

    # Non-power-of-two extreme scale matches the unchunked divide-full-then-slice formula bit-for-bit
    sc_tiny = 1e-160
    d_tiny_n = (d_full * sc_tiny) / (r0 * sc_tiny)
    ref_ys_tiny = np.log(np.maximum(np.mean(d_tiny_n[:, k_s // 2 + 1 : k_s + 1] ** 2, axis=1), 1e-12))
    ref_yb_tiny = np.log(np.maximum(np.mean(d_tiny_n[:, k_b // 2 + 1 : k_b + 1] ** 2, axis=1), 1e-12))
    assert np.array_equal(_solver._shell_log_r2(s_slice * sc_tiny, r0 * sc_tiny), ref_ys_tiny)
    assert np.array_equal(_solver._shell_log_r2(b_slice * sc_tiny, r0 * sc_tiny), ref_yb_tiny)

    # Through cKDTree at 1e-100, matches unchunked cKDTree + reference formula bit-for-bit
    sc = 1e-100
    pts_sc = pts * sc
    d_full_sc, _ = cKDTree(pts_sc).query(pts_sc, k=k_b + 1, workers=1)
    d_full_sc_n = d_full_sc / (r0 * sc)
    ref_ys_sc = np.log(np.maximum(np.mean(d_full_sc_n[:, k_s // 2 + 1 : k_s + 1] ** 2, axis=1), 1e-12))
    ref_yb_sc = np.log(np.maximum(np.mean(d_full_sc_n[:, k_b // 2 + 1 : k_b + 1] ** 2, axis=1), 1e-12))
    do_sc, _, br_sc = _solver._query_knn_with_shell_buf_chunked(cKDTree(pts_sc), pts_sc, k_g, k_b, 1)
    ys_c, yb_c = _solver._compute_shell_log_r2_chunked(do_sc, br_sc, k_s, k_b, r0 * sc)
    assert np.array_equal(ys_c, ref_ys_sc)
    assert np.array_equal(yb_c, ref_yb_sc)


@pytest.mark.parametrize("mode", ["2d_prior", "2d_sf", "3d_prior", "dup_xy", "3d_dup_xy"])
def test_chunked_paths_bit_exact_across_chunk_sizes(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Chunking kNN and initial candidate assembly leaves outputs bit-identical."""
    x, y, g, pr, _, _ = make_two_type_fixture(seed=73, n_cells=10, tx_per_cell=60, G=24)
    z = None
    if mode == "2d_sf":
        pr = None
    elif mode == "3d_prior":
        rng = np.random.default_rng(74)
        for a_id, b_id in ((1, 2), (3, 4)):
            ma, mb = pr == a_id, pr == b_id
            x[mb] += float(np.mean(x[ma]) - np.mean(x[mb]))
            y[mb] += float(np.mean(y[ma]) - np.mean(y[mb]))
        z = np.where(pr % 2 == 0, 2.0, 12.0) + rng.normal(0.0, 0.8, size=len(x))
    elif mode in ("dup_xy", "3d_dup_xy"):
        if mode == "3d_dup_xy":
            for a_id, b_id in ((1, 2), (3, 4)):
                ma, mb = pr == a_id, pr == b_id
                x[mb] += float(np.mean(x[ma]) - np.mean(x[mb]))
                y[mb] += float(np.mean(y[ma]) - np.mean(y[mb]))
        x = np.round(x / 1.0) * 1.0
        y = np.round(y / 1.0) * 1.0
        if mode == "dup_xy":
            pr = None
        else:
            rng = np.random.default_rng(75)
            z = np.where(pr % 2 == 0, 2.0, 12.0) + rng.normal(0.0, 0.8, size=len(x))
        assert 3 <= len(np.unique(np.column_stack([x, y]), axis=0)) < len(x)

    seen_rows: list[int] = []
    orig_query = _solver._query_knn_with_shell_buf_chunked

    def _spy_query(tree, pts, k_out, k_b_stat, n_threads):
        seen_rows.append(pts.shape[0])
        return orig_query(tree, pts, k_out, k_b_stat, n_threads)

    monkeypatch.setattr(_solver, "_query_knn_with_shell_buf_chunked", _spy_query)
    monkeypatch.setattr(_solver, "_KNN_CHUNK", 100_000)
    r_big = septum.segment(x, y, g, z=z, prior_cell_id=pr, backend="cpu", n_threads=4)

    monkeypatch.setattr(_solver, "_KNN_CHUNK", 53)
    r_small = septum.segment(x, y, g, z=z, prior_cell_id=pr, backend="cpu", n_threads=4)

    if mode in ("3d_prior", "3d_dup_xy"):
        assert r_small.diagnostics["dim"] == 3
    if mode in ("dup_xy", "3d_dup_xy"):
        assert all(nrows < len(x) for nrows in seen_rows)

    assert np.array_equal(r_big.cell_id, r_small.cell_id)
    assert np.array_equal(r_big.posterior, r_small.posterior)
    assert r_small.diagnostics["nan_count"] == 0


def test_edge_paths_no_unbound_local_on_deletes() -> None:
    """Minimal and fallback paths (n=3, n_sites<3, no prior, single gene) execute cleanly."""
    # n=3 with dup xy forcing n_sites=2 (< 3) fallback to the main 2D else branch
    x_dup = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    y_dup = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    g_dup = np.array([0, 0, 0], dtype=np.int32)
    r_dup = septum.segment(x_dup, y_dup, g_dup, backend="cpu", n_threads=1)
    assert r_dup.diagnostics["n_tx"] == 3
    assert "r0" in r_dup.diagnostics
    assert r_dup.diagnostics["n_prior_cells"] == 0
    assert r_dup.diagnostics["nan_count"] == 0

    # n=3 with distinct xy, single gene, and prior covering all rows
    x3 = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    y3 = np.array([0.0, 0.5, 0.0], dtype=np.float64)
    g3 = np.array([0, 0, 0], dtype=np.int32)
    pr3 = np.array([1, 1, 1], dtype=np.int64)
    r3 = septum.segment(x3, y3, g3, prior_cell_id=pr3, backend="cpu", n_threads=1)
    assert r3.diagnostics["n_tx"] == 3
    assert "r0" in r3.diagnostics
    assert r3.diagnostics["n_prior_cells"] == 1
    assert r3.diagnostics["nan_count"] == 0


def test_run_chunked_pool_serial_parallel_and_error_propagation() -> None:
    """Chunk helper handles serial (nt=1, n<=chunk), parallel pool, tiny chunks, and errors."""
    seen_par: list[tuple[int, int, int]] = []
    _solver._run_chunked_pool(10, 3, 4, lambda s0, s1, qw: seen_par.append((s0, s1, qw)))
    assert all(qw == 1 for _, _, qw in seen_par)
    assert sorted(i for s0, s1, _ in seen_par for i in range(s0, s1)) == list(range(10))

    seen_nt1: list[tuple[int, int, int]] = []
    _solver._run_chunked_pool(10, 3, 1, lambda s0, s1, qw: seen_nt1.append((s0, s1, qw)))
    assert seen_nt1 == [(0, 3, 1), (3, 6, 1), (6, 9, 1), (9, 10, 1)]

    seen_single: list[tuple[int, int, int]] = []
    _solver._run_chunked_pool(10, 10, 4, lambda s0, s1, qw: seen_single.append((s0, s1, qw)))
    assert seen_single == [(0, 10, 4)]

    with pytest.raises(RuntimeError, match="boom"):
        def _fail(s0: int, _s1: int, _qw: int) -> None:
            if s0 >= 2:
                raise RuntimeError("boom")
        _solver._run_chunked_pool(100, 4, 4, _fail)


def test_peak_traced_memory_drops_without_full_knn_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Peak Python/NumPy tracemalloc avoids retaining full (N, 41) + (N, 21) + (N, 64) kNN matrices."""
    if _solver._cpp_mod is None:
        pytest.skip("Compiled C++20 extension required for 40k-transcript memory benchmark")
    rng = np.random.default_rng(89)
    xs, ys, gs, prs = [], [], [], []
    cid = 1
    for r_i in range(20):
        for c_i in range(20):
            cx, cy = 12.0 + c_i * 18.0, 12.0 + r_i * 18.0
            rad = 5.0 * np.sqrt(rng.uniform(0.0, 1.0, 100))
            ang = rng.uniform(0.0, 2.0 * np.pi, 100)
            xs.append(cx + rad * np.cos(ang))
            ys.append(cy + rad * np.sin(ang))
            ct = (r_i + c_i) % 4
            gs.append(rng.integers(ct * 8, (ct + 1) * 8, size=100, dtype=np.int32))
            prs.append(np.where(rad <= 2.6, cid, 0).astype(np.int64))
            cid += 1
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    g = np.concatenate(gs)
    pr = np.concatenate(prs)
    n = len(x)
    # raising=False lets this behavioral memory test fail on unchunked v0.3.0/v0.3.1
    monkeypatch.setattr(_solver, "_KNN_CHUNK", 1024, raising=False)
    tracemalloc.start()
    try:
        r = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=2)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert r.n_cells >= 360
    # tracemalloc covers Python/NumPy heap (not C++ std::vector or cKDTree C allocations).
    # Unchunked v0.3.0/v0.3.1 retains (N, 41) + (N, 21) + (N, 64) kNN matrices (~4,311 B/tx at N=40,000).
    # Keep a wide margin across Python/NumPy runner versions while still failing on unchunked v0.3.0.
    assert peak < 3_000 * n, f"peak traced memory too high: {peak / n:.1f} B/tx"
