"""Permanent regression tests for SEPTUM v0.6.0."""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial import cKDTree

import septum
from septum import _core, solver as _S


def test_v060_repool_type_aware_reach_cpp_ref_and_thread_parity() -> None:
    """C++ OpenMP repool_type_aware_reach matches NumPy fallback & is thread-invariant."""
    rng = np.random.default_rng(7)
    n_pr, K, k_lim = 300, 8, 128
    A = rng.uniform(5.0, 20.0, n_pr)
    B = rng.uniform(0.0, 40.0, n_pr)
    B[::11] = 0.0
    # Inject exact ties in lA/lB to exercise canonical tie-breaking
    A[3] = A[4] = A[5] = 10.0
    B[3] = B[4] = B[5] = 12.0
    Q = rng.dirichlet(np.ones(K) * 0.4, n_pr)
    xy = rng.uniform(0.0, 100.0, (n_pr, 2))
    _, cnn = cKDTree(xy).query(xy, k=k_lim)
    cnn = np.ascontiguousarray(cnn, dtype=np.int64)

    w_ref = _S._repool_type_aware_reach(A, B, 10, 1, Q, cnn, kernels=None)
    w_1t = _S._repool_type_aware_reach(A, B, 10, 1, Q, cnn, kernels=_core)
    w_4t = _S._repool_type_aware_reach(A, B, 10, 4, Q, cnn, kernels=_core)
    assert np.max(np.abs(w_ref - w_1t)) < 1e-12
    assert np.max(np.abs(w_1t - w_4t)) == 0.0
    assert np.all(w_1t[B == 0.0] == 0.0)


def test_v060_f1_minority_type_cytoplasm_recall() -> None:
    """A 1/6 minority distinct cell type with wide cytoplasm among compact neighbors keeps high recall."""
    rng = np.random.default_rng(11)
    probs = np.full((6, 60), 0.1)
    for k in range(6):
        probs[k, k * 10:(k + 1) * 10] = 6.0
    probs /= probs.sum(axis=1, keepdims=True)
    X, Y, G, P, YT, RC = [], [], [], [], [], []
    cid = 0
    for ix in range(14):
        for iy in range(14):
            cid += 1
            cx, cy = (ix + 0.5) * 16.0, (iy + 0.5) * 16.0
            k = (cid - 1) % 6
            is_r = k == 0
            a = rng.uniform(0.0, 2.0 * math.pi, 30)
            r = 2.2 * np.sqrt(rng.random(30))
            X.append(cx + r * np.cos(a)); Y.append(cy + r * np.sin(a))
            G.append(rng.choice(60, 30, p=probs[k])); P.append(np.full(30, cid))
            YT.append(np.full(30, cid)); RC.append(np.zeros(30, dtype=bool))
            nc, rhi = (90, 6.8) if is_r else (4, 2.5)
            a2 = rng.uniform(0.0, 2.0 * math.pi, nc)
            r2 = np.sqrt(rng.uniform(2.2 ** 2, rhi ** 2, nc))
            X.append(cx + r2 * np.cos(a2)); Y.append(cy + r2 * np.sin(a2))
            G.append(rng.choice(60, nc, p=probs[k])); P.append(np.zeros(nc, dtype=int))
            YT.append(np.full(nc, cid)); RC.append(np.full(nc, is_r, dtype=bool))
    X.append(rng.uniform(0.0, 224.0, 1500)); Y.append(rng.uniform(0.0, 224.0, 1500))
    G.append(rng.integers(0, 60, 1500)); P.append(np.zeros(1500, dtype=int))
    YT.append(np.zeros(1500, dtype=int)); RC.append(np.zeros(1500, dtype=bool))
    x, y, g, p, yt, rc = (np.concatenate(a) for a in (X, Y, G, P, YT, RC))
    res = septum.segment(x, y, g.astype(np.int32), prior_cell_id=p.astype(np.int64), n_threads=4)
    c = res.cell_id
    p2c: dict[int, int] = {}
    for u in np.unique(p[p > 0]):
        s = c[p == u]; s = s[s > 0]
        if s.size:
            vv, cc = np.unique(s, return_counts=True)
            p2c[int(u)] = int(vv[np.argmax(cc)])
    rec = float((c[rc] == np.array([p2c.get(int(u), -9) for u in yt[rc]])).mean())
    assert rec >= 0.85, f"Expected minority-type cytoplasm recall >= 0.85 (0.5.0 was ~0.70), got {rec:.4f}"


def test_v060_cent_far_and_pos_med_dup_invariance_and_no_warning() -> None:
    """cent_far + pos_med is invariant to 10x exact duplication and warning-free when B_raw == 0."""
    rng = np.random.default_rng(19)
    X, Y, P = [], [], []
    for ix in range(4):
        for iy in range(4):
            cid = ix * 4 + iy + 1
            cx, cy = ix * 20.0, iy * 20.0
            a = rng.uniform(0.0, 2.0 * math.pi, 30); r = 2.5 * np.sqrt(rng.random(30))
            X.append(cx + r * np.cos(a)); Y.append(cy + r * np.sin(a)); P.append(np.full(30, cid))
            if cid % 3 != 0:
                a2 = rng.uniform(0.0, 2.0 * math.pi, 20); r2 = np.sqrt(rng.uniform(2.5 ** 2, 5.0 ** 2, 20))
                X.append(cx + r2 * np.cos(a2)); Y.append(cy + r2 * np.sin(a2)); P.append(np.zeros(20, dtype=int))
    unanc = np.array([[10.0, 10.0], [30.0, 10.0], [10.0, 30.0], [30.0, 30.0]])
    for ux, uy in unanc:
        a = rng.uniform(0.0, 2.0 * math.pi, 60); r = 3.0 * np.sqrt(rng.random(60))
        X.append(ux + r * np.cos(a)); Y.append(uy + r * np.sin(a)); P.append(np.zeros(60, dtype=int))
    x = np.concatenate(X); y = np.concatenate(Y); pr = np.concatenate(P).astype(np.int32)
    pos = pr > 0; inv = pr[pos] - 1; cnt = np.bincount(inv, minlength=16)
    mx = np.bincount(inv, x[pos], minlength=16) / cnt; my = np.bincount(inv, y[pos], minlength=16) / cnt
    pts = np.ascontiguousarray(np.column_stack([x, y]))
    w1, g1 = _S._compute_local_annulus_reach(pts, pr, np.ones(len(x)), mx, my, 10, 16, 2, unanc_xy=unanc)
    w10, g10 = _S._compute_local_annulus_reach(
        np.tile(pts, (10, 1)), np.tile(pr, 10), np.ones(10 * len(x)), mx, my, 10, 16, 2, unanc_xy=unanc
    )
    assert np.max(np.abs(w10 - w1)) < 1e-12
    assert np.max(np.abs(g10 - g1)) < 1e-12
    # All-zero B_raw (only nuclear tx) must return 0 without RuntimeWarning
    w0, g0 = _S._compute_local_annulus_reach(pts[pos], pr[pos], np.ones(int(pos.sum())), mx, my, 10, 16, 2)
    assert np.all(w0 == 0.0) and np.all(g0 > 0.0)


def test_v060_transcript_centered_fake_nuclei_null() -> None:
    """Transcript-centered fake nuclei on uniform i.i.d. field yield zero false cells."""
    rng = np.random.default_rng(7)
    n = 40_000
    x = rng.uniform(0.0, 1000.0, n); y = rng.uniform(0.0, 1000.0, n)
    g = rng.integers(0, 100, n, dtype=np.int32)
    ix = rng.choice(n, 200, replace=False)
    d, i = cKDTree(np.column_stack([x[ix], y[ix]])).query(np.column_stack([x, y]), k=1)
    pr = np.where(d <= 4.0, i + 1, 0).astype(np.int64)
    res = septum.segment(x, y, g, prior_cell_id=pr, n_threads=4)
    assert res.n_cells == 0, f"Expected 0 cells on transcript-centered null, got {res.n_cells}"
