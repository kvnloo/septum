from __future__ import annotations

import numpy as np

import septum
from septum import reference as ref
from conftest import canonicalize


def _make_elongated_block(x_off: float, y_off: float, n_c: int, cid_start: int, seed: int):
    rng = np.random.default_rng(seed)
    bx, by, bg, bpr = [], [], [], []
    for idx in range(n_c):
        cx = x_off + (idx % 4) * 20.0
        cy = y_off + (idx // 4) * 20.0
        rad = 4.5 * np.sqrt(rng.uniform(0.0, 1.0, 80))
        ang = rng.uniform(0.0, 2.0 * np.pi, 80)
        bx.append(cx + rad * np.cos(ang) * 2.5)
        by.append(cy + rad * np.sin(ang) * 0.4)
        ct = idx % 4
        bg.append(rng.integers(ct * 6, (ct + 1) * 6, 80, dtype=np.int32))
        bpr.append(np.where(rad <= 2.5, cid_start + idx, 0).astype(np.int32))
    return (
        np.concatenate(bx),
        np.concatenate(by),
        np.concatenate(bg),
        np.concatenate(bpr),
    )


def _check_kernel_shift_invariance(mod):
    rng = np.random.default_rng(7)
    n_pts = 100
    for dim in (2, 3):
        pts0 = rng.normal(0.0, 1.0, (n_pts, dim))
        offset = np.full((1, dim), 1e8, dtype=np.float64)
        pts_far = pts0 + offset
        # Exact quantized unshifted coordinates isolate covariance cancellation from input rounding of (pts0 + 1e8).
        pts_q = pts_far - offset
        w = np.ones(n_pts, dtype=np.float64)
        pr0 = np.zeros(n_pts, dtype=np.int32)
        cand = np.ones((n_pts, 1), dtype=np.int32)
        pfg = np.ones((n_pts, 1), dtype=np.float64)
        act0 = np.array([True], dtype=np.bool_)
        act1 = np.array([True], dtype=np.bool_)
        _, _, mu0, prec0, ld0 = mod.accumulate_moments_and_gaussians(
            pts_q, w, pr0, cand, pfg, np.zeros((1, dim)), 1.0, 0.0, act0, False, 0, 3.0, 3.0, 1
        )
        _, _, mu1, prec1, ld1 = mod.accumulate_moments_and_gaussians(
            pts_far, w, pr0, cand, pfg, offset, 1.0, 0.0, act1, False, 0, 3.0, 3.0, 1
        )
        assert np.max(np.abs((mu1 - offset) - mu0)) < 1e-7
        assert np.max(np.abs(prec1 - prec0)) < 1e-12
        assert abs(float(ld1[0] - ld0[0])) < 1e-12


def test_accumulate_moments_shift_invariant_reference_and_cpp():
    _check_kernel_shift_invariance(ref)
    try:
        from septum import _core as cpp
    except ImportError:
        cpp = None
    if cpp is not None:
        _check_kernel_shift_invariance(cpp)


def test_distant_tissue_section_stainfree_no_cancellation():
    xA, yA, gA, _ = _make_elongated_block(0.0, 0.0, 8, 1, seed=701)
    xB_near, yB_near, gB, _ = _make_elongated_block(200.0, 0.0, 4, 9, seed=702)
    xB_far, yB_far, _, _ = _make_elongated_block(1e8, 0.0, 4, 9, seed=702)

    r_near = septum.segment(
        np.concatenate([xA, xB_near]),
        np.concatenate([yA, yB_near]),
        np.concatenate([gA, gB]),
        backend="cpu",
        n_threads=2,
    )
    r_far = septum.segment(
        np.concatenate([xA, xB_far]),
        np.concatenate([yA, yB_far]),
        np.concatenate([gA, gB]),
        backend="cpu",
        n_threads=2,
    )
    nA = len(xA)
    # v0.7.0 recovers the exact 8 + 4 = 12 planted elongated cells without splitting;
    # block B remains 4x80 and must match bit-identically across the 1e8 shift below.
    assert r_near.n_cells == 12
    assert r_far.n_cells == r_near.n_cells
    assert np.array_equal(canonicalize(r_far.cell_id[nA:]), canonicalize(r_near.cell_id[nA:]))
