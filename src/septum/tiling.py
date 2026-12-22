"""Deterministic disjoint-core haloed tiling for megascale (10M-100M+) tissues.

This is strictly a runtime/memory scaling layer: it keeps peak RAM/VRAM bounded
by partitioning large datasets (``N > TILE_TRIGGER_N``) into overlapping core
tiles plus a scale-derived halo, running the exact same ``_segment_single``
solver per tile, and stitching prior-backed and unanchored cells deterministically
in canonical tile order so ``1t == Nt`` outputs remain identical.

Seam stitching preserves complete unanchored cells (never amputating halo tails
to background) and stores exact background posterior ``P0`` for every unassigned
transcript, using a four-level ownership priority:
  0 = unassigned / background
  1 = halo tail of an unanchored cell whose weighted centroid lies in a neighbor core
  2 = core of an unanchored cell whose weighted centroid lies in this tile's core
  3 = core of a prior-backed cell (stitched by original global prior ID)

Neighboring tiles segment a seam-crossing cell separately, so their centroids for it
can fall on opposite sides of the seam and each tile leaves it to the other. Such
cells are collected and kept after the last tile while most of their weight is
still unclaimed.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .solver import _EPS, _segment_single

TILE_TRIGGER_N = 1_500_000
TARGET_CORE_TX = 450_000
HALO_FACTOR_R0 = 12.0


def _estimate_global_scale(x: np.ndarray, y: np.ndarray, prior: np.ndarray | None, n_threads: int) -> float:
    """Estimate characteristic halo width in raw input coordinates (translation & scale invariant)."""
    x_min, x_max = float(x.min()), float(x.max())
    y_min, y_max = float(y.min()), float(y.max())
    span = math.hypot(x_max - x_min, y_max - y_min)
    if span <= 0.0:
        return 1.0
    if prior is not None and np.any(prior > 0):
        pos = prior > 0
        up, inv = np.unique(prior[pos], return_inverse=True)
        if up.size >= 4:
            cnt = np.bincount(inv, minlength=up.size).astype(np.float64)
            cx = np.bincount(inv, weights=x[pos], minlength=up.size) / np.maximum(cnt, 1.0)
            cy = np.bincount(inv, weights=y[pos], minlength=up.size) / np.maximum(cnt, 1.0)
            pts = np.column_stack([cx, cy])
            if pts.shape[0] > 100_000:
                ord_c = np.lexsort((cy, cx))
                pts = pts[ord_c[:: max(1, pts.shape[0] // 100_000)]]
            d, _ = cKDTree(pts).query(pts, k=2, workers=min(n_threads, 8))
            d_nn = float(np.median(d[:, 1]))
            if d_nn > 0.0:
                return 3.5 * d_nn
    # Histogram-density fallback when no prior nuclei exist (256x256 occupied-bin median)
    n_grid = 256
    bx = np.clip(((x - x_min) / max(x_max - x_min, _EPS) * n_grid).astype(np.int32), 0, n_grid - 1)
    by = np.clip(((y - y_min) / max(y_max - y_min, _EPS) * n_grid).astype(np.int32), 0, n_grid - 1)
    occ = np.bincount(bx * n_grid + by, minlength=n_grid * n_grid)
    occ_pos = occ[occ > 0]
    bin_area = (max(x_max - x_min, _EPS) / n_grid) * (max(y_max - y_min, _EPS) / n_grid)
    med_density = float(np.median(occ_pos)) / max(bin_area, _EPS)
    r0_est = math.sqrt(10.0 / max(math.pi * med_density, _EPS))
    return HALO_FACTOR_R0 * r0_est


def segment_tiled(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    g_arr: np.ndarray,
    z_arr: np.ndarray | None,
    pr_arr: np.ndarray | None,
    w_arr: np.ndarray,
    backend: str,
    n_threads: int,
    target_core_tx: int = TARGET_CORE_TX,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run deterministic disjoint-core haloed tiled segmentation."""
    n = x_arr.shape[0]
    nt = max(1, int(n_threads))
    halo = _estimate_global_scale(x_arr, y_arr, pr_arr, nt)

    x_min, x_max = float(x_arr.min()), float(x_arr.max())
    y_min, y_max = float(y_arr.min()), float(y_arr.max())
    wx = max(x_max - x_min, _EPS)
    wy = max(y_max - y_min, _EPS)

    n_tiles_target = max(1, int(math.ceil(n / float(max(target_core_tx, 100)))))
    aspect = math.sqrt(wx / wy)
    nx = max(1, int(round(math.sqrt(n_tiles_target) * aspect)))
    ny = max(1, int(math.ceil(n_tiles_target / nx)))
    while nx > 1 and (wx / nx) < 3.0 * halo:
        nx -= 1
    while ny > 1 and (wy / ny) < 3.0 * halo:
        ny -= 1

    if nx == 1 and ny == 1:
        cid, post, diag = _segment_single(x_arr, y_arr, g_arr, z_arr, pr_arr, w_arr, backend, nt)
        return cid, post, diag

    x_edges = np.linspace(x_min, x_max, nx + 1)
    y_edges = np.linspace(y_min, y_max, ny + 1)
    tx_bin = np.clip(np.floor((x_arr - x_min) / wx * nx).astype(np.int32), 0, nx - 1)
    ty_bin = np.clip(np.floor((y_arr - y_min) / wy * ny).astype(np.int32), 0, ny - 1)
    tile_id_arr = ty_bin * nx + tx_bin
    n_tiles = nx * ny
    order = np.argsort(tile_id_arr, kind="mergesort")
    counts = np.bincount(tile_id_arr, minlength=n_tiles)
    offsets = np.zeros(n_tiles + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)

    out_cid = np.zeros(n, dtype=np.int64)
    out_post = np.ones(n, dtype=np.float64)
    out_prio = np.zeros(n, dtype=np.int8)
    has_prior = pr_arr is not None and bool(np.any(pr_arr > 0))
    next_unanchored_id = (int(pr_arr.max()) + 1) if has_prior else 1

    # Seam-crossing unanchored cells this tile left to a neighbor: (transcripts, posterior, is_core)
    disowned: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    tiles_run = 0
    tiles_converged = 0
    total_outer = 0
    _t_r0: list[float] = []; _t_sig: list[float] = []; _t_sig_um: list[float] = []
    _t_sig_init: list[float] = []; _t_W: list[float] = []; _t_g: list[float] = []; _t_wz: list[float] = []
    backend_used = backend

    for ty in range(ny):
        y0, y1 = float(y_edges[ty]), float(y_edges[ty + 1])
        hy0 = y0 - halo if ty > 0 else y0 - 1.0
        hy1 = y1 + halo if ty < ny - 1 else y1 + 1.0
        for tx in range(nx):
            tid = ty * nx + tx
            if counts[tid] == 0:
                continue
            x0, x1 = float(x_edges[tx]), float(x_edges[tx + 1])
            hx0 = x0 - halo if tx > 0 else x0 - 1.0
            hx1 = x1 + halo if tx < nx - 1 else x1 + 1.0

            parts = []
            for dy in (-1, 0, 1):
                ny_i = ty + dy
                if ny_i < 0 or ny_i >= ny:
                    continue
                for dx in (-1, 0, 1):
                    nx_i = tx + dx
                    if nx_i < 0 or nx_i >= nx:
                        continue
                    nid = ny_i * nx + nx_i
                    s0, s1 = int(offsets[nid]), int(offsets[nid + 1])
                    if s1 == s0:
                        continue
                    idxs = order[s0:s1]
                    if dx == 0 and dy == 0:
                        parts.append(idxs)
                    else:
                        sx = x_arr[idxs]
                        sy = y_arr[idxs]
                        m = (sx >= hx0) & (sx <= hx1) & (sy >= hy0) & (sy <= hy1)
                        if np.any(m):
                            parts.append(idxs[m])
            if not parts:
                continue
            sel = np.concatenate(parts)
            is_core = tile_id_arr[sel] == tid

            cid_t, post_t, p0_t, diag_t = _segment_single(
                x_arr[sel], y_arr[sel], g_arr[sel],
                None if z_arr is None else z_arr[sel],
                None if pr_arr is None else pr_arr[sel],
                w_arr[sel], backend, nt, preserve_prior_ids=has_prior, return_p0=True,
            )
            tiles_run += 1
            if diag_t.get("converged", False):
                tiles_converged += 1
            total_outer += int(diag_t.get("n_outer", 0))
            _r0_t = float(diag_t.get("r0", 0.0))
            if _r0_t > 0.0:
                _t_r0.append(_r0_t)
            if "sigma_surf" in diag_t:
                _s_t = float(diag_t["sigma_surf"]); _t_sig.append(_s_t)
                if _r0_t > 0.0:
                    _t_sig_um.append(_s_t * _r0_t)
            if "sigma_surf_init" in diag_t:
                _t_sig_init.append(float(diag_t["sigma_surf_init"]))
            if "annulus_W_med" in diag_t and float(diag_t["annulus_W_med"]) > 0.0:
                _t_W.append(float(diag_t["annulus_W_med"]))
            if "annulus_g_med" in diag_t and float(diag_t["annulus_g_med"]) > 0.0:
                _t_g.append(float(diag_t["annulus_g_med"]))
            if "w_z" in diag_t: _t_wz.append(float(diag_t["w_z"]))
            backend_used = str(diag_t.get("backend", backend_used))

            # 1. Determine which unanchored cells are owned by this tile's core in O(n_tile)
            un_mask = (cid_t < 0) if has_prior else (cid_t > 0)
            if np.any(un_mask):
                # Map unanchored local IDs to compact 0..U-1 (sorted canonically: -1,-2,... or 1,2,...)
                raw_un = (-cid_t[un_mask]) if has_prior else cid_t[un_mask]
                uniq_u, inv_u = np.unique(raw_un, return_inverse=True)
                n_u = uniq_u.shape[0]
                sel_u = sel[un_mask]
                wu = w_arr[sel_u]
                wsum = np.bincount(inv_u, weights=wu, minlength=n_u)
                cx = np.bincount(inv_u, weights=wu * x_arr[sel_u], minlength=n_u) / np.maximum(wsum, _EPS)
                cy = np.bincount(inv_u, weights=wu * y_arr[sel_u], minlength=n_u) / np.maximum(wsum, _EPS)
                in_x = ((cx >= x0) | (tx == 0)) & ((cx < x1) | (tx == nx - 1))
                in_y = ((cy >= y0) | (ty == 0)) & ((cy < y1) | (ty == ny - 1))
                owned = in_x & in_y
                left = ~owned & (np.bincount(inv_u, weights=is_core[un_mask], minlength=n_u) > 0)
                if np.any(left):
                    post_u, core_u = post_t[un_mask], is_core[un_mask]
                    k = np.flatnonzero(left[inv_u])
                    k = k[np.argsort(inv_u[k], kind="mergesort")]
                    for m in np.split(k, np.flatnonzero(np.diff(inv_u[k])) + 1):
                        disowned.append((sel_u[m], post_u[m], core_u[m]))
                if np.any(owned):
                    n_own = int(np.sum(owned))
                    gid_by_u = np.zeros(n_u, dtype=np.int64)
                    gid_by_u[owned] = np.arange(next_unanchored_id, next_unanchored_id + n_own, dtype=np.int64)
                    next_unanchored_id += n_own

                    gids_tx = gid_by_u[inv_u]
                    keep_tx = gids_tx > 0
                    if np.any(keep_tx):
                        g_idx = sel_u[keep_tx]
                        g_val = gids_tx[keep_tx]
                        p_val = post_t[un_mask][keep_tx]
                        c_flag = is_core[un_mask][keep_tx]
                        # Core part: priority 2 (overwrites 0 and 1, and lower-posterior 2)
                        cm = c_flag
                        if np.any(cm):
                            gi, gv, pv = g_idx[cm], g_val[cm], p_val[cm]
                            cur_pr = out_prio[gi]
                            take = (cur_pr < 2) | ((cur_pr == 2) & (pv > out_post[gi]))
                            out_cid[gi[take]] = gv[take]
                            out_post[gi[take]] = pv[take]
                            out_prio[gi[take]] = 2
                        # Halo tail part: priority 1 (overwrites 0 and strictly lower-posterior 1)
                        hm = ~c_flag
                        if np.any(hm):
                            gi, gv, pv = g_idx[hm], g_val[hm], p_val[hm]
                            cur_pr = out_prio[gi]
                            take = (cur_pr == 0) | ((cur_pr == 1) & (pv > out_post[gi]))
                            out_cid[gi[take]] = gv[take]
                            out_post[gi[take]] = pv[take]
                            out_prio[gi[take]] = 1

            # 2. Prior-backed cells inside this tile's core: priority 3 (exact original global prior ID)
            if has_prior:
                pm = is_core & (cid_t > 0)
                if np.any(pm):
                    gi = sel[pm]
                    out_cid[gi] = cid_t[pm]
                    out_post[gi] = post_t[pm]
                    out_prio[gi] = 3

            # 3. Any remaining core transcript still unassigned gets exact background posterior P0
            bg_core = is_core & (~((cid_t > 0) if has_prior else np.zeros_like(is_core)))
            if np.any(bg_core):
                gi = sel[bg_core]
                still_bg = out_prio[gi] == 0
                if np.any(still_bg):
                    out_cid[gi[still_bg]] = 0
                    out_post[gi[still_bg]] = p0_t[bg_core][still_bg]

    # 4. Keep each seam-crossing cell that every tile left to a neighbor. The first tile's version
    #    claims the transcripts, so a second version of the same cell no longer holds a free majority.
    for gi, pv, core in disowned:
        free = out_prio[gi] == 0
        if 2.0 * float(np.sum(w_arr[gi[free]])) > float(np.sum(w_arr[gi])):
            out_cid[gi[free]] = next_unanchored_id
            out_post[gi[free]] = pv[free]
            out_prio[gi[free]] = np.where(core[free], 2, 1)
            next_unanchored_id += 1

    # Renumber final positive IDs compactly to 1..C_total in sorted ID order
    pos_all = out_cid > 0
    if np.any(pos_all):
        _, inv = np.unique(out_cid[pos_all], return_inverse=True)
        out_cid[pos_all] = inv + 1
        n_cells_total = int(inv.max()) + 1
    else:
        n_cells_total = 0

    diag = {
        "n_tx": int(n),
        "n_cells": int(n_cells_total),
        "backend": backend_used,
        "tiled": True,
        "n_tiles_grid": f"{nx}x{ny}",
        "n_tiles_x": int(nx),
        "n_tiles_y": int(ny),
        "n_tiles_run": int(tiles_run),
        "n_tiles_converged": int(tiles_converged),
        "halo_width": float(halo),
        "mean_outer": float(total_outer / max(tiles_run, 1)),
        "converged": bool(tiles_converged == tiles_run),
        "nan_count": int(np.sum(~np.isfinite(out_post))),
        "r0": float(np.median(_t_r0)) if _t_r0 else 1.0,
        "sigma_surf": float(np.median(_t_sig)) if _t_sig else 0.0,
        "sigma_surf_um": float(np.median(_t_sig_um)) if _t_sig_um else 0.0,
        "sigma_surf_init": float(np.median(_t_sig_init)) if _t_sig_init else 0.0,
        "annulus_W_med": float(np.median(_t_W)) if _t_W else 0.0,
        "annulus_g_med": float(np.median(_t_g)) if _t_g else 0.0,
        "w_z": float(np.median(_t_wz)) if _t_wz else 0.0,
    }
    return out_cid, out_post, diag
