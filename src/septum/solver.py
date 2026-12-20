"""Core zero-tuning Bayesian spatial transcript-to-cell segmentation solver.

Formulates assignment as sparse log-domain unbalanced Optimal Transport with
an unconstrained extracellular Poisson background sink, product-of-experts
anisotropic spatial geometry, bounded leave-one-out mean-field Potts KDE
coupling, and a Marchenko-Pastur hierarchical Empirical-Bayes Dirichlet-
Multinomial gene model with regularized nuclear/cytoplasmic compartment shifts.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
import threading
import warnings
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.special import gammaln, polygamma

from . import reference as _ref_mod

try:
    from . import _core as _cpp_mod
except Exception:
    _cpp_mod = None

_EPS = 1e-12
_F64_INFO = np.finfo(np.float64)


def _pow2_scale(v: float) -> float:
    """Exact IEEE-754 power-of-two scaling factor keeping v / scale in O(1)."""
    _, exp = math.frexp(v)
    exp = min(max(exp, _F64_INFO.minexp), _F64_INFO.maxexp - 1)
    return math.ldexp(1.0, exp)


def _clamp_overflow(v: float) -> float:
    """Clamp genuine float64 overflow to finfo.max while preserving NaN."""
    return math.copysign(float(_F64_INFO.max), v) if math.isinf(v) else v


_MAD_TO_STD = 1.4826022185076024
_MAD_ARE = 0.3675
_V_MAD_GAMMA10 = 0.102624  # (1.482602 * MAD(ln Gamma(10)))^2
_SD_NORM_ORD2_4 = 0.6003793329  # exact sd(Z_(2:4)) for i.i.d. N(0, 1) (Godwin 1949; replaces 0.60)
_VALID_BACKENDS = ("auto", "cpu", "cuda", "reference")

# Dimensionless algorithmic constants (each audited in METHOD.md)
_K_GRAPH = 20
_K_DENS = 10
_K_MESO = 400
_K_MESO_MAX = 4000
_K_REG_TX = 20000.0
_M_MAX_CAP = 8000
_K_CAND = 10
_K_ANC = 64
_K_PROBE = 400
_PROBE_TARGET = 4000
_G_TOP_MP = 384
_K_TYPES_MAX = 24
_AREA_PCT = 95.0
_W_PRIOR_SIG = 0.15
_W_REG_BG = 0.02
_MAX_OUTER = 250
_MAX_SINK = 16
_SINK_TOL = 1e-4
_FLIP_TOL = 1e-3
_DELTA_CLIP = 3.0
_KNN_CHUNK = 65_536


def _sigmoid_clamped(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def _shell_log_r2(vals: np.ndarray, r0: float) -> np.ndarray:
    """Compute shell log-mean-square statistic in the unchunked reference operation order."""
    return np.log(np.maximum(np.mean((vals / r0) ** 2, axis=1), 1e-12))


def _run_chunked_pool(n: int, chunk: int, n_threads: int, fn) -> None:
    """Run fn(s0, s1, q_workers) over disjoint slices with bounded in-flight memory.

    When running in parallel, spawns a single ThreadPoolExecutor with q_workers=1
    per subchunk (sub = max(1, chunk // nt)) to avoid nested SciPy/OpenMP thread-pool
    respawns across chunks and keep glibc heap buffers warm.
    """
    if n <= 0:
        return
    nt_req = max(1, int(n_threads))
    nt = min(nt_req, os.cpu_count() or nt_req)
    if nt <= 1 or n <= chunk:
        for s0 in range(0, n, chunk):
            fn(s0, min(n, s0 + chunk), nt_req)
        return
    sub = max(1, chunk // nt)
    n_workers = min(nt, (n + sub - 1) // sub)
    next_idx = [0]
    lock = threading.Lock()

    def _worker() -> None:
        while True:
            with lock:
                s0 = next_idx[0]
                if s0 >= n:
                    return
                s1 = min(n, s0 + sub)
                next_idx[0] = s1
            try:
                fn(s0, s1, 1)
            except BaseException:
                with lock:
                    next_idx[0] = n
                raise

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_worker) for _ in range(n_workers)]
        try:
            for fut in futs:
                fut.result()
        finally:
            with lock:
                next_idx[0] = n


def _query_knn_with_shell_buf_chunked(
    tree: cKDTree,
    pts: np.ndarray,
    k_out: int,
    k_b_stat: int,
    n_threads: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Query k_b_stat+1 neighbors once in bounded chunks.

    Retains the first k_out+1 distance/index columns plus only the big-shell
    distance tail beyond k_out so shell log-mean-square statistics can be
    computed in the unchunked reference operation order after r0 is known
    without a second cKDTree query.
    """
    n = pts.shape[0]
    d_out = np.empty((n, k_out + 1), dtype=np.float64)
    nn_out = np.empty((n, k_out + 1), dtype=np.int64)
    b_lo = k_b_stat // 2 + 1
    b_hi = k_b_stat + 1
    # When b_hi <= k_out + 1, the big-shell slice already fits in d_out.
    # For normal n >= 41, k_out = 20 and b_lo = 21 == k_out + 1 (zero overlap).
    b_tail_start = max(b_lo, k_out + 1)
    b_raw = np.empty((n, b_hi - b_tail_start), dtype=np.float64) if b_hi > b_tail_start else None
    chunk = max(1, int(_KNN_CHUNK))

    def _run_chunk(s0: int, s1: int, q_workers: int) -> None:
        dc, nnc = tree.query(pts[s0:s1], k=k_b_stat + 1, workers=q_workers)
        if dc.ndim == 1:
            dc, nnc = dc[:, None], nnc[:, None]
        d_out[s0:s1] = dc[:, : k_out + 1]
        nn_out[s0:s1] = nnc[:, : k_out + 1]
        if b_raw is not None:
            b_raw[s0:s1] = dc[:, b_tail_start:b_hi]

    _run_chunked_pool(n, chunk, n_threads, _run_chunk)
    return d_out, nn_out, b_raw


def _compute_shell_log_r2_chunked(
    d_out: np.ndarray,
    b_raw: np.ndarray | None,
    k_s_stat: int,
    k_b_stat: int,
    r0: float,
    *,
    n_threads: int = 1,
    scale_d_out: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute shell log-mean-square statistics in bounded chunks in the unchunked order."""
    n = d_out.shape[0]
    k_out_cols = d_out.shape[1]
    ys = np.empty(n, dtype=np.float64)
    yb = np.empty(n, dtype=np.float64)
    s_lo = k_s_stat // 2 + 1
    s_hi = k_s_stat + 1
    b_lo = k_b_stat // 2 + 1
    b_hi = k_b_stat + 1
    chunk = max(1, int(_KNN_CHUNK))

    def _run_chunk(s0: int, s1: int, _q_workers: int) -> None:
        ys[s0:s1] = _shell_log_r2(d_out[s0:s1, s_lo:s_hi], r0)
        if b_raw is None:
            b_vals = d_out[s0:s1, b_lo:b_hi]
        elif b_lo >= k_out_cols:
            b_vals = b_raw[s0:s1]
        else:
            b_vals = np.concatenate((d_out[s0:s1, b_lo:k_out_cols], b_raw[s0:s1]), axis=1)
        yb[s0:s1] = _shell_log_r2(b_vals, r0)
        if scale_d_out:
            d_out[s0:s1] /= r0

    _run_chunked_pool(n, chunk, n_threads, _run_chunk)
    return ys, yb


def _satterthwaite_upper_shape(k: int) -> float:
    """Exact Welch-Satterthwaite Gamma shape of mean(r_j^2) over j = floor(k/2)+1..k under 2D Poisson."""
    a0 = k // 2
    s1 = s2 = 0.0
    for m in range(1, k + 1):
        c = float(min(k - a0, k - m + 1))
        s1 += c
        s2 += c * c
    return (s1 * s1) / max(s2, _EPS)


def _select_kernels(backend: str, n: int):
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"Unsupported backend '{backend}'; choose from {_VALID_BACKENDS}.")
    if backend == "reference":
        return _ref_mod, "reference"
    if _cpp_mod is None:
        warnings.warn(
            "SEPTUM compiled C++20 extension (_core) is unavailable; using the slow pure-Python "
            "reference backend. Reinstall with a C++20 compiler or pass backend='reference' to silence.",
            RuntimeWarning,
            stacklevel=3,
        )
    cpu_k = _cpp_mod if _cpp_mod is not None else _ref_mod
    cpu_name = "cpu_cpp20" if _cpp_mod is not None else "cpu_reference"
    if backend == "cpu":
        return cpu_k, cpu_name
    from . import cuda_backend
    if backend == "cuda":
        return cuda_backend.CudaKernels(cpu_k), "cuda_fp64"
    # "auto": prefer compiled C++20 (faster without host-device PCIe round-trips); use CUDA if no C++ ext.
    if _cpp_mod is None and cuda_backend.is_available() and n >= 150_000:
        return cuda_backend.CudaKernels(cpu_k), "cuda_fp64"
    return cpu_k, cpu_name


def _canonicalize_prior_ids(
    prior_raw: np.ndarray,
    xn: np.ndarray,
    yn: np.ndarray,
    zc: np.ndarray | None,
    w: np.ndarray,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Map positive prior IDs to 1..C sorted by (mean_x, mean_y, mean_z, -mass).

    Returns ``(canonical_ids, n_prior, orig_id_by_canon)`` where ``orig_id_by_canon[c - 1]``
    gives the original caller-supplied prior ID for canonical cell ``c``.
    """
    pos = prior_raw > 0
    if not np.any(pos):
        return np.zeros_like(prior_raw, dtype=np.int32), 0, np.empty(0, dtype=np.int64)
    uniq, inv = np.unique(prior_raw[pos], return_inverse=True)
    c_cnt = uniq.shape[0]
    w_pos = w[pos]
    mass = np.bincount(inv, weights=w_pos, minlength=c_cnt)
    mx = np.bincount(inv, weights=w_pos * xn[pos], minlength=c_cnt) / np.maximum(mass, _EPS)
    my = np.bincount(inv, weights=w_pos * yn[pos], minlength=c_cnt) / np.maximum(mass, _EPS)
    mz = (
        np.bincount(inv, weights=w_pos * zc[pos], minlength=c_cnt) / np.maximum(mass, _EPS)
        if zc is not None
        else np.zeros(c_cnt, dtype=np.float64)
    )
    order = np.lexsort((-mass, mz, my, mx))
    remap = np.empty(c_cnt, dtype=np.int32)
    remap[order] = np.arange(1, c_cnt + 1, dtype=np.int32)
    orig_by_canon = uniq[order].astype(np.int64)
    out = np.zeros_like(prior_raw, dtype=np.int32)
    out[pos] = remap[inv]
    return out, int(c_cnt), orig_by_canon


def _compute_prior_dm_significance(
    prior: np.ndarray, g: np.ndarray, w: np.ndarray, n_pr: int, n_genes: int
) -> tuple[float, float]:
    """Kish-weighted Cochran-Pearson Dirichlet-Multinomial overdispersion z-score and ICC."""
    if n_pr < 2 or n_genes <= 1:
        return 0.0, 0.0
    pos = prior > 0
    w_in = w[pos]
    g_in = g[pos]
    c_in = (prior[pos] - 1).astype(np.int32)
    tot_w = float(np.sum(w_in))
    if tot_w <= 0.0:
        return 0.0, 0.0
    cnt_c = np.bincount(c_in, weights=w_in, minlength=n_pr)
    w2_in = w_in * w_in
    w2_c = np.bincount(c_in, weights=w2_in, minlength=n_pr)
    tot_w2 = float(np.sum(w2_in))
    p_in = np.bincount(g_in, weights=w_in, minlength=n_genes) / tot_w
    keep_g = p_in > 0.0
    g_eff = int(np.sum(keep_g))
    if g_eff <= 1:
        return 0.0, 0.0
    mat = sp.coo_matrix((w_in, (c_in, g_in)), shape=(n_pr, n_genes), dtype=np.float64).tocsr()
    inv_p = np.zeros(n_genes, dtype=np.float64)
    inv_p[keep_g] = 1.0 / p_in[keep_g]
    c2_sum = float(np.sum(cnt_c * cnt_c))
    s_obs = float(np.sum((mat.data * mat.data) * inv_p[mat.indices]) - c2_sum)
    e0 = float(g_eff - 1) * (tot_w2 - c2_sum * (tot_w2 / (tot_w * tot_w)))
    denom = float(g_eff - 1) * float(np.sum(np.maximum(cnt_c * cnt_c - w2_c, 0.0)))
    if denom <= 0.0 or e0 <= 0.0:
        return 0.0, 0.0
    c_pos = int(np.sum(cnt_c > 0))
    df = max(1.0, float(c_pos - 1) * float(g_eff - 1))
    se = (e0 / df) * math.sqrt(2.0 * df)
    return (s_obs - e0) / max(se, _EPS), max(0.0, (s_obs - e0) / denom)


def _compute_local_prior_dm_z(
    prior: np.ndarray,
    g: np.ndarray,
    w: np.ndarray,
    mx: np.ndarray,
    my: np.ndarray,
    eval_idx: np.ndarray,
    n_pr: int,
    n_genes: int,
    k_loc: int,
    n_threads: int,
) -> np.ndarray:
    """Exact chunked sparse-matmul Kish-weighted DM z-score on each nucleus's k_loc nearest nuclei."""
    out = np.zeros(n_pr, dtype=np.float64)
    if eval_idx.size == 0 or n_pr < 2 or n_genes <= 1 or k_loc < 2:
        return out
    pos = prior > 0
    if not np.any(pos):
        return out
    w_in = w[pos]
    g_in = g[pos]
    c_in = (prior[pos] - 1).astype(np.int32)
    X = sp.coo_matrix((w_in, (c_in, g_in)), shape=(n_pr, n_genes), dtype=np.float64).tocsr()
    X.sum_duplicates()
    X.eliminate_zeros()
    X2 = X.multiply(X)
    cnt_c = np.asarray(X.sum(axis=1), dtype=np.float64).ravel()
    w2_c = np.bincount(c_in, weights=w_in * w_in, minlength=n_pr)
    c2_c = cnt_c * cnt_c
    pos_c = (cnt_c > 0.0).astype(np.float64)
    cents = np.column_stack([mx, my])
    k_q = min(int(k_loc), n_pr)
    _, nn = cKDTree(cents).query(cents[eval_idx], k=k_q, workers=n_threads)
    if k_q == 1:
        nn = nn[:, None]
    chunk = 256
    for s0 in range(0, eval_idx.size, chunk):
        s1 = min(s0 + chunk, eval_idx.size)
        blk = nn[s0:s1]
        m = blk.shape[0]
        rows = np.repeat(np.arange(m, dtype=np.int32), k_q)
        cols = blk.ravel().astype(np.int32)
        A = sp.csr_matrix((np.ones(rows.size, dtype=np.float64), (rows, cols)), shape=(m, n_pr))
        S1 = (A @ X).tocsr()
        S2 = (A @ X2).tocsr()
        S1.eliminate_zeros()
        S1_inv = S1.copy()
        S1_inv.data = 1.0 / np.maximum(S1_inv.data, _EPS)
        tot_w = A @ cnt_c
        tot_w2 = A @ w2_c
        c2_sum = A @ c2_c
        cp = A @ pos_c
        ge = np.diff(S1.indptr).astype(np.float64)
        rsum = np.asarray(S2.multiply(S1_inv).sum(axis=1), dtype=np.float64).ravel()
        s_obs = tot_w * rsum - c2_sum
        e0 = (ge - 1.0) * (tot_w2 - c2_sum * (tot_w2 / np.maximum(tot_w * tot_w, _EPS)))
        df = np.maximum(1.0, (cp - 1.0) * np.maximum(ge - 1.0, 0.0))
        valid = (ge > 1.0) & (cp > 1.0) & (tot_w > 0.0) & (e0 > 0.0)
        if np.any(valid):
            se = (e0[valid] / df[valid]) * np.sqrt(2.0 * df[valid])
            out[eval_idx[s0:s1][valid]] = (s_obs[valid] - e0[valid]) / np.maximum(se, _EPS)
    return out


def _fit_cell_type_hierarchy(
    X: sp.csr_matrix,
    cell_mass: np.ndarray,
    active: np.ndarray,
    p_global: np.ndarray,
    alpha_knn: float,
    s_gene: float,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Deterministic Marchenko-Pastur hierarchical multinomial-mixture EB gene model."""
    n_cells, n_genes = X.shape
    if n_genes <= 1 or s_gene <= 1e-6 or n_cells < 4:
        return np.ones((n_cells, 1), dtype=np.float64), p_global[None, :].copy(), max(alpha_knn, 1e6), 1

    good = active & (cell_mass >= 5.0)
    idx_good = np.nonzero(good)[0]
    c_act = idx_good.shape[0]
    if c_act < 6:
        return np.ones((n_cells, 1), dtype=np.float64), p_global[None, :].copy(), max(alpha_knn, 10.0), 1

    Xg = X[idx_good]
    ng = cell_mass[idx_good]
    p_safe = np.maximum(p_global, _EPS)

    Xg_sq = Xg.copy()
    Xg_sq.data = Xg_sq.data * Xg_sq.data
    inv_ng = 1.0 / np.maximum(ng, 1.0)
    col_sum_sq = np.asarray(Xg_sq.multiply(inv_ng[:, None]).sum(axis=0)).ravel()
    col_sum = np.asarray(Xg.sum(axis=0)).ravel()
    total_ng = float(np.sum(ng))
    p_emp = col_sum / max(total_ng, 1.0)
    chi2_g = np.maximum((col_sum_sq - total_ng * p_emp * p_emp) / np.maximum(p_emp + 1.0 / n_genes, _EPS), 0.0)

    g_top = min(n_genes, _G_TOP_MP)
    sel = np.lexsort((-p_emp, -chi2_g))[:g_top] if n_genes > g_top else np.arange(n_genes, dtype=np.int32)

    Xs = Xg[:, sel].toarray()
    ps = np.maximum(p_emp[sel], 1.0 / max(total_ng, float(n_genes)))
    ps /= np.sum(ps)
    ns = Xs.sum(axis=1)
    Z = (Xs - ns[:, None] * ps[None, :]) / np.sqrt(np.maximum(ns, 1.0)[:, None] * ps[None, :] + 1.0)
    Z -= Z.mean(axis=0, keepdims=True)
    cov = (Z.T @ Z) / float(c_act)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = eigvals[::-1]
    eigvecs = eigvecs[:, ::-1]

    mp_edge = (1.0 + math.sqrt(float(g_top) / float(c_act))) ** 2
    r_mp = int(np.sum(eigvals > mp_edge))
    k_types = max(1, min(r_mp + 1, _K_TYPES_MAX, c_act // 3))

    if k_types == 1:
        phi = p_safe[None, :].copy()
        phi /= phi.sum(axis=1, keepdims=True)
        return np.ones((n_cells, 1), dtype=np.float64), phi, max(alpha_knn, 1.0), 1

    r_use = min(k_types, eigvecs.shape[1])
    U = Z @ eigvecs[:, :r_use]
    u_norm = np.linalg.norm(U, axis=1)
    Un = U / np.maximum(u_norm, _EPS)[:, None]

    # Deterministic farthest-point seeding (invariant to eigenvector signs & gene/row permutations)
    seeds = np.empty(k_types, dtype=np.int64)
    first = int(np.argmax(u_norm))
    seeds[0] = first
    min_d2 = np.maximum(0.0, 2.0 - 2.0 * (Un @ Un[first]))
    for k in range(1, k_types):
        min_d2[seeds[:k]] = -1.0
        nxt = int(np.argmax(min_d2))
        seeds[k] = nxt
        min_d2 = np.minimum(min_d2, np.maximum(0.0, 2.0 - 2.0 * (Un @ Un[nxt])))

    alpha_prior = min(max(alpha_knn, 10.0), 500.0)
    assign = np.argmax(Un @ Un[seeds].T, axis=1)
    phi = np.empty((k_types, n_genes), dtype=np.float64)
    pi_k = np.full(k_types, 1.0 / k_types, dtype=np.float64)
    for k in range(k_types):
        mk = assign == k
        cnt_k = np.asarray(Xg[mk].sum(axis=0)).ravel() if np.any(mk) else np.zeros(n_genes, dtype=np.float64)
        prof = cnt_k + alpha_prior * p_safe
        phi[k] = prof / np.sum(prof)

    scale_c = alpha_prior / (alpha_prior + ng)
    qg = np.full((c_act, k_types), 1.0 / k_types, dtype=np.float64)
    for _ in range(10):
        log_phi = np.log(np.maximum(phi, _EPS))
        logits = (Xg @ log_phi.T) * scale_c[:, None] + np.log(np.maximum(pi_k, 1e-6))[None, :]
        logits -= np.max(logits, axis=1, keepdims=True)
        ew = np.exp(logits)
        qg = ew / np.maximum(ew.sum(axis=1, keepdims=True), 1e-300)
        pi_k = (qg.sum(axis=0) + 1.0) / (float(c_act) + float(k_types))
        counts_k = qg.T @ Xg + alpha_prior * p_safe[None, :]
        phi = counts_k / np.maximum(counts_k.sum(axis=1, keepdims=True), 1e-300)

    log_phi = np.log(np.maximum(phi, _EPS))
    scale_all = alpha_prior / (alpha_prior + np.maximum(cell_mass, 0.0))
    logits_all = (X @ log_phi.T) * scale_all[:, None] + np.log(np.maximum(pi_k, 1e-6))[None, :]
    logits_all -= np.max(logits_all, axis=1, keepdims=True)
    ew_all = np.exp(logits_all)
    q_all = ew_all / np.maximum(ew_all.sum(axis=1, keepdims=True), 1e-300)

    mu_s = np.maximum(qg @ phi[:, sel], 1.0 / max(total_ng, float(n_genes)))
    mu_s /= mu_s.sum(axis=1, keepdims=True)
    s_res = float(np.sum(((Xs - ns[:, None] * mu_s) ** 2) / mu_s))
    e_res = float(max(g_top - 1, 1)) * float(np.sum(ns)) * max(1.0 - float(k_types) / float(c_act), 0.1)
    d_res = float(max(g_top - 1, 1)) * float(np.sum(ns * np.maximum(ns - 1.0, 0.0)))
    rho_within = max(0.0, (s_res - e_res) / max(d_res, 1.0)) * s_gene
    alpha_within = min(max((1.0 - rho_within) / max(rho_within, 1e-5), 5.0), 1e6)
    return q_all, phi, alpha_within, k_types


def _half_decay_radius(radii: list[float], vals: list[float]) -> float:
    v0 = vals[0]
    v_floor = max(0.0, min(vals[-1], v0))
    span = v0 - v_floor
    if span <= _EPS:
        return max(1.0, radii[min(2, len(radii) - 1)])
    target = v_floor + 0.5 * span
    for idx in range(1, len(vals)):
        if vals[idx] <= target:
            vp, vc = vals[idx - 1], vals[idx]
            frac = (vp - target) / max(vp - vc, _EPS)
            return max(
                1.0,
                math.exp(math.log(max(radii[idx - 1], 1e-6)) + frac * (math.log(max(radii[idx], 1e-6)) - math.log(max(radii[idx - 1], 1e-6)))),
            )
    return max(1.0, radii[-1])


def _estimate_correlation_radius(
    coords: np.ndarray,
    g: np.ndarray,
    p_global: np.ndarray,
    log_lam_s: np.ndarray,
    s_gene: float,
    n_threads: int,
    k_probe_req: int | None = None,
) -> float:
    """Domain-decoupled, smooth s_gene-blended half-decay correlation radius in R_0 units."""
    n = coords.shape[0]
    k_target = max(_K_PROBE, int(k_probe_req)) if k_probe_req is not None else _K_PROBE
    k_phys = min(k_target, _K_MESO_MAX, n - 1)
    if k_phys < 12:
        return 1.5
    rad_ord = None
    stride = max(1, n // _PROBE_TARGET)
    stride_p = max(1, int(math.ceil(float(k_phys) / float(_K_MESO))))
    if stride > 1 or (stride_p > 1 and n > 2 * _K_MESO):
        cx_m = float(np.mean(coords[:, 0]))
        cy_m = float(np.mean(coords[:, 1]))
        r2 = np.round((coords[:, 0] - cx_m) ** 2 + (coords[:, 1] - cy_m) ** 2, 10)
        rad_ord = np.argsort(r2, kind="mergesort")
    q_idx = np.arange(n, dtype=np.int64) if stride == 1 else rad_ord[::stride].astype(np.int64)
    if stride_p > 1 and n > 2 * _K_MESO:
        th_p = np.sort(rad_ord[::stride_p]).astype(np.int64)
        k_probe = min(int(math.ceil(float(k_phys) / float(stride_p))), th_p.size - 1)
        dq, nnq_sub = cKDTree(coords[th_p]).query(coords[q_idx], k=k_probe + 1, workers=n_threads)
        nnq = th_p[nnq_sub]
    else:
        k_probe = k_phys
        dq, nnq = cKDTree(coords).query(coords[q_idx], k=k_probe + 1, workers=n_threads)
    edges = [] if (k_probe >= 40 and stride_p == 1) else [1]
    e_cur = _K_DENS
    while e_cur <= k_probe + 1:
        edges.append(e_cur)
        e_cur *= 2
    if edges[-1] < k_probe + 1:
        edges.append(k_probe + 1)
    if len(edges) < 3:
        return max(1.0, float(np.median(dq[:, -1])))

    radii = [float(np.median(dq[:, a:b])) for a, b in zip(edges[:-1], edges[1:])]
    mean_ll = float(np.mean(log_lam_s))
    var_ll = max(float(np.var(log_lam_s)), _EPS)
    vq = log_lam_s[q_idx] - mean_ll
    vals_d = [
        max(0.0, float(np.mean(vq[:, None] * (log_lam_s[nnq[:, a:b]] - mean_ll))) / var_ll)
        for a, b in zip(edges[:-1], edges[1:])
    ]
    r_dens_c = _half_decay_radius(radii, vals_d)

    if p_global.shape[0] > 1 and s_gene > 1e-6:
        n_genes = p_global.shape[0]
        wg = 1.0 / (p_global + 1.0 / float(n_genes))
        e0 = float(np.sum((p_global ** 2) * wg))
        gq = g[q_idx]
        wgq = wg[gq]
        vals_g = [
            max(0.0, float(np.mean((g[nnq[:, a:b]] == gq[:, None]) * wgq[:, None])) - e0)
            for a, b in zip(edges[:-1], edges[1:])
        ]
        r_gene_c = _half_decay_radius(radii, vals_g)
        return max(1.0, s_gene * r_gene_c + (1.0 - s_gene) * r_dens_c)
    return r_dens_c


def _discover_density_peaks(
    kernels,
    coords: np.ndarray,
    log_lam_s: np.ndarray,
    lam: np.ndarray,
    nn: np.ndarray,
    prior: np.ndarray,
    h_mode: float,
    r_nuc_med: float,
    lam_thresh: np.ndarray,
    kappa_prior: float,
    n_threads: int,
) -> np.ndarray:
    """Discover non-maximum-suppressed local density peaks above local ``lam_thresh``."""
    is_max, _ = kernels.find_local_maxima_and_prior_cover(nn, log_lam_s, prior, n_threads)
    cand_idx = np.nonzero(is_max & (lam > lam_thresh))[0]
    if cand_idx.size == 0:
        return np.empty(0, dtype=np.int64)
    cand_idx = cand_idx[np.lexsort((cand_idx, -log_lam_s[cand_idx]))]

    # Suppress peaks only within a prior nucleus's own core (never an entire neighbor-cell spacing away)
    if kappa_prior > 1e-6 and np.any(prior > 0):
        r_pr_sup = kappa_prior * max(2.0 * r_nuc_med, 1.0 * h_mode)
        dp, _ = cKDTree(coords[prior > 0]).query(coords[cand_idx], k=1, workers=n_threads)
        cand_idx = cand_idx[dp > r_pr_sup]
        if cand_idx.size == 0:
            return np.empty(0, dtype=np.int64)

    r_nms = max(h_mode, 1.0)
    pk_tree = cKDTree(coords[cand_idx])
    nbrs = pk_tree.query_ball_tree(pk_tree, r=r_nms)
    suppressed = np.zeros(cand_idx.shape[0], dtype=np.bool_)
    kept = []
    for a in range(cand_idx.shape[0]):
        if suppressed[a]:
            continue
        kept.append(int(cand_idx[a]))
        for b in nbrs[a]:
            if b > a:
                suppressed[b] = True
    return np.asarray(kept, dtype=np.int64)


def _merge_compatible_peak_cells(
    kernels,
    nn: np.ndarray,
    log_lam_s: np.ndarray,
    cid: np.ndarray,
    cand: np.ndarray,
    Pfg: np.ndarray,
    d_surf: np.ndarray,
    has_surf: np.ndarray,
    X_cg: sp.csr_matrix,
    cell_mass: np.ndarray,
    m_nuc_c: np.ndarray,
    active: np.ndarray,
    p_global: np.ndarray,
    alpha_0: float,
    kappa_prior: float,
    k_d: int,
    use_gene: bool,
    n_threads: int,
) -> int:
    """Deterministically merge adjacent unanchored cells when DM Bayes factor > 0 across a non-valley bridge."""
    n_cells = active.shape[0]
    if n_cells < 2:
        return 0
    elig = active & ((kappa_prior * m_nuc_c) < 1.5)
    if int(np.sum(elig)) < 1:
        return 0
    act_m = cell_mass[active & (cell_mass > 0.0)]
    if act_m.size == 0:
        return 0
    act_pr = cell_mass[active & (~elig) & (cell_mass > 0.0)]
    if act_pr.size > 0:
        m_ref = kappa_prior * float(np.median(act_pr)) + (1.0 - kappa_prior) * float(np.median(act_m))
    else:
        m_ref = float(np.median(act_m))
    max_merged_mass = 2.0 * m_ref
    # Smoothly disables the prior-absorption guard when prior trust kappa_prior -> 0.
    half_cell_mass = m_ref / max(2.0 * kappa_prior, 1e-6)
    psi_d = float(polygamma(1, k_d))

    n = cid.shape[0]
    cell_peak = np.full(n_cells, -1e9, dtype=np.float64)
    pos_idx = np.nonzero(cid > 0)[0]
    if pos_idx.size > 0:
        np.maximum.at(cell_peak, cid[pos_idx] - 1, log_lam_s[pos_idx])

    nbr = nn[:, 1 : k_d + 1]
    ca = np.repeat(cid, k_d)
    cb = cid[nbr.ravel()]
    keep = (ca > 0) & (cb > 0) & (ca != cb)
    if not np.any(keep):
        return 0
    ca_k = ca[keep]
    cb_k = cb[keep]
    ia = (np.minimum(ca_k, cb_k) - 1).astype(np.int64)
    ib = (np.maximum(ca_k, cb_k) - 1).astype(np.int64)
    # Never merge two concordant prior-anchored nuclei; allow unanchored fragments to merge into a matching cell
    ek = elig[ia] | elig[ib]
    if not np.any(ek):
        return 0
    ia = ia[ek]
    ib = ib[ek]
    rows_e = np.repeat(np.arange(n, dtype=np.int64), k_d)[keep][ek]
    cols_e = nbr.ravel()[keep][ek]
    bridge_ll = 0.5 * (log_lam_s[rows_e] + log_lam_s[cols_e])

    pair_key = ia * np.int64(n_cells) + ib
    order = np.argsort(pair_key, kind="mergesort")
    pk_s = pair_key[order]
    bl_s = bridge_ll[order]
    starts = np.concatenate(([0], np.nonzero(pk_s[1:] != pk_s[:-1])[0] + 1))
    ends = np.append(starts[1:], pk_s.shape[0])
    counts = ends - starts
    u_keys = pk_s[starts]
    u_a = (u_keys // np.int64(n_cells)).astype(np.int64)
    u_b = (u_keys % np.int64(n_cells)).astype(np.int64)

    a_vec = max(min(alpha_0, 200.0), 5.0) * p_global
    a_sum = float(np.sum(a_vec))
    lg_asum = float(gammaln(a_sum))
    lml_cache: dict[int, float] = {}

    def _dm_lml(ind: np.ndarray, dat: np.ndarray) -> float:
        av = a_vec[ind]
        return lg_asum - float(gammaln(a_sum + float(np.sum(dat)))) + float(np.sum(gammaln(av + dat) - gammaln(av)))

    def _get_lml(ci: int) -> float:
        v = lml_cache.get(ci)
        if v is None:
            s0, s1 = X_cg.indptr[ci], X_cg.indptr[ci + 1]
            v = _dm_lml(X_cg.indices[s0:s1], X_cg.data[s0:s1])
            lml_cache[ci] = v
        return v

    candidates = []
    for idx in range(u_keys.shape[0]):
        ec = int(counts[idx])
        if ec < 8:
            continue
        a, b = int(u_a[idx]), int(u_b[idx])
        both_elig = bool(elig[a] and elig[b])
        if cell_mass[a] + cell_mass[b] > max_merged_mass:
            continue
        # Do not absorb a full-sized (>= m_ref / 2) unanchored cell into an adjacent prior-anchored cell.
        min_ab = min(float(cell_mass[a]), float(cell_mass[b]))
        if (not both_elig) and min_ab >= half_cell_mass:
            continue
        # Extreme-value saddle depth for max(log_lam_s) over min(m_a, m_b) / k_d Gamma(k_d) disks.
        saddle_drop = math.sqrt(psi_d * 2.0 * math.log(max(min_ab / float(k_d), math.e)))
        if float(np.median(bl_s[starts[idx] : ends[idx]])) < min(cell_peak[a], cell_peak[b]) - saddle_drop:
            continue
        if use_gene:
            rs = (X_cg[a] + X_cg[b]).tocsr()
            bf = _dm_lml(rs.indices, rs.data) - _get_lml(a) - _get_lml(b)
            if bf <= 0.0:
                continue
            score_m = bf + 0.1 * float(ec)
        else:
            score_m = float(ec)
        # Coalesce unanchored fragments into whole cells before testing absorption into prior-anchored cells.
        candidates.append((0 if both_elig else 1, -score_m, a, b))

    if not candidates:
        return 0
    candidates.sort()
    parent = np.arange(n_cells, dtype=np.int64)
    comp_mass = cell_mass.copy()

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merged = 0
    for _, _, a, b in candidates:
        ra, rb = _find(a), _find(b)
        if ra == rb or ((not elig[ra]) and (not elig[rb])) or comp_mass[ra] + comp_mass[rb] > max_merged_mass:
            continue
        if (elig[ra] != elig[rb]) and min(float(comp_mass[ra]), float(comp_mass[rb])) >= half_cell_mass:
            continue
        if (not elig[rb]) and elig[ra]:
            ra, rb = rb, ra
        elif (elig[ra] == elig[rb]) and (comp_mass[rb] > comp_mass[ra] or (comp_mass[rb] == comp_mass[ra] and rb < ra)):
            ra, rb = rb, ra
        parent[rb] = ra
        comp_mass[ra] += comp_mass[rb]
        active[rb] = False
        merged += 1

    if merged == 0:
        return 0
    for ci in range(n_cells):
        parent[ci] = _find(ci)
    kernels.remap_merged_candidates(cand, Pfg, d_surf, has_surf, parent, n_threads)
    return merged


def _compute_gene_reliability(
    X_cg: sp.csr_matrix,
    cell_mass: np.ndarray,
    active: np.ndarray,
    q_type: np.ndarray,
    phi_type: np.ndarray,
    s_gene: float,
) -> np.ndarray:
    """Data-derived per-gene reliability beta_g in [0, 1] with zero tuning constants.

    Combines exact Bayesian cell-type information gain ``1 - exp(-I_g)`` where
    ``I_g = KL(P(type | g) || P(type))`` with the positive-part James-Stein shrinkage
    factor ``max(0, 1 - (C_act - 1) / T_g)`` on the per-gene Pearson chi-square
    statistic ``T_g`` across active cells (handles ``K_types = 1`` and within-type
    variation continuously).
    """
    n_genes = X_cg.shape[1]
    if n_genes <= 1 or s_gene <= 1e-6:
        return np.zeros(n_genes, dtype=np.float64)
    idx_g = np.nonzero(active & (cell_mass >= 5.0))[0]
    c_act = idx_g.shape[0]
    if c_act < 4:
        return np.ones(n_genes, dtype=np.float64)

    qg = q_type[idx_g]
    ng = cell_mass[idx_g]
    pi_k = qg.sum(axis=0)
    pi_k = pi_k / max(float(pi_k.sum()), _EPS)
    p_mix = np.maximum(pi_k @ phi_type, 1e-300)
    r_kg = (pi_k[:, None] * phi_type) / p_mix[None, :]
    log_ratio = np.log(np.maximum(r_kg, 1e-300)) - np.log(np.maximum(pi_k[:, None], 1e-300))
    info_g = np.maximum(np.sum(np.where(r_kg > 0.0, r_kg * log_ratio, 0.0), axis=0), 0.0)
    b_kl = 1.0 - np.exp(-info_g)

    Xg = X_cg[idx_g]
    tot = float(ng.sum())
    col_sum = np.asarray(Xg.sum(axis=0)).ravel()
    p_emp = col_sum / max(tot, 1.0)
    Xg_sq = Xg.copy()
    Xg_sq.data = Xg_sq.data * Xg_sq.data
    col_ss = np.asarray(Xg_sq.multiply((1.0 / np.maximum(ng, 1.0))[:, None]).sum(axis=0)).ravel()
    t_g = np.where(col_sum > 0.0, np.maximum(col_ss / np.maximum(p_emp, 1e-300) - tot * p_emp, 0.0), 0.0)
    df0 = max(float(c_act - 1), 1.0)
    b_js = np.clip(1.0 - df0 / np.maximum(t_g, _EPS), 0.0, 1.0)
    return np.ascontiguousarray(np.maximum(b_kl, b_js), dtype=np.float64)


def _update_cell_gene_norms(
    X: sp.csr_matrix,
    m_nuc_c: np.ndarray,
    m_cyto_c: np.ndarray,
    q_type: np.ndarray,
    phi_type: np.ndarray,
    m_nuc_g: np.ndarray,
    m_cyto_g: np.ndarray,
    alpha_within: float,
    active: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_cells = X.shape[0]
    if float(np.max(np.abs(m_nuc_g - 1.0))) < 1e-6:
        return np.ones(n_cells, dtype=np.float64), np.ones(n_cells, dtype=np.float64)
    base_n = q_type @ (phi_type @ m_nuc_g)
    base_c = q_type @ (phi_type @ m_cyto_g)
    obs_n = np.asarray(X @ m_nuc_g).ravel()
    obs_c = np.asarray(X @ m_cyto_g).ravel()
    avg_den = np.maximum(m_nuc_c * base_n + m_cyto_c * base_c + alpha_within, _EPS)
    z_n = np.where(active, np.clip((obs_n + alpha_within * base_n) / avg_den, 0.1, 10.0), 1.0)
    z_c = np.where(active, np.clip((obs_c + alpha_within * base_c) / avg_den, 0.1, 10.0), 1.0)
    return z_n, z_c


def _segment_single(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    g_arr: np.ndarray,
    z_arr: np.ndarray | None,
    pr_arr: np.ndarray | None,
    w_arr: np.ndarray,
    backend: str,
    n_threads: int,
    preserve_prior_ids: bool = False,
    return_p0: bool = False,
):
    """Run exact single-tile SEPTUM segmentation on validated arrays."""
    n = x_arr.shape[0]
    kernels, backend_used = _select_kernels(backend, n)
    nt = max(1, int(n_threads))

    def _pack_ret(c_out, p_out, p0_out, d_out):
        return (c_out, p_out, p0_out, d_out) if return_p0 else (c_out, p_out, d_out)

    if n < 3:
        return _pack_ret(
            np.zeros(n, dtype=np.int64),
            np.ones(n, dtype=np.float64),
            np.ones(n, dtype=np.float64),
            {"n_tx": n, "n_cells": 0, "backend": backend_used, "converged": True, "nan_count": 0},
        )

    _, g_compact = np.unique(g_arr, return_inverse=True)
    g_compact = g_compact.astype(np.int32)
    n_genes = int(g_compact.max()) + 1
    g_freq = np.bincount(g_compact, weights=w_arr, minlength=n_genes)

    # Pre-scale raw coordinates unconditionally by an exact power of two so centering never overflows
    raw_max_xy = max(float(np.max(np.abs(x_arr))), float(np.max(np.abs(y_arr))))
    if raw_max_xy <= 0.0:
        return _pack_ret(
            np.zeros(n, dtype=np.int64),
            np.ones(n, dtype=np.float64),
            np.ones(n, dtype=np.float64),
            {"n_tx": n, "n_cells": 0, "backend": backend_used, "converged": True, "nan_count": 0, "degenerate_coords": True},
        )
    pre_scale_xy = _pow2_scale(raw_max_xy)
    x_pre = x_arr / pre_scale_xy
    y_pre = y_arr / pre_scale_xy

    # Translation-invariant centering
    x_c = x_pre - float(np.median(x_pre))
    y_c = y_pre - float(np.median(y_pre))
    max_abs_xy = max(float(np.max(np.abs(x_c))), float(np.max(np.abs(y_c))))
    if max_abs_xy <= 0.0:
        return _pack_ret(
            np.zeros(n, dtype=np.int64),
            np.ones(n, dtype=np.float64),
            np.ones(n, dtype=np.float64),
            {"n_tx": n, "n_cells": 0, "backend": backend_used, "converged": True, "nan_count": 0, "degenerate_coords": True},
        )
    post_scale_xy = _pow2_scale(max_abs_xy)
    x_s = x_c / post_scale_xy
    y_s = y_c / post_scale_xy
    span_xy = math.hypot(float(np.ptp(x_s)), float(np.ptp(y_s)))

    has_z_input = z_arr is not None and bool(np.min(z_arr) < np.max(z_arr))
    if has_z_input:
        z_pre_scale = _pow2_scale(float(np.max(np.abs(z_arr))))
        z_pre = z_arr / z_pre_scale
        z_c = z_pre - float(np.median(z_pre))
    else:
        z_pre_scale = 1.0
        z_c = np.zeros(n, dtype=np.float64)
    has_prior = pr_arr is not None and bool(np.any(pr_arr > 0))

    # Canonical row ordering: injective relabel- & permutation-invariant gene spatial signature
    # prevents ties when multiple equal-frequency genes share identical binned (x, y) coordinates.
    inv_gf = 1.0 / np.maximum(g_freq, _EPS)
    g_mx = np.round(np.bincount(g_compact, weights=w_arr * x_s, minlength=n_genes) * inv_gf / span_xy, 10)
    g_my = np.round(np.bincount(g_compact, weights=w_arr * y_s, minlength=n_genes) * inv_gf / span_xy, 10)
    g_mr2 = np.round(
        np.bincount(g_compact, weights=w_arr * (x_s * x_s + y_s * y_s), minlength=n_genes) * inv_gf / (span_xy * span_xy),
        10,
    )
    row_order = np.lexsort((g_mr2[g_compact], g_my[g_compact], g_mx[g_compact], g_freq[g_compact], w_arr, z_c, y_s, x_s))
    xs = np.ascontiguousarray(x_s[row_order], dtype=np.float64)
    ys = np.ascontiguousarray(y_s[row_order], dtype=np.float64)
    if has_z_input:
        zs_raw = z_c[row_order]
        z_max_abs = float(np.max(np.abs(zs_raw)))
        _, e_max = math.frexp(z_max_abs)
        e_max = min(max(e_max, _F64_INFO.minexp), _F64_INFO.maxexp - 1)
        z_unit_scale = math.ldexp(1.0, e_max)
        z_std_unit = float(np.std(zs_raw / z_unit_scale))
        _, e_std = math.frexp(z_std_unit) if z_std_unit > 0.0 else (0.0, 0)
        e_post = min(max(e_max + e_std, _F64_INFO.minexp), _F64_INFO.maxexp - 1)
        z_post_scale = math.ldexp(1.0, e_post)
        zn = np.ascontiguousarray(zs_raw / z_post_scale, dtype=np.float64)
    else:
        z_post_scale = 1.0
        zn = None
    gs = np.ascontiguousarray(g_compact[row_order], dtype=np.int32)
    ws = np.ascontiguousarray(w_arr[row_order], dtype=np.float64)
    prs_raw = np.ascontiguousarray(pr_arr[row_order], dtype=np.int64) if has_prior else np.zeros(n, dtype=np.int64)
    w_tot = float(kernels.deterministic_sum_1d(ws))

    # 2D unique-site detection for exact scale/density on binned assays (e.g. Visium HD)
    k_g = min(_K_GRAPH, n - 1)
    k_d = min(_K_DENS, k_g)
    pts2_raw = np.ascontiguousarray(np.column_stack([xs, ys]), dtype=np.float64)
    has_dup_xy = bool(np.any((xs[1:] == xs[:-1]) & (ys[1:] == ys[:-1])))
    if has_dup_xy:
        u_pts, site_inv = np.unique(pts2_raw, axis=0, return_inverse=True)
        n_sites = u_pts.shape[0]
        if n_sites < n and n_sites >= 3:
            w_site = np.ascontiguousarray(np.bincount(site_inv, weights=ws, minlength=n_sites), dtype=np.float64)
            ks_g = min(_K_GRAPH, n_sites - 1)
            ks_d = min(_K_DENS, ks_g)
            ks_b = min(2 * ks_g, n_sites - 1)
            k_s_stat = min(max(2, ks_d // 2), ks_g)
            k_b_stat = ks_b
            du_raw, nnu, bu_raw = _query_knn_with_shell_buf_chunked(cKDTree(u_pts), u_pts, ks_g, k_b_stat, nt)
            r0 = float(np.median(du_raw[:, ks_d]))
            if r0 <= 0.0:
                r0 = span_xy / math.sqrt(float(n_sites))
            ys_u, yb_u = _compute_shell_log_r2_chunked(
                du_raw, bu_raw, k_s_stat, k_b_stat, r0, n_threads=nt, scale_d_out=True
            )
            del bu_raw
            du_n = du_raw
            lam_u, log_lam_su = kernels.compute_density_and_smooth(du_n, nnu, w_site, ks_d, 1.0, nt)
            lam2 = np.ascontiguousarray(lam_u[site_inv], dtype=np.float64)
            log_lam2_s = np.ascontiguousarray(log_lam_su[site_inv], dtype=np.float64)
            rk_stat = np.ascontiguousarray(du_n[:, ks_d], dtype=np.float64)
            rk_stat_n = rk_stat[site_inv]
            log_r2_s_n = np.ascontiguousarray(ys_u[site_inv], dtype=np.float64)
            log_r2_b_n = np.ascontiguousarray(yb_u[site_inv], dtype=np.float64)
            k_d_stat = ks_d
            n_stat = n_sites
            del du_raw, du_n, nnu, ys_u, yb_u, lam_u, log_lam_su, u_pts, site_inv, w_site
        else:
            has_dup_xy = False

    if not has_dup_xy:
        k_s_stat = min(max(2, k_d // 2), k_g)
        k_b_stat = min(2 * k_g, n - 1)
        d2_raw, nn2, b2_raw = _query_knn_with_shell_buf_chunked(cKDTree(pts2_raw), pts2_raw, k_g, k_b_stat, nt)
        rk_raw = d2_raw[:, k_d]
        r0 = float(np.median(rk_raw))
        if r0 <= 0.0:
            pos_rk = rk_raw[rk_raw > 0.0]
            r0 = float(np.median(pos_rk)) if pos_rk.size > 0 else span_xy / math.sqrt(float(n))
        log_r2_s_n, log_r2_b_n = _compute_shell_log_r2_chunked(
            d2_raw, b2_raw, k_s_stat, k_b_stat, r0, n_threads=nt, scale_d_out=True
        )
        del b2_raw, rk_raw
        d2_n = d2_raw
        lam2, log_lam2_s = kernels.compute_density_and_smooth(d2_n, nn2, ws, k_d, 1.0, nt)
        rk_stat = np.ascontiguousarray(d2_n[:, k_d], dtype=np.float64)
        rk_stat_n = rk_stat
        k_d_stat = k_d
        n_stat = n
        del d2_raw
    else:
        d2_raw, nn2 = cKDTree(pts2_raw).query(pts2_raw, k=k_g + 1, workers=nt)
        nn2 = np.ascontiguousarray(nn2, dtype=np.int64)
        d2_raw /= r0
        d2_n = d2_raw
        del d2_raw

    xn = xs / r0
    yn = ys / r0
    r0_diag = _clamp_overflow((r0 * post_scale_xy) * pre_scale_xy)

    area_i = ws / np.maximum(lam2, _EPS)
    area_cap = float(np.percentile(area_i, _AREA_PCT))
    area_capped = np.ascontiguousarray(np.minimum(area_i, area_cap), dtype=np.float64)
    eff_area = max(float(kernels.deterministic_sum_1d(area_capped)), _EPS)
    lam_ref = w_tot / eff_area

    # 3. Local inhomogeneous-Poisson null calibration (quadratic multi-scale Fano ratio + pair-excluded MMD^2)
    log_r2 = 2.0 * np.log(np.maximum(rk_stat, 1e-6))
    log_r2_n = np.ascontiguousarray(2.0 * np.log(np.maximum(rk_stat_n, 1e-6)), dtype=np.float64)
    psi1 = _V_MAD_GAMMA10 if k_d_stat == 10 else float(polygamma(1, k_d_stat))
    psi_s = float(polygamma(1, _satterthwaite_upper_shape(k_s_stat)))
    psi_b = float(polygamma(1, _satterthwaite_upper_shape(k_b_stat)))
    mad_lr = _MAD_TO_STD * float(np.median(np.abs(log_r2 - float(np.median(log_r2)))))
    v_obs_rob = mad_lr * mad_lr
    n_eff_s = max(float(n_stat) / float(k_d_stat), 2.0)
    z_crit = math.sqrt(2.0 * math.log(max(n_eff_s, float(n_genes), 20.0)))
    z_crit_loc = math.sqrt(2.0 * math.log(max(float(n), float(n_genes), 20.0)))

    p_global = g_freq / max(w_tot, _EPS)
    if n_genes > 1:
        wg = np.ascontiguousarray(1.0 / (p_global + 1.0 / float(n_genes)), dtype=np.float64)
        s_edge, w_edge, w2_edge = kernels.pearson_homophily_sums(nn2, gs, ws, wg, k_d, nt)
        mu_p = float(np.sum((p_global ** 2) * wg))
        e_edge = w_edge * mu_p
        var_p = float(np.sum((p_global ** 2) * (wg ** 2)) - mu_p * mu_p)
        v_edge = 2.0 * w2_edge * max(var_p, 1e-18)
        z_gene = (s_edge - e_edge) / math.sqrt(max(v_edge, 1e-18))
        denom_rho = w_edge * float(np.sum(p_global * (1.0 - p_global) * wg))
        rho_raw = max(0.0, (s_edge - e_edge) / max(denom_rho, 1e-18))
    else:
        wg = np.ones(1, dtype=np.float64)
        var_p = 0.0
        z_gene = 0.0
        rho_raw = 0.0

    # Canonicalize prior IDs before computing local-maxima prior coverage
    if has_prior:
        prior_c, n_pr, orig_prior_by_canon = _canonicalize_prior_ids(prs_raw, xn, yn, zn, ws)
    else:
        prior_c, n_pr, orig_prior_by_canon = np.zeros(n, dtype=np.int32), 0, np.empty(0, dtype=np.int64)

    is_max2, _ = kernels.find_local_maxima_and_prior_cover(nn2, log_lam2_s, prior_c, nt)
    m_idx = np.nonzero(is_max2)[0].astype(np.int64)
    if m_idx.size == 0:
        m_idx = np.arange(0, n, max(1, n // 64), dtype=np.int64)

    # SO(2)-invariant centroid and principal axis of normalized (xn, yn)
    xm_g = float(kernels.deterministic_sum_1d(xn)) / float(n)
    ym_g = float(kernels.deterministic_sum_1d(yn)) / float(n)
    dx_g = xn - xm_g
    dy_g = yn - ym_g
    cxx = float(kernels.deterministic_sum_1d(dx_g * dx_g))
    cyy = float(kernels.deterministic_sum_1d(dy_g * dy_g))
    cxy = float(kernels.deterministic_sum_1d(dx_g * dy_g))
    tr_c = 0.5 * (cxx + cyy)
    df_c = 0.5 * (cxx - cyy)
    rd_c = math.hypot(df_c, cxy)
    if rd_c > 1e-12 * (tr_c + 1e-30):
        ux, uy = ((df_c + rd_c), cxy) if df_c >= 0.0 else (-cxy, (df_c - rd_c))
        inv_u = 1.0 / math.hypot(ux, uy)
        ux *= inv_u
        uy *= inv_u
    else:
        ux, uy = 1.0, 0.0

    pts2_n = np.ascontiguousarray(np.column_stack([xn, yn]), dtype=np.float64)
    # Cap candidate maxima evaluated by k_meso via SO(2)-invariant radial-rank striding (O(1) on huge tiles)
    r2_all = np.round(dx_g * dx_g + dy_g * dy_g, 10)
    if m_idx.size > _M_MAX_CAP:
        ro_m = np.argsort(r2_all[m_idx], kind="mergesort")
        stride_mx = max(1, m_idx.size // _M_MAX_CAP)
        m_idx = np.sort(m_idx[ro_m[::stride_mx]])

    # Compute 2D prior geometry early so f_cov, paired annulus contrast, and k_meso scale with physical cell size
    if n_pr > 0:
        pr_pos2 = np.nonzero(prior_c > 0)[0]
        inv_p2 = prior_c[pr_pos2] - 1
        w_pr_2d = np.bincount(inv_p2, weights=ws[pr_pos2], minlength=n_pr)
        w_pr_tot2 = float(kernels.deterministic_sum_1d(w_pr_2d))
        mx2 = np.bincount(inv_p2, weights=ws[pr_pos2] * xn[pr_pos2], minlength=n_pr) / np.maximum(w_pr_2d, _EPS)
        my2 = np.bincount(inv_p2, weights=ws[pr_pos2] * yn[pr_pos2], minlength=n_pr) / np.maximum(w_pr_2d, _EPS)
        r_nuc_2d = max(float(np.median(np.hypot(xn[pr_pos2] - mx2[inv_p2], yn[pr_pos2] - my2[inv_p2]))), 0.5)
        scale_est = max(0.85 * w_tot, w_pr_tot2) / max(w_pr_tot2, _EPS)
        m_cell_est = float(np.median(w_pr_2d)) * scale_est
    else:
        pr_pos2 = np.empty(0, dtype=np.int64)
        w_pr_2d = np.empty(0, dtype=np.float64)
        r_nuc_2d = 0.0
        h_pre = _estimate_correlation_radius(pts2_n, gs, p_global, log_lam2_s, 0.0, nt)
        m_cell_est = max(100.0, math.pi * h_pre * h_pre * lam_ref)

    # Self-scaling cell-density-adaptive mesoscale window (~3 cells, bounded to [400, 4000] transcripts)
    k_meso_phys = int(np.clip(round(3.0 * m_cell_est), _K_MESO, _K_MESO_MAX))
    stride_m = max(1, int(math.ceil(float(k_meso_phys) / float(_K_MESO))))
    if stride_m > 1 and n > 2 * _K_MESO:
        rad_order = np.argsort(r2_all, kind="mergesort")
        th_idx = np.sort(rad_order[::stride_m]).astype(np.int64)
        if th_idx.size <= _K_MESO:
            th_idx = None
    else:
        th_idx = None

    if th_idx is not None:
        tree_meso = cKDTree(pts2_n[th_idx])
        k_q = min(_K_MESO, th_idx.size - 1)
        thin_scale = float(n) / float(th_idx.size)
        k_meso_eff = min(float(k_q) * thin_scale, float(n - 1))
    else:
        tree_meso = cKDTree(pts2_n)
        k_q = min(_K_MESO, n - 1)
        thin_scale = 1.0
        k_meso_eff = float(k_q)

    n_m = m_idx.shape[0]
    z_sp_m = np.empty(n_m, dtype=np.float64)
    z_gn_m = np.empty(n_m, dtype=np.float64)
    lam_meso_m = np.empty(n_m, dtype=np.float64)
    do_gene_loc = n_genes > 1
    chunk_m = 4096
    for s0 in range(0, n_m, chunk_m):
        s1 = min(n_m, s0 + chunk_m)
        mi_c = np.ascontiguousarray(m_idx[s0:s1], dtype=np.int64)
        dm_c, nnm_c = tree_meso.query(pts2_n[mi_c], k=k_q + 1, workers=nt)
        if th_idx is not None:
            nnm_orig = th_idx[nnm_c]
            nnm_orig[:, 0] = mi_c
            dm_c = np.ascontiguousarray(dm_c, dtype=np.float64)
            nnm_c = np.ascontiguousarray(nnm_orig, dtype=np.int64)
        else:
            dm_c = np.ascontiguousarray(dm_c, dtype=np.float64)
            nnm_c = np.ascontiguousarray(nnm_c, dtype=np.int64)
        zsp_c, zgn_c, lm_c, _ = kernels.local_null_statistics(
            xn, yn, ws, log_r2_s_n, log_r2_n, log_r2_b_n, gs, wg, mi_c, dm_c, nnm_c,
            k_s_stat, k_b_stat, psi_s, psi_b, thin_scale, var_p, ux, uy, do_gene_loc, nt,
        )
        z_sp_m[s0:s1] = zsp_c
        z_gn_m[s0:s1] = zgn_c
        lam_meso_m[s0:s1] = lm_c * thin_scale

    # Null standardization: z_sp_m uses the analytical Cochran-DOF Fisher-z scaling without empirical offset/divisor;
    # 2nd-order-stat MMD^2 z_gn has mean <= 0 across all G (up to zero-inflated G=5000) and sd ~ 0.58.
    # Regional-median Stouffer pooling is outlier- and step-proof via the CLT-Gaussian sample median.
    z_sp_s = z_sp_m
    z_gn_s = z_gn_m / _SD_NORM_ORD2_4

    m_tree = cKDTree(pts2_n[m_idx])
    tx_per_m = max(float(n) / max(float(n_m), 1.0), 1.0)
    k_cap = max(12, min(400, int(round(0.15 * n_m))))
    k_reg_sp = int(np.clip(round(_K_REG_TX / tx_per_m), min(12, n_m), min(k_cap, n_m)))
    k_reg_gn = int(np.clip(round(1.5 * _K_REG_TX / tx_per_m), min(12, n_m), min(k_cap, n_m))) if do_gene_loc else 0
    k_reg_q = max(k_reg_sp, k_reg_gn)
    if k_reg_sp >= 12 and n_m >= 12:
        _, nm_reg = m_tree.query(pts2_n[m_idx], k=k_reg_q, workers=nt)
        n_ind_sp = max((float(k_reg_sp) * tx_per_m) / max(k_meso_eff, 1.0), 1.0)
        z_med_sp = np.median(z_sp_s[nm_reg[:, :k_reg_sp]], axis=1) * math.sqrt(2.0 * n_ind_sp / math.pi)
        if do_gene_loc and k_reg_gn >= 12:
            n_ind_gn = max((float(k_reg_gn) * tx_per_m) / max(k_meso_eff, 1.0), 1.0)
            z_med_gn = np.median(z_gn_s[nm_reg[:, :k_reg_gn]], axis=1) * math.sqrt(2.0 * n_ind_gn / math.pi)
        else:
            z_med_gn = z_gn_m
    else:
        z_med_sp = np.zeros_like(z_sp_m)
        z_med_gn = np.zeros_like(z_gn_m)

    s_sp_pt = 1.0 / (1.0 + np.exp(-np.clip(0.5 * (np.maximum(0.0, z_sp_m) ** 2 - z_crit_loc ** 2), -50.0, 50.0)))
    s_gn_pt = 1.0 / (1.0 + np.exp(-np.clip(0.5 * (np.maximum(0.0, z_gn_m) ** 2 - z_crit_loc ** 2), -50.0, 50.0)))
    if k_reg_sp >= 12 and n_m >= 12:
        s_sp_rg = 1.0 / (1.0 + np.exp(-np.clip(0.5 * (np.maximum(0.0, z_med_sp) ** 2 - z_crit_loc ** 2), -50.0, 50.0)))
        s_gn_rg = 1.0 / (1.0 + np.exp(-np.clip(0.5 * (np.maximum(0.0, z_med_gn) ** 2 - z_crit_loc ** 2), -50.0, 50.0))) if (do_gene_loc and k_reg_gn >= 12) else np.zeros_like(s_gn_pt)
    else:
        s_sp_rg = np.zeros_like(s_sp_pt)
        s_gn_rg = np.zeros_like(s_gn_pt)
    s_sp_m = 1.0 - (1.0 - s_sp_pt) * (1.0 - s_sp_rg)
    s_gn_m = 1.0 - (1.0 - s_gn_pt) * (1.0 - s_gn_rg)
    s_loc_m = 1.0 - (1.0 - s_sp_m) * (1.0 - s_gn_m)

    # Smoothly broadcast local null field to all N molecules via noisy-OR over k_b nearest maxima (SO(2) invariant)
    k_b = min(12, n_m)
    _, nm_k = m_tree.query(pts2_n, k=k_b, workers=nt)
    if k_b == 1:
        nm_k = nm_k[:, None]
    nm_1 = nm_k[:, 0]
    s_loc_i = np.ascontiguousarray(1.0 - np.prod(1.0 - np.clip(s_loc_m[nm_k], 0.0, 1.0 - _EPS), axis=1), dtype=np.float64)
    z_crit_m = math.sqrt(2.0 * math.log(max(float(n_m), float(n_genes), 20.0)))
    s_gn_pt_m = 1.0 / (1.0 + np.exp(-np.clip(0.5 * (np.maximum(0.0, z_gn_m) ** 2 - z_crit_m ** 2), -50.0, 50.0)))
    s_gn_pk_i = np.ascontiguousarray(1.0 - np.prod(1.0 - np.clip(s_gn_pt_m[nm_k], 0.0, 1.0 - _EPS), axis=1), dtype=np.float64)
    lam_meso_i = np.ascontiguousarray(lam_meso_m[nm_1], dtype=np.float64)
    bf_gate_loc_i = np.minimum(0.0, np.log(np.maximum(s_loc_i, _EPS) / np.maximum(1.0 - s_loc_i, _EPS)))
    del tree_meso, m_tree, nm_k, nm_1

    # Global summary diagnostics derived strictly from local statistics (no separate global switch)
    z_space = float(np.max(np.maximum(z_sp_m, z_med_sp))) if n_m > 0 else 0.0
    s_space = float(np.max(s_sp_m)) if n_m > 0 else 0.0
    s_gene_loc_max = float(np.max(s_gn_m)) if n_m > 0 else 0.0
    s_gene_glob = _sigmoid_clamped(0.5 * (max(0.0, z_gene) ** 2 - z_crit ** 2))
    s_gene = s_gene_loc_max
    rho_knn = s_gene * rho_raw
    alpha_knn = (1.0 - rho_knn) / max(rho_knn, 1e-6)
    v_excess = max(0.0, v_obs_rob - psi1)
    r_dens = s_space * v_excess / max(v_excess + psi1, _EPS)
    s_signal = float(np.max(s_loc_m)) if n_m > 0 else 0.0

    # Prior concordance kappa_prior: strictly local per-nucleus signal + local k=_K_ANC Kish-weighted DM gene concordance
    # (no dataset-pooled sqrt(n_ok) annulus test, so per-nucleus acceptance is invariant to N at constant density).
    if n_pr > 0:
        pr_tree2 = cKDTree(pts2_n[pr_pos2])
        s_pr_loc_c = np.bincount(inv_p2, weights=ws[pr_pos2] * s_loc_i[pr_pos2], minlength=n_pr) / np.maximum(w_pr_2d, _EPS)
        z_crit_pr = z_crit
        need_dm = np.nonzero(s_pr_loc_c < 0.999999)[0]
        if need_dm.size > 0 and n_pr >= 2 and n_genes > 1:
            z_dm_c = _compute_local_prior_dm_z(prior_c, gs, ws, mx2, my2, need_dm, n_pr, n_genes, min(_K_ANC, n_pr), nt)
            s_pr_gene_c = 1.0 / (1.0 + np.exp(-np.clip(0.5 * (np.maximum(0.0, z_dm_c) ** 2 - z_crit_pr ** 2), -50.0, 50.0)))
        else:
            s_pr_gene_c = np.zeros(n_pr, dtype=np.float64)
        s_pr_ev_c = 1.0 - (1.0 - s_pr_loc_c) * (1.0 - s_pr_gene_c)
        z_pr_dm, _ = _compute_prior_dm_significance(prior_c, gs, ws, n_pr, n_genes)
        s_pr_gene = _sigmoid_clamped(0.5 * (max(0.0, z_pr_dm) ** 2 - z_crit ** 2))
        s_pr_ev = float(np.sum(w_pr_2d * s_pr_ev_c) / max(w_pr_tot2, _EPS))
        hi_mask = log_lam2_s[m_idx] >= float(np.median(log_lam2_s[m_idx]))
        hi_pk = m_idx[hi_mask] if np.any(hi_mask) else m_idx
        d_m_pr, _ = pr_tree2.query(pts2_n[hi_pk], k=1, workers=nt)
        f_cov = float(np.mean(d_m_pr <= max(2.0 * r_nuc_2d, 1.0)))
        if s_pr_gene > s_gene and s_pr_ev > 1e-6:
            s_gene = max(s_gene, s_pr_ev * s_pr_gene * s_gene_glob)
            rho_knn = s_gene * rho_raw
            alpha_knn = (1.0 - rho_knn) / max(rho_knn, 1e-6)
        kappa_prior = float(np.clip(s_pr_ev * f_cov * ((1.0 - s_gene) + s_gene * s_pr_gene), 0.0, 0.99))
    else:
        s_pr_loc_c = np.empty(0, dtype=np.float64)
        s_pr_ev_c = np.empty(0, dtype=np.float64)
        f_cov = 0.0
        z_pr_dm = 0.0
        s_pr_ev = 0.0
        kappa_prior = 0.0

    # Continuous anisotropic z scaling on dimensionless unit-std zn (invariant to axial units)
    w_z_n = 0.0
    w_z = 0.0
    if has_z_input and zn is not None:
        w_z_pr_n = 0.0
        if n_pr >= 2 and kappa_prior > 1e-6:
            pos = prior_c > 0
            inv_p = prior_c[pos] - 1
            wp = ws[pos]
            w_sum_p = np.bincount(inv_p, weights=wp, minlength=n_pr)
            w_p_tot = float(np.sum(w_sum_p))
            cx_p = np.bincount(inv_p, weights=wp * xn[pos], minlength=n_pr) / np.maximum(w_sum_p, _EPS)
            cy_p = np.bincount(inv_p, weights=wp * yn[pos], minlength=n_pr) / np.maximum(w_sum_p, _EPS)
            cz_p = np.bincount(inv_p, weights=wp * zn[pos], minlength=n_pr) / np.maximum(w_sum_p, _EPS)
            var_xy_in = 0.5 * float(np.sum(wp * ((xn[pos] - cx_p[inv_p]) ** 2 + (yn[pos] - cy_p[inv_p]) ** 2))) / max(w_p_tot, _EPS)
            var_z_in = float(np.sum(wp * (zn[pos] - cz_p[inv_p]) ** 2)) / max(w_p_tot, _EPS)
            _, cnn = cKDTree(np.column_stack([cx_p, cy_p])).query(np.column_stack([cx_p, cy_p]), k=2, workers=nt)
            nbr_p = np.where(cnn[:, 0] == np.arange(n_pr, dtype=cnn.dtype), cnn[:, 1], cnn[:, 0])
            dz_nbr = cz_p - cz_p[nbr_p]
            var_z_b = 0.5 * float(np.mean(dz_nbr * dz_nbr))
            icc_z = var_z_b / max(var_z_b + var_z_in, _EPS)
            if var_z_in > _EPS and var_xy_in > _EPS:
                w_z_pr_n = icc_z * math.sqrt(var_xy_in / var_z_in)

        w_z_sf_n = 0.0
        if n_genes > 1 and s_gene > 1e-6:
            stride = max(1, n // 5000)
            if stride == 1:
                sub_i = np.arange(n, dtype=np.int64)
            else:
                sub_i = np.argsort(r2_all, kind="mergesort")[::stride].astype(np.int64)
            dz_med = float(np.median(np.abs(zn[sub_i, None] - zn[nn2[sub_i, 1 : k_d + 1]])))
            if dz_med > _EPS:
                wg = np.ascontiguousarray(1.0 / (p_global + 1.0 / float(n_genes)), dtype=np.float64)
                sc, wc_v, w2c, sf, wf_v, w2f = kernels.z_split_homophily_sums(nn2, zn, gs, ws, wg, k_d, dz_med, nt)
                wc_s, wf_s = max(wc_v, _EPS), max(wf_v, _EPS)
                rc, rf = sc / wc_s, sf / wf_s
                mu_p = float(np.sum((p_global ** 2) * wg))
                var_p = max(float(np.sum((p_global ** 2) * (wg ** 2)) - mu_p * mu_p), 1e-18)
                se_d = math.sqrt(2.0 * var_p * (w2c / (wc_s * wc_s) + w2f / (wf_s * wf_s)))
                z_zg = (rc - rf) / max(se_d, _EPS)
                s_zg = _sigmoid_clamped(0.5 * (max(0.0, z_zg) ** 2 - z_crit ** 2))
                if rc > rf:
                    icc_z_sf = float(np.clip((rc - rf) / max(rc - mu_p, _EPS), 0.0, 1.0))
                    sig_z_sf = max(dz_med * _MAD_TO_STD / math.sqrt(2.0), _EPS)
                    w_z_sf_n = s_zg * icc_z_sf * ((1.0 / math.sqrt(2.0)) / sig_z_sf)

        w_z_n = kappa_prior * w_z_pr_n + (1.0 - kappa_prior) * w_z_sf_n
        w_z = _clamp_overflow((w_z_n / z_post_scale) / z_pre_scale)

    if has_z_input and zn is not None and w_z_n > 1e-6:
        coords = np.ascontiguousarray(np.column_stack([xn, yn, zn * w_z_n]), dtype=np.float64)
        d_m, nn_m = cKDTree(coords).query(coords, k=k_g + 1, workers=nt)
        d_m = np.ascontiguousarray(d_m, dtype=np.float64)
        nn_m = np.ascontiguousarray(nn_m, dtype=np.int64)
        h_kde = max(float(np.median(d_m[:, k_d])), 1e-6)
        _, log_lam_s = kernels.compute_density_and_smooth(d_m, nn_m, ws, k_d, h_kde, nt)
        del d2_n, nn2
    else:
        coords = np.ascontiguousarray(np.column_stack([xn, yn]), dtype=np.float64)
        d_m, nn_m, h_kde, log_lam_s = d2_n, nn2, 1.0, log_lam2_s
    del dx_g, dy_g, r2_all

    dim = coords.shape[1]
    pi_0 = 0.5
    lam_bg_0 = max(lam_ref * math.exp(-math.sqrt(max(v_obs_rob, 0.0))), _EPS)
    lam_bg_loc = lam_bg_0
    lam_bg = max(pi_0 * lam_ref, _EPS)
    log_lam_med = float(np.median(np.log(np.maximum(lam2, _EPS))))

    if n_pr > 0:
        pos = prior_c > 0
        inv_p = prior_c[pos] - 1
        wp = ws[pos]
        w_pr_c = np.bincount(inv_p, weights=wp, minlength=n_pr)
        mu_pr = np.zeros((n_pr, dim), dtype=np.float64)
        for dd in range(dim):
            mu_pr[:, dd] = np.bincount(inv_p, weights=wp * coords[pos, dd], minlength=n_pr) / np.maximum(w_pr_c, _EPS)
        r_nuc_med = max(float(np.median(np.linalg.norm(coords[pos] - mu_pr[inv_p], axis=1))), 0.5 * h_kde)
        if n_pr >= 2:
            cd_pr, _ = cKDTree(mu_pr).query(mu_pr, k=2, workers=nt)
            d_nuc_nn1 = float(np.median(cd_pr[:, 1]))
        else:
            d_nuc_nn1 = 2.0 * r_nuc_med
        d_nuc_scale = max(d_nuc_nn1, 2.0 * r_nuc_med)
    else:
        w_pr_c = np.empty(0, dtype=np.float64)
        mu_pr = np.empty((0, dim), dtype=np.float64)
        r_nuc_med = 0.0
        d_nuc_scale = 0.0

    # Smooth continuous scale blending (no kappa_prior cliff)
    h_mode_sf = _estimate_correlation_radius(coords, gs, p_global, log_lam_s, s_gene, nt, k_probe_req=int(round(2.0 * m_cell_est)))
    if n_pr > 0:
        h_mode_pr = max(1.5 * r_nuc_med, 1.5 * h_kde)
        h_mode = kappa_prior * h_mode_pr + (1.0 - kappa_prior) * h_mode_sf
        sig_pr = max(1.25 * r_nuc_med, h_kde)
        sig_sf = max(0.85 * h_mode, h_kde)
        sigma_iso = kappa_prior * sig_pr + (1.0 - kappa_prior) * sig_sf
        sigma_surf_0 = kappa_prior * max(0.75 * r_nuc_med, 0.75 * h_kde) + (1.0 - kappa_prior) * sigma_iso
    else:
        h_mode = h_mode_sf
        sigma_iso = max(0.85 * h_mode, h_kde)
        sigma_surf_0 = sigma_iso
    sigma_surf = sigma_surf_0

    # Single continuous local peak threshold: smoothly blends from lam_bg (stain-free) to
    # expression-coherence-gated local contrast as kappa_prior -> 1. Peaks with enclosed 4-quadrant
    # MMD^2 evidence (s_gn_pk_i -> 1) only need lam2 > lam_bg (recovering packed 84%-coverage and
    # sparse 0.3x-0.5x nucleus-less cells); transcriptionally flat regions require the Gamma(k_d)
    # excess over mesoscale intensity lam_meso_i * exp(z_crit_loc * sqrt(psi_1(k_d))).
    if n_pr > 0 and kappa_prior > 1e-6:
        lam_meso_ex = lam_meso_i * math.exp(z_crit_loc * math.sqrt(psi1))
        lam_pk_pr = (1.0 - s_gn_pk_i) * np.maximum(lam_bg, lam_meso_ex) + s_gn_pk_i * lam_bg
        lam_pk_base = (1.0 - kappa_prior) * lam_bg + kappa_prior * lam_pk_pr
    else:
        lam_pk_base = lam_bg
    lam_pk_thresh = np.ascontiguousarray(lam_pk_base * np.exp(-bf_gate_loc_i), dtype=np.float64)
    pk_seeds = _discover_density_peaks(
        kernels, coords, log_lam_s, lam2, nn_m, prior_c, h_mode, r_nuc_med, lam_pk_thresh, kappa_prior, nt
    )
    n_pk = pk_seeds.shape[0]
    n_cells = n_pr + n_pk

    if n_cells == 0:
        return _pack_ret(
            np.zeros(n, dtype=np.int64),
            np.ones(n, dtype=np.float64),
            np.ones(n, dtype=np.float64),
            {
                "n_tx": n, "n_genes": n_genes, "n_cells": 0, "n_prior_cells": 0, "n_peak_seeds": 0,
                "n_types": 1, "dim": dim, "backend": backend_used, "r0": float(r0_diag),
                "k_meso_phys": int(k_meso_phys), "w_z": float(w_z),
                "z_space": float(z_space), "z_gene": float(z_gene), "s_space": float(s_space),
                "s_gene": float(s_gene), "s_signal": float(s_signal), "kappa_prior": 0.0,
                "n_outer": 0, "max_outer": _MAX_OUTER, "converged": True, "final_flip_frac": 0.0,
                "nan_count": 0,
            },
        )

    mu_init = np.empty((n_cells, dim), dtype=np.float64)
    if n_pr > 0:
        mu_init[:n_pr] = mu_pr
    if n_pk > 0:
        mu_init[n_pr:] = coords[pk_seeds]

    k_cand = min(_K_CAND, n_cells)
    cen_tree = cKDTree(mu_init)
    if n_pr > 0:
        anc_mask = prior_c > 0
        anc_pts = coords[anc_mask]
        anc_labels = prior_c[anc_mask]
        k_anc = min(_K_ANC, anc_pts.shape[0])
        anc_tree = cKDTree(anc_pts)
        anc_d0 = np.empty(n, dtype=np.float64)
        anc_c0 = np.empty(n, dtype=np.int32)
        has_anc = True
    else:
        anc_labels = None
        k_anc = 0
        anc_tree = None
        anc_d0 = None
        anc_c0 = None
        has_anc = False

    cand = np.empty((n, k_cand), dtype=np.int32)
    d_surf = np.empty((n, k_cand), dtype=np.float64)
    has_surf = np.empty((n, k_cand), dtype=np.bool_)
    chunk_c = max(1, int(_KNN_CHUNK))
    empty_ad = np.empty((1, 1), dtype=np.float64)
    empty_ac = np.empty((1, 1), dtype=np.int32)

    def _assemble_chunk(s0: int, s1: int, q_workers: int) -> None:
        cd_c, ci_c = cen_tree.query(coords[s0:s1], k=k_cand, workers=q_workers)
        if k_cand == 1:
            cd_c, ci_c = cd_c[:, None], ci_c[:, None]
        cd_c = np.ascontiguousarray(cd_c, dtype=np.float64)
        cc_c = np.ascontiguousarray(ci_c + 1, dtype=np.int32)
        if has_anc:
            ad_c, ai_c = anc_tree.query(coords[s0:s1], k=k_anc, workers=q_workers)
            if k_anc == 1:
                ad_c, ai_c = ad_c[:, None], ai_c[:, None]
            ad_c = np.ascontiguousarray(ad_c, dtype=np.float64)
            ac_c = np.ascontiguousarray(anc_labels[ai_c], dtype=np.int32)
            anc_d0[s0:s1] = ad_c[:, 0]
            anc_c0[s0:s1] = ac_c[:, 0]
        else:
            ad_c = empty_ad
            ac_c = empty_ac
        cand[s0:s1], d_surf[s0:s1], has_surf[s0:s1] = kernels.build_initial_candidates(
            ad_c, ac_c, cd_c, cc_c, prior_c[s0:s1], k_cand, has_anc, q_workers
        )

    _run_chunked_pool(n, chunk_c, nt, _assemble_chunk)
    del cen_tree, anc_tree, anc_labels
    if has_anc:
        del anc_mask, anc_pts

    if n_pr > 0 and s_pr_ev > 1e-6:
        r_env = max(1.5 * d_nuc_scale, 1.5 * sigma_iso, 1.0)
        env_pr = np.exp(-0.5 * (anc_d0 / r_env) ** 2)
        s_eff_i = 1.0 - (1.0 - s_loc_i) * (1.0 - np.minimum(0.999999, s_pr_ev_c[anc_c0 - 1] * (0.5 + 0.5 * kappa_prior) * env_pr))
    else:
        s_eff_i = s_loc_i
    del anc_d0, anc_c0
    bf_gate_i = np.ascontiguousarray(
        np.minimum(0.0, np.log(np.maximum(s_eff_i, _EPS) / np.maximum(1.0 - s_eff_i, _EPS))),
        dtype=np.float64,
    )

    P0 = np.ones(n, dtype=np.float64)
    Pfg = np.zeros((n, k_cand), dtype=np.float64)
    if n_pr > 0:
        pr_pos = prior_c > 0
        kp_i = kappa_prior * s_pr_ev_c[prior_c[pr_pos] - 1]
        Pfg[pr_pos, 0] = kp_i
        P0[pr_pos] = 1.0 - kp_i
    if n_pk > 0:
        seed_owner = kernels.seed_peak_owners(pk_seeds, nn_m, prior_c, n_pr, k_d, kappa_prior)
        for s in range(k_cand):
            hit = (seed_owner > 0) & (cand[:, s] == seed_owner) & (Pfg[:, 0] < 0.5)
            if np.any(hit):
                Pfg[hit, :] = 0.0
                Pfg[hit, s] = 0.8
                P0[hit] = 0.2

    active = np.ones(n_cells, dtype=np.bool_)
    if n_pr > 0:
        w_pr_tot = max(float(np.sum(w_pr_c)), 1.0)
        exp_fg = max(w_tot * 0.85, w_pr_tot)
        scale_pr = exp_fg / w_pr_tot
        var_size = max(float(np.var(np.log(np.maximum(w_pr_c, 1.0)))), 0.25)
        med_wpr = max(float(np.median(w_pr_c)), 1.0)
        cyto_shell = max(scale_pr - 1.0, 0.5) * med_wpr
        headroom = math.exp(min(math.sqrt(var_size), 1.5))
        b_cap_pr = headroom * np.maximum(w_pr_c + cyto_shell, 10.0)
    else:
        var_size = 0.5
        b_cap_pr = np.empty(0, dtype=np.float64)

    avg_cell_mass = max(w_tot / max(float(n_cells), 1.0), 10.0)
    b_cap = np.full(n_cells, 2.0 * avg_cell_mass, dtype=np.float64)
    if n_pr > 0:
        b_cap[:n_pr] = b_cap_pr
    gamma_ot = 1.0 / (1.0 + var_size)
    b_prior_bonus = math.log((1.0 + kappa_prior) / max(1.0 - kappa_prior, 1e-3))
    min_cell_mass_base = max(3.0, 0.5 * float(k_d))
    min_cell_mass = min_cell_mass_base
    min_mass_pr = (1.0 - kappa_prior) * min_cell_mass_base + kappa_prior * 1.0

    m_nuc_g = np.ones(n_genes, dtype=np.float64)
    m_cyto_g = np.ones(n_genes, dtype=np.float64)
    p_bg = p_global.copy()
    k_types = 1
    alpha_within = max(alpha_knn, 5.0)
    q_type = np.ones((n_cells, 1), dtype=np.float64)
    phi_type = p_global[None, :].copy()
    use_gene = n_genes > 1 and s_gene > 1e-6

    v_dual = np.zeros(n_cells, dtype=np.float64)
    prev_cid = np.zeros(n, dtype=np.int64)
    n_outer_done = 0
    n_merges_total = 0
    converged = False
    final_flip = 1.0
    empty_1d = np.empty(1, dtype=np.float64)
    empty_2d = np.empty((1, 1), dtype=np.float64)
    eye_d = np.eye(dim, dtype=np.float64)

    damp = 1.0
    n_osc = 0
    prev_flip = 1.0
    for it in range(_MAX_OUTER):
        n_outer_done = it + 1

        if it >= 1 and n_cells > k_cand:
            cand, d_surf, has_surf, Pfg = kernels.refresh_candidates_from_knn(
                nn_m, d_m, cand, d_surf, has_surf, Pfg, prior_c, active, nt
            )

        m_nuc_c, m_cyto_c, mu_pos, prec_pos, logdet_pos = kernels.accumulate_moments_and_gaussians(
            coords, ws, prior_c, cand, Pfg, mu_init, sigma_iso, kappa_prior,
            active, it >= 1, n_pr, min_cell_mass, min_mass_pr, nt,
        )
        cell_mass = m_nuc_c + m_cyto_c
        if it >= 1 and not np.any(active):
            P0.fill(1.0)
            Pfg.fill(0.0)
            converged = True
            final_flip = 0.0
            break
        if it == 0 and n_pk > 0:
            var0_pk = max(sigma_iso * sigma_iso, 1e-4)
            mu_pos[n_pr:] = mu_init[n_pr:]
            prec_pos[n_pr:] = eye_d / var0_pk
            logdet_pos[n_pr:] = float(dim) * math.log(var0_pk)
        logdet_ref = float(dim) * math.log(max(sigma_iso * sigma_iso, 1e-4))

        if it >= 1:
            g_nuc, g_cyto, g_bg, area_bg = kernels.accumulate_gene_pools(gs, ws, prior_c, P0, area_capped, n_genes)
            w_bg = float(kernels.deterministic_sum_1d(g_bg))
            pi_0 = 0.5 * pi_0 + 0.5 * float(np.clip((w_bg + 1.0) / (w_tot + 2.0), 1e-3, 0.999))
            w_reg_bg = _W_REG_BG * w_tot
            lam_bg_mle = (w_bg + w_reg_bg) / max(area_bg + w_reg_bg / lam_bg_0, _EPS)
            lam_bg_loc = max(0.5 * lam_bg_loc + 0.5 * lam_bg_mle, _EPS)
            lam_bg = max(math.sqrt(max(pi_0 * lam_ref, _EPS) * max(lam_bg_loc / math.e, _EPS)), _EPS)
            alpha_bg = float(n_genes)
            p_bg = (g_bg + alpha_bg * p_global) / max(w_bg + alpha_bg, _EPS)

            if has_prior and use_gene:
                w_n = float(kernels.deterministic_sum_1d(g_nuc))
                w_c = float(kernels.deterministic_sum_1d(g_cyto))
                if w_n > 10.0 and w_c > 10.0:
                    alpha_d = min(max(alpha_knn, 0.5 * float(n_genes)), 1000.0)
                    pn = (g_nuc + alpha_d * p_global) / (w_n + alpha_d)
                    pc = (g_cyto + alpha_d * p_global) / (w_c + alpha_d)
                    delta = np.clip(kappa_prior * s_gene * np.log(np.maximum(pn, _EPS) / np.maximum(pc, _EPS)), -_DELTA_CLIP, _DELTA_CLIP)
                    delta -= float(np.sum(p_global * delta))
                    m_nuc_g = np.exp(0.5 * delta)
                    m_cyto_g = np.exp(-0.5 * delta)

            if n_pr > 0 and kappa_prior > 1e-6:
                ws_sum, d1_sum = kernels.weighted_surface_sums(prior_c, ws, Pfg, d_surf, has_surf)
                if ws_sum > 10.0:
                    m1_mle = d1_sum / max(ws_sum, _EPS)
                    w_prior_sig = _W_PRIOR_SIG * max(float(np.sum(w_pr_c)), 1.0)
                    m1_reg = (ws_sum * m1_mle + w_prior_sig * sigma_surf_0) / max(ws_sum + w_prior_sig, _EPS)
                    # Exact MLE of 2D Steiner-shell exponential decay b for p(d) ~ (R_n + d) exp(-d / b),
                    # with R_n = sqrt(2) * r_nuc_2d (outer radius of a uniform disk of median radius r_nuc_2d).
                    r_outer = math.sqrt(2.0) * r_nuc_2d
                    diff_rm = m1_reg - r_outer
                    disc = math.sqrt(max(diff_rm * diff_rm + 8.0 * r_outer * m1_reg, 0.0))
                    if diff_rm >= 0.0:
                        sig_new = 0.25 * (diff_rm + disc)
                    else:
                        sig_new = (2.0 * r_outer * m1_reg) / max(disc - diff_rm, _EPS)
                    sigma_surf = max(kappa_prior * sig_new + (1.0 - kappa_prior) * sigma_surf_0, 1e-3)

        if use_gene:
            indptr, indices, data = kernels.build_cell_gene_csr(cand, Pfg, gs, ws, n_cells, nt)
            X_cg = sp.csr_matrix((data, indices, indptr), shape=(n_cells, n_genes), copy=False)
            X_cg.has_sorted_indices = True
            if it in (0, 1, 2) or (it % 2 == 1 and final_flip >= 0.005):
                q_type, phi_type, alpha_within, k_types = _fit_cell_type_hierarchy(
                    X_cg, cell_mass, active, p_global, alpha_knn, s_gene
                )
            cell_z_n, cell_z_c = _update_cell_gene_norms(
                X_cg, m_nuc_c, m_cyto_c, q_type, phi_type, m_nuc_g, m_cyto_g, alpha_within, active
            )
        else:
            indptr = np.zeros(n_cells + 1, dtype=np.int32)
            indices = np.empty(0, dtype=np.int32)
            data = np.empty(0, dtype=np.float64)
            X_cg = sp.csr_matrix((n_cells, n_genes), dtype=np.float64)
            cell_z_n = np.ones(n_cells, dtype=np.float64)
            cell_z_c = np.ones(n_cells, dtype=np.float64)

        use_kde = it >= 1
        if use_kde:
            kde_0, kde_fg, kde_z = kernels.compute_kde_support(nn_m, d_m, ws, cand, P0, Pfg, h_kde, nt)
        else:
            kde_0, kde_fg, kde_z = empty_1d, empty_2d, empty_1d

        lam_bg_i = np.ascontiguousarray(np.maximum(lam_bg, (1.0 - s_eff_i) * lam_meso_i), dtype=np.float64)
        if use_gene:
            pi_m = np.where(active, cell_mass, 0.0) @ q_type
            pi_m_s = float(np.sum(pi_m))
            p_avg = (
                np.ascontiguousarray((pi_m / pi_m_s) @ phi_type, dtype=np.float64)
                if pi_m_s > _EPS
                else np.ascontiguousarray(p_global, dtype=np.float64)
            )
            z_fg_n = float(np.sum(p_avg * m_nuc_g))
            z_fg_c = float(np.sum(p_avg * m_cyto_g))
            beta_g_vec = _compute_gene_reliability(X_cg, cell_mass, active, q_type, phi_type, s_gene)
        else:
            p_avg = np.ascontiguousarray(p_global, dtype=np.float64)
            z_fg_n = 1.0
            z_fg_c = 1.0
            beta_g_vec = np.zeros(n_genes, dtype=np.float64)
        L0, Lfg = kernels.compute_log_affinities(
            coords, gs, ws, prior_c, lam2, cand, d_surf, Pfg,
            kde_0, kde_fg, kde_z, use_kde, active,
            mu_pos, prec_pos, logdet_pos, logdet_ref,
            indptr, indices, data, m_nuc_c, m_cyto_c, cell_z_n, cell_z_c,
            q_type, phi_type, m_nuc_g, m_cyto_g, p_bg,
            alpha_within, use_gene, sigma_surf, kappa_prior, b_prior_bonus,
            log_lam_med, lam_bg_i, r_dens, bf_gate_i, 1.0 / float(k_d), p_avg, beta_g_vec, z_fg_n, z_fg_c, nt,
        )

        if n_pk > 0 and it >= 2 and np.any(active):
            med_m = float(np.median(cell_mass[active]))
            b_cap[n_pr:] = 2.0 * np.maximum(cell_mass[n_pr:], med_m)

        P0_new, Pfg_new, v_dual, _ = kernels.solve_unbalanced_sinkhorn(
            L0, Lfg, cand, ws, b_cap, active, gamma_ot, v_dual, it >= 1, _MAX_SINK, _SINK_TOL, nt
        )
        # Adaptive oscillation-aware damping: stays fast during monotone descent, damps 2-cycles
        if damp < 1.0:
            P0 = (1.0 - damp) * P0 + damp * P0_new
            Pfg = (1.0 - damp) * Pfg + damp * Pfg_new
        else:
            P0, Pfg = P0_new, Pfg_new

        cur_cid, cur_post = kernels.argmax_assign(cand, P0, Pfg, nt)
        did_merge = False
        if it in (3, 6) and n_pk > 0:
            if use_gene:
                mi, mj, md = kernels.build_cell_gene_csr(cand, Pfg, gs, ws, n_cells, nt)
                X_tmp = sp.csr_matrix((md, mj, mi), shape=(n_cells, n_genes), copy=False)
                X_tmp.has_sorted_indices = True
            else:
                X_tmp = X_cg
            cm_tmp = kernels.sinkhorn_col_mass(cand, Pfg, ws, n_cells)
            nm = _merge_compatible_peak_cells(
                kernels, nn_m, log_lam_s, cur_cid, cand, Pfg, d_surf, has_surf,
                X_tmp, cm_tmp, m_nuc_c, active, p_global, alpha_knn, kappa_prior, k_d, use_gene, nt,
            )
            if nm > 0:
                n_merges_total += nm
                did_merge = True
                cur_cid, cur_post = kernels.argmax_assign(cand, P0, Pfg, nt)

        if it >= 2 and not did_merge:
            final_flip = float(np.mean(cur_cid != prev_cid))
            if it >= 3 and final_flip > prev_flip:
                n_osc += 1
                damp = 1.0 / (1.0 + float(n_osc))
            prev_flip = final_flip
            if it >= 4 and final_flip < _FLIP_TOL:
                converged = True
                prev_cid = cur_cid
                break
        prev_cid = cur_cid

    cid_s, post_s = kernels.argmax_assign(cand, P0, Pfg, nt)
    if np.any(cid_s > 0):
        pos = cid_s > 0
        uc, inv = np.unique(cid_s[pos], return_inverse=True)
        w_uc = np.bincount(inv, weights=ws[pos], minlength=uc.shape[0])
        floors = np.where(uc <= n_pr, min_mass_pr, min_cell_mass)
        keep_uc = w_uc >= floors
        remap = np.zeros(uc.shape[0], dtype=np.int64)
        if preserve_prior_ids:
            # Map kept prior cells to their original global prior ID; unanchored cells to negative temp IDs
            next_new = 1
            for idx_u, c_val in enumerate(uc):
                if not keep_uc[idx_u]:
                    continue
                if c_val <= n_pr:
                    remap[idx_u] = int(orig_prior_by_canon[int(c_val) - 1])
                else:
                    remap[idx_u] = -next_new
                    next_new += 1
        else:
            remap[keep_uc] = np.arange(1, int(np.sum(keep_uc)) + 1, dtype=np.int64)
        cid_clean = np.zeros(n, dtype=np.int64)
        cid_clean[pos] = remap[inv]
        dropped = pos & (cid_clean == 0)
        post_s = np.where(dropped, np.clip(P0, 0.0, 1.0), np.clip(post_s, 0.0, 1.0))
        cid_s = cid_clean
        n_final = int(np.sum(keep_uc))
    else:
        post_s = np.clip(P0, 0.0, 1.0)
        n_final = 0

    out_cid = np.empty(n, dtype=np.int64)
    out_post = np.empty(n, dtype=np.float64)
    out_p0 = np.empty(n, dtype=np.float64)
    out_cid[row_order] = cid_s
    out_post[row_order] = post_s
    out_p0[row_order] = np.clip(P0, 0.0, 1.0)

    nan_count = int(np.sum(~np.isfinite(out_post)))
    diag: dict[str, Any] = {
        "n_tx": int(n),
        "n_genes": int(n_genes),
        "n_cells": int(n_final),
        "n_prior_cells": int(n_pr),
        "n_peak_seeds": int(n_pk),
        "n_types": int(k_types),
        "dim": int(dim),
        "backend": backend_used,
        "r0": float(r0_diag),
        "k_meso_phys": int(k_meso_phys),
        "w_z": float(w_z),
        "h_mode": float(h_mode),
        "sigma_surf": float(sigma_surf),
        "z_space": float(z_space),
        "z_gene": float(z_gene),
        "s_space": float(s_space),
        "s_gene": float(s_gene),
        "s_signal": float(s_signal),
        "r_dens": float(r_dens),
        "f_cov": float(f_cov),
        "kappa_prior": float(kappa_prior),
        "alpha_knn": float(min(alpha_knn, 1e6)),
        "alpha_within": float(min(alpha_within, 1e6)),
        "pi_0": float(pi_0),
        "gamma_ot": float(gamma_ot),
        "n_outer": int(n_outer_done),
        "max_outer": int(_MAX_OUTER),
        "n_merges": int(n_merges_total),
        "final_flip_frac": float(final_flip),
        "converged": bool(converged),
        "nan_count": nan_count,
        "tiled": False,
    }
    return _pack_ret(out_cid, out_post, out_p0, diag)
