"""Readable pure-Python/NumPy twin reference kernels for SEPTUM.

Every function in this module matches the exact mathematical specification and
array contract of the compiled C++20 backend (``septum._core``). It serves both
as the standalone executable specification (``backend="reference"``) for
differential testing and as an automatic fallback when the native extension is
not compiled.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp

_EPS = 1e-12
_HUGE = 1e9
_NEG_HUGE = -1e9


def compute_density_and_smooth(d2, nn, w, k_d: int, h_kde: float, n_threads: int = 1):
    _ = n_threads
    n = nn.shape[0]
    corr = float(k_d - 1) / float(k_d) if k_d > 1 else 1.0
    inv_2h2 = 0.5 / (h_kde * h_kde)
    lam = np.empty(n, dtype=np.float64)
    for i in range(n):
        row_nn = nn[i]
        keep = row_nn != i
        nbrs = row_nn[keep][:k_d]
        dists = d2[i][keep][:k_d]
        wk = float(np.sum(w[nbrs]))
        rk = max(float(dists[-1]) if len(dists) == k_d else 0.0, 1e-6)
        lam[i] = max(wk * corr / (math.pi * rk * rk), _EPS)
    log_lam = np.log(lam)
    not_self = nn != np.arange(n)[:, None]
    kw = np.where(not_self, w[nn] * np.exp(-d2 * d2 * inv_2h2), 0.0)
    num = w * log_lam + np.sum(kw * log_lam[nn], axis=1)
    den = w + np.sum(kw, axis=1)
    return lam, num / np.maximum(den, _EPS)


def pearson_homophily_sums(nn, g, w, wg, k_d: int, n_threads: int = 1):
    _ = n_threads
    n = nn.shape[0]
    s_tot = w_tot = w2_tot = 0.0
    for i in range(n):
        nbrs = nn[i][nn[i] != i][:k_d]
        ww = w[i] * w[nbrs]
        hit = (g[nbrs] == g[i]).astype(np.float64) * wg[g[i]]
        s_tot += float(np.sum(ww * hit))
        w_tot += float(np.sum(ww))
        w2_tot += float(np.sum(ww * ww))
    return s_tot, w_tot, w2_tot


def z_split_homophily_sums(nn, z, g, w, wg, k_d: int, dz_med: float, n_threads: int = 1):
    _ = n_threads
    n = nn.shape[0]
    a1 = b1 = c1 = a2 = b2 = c2 = 0.0
    for i in range(n):
        nbrs = nn[i][nn[i] != i][:k_d]
        ww = w[i] * w[nbrs]
        hit = (g[nbrs] == g[i]).astype(np.float64) * wg[g[i]]
        close = np.abs(z[i] - z[nbrs]) <= dz_med
        a1 += float(np.sum(ww[close] * hit[close]))
        b1 += float(np.sum(ww[close]))
        c1 += float(np.sum((ww[close]) ** 2))
        far = ~close
        a2 += float(np.sum(ww[far] * hit[far]))
        b2 += float(np.sum(ww[far]))
        c2 += float(np.sum((ww[far]) ** 2))
    return a1, b1, c1, a2, b2, c2


def find_local_maxima_and_prior_cover(nn, score, prior, n_threads: int = 1):
    _ = n_threads
    n = nn.shape[0]
    not_self = nn != np.arange(n)[:, None]
    s_nbr = score[nn]
    s_self = score[:, None]
    better = not_self & ((s_nbr > s_self) | ((s_nbr == s_self) & (nn < np.arange(n)[:, None])))
    is_max = ~np.any(better, axis=1)
    has_pr = (prior > 0) | np.any(not_self & (prior[nn] > 0), axis=1)
    return is_max.astype(np.bool_), has_pr.astype(np.bool_)


def build_initial_candidates(anc_d, anc_c, cen_d, cen_c, prior, k_cand: int, has_anc: bool, n_threads: int = 1):
    _ = n_threads
    n = cen_c.shape[0]
    cand = np.zeros((n, k_cand), dtype=np.int32)
    ds = np.full((n, k_cand), _HUGE, dtype=np.float64)
    hs = np.zeros((n, k_cand), dtype=np.bool_)
    for i in range(n):
        cnt = 0
        pi = int(prior[i])
        if pi > 0 and k_cand > 0:
            cand[i, 0] = pi
            ds[i, 0] = 0.0
            hs[i, 0] = True
            cnt = 1
        if has_anc:
            for c_raw, dc in zip(anc_c[i], anc_d[i]):
                c = int(c_raw)
                if c <= 0:
                    continue
                hit = np.flatnonzero(cand[i, :cnt] == c)
                if hit.size > 0:
                    s = int(hit[0])
                    if dc < ds[i, s]:
                        ds[i, s] = float(dc)
                        hs[i, s] = True
                elif cnt < k_cand:
                    cand[i, cnt] = c
                    ds[i, cnt] = float(dc)
                    hs[i, cnt] = True
                    cnt += 1
        for c_raw, dc in zip(cen_c[i], cen_d[i]):
            if cnt >= k_cand:
                break
            c = int(c_raw)
            if c > 0 and not np.any(cand[i, :cnt] == c):
                cand[i, cnt] = c
                ds[i, cnt] = float(dc)
                hs[i, cnt] = False
                cnt += 1
    return cand, ds, hs


def seed_peak_owners(pk_seeds, nn, prior, n_pr: int, k_d: int, kappa_prior: float):
    n = nn.shape[0]
    owner = np.zeros(n, dtype=np.int32)
    lim = min(k_d + 1, nn.shape[1])
    allow_pr = kappa_prior < 0.5
    for p_i, tx_p in enumerate(pk_seeds):
        cid_p = n_pr + p_i + 1
        for j in nn[tx_p, :lim]:
            if owner[j] == 0 and (prior[j] == 0 or allow_pr):
                owner[j] = cid_p
    return owner


def refresh_candidates_from_knn(nn, d_nn, cand, ds, hs, pfg, prior, active, n_threads: int = 1):
    _ = n_threads
    n, k_cand = cand.shape
    lim = min(13, nn.shape[1])
    valid = (cand > 0)
    valid[valid] = active[cand[valid] - 1]
    masked_p = np.where(valid, pfg, 0.0)
    best_s = np.argmax(masked_p, axis=1)
    rows = np.arange(n)
    dom_p = masked_p[rows, best_s]
    dom_c = np.where(dom_p > 0.0, cand[rows, best_s], 0)
    dom_ds = np.where(dom_p > 0.0, ds[rows, best_s], _HUGE)
    dom_hs = np.where(dom_p > 0.0, hs[rows, best_s], False)

    ncand = np.where(valid, cand, 0).astype(np.int32)
    nds = np.where(valid, ds, _HUGE).astype(np.float64)
    nhs = np.where(valid, hs, False).astype(np.bool_)
    npfg = np.where(valid, pfg, 0.0).astype(np.float64)

    for i in range(n):
        pi = int(prior[i])
        slot_p = np.where(ncand[i] > 0, npfg[i], -1.0)
        for m in range(lim):
            j = int(nn[i, m])
            if j == i:
                continue
            cj = int(dom_c[j])
            if cj <= 0 or dom_p[j] < 0.25 or np.any(ncand[i] == cj):
                continue
            evictable = (slot_p < 0.05) & ~((ncand[i] == pi) & (pi > 0) & (active[pi - 1] if pi > 0 else False))
            if not np.any(evictable):
                continue
            worst_s = int(np.argmin(np.where(evictable, slot_p, 1.0)))
            ncand[i, worst_s] = cj
            if dom_hs[j] and dom_ds[j] < 1e8:
                nds[i, worst_s] = dom_ds[j] + d_nn[i, m]
                nhs[i, worst_s] = True
            else:
                nds[i, worst_s] = _HUGE
                nhs[i, worst_s] = False
            npfg[i, worst_s] = 0.0
            slot_p[worst_s] = dom_p[j] * 0.2
    return ncand, nds, nhs, npfg


def compute_kde_support(nn, d_nn, w, cand, p0, pfg, h_kde: float, n_threads: int = 1):
    _ = n_threads
    n, k_cand = cand.shape
    k_top = min(3, k_cand)
    inv_2h2 = 0.5 / (h_kde * h_kde)
    masked = np.where(cand > 0, pfg, -1.0)
    ord_t = np.argsort(-masked, axis=1, kind="mergesort")[:, :k_top]
    rows = np.arange(n)[:, None]
    top_p = np.maximum(masked[rows, ord_t], 0.0)
    top_c = np.where(top_p > 0.0, cand[rows, ord_t], 0)

    kde0 = np.zeros(n, dtype=np.float64)
    kdefg = np.zeros((n, k_cand), dtype=np.float64)
    kdez = np.zeros(n, dtype=np.float64)
    for i in range(n):
        for m, j in enumerate(nn[i]):
            if j == i:
                continue
            kw = float(w[j]) * math.exp(-float(d_nn[i, m]) ** 2 * inv_2h2)
            kdez[i] += kw
            kde0[i] += kw * float(p0[j])
            for t in range(k_top):
                cj = int(top_c[j, t])
                pj = float(top_p[j, t])
                if cj <= 0 or pj <= 1e-4:
                    break
                hit = np.flatnonzero(cand[i] == cj)
                if hit.size > 0:
                    kdefg[i, int(hit[0])] += kw * pj
    return kde0, kdefg, kdez


def compute_log_affinities(
    coords, g, w, prior, lam, cand, ds, pprev,
    kde0, kdefg, kdez, use_kde: bool, active,
    mu, prec, logdet, logdet_ref: float,
    indptr, indices, data, cell_mn, cell_mc, cell_zn, cell_zc,
    qtype, phitype, mnuc_g, mcyto_g, pbg,
    alpha_within: float, use_gene: bool, surf_eta,
    surf_off, surf_w, surf_tau,
    kappa_prior: float, b_prior_bonus: float, log_lam_med: float,
    lam_bg, r_dens: float, bf_gate, kde_smooth: float,
    pavg, beta_g, z_fg_n: float, z_fg_c: float,
    n_threads: int = 1,
):
    _ = (n_threads, kde0)
    n, k_cand = cand.shape
    lam_bg_arr = np.asarray(lam_bg, dtype=np.float64)
    bf_gate_arr = np.asarray(bf_gate, dtype=np.float64)
    L0 = np.zeros(n, dtype=np.float64)
    Lfg = np.full((n, k_cand), _NEG_HUGE, dtype=np.float64)
    for i in range(n):
        gi = int(g[i])
        wi = float(w[i])
        pi = int(prior[i])
        is_nuc = pi > 0
        log_lam_hat = log_lam_med + r_dens * (math.log(max(float(lam[i]), _EPS)) - log_lam_med)
        base_fg = (log_lam_hat - math.log(max(float(lam_bg_arr[i]), _EPS))) + float(bf_gate_arr[i])
        kz = max(float(kdez[i]), _EPS) if use_kde else 1.0
        alp_kde = kde_smooth * kz
        kdefg_max = float(kde0[i]) if use_kde else 0.0
        if use_kde:
            for s0 in range(k_cand):
                c0 = int(cand[i, s0])
                if c0 > 0 and active[c0 - 1]:
                    v0 = float(kdefg[i, s0])
                    if v0 > kdefg_max:
                        kdefg_max = v0
        m_comp_g = float(mnuc_g[gi] if is_nuc else mcyto_g[gi])
        log_pbg = math.log(max(float(pbg[gi]), _EPS))
        z_fg_comp = float(z_fg_n if is_nuc else z_fg_c)
        log_pavg_c = math.log(max((float(pavg[gi]) * m_comp_g) / max(z_fg_comp, _EPS), _EPS)) if use_gene else 0.0
        bg_gi = float(beta_g[gi]) if use_gene else 0.0
        for s in range(k_cand):
            c = int(cand[i, s])
            if c <= 0 or not active[c - 1]:
                continue
            ci = c - 1
            dx = coords[i] - mu[ci]
            d2_mah = float(dx @ prec[ci] @ dx)
            term_mah = -0.5 * d2_mah - 0.25 * (float(logdet[ci]) - logdet_ref)
            if kappa_prior > 1e-6 and ds[i, s] < 1e8:
                dsv = float(ds[i, s])
                sp_tau = float(surf_tau[ci])
                sp_pen = 0.0
                if sp_tau > 0.0:
                    sp_x = (dsv - float(surf_w[ci])) / max(sp_tau, 1e-4)
                    sp_pen = (sp_x + math.log1p(math.exp(-sp_x)) if sp_x > 0.0 else math.log1p(math.exp(sp_x)))
                term_surf = (float(surf_off[ci]) - dsv * float(surf_eta[ci])) - sp_pen
                term_spatial = kappa_prior * term_surf + (1.0 - kappa_prior) * term_mah
            else:
                term_spatial = term_mah
            term_kde = math.log((float(kdefg[i, s]) + alp_kde) / (kdefg_max + alp_kde)) if use_kde else 0.0
            term_gene = 0.0
            if use_gene:
                mu_cg = float(qtype[ci] @ phitype[:, gi])
                s0, s1 = int(indptr[ci]), int(indptr[ci + 1])
                pos = int(np.searchsorted(indices[s0:s1], gi))
                n_cg = float(data[s0 + pos]) if (s0 + pos < s1 and indices[s0 + pos] == gi) else 0.0
                loo = wi * float(pprev[i, s])
                n_cg_loo = max(0.0, n_cg - loo)
                mn_c = max(0.0, float(cell_mn[ci]) - (loo if is_nuc else 0.0))
                mc_c = max(0.0, float(cell_mc[ci]) - (0.0 if is_nuc else loo))
                denom_cg = mn_c * float(mnuc_g[gi]) + mc_c * float(mcyto_g[gi]) + alpha_within
                theta_cg = (n_cg_loo + alpha_within * mu_cg) / max(denom_cg, _EPS)
                z_norm = float(cell_zn[ci] if is_nuc else cell_zc[ci])
                p_cg = (theta_cg * m_comp_g) / max(z_norm, _EPS)
                term_gene = wi * ((log_pavg_c - log_pbg) + bg_gi * (math.log(max(p_cg, _EPS)) - log_pavg_c))
            Lfg[i, s] = base_fg + term_spatial + term_kde + term_gene + (b_prior_bonus if pi == c else 0.0)
    return L0, Lfg


def sinkhorn_col_mass(cand, pfg, w, n_cells: int):
    mass = np.zeros(n_cells, dtype=np.float64)
    n, k_cand = cand.shape
    for i in range(n):
        wi = float(w[i])
        for s in range(k_cand):
            c = int(cand[i, s])
            if c > 0 and pfg[i, s] > 0.0:
                mass[c - 1] += wi * float(pfg[i, s])
    return mass


def solve_unbalanced_sinkhorn(L0, Lfg, cand, w, bcap, active, gamma: float, vinit, has_vinit: bool, max_iter: int, tol: float, n_threads: int = 1):
    _ = n_threads
    n, k_cand = cand.shape
    n_cells = len(bcap)
    v = vinit.copy() if has_vinit else np.zeros(n_cells, dtype=np.float64)
    v[~active] = _NEG_HUGE
    log_b = np.log(np.maximum(bcap, 1.0))
    P0 = np.empty(n, dtype=np.float64)
    Pfg = np.empty((n, k_cand), dtype=np.float64)

    def _rows():
        pos = cand > 0
        vals = np.where(pos, Lfg + v[np.maximum(cand - 1, 0)], -np.inf)
        mx = np.maximum(L0, np.max(vals, axis=1))
        e0 = np.exp(L0 - mx)
        shift = vals - mx[:, None]
        efg = np.where(pos & (shift > -60.0), np.exp(np.maximum(shift, -60.0)), 0.0)
        inv_s = 1.0 / np.maximum(e0 + np.sum(efg, axis=1), 1e-300)
        P0[:] = e0 * inv_s
        Pfg[:] = efg * inv_s[:, None]

    n_it = 0
    for it in range(max_iter):
        n_it = it + 1
        _rows()
        if gamma <= 1e-6 or n_cells == 0:
            break
        mass = sinkhorn_col_mass(cand, Pfg, w, n_cells)
        vn = np.minimum(gamma * (v + log_b - np.log(np.maximum(mass, 1e-30))), 0.0)
        vn[~active] = _NEG_HUGE
        diff = float(np.max(np.abs(vn[active] - v[active]))) if np.any(active) else 0.0
        v = vn
        if diff < tol:
            _rows()
            break
    return P0, Pfg, v, n_it


def accumulate_moments_and_gaussians(
    coords, w, prior, cand, pfg, mu_init,
    sigma_iso: float, kappa_prior: float, active,
    do_prune: bool, n_pr: int, min_cell_mass: float, min_mass_pr: float, n_threads: int = 1,
):
    _ = n_threads
    n, k_cand = cand.shape
    n_cells, dim = mu_init.shape
    mn = np.zeros(n_cells, dtype=np.float64)
    mc = np.zeros(n_cells, dtype=np.float64)
    sx = np.zeros((n_cells, dim), dtype=np.float64)
    sxx = np.zeros((n_cells, dim, dim), dtype=np.float64)
    for i in range(n):
        wi = float(w[i])
        is_nuc = prior[i] > 0
        xi = coords[i]
        for s in range(k_cand):
            c = int(cand[i, s])
            p = float(pfg[i, s])
            if c > 0 and p > 1e-8:
                ci = c - 1
                wp = wi * p
                if is_nuc:
                    mn[ci] += wp
                else:
                    mc[ci] += wp
                dx = xi - mu_init[ci]
                sx[ci] += wp * dx
                sxx[ci] += wp * np.outer(dx, dx)

    nu0 = float(dim + 4)
    var0 = max(sigma_iso * sigma_iso, 1e-4)
    w_init = nu0 * kappa_prior
    eye = np.eye(dim, dtype=np.float64)
    mu = np.empty((n_cells, dim), dtype=np.float64)
    prec = np.empty((n_cells, dim, dim), dtype=np.float64)
    logdet = np.empty(n_cells, dtype=np.float64)
    for ci in range(n_cells):
        mass = mn[ci] + mc[ci]
        if do_prune:
            floor_m = min_mass_pr if ci < n_pr else min_cell_mass
            if mass < floor_m:
                active[ci] = False
        if (not active[ci]) or mass <= 1e-6:
            mu[ci] = mu_init[ci]
            prec[ci] = eye / var0
            logdet[ci] = float(dim) * math.log(var0)
            continue
        mu[ci] = mu_init[ci] + sx[ci] / (mass + w_init)
        mx = sx[ci] / mass
        cov = sxx[ci] / mass - np.outer(mx, mx)
        cov = 0.5 * (cov + cov.T)
        cov_reg = (mass * cov + nu0 * var0 * eye) / (mass + nu0)
        ev, V = np.linalg.eigh(cov_reg)
        ev = np.clip(ev, 0.04 * var0, 16.0 * var0)
        prec[ci] = (V / ev[None, :]) @ V.T
        logdet[ci] = float(np.sum(np.log(ev)))
    return mn, mc, mu, prec, logdet


def accumulate_gene_pools(g, w, prior, p0, area_capped, n_genes: int):
    gn = np.zeros(n_genes, dtype=np.float64)
    gc = np.zeros(n_genes, dtype=np.float64)
    gb = np.zeros(n_genes, dtype=np.float64)
    area_bg = 0.0
    for i in range(len(g)):
        gi = int(g[i])
        wi = float(w[i])
        p = float(p0[i])
        gb[gi] += wi * p
        if prior[i] > 0:
            gn[gi] += wi * (1.0 - p)
        else:
            gc[gi] += wi * (1.0 - p)
        area_bg += p * float(area_capped[i])
    return gn, gc, gb, area_bg


def build_cell_gene_csr(cand, pfg, g, w, n_cells: int, n_threads: int = 1):
    _ = n_threads
    n, k_cand = cand.shape
    fc = cand.ravel()
    fp = pfg.ravel()
    mask = (fc > 0) & (fp > 1e-4)
    if not np.any(mask):
        return np.zeros(n_cells + 1, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
    rows = (fc[mask] - 1).astype(np.int64)
    tidx = np.flatnonzero(mask) // k_cand
    cols = g[tidx].astype(np.int64)
    vals = w[tidx] * fp[mask]
    n_genes = int(cols.max()) + 1
    key = rows * n_genes + cols
    order = np.argsort(key, kind="mergesort")
    ks = key[order]
    vs = vals[order]
    starts = np.concatenate(([0], np.flatnonzero(ks[1:] != ks[:-1]) + 1))
    uk = ks[starts]
    uv = np.add.reduceat(vs, starts)
    ur = (uk // n_genes).astype(np.int32)
    uc = (uk % n_genes).astype(np.int32)
    mat = sp.csr_matrix((uv, (ur, uc)), shape=(n_cells, n_genes), dtype=np.float64)
    mat.sort_indices()
    return mat.indptr.astype(np.int32), mat.indices.astype(np.int32), mat.data.astype(np.float64)


def weighted_surface_sums(prior, w, pfg, ds, hs):
    cyto = (prior == 0)[:, None] & hs & (pfg > 0.0)
    wp = w[:, None] * np.where(cyto, pfg, 0.0)
    return float(np.sum(wp)), float(np.sum(wp * ds))


def remap_merged_candidates(cand, pfg, ds, hs, parent, n_threads: int = 1):
    _ = n_threads
    n, k_cand = cand.shape
    for i in range(n):
        for s in range(k_cand):
            c = int(cand[i, s])
            if c <= 0:
                continue
            rc = int(parent[c - 1]) + 1
            if rc == c:
                continue
            hit = np.flatnonzero(cand[i] == rc)
            if hit.size > 0:
                f = int(hit[0])
                pfg[i, f] += pfg[i, s]
                if hs[i, s] and ((not hs[i, f]) or ds[i, s] < ds[i, f]):
                    ds[i, f] = ds[i, s]
                    hs[i, f] = True
                cand[i, s] = 0
                pfg[i, s] = 0.0
                ds[i, s] = _HUGE
                hs[i, s] = False
            else:
                cand[i, s] = rc


def argmax_assign(cand, p0, pfg, n_threads: int = 1):
    _ = n_threads
    n, k_cand = cand.shape
    cid = np.zeros(n, dtype=np.int64)
    post = p0.copy()
    for i in range(n):
        bp = float(p0[i])
        bc = 0
        for s in range(k_cand):
            c = int(cand[i, s])
            if c > 0:
                p = float(pfg[i, s])
                if p > bp or (p == bp and c < bc):
                    bp = p
                    bc = c
        cid[i] = bc
        post[i] = bp
    return cid, post


def deterministic_sum_1d(arr) -> float:
    s = 0.0
    for v in np.asarray(arr, dtype=np.float64):
        s += float(v)
    return s




def local_null_statistics(
    x, y, w, Ys, Ym, Yb, g, wg, m_idx, dm, nnm,
    k_small: int, k_big: int, psi_s: float, psi_b: float, thin_scale: float,
    var_g_glob: float, ux: float, uy: float, do_gene: bool, n_threads: int = 1,
):
    _ = n_threads
    M = len(m_idx)
    k2 = nnm.shape[1] - 1
    zsp = np.zeros(M, dtype=np.float64)
    zgn = np.zeros(M, dtype=np.float64)
    lmeso = np.full(M, _EPS, dtype=np.float64)
    ymed = np.zeros(M, dtype=np.float64)
    if k2 < 12:
        if M > 0:
            ymed[:] = Ym[m_idx]
        return zsp, zgn, lmeso, ymed
    k_core = max(4, min(40, k2 // 4))
    k_eff = max(float(k2) * max(float(thin_scale), 1.0), 1.0)
    def _sat_upper(kk: int) -> float:
        a0 = kk // 2
        s1 = s2 = 0.0
        for m in range(1, kk + 1):
            c = float(min(kk - a0, kk - m + 1))
            s1 += c
            s2 += c * c
        return (s1 * s1) / max(s2, _EPS)

    df_s = 1.0 / (1.0 + 6.0 * _sat_upper(k_small) / k_eff)
    df_b = 1.0 / (1.0 + 6.0 * _sat_upper(k_big) / k_eff)
    mu_0 = math.log(df_b / df_s)
    se_0 = math.sqrt(float(k_big) / k_eff + 2.0 / float(k2))
    can_ratio = (k_big > k_small) and (k2 >= max(24, k_big + 4))
    sqrt2 = math.sqrt(2.0)
    eye6 = 1e-10 * np.eye(6, dtype=np.float64)
    off_c = np.triu(np.ones((k_core, k_core), dtype=bool), k=1)

    for b in range(M):
        mi = int(m_idx[b])
        nb = nnm[b, 1:]
        rdx = x[nb] - x[mi]
        rdy = y[nb] - y[mi]
        ys_v = Ys[nb]
        ym_v = Ym[nb]
        yb_v = Yb[nb]
        rk2 = max(float(dm[b, k2]), 1e-6)
        lmeso[b] = max(float(np.sum(w[nb])) / (math.pi * rk2 * rk2), _EPS)
        yms = np.sort(ym_v)
        ymed[b] = float(yms[k2 // 2])
        ds_sorted = np.sort(dm[b, 1:])
        rs = max(float(ds_sorted[k2 // 2]), 1e-12)
        dxn = rdx / rs
        dyn = rdy / rs
        mx = float(np.mean(dxn))
        my = float(np.mean(dyn))
        iso_w = max(0.0, min(1.0, 1.0 - (mx * mx + my * my)))

        f_micro = 1.0
        z_sp_val = 0.0
        if can_ratio and iso_w > 0.0:
            uxv = dxn - mx
            uyv = dyn - my
            X = np.column_stack([np.ones(k2), uxv, uyv, uxv * uxv, sqrt2 * uxv * uyv, uyv * uyv])
            A = X.T @ X + eye6
            try:
                L = np.linalg.cholesky(A)
                cs = np.linalg.solve(L.T, np.linalg.solve(L, X.T @ ys_v))
                cb = np.linalg.solve(L.T, np.linalg.solve(L, X.T @ yb_v))
                fs = float(np.mean((ys_v - X @ cs) ** 2)) / max(float(psi_s), _EPS)
                fb = float(np.mean((yb_v - X @ cb) ** 2)) / max(float(psi_b), _EPS)
                if fs > 1e-12 and fb > 1e-12:
                    f_micro = (float(k_big) * fs - float(k_small) * fb) / float(k_big - k_small)
                    z_sp_val = ((math.log(fb / max(fs, df_s)) - mu_0) / max(se_0, _EPS)) * iso_w
            except np.linalg.LinAlgError:
                pass
        zsp[b] = z_sp_val

        if (not do_gene) or k2 < 64:
            continue
        r_excl = math.exp(0.5 * ymed[b])
        re2 = r_excl * r_excl
        gc_raw = g[nb[:k_core]]
        xc = rdx[:k_core]
        yc = rdy[:k_core]
        dc2 = (xc[:, None] - xc[None, :]) ** 2 + (yc[:, None] - yc[None, :]) ** 2
        ok_c = off_c & (dc2 >= re2)
        n_cc = int(np.sum(ok_c))
        if n_cc < 10:
            continue
        h_cc = float(np.sum((ok_c & (gc_raw[:, None] == gc_raw[None, :])) * wg[gc_raw][:, None])) / float(n_cc)

        dxr = rdx[k_core:]
        dyr = rdy[k_core:]
        px = dxr * ux + dyr * uy
        pyv = -dxr * uy + dyr * ux
        qr = np.where(px >= 0.0, 0, 1) + np.where(pyv >= 0.0, 0, 2)
        gr = g[nb[k_core:]]
        f_disp = math.sqrt(max(f_micro, 1.0))
        z_qs = []
        for q in range(4):
            mq = qr == q
            nq = int(np.sum(mq))
            if nq < 15:
                z_qs.append(0.0)
                continue
            gq = gr[mq]
            xq = dxr[mq]
            yq = dyr[mq]
            off_q = np.triu(np.ones((nq, nq), dtype=bool), k=1)
            dq2 = (xq[:, None] - xq[None, :]) ** 2 + (yq[:, None] - yq[None, :]) ** 2
            ok_q = off_q & (dq2 >= re2)
            n_qq = int(np.sum(ok_q))
            if n_qq < 10:
                z_qs.append(0.0)
                continue
            dcq2 = (xc[:, None] - xq[None, :]) ** 2 + (yc[:, None] - yq[None, :]) ** 2
            ok_cq = dcq2 >= re2
            n_cq = int(np.sum(ok_cq))
            if n_cq < 10:
                z_qs.append(0.0)
                continue
            h_qq = float(np.sum((ok_q & (gq[:, None] == gq[None, :])) * wg[gq][:, None])) / float(n_qq)
            h_cq = float(np.sum((ok_cq & (gc_raw[:, None] == gq[None, :])) * wg[gc_raw][:, None])) / float(n_cq)
            all_g = np.concatenate([gc_raw, gq])
            up, cp_cnt = np.unique(all_g, return_counts=True)
            pp = cp_cnt / float(k_core + nq)
            s_p2w = float(np.sum(pp * pp * wg[up]))
            s_p2w2 = float(np.sum(pp * pp * wg[up] * wg[up]))
            stat = h_cc + h_qq - 2.0 * h_cq
            var_pool = max(s_p2w2 - s_p2w * s_p2w, 0.5 * var_g_glob, 1e-8)
            full_cc = 0.5 * float(k_core) * float(k_core - 1)
            full_qq = 0.5 * float(nq) * float(nq - 1)
            fac = math.sqrt(full_cc / float(n_cc)) / float(k_core) + math.sqrt(full_qq / float(n_qq)) / float(nq)
            se_q = math.sqrt(2.0 * var_pool) * fac * f_disp
            z_qs.append(stat / max(se_q, 1e-8))
        z_qs.sort()
        zgn[b] = z_qs[1]
    return zsp, zgn, lmeso, ymed



def _cross2d(ox: float, oy: float, ax: float, ay: float, bx: float, by: float) -> float:
    return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)


def _pt_seg_dist2(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx = bx - ax; dy = by - ay; d2 = dx * dx + dy * dy
    if d2 <= 0.0:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / d2))
    return (px - (ax + t * dx)) ** 2 + (py - (ay + t * dy)) ** 2


def build_convex_hulls_2d(anc_x, anc_y, nuc_indptr, n_pr: int, n_threads: int = 1):
    _ = n_threads
    ax = np.asarray(anc_x, dtype=np.float64); ay = np.asarray(anc_y, dtype=np.float64)
    ip = np.asarray(nuc_indptr, dtype=np.int64)
    hcx = np.zeros(n_pr, dtype=np.float64); hcy = np.zeros(n_pr, dtype=np.float64)
    hrad = np.zeros(n_pr, dtype=np.float64); hval = np.zeros(n_pr, dtype=np.bool_)
    hulls = []
    for c in range(n_pr):
        s, e = int(ip[c]), int(ip[c + 1])
        if e <= s:
            hulls.append([]); continue
        xs = ax[s:e]; ys = ay[s:e]
        x0, x1 = float(xs.min()), float(xs.max()); y0, y1 = float(ys.min()), float(ys.max())
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        hcx[c], hcy[c] = cx, cy
        span = max(x1 - x0, y1 - y0)
        if span <= 0.0:
            hulls.append([]); continue
        pts = sorted(set(zip((xs - cx).tolist(), (ys - cy).tolist())))
        if len(pts) <= 1:
            hulls.append([]); continue
        tol = 1e-12 * span * span
        lo, hi = [], []
        for p in pts:
            while len(lo) >= 2 and _cross2d(lo[-2][0], lo[-2][1], lo[-1][0], lo[-1][1], p[0], p[1]) <= tol:
                lo.pop()
            lo.append(p)
        for p in reversed(pts):
            while len(hi) >= 2 and _cross2d(hi[-2][0], hi[-2][1], hi[-1][0], hi[-1][1], p[0], p[1]) <= tol:
                hi.pop()
            hi.append(p)
        lo = lo[:-1] + hi[:-1]
        if len(lo) < 2:
            lo = [pts[0], pts[-1]]
        rmax2 = max(p[0] * p[0] + p[1] * p[1] for p in lo)
        hrad[c] = math.sqrt(rmax2)
        hval[c] = (len(lo) >= 2 and rmax2 > 0.0)
        hulls.append([(p[0] + cx, p[1] + cy) for p in lo])
    hip = np.zeros(n_pr + 1, dtype=np.int64)
    tot = 0
    for c, hv in enumerate(hulls):
        hip[c] = tot; tot += len(hv)
    hip[n_pr] = tot
    hx = np.empty(tot, dtype=np.float64); hy = np.empty(tot, dtype=np.float64)
    for c, hv in enumerate(hulls):
        p0 = int(hip[c])
        for i, (vx, vy) in enumerate(hv):
            hx[p0 + i] = vx; hy[p0 + i] = vy
    return hip, hx, hy, hcx, hcy, hrad, hval


def validate_convex_hulls_2d(hull_indptr, hull_x, hull_y, hull_r, hull_valid, anc_x, anc_y, nuc_indptr, nbr_indptr, nbr_idx, n_pr: int, n_threads: int = 1):
    _ = n_threads
    out = np.array(hull_valid, dtype=np.bool_, copy=True)
    for c in range(n_pr):
        if not out[c]:
            continue
        hs, he = int(hull_indptr[c]), int(hull_indptr[c + 1]); hn = he - hs
        if hn < 2:
            out[c] = False; continue
        xs = hull_x[hs:he]; ys = hull_y[hs:he]
        xmin, xmax = float(xs.min()), float(xs.max()); ymin, ymax = float(ys.min()), float(ys.max())
        tol = 1e-12 * max(float(hull_r[c]) ** 2, 1e-18)
        ok = True
        for ni in range(int(nbr_indptr[c]), int(nbr_indptr[c + 1])):
            if not ok: break
            c2 = int(nbr_idx[ni])
            if c2 == c: continue
            for j in range(int(nuc_indptr[c2]), int(nuc_indptr[c2 + 1])):
                px, py = float(anc_x[j]), float(anc_y[j])
                if px < xmin - 1e-9 or px > xmax + 1e-9 or py < ymin - 1e-9 or py > ymax + 1e-9:
                    continue
                if hn == 2:
                    if _pt_seg_dist2(px, py, float(xs[0]), float(ys[0]), float(xs[1]), float(ys[1])) <= tol:
                        ok = False; break
                else:
                    inside = True
                    for k in range(hn):
                        k2 = (k + 1) % hn
                        if _cross2d(float(xs[k]), float(ys[k]), float(xs[k2]), float(ys[k2]), px, py) < -tol:
                            inside = False; break
                    if inside:
                        ok = False; break
        out[c] = ok
    return out


def compute_hull_d_surf(pts2, cand, ds, hs, has_z: bool, dz, hull_indptr, hull_x, hull_y, hull_valid, n_pr: int, n_threads: int = 1):
    _ = n_threads
    n, k_cand = cand.shape
    for i in range(n):
        px, py = float(pts2[i, 0]), float(pts2[i, 1])
        for s in range(k_cand):
            if not hs[i, s]:
                continue
            c = int(cand[i, s])
            if c <= 0 or c > n_pr:
                continue
            ci = c - 1
            if not hull_valid[ci]:
                continue
            st, en = int(hull_indptr[ci]), int(hull_indptr[ci + 1]); hn = en - st
            if hn < 2:
                continue
            inside = hn >= 3
            min_d2 = float("inf")
            for k in range(hn):
                k2 = (k + 1) % hn
                x1, y1 = float(hull_x[st + k]), float(hull_y[st + k])
                x2, y2 = float(hull_x[st + k2]), float(hull_y[st + k2])
                if inside and _cross2d(x1, y1, x2, y2, px, py) < 0.0:
                    inside = False
                e2 = _pt_seg_dist2(px, py, x1, y1, x2, y2)
                if e2 < min_d2:
                    min_d2 = e2
            d_xy = 0.0 if inside else math.sqrt(max(min_d2, 0.0))
            if has_z:
                dzi = float(dz[i, s])
                ds[i, s] = math.hypot(d_xy, dzi) if dzi > 0.0 else d_xy
            else:
                ds[i, s] = d_xy



def has_openmp() -> bool:
    return False
