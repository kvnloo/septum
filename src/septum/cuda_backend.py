"""Optional PyTorch-CUDA (FP64) acceleration backend for SEPTUM.

Implements the exact sparse log-domain unbalanced Sinkhorn OT, affinity,
and assignment kernels in IEEE-754 float64 on GPU, falling back to the CPU
kernel module for one-shot CPU-bound preprocessing steps.
"""
from __future__ import annotations

import math

import numpy as np


def is_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


class CudaKernels:
    """Thin FP64 PyTorch-CUDA wrapper matching the ``septum._core`` kernel API."""

    def __init__(self, cpu_fallback) -> None:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA backend requested but no CUDA device is available.")
        self._torch = torch
        self._dev = torch.device("cuda")
        self._cpu = cpu_fallback

    def __getattr__(self, name: str):
        return getattr(self._cpu, name)

    def solve_unbalanced_sinkhorn(
        self, L0, Lfg, cand, w, bcap, active, gamma: float,
        vinit, has_vinit: bool, max_iter: int, tol: float, n_threads: int = 1,
    ):
        _ = n_threads
        torch = self._torch
        dev = self._dev
        n, k_cand = cand.shape
        n_cells = len(bcap)

        t_L0 = torch.from_numpy(np.ascontiguousarray(L0, dtype=np.float64)).to(dev)
        t_Lfg = torch.from_numpy(np.ascontiguousarray(Lfg, dtype=np.float64)).to(dev)
        t_cand = torch.from_numpy(np.ascontiguousarray(cand, dtype=np.int64)).to(dev)
        t_w = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float64)).to(dev)
        t_logb = torch.log(torch.clamp(torch.from_numpy(np.ascontiguousarray(bcap, dtype=np.float64)).to(dev), min=1.0))
        t_act = torch.from_numpy(np.ascontiguousarray(active, dtype=np.bool_)).to(dev)

        if has_vinit:
            t_v = torch.from_numpy(np.ascontiguousarray(vinit, dtype=np.float64)).to(dev)
        else:
            t_v = torch.zeros(n_cells, dtype=torch.float64, device=dev)
        t_v = torch.where(t_act, t_v, torch.full_like(t_v, -1e9))

        pos = t_cand > 0
        c_idx = torch.clamp(t_cand - 1, min=0)
        flat_c = c_idx.reshape(-1)
        flat_pos = pos.reshape(-1)
        # Gather positive foreground indices for sparse FP64 index_add_ (GPU atomic reduction)
        pos_lin = torch.nonzero(flat_pos, as_tuple=False).squeeze(1)
        pos_cells = flat_c[pos_lin]
        neg_inf = torch.tensor(-1e30, dtype=torch.float64, device=dev)

        def _row_step(v_vec):
            vals = torch.where(pos, t_Lfg + v_vec[c_idx], neg_inf)
            mx = torch.maximum(t_L0, vals.max(dim=1).values)
            e0 = torch.exp(t_L0 - mx)
            sh = vals - mx.unsqueeze(1)
            efg = torch.where(pos & (sh > -60.0), torch.exp(torch.clamp(sh, min=-60.0)), torch.zeros_like(sh))
            inv_s = 1.0 / torch.clamp(e0 + efg.sum(dim=1), min=1e-300)
            return e0 * inv_s, efg * inv_s.unsqueeze(1)

        n_it = 0
        t_P0 = t_Pfg = None
        w_exp = t_w.unsqueeze(1)
        for it in range(max_iter):
            n_it = it + 1
            t_P0, t_Pfg = _row_step(t_v)
            if gamma <= 1e-6 or n_cells == 0:
                break
            flat_wp = (t_Pfg * w_exp).reshape(-1)[pos_lin]
            mass = torch.zeros(n_cells, dtype=torch.float64, device=dev)
            mass.index_add_(0, pos_cells, flat_wp)
            vn = torch.clamp(gamma * (t_v + t_logb - torch.log(torch.clamp(mass, min=1e-30))), max=0.0)
            vn = torch.where(t_act, vn, torch.full_like(vn, -1e9))
            diff = float((vn[t_act] - t_v[t_act]).abs().max().item()) if bool(t_act.any().item()) else 0.0
            t_v = vn
            if diff < tol:
                t_P0, t_Pfg = _row_step(t_v)
                break

        return t_P0.cpu().numpy(), t_Pfg.cpu().numpy(), t_v.cpu().numpy(), n_it

    def compute_kde_support(self, nn, d_nn, w, cand, p0, pfg, h_kde: float, n_threads: int = 1):
        _ = n_threads
        torch = self._torch
        dev = self._dev
        n, k_cand = cand.shape
        k_top = min(3, k_cand)
        inv_2h2 = 0.5 / (h_kde * h_kde)

        t_nn = torch.from_numpy(np.ascontiguousarray(nn, dtype=np.int64)).to(dev)
        t_dnn = torch.from_numpy(np.ascontiguousarray(d_nn, dtype=np.float64)).to(dev)
        t_w = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float64)).to(dev)
        t_cand = torch.from_numpy(np.ascontiguousarray(cand, dtype=np.int64)).to(dev)
        t_p0 = torch.from_numpy(np.ascontiguousarray(p0, dtype=np.float64)).to(dev)
        t_pfg = torch.from_numpy(np.ascontiguousarray(pfg, dtype=np.float64)).to(dev)

        masked = torch.where(t_cand > 0, t_pfg, torch.full_like(t_pfg, -1.0))
        top_p, ord_t = torch.topk(masked, k=k_top, dim=1, sorted=True)
        top_c = torch.where(top_p > 0.0, torch.gather(t_cand, 1, ord_t), torch.zeros_like(ord_t))
        top_p = torch.clamp(top_p, min=0.0)

        rows = torch.arange(n, device=dev).unsqueeze(1)
        not_self = t_nn != rows
        kw = torch.where(not_self, t_w[t_nn] * torch.exp(-t_dnn * t_dnn * inv_2h2), torch.zeros_like(t_dnn))
        kde_z = kw.sum(dim=1)
        kde_0 = (kw * t_p0[t_nn]).sum(dim=1)

        # Accumulate per neighbor rank to keep peak VRAM small: O(N * K_cand)
        kde_fg = torch.zeros((n, k_cand), dtype=torch.float64, device=dev)
        kp1 = t_nn.shape[1]
        for m in range(kp1):
            j = t_nn[:, m]
            kwm = kw[:, m]
            for t in range(k_top):
                cj = top_c[j, t]
                pj = top_p[j, t]
                valid = (cj > 0) & (pj > 1e-4)
                if not bool(valid.any().item()):
                    continue
                hit = (t_cand == cj.unsqueeze(1)) & valid.unsqueeze(1)
                kde_fg += hit.to(torch.float64) * (kwm * pj).unsqueeze(1)

        return kde_0.cpu().numpy(), kde_fg.cpu().numpy(), kde_z.cpu().numpy()

    def compute_log_affinities(
        self, coords, g, w, prior, lam, cand, ds, pprev,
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
        _ = n_threads
        torch = self._torch
        dev = self._dev
        n, k_cand = cand.shape
        n_genes = phitype.shape[1]
        eps = 1e-12
        t_lbg = torch.from_numpy(np.ascontiguousarray(lam_bg, dtype=np.float64)).to(dev)
        t_bfg = torch.from_numpy(np.ascontiguousarray(bf_gate, dtype=np.float64)).to(dev)

        t_coords = torch.from_numpy(np.ascontiguousarray(coords, dtype=np.float64)).to(dev)
        t_g = torch.from_numpy(np.ascontiguousarray(g, dtype=np.int64)).to(dev)
        t_w = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float64)).to(dev)
        t_pr = torch.from_numpy(np.ascontiguousarray(prior, dtype=np.int64)).to(dev)
        t_lam = torch.from_numpy(np.ascontiguousarray(lam, dtype=np.float64)).to(dev)
        t_cand = torch.from_numpy(np.ascontiguousarray(cand, dtype=np.int64)).to(dev)
        t_ds = torch.from_numpy(np.ascontiguousarray(ds, dtype=np.float64)).to(dev)
        t_pp = torch.from_numpy(np.ascontiguousarray(pprev, dtype=np.float64)).to(dev)
        t_act = torch.from_numpy(np.ascontiguousarray(active, dtype=np.bool_)).to(dev)
        t_mu = torch.from_numpy(np.ascontiguousarray(mu, dtype=np.float64)).to(dev)
        t_prec = torch.from_numpy(np.ascontiguousarray(prec, dtype=np.float64)).to(dev)
        t_ld = torch.from_numpy(np.ascontiguousarray(logdet, dtype=np.float64)).to(dev)

        is_nuc = t_pr > 0
        c_idx = torch.clamp(t_cand - 1, min=0)
        valid = (t_cand > 0) & t_act[c_idx]

        log_lam_hat = log_lam_med + r_dens * (torch.log(torch.clamp(t_lam, min=eps)) - log_lam_med)
        base_fg = (log_lam_hat - torch.log(torch.clamp(t_lbg, min=eps)) + t_bfg).unsqueeze(1)

        dx = t_coords.unsqueeze(1) - t_mu[c_idx]  # (N, K, D)
        d2_mah = torch.einsum("nki,nkij,nkj->nk", dx, t_prec[c_idx], dx)
        term_mah = -0.5 * d2_mah - 0.25 * (t_ld[c_idx] - logdet_ref)
        if kappa_prior > 1e-6:
            t_seta = torch.from_numpy(np.ascontiguousarray(surf_eta, dtype=np.float64)).to(dev)
            t_soff = torch.from_numpy(np.ascontiguousarray(surf_off, dtype=np.float64)).to(dev)
            t_sw = torch.from_numpy(np.ascontiguousarray(surf_w, dtype=np.float64)).to(dev)
            t_stau = torch.from_numpy(np.ascontiguousarray(surf_tau, dtype=np.float64)).to(dev)
            tau_i = t_stau[c_idx]
            sp_x = (t_ds - t_sw[c_idx]) / torch.clamp(tau_i, min=1e-4)
            sp_raw = torch.where(sp_x > 0.0, sp_x + torch.log1p(torch.exp(-sp_x.clamp(min=0.0))), torch.log1p(torch.exp(sp_x.clamp(max=0.0))))
            sp_pen = torch.where(tau_i > 0.0, sp_raw, torch.zeros_like(sp_raw))
            term_surf = (t_soff[c_idx] - t_ds * t_seta[c_idx]) - sp_pen
            term_spatial = torch.where(t_ds < 1e8, kappa_prior * term_surf + (1.0 - kappa_prior) * term_mah, term_mah)
        else:
            term_spatial = term_mah

        if use_kde:
            t_k0 = torch.from_numpy(np.ascontiguousarray(kde0, dtype=np.float64)).to(dev)
            t_kf = torch.from_numpy(np.ascontiguousarray(kdefg, dtype=np.float64)).to(dev)
            t_kz = torch.clamp(torch.from_numpy(np.ascontiguousarray(kdez, dtype=np.float64)).to(dev), min=eps)
            t_kmax = torch.maximum(torch.where(valid, t_kf, torch.zeros_like(t_kf)).max(dim=1, keepdim=True).values, t_k0.unsqueeze(1))
            t_alp = (kde_smooth * t_kz).unsqueeze(1)
            term_kde = torch.log((t_kf + t_alp) / (t_kmax + t_alp))
        else:
            term_kde = 0.0

        if use_gene:
            t_indptr = np.asarray(indptr, dtype=np.int64)
            t_indices = np.asarray(indices, dtype=np.int64)
            row_counts = np.diff(t_indptr)
            csr_rows = np.repeat(np.arange(len(row_counts), dtype=np.int64), row_counts)
            csr_keys = torch.from_numpy(csr_rows * n_genes + t_indices).to(dev)
            csr_vals = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float64)).to(dev)

            q_keys = c_idx * n_genes + t_g.unsqueeze(1)
            if csr_keys.numel() > 0:
                pos_k = torch.searchsorted(csr_keys, q_keys)
                in_b = pos_k < csr_keys.numel()
                pos_safe = torch.clamp(pos_k, max=csr_keys.numel() - 1)
                n_cg = torch.where(in_b & (csr_keys[pos_safe] == q_keys), csr_vals[pos_safe], torch.zeros_like(t_pp))
            else:
                n_cg = torch.zeros_like(t_pp)

            t_qt = torch.from_numpy(np.ascontiguousarray(qtype, dtype=np.float64)).to(dev)
            t_phi = torch.from_numpy(np.ascontiguousarray(phitype, dtype=np.float64)).to(dev)
            t_mng = torch.from_numpy(np.ascontiguousarray(mnuc_g, dtype=np.float64)).to(dev)
            t_mcg = torch.from_numpy(np.ascontiguousarray(mcyto_g, dtype=np.float64)).to(dev)
            t_pbg = torch.from_numpy(np.ascontiguousarray(pbg, dtype=np.float64)).to(dev)
            t_cmn = torch.from_numpy(np.ascontiguousarray(cell_mn, dtype=np.float64)).to(dev)
            t_cmc = torch.from_numpy(np.ascontiguousarray(cell_mc, dtype=np.float64)).to(dev)
            t_czn = torch.from_numpy(np.ascontiguousarray(cell_zn, dtype=np.float64)).to(dev)
            t_czc = torch.from_numpy(np.ascontiguousarray(cell_zc, dtype=np.float64)).to(dev)

            mu_cg = (t_qt[c_idx] * t_phi[:, t_g].T.unsqueeze(1)).sum(dim=2)
            loo = t_w.unsqueeze(1) * t_pp
            n_cg_loo = torch.clamp(n_cg - loo, min=0.0)
            in_exp = is_nuc.unsqueeze(1)
            mn_c = torch.clamp(t_cmn[c_idx] - torch.where(in_exp, loo, torch.zeros_like(loo)), min=0.0)
            mc_c = torch.clamp(t_cmc[c_idx] - torch.where(in_exp, torch.zeros_like(loo), loo), min=0.0)
            mng_i = t_mng[t_g].unsqueeze(1)
            mcg_i = t_mcg[t_g].unsqueeze(1)
            denom_cg = mn_c * mng_i + mc_c * mcg_i + alpha_within
            theta_cg = (n_cg_loo + alpha_within * mu_cg) / torch.clamp(denom_cg, min=eps)
            z_norm = torch.where(in_exp, t_czn[c_idx], t_czc[c_idx])
            m_comp_i = torch.where(in_exp, mng_i, mcg_i)
            p_cg = (theta_cg * m_comp_i) / torch.clamp(z_norm, min=eps)
            log_pbg_i = torch.log(torch.clamp(t_pbg[t_g], min=eps)).unsqueeze(1)
            t_pavg = torch.from_numpy(np.ascontiguousarray(pavg, dtype=np.float64)).to(dev)
            t_betag = torch.from_numpy(np.ascontiguousarray(beta_g, dtype=np.float64)).to(dev)
            z_fg_comp = torch.where(
                in_exp,
                torch.full_like(in_exp, max(float(z_fg_n), eps), dtype=torch.float64),
                torch.full_like(in_exp, max(float(z_fg_c), eps), dtype=torch.float64),
            )
            log_pavg_i = torch.log(torch.clamp((t_pavg[t_g].unsqueeze(1) * m_comp_i) / z_fg_comp, min=eps))
            bg_i = t_betag[t_g].unsqueeze(1)
            term_gene = t_w.unsqueeze(1) * ((log_pavg_i - log_pbg_i) + bg_i * (torch.log(torch.clamp(p_cg, min=eps)) - log_pavg_i))
        else:
            term_gene = 0.0

        term_prior = torch.where(t_cand == t_pr.unsqueeze(1), torch.tensor(float(b_prior_bonus), dtype=torch.float64, device=dev), torch.tensor(0.0, dtype=torch.float64, device=dev))
        Lfg = torch.where(valid, base_fg + term_spatial + term_kde + term_gene + term_prior, torch.full_like(t_pp, -1e9))
        return np.zeros(n, dtype=np.float64), Lfg.cpu().numpy()
