// SEPTUM C++20 core kernels for sparse log-domain unbalanced Sinkhorn OT
// spatial transcript-to-cell segmentation.
//
// Determinism contract: every parallel loop operates strictly over disjoint
// output rows over contiguous slices. Each reduction executes sequentially
// in canonical order or over independent cells; integer counts are exact.
// No parallel runtime is required by the extension.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <numeric>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#include <functional>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <unordered_map>
#include <stdexcept>
#include <thread>
#include <exception>

#include "team.hpp"

namespace py = pybind11;

namespace {

using septum_mt::slices;


constexpr double kEps = 1e-12;
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kHuge = 1e9;
constexpr double kNegHuge = -1e9;

using ArrF64 = py::array_t<double, py::array::c_style | py::array::forcecast>;
using ArrI32 = py::array_t<int32_t, py::array::c_style | py::array::forcecast>;
using ArrI64 = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using ArrBool = py::array_t<bool, py::array::c_style | py::array::forcecast>;
using ArrF64Mut = py::array_t<double, py::array::c_style>;
using ArrI32Mut = py::array_t<int32_t, py::array::c_style>;
using ArrBoolMut = py::array_t<bool, py::array::c_style>;

inline int clamp_threads(int n_threads) {
    return n_threads < 1 ? 1 : n_threads;
}

inline double csr_lookup(
    const int32_t* indptr,
    const int32_t* indices,
    const double* data,
    int32_t row,
    int32_t col
) {
    int32_t lo = indptr[row];
    int32_t hi = indptr[row + 1] - 1;
    while (lo <= hi) {
        const int32_t mid = lo + ((hi - lo) >> 1);
        const int32_t c = indices[mid];
        if (c == col) return data[mid];
        if (c < col) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return 0.0;
}

// Deterministic 3x3 symmetric eigendecomposition via cyclic Jacobi rotations.
inline void sym_eigh_3x3(const double A_in[3][3], double evals[3], double V[3][3]) {
    double A[3][3];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            A[r][c] = A_in[r][c];
            V[r][c] = (r == c) ? 1.0 : 0.0;
        }
    }
    for (int sweep = 0; sweep < 30; ++sweep) {
        int p = 0, q = 1;
        double max_off = std::abs(A[0][1]);
        if (std::abs(A[0][2]) > max_off) { max_off = std::abs(A[0][2]); p = 0; q = 2; }
        if (std::abs(A[1][2]) > max_off) { max_off = std::abs(A[1][2]); p = 1; q = 2; }
        if (max_off <= 1e-15 * (std::abs(A[0][0]) + std::abs(A[1][1]) + std::abs(A[2][2]) + 1e-30)) {
            break;
        }
        const double app = A[p][p];
        const double aqq = A[q][q];
        const double apq = A[p][q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0)
            ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
            : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = 0.0;
        A[q][p] = 0.0;
        for (int r = 0; r < 3; ++r) {
            if (r != p && r != q) {
                const double arp = A[r][p];
                const double arq = A[r][q];
                A[r][p] = c * arp - s * arq;
                A[p][r] = A[r][p];
                A[r][q] = s * arp + c * arq;
                A[q][r] = A[r][q];
            }
            const double vrp = V[r][p];
            const double vrq = V[r][q];
            V[r][p] = c * vrp - s * vrq;
            V[r][q] = s * vrp + c * vrq;
        }
    }
    evals[0] = A[0][0];
    evals[1] = A[1][1];
    evals[2] = A[2][2];
}

// 1. Weighted k_d-NN 2D density and Gaussian-smoothed log-density.
template<class IndexArray>
std::pair<py::array_t<double>, py::array_t<double>> compute_density_and_smooth(
    const ArrF64& d2_arr,
    const IndexArray& nn_arr,
    const ArrF64& w_arr,
    int k_d,
    double h_kde,
    int n_threads
) {
    const int64_t n = nn_arr.shape(0);
    const int64_t kp1 = nn_arr.shape(1);
    const double* d2 = d2_arr.data();
    const auto* nn = nn_arr.data();
    const double* w = w_arr.data();

    py::array_t<double> lam_arr(n);
    py::array_t<double> log_lam_s_arr(n);
    std::vector<double> log_lam(static_cast<size_t>(n));
    double* lam = lam_arr.mutable_data();
    double* lls = log_lam_s_arr.mutable_data();

    const double inv_2h2 = 0.5 / (h_kde * h_kde);
    const double corr = (k_d > 1) ? (static_cast<double>(k_d - 1) / static_cast<double>(k_d)) : 1.0;
    const int nt = clamp_threads(n_threads);
    (void)nt;

    {
        py::gil_scoped_release release;
        slices(nt, 0, n, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t i = row_begin; i < row_end; ++i) {
                double wk = 0.0;
                int cnt = 0;
                double rk = 0.0;
                const int64_t base = i * kp1;
                for (int64_t m = 0; m < kp1; ++m) {
                    const int64_t j = nn[base + m];
                    if (j == i) continue;
                    wk += w[j];
                    ++cnt;
                    if (cnt == k_d) {
                        rk = d2[base + m];
                        break;
                    }
                }
                if (rk < 1e-6) rk = 1e-6;
                const double val = std::max(wk * corr / (kPi * rk * rk), kEps);
                lam[i] = val;
                log_lam[static_cast<size_t>(i)] = std::log(val);
            }
        });

        slices(nt, 0, n, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t i = row_begin; i < row_end; ++i) {
                double num = w[i] * log_lam[static_cast<size_t>(i)];
                double den = w[i];
                const int64_t base = i * kp1;
                for (int64_t m = 0; m < kp1; ++m) {
                    const int64_t j = nn[base + m];
                    if (j == i) continue;
                    const double dd = d2[base + m];
                    const double kw = w[j] * std::exp(-dd * dd * inv_2h2);
                    num += kw * log_lam[static_cast<size_t>(j)];
                    den += kw;
                }
                lls[i] = num / std::max(den, kEps);
            }
        });
    }
    return {lam_arr, log_lam_s_arr};
}

// 2. Per-row numerator, weight sum, and squared-weight sum for k_d-NN homophily.
template<class IndexArray>
std::tuple<double, double, double> pearson_homophily_sums(
    const IndexArray& nn_arr,
    const ArrI32& g_arr,
    const ArrF64& w_arr,
    const ArrF64& wg_arr,
    int k_d,
    int n_threads
) {
    const int64_t n = nn_arr.shape(0);
    const int64_t kp1 = nn_arr.shape(1);
    const auto* nn = nn_arr.data();
    const int32_t* g = g_arr.data();
    const double* w = w_arr.data();
    const double* wg = wg_arr.data();
    const int nt = clamp_threads(n_threads);
    (void)nt;

    std::vector<double> rs(static_cast<size_t>(n));
    std::vector<double> rw(static_cast<size_t>(n));
    std::vector<double> rw2(static_cast<size_t>(n));
    double s_tot = 0.0, w_tot = 0.0, w2_tot = 0.0;

    {
        py::gil_scoped_release release;
        slices(nt, 0, n, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t i = row_begin; i < row_end; ++i) {
                const int32_t gi = g[i];
                const double wi = w[i];
                const double wgi = wg[gi];
                const int64_t base = i * kp1;
                int cnt = 0;
                double s = 0.0, ws = 0.0, w2s = 0.0;
                for (int64_t m = 0; m < kp1; ++m) {
                    const int64_t j = nn[base + m];
                    if (j == i) continue;
                    const double ww = wi * w[j];
                    ws += ww;
                    w2s += ww * ww;
                    if (g[j] == gi) s += ww * wgi;
                    ++cnt;
                    if (cnt == k_d) break;
                }
                rs[static_cast<size_t>(i)] = s;
                rw[static_cast<size_t>(i)] = ws;
                rw2[static_cast<size_t>(i)] = w2s;
            }
        });
        for (int64_t i = 0; i < n; ++i) {
            s_tot += rs[static_cast<size_t>(i)];
            w_tot += rw[static_cast<size_t>(i)];
            w2_tot += rw2[static_cast<size_t>(i)];
        }
    }
    return {s_tot, w_tot, w2_tot};
}

// 3. Compare Pearson gene homophily for xy-neighbors close vs far in z.
template<class IndexArray>
std::tuple<double, double, double, double, double, double> z_split_homophily_sums(
    const IndexArray& nn_arr,
    const ArrF64& z_arr,
    const ArrI32& g_arr,
    const ArrF64& w_arr,
    const ArrF64& wg_arr,
    int k_d,
    double dz_med,
    int n_threads
) {
    const int64_t n = nn_arr.shape(0);
    const int64_t kp1 = nn_arr.shape(1);
    const auto* nn = nn_arr.data();
    const double* z = z_arr.data();
    const int32_t* g = g_arr.data();
    const double* w = w_arr.data();
    const double* wg = wg_arr.data();
    const int nt = clamp_threads(n_threads);
    (void)nt;

    std::vector<double> buf(static_cast<size_t>(n) * 6);
    double out[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    {
        py::gil_scoped_release release;
        slices(nt, 0, n, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t i = row_begin; i < row_end; ++i) {
                const int32_t gi = g[i];
                const double wi = w[i];
                const double zi = z[i];
                const double wgi = wg[gi];
                const int64_t base = i * kp1;
                int cnt = 0;
                double a1 = 0.0, b1 = 0.0, c1 = 0.0, a2 = 0.0, b2 = 0.0, c2 = 0.0;
                for (int64_t m = 0; m < kp1; ++m) {
                    const int64_t j = nn[base + m];
                    if (j == i) continue;
                    const double ww = wi * w[j];
                    const double hit = (g[j] == gi) ? wgi : 0.0;
                    if (std::abs(zi - z[j]) <= dz_med) {
                        a1 += ww * hit; b1 += ww; c1 += ww * ww;
                    } else {
                        a2 += ww * hit; b2 += ww; c2 += ww * ww;
                    }
                    ++cnt;
                    if (cnt == k_d) break;
                }
                double* row = &buf[static_cast<size_t>(i) * 6];
                row[0] = a1; row[1] = b1; row[2] = c1;
                row[3] = a2; row[4] = b2; row[5] = c2;
            }
        });
        for (int64_t i = 0; i < n; ++i) {
            const double* row = &buf[static_cast<size_t>(i) * 6];
            for (int t = 0; t < 6; ++t) out[t] += row[t];
        }
    }
    return {out[0], out[1], out[2], out[3], out[4], out[5]};
}

// 4. Identify local maxima and prior neighborhood coverage in k-NN graph.
template<class IndexArray>
std::pair<py::array_t<bool>, py::array_t<bool>> find_local_maxima_and_prior_cover(
    const IndexArray& nn_arr,
    const ArrF64& score_arr,
    const ArrI32& prior_arr,
    int n_threads
) {
    const int64_t n = nn_arr.shape(0);
    const int64_t kp1 = nn_arr.shape(1);
    const auto* nn = nn_arr.data();
    const double* score = score_arr.data();
    const int32_t* prior = prior_arr.data();
    const int nt = clamp_threads(n_threads);
    (void)nt;

    py::array_t<bool> is_max_arr(n);
    py::array_t<bool> has_pr_arr(n);
    bool* is_max = is_max_arr.mutable_data();
    bool* has_pr = has_pr_arr.mutable_data();

    {
        py::gil_scoped_release release;
        slices(nt, 0, n, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t i = row_begin; i < row_end; ++i) {
                const double si = score[i];
                bool hp = (prior[i] > 0);
                bool ok = true;
                const int64_t base = i * kp1;
                for (int64_t m = 0; m < kp1; ++m) {
                    const int64_t j = nn[base + m];
                    if (j == i) continue;
                    if (prior[j] > 0) hp = true;
                    const double sj = score[j];
                    if (sj > si || (sj == si && j < i)) ok = false;
                }
                is_max[i] = ok;
                has_pr[i] = hp;
            }
        });
    }
    return {is_max_arr, has_pr_arr};
}

// 5. Assemble k_cand distinct candidate cells (1-indexed) and surface distances.
std::tuple<py::array_t<int32_t>, py::array_t<double>, py::array_t<bool>> build_initial_candidates(
    const ArrF64& anc_d_arr,
    const ArrI32& anc_c_arr,
    const ArrF64& cen_d_arr,
    const ArrI32& cen_c_arr,
    const ArrI32& prior_arr,
    int k_cand,
    bool has_anc,
    int n_threads
) {
    const int64_t n = cen_c_arr.shape(0);
    const int64_t k_anc = has_anc ? anc_c_arr.shape(1) : 0;
    const int64_t k_cen = cen_c_arr.shape(1);
    const double* anc_d = anc_d_arr.data();
    const int32_t* anc_c = anc_c_arr.data();
    const double* cen_d = cen_d_arr.data();
    const int32_t* cen_c = cen_c_arr.data();
    const int32_t* prior = prior_arr.data();
    const int nt = clamp_threads(n_threads);
    (void)nt;

    py::array_t<int32_t> cand_arr({n, static_cast<int64_t>(k_cand)});
    py::array_t<double> ds_arr({n, static_cast<int64_t>(k_cand)});
    py::array_t<bool> hs_arr({n, static_cast<int64_t>(k_cand)});
    int32_t* cand = cand_arr.mutable_data();
    double* ds = ds_arr.mutable_data();
    bool* hs = hs_arr.mutable_data();

    {
        py::gil_scoped_release release;
        slices(nt, 0, n, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t i = row_begin; i < row_end; ++i) {
                const int64_t ob = i * k_cand;
                for (int s = 0; s < k_cand; ++s) {
                    cand[ob + s] = 0;
                    ds[ob + s] = kHuge;
                    hs[ob + s] = false;
                }
                int cnt = 0;
                const int32_t pi = prior[i];
                if (pi > 0 && k_cand > 0) {
                    cand[ob] = pi;
                    ds[ob] = 0.0;
                    hs[ob] = true;
                    cnt = 1;
                }
                if (has_anc) {
                    const int64_t ab = i * k_anc;
                    for (int64_t m = 0; m < k_anc; ++m) {
                        const int32_t c = anc_c[ab + m];
                        if (c <= 0) continue;
                        const double dc = anc_d[ab + m];
                        int found = -1;
                        for (int s = 0; s < cnt; ++s) {
                            if (cand[ob + s] == c) { found = s; break; }
                        }
                        if (found >= 0) {
                            if (dc < ds[ob + found]) {
                                ds[ob + found] = dc;
                                hs[ob + found] = true;
                            }
                        } else if (cnt < k_cand) {
                            cand[ob + cnt] = c;
                            ds[ob + cnt] = dc;
                            hs[ob + cnt] = true;
                            ++cnt;
                        }
                    }
                }
                const int64_t cb = i * k_cen;
                for (int64_t m = 0; m < k_cen && cnt < k_cand; ++m) {
                    const int32_t c = cen_c[cb + m];
                    if (c <= 0) continue;
                    bool found = false;
                    for (int s = 0; s < cnt; ++s) {
                        if (cand[ob + s] == c) { found = true; break; }
                    }
                    if (!found) {
                        cand[ob + cnt] = c;
                        ds[ob + cnt] = cen_d[cb + m];
                        hs[ob + cnt] = false;
                        ++cnt;
                    }
                }
            }
        });
    }
    return {cand_arr, ds_arr, hs_arr};
}

// 6. Deterministic peak neighborhood seeding.
template<class IndexArray>
py::array_t<int32_t> seed_peak_owners(
    const ArrI64& pk_seeds_arr,
    const IndexArray& nn_arr,
    int n_pr,
    int k_d
) {
    const int64_t n = nn_arr.shape(0);
    const int64_t kp1 = nn_arr.shape(1);
    const int64_t n_pk = pk_seeds_arr.shape(0);
    const int64_t* pk = pk_seeds_arr.data();
    const auto* nn = nn_arr.data();

    py::array_t<int32_t> owner_arr(n);
    int32_t* owner = owner_arr.mutable_data();
    std::memset(owner, 0, static_cast<size_t>(n) * sizeof(int32_t));
    const int64_t lim = std::min<int64_t>(k_d + 1, kp1);

    {
        py::gil_scoped_release release;
        for (int64_t p_i = 0; p_i < n_pk; ++p_i) {
            const int64_t tx_p = pk[p_i];
            const int32_t cid_p = static_cast<int32_t>(n_pr + p_i + 1);
            const int64_t base = tx_p * kp1;
            for (int64_t m = 0; m < lim; ++m) {
                const int64_t j = nn[base + m];
                if (owner[j] == 0) {
                    owner[j] = cid_p;
                }
            }
        }
    }
    return owner_arr;
}

// 7. Refresh candidate slots along k-NN graph with geodesic d_surf propagation.
template<class IndexArray>
std::tuple<py::array_t<int32_t>, py::array_t<double>, py::array_t<bool>, py::array_t<double>>
refresh_candidates_from_knn(
    const IndexArray& nn_arr,
    const ArrF64& d_nn_arr,
    const ArrI32& cand_arr,
    const ArrF64& ds_arr,
    const ArrBool& hs_arr,
    const ArrF64& pfg_arr,
    const ArrI32& prior_arr,
    const ArrBool& active_arr,
    int n_threads
) {
    const int64_t n = cand_arr.shape(0);
    const int64_t k_cand = cand_arr.shape(1);
    const int64_t kp1 = nn_arr.shape(1);
    const auto* nn = nn_arr.data();
    const double* d_nn = d_nn_arr.data();
    const int32_t* cand = cand_arr.data();
    const double* ds = ds_arr.data();
    const bool* hs = hs_arr.data();
    const double* pfg = pfg_arr.data();
    const int32_t* prior = prior_arr.data();
    const bool* active = active_arr.data();
    const int nt = clamp_threads(n_threads);
    (void)nt;

    py::array_t<int32_t> ncand_arr({n, k_cand});
    py::array_t<double> nds_arr({n, k_cand});
    py::array_t<bool> nhs_arr({n, k_cand});
    py::array_t<double> npfg_arr({n, k_cand});
    int32_t* ncand = ncand_arr.mutable_data();
    double* nds = nds_arr.mutable_data();
    bool* nhs = nhs_arr.mutable_data();
    double* npfg = npfg_arr.mutable_data();

    std::vector<int32_t> dom_c(static_cast<size_t>(n), 0);
    std::vector<double> dom_p(static_cast<size_t>(n), 0.0);
    std::vector<double> dom_ds(static_cast<size_t>(n), kHuge);
    std::vector<uint8_t> dom_hs(static_cast<size_t>(n), 0);
    const int64_t lim = std::min<int64_t>(13, kp1);

    {
        py::gil_scoped_release release;
        slices(nt, 0, n, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t i = row_begin; i < row_end; ++i) {
                const int64_t base = i * k_cand;
                double bp = 0.0;
                int32_t bc = 0;
                double bds = kHuge;
                uint8_t bhs = 0;
                for (int64_t s = 0; s < k_cand; ++s) {
                    const int32_t c = cand[base + s];
                    if (c > 0 && active[c - 1] && pfg[base + s] > bp) {
                        bp = pfg[base + s];
                        bc = c;
                        bds = ds[base + s];
                        bhs = hs[base + s] ? 1 : 0;
                    }
                }
                dom_c[static_cast<size_t>(i)] = bc;
                dom_p[static_cast<size_t>(i)] = bp;
                dom_ds[static_cast<size_t>(i)] = bds;
                dom_hs[static_cast<size_t>(i)] = bhs;
            }
        });

        slices(nt, 0, n, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t i = row_begin; i < row_end; ++i) {
                const int64_t base = i * k_cand;
                const int32_t pi = prior[i];
                double slot_p[32];
                for (int64_t s = 0; s < k_cand; ++s) {
                    const int32_t c = cand[base + s];
                    if (c > 0 && active[c - 1]) {
                        ncand[base + s] = c;
                        nds[base + s] = ds[base + s];
                        nhs[base + s] = hs[base + s];
                        npfg[base + s] = pfg[base + s];
                        if (s < 32) slot_p[s] = pfg[base + s];
                    } else {
                        ncand[base + s] = 0;
                        nds[base + s] = kHuge;
                        nhs[base + s] = false;
                        npfg[base + s] = 0.0;
                        if (s < 32) slot_p[s] = -1.0;
                    }
                }
                const int64_t nb = i * kp1;
                const int64_t kc_cap = std::min<int64_t>(k_cand, 32);
                for (int64_t m = 0; m < lim; ++m) {
                    const int64_t j = nn[nb + m];
                    if (j == i) continue;
                    const int32_t cj = dom_c[static_cast<size_t>(j)];
                    if (cj <= 0 || dom_p[static_cast<size_t>(j)] < 0.25) continue;
                    bool present = false;
                    for (int64_t s = 0; s < k_cand; ++s) {
                        if (ncand[base + s] == cj) { present = true; break; }
                    }
                    if (present) continue;
                    int64_t worst_s = -1;
                    double worst_p = 0.05;
                    for (int64_t s = 0; s < kc_cap; ++s) {
                        const int32_t cs = ncand[base + s];
                        if (cs == pi && pi > 0 && active[pi - 1]) continue;
                        if (slot_p[s] < worst_p) {
                            worst_p = slot_p[s];
                            worst_s = s;
                        }
                    }
                    if (worst_s >= 0) {
                        ncand[base + worst_s] = cj;
                        if (dom_hs[static_cast<size_t>(j)] && dom_ds[static_cast<size_t>(j)] < 1e8) {
                            nds[base + worst_s] = dom_ds[static_cast<size_t>(j)] + d_nn[nb + m];
                            nhs[base + worst_s] = true;
                        } else {
                            nds[base + worst_s] = kHuge;
                            nhs[base + worst_s] = false;
                        }
                        npfg[base + worst_s] = 0.0;
                        slot_p[worst_s] = dom_p[static_cast<size_t>(j)] * 0.2;
                    }
                }
            }
        });
    }
    return {ncand_arr, nds_arr, nhs_arr, npfg_arr};
}

// 8. Leave-one-out isotropic Gaussian KDE of cell and background posteriors.
template<class IndexArray>
std::pair<py::array_t<double>, py::array_t<double>> compute_kde_support(
    const IndexArray& nn_arr,
    const ArrF64& d_nn_arr,
    const ArrF64& w_arr,
    const ArrI32& cand_arr,
    const ArrF64& pfg_arr,
    double h_kde,
    int n_threads
) {
    const int64_t n = cand_arr.shape(0);
    const int64_t k_cand = cand_arr.shape(1);
    const int64_t kp1 = nn_arr.shape(1);
    const auto* nn = nn_arr.data();
    const double* d_nn = d_nn_arr.data();
    const double* w = w_arr.data();
    const int32_t* cand = cand_arr.data();
    const double* pfg = pfg_arr.data();
    const int nt = clamp_threads(n_threads);
    (void)nt;

    const double inv_2h2 = 0.5 / (h_kde * h_kde);
    py::array_t<double> kdefg_arr({n, k_cand});
    py::array_t<double> kdez_arr(n);
    double* kdefg = kdefg_arr.mutable_data();
    double* kdez = kdez_arr.mutable_data();

    const int k_top = static_cast<int>(std::min<int64_t>(3, k_cand));
    std::vector<int32_t> top_c(static_cast<size_t>(n) * 3, 0);
    std::vector<double> top_p(static_cast<size_t>(n) * 3, 0.0);

    {
        py::gil_scoped_release release;
        slices(nt, 0, n, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t i = row_begin; i < row_end; ++i) {
                const int64_t cb = i * k_cand;
                const size_t tb = static_cast<size_t>(i) * 3;
                for (int t = 0; t < k_top; ++t) {
                    double bp = -1.0;
                    int32_t bc = 0;
                    for (int64_t s = 0; s < k_cand; ++s) {
                        const int32_t cs = cand[cb + s];
                        if (cs <= 0) continue;
                        bool used = false;
                        for (int u = 0; u < t; ++u) {
                            if (top_c[tb + u] == cs) { used = true; break; }
                        }
                        if (!used && pfg[cb + s] > bp) {
                            bp = pfg[cb + s];
                            bc = cs;
                        }
                    }
                    if (bp > 0.0) {
                        top_c[tb + t] = bc;
                        top_p[tb + t] = bp;
                    }
                }
            }
        });

        slices(nt, 0, n, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t i = row_begin; i < row_end; ++i) {
                const int64_t cb = i * k_cand;
                const int64_t nb = i * kp1;
                for (int64_t s = 0; s < k_cand; ++s) kdefg[cb + s] = 0.0;
                double zsum = 0.0;
                for (int64_t m = 0; m < kp1; ++m) {
                    const int64_t j = nn[nb + m];
                    if (j == i) continue;
                    const double dd = d_nn[nb + m];
                    const double kw = w[j] * std::exp(-dd * dd * inv_2h2);
                    zsum += kw;
                    const size_t tb = static_cast<size_t>(j) * 3;
                    for (int t = 0; t < k_top; ++t) {
                        const int32_t cj = top_c[tb + t];
                        if (cj <= 0) break;
                        const double pj = top_p[tb + t];
                        if (pj <= 1e-4) break;
                        for (int64_t s = 0; s < k_cand; ++s) {
                            if (cand[cb + s] == cj) {
                                kdefg[cb + s] += kw * pj;
                                break;
                            }
                        }
                    }
                }
                kdez[i] = zsum;
            }
        });
    }
    return {kdefg_arr, kdez_arr};
}

// 9. Compute exact log-affinity matrix (L0[N], Lfg[N, K_cand]) in nats.
std::pair<py::array_t<double>, py::array_t<double>> compute_log_affinities(
    const ArrF64& coords_arr,
    const ArrI32& g_arr,
    const ArrF64& w_arr,
    const ArrI32& prior_arr,
    const ArrF64& lam_arr,
    const ArrI32& cand_arr,
    const ArrF64& ds_arr,
    const ArrF64& pprev_arr,
    const ArrF64& kdefg_arr,
    const ArrF64& kdez_arr,
    bool use_kde,
    const ArrBool& active_arr,
    const ArrF64& mu_arr,
    const ArrF64& prec_arr,
    const ArrF64& logdet_arr,
    double logdet_ref,
    const ArrI32& indptr_arr,
    const ArrI32& indices_arr,
    const ArrF64& data_arr,
    const ArrF64& cell_mn_arr,
    const ArrF64& cell_mc_arr,
    const ArrF64& cell_zn_arr,
    const ArrF64& cell_zc_arr,
    const ArrF64& qtype_arr,
    const ArrF64& phitype_arr,
    const ArrF64& mnuc_g_arr,
    const ArrF64& mcyto_g_arr,
    const ArrF64& pbg_arr,
    double alpha_within,
    bool use_gene,
    const ArrF64& surf_eta_arr,
    const ArrF64& surf_off_arr,
    const ArrF64& surf_w_arr,
    const ArrF64& surf_tau_arr,
    double kappa_prior,
    double b_prior_bonus,
    double log_lam_med,
    const ArrF64& lam_bg_arr,
    double r_dens,
    const ArrF64& bf_gate_arr,
    double kde_smooth,
    const ArrF64& pavg_arr,
    const ArrF64& beta_g_arr,
    double z_fg_n,
    double z_fg_c,
    int n_threads
) {
    const int64_t n = cand_arr.shape(0);
    const int64_t k_cand = cand_arr.shape(1);
    const int64_t dim = coords_arr.shape(1);
    const int64_t k_types = phitype_arr.shape(0);
    const int64_t n_genes = phitype_arr.shape(1);

    const double* coords = coords_arr.data();
    const int32_t* g = g_arr.data();
    const double* w = w_arr.data();
    const int32_t* prior = prior_arr.data();
    const double* lam = lam_arr.data();
    const int32_t* cand = cand_arr.data();
    const double* ds = ds_arr.data();
    const double* pprev = pprev_arr.data();
    const double* kdefg = kdefg_arr.data();
    const double* kdez = kdez_arr.data();
    const bool* active = active_arr.data();
    const double* mu = mu_arr.data();
    const double* prec = prec_arr.data();
    const double* logdet = logdet_arr.data();
    const int32_t* indptr = indptr_arr.data();
    const int32_t* indices = indices_arr.data();
    const double* data = data_arr.data();
    const double* cell_mn = cell_mn_arr.data();
    const double* cell_mc = cell_mc_arr.data();
    const double* cell_zn = cell_zn_arr.data();
    const double* cell_zc = cell_zc_arr.data();
    const double* qtype = qtype_arr.data();
    const double* phitype = phitype_arr.data();
    const double* mnuc_g = mnuc_g_arr.data();
    const double* mcyto_g = mcyto_g_arr.data();
    const double* pbg = pbg_arr.data();
    const double* pavg = pavg_arr.data();
    const double* beta_g = beta_g_arr.data();

    py::array_t<double> L0_arr(n);
    py::array_t<double> Lfg_arr({n, k_cand});
    double* L0 = L0_arr.mutable_data();
    double* Lfg = Lfg_arr.mutable_data();

    const double* surf_eta_vec = surf_eta_arr.data();
    const double* surf_off_vec = surf_off_arr.data();
    const double* surf_w_vec = surf_w_arr.data();
    const double* surf_tau_vec = surf_tau_arr.data();
    const double* lam_bg_vec = lam_bg_arr.data();
    const double* bf_gate_vec = bf_gate_arr.data();
    const double w_surf = kappa_prior;
    const int64_t dd = dim * dim;
    const int nt = clamp_threads(n_threads);
    (void)nt;

    {
        py::gil_scoped_release release;
        slices(nt, 0, n, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t i = row_begin; i < row_end; ++i) {
                const int32_t gi = g[i];
                const double wi = w[i];
                const int32_t pi = prior[i];
                const bool is_nuc = (pi > 0);
                const double log_pbg = std::log(std::max(pbg[gi], kEps));
                const double log_lam_hat = log_lam_med + r_dens * (std::log(std::max(lam[i], kEps)) - log_lam_med);
                const double base_fg = (log_lam_hat - std::log(std::max(lam_bg_vec[i], kEps))) + bf_gate_vec[i];

                const double kz = use_kde ? std::max(kdez[i], kEps) : 1.0;
                const double alp_kde = kde_smooth * kz;
                double kdefg_max = 0.0;
                if (use_kde) {
                    const int64_t cb0 = i * k_cand;
                    for (int64_t s0 = 0; s0 < k_cand; ++s0) {
                        const int32_t c0 = cand[cb0 + s0];
                        if (c0 > 0 && active[c0 - 1] && kdefg[cb0 + s0] > kdefg_max) {
                            kdefg_max = kdefg[cb0 + s0];
                        }
                    }
                }
                L0[i] = 0.0;

                const double xi0 = coords[i * dim + 0];
                const double xi1 = coords[i * dim + 1];
                const double xi2 = (dim == 3) ? coords[i * dim + 2] : 0.0;
                const double m_ng = mnuc_g[gi];
                const double m_cg = mcyto_g[gi];
                const double m_comp_g = is_nuc ? m_ng : m_cg;
                const double z_fg_comp = is_nuc ? z_fg_n : z_fg_c;
                const double log_pavg_c = use_gene
                    ? std::log(std::max((pavg[gi] * m_comp_g) / std::max(z_fg_comp, kEps), kEps))
                    : 0.0;
                const double bg_gi = use_gene ? beta_g[gi] : 0.0;

                const int64_t cb = i * k_cand;
                for (int64_t s = 0; s < k_cand; ++s) {
                    const int32_t c = cand[cb + s];
                    if (c <= 0) { Lfg[cb + s] = kNegHuge; continue; }
                    const int32_t ci = c - 1;
                    if (!active[ci]) { Lfg[cb + s] = kNegHuge; continue; }

                    const double* muc = &mu[static_cast<int64_t>(ci) * dim];
                    const double* prc = &prec[static_cast<int64_t>(ci) * dd];
                    const double dx0 = xi0 - muc[0];
                    const double dx1 = xi1 - muc[1];
                    double d2_mah;
                    if (dim == 2) {
                        d2_mah = dx0 * (prc[0] * dx0 + prc[1] * dx1)
                               + dx1 * (prc[2] * dx0 + prc[3] * dx1);
                    } else {
                        const double dx2 = xi2 - muc[2];
                        d2_mah = dx0 * (prc[0] * dx0 + prc[1] * dx1 + prc[2] * dx2)
                               + dx1 * (prc[3] * dx0 + prc[4] * dx1 + prc[5] * dx2)
                               + dx2 * (prc[6] * dx0 + prc[7] * dx1 + prc[8] * dx2);
                    }
                    const double term_mah = -0.5 * d2_mah - 0.25 * (logdet[ci] - logdet_ref);
                    double term_spatial = term_mah;
                    if (w_surf > 1e-6 && ds[cb + s] < 1e8) {
                        const double dsv = ds[cb + s];
                        double sp_pen = 0.0;
                        const double sp_tau = surf_tau_vec[ci];
                        if (sp_tau > 0.0) {
                            const double sp_x = (dsv - surf_w_vec[ci]) / std::max(sp_tau, 1e-4);
                            sp_pen = (sp_x > 0.0 ? (sp_x + std::log1p(std::exp(-sp_x))) : std::log1p(std::exp(sp_x)));
                        }
                        const double term_surf = (surf_off_vec[ci] - dsv * surf_eta_vec[ci]) - sp_pen;
                        term_spatial = w_surf * term_surf + (1.0 - w_surf) * term_mah;
                    }

                    const double term_kde = use_kde
                        ? std::log((kdefg[cb + s] + alp_kde) / (kdefg_max + alp_kde))
                        : 0.0;

                    double term_gene = 0.0;
                    if (use_gene) {
                        const double* qc = &qtype[static_cast<int64_t>(ci) * k_types];
                        double mu_cg = 0.0;
                        for (int64_t k = 0; k < k_types; ++k) {
                            mu_cg += qc[k] * phitype[k * n_genes + gi];
                        }
                        const double n_cg = csr_lookup(indptr, indices, data, ci, gi);
                        const double loo = wi * pprev[cb + s];
                        const double n_cg_loo = std::max(0.0, n_cg - loo);
                        const double n_tot_loo = std::max(0.0, cell_mn[ci] + cell_mc[ci] - loo);
                        const double theta_cg = (n_cg_loo + alpha_within * mu_cg) / std::max(n_tot_loo + alpha_within, kEps);
                        const double z_norm = is_nuc ? cell_zn[ci] : cell_zc[ci];
                        const double p_cg = (theta_cg * m_comp_g) / std::max(z_norm, kEps);
                        term_gene = wi * ((log_pavg_c - log_pbg) + bg_gi * (std::log(std::max(p_cg, kEps)) - log_pavg_c));
                    }

                    const double term_prior = (pi == c) ? b_prior_bonus : 0.0;
                    Lfg[cb + s] = base_fg + term_spatial + term_kde + term_gene + term_prior;
                }
            }
        });
    }
    return {L0_arr, Lfg_arr};
}

// 10. Exact log-domain unbalanced Sinkhorn row normalization + deterministic upper-KL column dual.
std::tuple<py::array_t<double>, py::array_t<double>, py::array_t<double>, int>
solve_unbalanced_sinkhorn(
    const ArrF64& L0_arr,
    const ArrF64& Lfg_arr,
    const ArrI32& cand_arr,
    const ArrF64& w_arr,
    const ArrF64& bcap_arr,
    const ArrBool& active_arr,
    double gamma,
    const ArrF64& vinit_arr,
    bool has_vinit,
    int max_iter,
    double tol,
    int n_threads
) {
    const int64_t n = cand_arr.shape(0);
    const int64_t k_cand = cand_arr.shape(1);
    const int64_t n_cells = bcap_arr.shape(0);
    const double* L0 = L0_arr.data();
    const double* Lfg = Lfg_arr.data();
    const int32_t* cand = cand_arr.data();
    const double* w = w_arr.data();
    const double* bcap = bcap_arr.data();
    const bool* active = active_arr.data();
    const int nt = clamp_threads(n_threads);
    (void)nt;

    py::array_t<double> P0_arr(n);
    py::array_t<double> Pfg_arr({n, k_cand});
    py::array_t<double> v_arr(n_cells);
    double* P0 = P0_arr.mutable_data();
    double* Pfg = Pfg_arr.mutable_data();
    double* v = v_arr.mutable_data();

    std::vector<double> log_b(static_cast<size_t>(n_cells));
    std::vector<double> mass(static_cast<size_t>(n_cells));
    if (has_vinit) {
        std::memcpy(v, vinit_arr.data(), static_cast<size_t>(n_cells) * sizeof(double));
    } else {
        std::fill(v, v + n_cells, 0.0);
    }
    for (int64_t ci = 0; ci < n_cells; ++ci) {
        if (!active[ci]) v[ci] = kNegHuge;
        log_b[static_cast<size_t>(ci)] = std::log(std::max(bcap[ci], 1.0));
    }

    auto row_update = [&]() {
        slices(nt, 0, n, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t i = row_begin; i < row_end; ++i) {
                const int64_t cb = i * k_cand;
                double mx = L0[i];
                for (int64_t s = 0; s < k_cand; ++s) {
                    const int32_t c = cand[cb + s];
                    if (c > 0) {
                        const double val = Lfg[cb + s] + v[c - 1];
                        if (val > mx) mx = val;
                    }
                }
                const double e0 = std::exp(L0[i] - mx);
                double ssum = e0;
                for (int64_t s = 0; s < k_cand; ++s) {
                    const int32_t c = cand[cb + s];
                    if (c > 0) {
                        const double val = Lfg[cb + s] + v[c - 1] - mx;
                        if (val > -60.0) {
                            const double e = std::exp(val);
                            Pfg[cb + s] = e;
                            ssum += e;
                        } else {
                            Pfg[cb + s] = 0.0;
                        }
                    } else {
                        Pfg[cb + s] = 0.0;
                    }
                }
                const double inv_s = 1.0 / std::max(ssum, 1e-300);
                P0[i] = e0 * inv_s;
                for (int64_t s = 0; s < k_cand; ++s) {
                    if (Pfg[cb + s] > 0.0) Pfg[cb + s] *= inv_s;
                }
            }
        });
    };

    int n_it = 0;
    {
        py::gil_scoped_release release;
        for (int it = 0; it < max_iter; ++it) {
            n_it = it + 1;
            row_update();
            if (gamma <= 1e-6 || n_cells == 0) break;
            std::fill(mass.begin(), mass.end(), 0.0);
            // Strictly sequential canonical-order reduction for exact 1t == Nt.
            for (int64_t i = 0; i < n; ++i) {
                const double wi = w[i];
                const int64_t cb = i * k_cand;
                for (int64_t s = 0; s < k_cand; ++s) {
                    const int32_t c = cand[cb + s];
                    if (c > 0) {
                        const double p = Pfg[cb + s];
                        if (p > 0.0) mass[static_cast<size_t>(c - 1)] += wi * p;
                    }
                }
            }
            double diff = 0.0;
            for (int64_t ci = 0; ci < n_cells; ++ci) {
                if (!active[ci]) { v[ci] = kNegHuge; continue; }
                const double lm = std::log(std::max(mass[static_cast<size_t>(ci)], 1e-30));
                double vn = gamma * (v[ci] + log_b[static_cast<size_t>(ci)] - lm);
                if (vn > 0.0) vn = 0.0;
                const double dv = std::abs(vn - v[ci]);
                if (dv > diff) diff = dv;
                v[ci] = vn;
            }
            if (diff < tol) {
                row_update();
                break;
            }
        }
    }
    return {P0_arr, Pfg_arr, v_arr, n_it};
}

// 11. Deterministic sequential column mass reduction.
py::array_t<double> sinkhorn_col_mass(
    const ArrI32& cand_arr,
    const ArrF64& pfg_arr,
    const ArrF64& w_arr,
    int64_t n_cells
) {
    const int64_t n = cand_arr.shape(0);
    const int64_t k_cand = cand_arr.shape(1);
    const int32_t* cand = cand_arr.data();
    const double* pfg = pfg_arr.data();
    const double* w = w_arr.data();
    py::array_t<double> mass_arr(n_cells);
    double* mass = mass_arr.mutable_data();
    std::fill(mass, mass + n_cells, 0.0);
    {
        py::gil_scoped_release release;
        for (int64_t i = 0; i < n; ++i) {
            const double wi = w[i];
            const int64_t cb = i * k_cand;
            for (int64_t s = 0; s < k_cand; ++s) {
                const int32_t c = cand[cb + s];
                if (c > 0 && pfg[cb + s] > 0.0) {
                    mass[c - 1] += wi * pfg[cb + s];
                }
            }
        }
    }
    return mass_arr;
}

// 12. Deterministic weighted moments and inverse-Wishart anisotropic Gaussians.
std::tuple<py::array_t<double>, py::array_t<double>, py::array_t<double>, py::array_t<double>, py::array_t<double>>
accumulate_moments_and_gaussians(
    const ArrF64& coords_arr,
    const ArrF64& w_arr,
    const ArrI32& prior_arr,
    const ArrI32& cand_arr,
    const ArrF64& pfg_arr,
    const ArrF64& mu_init_arr,
    double sigma_iso,
    double kappa_prior,
    ArrBoolMut& active_arr,
    bool do_prune,
    int64_t n_pr,
    double min_cell_mass,
    double min_mass_pr,
    int n_threads
) {
    const int64_t n = cand_arr.shape(0);
    const int64_t k_cand = cand_arr.shape(1);
    const int64_t dim = coords_arr.shape(1);
    const int64_t n_cells = mu_init_arr.shape(0);
    const double* coords = coords_arr.data();
    const double* w = w_arr.data();
    const int32_t* prior = prior_arr.data();
    const int32_t* cand = cand_arr.data();
    const double* pfg = pfg_arr.data();
    const double* mu_init = mu_init_arr.data();
    bool* active = active_arr.mutable_data();
    const int nt = clamp_threads(n_threads);
    (void)nt;

    py::array_t<double> mn_arr(n_cells);
    py::array_t<double> mc_arr(n_cells);
    py::array_t<double> mu_arr({n_cells, dim});
    py::array_t<double> prec_arr({n_cells, dim, dim});
    py::array_t<double> logdet_arr(n_cells);
    double* mn = mn_arr.mutable_data();
    double* mc = mc_arr.mutable_data();
    double* mu = mu_arr.mutable_data();
    double* prec = prec_arr.mutable_data();
    double* logdet = logdet_arr.mutable_data();
    std::fill(mn, mn + n_cells, 0.0);
    std::fill(mc, mc + n_cells, 0.0);

    std::vector<double> sx(static_cast<size_t>(n_cells * dim), 0.0);
    std::vector<double> sxx(static_cast<size_t>(n_cells * dim * dim), 0.0);
    const int64_t dd = dim * dim;

    const double nu0 = static_cast<double>(dim + 4);
    const double var0 = std::max(sigma_iso * sigma_iso, 1e-4);
    const double w_init = nu0 * kappa_prior;
    const double ev_lo = 0.04 * var0;
    const double ev_hi = 16.0 * var0;

    {
        py::gil_scoped_release release;
        // Canonical sequential reduction shifted around mu_init[ci] to avoid catastrophic cancellation.
        for (int64_t i = 0; i < n; ++i) {
            const double wi = w[i];
            const bool is_nuc = (prior[i] > 0);
            const double x0 = coords[i * dim + 0];
            const double x1 = coords[i * dim + 1];
            const double x2 = (dim == 3) ? coords[i * dim + 2] : 0.0;
            const int64_t cb = i * k_cand;
            for (int64_t s = 0; s < k_cand; ++s) {
                const int32_t c = cand[cb + s];
                if (c <= 0) continue;
                const double p = pfg[cb + s];
                if (p <= 1e-8) continue;
                const double wp = wi * p;
                const int64_t ci = c - 1;
                if (is_nuc) mn[ci] += wp; else mc[ci] += wp;
                const double* mi = &mu_init[ci * dim];
                const double dx0 = x0 - mi[0];
                const double dx1 = x1 - mi[1];
                double* sxi = &sx[static_cast<size_t>(ci * dim)];
                double* sxxi = &sxx[static_cast<size_t>(ci * dd)];
                sxi[0] += wp * dx0;
                sxi[1] += wp * dx1;
                sxxi[0] += wp * dx0 * dx0;
                sxxi[1] += wp * dx0 * dx1;
                sxxi[dim + 1] += wp * dx1 * dx1;
                if (dim == 3) {
                    const double dx2 = x2 - mi[2];
                    sxi[2] += wp * dx2;
                    sxxi[2] += wp * dx0 * dx2;
                    sxxi[5] += wp * dx1 * dx2;
                    sxxi[8] += wp * dx2 * dx2;
                }
            }
        }

        slices(nt, 0, n_cells, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t ci = row_begin; ci < row_end; ++ci) {
                const double mass = mn[ci] + mc[ci];
                if (do_prune) {
                    const double floor_m = (ci < n_pr) ? min_mass_pr : min_cell_mass;
                    if (mass < floor_m) active[ci] = false;
                }
                const double* mi = &mu_init[ci * dim];
                double* mo = &mu[ci * dim];
                double* po = &prec[ci * dd];
                if (!active[ci] || mass <= 1e-6) {
                    for (int64_t d = 0; d < dim; ++d) mo[d] = mi[d];
                    for (int64_t t = 0; t < dd; ++t) po[t] = 0.0;
                    for (int64_t d = 0; d < dim; ++d) po[d * dim + d] = 1.0 / var0;
                    logdet[ci] = static_cast<double>(dim) * std::log(var0);
                    continue;
                }
                const double* sxi = &sx[static_cast<size_t>(ci * dim)];
                const double* sxxi = &sxx[static_cast<size_t>(ci * dd)];
                for (int64_t d = 0; d < dim; ++d) {
                    mo[d] = mi[d] + sxi[d] / (mass + w_init);
                }
                const double inv_m = 1.0 / mass;
                const double inv_tot = 1.0 / (mass + nu0);
                if (dim == 2) {
                    const double mx0 = sxi[0] * inv_m;
                    const double mx1 = sxi[1] * inv_m;
                    const double a = (sxxi[0] - mass * mx0 * mx0 + nu0 * var0) * inv_tot;
                    const double b = (sxxi[1] - mass * mx0 * mx1) * inv_tot;
                    const double d = (sxxi[3] - mass * mx1 * mx1 + nu0 * var0) * inv_tot;
                    const double tr = 0.5 * (a + d);
                    const double diff = 0.5 * (a - d);
                    const double rad = std::hypot(diff, b);
                    double l1 = std::clamp(tr - rad, ev_lo, ev_hi);
                    double l2 = std::clamp(tr + rad, ev_lo, ev_hi);
                    double c, s;
                    if (rad <= 1e-15 * (tr + 1e-30)) {
                        c = 1.0; s = 0.0;
                    } else if (diff >= 0.0) {
                        const double vx = diff + rad;
                        const double vy = b;
                        const double inv_n = 1.0 / std::hypot(vx, vy);
                        c = vx * inv_n; s = vy * inv_n;
                        // (c, s) corresponds to l2; (-s, c) to l1
                        std::swap(l1, l2);
                    } else {
                        const double vx = -b;
                        const double vy = diff - rad;
                        const double inv_n = 1.0 / std::hypot(vx, vy);
                        c = vx * inv_n; s = vy * inv_n;
                        // (c, s) corresponds to l2; (-s, c) to l1
                        std::swap(l1, l2);
                    }
                    const double il1 = 1.0 / l1;
                    const double il2 = 1.0 / l2;
                    po[0] = il1 * c * c + il2 * s * s;
                    po[1] = (il1 - il2) * c * s;
                    po[2] = po[1];
                    po[3] = il1 * s * s + il2 * c * c;
                    logdet[ci] = std::log(l1) + std::log(l2);
                } else {
                    const double mx0 = sxi[0] * inv_m;
                    const double mx1 = sxi[1] * inv_m;
                    const double mx2 = sxi[2] * inv_m;
                    double C[3][3];
                    C[0][0] = (sxxi[0] - mass * mx0 * mx0 + nu0 * var0) * inv_tot;
                    C[0][1] = (sxxi[1] - mass * mx0 * mx1) * inv_tot;
                    C[0][2] = (sxxi[2] - mass * mx0 * mx2) * inv_tot;
                    C[1][0] = C[0][1];
                    C[1][1] = (sxxi[4] - mass * mx1 * mx1 + nu0 * var0) * inv_tot;
                    C[1][2] = (sxxi[5] - mass * mx1 * mx2) * inv_tot;
                    C[2][0] = C[0][2];
                    C[2][1] = C[1][2];
                    C[2][2] = (sxxi[8] - mass * mx2 * mx2 + nu0 * var0) * inv_tot;
                    double ev[3], V[3][3];
                    sym_eigh_3x3(C, ev, V);
                    for (int k = 0; k < 3; ++k) ev[k] = std::clamp(ev[k], ev_lo, ev_hi);
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            po[r * 3 + c] = V[r][0] * V[c][0] / ev[0]
                                          + V[r][1] * V[c][1] / ev[1]
                                          + V[r][2] * V[c][2] / ev[2];
                        }
                    }
                    logdet[ci] = std::log(ev[0]) + std::log(ev[1]) + std::log(ev[2]);
                }
            }
        });
    }
    return {mn_arr, mc_arr, mu_arr, prec_arr, logdet_arr};
}

// 13. Deterministic gene-pool accumulation.
std::tuple<py::array_t<double>, py::array_t<double>, py::array_t<double>, double>
accumulate_gene_pools(
    const ArrI32& g_arr,
    const ArrF64& w_arr,
    const ArrI32& prior_arr,
    const ArrF64& p0_arr,
    const ArrF64& area_capped_arr,
    int64_t n_genes
) {
    const int64_t n = g_arr.shape(0);
    const int32_t* g = g_arr.data();
    const double* w = w_arr.data();
    const int32_t* prior = prior_arr.data();
    const double* p0 = p0_arr.data();
    const double* ac = area_capped_arr.data();
    py::array_t<double> gn_arr(n_genes), gc_arr(n_genes), gb_arr(n_genes);
    double* gn = gn_arr.mutable_data();
    double* gc = gc_arr.mutable_data();
    double* gb = gb_arr.mutable_data();
    std::fill(gn, gn + n_genes, 0.0);
    std::fill(gc, gc + n_genes, 0.0);
    std::fill(gb, gb + n_genes, 0.0);
    double area_bg = 0.0;
    {
        py::gil_scoped_release release;
        for (int64_t i = 0; i < n; ++i) {
            const int32_t gi = g[i];
            const double wi = w[i];
            const double p = p0[i];
            const double pfg = 1.0 - p;
            gb[gi] += wi * p;
            if (prior[i] > 0) gn[gi] += wi * pfg; else gc[gi] += wi * pfg;
            area_bg += p * ac[i];
        }
    }
    return {gn_arr, gc_arr, gb_arr, area_bg};
}

// 14. Deterministic sorted-indices CSR build via canonical row bucket + per-row sort/reduce.
std::tuple<py::array_t<int32_t>, py::array_t<int32_t>, py::array_t<double>>
build_cell_gene_csr(
    const ArrI32& cand_arr,
    const ArrF64& pfg_arr,
    const ArrI32& g_arr,
    const ArrF64& w_arr,
    int64_t n_cells,
    int n_threads
) {
    const int64_t n = cand_arr.shape(0);
    const int64_t k_cand = cand_arr.shape(1);
    const int32_t* cand = cand_arr.data();
    const double* pfg = pfg_arr.data();
    const int32_t* g = g_arr.data();
    const double* w = w_arr.data();
    const int nt = clamp_threads(n_threads);
    (void)nt;

    std::vector<int64_t> counts(static_cast<size_t>(n_cells), 0);
    std::vector<int64_t> offsets(static_cast<size_t>(n_cells + 1), 0);
    std::vector<int32_t> tmp_col;
    std::vector<double> tmp_val;
    std::vector<int32_t> out_counts(static_cast<size_t>(n_cells), 0);

    {
        py::gil_scoped_release release;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t cb = i * k_cand;
            for (int64_t s = 0; s < k_cand; ++s) {
                const int32_t c = cand[cb + s];
                if (c > 0 && pfg[cb + s] > 1e-4) ++counts[static_cast<size_t>(c - 1)];
            }
        }
        for (int64_t ci = 0; ci < n_cells; ++ci) {
            offsets[static_cast<size_t>(ci + 1)] = offsets[static_cast<size_t>(ci)] + counts[static_cast<size_t>(ci)];
        }
        const int64_t nnz_raw = offsets[static_cast<size_t>(n_cells)];
        tmp_col.resize(static_cast<size_t>(nnz_raw));
        tmp_val.resize(static_cast<size_t>(nnz_raw));
        std::vector<int64_t> cursor = offsets;
        // Fill in canonical molecule order so stable_sort preserves exact summation order.
        for (int64_t i = 0; i < n; ++i) {
            const int32_t gi = g[i];
            const double wi = w[i];
            const int64_t cb = i * k_cand;
            for (int64_t s = 0; s < k_cand; ++s) {
                const int32_t c = cand[cb + s];
                if (c > 0 && pfg[cb + s] > 1e-4) {
                    const int64_t pos = cursor[static_cast<size_t>(c - 1)]++;
                    tmp_col[static_cast<size_t>(pos)] = gi;
                    tmp_val[static_cast<size_t>(pos)] = wi * pfg[cb + s];
                }
            }
        }
        slices(nt, 0, n_cells, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t ci = row_begin; ci < row_end; ++ci) {
                const int64_t s0 = offsets[static_cast<size_t>(ci)];
                const int64_t s1 = offsets[static_cast<size_t>(ci + 1)];
                const int64_t len = s1 - s0;
                if (len == 0) continue;
                if (len == 1) { out_counts[static_cast<size_t>(ci)] = 1; continue; }
                std::vector<int64_t> ord(static_cast<size_t>(len));
                for (int64_t t = 0; t < len; ++t) ord[static_cast<size_t>(t)] = s0 + t;
                std::stable_sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) {
                    return tmp_col[static_cast<size_t>(a)] < tmp_col[static_cast<size_t>(b)];
                });
                std::vector<int32_t> sc(static_cast<size_t>(len));
                std::vector<double> sv(static_cast<size_t>(len));
                for (int64_t t = 0; t < len; ++t) {
                    sc[static_cast<size_t>(t)] = tmp_col[static_cast<size_t>(ord[static_cast<size_t>(t)])];
                    sv[static_cast<size_t>(t)] = tmp_val[static_cast<size_t>(ord[static_cast<size_t>(t)])];
                }
                int32_t wpos = 0;
                tmp_col[static_cast<size_t>(s0)] = sc[0];
                tmp_val[static_cast<size_t>(s0)] = sv[0];
                for (int64_t t = 1; t < len; ++t) {
                    if (sc[static_cast<size_t>(t)] == tmp_col[static_cast<size_t>(s0 + wpos)]) {
                        tmp_val[static_cast<size_t>(s0 + wpos)] += sv[static_cast<size_t>(t)];
                    } else {
                        ++wpos;
                        tmp_col[static_cast<size_t>(s0 + wpos)] = sc[static_cast<size_t>(t)];
                        tmp_val[static_cast<size_t>(s0 + wpos)] = sv[static_cast<size_t>(t)];
                    }
                }
                out_counts[static_cast<size_t>(ci)] = wpos + 1;
            }
        });
    }

    py::array_t<int32_t> indptr_arr(n_cells + 1);
    int32_t* indptr = indptr_arr.mutable_data();
    indptr[0] = 0;
    for (int64_t ci = 0; ci < n_cells; ++ci) {
        indptr[ci + 1] = indptr[ci] + out_counts[static_cast<size_t>(ci)];
    }
    const int64_t nnz = indptr[n_cells];
    py::array_t<int32_t> indices_arr(nnz);
    py::array_t<double> data_arr(nnz);
    int32_t* indices = indices_arr.mutable_data();
    double* data = data_arr.mutable_data();

    {
        py::gil_scoped_release release;
        slices(nt, 0, n_cells, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t ci = row_begin; ci < row_end; ++ci) {
                const int32_t cnt = out_counts[static_cast<size_t>(ci)];
                if (cnt == 0) continue;
                const int64_t src_off = offsets[static_cast<size_t>(ci)];
                const int32_t dst_off = indptr[ci];
                std::memcpy(indices + dst_off, tmp_col.data() + src_off, static_cast<size_t>(cnt) * sizeof(int32_t));
                std::memcpy(data + dst_off, tmp_val.data() + src_off, static_cast<size_t>(cnt) * sizeof(double));
            }
        });
    }
    return {indptr_arr, indices_arr, data_arr};
}

// 15. Weighted surface distance sums (deterministic sequential).
std::pair<double, double> weighted_surface_sums(
    const ArrI32& prior_arr,
    const ArrF64& w_arr,
    const ArrF64& pfg_arr,
    const ArrF64& ds_arr,
    const ArrBool& hs_arr
) {
    const int64_t n = pfg_arr.shape(0);
    const int64_t k_cand = pfg_arr.shape(1);
    const int32_t* prior = prior_arr.data();
    const double* w = w_arr.data();
    const double* pfg = pfg_arr.data();
    const double* ds = ds_arr.data();
    const bool* hs = hs_arr.data();
    double ws_sum = 0.0, d2_sum = 0.0;
    {
        py::gil_scoped_release release;
        for (int64_t i = 0; i < n; ++i) {
            if (prior[i] > 0) continue;
            const double wi = w[i];
            const int64_t cb = i * k_cand;
            for (int64_t s = 0; s < k_cand; ++s) {
                if (!hs[cb + s]) continue;
                const double p = pfg[cb + s];
                if (p <= 0.0) continue;
                const double wp = wi * p;
                const double d = ds[cb + s];
                ws_sum += wp;
                d2_sum += wp * d;
            }
        }
    }
    return {ws_sum, d2_sum};
}

// 16. Remap merged cell IDs in candidate slots and sum duplicate probabilities.
void remap_merged_candidates(
    ArrI32Mut& cand_arr,
    ArrF64Mut& pfg_arr,
    ArrF64Mut& ds_arr,
    ArrBoolMut& hs_arr,
    const ArrI64& parent_arr,
    int n_threads
) {
    const int64_t n = cand_arr.shape(0);
    const int64_t k_cand = cand_arr.shape(1);
    int32_t* cand = cand_arr.mutable_data();
    double* pfg = pfg_arr.mutable_data();
    double* ds = ds_arr.mutable_data();
    bool* hs = hs_arr.mutable_data();
    const int64_t* parent = parent_arr.data();
    const int nt = clamp_threads(n_threads);
    (void)nt;

    {
        py::gil_scoped_release release;
        slices(nt, 0, n, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t i = row_begin; i < row_end; ++i) {
                const int64_t cb = i * k_cand;
                for (int64_t s = 0; s < k_cand; ++s) {
                    const int32_t c = cand[cb + s];
                    if (c <= 0) continue;
                    const int32_t rc = static_cast<int32_t>(parent[c - 1] + 1);
                    if (rc == c) continue;
                    int64_t found = -1;
                    for (int64_t t = 0; t < k_cand; ++t) {
                        if (cand[cb + t] == rc) { found = t; break; }
                    }
                    if (found >= 0) {
                        pfg[cb + found] += pfg[cb + s];
                        if (hs[cb + s] && ((!hs[cb + found]) || ds[cb + s] < ds[cb + found])) {
                            ds[cb + found] = ds[cb + s];
                            hs[cb + found] = true;
                        }
                        cand[cb + s] = 0;
                        pfg[cb + s] = 0.0;
                        ds[cb + s] = kHuge;
                        hs[cb + s] = false;
                    } else {
                        cand[cb + s] = rc;
                    }
                }
            }
        });
    }
}

// 17. Deterministic argmax assignment.
std::pair<py::array_t<int64_t>, py::array_t<double>> argmax_assign(
    const ArrI32& cand_arr,
    const ArrF64& p0_arr,
    const ArrF64& pfg_arr,
    int n_threads
) {
    const int64_t n = cand_arr.shape(0);
    const int64_t k_cand = cand_arr.shape(1);
    const int32_t* cand = cand_arr.data();
    const double* p0 = p0_arr.data();
    const double* pfg = pfg_arr.data();
    const int nt = clamp_threads(n_threads);
    (void)nt;

    py::array_t<int64_t> cid_arr(n);
    py::array_t<double> post_arr(n);
    int64_t* cid = cid_arr.mutable_data();
    double* post = post_arr.mutable_data();

    {
        py::gil_scoped_release release;
        slices(nt, 0, n, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t i = row_begin; i < row_end; ++i) {
                const int64_t cb = i * k_cand;
                double bp = p0[i];
                int64_t bc = 0;
                for (int64_t s = 0; s < k_cand; ++s) {
                    const int32_t c = cand[cb + s];
                    if (c > 0) {
                        const double p = pfg[cb + s];
                        if (p > bp || (p == bp && static_cast<int64_t>(c) < bc)) {
                            bp = p;
                            bc = static_cast<int64_t>(c);
                        }
                    }
                }
                cid[i] = bc;
                post[i] = bp;
            }
        });
    }
    return {cid_arr, post_arr};
}

// 18. Deterministic sequential sum of a 1D float64 array.
double deterministic_sum_1d(const ArrF64& arr) {
    const int64_t n = arr.shape(0);
    const double* p = arr.data();
    double s = 0.0;
    {
        py::gil_scoped_release release;
        for (int64_t i = 0; i < n; ++i) s += p[i];
    }
    return s;
}


// ---------------------------------------------------------------------------
// 2D clipped convex-hull nuclear surface distance
// ---------------------------------------------------------------------------
static inline double cross2d(double ox, double oy, double ax, double ay, double bx, double by) {
    return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox);
}

static inline double pt_seg_dist2(double px, double py, double ax, double ay, double bx, double by) {
    const double dx = bx - ax;
    const double dy = by - ay;
    const double d2 = dx * dx + dy * dy;
    if (d2 <= 0.0) {
        const double ex = px - ax, ey = py - ay;
        return ex * ex + ey * ey;
    }
    double t = ((px - ax) * dx + (py - ay) * dy) / d2;
    if (t < 0.0) t = 0.0;
    else if (t > 1.0) t = 1.0;
    const double ex = px - (ax + t * dx);
    const double ey = py - (ay + t * dy);
    return ex * ex + ey * ey;
}

using HullI64Mut = py::array_t<int64_t>;
using HullF64Mut = py::array_t<double>;
using HullBoolMut = py::array_t<bool>;
std::tuple<HullI64Mut, HullF64Mut, HullF64Mut, HullF64Mut, HullF64Mut, HullF64Mut, HullBoolMut>
build_convex_hulls_2d(
    const ArrF64& anc_x_arr,
    const ArrF64& anc_y_arr,
    const ArrI64& nuc_indptr_arr,
    int64_t n_pr,
    int n_threads
) {
    const double* ax = anc_x_arr.data();
    const double* ay = anc_y_arr.data();
    const int64_t* ip = nuc_indptr_arr.data();

    std::vector<std::vector<std::pair<double, double>>> hulls(static_cast<size_t>(std::max<int64_t>(n_pr, 0)));
    ArrF64Mut hcx_arr(std::max<int64_t>(n_pr, 0));
    ArrF64Mut hcy_arr(std::max<int64_t>(n_pr, 0));
    ArrF64Mut hrad_arr(std::max<int64_t>(n_pr, 0));
    HullBoolMut hval_arr(std::max<int64_t>(n_pr, 0));
    double* hcx = hcx_arr.mutable_data();
    double* hcy = hcy_arr.mutable_data();
    double* hrad = hrad_arr.mutable_data();
    bool* hval = hval_arr.mutable_data();

    [[maybe_unused]] const int nt = std::max(1, n_threads);
    slices(n_pr >= 128 ? nt : 1, 0, n_pr, [&](int64_t row_begin, int64_t row_end) {
        std::vector<std::pair<double, double>> pts;
        std::vector<std::pair<double, double>> lo, hi;
        for (int64_t c = row_begin; c < row_end; ++c) {
            const int64_t s = ip[c], e = ip[c + 1];
            const int64_t m = e - s;
            if (m <= 0) {
                hcx[c] = 0.0; hcy[c] = 0.0; hrad[c] = 0.0; hval[c] = false;
                continue;
            }
            pts.resize(static_cast<size_t>(m));
            double x0 = ax[s], x1 = ax[s], y0 = ay[s], y1 = ay[s];
            for (int64_t i = 0; i < m; ++i) {
                const double vx = ax[s + i], vy = ay[s + i];
                pts[static_cast<size_t>(i)] = {vx, vy};
                if (vx < x0) x0 = vx;
                if (vx > x1) x1 = vx;
                if (vy < y0) y0 = vy;
                if (vy > y1) y1 = vy;
            }
            const double cx = 0.5 * (x0 + x1);
            const double cy = 0.5 * (y0 + y1);
            hcx[c] = cx; hcy[c] = cy;
            const double span = std::max(x1 - x0, y1 - y0);
            if (span <= 0.0) {
                hrad[c] = 0.0; hval[c] = false;
                continue;
            }
            // Shift to local center for numerical stability at huge offsets
            for (auto& p : pts) { p.first -= cx; p.second -= cy; }
            std::sort(pts.begin(), pts.end());
            // Deduplicate exact coordinates
            size_t u = 1;
            for (size_t i = 1; i < pts.size(); ++i) {
                if (pts[i].first != pts[u - 1].first || pts[i].second != pts[u - 1].second) {
                    pts[u++] = pts[i];
                }
            }
            pts.resize(u);
            if (u <= 1) {
                hrad[c] = 0.0; hval[c] = false;
                continue;
            }
            lo.clear(); hi.clear();
            const double tol = 1e-12 * span * span;
            for (size_t i = 0; i < u; ++i) {
                while (lo.size() >= 2 && cross2d(lo[lo.size()-2].first, lo[lo.size()-2].second,
                                                 lo.back().first, lo.back().second,
                                                 pts[i].first, pts[i].second) <= tol) {
                    lo.pop_back();
                }
                lo.push_back(pts[i]);
            }
            for (size_t i = u; i-- > 0;) {
                while (hi.size() >= 2 && cross2d(hi[hi.size()-2].first, hi[hi.size()-2].second,
                                                 hi.back().first, hi.back().second,
                                                 pts[i].first, pts[i].second) <= tol) {
                    hi.pop_back();
                }
                hi.push_back(pts[i]);
            }
            if (lo.size() > 0) lo.pop_back();
            if (hi.size() > 0) hi.pop_back();
            lo.insert(lo.end(), hi.begin(), hi.end());
            if (lo.size() < 2) {
                // Collinear: keep extreme endpoints (pts.front(), pts.back())
                lo.clear();
                lo.push_back(pts.front());
                lo.push_back(pts.back());
            }
            double rmax2 = 0.0;
            for (auto& p : lo) {
                const double r2 = p.first * p.first + p.second * p.second;
                if (r2 > rmax2) rmax2 = r2;
                p.first += cx; p.second += cy;
            }
            hrad[c] = std::sqrt(rmax2);
            hval[c] = (lo.size() >= 2 && rmax2 > 0.0);
            hulls[static_cast<size_t>(c)].swap(lo);
        }
    });

    HullI64Mut hip_arr(n_pr + 1);
    int64_t* hip = hip_arr.mutable_data();
    int64_t tot = 0;
    for (int64_t c = 0; c < n_pr; ++c) {
        hip[c] = tot;
        tot += static_cast<int64_t>(hulls[static_cast<size_t>(c)].size());
    }
    hip[n_pr] = tot;
    ArrF64Mut hx_arr(tot);
    ArrF64Mut hy_arr(tot);
    double* hx = hx_arr.mutable_data();
    double* hy = hy_arr.mutable_data();
    for (int64_t c = 0; c < n_pr; ++c) {
        const auto& hv = hulls[static_cast<size_t>(c)];
        int64_t p0 = hip[c];
        for (size_t i = 0; i < hv.size(); ++i) {
            hx[p0 + static_cast<int64_t>(i)] = hv[i].first;
            hy[p0 + static_cast<int64_t>(i)] = hv[i].second;
        }
    }
    (void)nt;
    return {hip_arr, hx_arr, hy_arr, hcx_arr, hcy_arr, hrad_arr, hval_arr};
}

HullBoolMut validate_convex_hulls_2d(
    const ArrI64& hull_indptr_arr,
    const ArrF64& hull_x_arr,
    const ArrF64& hull_y_arr,
    const ArrF64& hull_r_arr,
    const ArrBool& hull_valid_arr,
    const ArrF64& anc_x_arr,
    const ArrF64& anc_y_arr,
    const ArrI64& nuc_indptr_arr,
    const ArrI64& nbr_indptr_arr,
    const ArrI32& nbr_idx_arr,
    int64_t n_pr,
    int n_threads
) {
    const int64_t* hip = hull_indptr_arr.data();
    const double* hx = hull_x_arr.data();
    const double* hy = hull_y_arr.data();
    const double* hrad = hull_r_arr.data();
    const bool* hval_in = hull_valid_arr.data();
    const double* ax = anc_x_arr.data();
    const double* ay = anc_y_arr.data();
    const int64_t* nip = nuc_indptr_arr.data();
    const int64_t* nbip = nbr_indptr_arr.data();
    const int32_t* nbix = nbr_idx_arr.data();

    HullBoolMut out_arr(std::max<int64_t>(n_pr, 0));
    bool* out = out_arr.mutable_data();
    for (int64_t c = 0; c < n_pr; ++c) out[c] = hval_in[c];

    [[maybe_unused]] const int nt = std::max(1, n_threads);
    slices(n_pr >= 128 ? nt : 1, 0, n_pr, [&](int64_t row_begin, int64_t row_end) {
        for (int64_t c = row_begin; c < row_end; ++c) {
            if (!out[c]) continue;
            const int64_t hs = hip[c], he = hip[c + 1], hn = he - hs;
            if (hn < 2) { out[c] = false; continue; }
            double xmin = hx[hs], xmax = hx[hs], ymin = hy[hs], ymax = hy[hs];
            for (int64_t k = hs + 1; k < he; ++k) {
                if (hx[k] < xmin) xmin = hx[k];
                if (hx[k] > xmax) xmax = hx[k];
                if (hy[k] < ymin) ymin = hy[k];
                if (hy[k] > ymax) ymax = hy[k];
            }
            const double tol = 1e-12 * std::max(hrad[c] * hrad[c], 1e-18);
            const int64_t ns = nbip[c], ne = nbip[c + 1];
            bool ok = true;
            for (int64_t ni = ns; ni < ne && ok; ++ni) {
                const int32_t c2 = nbix[ni];
                if (c2 == c) continue;
                const int64_t as = nip[c2], ae = nip[c2 + 1];
                for (int64_t j = as; j < ae; ++j) {
                    const double px = ax[j], py = ay[j];
                    if (px < xmin - 1e-9 || px > xmax + 1e-9 || py < ymin - 1e-9 || py > ymax + 1e-9) continue;
                    if (hn == 2) {
                        if (pt_seg_dist2(px, py, hx[hs], hy[hs], hx[hs+1], hy[hs+1]) <= tol) {
                            ok = false; break;
                        }
                    } else {
                        bool inside = true;
                        for (int64_t k = 0; k < hn; ++k) {
                            const int64_t k2 = (k + 1 == hn) ? 0 : (k + 1);
                            if (cross2d(hx[hs+k], hy[hs+k], hx[hs+k2], hy[hs+k2], px, py) < -tol) {
                                inside = false; break;
                            }
                        }
                        if (inside) { ok = false; break; }
                    }
                }
            }
            out[c] = ok;
        }
    });
    (void)nt;
    return out_arr;
}

void compute_hull_d_surf(
    const ArrF64& pts2_arr,
    const ArrI32& cand_arr,
    ArrF64Mut& ds_arr,
    const ArrBool& hs_arr,
    bool has_z,
    const ArrF64& dz_arr,
    const ArrI64& hull_indptr_arr,
    const ArrF64& hull_x_arr,
    const ArrF64& hull_y_arr,
    const ArrBool& hull_valid_arr,
    int64_t n_pr,
    int n_threads
) {
    const int64_t n = cand_arr.shape(0);
    const int64_t k_cand = cand_arr.shape(1);
    const double* pts = pts2_arr.data();
    const int32_t* cand = cand_arr.data();
    double* ds = ds_arr.mutable_data();
    const bool* hs = hs_arr.data();
    const double* dz = has_z ? dz_arr.data() : nullptr;
    const int64_t* hip = hull_indptr_arr.data();
    const double* hx = hull_x_arr.data();
    const double* hy = hull_y_arr.data();
    const bool* hval = hull_valid_arr.data();

    [[maybe_unused]] const int nt = std::max(1, n_threads);
    slices(n >= 4096 ? nt : 1, 0, n, [&](int64_t row_begin, int64_t row_end) {
        for (int64_t i = row_begin; i < row_end; ++i) {
            const double px = pts[i * 2 + 0];
            const double py = pts[i * 2 + 1];
            const int64_t base = i * k_cand;
            for (int64_t s = 0; s < k_cand; ++s) {
                if (!hs[base + s]) continue;
                const int32_t c = cand[base + s];
                if (c <= 0 || c > n_pr) continue;
                const int32_t ci = c - 1;
                if (!hval[ci]) continue;
                const int64_t st = hip[ci], en = hip[ci + 1], hn = en - st;
                if (hn < 2) continue;
                double d_xy = 0.0;
                bool inside = (hn >= 3);
                double min_d2 = std::numeric_limits<double>::infinity();
                for (int64_t k = 0; k < hn; ++k) {
                    const int64_t k2 = (k + 1 == hn) ? 0 : (k + 1);
                    const double x1 = hx[st + k], y1 = hy[st + k];
                    const double x2 = hx[st + k2], y2 = hy[st + k2];
                    if (inside && cross2d(x1, y1, x2, y2, px, py) < 0.0) {
                        inside = false;
                    }
                    const double e2 = pt_seg_dist2(px, py, x1, y1, x2, y2);
                    if (e2 < min_d2) min_d2 = e2;
                }
                d_xy = inside ? 0.0 : std::sqrt(std::max(min_d2, 0.0));
                if (has_z && dz != nullptr) {
                    const double dzi = dz[base + s];
                    ds[base + s] = (dzi > 0.0) ? std::hypot(d_xy, dzi) : d_xy;
                } else {
                    ds[base + s] = d_xy;
                }
            }
        }
    });
    (void)nt;
}



// Deterministic 6x6 symmetric positive-definite Cholesky solve (A * x = b).
// Returns false if pivot is non-positive.
inline bool solve_spd_6x6(const double A[6][6], const double b[6], double x[6]) {
    double L[6][6];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) L[i][j] = 0.0;
    }
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (s <= 1e-30) return false;
                L[i][j] = std::sqrt(s);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    double y[6];
    for (int i = 0; i < 6; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }
    for (int i = 5; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < 6; ++k) s -= L[k][i] * x[k];
        x[i] = s / L[i][i];
    }
    return true;
}

// 19. Local inhomogeneous-Poisson null statistics on candidate density maxima.
// Computes, for each maximum m using its k2-NN ball (effective unthinned size k_eff = k2 * thin_scale):
//   - z_sp_eff[m]: isotropy-weighted quadratic-detrended log Fano-ratio z-score ln(F_big / F_small),
//     where F_k = Var(resid(2 ln r_k)) / psi_1(k). Uses the SO(2)-isometric quadratic basis
//     [1, ux, uy, ux^2, sqrt(2)*ux*uy, uy^2] so smooth linear/curved density trends and sub-cell
//     compound-Poisson optical re-detection clusters (for which F_big <= F_small) both stay <= 0,
//     while genuine multi-transcript cellular clustering (F_big > F_small) scores strongly positive.
//   - z_iso_gn[m]: second-smallest PCA-aligned angular-quadrant unbiased two-sample MMD^2 z-score
//     (core vs ring), summing strictly over beyond-overlap pairs (d_ab >= 0.5 * r_loc) to remain
//     unbiased under sub-cell optical re-detection, with SE scaled by sqrt(max(F_small, 1)).
//   - lam_meso[m]: outer mesoscale weighted density
//   - y_med[m]: median Y_mid in the ball
std::tuple<py::array_t<double>, py::array_t<double>, py::array_t<double>, py::array_t<double>>
local_null_statistics(
    const ArrF64& x_arr,
    const ArrF64& y_arr,
    const ArrF64& w_arr,
    const ArrF64& Ys_arr,
    const ArrF64& Ym_arr,
    const ArrF64& Yb_arr,
    const ArrI32& g_arr,
    const ArrF64& wg_arr,
    const ArrI64& m_idx_arr,
    const ArrF64& dm_arr,
    const ArrI64& nnm_arr,
    int k_small,
    int k_big,
    double psi_s,
    double psi_b,
    double thin_scale,
    double var_g_glob,
    double ux,
    double uy,
    bool do_gene,
    int n_threads
) {
    const int64_t M = m_idx_arr.shape(0);
    const int64_t kp1 = nnm_arr.shape(1);
    const int64_t k2 = kp1 - 1;
    const double* xp = x_arr.data();
    const double* yp = y_arr.data();
    const double* wp = w_arr.data();
    const double* Ysp = Ys_arr.data();
    const double* Ymp = Ym_arr.data();
    const double* Ybp = Yb_arr.data();
    const int32_t* gp = g_arr.data();
    const double* wgp = wg_arr.data();
    const int64_t* midx = m_idx_arr.data();
    const double* dm = dm_arr.data();
    const int64_t* nnm = nnm_arr.data();

    py::array_t<double> zsp_arr(M), zgn_arr(M), lmeso_arr(M), ymed_arr(M);
    double* zsp = zsp_arr.mutable_data();
    double* zgn = zgn_arr.mutable_data();
    double* lmeso = lmeso_arr.mutable_data();
    double* ymed = ymed_arr.mutable_data();

    const int64_t k_core = std::max<int64_t>(4, std::min<int64_t>(40, k2 / 4));
    const double k_eff = std::max(static_cast<double>(k2) * std::max(thin_scale, 1.0), 1.0);
    // Exact Welch-Satterthwaite Gamma shape for upper-half shell-averaged r_j^2 (j = floor(k/2)+1..k).
    auto satterthwaite_upper = [](int kk) -> double {
        const int a0 = kk / 2;
        double s1 = 0.0, s2 = 0.0;
        for (int m = 1; m <= kk; ++m) {
            const double c = static_cast<double>(std::min(kk - a0, kk - m + 1));
            s1 += c;
            s2 += c * c;
        }
        return (s1 * s1) / std::max(s2, kEps);
    };
    // Pade [0/1] Cochran-DOF shrinkage for p = 6 quadratic regressors over overlapping 2D k-NN disks.
    const double df_s = 1.0 / (1.0 + 6.0 * satterthwaite_upper(k_small) / k_eff);
    const double df_b = 1.0 / (1.0 + 6.0 * satterthwaite_upper(k_big) / k_eff);
    const double mu_0 = std::log(df_b / df_s);
    const double se_0 = (k2 > 0)
        ? std::sqrt(static_cast<double>(k_big) / k_eff + 2.0 / static_cast<double>(k2))
        : 1.0;
    const bool can_ratio = (k_big > k_small) && (k2 >= std::max<int64_t>(24, static_cast<int64_t>(k_big) + 4));
    constexpr double kSqrt2 = 1.41421356237309504880;
    const int nt = clamp_threads(n_threads);
    (void)nt;

    {
        py::gil_scoped_release release;
        slices(nt, 0, M, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t b = row_begin; b < row_end; ++b) {
                const int64_t mi = midx[b];
                const double xm = xp[mi];
                const double ym = yp[mi];
                const int64_t base = b * kp1;

                if (k2 < 12) {
                    zsp[b] = 0.0; zgn[b] = 0.0; lmeso[b] = kEps; ymed[b] = Ymp[mi];
                    continue;
                }

                const size_t uk2 = static_cast<size_t>(k2);
                std::vector<double> dx(uk2), dy(uk2), rdx(uk2), rdy(uk2);
                std::vector<double> ys_v(uk2), ym_v(uk2), yb_v(uk2), dtmp(uk2);
                double w_sum = 0.0;
                for (int64_t t = 0; t < k2; ++t) {
                    const size_t st = static_cast<size_t>(t);
                    const int64_t j = nnm[base + 1 + t];
                    const double dxi = xp[j] - xm;
                    const double dyi = yp[j] - ym;
                    rdx[st] = dxi;
                    rdy[st] = dyi;
                    dx[st] = dxi;
                    dy[st] = dyi;
                    ys_v[st] = Ysp[j];
                    ym_v[st] = Ymp[j];
                    yb_v[st] = Ybp[j];
                    dtmp[st] = dm[base + 1 + t];
                    w_sum += wp[j];
                }
                const double rk2 = std::max(dtmp.back(), 1e-6);
                lmeso[b] = std::max(w_sum / (kPi * rk2 * rk2), kEps);

                std::vector<double> ym_tmp = ym_v;
                std::nth_element(ym_tmp.begin(), ym_tmp.begin() + k2 / 2, ym_tmp.end());
                ymed[b] = ym_tmp[uk2 / 2];

                std::nth_element(dtmp.begin(), dtmp.begin() + k2 / 2, dtmp.end());
                const double rs = std::max(dtmp[uk2 / 2], 1e-12);
                const double inv_rs = 1.0 / rs;

                double mx = 0.0, my = 0.0;
                for (size_t t = 0; t < uk2; ++t) {
                    dx[t] *= inv_rs;
                    dy[t] *= inv_rs;
                    mx += dx[t];
                    my += dy[t];
                }
                const double inv_k2 = 1.0 / static_cast<double>(k2);
                mx *= inv_k2;
                my *= inv_k2;
                const double asym2 = mx * mx + my * my;
                const double iso_w = std::clamp(1.0 - asym2, 0.0, 1.0);

                double f_micro = 1.0;
                double z_sp_val = 0.0;
                if (can_ratio && iso_w > 0.0) {
                    double A[6][6];
                    double bs[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                    double bb[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                    for (int r = 0; r < 6; ++r) {
                        for (int c = 0; c < 6; ++c) A[r][c] = (r == c) ? 1e-10 : 0.0;
                    }
                    for (size_t t = 0; t < uk2; ++t) {
                        const double uxv = dx[t] - mx;
                        const double uyv = dy[t] - my;
                        const double phi[6] = {1.0, uxv, uyv, uxv * uxv, kSqrt2 * uxv * uyv, uyv * uyv};
                        const double vs = ys_v[t];
                        const double vb = yb_v[t];
                        for (int r = 0; r < 6; ++r) {
                            const double pr = phi[r];
                            bs[r] += pr * vs;
                            bb[r] += pr * vb;
                            for (int c = r; c < 6; ++c) A[r][c] += pr * phi[c];
                        }
                    }
                    for (int r = 0; r < 6; ++r) {
                        for (int c = 0; c < r; ++c) A[r][c] = A[c][r];
                    }
                    double coef_s[6], coef_b[6];
                    if (solve_spd_6x6(A, bs, coef_s) && solve_spd_6x6(A, bb, coef_b)) {
                        double ss = 0.0, sb = 0.0;
                        for (size_t t = 0; t < uk2; ++t) {
                            const double uxv = dx[t] - mx;
                            const double uyv = dy[t] - my;
                            const double phi[6] = {1.0, uxv, uyv, uxv * uxv, kSqrt2 * uxv * uyv, uyv * uyv};
                            double ps = 0.0, pb = 0.0;
                            for (int r = 0; r < 6; ++r) {
                                ps += coef_s[r] * phi[r];
                                pb += coef_b[r] * phi[r];
                            }
                            const double rs_t = ys_v[t] - ps;
                            const double rb_t = yb_v[t] - pb;
                            ss += rs_t * rs_t;
                            sb += rb_t * rb_t;
                        }
                        const double fs = (ss * inv_k2) / std::max(psi_s, kEps);
                        const double fb = (sb * inv_k2) / std::max(psi_b, kEps);
                        if (fs > 1e-12 && fb > 1e-12) {
                            // Linear extrapolation of F(k) = F_micro + c*k to k -> 0 isolates sub-cell
                            // compound-Poisson overdispersion without penalizing true cellular F_big > F_small.
                            f_micro = (static_cast<double>(k_big) * fs - static_cast<double>(k_small) * fb)
                                    / static_cast<double>(k_big - k_small);
                            z_sp_val = ((std::log(fb / std::max(fs, df_s)) - mu_0) / std::max(se_0, kEps)) * iso_w;
                        }
                    }
                }
                zsp[b] = z_sp_val;

                if (!do_gene || k2 < 64) {
                    zgn[b] = 0.0;
                    continue;
                }

                // Local sub-cell exclusion radius (local median r_{k_d}) for pair-excluded MMD^2.
                const double r_loc = std::exp(0.5 * ymed[b]);
                const double r_excl = r_loc;
                const double re2 = r_excl * r_excl;

                const size_t ukc = static_cast<size_t>(k_core);
                std::vector<int32_t> gc_raw(ukc);
                std::vector<double> xc(ukc), yc(ukc);
                for (size_t t = 0; t < ukc; ++t) {
                    gc_raw[t] = gp[nnm[base + 1 + static_cast<int64_t>(t)]];
                    xc[t] = rdx[t];
                    yc[t] = rdy[t];
                }
                double s_cc = 0.0;
                int64_t n_cc = 0;
                for (size_t a = 0; a < ukc; ++a) {
                    const double xa = xc[a], ya = yc[a];
                    const int32_t ga = gc_raw[a];
                    const double wga = wgp[ga];
                    for (size_t c = a + 1; c < ukc; ++c) {
                        const double ddx = xa - xc[c];
                        const double ddy = ya - yc[c];
                        if (ddx * ddx + ddy * ddy >= re2) {
                            ++n_cc;
                            if (gc_raw[c] == ga) s_cc += wga;
                        }
                    }
                }
                if (n_cc < 10) {
                    zgn[b] = 0.0;
                    continue;
                }
                const double h_cc = s_cc / static_cast<double>(n_cc);
                std::vector<int32_t> g_core_sorted = gc_raw;
                std::sort(g_core_sorted.begin(), g_core_sorted.end());

                std::vector<int32_t> g_quad[4];
                std::vector<double> x_quad[4], y_quad[4];
                for (int64_t t = k_core; t < k2; ++t) {
                    const size_t st = static_cast<size_t>(t);
                    const double px = rdx[st] * ux + rdy[st] * uy;
                    const double pyv = -rdx[st] * uy + rdy[st] * ux;
                    const int q = (px >= 0.0 ? 0 : 1) + (pyv >= 0.0 ? 0 : 2);
                    g_quad[q].push_back(gp[nnm[base + 1 + t]]);
                    x_quad[q].push_back(rdx[st]);
                    y_quad[q].push_back(rdy[st]);
                }

                // Kish-style micro-cluster overdispersion factor from F(0) (1.0 under Poisson/confluent tissue).
                const double f_disp = std::sqrt(std::max(f_micro, 1.0));
                double z_qs[4] = {0.0, 0.0, 0.0, 0.0};
                for (int q = 0; q < 4; ++q) {
                    const size_t nq = g_quad[q].size();
                    if (nq < 15) { z_qs[q] = 0.0; continue; }
                    const int32_t* gqp = g_quad[q].data();
                    const double* xqp = x_quad[q].data();
                    const double* yqp = y_quad[q].data();

                    double s_qq = 0.0;
                    int64_t n_qq = 0;
                    for (size_t a = 0; a < nq; ++a) {
                        const double xa = xqp[a], ya = yqp[a];
                        const int32_t ga = gqp[a];
                        const double wga = wgp[ga];
                        for (size_t c = a + 1; c < nq; ++c) {
                            const double ddx = xa - xqp[c];
                            const double ddy = ya - yqp[c];
                            if (ddx * ddx + ddy * ddy >= re2) {
                                ++n_qq;
                                if (gqp[c] == ga) s_qq += wga;
                            }
                        }
                    }
                    if (n_qq < 10) { z_qs[q] = 0.0; continue; }

                    double s_cq = 0.0;
                    int64_t n_cq = 0;
                    for (size_t a = 0; a < ukc; ++a) {
                        const double xa = xc[a], ya = yc[a];
                        const int32_t ga = gc_raw[a];
                        const double wga = wgp[ga];
                        for (size_t c = 0; c < nq; ++c) {
                            const double ddx = xa - xqp[c];
                            const double ddy = ya - yqp[c];
                            if (ddx * ddx + ddy * ddy >= re2) {
                                ++n_cq;
                                if (gqp[c] == ga) s_cq += wga;
                            }
                        }
                    }
                    if (n_cq < 10) { z_qs[q] = 0.0; continue; }

                    const double h_qq = s_qq / static_cast<double>(n_qq);
                    const double h_cq = s_cq / static_cast<double>(n_cq);

                    std::vector<int32_t> gq_sorted = g_quad[q];
                    std::sort(gq_sorted.begin(), gq_sorted.end());
                    double s_p2w = 0.0, s_p2w2 = 0.0;
                    size_t ic = 0, iq = 0;
                    const double inv_tot = 1.0 / static_cast<double>(ukc + nq);
                    while (ic < ukc || iq < nq) {
                        int32_t gv;
                        if (iq == nq || (ic < ukc && g_core_sorted[ic] < gq_sorted[iq])) {
                            gv = g_core_sorted[ic];
                        } else if (ic == ukc || gq_sorted[iq] < g_core_sorted[ic]) {
                            gv = gq_sorted[iq];
                        } else {
                            gv = g_core_sorted[ic];
                        }
                        double cnt = 0.0;
                        while (ic < ukc && g_core_sorted[ic] == gv) { ++ic; cnt += 1.0; }
                        while (iq < nq && gq_sorted[iq] == gv) { ++iq; cnt += 1.0; }
                        const double wv = wgp[gv];
                        const double pp = cnt * inv_tot;
                        s_p2w += pp * pp * wv;
                        s_p2w2 += pp * pp * wv * wv;
                    }
                    const double stat = h_cc + h_qq - 2.0 * h_cq;
                    const double var_pool = std::max(std::max(s_p2w2 - s_p2w * s_p2w, 0.5 * var_g_glob), 1e-8);
                    const double full_cc = 0.5 * static_cast<double>(ukc) * static_cast<double>(ukc - 1);
                    const double full_qq = 0.5 * static_cast<double>(nq) * static_cast<double>(nq - 1);
                    const double r_cc = std::sqrt(full_cc / static_cast<double>(n_cc));
                    const double r_qq = std::sqrt(full_qq / static_cast<double>(n_qq));
                    const double fac = r_cc / static_cast<double>(ukc) + r_qq / static_cast<double>(nq);
                    const double se_q = std::sqrt(2.0 * var_pool) * fac * f_disp;
                    z_qs[q] = stat / std::max(se_q, 1e-8);
                }
                std::sort(z_qs, z_qs + 4);
                // Second-smallest quadrant: 0 on any 1D half-plane/gradient, positive on enclosed 2D cells
                // even when touching one same-type neighbor cell.
                zgn[b] = z_qs[1];
            }
        });
    }
    return {zsp_arr, zgn_arr, lmeso_arr, ymed_arr};
}


struct WMedPair {
    double val;
    double w;
    int64_t idx;
};

static inline double weighted_lower_median(std::vector<WMedPair>& buf, double fallback, double eps) {
    if (buf.empty()) return fallback;
    double tot = 0.0;
    for (const auto& p : buf) tot += p.w;
    if (!(tot > eps)) return fallback;
    std::sort(buf.begin(), buf.end(), [](const WMedPair& a, const WMedPair& b) {
        if (a.val != b.val) return a.val < b.val;
        return a.idx < b.idx;
    });
    const double half = 0.5 * tot;
    double cs = 0.0;
    for (const auto& p : buf) {
        cs += p.w;
        if (cs >= half) return p.val;
    }
    return buf.back().val;
}

static py::array_t<double> repool_type_aware_reach_cpp(
    py::array_t<double, py::array::c_style | py::array::forcecast> lA_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> lB_arr,
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> bpos_arr,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> cnn_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> Qn_arr,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> scales_arr,
    double sd_log,
    double z_lep,
    double z_t,
    double eps,
    int n_threads
) {
    const int64_t n_pr = lA_arr.shape(0);
    const int64_t k_lim = cnn_arr.shape(1);
    const int64_t K = Qn_arr.shape(1);
    const int64_t n_sc = scales_arr.shape(0);
    const double* lA = lA_arr.data();
    const double* lB = lB_arr.data();
    const uint8_t* bpos = bpos_arr.data();
    const int64_t* cnn = cnn_arr.data();
    const double* Qn = Qn_arr.data();
    const int64_t* scales = scales_arr.data();

    py::array_t<double> out_arr(n_pr);
    double* out = out_arr.mutable_data();
    if (n_pr <= 0 || n_sc <= 0 || k_lim <= 0) {
        std::fill(out, out + std::max<int64_t>(n_pr, 0), 0.0);
        return out_arr;
    }

    const int nt = std::max(1, n_threads);
    (void)nt;
    const double sd2 = sd_log * sd_log;

    {
        py::gil_scoped_release nogil;
        slices(nt, 0, n_pr, [&](int64_t row_begin, int64_t row_end) {
            std::vector<double> w_ty(static_cast<size_t>(k_lim));
            std::vector<WMedPair> bufA;
            std::vector<WMedPair> bufB;
            bufA.reserve(static_cast<size_t>(k_lim));
            bufB.reserve(static_cast<size_t>(k_lim));
            std::vector<double> hA_m(static_cast<size_t>(n_sc)), hA_n(static_cast<size_t>(n_sc));
            std::vector<double> hB_m(static_cast<size_t>(n_sc)), hB_n(static_cast<size_t>(n_sc));

            auto run_lepski = [&](const int64_t* row, double lAi, double lBi, bool use_ty,
                                  double& outA, double& outB, double& outNB) {
                auto ws = [&](int64_t a0, int64_t b0, double& mA, double& mB, double& nA, double& nB) {
                    bufA.clear(); bufB.clear();
                    double swA = 0.0, swA2 = 0.0, swB = 0.0, swB2 = 0.0;
                    for (int64_t j = a0; j < b0; ++j) {
                        const int64_t c = row[j];
                        const double w = use_ty ? w_ty[static_cast<size_t>(j)] : 1.0;
                        bufA.push_back({lA[c], w, j});
                        swA += w; swA2 += w * w;
                        if (bpos[c]) {
                            bufB.push_back({lB[c], w, j});
                            swB += w; swB2 += w * w;
                        }
                    }
                    mA = weighted_lower_median(bufA, lAi, eps);
                    mB = weighted_lower_median(bufB, lBi, eps);
                    nA = std::max((swA * swA) / std::max(swA2, eps), 1.0);
                    nB = std::max((swB * swB) / std::max(swB2, eps), 1.0);
                };
                const int64_t k0 = scales[0];
                double cA = 0.0, cB = 0.0, cnA = 1.0, cnB = 1.0;
                ws(0, k0, cA, cB, cnA, cnB);
                hA_m[0] = cA; hA_n[0] = cnA;
                hB_m[0] = cB; hB_n[0] = cnB;
                for (int64_t si = 0; si < n_sc - 1; ++si) {
                    const int64_t ka = scales[si], kb = scales[si + 1];
                    double aA = 0.0, aB = 0.0, anA = 1.0, anB = 1.0;
                    ws(ka, kb, aA, aB, anA, anB);
                    bool ok = true;
                    for (int64_t sj = 0; sj <= si; ++sj) {
                        const double seA = z_lep * sd_log * std::sqrt(1.0 / hA_n[static_cast<size_t>(sj)] + 1.0 / anA);
                        const double seB = z_lep * sd_log * std::sqrt(1.0 / hB_n[static_cast<size_t>(sj)] + 1.0 / anB);
                        if (std::abs(aA - hA_m[static_cast<size_t>(sj)]) > seA ||
                            std::abs(aB - hB_m[static_cast<size_t>(sj)]) > seB) {
                            ok = false; break;
                        }
                    }
                    if (!ok) break;
                    double nAm = 0.0, nBm = 0.0, nnA = 1.0, nnB = 1.0;
                    ws(0, kb, nAm, nBm, nnA, nnB);
                    cA = nAm; cB = nBm; cnB = nnB;
                    hA_m[static_cast<size_t>(si + 1)] = nAm; hA_n[static_cast<size_t>(si + 1)] = nnA;
                    hB_m[static_cast<size_t>(si + 1)] = nBm; hB_n[static_cast<size_t>(si + 1)] = nnB;
                }
                outA = cA; outB = cB; outNB = cnB;
            };

            for (int64_t i = row_begin; i < row_end; ++i) {
                const int64_t* row = cnn + i * k_lim;
                const double* qi = Qn + i * K;
                for (int64_t j = 0; j < k_lim; ++j) {
                    const double* qj = Qn + row[j] * K;
                    double dot = 0.0;
                    for (int64_t k = 0; k < K; ++k) dot += qi[k] * qj[k];
                    if (dot < 0.0) dot = 0.0;
                    else if (dot > 1.0) dot = 1.0;
                    w_ty[static_cast<size_t>(j)] = dot;
                }
                double sA = 0.0, sB = 0.0, snB = 1.0;
                double tA = 0.0, tB = 0.0, tnB = 1.0;
                run_lepski(row, lA[i], lB[i], false, sA, sB, snB);
                run_lepski(row, lA[i], lB[i], true, tA, tB, tnB);
                const double vB = sd2 * (1.0 / tnB + 1.0 / snB);
                const bool use_t = (tnB >= 12.0) && (std::abs(tB - sB) > z_t * std::sqrt(vB));
                const double cA = use_t ? tA : sA;
                const double cB = use_t ? tB : sB;
                const double Rl = std::sqrt(std::max(std::exp(cA), eps));
                const double Bl = bpos[i] ? std::exp(cB) : 0.0;
                out[i] = std::sqrt(Rl * Rl + Bl) - Rl;
            }
        });
    }
    return out_arr;
}

// Whole-slide metadata is computed in the caller's original order. Read
// strided columns in place, including reversed or unaligned views.
template<class T>
struct Column {
    using Array=py::array_t<T,py::array::forcecast>;
    const char* data;
    py::ssize_t stride;
    explicit Column(const Array& a,py::ssize_t n) {
        if (a.ndim()!=1 || a.size()!=n) throw std::invalid_argument("inconsistent columns");
        data=reinterpret_cast<const char*>(a.data());stride=a.strides(0);
    }
    T operator[](py::ssize_t i) const {
        T v;std::memcpy(&v,data+i*stride,sizeof(T));return v;
    }
};
using ColumnF64=Column<double>::Array;
using ColumnI64=Column<int64_t>::Array;

py::array_t<double> ordered_centroids(const ColumnF64& x_arr,const ColumnF64& y_arr,const ColumnI64& id_arr) {
    const auto n=x_arr.size();
    Column<double> x(x_arr,n),y(y_arr,n);
    Column<int64_t> id(id_arr,n);
    struct Entry {int64_t id,count; double x,y;};
    std::vector<Entry> cells;
    {
        py::gil_scoped_release release;
        std::unordered_map<int64_t,size_t> ranks;
        for (py::ssize_t j=0;j<n;++j) {
            const auto c=id[j]; if(c<=0) continue;
            const auto q=ranks.try_emplace(c,cells.size());
            if(q.second) cells.push_back({c,0,0.,0.});
            auto& a=cells[q.first->second];
            ++a.count;a.x+=x[j];a.y+=y[j];
        }
        std::sort(cells.begin(),cells.end(),[](const Entry& a,const Entry& b){return a.id<b.id;});
    }
    py::array_t<double> out({py::ssize_t(cells.size()),py::ssize_t(2)});
    auto* p=out.mutable_data();
    for(const auto& a:cells) { *p++=a.x/a.count;*p++=a.y/a.count; }
    return out;
}

py::tuple stable_tile_rows(const ColumnF64& x_arr,const ColumnF64& y_arr,double xmin,double ymin,
                            double width,double height,int64_t nx,int64_t ny) {
    const auto n=x_arr.size();
    Column<double> x(x_arr,n),y(y_arr,n);
    if (!(nx>=1 && ny>=1 && nx<=INT32_MAX/ny && n<INT32_MAX && width>0. && height>0.))
        throw std::invalid_argument("tile grid exceeds native index width");
    const int64_t count=nx*ny;
    auto tile=[&](py::ssize_t i) {
        const double tx=std::floor(((x[i]-xmin)/width)*nx);
        const double ty=std::floor(((y[i]-ymin)/height)*ny);
        if (!(tx>=0. && tx<=nx && ty>=0. && ty<=ny)) throw std::invalid_argument("invalid tile coordinate");
        return std::min(nx-1,int64_t(tx))+nx*std::min(ny-1,int64_t(ty));
    };
    py::array_t<int32_t> order(n);
    py::array_t<int64_t> offsets(count+1);
    auto* o=order.mutable_data(); auto* off=offsets.mutable_data();
    {
        py::gil_scoped_release release;
        std::fill(off,off+count+1,0);
        for (py::ssize_t i=0;i<n;++i) ++off[tile(i)+1];
        for(int64_t t=0;t<count;++t) off[t+1]+=off[t];
        std::vector<int64_t> cursor(off,off+count);
        for (py::ssize_t i=0;i<n;++i) o[cursor[tile(i)]++]=int32_t(i);
    }
    return py::make_tuple(order,offsets);
}

using MutIDs=py::array_t<int64_t,py::array::c_style>;
int64_t compress_positive(MutIDs& input) {
    if (input.ndim()!=1) throw std::invalid_argument("expected a vector");
    auto* data=input.mutable_data();const auto n=input.size();
    if (reinterpret_cast<uintptr_t>(data)%alignof(int64_t)) throw std::invalid_argument("unaligned ID output");
    py::gil_scoped_release release;
    std::unordered_map<int64_t,int64_t> ranks;
    std::vector<int64_t> unique;
    for(py::ssize_t j=0;j<n;++j) if(data[j]>0 && ranks.try_emplace(data[j],0).second) unique.push_back(data[j]);
    std::sort(unique.begin(),unique.end());
    int64_t c=0;for (const auto id:unique) ranks[id]=++c;
    for(py::ssize_t j=0;j<n;++j) if(data[j]>0) data[j]=ranks.at(data[j]);
    return c;
}



#include "retained.hpp"
#include "round_graph.hpp"
#include "rows.hpp"

// Sparse site-mixture product & nested-shell Lepski median helpers.
py::tuple planar_products(const ArrI32& knn,const ArrI32& ip_arr,const ArrI32& gi_arr,
                         const ArrF64& v_arr,const ArrF64& row_mass,const ArrF64& gene_weight,int nt) {
    if(knn.ndim()!=2||knn.shape(1)<2)throw std::invalid_argument("invalid incidence");
    const int64_t n=knn.shape(0),kp=knn.shape(1);
    const auto* ip=ip_arr.data();const auto* g=gi_arr.data();const auto* v=v_arr.data();
    if(ip_arr.size()!=n+1||v_arr.size()!=gi_arr.size()||row_mass.size()!=n||ip[0]!=0||ip[n]!=gi_arr.size())
        throw std::invalid_argument("incidence metadata");
    const auto* nn=knn.data();const auto* mass=row_mass.data();const auto* wg=gene_weight.data();
    const auto genes=gene_weight.size();
    py::array_t<double> R(n),W(n);auto* r=R.mutable_data();auto* w=W.mutable_data();
    {
        py::gil_scoped_release release;
        for(int64_t i=0;i<n;++i)if(ip[i]>=ip[i+1])throw std::invalid_argument("expected an occupied site");
        slices(nt,0,n,[&](int64_t a,int64_t b){
            std::vector<int32_t> neighbors(kp-1);
            for(int64_t i=a;i<b;++i){
                std::copy_n(nn+i*kp+1,kp-1,neighbors.begin());
                std::sort(neighbors.begin(),neighbors.end());
                if(neighbors.front()<0 || neighbors.back()>=n)throw std::invalid_argument("rank outside plane");
                const int32_t gene=g[ip[i]];
                if(gene<0||gene>=genes)throw std::invalid_argument("gene outside matrix");
                const bool single=ip[i+1]==ip[i]+1;
                double sum=0.,same=0.;
                for(const int32_t j:neighbors){
                    sum+=mass[j];
                    if(single){
                        const int32_t last=ip[j+1];
                        for(int32_t t=ip[j];t<last;++t)if(g[t]==gene){same+=v[t];break;}
                    }
                }
                r[i]=single?(v[ip[i]]*same)*wg[gene]:0.;w[i]=mass[i]*sum;
            }
        });
    }
    return py::make_tuple(R,W);
}

// Each prior has its own sequence of nested medians. Evaluate the exact
// per-prior stopping condition before growing that prior's next prefix.
py::tuple planar_medians(const ArrI64& near,const ArrI64& levels,const ArrF64& bound,
                         const ArrF64& area,const ArrF64& cyt,const ArrF64& gap,const ArrBool& ok,int nt){
    if(near.ndim()!=2||levels.ndim()!=1)throw std::invalid_argument("median rank");
    const int64_t n=near.shape(0),k=near.shape(1),m=levels.size();
    if(m<1||k<1||m>k||area.size()!=n||cyt.size()!=n||gap.size()!=n||ok.size()!=n||bound.size()!=m*m)
        throw std::invalid_argument("median extent");
    const auto* x=near.data();const auto* rank=levels.data();const auto* crit=bound.data();
    const auto* a=area.data();const auto* b=cyt.data();const auto* g=gap.data();const auto* valid=ok.data();
    if(rank[0]<1 || rank[m-1]>k)throw std::invalid_argument("invalid width");
    for(int64_t t=1;t<m;++t)if(rank[t]<=rank[t-1])throw std::invalid_argument("non-nested shells");
    py::array_t<double> ma(n),mb(n),mg(n);auto* A=ma.mutable_data();auto* B=mb.mutable_data();auto* G=mg.mutable_data();
    {
        py::gil_scoped_release release;
        slices(nt,0,n,[&](int64_t start,int64_t stop){
            std::vector<double> pool(k),prefixA(m),prefixB(m);
            for(int64_t i=start;i<stop;++i){
                auto sample=[&](const double* src,int64_t l,int64_t h,bool require_positive=false){
                    int64_t t=0;
                    for(int64_t q=l;q<h;++q){
                        const int64_t r=x[i*k+q];if(r<0||r>=n)throw std::invalid_argument("invalid shell member");
                        if(!require_positive||valid[r])pool[t++]=src[r];
                    }
                    if(!t)return src[i];
                    auto mid=pool.begin()+t/2;
                    std::nth_element(pool.begin(),mid,pool.begin()+t);
                    if(t%2)return *mid;
                    return 0.5*(*std::max_element(pool.begin(),mid)+*mid);
                };
                int64_t l=0,pos=0;
                for(int64_t s=0;s<m;++s){
                    const int64_t h=rank[s];
                    if(s){
                        const double u=sample(a,l,h),v=sample(b,l,h,true);bool pass=true;
                        for(int64_t p=0;p<s;++p){
                            if(!(std::abs(u-prefixA[p])<=crit[s*m+p] && std::abs(v-prefixB[p])<=crit[s*m+p])){pass=false;break;}
                        }
                        if(!pass)break;
                    }
                    prefixA[s]=sample(a,0,h);prefixB[s]=sample(b,0,h,true);pos=s;l=h;
                }
                A[i]=prefixA[pos];B[i]=prefixB[pos];G[i]=sample(g,0,l);
            }
        });
    }
    return py::make_tuple(ma,mb,mg);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "SEPTUM deterministic C++20 segmentation and blind stain-registration kernels";
    m.def("compute_density_and_smooth", &compute_density_and_smooth<ArrI32>);
    m.def("compute_density_and_smooth", &compute_density_and_smooth<ArrI64>);
    m.def("pearson_homophily_sums", &pearson_homophily_sums<ArrI32>);
    m.def("pearson_homophily_sums", &pearson_homophily_sums<ArrI64>);
    m.def("z_split_homophily_sums", &z_split_homophily_sums<ArrI32>);
    m.def("z_split_homophily_sums", &z_split_homophily_sums<ArrI64>);
    m.def("find_local_maxima_and_prior_cover", &find_local_maxima_and_prior_cover<ArrI32>);
    m.def("find_local_maxima_and_prior_cover", &find_local_maxima_and_prior_cover<ArrI64>);
    m.def("build_initial_candidates", &build_initial_candidates);
    m.def("seed_peak_owners", &seed_peak_owners<ArrI32>);
    m.def("seed_peak_owners", &seed_peak_owners<ArrI64>);
    m.def("refresh_candidates_from_knn", &refresh_candidates_from_knn<ArrI32>);
    m.def("refresh_candidates_from_knn", &refresh_candidates_from_knn<ArrI64>);
    m.def("compute_kde_support", &compute_kde_support<ArrI32>);
    m.def("compute_kde_support", &compute_kde_support<ArrI64>);
    m.def("compute_log_affinities", &compute_log_affinities);
    m.def("solve_unbalanced_sinkhorn", &solve_unbalanced_sinkhorn);
    m.def("sinkhorn_col_mass", &sinkhorn_col_mass);
    m.def("accumulate_moments_and_gaussians", &accumulate_moments_and_gaussians);
    m.def("accumulate_gene_pools", &accumulate_gene_pools);
    m.def("build_cell_gene_csr", &build_cell_gene_csr);
    m.def("weighted_surface_sums", &weighted_surface_sums);
    m.def("remap_merged_candidates", &remap_merged_candidates);
    m.def("argmax_assign", &argmax_assign);
    m.def("deterministic_sum_1d", &deterministic_sum_1d);
    m.def("local_null_statistics", &local_null_statistics);
    m.def("build_convex_hulls_2d", &build_convex_hulls_2d);
    m.def("validate_convex_hulls_2d", &validate_convex_hulls_2d);
    m.def("compute_hull_d_surf", &compute_hull_d_surf);
    m.def("repool_type_aware_reach", &repool_type_aware_reach_cpp);
    m.def("ordered_centroids", &ordered_centroids);
    m.def("stable_tile_rows", &stable_tile_rows);
    m.def("compress_positive", &compress_positive, py::arg("input").noconvert());
    m.def("encoded", &record::genes);
    m.def("prior_order", &record::priors);
    m.def("restore", &record::restore);
    m.def("canonical", &kept::rows);
    m.def("planar_products", &planar_products);
    m.def("planar_medians", &planar_medians);
    py::class_<kept::Surface>(m, "Surface")
        .def(py::init<ArrF64, ArrF64, ArrI64, ArrF64, ArrF64, ArrBool>())
        .def("apply", &kept::Surface::apply);
    py::class_<flow::Engine>(m, "RoundGraph")
        .def(py::init<ArrF64, ArrI32, ArrF64, ArrF64, ArrI32, ArrI32, double, int64_t, int64_t, int64_t, int, bool>(),
             py::arg("points"), py::arg("seq"), py::arg("distances"), py::arg("weights"),
             py::arg("ids"), py::arg("codes"), py::arg("h"), py::arg("candidates"),
             py::arg("n_cells"), py::arg("n_genes"), py::arg("nt"), py::arg("consume_distances") = false)
        .def("adjacent", &flow::Engine::adjacent)
        .def("refresh", &flow::Engine::refresh, py::arg("c"), py::arg("surface"), py::arg("mask"), py::arg("p"), py::arg("active"), py::arg("shell") = nullptr)
        .def("histogram", &flow::Engine::histogram)
        .def("logits", &flow::Engine::logits)
        .def("balance", &flow::Engine::balance);
}
