// SEPTUM blind 2D nuclear-stain registration kernels (zero-Numba C++20 std::thread).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "team.hpp"

namespace py = pybind11;

namespace {

using septum_mt::dynamic_pool;
using septum_mt::slices;

constexpr double kPi = 3.141592653589793238462643383279502884;
inline int clamp_threads(int n_threads) { return n_threads < 1 ? 1 : n_threads; }

using ArrF32 = py::array_t<float, py::array::c_style | py::array::forcecast>;
using ArrF64 = py::array_t<double, py::array::c_style | py::array::forcecast>;
using ArrI32 = py::array_t<int32_t, py::array::c_style | py::array::forcecast>;
using ArrI64 = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using ArrBool = py::array_t<bool, py::array::c_style | py::array::forcecast>;
using ArrC64 = py::array_t<std::complex<float>, py::array::c_style | py::array::forcecast>;
using ArrC128 = py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>;

// ============================================================================
// Blind nuclear-stain registration kernels (stainmap, zero-Numba C++20/std::thread)
// ============================================================================

constexpr int64_t kStainFine = 4;
constexpr int64_t kStainSide = 4 * kStainFine;       // 16
constexpr int64_t kStainReach = 16 * kStainFine;     // 64
constexpr int64_t kStainEvery = 2;                   // 2
constexpr int64_t kStainGroup = 8;                   // 8
constexpr int64_t kStainW = 2 * kStainReach / kStainEvery + 1;  // 65
constexpr int64_t kStainS = kStainW * kStainW;       // 4225
constexpr int64_t kStainWide = 2 * kStainReach + 1;  // 129
constexpr int64_t kStainHalf = kStainGroup / 2;      // 4
constexpr int64_t kStainSlots = kStainHalf * kStainHalf;  // 16
constexpr int64_t kStainBins = 128;
constexpr int64_t kStainHBins = 2048;

inline double stain_step_cost() {
    static const double val = std::log(2.638);
    return val;
}

py::tuple stain_sorted_cpp(ArrI64 k_arr, int64_t m) {
    if (m < 0) {
        throw std::invalid_argument("stain_sorted: m must be non-negative");
    }
    const auto kb = k_arr.request();
    const int64_t n = static_cast<int64_t>(kb.size);
    const int64_t* k = static_cast<const int64_t*>(kb.ptr);

    py::array_t<int64_t> start_arr(static_cast<py::ssize_t>(m + 1));
    py::array_t<int64_t> order_arr(static_cast<py::ssize_t>(n));
    int64_t* start = static_cast<int64_t*>(start_arr.request().ptr);
    int64_t* order = static_cast<int64_t*>(order_arr.request().ptr);
    std::memset(start, 0, static_cast<size_t>(m + 1) * sizeof(int64_t));

    for (int64_t t = 0; t < n; ++t) {
        const int64_t v = k[t];
        if (v < 0 || v >= m) {
            throw std::out_of_range("stain_sorted: key out of range");
        }
        start[v + 1] += 1;
    }
    for (int64_t i = 1; i <= m; ++i) {
        start[i] += start[i - 1];
    }
    std::vector<int64_t> at(start, start + m + 1);
    for (int64_t t = 0; t < n; ++t) {
        const int64_t v = k[t];
        order[at[static_cast<size_t>(v)]++] = t;
    }
    return py::make_tuple(order_arr, start_arr);
}

py::array_t<float> stain_taps_cpp(ArrF32 P_arr, ArrF32 w_arr, int n_threads) {
    const auto pb = P_arr.request();
    const auto wb = w_arr.request();
    if (pb.ndim != 2 || wb.ndim != 1 || wb.shape[0] < 1) {
        throw std::invalid_argument("stain_taps: expected 2D P and non-empty 1D w");
    }
    const int64_t h = static_cast<int64_t>(pb.shape[0]);
    const int64_t l = static_cast<int64_t>(pb.shape[1]);
    const int64_t r = static_cast<int64_t>(wb.shape[0]) - 1;
    const float* P = static_cast<const float*>(pb.ptr);
    const float* w = static_cast<const float*>(wb.ptr);

    py::array_t<float> out_arr({static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(l)});
    float* out = static_cast<float*>(out_arr.request().ptr);
    if (h == 0 || l == 0) {
        return out_arr;
    }

    const int nt = clamp_threads(n_threads);
    (void)nt;
    {
        py::gil_scoped_release release;
        slices(nt, 0, h, [&](int64_t i_lo, int64_t i_hi) {
            std::vector<float> e(static_cast<size_t>(l + 2 * r));
            const int64_t two_l = 2 * l;
            const float w0 = w[0];
            for (int64_t i = i_lo; i < i_hi; ++i) {
                const float* row = P + i * l;
                float* o = out + i * l;
                std::memcpy(e.data() + r, row, static_cast<size_t>(l) * sizeof(float));
                for (int64_t k = 0; k < r; ++k) {
                    const int64_t a = k % two_l;
                    e[static_cast<size_t>(r - 1 - k)] = row[a < l ? a : (two_l - 1 - a)];
                    e[static_cast<size_t>(r + l + k)] = row[a < l ? (l - 1 - a) : (a - l)];
                }
                for (int64_t j = 0; j < l; ++j) {
                    o[j] = w0 * row[j];
                }
                for (int64_t k = 1; k <= r; ++k) {
                    const float wk = w[k];
                    const float* em = e.data() + (r - k);
                    const float* ep = e.data() + (r + k);
                    for (int64_t j = 0; j < l; ++j) {
                        o[j] += wk * (em[j] + ep[j]);
                    }
                }
            }
        });
    }
    return out_arr;
}

template <typename RealT>
py::array_t<double> stain_profile_impl(
    const std::complex<RealT>* F,
    int64_t h,
    int64_t wf,
    int64_t w,
    int64_t bins,
    int n_threads
) {
    py::array_t<double> out_arr(static_cast<py::ssize_t>(bins));
    double* out = static_cast<double*>(out_arr.request().ptr);
    std::memset(out, 0, static_cast<size_t>(bins) * sizeof(double));
    if (h <= 0 || wf <= 0 || w <= 0 || bins <= 0) {
        return out_arr;
    }

    const int nt = clamp_threads(n_threads);
    (void)nt;
    std::vector<double> T_rows(static_cast<size_t>(h * bins), 0.0);
    std::vector<double> N_rows(static_cast<size_t>(h * bins), 0.0);
    const double inv_h = 1.0 / static_cast<double>(h);
    const double inv_w = 1.0 / static_cast<double>(w);
    const double scale = static_cast<double>(bins) / 0.72;
    {
        py::gil_scoped_release release;
        slices(nt, 0, h, [&](int64_t i_lo, int64_t i_hi) {
        for (int64_t i = i_lo; i < i_hi; ++i) {
            const double x = static_cast<double>(std::min(i, h - i)) * inv_h;
            const double x2 = x * x;
            const std::complex<RealT>* frow = F + i * wf;
            double* trow = T_rows.data() + i * bins;
            double* nrow = N_rows.data() + i * bins;
            for (int64_t j = 0; j < wf; ++j) {
                const double y = static_cast<double>(j) * inv_w;
                int64_t b = static_cast<int64_t>(std::sqrt(x2 + y * y) * scale);
                if (b >= bins) b = bins - 1;
                const double c = (j == 0) ? 1.0 : 2.0;
                const double re = static_cast<double>(frow[j].real());
                const double im = static_cast<double>(frow[j].imag());
                trow[b] += c * (re * re + im * im);
                nrow[b] += c;
            }
        }
        });
        std::vector<double> T_tot(static_cast<size_t>(bins), 0.0);
        std::vector<double> N_tot(static_cast<size_t>(bins), 0.0);
        for (int64_t i = 0; i < h; ++i) {
            const double* trow = T_rows.data() + i * bins;
            const double* nrow = N_rows.data() + i * bins;
            for (int64_t b = 0; b < bins; ++b) {
                T_tot[static_cast<size_t>(b)] += trow[b];
                N_tot[static_cast<size_t>(b)] += nrow[b];
            }
        }
        for (int64_t b = 0; b < bins; ++b) {
            const double nb = N_tot[static_cast<size_t>(b)];
            out[b] = T_tot[static_cast<size_t>(b)] / (nb > 1.0 ? nb : 1.0);
        }
    }
    return out_arr;
}

py::array_t<double> stain_profile_cpp(py::array F_any, int64_t h, int64_t w, int64_t bins, int n_threads) {
    if (F_any.dtype().is(py::dtype::of<std::complex<float>>())) {
        ArrC64 F_arr = F_any.cast<ArrC64>();
        const auto fb = F_arr.request();
        return stain_profile_impl<float>(
            static_cast<const std::complex<float>*>(fb.ptr),
            h, static_cast<int64_t>(fb.shape[1]), w, bins, n_threads
        );
    }
    ArrC128 F_arr = F_any.cast<ArrC128>();
    const auto fb = F_arr.request();
    return stain_profile_impl<double>(
        static_cast<const std::complex<double>*>(fb.ptr),
        h, static_cast<int64_t>(fb.shape[1]), w, bins, n_threads
    );
}

template <typename RealT>
py::array_t<std::complex<RealT>> stain_divide_impl(
    const std::complex<RealT>* F,
    int64_t h,
    int64_t wf,
    int64_t w,
    const double* v,
    int64_t bins,
    int n_threads
) {
    py::array_t<std::complex<RealT>> out_arr({static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(wf)});
    std::complex<RealT>* out = static_cast<std::complex<RealT>*>(out_arr.request().ptr);
    if (h <= 0 || wf <= 0 || w <= 0 || bins < 2) {
        return out_arr;
    }
    const int nt = clamp_threads(n_threads);
    (void)nt;
    const double inv_h = 1.0 / static_cast<double>(h);
    const double inv_w = 1.0 / static_cast<double>(w);
    const double scale = static_cast<double>(bins) / 0.72;
    const double max_b = static_cast<double>(bins - 1);
    {
        py::gil_scoped_release release;
        slices(nt, 0, h, [&](int64_t i_lo, int64_t i_hi) {
        for (int64_t i = i_lo; i < i_hi; ++i) {
            const double x = static_cast<double>(std::min(i, h - i)) * inv_h;
            const double x2 = x * x;
            const std::complex<RealT>* frow = F + i * wf;
            std::complex<RealT>* orow = out + i * wf;
            for (int64_t j = 0; j < wf; ++j) {
                const double y = static_cast<double>(j) * inv_w;
                double b = std::sqrt(x2 + y * y) * scale - 0.5;
                if (b < 0.0) b = 0.0;
                else if (b > max_b) b = max_b;
                int64_t k = static_cast<int64_t>(b);
                if (k > bins - 2) k = bins - 2;
                const double denom = v[k] + (b - static_cast<double>(k)) * (v[k + 1] - v[k]);
                const double re = static_cast<double>(frow[j].real()) / denom;
                const double im = static_cast<double>(frow[j].imag()) / denom;
                orow[j] = std::complex<RealT>(static_cast<RealT>(re), static_cast<RealT>(im));
            }
        }
        });
    }
    return out_arr;
}

py::array stain_divide_cpp(py::array F_any, int64_t h, int64_t w, ArrF64 v_arr, int n_threads) {
    const auto vb = v_arr.request();
    const double* v = static_cast<const double*>(vb.ptr);
    const int64_t bins = static_cast<int64_t>(vb.size);
    if (F_any.dtype().is(py::dtype::of<std::complex<float>>())) {
        ArrC64 F_arr = F_any.cast<ArrC64>();
        const auto fb = F_arr.request();
        return stain_divide_impl<float>(
            static_cast<const std::complex<float>*>(fb.ptr),
            h, static_cast<int64_t>(fb.shape[1]), w, v, bins, n_threads
        );
    }
    ArrC128 F_arr = F_any.cast<ArrC128>();
    const auto fb = F_arr.request();
    return stain_divide_impl<double>(
        static_cast<const std::complex<double>*>(fb.ptr),
        h, static_cast<int64_t>(fb.shape[1]), w, v, bins, n_threads
    );
}

py::array_t<double> stain_all_places_cpp(
    ArrF32 K_arr,
    ArrI64 I_arr,
    ArrI64 J_arr,
    ArrI64 start_arr,
    int64_t reach,
    int n_threads
) {
    const auto kb = K_arr.request();
    const auto ib = I_arr.request();
    const auto jb = J_arr.request();
    const auto sb = start_arr.request();
    const int64_t kw = static_cast<int64_t>(kb.shape[1]);
    const int64_t genes = static_cast<int64_t>(sb.size) - 1;
    const int64_t wide = 2 * reach + 1;
    const int64_t ww = wide * wide;
    const float* K = static_cast<const float*>(kb.ptr);
    const int64_t* I = static_cast<const int64_t*>(ib.ptr);
    const int64_t* J = static_cast<const int64_t*>(jb.ptr);
    const int64_t* start = static_cast<const int64_t*>(sb.ptr);

    py::array_t<double> out_arr(static_cast<py::ssize_t>(ww));
    double* out = static_cast<double*>(out_arr.request().ptr);
    std::memset(out, 0, static_cast<size_t>(ww) * sizeof(double));
    if (genes <= 0) {
        return out_arr;
    }

    constexpr int64_t kLots = 64;
    std::vector<double> T(static_cast<size_t>(kLots * ww), 0.0);
    const int nt = clamp_threads(n_threads);
    (void)nt;
    {
        py::gil_scoped_release release;
        slices(nt, 0, kLots, [&](int64_t z_lo, int64_t z_hi) {
            std::vector<float> s(static_cast<size_t>(ww));
            for (int64_t z = z_lo; z < z_hi; ++z) {
                double* tz = T.data() + z * ww;
                for (int64_t a = z; a < genes; a += kLots) {
                    const int64_t s0 = start[a];
                    const int64_t s1 = start[a + 1];
                    const int64_t n = s1 - s0;
                    if (n < 2) continue;
                    std::memset(s.data(), 0, static_cast<size_t>(ww) * sizeof(float));
                    for (int64_t t = s0; t < s1; ++t) {
                        const int64_t i = I[t];
                        const int64_t j = J[t];
                        for (int64_t p = 0; p < wide; ++p) {
                            const float* krow = K + (i + p) * kw + j;
                            float* rrow = s.data() + p * wide;
                            for (int64_t q = 0; q < wide; ++q) {
                                rrow[q] += krow[q];
                            }
                        }
                    }
                    const double inv_n = 1.0 / static_cast<double>(n);
                    for (int64_t q = 0; q < ww; ++q) {
                        const double v = static_cast<double>(s[static_cast<size_t>(q)]);
                        tz[q] += (v * v) * inv_n;
                    }
                }
            }
        });
        for (int64_t z = 0; z < kLots; ++z) {
            const double* tz = T.data() + z * ww;
            for (int64_t q = 0; q < ww; ++q) {
                out[q] += tz[q];
            }
        }
    }
    return out_arr;
}

inline double stain_erfcx_impl(double x) {
    if (x < 20.0) {
        return x * x + std::log(std::erfc(x));
    }
    const double y = 1.0 / (2.0 * x * x);
    return std::log((1.0 - y * (1.0 - 3.0 * y * (1.0 - 5.0 * y))) / (x * std::sqrt(kPi)));
}

inline double stain_evidence_impl(double a, double b) {
    if (b < 1e-6) {
        return 0.0;
    }
    const double r = std::sqrt(b);
    const double z = a / r;
    const double c = 0.5 * std::log(kPi / (2.0 * b));
    const double q = std::sqrt(2.0);
    if (z <= 0.0) {
        const double u = stain_erfcx_impl(-z / q);
        const double v = a - 0.5 * b + stain_erfcx_impl((r - z) / q);
        const double diff = -std::expm1(v - u);
        return c + u + std::log(diff > 1e-300 ? diff : 1e-300);
    }
    if (z >= r) {
        const double u = a - 0.5 * b + stain_erfcx_impl((z - r) / q);
        const double v = stain_erfcx_impl(z / q);
        const double diff = -std::expm1(v - u);
        return c + u + std::log(diff > 1e-300 ? diff : 1e-300);
    }
    const double diff = std::erfc((z - r) / q) - std::erfc(z / q);
    return c + 0.5 * z * z + std::log(diff > 1e-300 ? diff : 1e-300);
}

inline int64_t stain_rank_impl(double v, double scale, int64_t bins) {
    int64_t r = static_cast<int64_t>((v / (std::abs(v) + scale) + 1.0) * 0.5 * static_cast<double>(bins - 1));
    if (r < 0) r = 0;
    else if (r >= bins) r = bins - 1;
    return r;
}

inline double stain_score_impl(double t, int64_t n, const double* score_tbl) {
    double pos = t / static_cast<double>(n) * static_cast<double>(kStainS) - 0.5;
    if (pos < 0.0) pos = 0.0;
    else if (pos > static_cast<double>(kStainS - 1)) pos = static_cast<double>(kStainS - 1);
    int64_t f = static_cast<int64_t>(pos);
    if (f > kStainS - 2) f = kStainS - 2;
    return score_tbl[f] + (pos - static_cast<double>(f)) * (score_tbl[f + 1] - score_tbl[f]);
}

inline void stain_vote_impl(
    const float* K, int64_t Hk, int64_t Wk,
    const float* E, int64_t He, int64_t We,
    const float* V, int64_t Hv, int64_t Wv,
    double usual,
    int64_t i0, int64_t j0,
    const double* q, const double* v, double mu,
    float* a, float* b, double* D, double* H,
    const double* score_tbl,
    double& out_d, double& out_top, double& out_scale
) {
    std::memset(a, 0, static_cast<size_t>(kStainS) * sizeof(float));
    std::memset(b, 0, static_cast<size_t>(kStainS) * sizeof(float));
    double q_sum = 0.0;
    for (int64_t p = 0; p < kStainSide * kStainSide; ++p) {
        q_sum += q[p];
        if (v[p] == 0.0) continue;
        const int64_t ii = i0 + p / kStainSide;
        const int64_t jj = j0 + p % kStainSide;
        const float xf = static_cast<float>(q[p]);
        const float yf = static_cast<float>(v[p]);
        const int64_t pi = ii % kStainEvery;
        const int64_t pj = jj % kStainEvery;
        const int64_t bi = ii / kStainEvery;
        const int64_t bj = jj / kStainEvery;
        const float* KP = K + ((pi * kStainEvery + pj) * Hk + bi) * Wk + bj;
        const float* VP = V + ((pi * kStainEvery + pj) * Hv + bi) * Wv + bj;
        for (int64_t r = 0; r < kStainW; ++r) {
            const float* kr = KP + r * Wk;
            const float* vr = VP + r * Wv;
            float* ar = a + r * kStainW;
            float* br = b + r * kStainW;
            for (int64_t s = 0; s < kStainW; ++s) {
                ar[s] += xf * kr[s];
            }
            for (int64_t s = 0; s < kStainW; ++s) {
                br[s] += yf * vr[s];
            }
        }
    }
    {
        const float mf = static_cast<float>(q_sum);
        const int64_t bi = i0 / kStainEvery;
        const int64_t bj = j0 / kStainEvery;
        const float* EP = E + (0 * He + bi) * We + bj;
        for (int64_t r = 0; r < kStainW; ++r) {
            const float* er = EP + r * We;
            float* ar = a + r * kStainW;
            for (int64_t s = 0; s < kStainW; ++s) {
                ar[s] -= mf * er[s];
            }
        }
    }
    double top = usual * mu;
    for (int64_t s = 0; s < kStainS; ++s) {
        const double bs = static_cast<double>(b[s]);
        if (bs > top) top = bs;
    }
    double mean = 0.0;
    double scale = 0.0;
    int64_t N = 0;
    const double thresh = 1e-3 * top;
    for (int64_t s = 0; s < kStainS; ++s) {
        const double bs = static_cast<double>(b[s]);
        if (bs > thresh) {
            const double bn = bs / top;
            b[s] = static_cast<float>(bn);
            const double ds = static_cast<double>(a[s]) / std::sqrt(static_cast<double>(b[s]));
            D[s] = ds;
            mean += ds;
            scale += std::abs(ds);
            N += 1;
        } else {
            b[s] = 0.0f;
        }
    }
    if (N == 0) {
        std::memset(a, 0, static_cast<size_t>(kStainS) * sizeof(float));
        out_d = 0.0;
        out_top = top;
        out_scale = 1.0;
        return;
    }
    mean /= static_cast<double>(N);
    scale = scale / static_cast<double>(N);
    if (scale < 1e-30) scale = 1e-30;
    std::memset(H, 0, static_cast<size_t>(kStainHBins) * sizeof(double));
    int64_t above = 0;
    const double cut_mu = mean + mu;
    for (int64_t s = 0; s < kStainS; ++s) {
        if (b[s] > 0.0f) {
            if (D[s] > cut_mu) above += 1;
            H[stain_rank_impl(D[s], scale, kStainHBins)] += 1.0;
        }
    }
    double c = 0.0;
    double last = score_tbl[0];
    for (int64_t r = kStainHBins - 1; r >= 0; --r) {
        const double k = H[r];
        if (k > 0.0) {
            last = stain_score_impl(c + 0.5 * k, N, score_tbl);
            c += k;
        }
        H[r] = last;
    }
    double d = stain_score_impl(static_cast<double>(above) + 0.5, N, score_tbl);
    if (d < 0.0) d = 0.0;
    for (int64_t s = 0; s < kStainS; ++s) {
        if (b[s] > 0.0f) {
            const double e = d * std::sqrt(static_cast<double>(b[s]));
            a[s] = static_cast<float>(e * H[stain_rank_impl(D[s], scale, kStainHBins)]);
            b[s] = static_cast<float>(e * e);
        } else {
            a[s] = 0.0f;
        }
    }
    out_d = d;
    out_top = top;
    out_scale = scale;
}

inline void stain_vote_at_impl(
    const float* K, int64_t Hk, int64_t Wk,
    const float* E, int64_t He, int64_t We,
    const float* V, int64_t Hv, int64_t Wv,
    int64_t i0, int64_t j0,
    const double* q, const double* v,
    int64_t code,
    const double* ear,
    double& out_a, double& out_b
) {
    i0 += 2 * kStainReach - code / kStainWide;
    j0 += 2 * kStainReach - code % kStainWide;
    const double d = ear[0];
    const double top = ear[1];
    const double scale = ear[2];
    double q_sum = 0.0;
    for (int64_t p = 0; p < kStainSide * kStainSide; ++p) q_sum += q[p];
    const int64_t e_pi = i0 % kStainEvery;
    const int64_t e_pj = j0 % kStainEvery;
    const int64_t e_bi = i0 / kStainEvery;
    const int64_t e_bj = j0 / kStainEvery;
    double x = -q_sum * static_cast<double>(E[((e_pi * kStainEvery + e_pj) * He + e_bi) * We + e_bj]);
    double y = 0.0;
    for (int64_t p = 0; p < kStainSide * kStainSide; ++p) {
        if (v[p] > 0.0) {
            const int64_t ii = i0 + p / kStainSide;
            const int64_t jj = j0 + p % kStainSide;
            const int64_t pi = ii % kStainEvery;
            const int64_t pj = jj % kStainEvery;
            const int64_t bi = ii / kStainEvery;
            const int64_t bj = jj / kStainEvery;
            x += q[p] * static_cast<double>(K[((pi * kStainEvery + pj) * Hk + bi) * Wk + bj]);
            y += v[p] * static_cast<double>(V[((pi * kStainEvery + pj) * Hv + bi) * Wv + bj]);
        }
    }
    if (y <= 1e-3 * top) {
        out_a = 0.0;
        out_b = 0.0;
        return;
    }
    const double sr = std::sqrt(y / top);
    const double e = d * sr;
    const double z = x / sr;
    double t = (z / (std::abs(z) + scale) + 1.0) * 0.5 * static_cast<double>(kStainBins - 1);
    int64_t r = static_cast<int64_t>(t);
    if (r < 0) r = 0;
    else if (r > kStainBins - 2) r = kStainBins - 2;
    t -= static_cast<double>(r);
    out_a = e * ((1.0 - t) * ear[3 + r] + t * ear[4 + r]);
    out_b = e * e;
}

py::tuple stain_listen_cpp(
    ArrF32 K_arr, ArrF32 E_arr, ArrF32 V_arr, double usual,
    ArrI64 I_arr, ArrI64 J_arr, ArrI64 start_arr, ArrI64 pixel_arr,
    ArrF32 w_arr, ArrF64 mu_arr,
    ArrI64 first_arr, ArrI64 member_arr,
    ArrI64 now_arr, ArrI64 to_arr,
    double price, double bound, ArrF64 score_arr,
    int n_threads
) {
    const auto kb = K_arr.request();
    const auto eb = E_arr.request();
    const auto vb = V_arr.request();
    const auto ib = I_arr.request();
    const auto jb = J_arr.request();
    const auto sb = start_arr.request();
    const auto pxb = pixel_arr.request();
    const auto wb = w_arr.request();
    const auto mub = mu_arr.request();
    const auto fb = first_arr.request();
    const auto mb = member_arr.request();
    const auto nb = now_arr.request();
    const auto tb = to_arr.request();
    const auto scb = score_arr.request();

    const int64_t Hk = static_cast<int64_t>(kb.shape[2]);
    const int64_t Wk = static_cast<int64_t>(kb.shape[3]);
    const int64_t He = static_cast<int64_t>(eb.shape[2]);
    const int64_t We = static_cast<int64_t>(eb.shape[3]);
    const int64_t Hv = static_cast<int64_t>(vb.shape[2]);
    const int64_t Wv = static_cast<int64_t>(vb.shape[3]);

    const int64_t m = static_cast<int64_t>(ib.size);
    const int64_t R = static_cast<int64_t>(tb.shape[1]);
    const int64_t ng = static_cast<int64_t>(fb.size) - 1;

    const float* K = static_cast<const float*>(kb.ptr);
    const float* E = static_cast<const float*>(eb.ptr);
    const float* V = static_cast<const float*>(vb.ptr);
    const int64_t* I = static_cast<const int64_t*>(ib.ptr);
    const int64_t* J = static_cast<const int64_t*>(jb.ptr);
    const int64_t* start = static_cast<const int64_t*>(sb.ptr);
    const int64_t* pixel = static_cast<const int64_t*>(pxb.ptr);
    const float* w = static_cast<const float*>(wb.ptr);
    const double* mu = static_cast<const double*>(mub.ptr);
    const int64_t* first = static_cast<const int64_t*>(fb.ptr);
    const int64_t* member = static_cast<const int64_t*>(mb.ptr);
    const int64_t* now = static_cast<const int64_t*>(nb.ptr);
    const int64_t* to = static_cast<const int64_t*>(tb.ptr);
    const double* score_tbl = static_cast<const double*>(scb.ptr);

    py::array_t<double> at_now_arr({static_cast<py::ssize_t>(m), static_cast<py::ssize_t>(2)});
    py::array_t<float> A_arr({static_cast<py::ssize_t>(m), static_cast<py::ssize_t>(R)});
    py::array_t<float> B_arr({static_cast<py::ssize_t>(m), static_cast<py::ssize_t>(R)});
    py::array_t<double> ear_arr({static_cast<py::ssize_t>(m), static_cast<py::ssize_t>(3 + kStainBins)});
    py::array_t<double> found_arr({static_cast<py::ssize_t>(ng), static_cast<py::ssize_t>(kStainSlots), static_cast<py::ssize_t>(4)});
    py::array_t<double> spread_arr({static_cast<py::ssize_t>(ng), static_cast<py::ssize_t>(2)});

    double* at_now = static_cast<double*>(at_now_arr.request().ptr);
    float* A = static_cast<float*>(A_arr.request().ptr);
    float* B = static_cast<float*>(B_arr.request().ptr);
    double* ear = static_cast<double*>(ear_arr.request().ptr);
    double* found = static_cast<double*>(found_arr.request().ptr);
    double* spread = static_cast<double*>(spread_arr.request().ptr);

    std::memset(at_now, 0, static_cast<size_t>(m * 2) * sizeof(double));
    std::memset(A, 0, static_cast<size_t>(m * R) * sizeof(float));
    std::memset(B, 0, static_cast<size_t>(m * R) * sizeof(float));
    std::memset(ear, 0, static_cast<size_t>(m * (3 + kStainBins)) * sizeof(double));
    std::memset(found, 0, static_cast<size_t>(ng * kStainSlots * 4) * sizeof(double));
    std::memset(spread, 0, static_cast<size_t>(ng * 2) * sizeof(double));

    const double pays = std::log(static_cast<double>(kStainS)) * price;
    const double inv_bound = 1.0 / bound;
    const int nt = clamp_threads(n_threads);
    (void)nt;

    std::array<int64_t, kStainBins> ear_idx{};
    for (int64_t r = 0; r < kStainBins; ++r) {
        ear_idx[static_cast<size_t>(r)] = static_cast<int64_t>(
            std::llround(static_cast<double>(r * (kStainHBins - 1)) / static_cast<double>(kStainBins - 1))
        );
    }

    {
        py::gil_scoped_release release;
        dynamic_pool(nt, ng, [&](std::atomic<int64_t>& next_q) {
            std::vector<float> a(static_cast<size_t>(kStainS));
            std::vector<float> b(static_cast<size_t>(kStainS));
            std::vector<double> D(static_cast<size_t>(kStainS));
            std::vector<double> H(static_cast<size_t>(kStainHBins));
            std::vector<double> x(static_cast<size_t>(kStainSide * kStainSide));
            std::vector<double> y(static_cast<size_t>(kStainSide * kStainSide));

            std::vector<double> PA(static_cast<size_t>(kStainSlots * kStainS));
            std::vector<double> PB(static_cast<size_t>(kStainSlots * kStainS));
            std::vector<double> PA2(static_cast<size_t>(kStainSlots * kStainS));
            std::vector<double> PB2(static_cast<size_t>(kStainSlots * kStainS));
            std::vector<double> tot(static_cast<size_t>(kStainS));

            std::array<double, kStainSlots * 2> have{}, have2{};
            std::array<uint8_t, kStainSlots> some{}, some2{};
            std::array<double, kStainSlots> best{}, best2{};
            std::array<int64_t, kStainSlots * kStainSlots> place{}, place2{};
            std::array<double, kStainSlots * kStainSlots> share{}, share2{};
            std::array<double, kStainSlots * kStainSlots> gain{}, gain2{};
            std::array<int64_t, kStainSlots> count{}, count2{};

            for (int64_t q = next_q.fetch_add(1, std::memory_order_relaxed); q < ng; q = next_q.fetch_add(1, std::memory_order_relaxed)) {
                std::fill(PA.begin(), PA.end(), 0.0);
                std::fill(PB.begin(), PB.end(), 0.0);
                have.fill(0.0);
                some.fill(0);
                for (int64_t idx = first[q]; idx < first[q + 1]; ++idx) {
                    const int64_t k = member[idx];
                    std::fill(x.begin(), x.end(), 0.0);
                    std::fill(y.begin(), y.end(), 0.0);
                    for (int64_t t = start[k]; t < start[k + 1]; ++t) {
                        const int64_t px = pixel[t];
                        const double wt = static_cast<double>(w[t]);
                        x[static_cast<size_t>(px)] += wt;
                        y[static_cast<size_t>(px)] += wt * wt;
                    }
                    const int64_t ii = I[k] * kStainSide;
                    const int64_t jj = J[k] * kStainSide;
                    double d_val = 0.0, top_val = 0.0, scale_val = 1.0;
                    stain_vote_impl(
                        K, Hk, Wk, E, He, We, V, Hv, Wv,
                        usual, ii, jj, x.data(), y.data(), mu[k],
                        a.data(), b.data(), D.data(), H.data(), score_tbl,
                        d_val, top_val, scale_val
                    );
                    const int64_t c = ((I[k] % kStainGroup) / 2) * kStainHalf + ((J[k] % kStainGroup) / 2);
                    some[static_cast<size_t>(c)] = 1;
                    double* ek = ear + k * (3 + kStainBins);
                    ek[0] = d_val;
                    ek[1] = top_val;
                    ek[2] = scale_val;
                    for (int64_t r = 0; r < kStainBins; ++r) {
                        ek[3 + r] = H[static_cast<size_t>(ear_idx[static_cast<size_t>(r)])];
                    }
                    if (now[k] >= 0) {
                        double na = 0.0, nb_v = 0.0;
                        stain_vote_at_impl(
                            K, Hk, Wk, E, He, We, V, Hv, Wv,
                            ii, jj, x.data(), y.data(), now[k], ek, na, nb_v
                        );
                        at_now[2 * k] = na;
                        at_now[2 * k + 1] = nb_v;
                    }
                    for (int64_t r = 0; r < R; ++r) {
                        const int64_t code = to[k * R + r];
                        if (code >= 0) {
                            double va = 0.0, vb_v = 0.0;
                            stain_vote_at_impl(
                                K, Hk, Wk, E, He, We, V, Hv, Wv,
                                ii, jj, x.data(), y.data(), code, ek, va, vb_v
                            );
                            A[k * R + r] = static_cast<float>(va);
                            B[k * R + r] = static_cast<float>(vb_v);
                        }
                    }
                    double* pac = PA.data() + c * kStainS;
                    double* pbc = PB.data() + c * kStainS;
                    for (int64_t s = 0; s < kStainS; ++s) {
                        pac[s] += static_cast<double>(a[static_cast<size_t>(s)]) * inv_bound;
                        pbc[s] += static_cast<double>(b[static_cast<size_t>(s)]) * inv_bound;
                    }
                    have[static_cast<size_t>(2 * c)] += at_now[2 * k] * inv_bound;
                    have[static_cast<size_t>(2 * c + 1)] += at_now[2 * k + 1] * inv_bound;
                }
                double pb_sum = 0.0;
                double tot_mean = 0.0;
                for (int64_t s = 0; s < kStainS; ++s) {
                    double sa = 0.0;
                    double sb_v = 0.0;
                    for (int64_t c = 0; c < kStainSlots; ++c) {
                        sa += PA[static_cast<size_t>(c * kStainS + s)];
                        sb_v += PB[static_cast<size_t>(c * kStainS + s)];
                    }
                    tot[static_cast<size_t>(s)] = sa * bound;
                    tot_mean += tot[static_cast<size_t>(s)];
                    pb_sum += sb_v;
                }
                tot_mean /= static_cast<double>(kStainS);
                double tot_var = 0.0;
                for (int64_t s = 0; s < kStainS; ++s) {
                    const double df = tot[static_cast<size_t>(s)] - tot_mean;
                    tot_var += df * df;
                }
                spread[2 * q] = tot_var / static_cast<double>(kStainS);
                spread[2 * q + 1] = (pb_sum / static_cast<double>(kStainS)) * bound;

                int64_t size = kStainHalf;
                best.fill(0.0);
                place.fill(-1);
                share.fill(0.0);
                gain.fill(0.0);
                count.fill(0);
                while (true) {
                    const int64_t n_cells = size * size;
                    for (int64_t c = 0; c < n_cells; ++c) {
                        if (!some[static_cast<size_t>(c)]) continue;
                        const double* pac = PA.data() + c * kStainS;
                        const double* pbc = PB.data() + c * kStainS;
                        double top_e = -1e30;
                        int64_t at = 0;
                        for (int64_t s = 0; s < kStainS; ++s) {
                            const double ev = stain_evidence_impl(pac[s], pbc[s]);
                            D[static_cast<size_t>(s)] = ev;
                            if (ev > top_e) {
                                top_e = ev;
                                at = s;
                            }
                        }
                        double mean_e = 0.0;
                        for (int64_t s = 0; s < kStainS; ++s) {
                            mean_e += std::exp(D[static_cast<size_t>(s)] - top_e);
                        }
                        mean_e = top_e + std::log(mean_e / static_cast<double>(kStainS));
                        if (size == kStainHalf || mean_e >= best[static_cast<size_t>(c)]) {
                            double cur_ev = stain_evidence_impl(
                                have[static_cast<size_t>(2 * c)], have[static_cast<size_t>(2 * c + 1)]
                            );
                            if (cur_ev < 0.0) cur_ev = 0.0;
                            const double g_val = top_e - cur_ev;
                            count[static_cast<size_t>(c)] = 0;
                            best[static_cast<size_t>(c)] = mean_e > 0.0 ? mean_e : 0.0;
                            if (g_val > pays) {
                                count[static_cast<size_t>(c)] = 1;
                                place[static_cast<size_t>(c * kStainSlots)] = at;
                                double sh = pbc[at] > 0.0 ? (pac[at] / pbc[at]) : 0.0;
                                if (sh < 0.0) sh = 0.0;
                                else if (sh > 1.0) sh = 1.0;
                                share[static_cast<size_t>(c * kStainSlots)] = sh;
                                gain[static_cast<size_t>(c * kStainSlots)] = g_val;
                            }
                        }
                    }
                    if (size == 1) break;
                    size /= 2;
                    const int64_t n2 = size * size;
                    std::fill(PA2.begin(), PA2.begin() + n2 * kStainS, 0.0);
                    std::fill(PB2.begin(), PB2.begin() + n2 * kStainS, 0.0);
                    for (int64_t f = 0; f < n2; ++f) {
                        have2[static_cast<size_t>(2 * f)] = 0.0;
                        have2[static_cast<size_t>(2 * f + 1)] = 0.0;
                        some2[static_cast<size_t>(f)] = 0;
                        best2[static_cast<size_t>(f)] = 0.0;
                        count2[static_cast<size_t>(f)] = 0;
                        for (int64_t r = 0; r < kStainSlots; ++r) {
                            place2[static_cast<size_t>(f * kStainSlots + r)] = -1;
                            share2[static_cast<size_t>(f * kStainSlots + r)] = 0.0;
                            gain2[static_cast<size_t>(f * kStainSlots + r)] = 0.0;
                        }
                    }
                    for (int64_t c = 0; c < 4 * n2; ++c) {
                        if (!some[static_cast<size_t>(c)]) continue;
                        const int64_t f = ((c / (2 * size)) / 2) * size + ((c % (2 * size)) / 2);
                        double* pa2f = PA2.data() + f * kStainS;
                        double* pb2f = PB2.data() + f * kStainS;
                        const double* pac = PA.data() + c * kStainS;
                        const double* pbc = PB.data() + c * kStainS;
                        for (int64_t s = 0; s < kStainS; ++s) {
                            pa2f[s] += pac[s];
                            pb2f[s] += pbc[s];
                        }
                        have2[static_cast<size_t>(2 * f)] += have[static_cast<size_t>(2 * c)];
                        have2[static_cast<size_t>(2 * f + 1)] += have[static_cast<size_t>(2 * c + 1)];
                        some2[static_cast<size_t>(f)] = 1;
                        best2[static_cast<size_t>(f)] += best[static_cast<size_t>(c)];
                        for (int64_t r = 0; r < count[static_cast<size_t>(c)]; ++r) {
                            const int64_t dst = count2[static_cast<size_t>(f)]++;
                            place2[static_cast<size_t>(f * kStainSlots + dst)] = place[static_cast<size_t>(c * kStainSlots + r)];
                            share2[static_cast<size_t>(f * kStainSlots + dst)] = share[static_cast<size_t>(c * kStainSlots + r)];
                            gain2[static_cast<size_t>(f * kStainSlots + dst)] = gain[static_cast<size_t>(c * kStainSlots + r)];
                        }
                    }
                    PA.swap(PA2);
                    PB.swap(PB2);
                    have.swap(have2);
                    some.swap(some2);
                    best.swap(best2);
                    place.swap(place2);
                    share.swap(share2);
                    gain.swap(gain2);
                    count.swap(count2);
                }
                for (int64_t r = 0; r < count[0]; ++r) {
                    const int64_t pl = place[static_cast<size_t>(r)];
                    double* out_f = found + (q * kStainSlots + r) * 4;
                    out_f[0] = static_cast<double>(kStainReach - kStainEvery * (pl / kStainW));
                    out_f[1] = static_cast<double>(kStainReach - kStainEvery * (pl % kStainW));
                    out_f[2] = share[static_cast<size_t>(r)];
                    out_f[3] = gain[static_cast<size_t>(r)];
                }
            }
        });
    }
    return py::make_tuple(at_now_arr, A_arr, B_arr, ear_arr, found_arr, spread_arr);
}

py::tuple stain_ask_cpp(
    ArrF32 K_arr, ArrF32 E_arr, ArrF32 V_arr,
    ArrI64 I_arr, ArrI64 J_arr, ArrI64 start_arr, ArrI64 pixel_arr,
    ArrF32 w_arr, ArrI64 to_arr, ArrF64 ear_arr,
    int n_threads
) {
    const auto kb = K_arr.request();
    const auto eb = E_arr.request();
    const auto vb = V_arr.request();
    const auto ib = I_arr.request();
    const auto jb = J_arr.request();
    const auto sb = start_arr.request();
    const auto pxb = pixel_arr.request();
    const auto wb = w_arr.request();
    const auto tb = to_arr.request();
    const auto earb = ear_arr.request();

    const int64_t Hk = static_cast<int64_t>(kb.shape[2]);
    const int64_t Wk = static_cast<int64_t>(kb.shape[3]);
    const int64_t He = static_cast<int64_t>(eb.shape[2]);
    const int64_t We = static_cast<int64_t>(eb.shape[3]);
    const int64_t Hv = static_cast<int64_t>(vb.shape[2]);
    const int64_t Wv = static_cast<int64_t>(vb.shape[3]);

    const int64_t m = static_cast<int64_t>(tb.shape[0]);
    const int64_t R = static_cast<int64_t>(tb.shape[1]);

    const float* K = static_cast<const float*>(kb.ptr);
    const float* E = static_cast<const float*>(eb.ptr);
    const float* V = static_cast<const float*>(vb.ptr);
    const int64_t* I = static_cast<const int64_t*>(ib.ptr);
    const int64_t* J = static_cast<const int64_t*>(jb.ptr);
    const int64_t* start = static_cast<const int64_t*>(sb.ptr);
    const int64_t* pixel = static_cast<const int64_t*>(pxb.ptr);
    const float* w = static_cast<const float*>(wb.ptr);
    const int64_t* to = static_cast<const int64_t*>(tb.ptr);
    const double* ear = static_cast<const double*>(earb.ptr);

    py::array_t<double> A_arr({static_cast<py::ssize_t>(m), static_cast<py::ssize_t>(R)});
    py::array_t<double> B_arr({static_cast<py::ssize_t>(m), static_cast<py::ssize_t>(R)});
    double* A = static_cast<double*>(A_arr.request().ptr);
    double* B = static_cast<double*>(B_arr.request().ptr);
    std::memset(A, 0, static_cast<size_t>(m * R) * sizeof(double));
    std::memset(B, 0, static_cast<size_t>(m * R) * sizeof(double));

    const int nt = clamp_threads(n_threads);
    (void)nt;
    {
        py::gil_scoped_release release;
        dynamic_pool(nt, m, [&](std::atomic<int64_t>& next_k) {
            std::vector<double> x(static_cast<size_t>(kStainSide * kStainSide));
            std::vector<double> y(static_cast<size_t>(kStainSide * kStainSide));
            for (int64_t k = next_k.fetch_add(1, std::memory_order_relaxed); k < m; k = next_k.fetch_add(1, std::memory_order_relaxed)) {
                std::fill(x.begin(), x.end(), 0.0);
                std::fill(y.begin(), y.end(), 0.0);
                for (int64_t t = start[k]; t < start[k + 1]; ++t) {
                    const int64_t px = pixel[t];
                    const double wt = static_cast<double>(w[t]);
                    x[static_cast<size_t>(px)] += wt;
                    y[static_cast<size_t>(px)] += wt * wt;
                }
                const int64_t ii = I[k] * kStainSide;
                const int64_t jj = J[k] * kStainSide;
                const double* ek = ear + k * (3 + kStainBins);
                for (int64_t r = 0; r < R; ++r) {
                    const int64_t code = to[k * R + r];
                    if (code >= 0) {
                        double va = 0.0, vb_v = 0.0;
                        stain_vote_at_impl(
                            K, Hk, Wk, E, He, We, V, Hv, Wv,
                            ii, jj, x.data(), y.data(), code, ek, va, vb_v
                        );
                        A[k * R + r] = va;
                        B[k * R + r] = vb_v;
                    }
                }
            }
        });
    }
    return py::make_tuple(A_arr, B_arr);
}

py::tuple stain_beside_cpp(ArrI64 pairs_arr, int64_t n) {
    const auto pb = pairs_arr.request();
    const int64_t n_pairs = pb.ndim == 2 ? static_cast<int64_t>(pb.shape[0]) : 0;
    const int64_t* pairs = static_cast<const int64_t*>(pb.ptr);

    py::array_t<int64_t> near_arr({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(4)});
    py::array_t<int64_t> back_arr({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(4)});
    int64_t* near = static_cast<int64_t*>(near_arr.request().ptr);
    int64_t* back = static_cast<int64_t*>(back_arr.request().ptr);
    std::fill(near, near + n * 4, static_cast<int64_t>(-1));
    std::fill(back, back + n * 4, static_cast<int64_t>(-1));

    std::vector<int64_t> c(static_cast<size_t>(n), 0);
    for (int64_t idx = 0; idx < n_pairs; ++idx) {
        const int64_t p = pairs[2 * idx];
        const int64_t q = pairs[2 * idx + 1];
        const int64_t cp = c[static_cast<size_t>(p)];
        const int64_t cq = c[static_cast<size_t>(q)];
        if (cp >= 4 || cq >= 4) {
            throw std::out_of_range("stain_beside: degree exceeds 4");
        }
        near[p * 4 + cp] = q;
        near[q * 4 + cq] = p;
        back[p * 4 + cp] = cq;
        back[q * 4 + cq] = cp;
        c[static_cast<size_t>(p)] = cp + 1;
        c[static_cast<size_t>(q)] = cq + 1;
    }
    return py::make_tuple(near_arr, back_arr);
}

void stain_flow_impl(
    int64_t n,
    int64_t* end,
    int64_t* cap,
    const int64_t* near,
    const int64_t* back,
    bool* out_sink
) {
    if (n <= 0) return;
    std::vector<int8_t> side(static_cast<size_t>(n), 0);
    std::vector<int64_t> up(static_cast<size_t>(n), -1);
    std::vector<int64_t> seen(static_cast<size_t>(n), 0);
    std::vector<int64_t> far(static_cast<size_t>(n), 0);
    const int64_t ring_len = n + 1;
    std::vector<int64_t> wait(static_cast<size_t>(ring_len), 0);
    std::vector<uint8_t> waits(static_cast<size_t>(n), 0);
    std::vector<int64_t> lost(static_cast<size_t>(ring_len), 0);

    int64_t a = 0, b = 0;
    int64_t now = 0;
    constexpr int64_t TOP = 4;
    constexpr int64_t LOST = 5;
    constexpr int64_t INF = static_cast<int64_t>(1) << 60;

    for (int64_t k = 0; k < n; ++k) {
        if (end[k] != 0) {
            side[static_cast<size_t>(k)] = end[k] > 0 ? 1 : 2;
            up[static_cast<size_t>(k)] = TOP;
            far[static_cast<size_t>(k)] = 1;
            wait[static_cast<size_t>(b)] = k;
            b = (b + 1) % ring_len;
            waits[static_cast<size_t>(k)] = 1;
        }
    }

    int64_t i = -1;
    while (true) {
        if (i < 0 || up[static_cast<size_t>(i)] < 0) {
            i = -1;
            while (a != b) {
                const int64_t k = wait[static_cast<size_t>(a)];
                a = (a + 1) % ring_len;
                waits[static_cast<size_t>(k)] = 0;
                if (up[static_cast<size_t>(k)] >= 0) {
                    i = k;
                    break;
                }
            }
            if (i < 0) break;
        }
        int64_t p = -1, slot = -1;
        const int8_t si = side[static_cast<size_t>(i)];
        for (int64_t e = 0; e < 4; ++e) {
            const int64_t j = near[i * 4 + e];
            if (j < 0) continue;
            const int64_t r = back[i * 4 + e];
            const int64_t c_edge = (si == 1) ? cap[i * 4 + e] : cap[j * 4 + r];
            if (c_edge == 0) continue;
            const int8_t sj = side[static_cast<size_t>(j)];
            if (sj == 0) {
                side[static_cast<size_t>(j)] = si;
                up[static_cast<size_t>(j)] = r;
                seen[static_cast<size_t>(j)] = seen[static_cast<size_t>(i)];
                far[static_cast<size_t>(j)] = far[static_cast<size_t>(i)] + 1;
                if (!waits[static_cast<size_t>(j)]) {
                    wait[static_cast<size_t>(b)] = j;
                    b = (b + 1) % ring_len;
                    waits[static_cast<size_t>(j)] = 1;
                }
            } else if (sj != si) {
                if (si == 1) {
                    p = i;
                    slot = e;
                } else {
                    p = j;
                    slot = r;
                }
                break;
            } else if (seen[static_cast<size_t>(j)] <= seen[static_cast<size_t>(i)] &&
                       far[static_cast<size_t>(j)] > far[static_cast<size_t>(i)]) {
                up[static_cast<size_t>(j)] = r;
                seen[static_cast<size_t>(j)] = seen[static_cast<size_t>(i)];
                far[static_cast<size_t>(j)] = far[static_cast<size_t>(i)] + 1;
            }
        }
        now += 1;
        if (p < 0) {
            i = -1;
            continue;
        }
        const int64_t q = near[p * 4 + slot];
        int64_t f = cap[p * 4 + slot];
        int64_t v = p;
        while (up[static_cast<size_t>(v)] != TOP) {
            const int64_t s = up[static_cast<size_t>(v)];
            const int64_t w = near[v * 4 + s];
            const int64_t cw = cap[w * 4 + back[v * 4 + s]];
            if (cw < f) f = cw;
            v = w;
        }
        if (end[v] < f) f = end[v];
        v = q;
        while (up[static_cast<size_t>(v)] != TOP) {
            const int64_t s = up[static_cast<size_t>(v)];
            const int64_t cv = cap[v * 4 + s];
            if (cv < f) f = cv;
            v = near[v * 4 + s];
        }
        if (-end[v] < f) f = -end[v];

        cap[p * 4 + slot] -= f;
        cap[q * 4 + back[p * 4 + slot]] += f;

        int64_t c = 0, d = 0;
        v = p;
        while (up[static_cast<size_t>(v)] != TOP) {
            const int64_t s = up[static_cast<size_t>(v)];
            const int64_t w = near[v * 4 + s];
            const int64_t r = back[v * 4 + s];
            cap[v * 4 + s] += f;
            cap[w * 4 + r] -= f;
            if (cap[w * 4 + r] == 0) {
                up[static_cast<size_t>(v)] = LOST;
                lost[static_cast<size_t>(d)] = v;
                d = (d + 1) % ring_len;
            }
            v = w;
        }
        end[v] -= f;
        if (end[v] == 0) {
            up[static_cast<size_t>(v)] = LOST;
            lost[static_cast<size_t>(d)] = v;
            d = (d + 1) % ring_len;
        }
        v = q;
        while (up[static_cast<size_t>(v)] != TOP) {
            const int64_t s = up[static_cast<size_t>(v)];
            const int64_t w = near[v * 4 + s];
            cap[v * 4 + s] -= f;
            cap[w * 4 + back[v * 4 + s]] += f;
            if (cap[v * 4 + s] == 0) {
                up[static_cast<size_t>(v)] = LOST;
                lost[static_cast<size_t>(d)] = v;
                d = (d + 1) % ring_len;
            }
            v = w;
        }
        end[v] += f;
        if (end[v] == 0) {
            up[static_cast<size_t>(v)] = LOST;
            lost[static_cast<size_t>(d)] = v;
            d = (d + 1) % ring_len;
        }
        while (c != d) {
            const int64_t k = lost[static_cast<size_t>(c)];
            c = (c + 1) % ring_len;
            int64_t best = -1;
            int64_t least = INF;
            const int8_t sk = side[static_cast<size_t>(k)];
            for (int64_t e = 0; e < 4; ++e) {
                const int64_t j = near[k * 4 + e];
                if (j < 0 || side[static_cast<size_t>(j)] != sk || up[static_cast<size_t>(j)] < 0) continue;
                const int64_t ce = (sk == 1) ? cap[j * 4 + back[k * 4 + e]] : cap[k * 4 + e];
                if (ce == 0) continue;
                int64_t u = j;
                int64_t x = 0;
                while (true) {
                    if (seen[static_cast<size_t>(u)] == now) {
                        x += far[static_cast<size_t>(u)];
                        break;
                    }
                    x += 1;
                    if (up[static_cast<size_t>(u)] == TOP) {
                        seen[static_cast<size_t>(u)] = now;
                        far[static_cast<size_t>(u)] = 1;
                        break;
                    }
                    if (up[static_cast<size_t>(u)] == LOST) {
                        x = INF;
                        break;
                    }
                    u = near[u * 4 + up[static_cast<size_t>(u)]];
                }
                if (x < INF) {
                    if (x < least) {
                        best = e;
                        least = x;
                    }
                    u = j;
                    while (seen[static_cast<size_t>(u)] != now) {
                        seen[static_cast<size_t>(u)] = now;
                        far[static_cast<size_t>(u)] = x;
                        x -= 1;
                        u = near[u * 4 + up[static_cast<size_t>(u)]];
                    }
                }
            }
            if (best >= 0) {
                up[static_cast<size_t>(k)] = best;
                seen[static_cast<size_t>(k)] = now;
                far[static_cast<size_t>(k)] = least + 1;
                continue;
            }
            for (int64_t e = 0; e < 4; ++e) {
                const int64_t j = near[k * 4 + e];
                if (j < 0 || side[static_cast<size_t>(j)] != sk || up[static_cast<size_t>(j)] < 0) continue;
                const int64_t ce = (sk == 1) ? cap[j * 4 + back[k * 4 + e]] : cap[k * 4 + e];
                if (ce != 0 && !waits[static_cast<size_t>(j)]) {
                    wait[static_cast<size_t>(b)] = j;
                    b = (b + 1) % ring_len;
                    waits[static_cast<size_t>(j)] = 1;
                }
                if (up[static_cast<size_t>(j)] < 4 && near[j * 4 + up[static_cast<size_t>(j)]] == k) {
                    up[static_cast<size_t>(j)] = LOST;
                    lost[static_cast<size_t>(d)] = j;
                    d = (d + 1) % ring_len;
                }
            }
            up[static_cast<size_t>(k)] = -1;
            side[static_cast<size_t>(k)] = 0;
        }
    }
    for (int64_t k = 0; k < n; ++k) {
        out_sink[k] = (side[static_cast<size_t>(k)] == 2);
    }
}

py::array_t<bool> stain_flow_cpp(ArrI64 end_arr, ArrI64 cap_arr, ArrI64 near_arr, ArrI64 back_arr) {
    const auto eb = end_arr.request();
    const auto cb = cap_arr.request();
    const auto nb = near_arr.request();
    const auto bb = back_arr.request();
    const int64_t n = static_cast<int64_t>(eb.size);
    std::vector<int64_t> end_v(static_cast<const int64_t*>(eb.ptr), static_cast<const int64_t*>(eb.ptr) + n);
    std::vector<int64_t> cap_v(static_cast<const int64_t*>(cb.ptr), static_cast<const int64_t*>(cb.ptr) + n * 4);
    const int64_t* near = static_cast<const int64_t*>(nb.ptr);
    const int64_t* back = static_cast<const int64_t*>(bb.ptr);

    py::array_t<bool> out_arr(static_cast<py::ssize_t>(n));
    bool* out = static_cast<bool*>(out_arr.request().ptr);
    {
        py::gil_scoped_release release;
        stain_flow_impl(n, end_v.data(), cap_v.data(), near, back, out);
    }
    return out_arr;
}

py::array_t<bool> stain_cut_cpp(ArrF64 cost_arr, ArrI64 lab_arr, int64_t new_lab, ArrI64 near_arr, ArrI64 back_arr) {
    const auto cb = cost_arr.request();
    const auto lb = lab_arr.request();
    const auto nb = near_arr.request();
    const auto bb = back_arr.request();
    const int64_t n = static_cast<int64_t>(cb.size);
    const double* cost = static_cast<const double*>(cb.ptr);
    const int64_t* lab = static_cast<const int64_t*>(lb.ptr);
    const int64_t* near = static_cast<const int64_t*>(nb.ptr);
    const int64_t* back = static_cast<const int64_t*>(bb.ptr);

    py::array_t<bool> out_arr(static_cast<py::ssize_t>(n));
    bool* out = static_cast<bool*>(out_arr.request().ptr);
    if (n <= 0) return out_arr;

    const double step = stain_step_cost();
    {
        py::gil_scoped_release release;
        std::vector<int64_t> state(static_cast<size_t>(n), -1);
        std::vector<double> low(cost, cost + n);
        std::vector<double> high(cost, cost + n);
        std::vector<int64_t> todo;
        todo.reserve(static_cast<size_t>(n) * 2);

        for (int64_t k = 0; k < n; ++k) {
            for (int64_t e = 0; e < 4; ++e) {
                const int64_t q = near[k * 4 + e];
                if (q >= 0) {
                    const double a = step * (static_cast<double>(lab[q] != new_lab) - static_cast<double>(lab[k] != lab[q]));
                    const double b = -step * static_cast<double>(lab[k] != new_lab);
                    low[static_cast<size_t>(k)] += std::min(a, b);
                    high[static_cast<size_t>(k)] += std::max(a, b);
                }
            }
            if (lab[k] == new_lab || low[static_cast<size_t>(k)] > 1e-9 || high[static_cast<size_t>(k)] < -1e-9) {
                todo.push_back(k);
            }
        }
        while (!todo.empty()) {
            const int64_t k = todo.back();
            todo.pop_back();
            if (state[static_cast<size_t>(k)] >= 0) continue;
            state[static_cast<size_t>(k)] = (lab[k] == new_lab || high[static_cast<size_t>(k)] < -1e-9) ? 1 : 0;
            for (int64_t e = 0; e < 4; ++e) {
                const int64_t q = near[k * 4 + e];
                if (q >= 0 && state[static_cast<size_t>(q)] < 0) {
                    const double a = step * (static_cast<double>(lab[k] != new_lab) - static_cast<double>(lab[k] != lab[q]));
                    const double b = -step * static_cast<double>(lab[q] != new_lab);
                    const double c = (state[static_cast<size_t>(k)] == 1) ? b : a;
                    low[static_cast<size_t>(q)] += c - std::min(a, b);
                    high[static_cast<size_t>(q)] += c - std::max(a, b);
                    if (low[static_cast<size_t>(q)] > 1e-9 || high[static_cast<size_t>(q)] < -1e-9) {
                        todo.push_back(q);
                    }
                }
            }
        }
        std::vector<double> u(static_cast<size_t>(n), 0.0);
        for (int64_t k = 0; k < n; ++k) {
            if (state[static_cast<size_t>(k)] < 0) {
                double uk = cost[k];
                for (int64_t e = 0; e < 4; ++e) {
                    const int64_t q = near[k * 4 + e];
                    if (q >= 0 && state[static_cast<size_t>(q)] >= 0) {
                        if (state[static_cast<size_t>(q)] == 1) {
                            uk += -step * static_cast<double>(lab[k] != new_lab);
                        } else {
                            uk += step * (static_cast<double>(lab[q] != new_lab) - static_cast<double>(lab[k] != lab[q]));
                        }
                    }
                }
                u[static_cast<size_t>(k)] = uk;
            }
        }
        std::vector<int64_t> cap(static_cast<size_t>(n * 4), 0);
        std::vector<int64_t> end(static_cast<size_t>(n), 0);
        bool any_open = false;
        for (int64_t p = 0; p < n; ++p) {
            if (state[static_cast<size_t>(p)] < 0) {
                any_open = true;
                for (int64_t e = 0; e < 4; ++e) {
                    const int64_t q = near[p * 4 + e];
                    if (q > p && state[static_cast<size_t>(q)] < 0) {
                        const double a = step * static_cast<double>(lab[p] != lab[q]);
                        const double b = step * static_cast<double>(lab[p] != new_lab);
                        const double c = step * static_cast<double>(lab[q] != new_lab);
                        u[static_cast<size_t>(p)] += c - a;
                        u[static_cast<size_t>(q)] -= c;
                        cap[static_cast<size_t>(p * 4 + e)] = static_cast<int64_t>(std::llrint((b + c - a) * 1e6));
                    }
                }
            }
        }
        if (any_open) {
            for (int64_t p = 0; p < n; ++p) {
                if (state[static_cast<size_t>(p)] < 0) {
                    end[static_cast<size_t>(p)] = static_cast<int64_t>(std::llrint(u[static_cast<size_t>(p)] * 1e6));
                }
            }
            std::unique_ptr<bool[]> take(new bool[static_cast<size_t>(n)]);
            stain_flow_impl(n, end.data(), cap.data(), near, back, take.get());
            for (int64_t p = 0; p < n; ++p) {
                out[p] = (state[static_cast<size_t>(p)] < 0) ? take[static_cast<size_t>(p)] : (state[static_cast<size_t>(p)] == 1);
            }
        } else {
            for (int64_t p = 0; p < n; ++p) {
                out[p] = (state[static_cast<size_t>(p)] == 1);
            }
        }
    }
    return out_arr;
}

py::array_t<float> stain_from_others_cpp(
    ArrF32 v_arr, ArrI64 g_arr, ArrI64 start_arr,
    ArrF64 r_arr, ArrF64 C_arr, ArrF64 N_arr,
    double t2, int n_threads
) {
    const auto vb = v_arr.request();
    const auto gb = g_arr.request();
    const auto sb = start_arr.request();
    const auto rb = r_arr.request();
    const auto cb = C_arr.request();
    const auto nb = N_arr.request();

    const int64_t n_tx = static_cast<int64_t>(vb.size);
    const int64_t m = static_cast<int64_t>(sb.size) - 1;
    const int64_t G = static_cast<int64_t>(nb.size);

    const float* v = static_cast<const float*>(vb.ptr);
    const int64_t* g = static_cast<const int64_t*>(gb.ptr);
    const int64_t* start = static_cast<const int64_t*>(sb.ptr);
    const double* r = static_cast<const double*>(rb.ptr);
    const double* C = static_cast<const double*>(cb.ptr);
    const double* N = static_cast<const double*>(nb.ptr);

    py::array_t<float> out_arr(static_cast<py::ssize_t>(n_tx));
    float* w = static_cast<float*>(out_arr.request().ptr);
    std::memset(w, 0, static_cast<size_t>(n_tx) * sizeof(float));
    if (m <= 0 || n_tx <= 0 || G <= 0) return out_arr;

    const int nt = clamp_threads(n_threads);
    (void)nt;
    {
        py::gil_scoped_release release;
        dynamic_pool(nt, m, [&](std::atomic<int64_t>& next_k) {
            std::vector<double> s(static_cast<size_t>(G), 0.0);
            std::vector<double> c(static_cast<size_t>(G), 0.0);
            for (int64_t k = next_k.fetch_add(1, std::memory_order_relaxed); k < m; k = next_k.fetch_add(1, std::memory_order_relaxed)) {
                const double rk = r[k];
                const double rk2 = rk * rk;
                const int64_t s0 = start[k];
                const int64_t s1 = start[k + 1];
                for (int64_t t = s0; t < s1; ++t) {
                    const int64_t gt = g[t];
                    s[static_cast<size_t>(gt)] += rk * static_cast<double>(v[t]);
                    c[static_cast<size_t>(gt)] += rk2;
                }
                for (int64_t t = s0; t < s1; ++t) {
                    const int64_t gt = g[t];
                    const double nt_val = N[gt] - c[static_cast<size_t>(gt)];
                    if (nt_val > 1e-9) {
                        w[t] = static_cast<float>(
                            ((C[gt] - s[static_cast<size_t>(gt)]) / nt_val) * (t2 / (t2 + 1.0 / nt_val))
                        );
                    }
                }
                for (int64_t t = s0; t < s1; ++t) {
                    const int64_t gt = g[t];
                    s[static_cast<size_t>(gt)] = 0.0;
                    c[static_cast<size_t>(gt)] = 0.0;
                }
            }
        });
    }
    return out_arr;
}

py::array_t<float> stain_under_cpp(
    ArrF32 K_arr, ArrF64 Y_arr, ArrF64 Z_arr, ArrF64 mid_arr, double half,
    ArrF64 maps_arr, ArrI64 lab_arr, ArrI64 square_arr, ArrBool use_arr,
    int n_threads
) {
    const auto kb = K_arr.request();
    const auto yb = Y_arr.request();
    const auto zb = Z_arr.request();
    const auto mb = mid_arr.request();
    const auto mpb = maps_arr.request();
    const auto lb = lab_arr.request();
    const auto sqb = square_arr.request();
    const auto ub = use_arr.request();

    const int64_t kh = static_cast<int64_t>(kb.shape[0]);
    const int64_t kw = static_cast<int64_t>(kb.shape[1]);
    const int64_t n = static_cast<int64_t>(yb.shape[0]);

    const float* K = static_cast<const float*>(kb.ptr);
    const double* Y = static_cast<const double*>(yb.ptr);
    const double* Z = static_cast<const double*>(zb.ptr);
    const double* mid = static_cast<const double*>(mb.ptr);
    const double* maps = static_cast<const double*>(mpb.ptr);
    const int64_t* lab = static_cast<const int64_t*>(lb.ptr);
    const int64_t* square = static_cast<const int64_t*>(sqb.ptr);
    const bool* use = static_cast<const bool*>(ub.ptr);

    py::array_t<float> out_arr(static_cast<py::ssize_t>(n));
    float* out = static_cast<float*>(out_arr.request().ptr);
    std::memset(out, 0, static_cast<size_t>(n) * sizeof(float));
    if (n <= 0 || kh < 2 || kw < 2) return out_arr;

    const double mid0 = mid[0];
    const double mid1 = mid[1];
    const double inv_half = 1.0 / half;
    const int nt = clamp_threads(n_threads);
    (void)nt;
    {
        py::gil_scoped_release release;
        slices(nt, 0, n, [&](int64_t t_lo, int64_t t_hi) {
        for (int64_t t = t_lo; t < t_hi; ++t) {
            const int64_t k = square[t];
            if (!use[k]) continue;
            const double* A = maps + lab[k] * 6;
            const double e = (Y[2 * t] - mid0) * inv_half;
            const double f = (Y[2 * t + 1] - mid1) * inv_half;
            const double ii = Z[2 * t] - 0.5 - (A[0] + e * A[2] + f * A[4]);
            const double jj = Z[2 * t + 1] - 0.5 - (A[1] + e * A[3] + f * A[5]);
            const int64_t p = static_cast<int64_t>(std::floor(ii));
            const int64_t q = static_cast<int64_t>(std::floor(jj));
            if (p >= 0 && p < kh - 1 && q >= 0 && q < kw - 1) {
                const double u = ii - static_cast<double>(p);
                const double v = jj - static_cast<double>(q);
                const double k00 = static_cast<double>(K[p * kw + q]);
                const double k01 = static_cast<double>(K[p * kw + q + 1]);
                const double k10 = static_cast<double>(K[(p + 1) * kw + q]);
                const double k11 = static_cast<double>(K[(p + 1) * kw + q + 1]);
                out[t] = static_cast<float>(
                    (1.0 - u) * ((1.0 - v) * k00 + v * k01) + u * ((1.0 - v) * k10 + v * k11)
                );
            }
        }
        });
    }
    return out_arr;
}

inline uint64_t stain_hash_cell(int64_t gx, int64_t gy) {
    uint64_t h = static_cast<uint64_t>(gx) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<uint64_t>(gy) * 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

py::array_t<int64_t> stain_nearest_alike_sparse_cpp(
    ArrF64 X_arr,
    ArrF64 u_arr,
    ArrI64 t_arr,
    ArrI64 name_arr,
    double reach,
    int n_threads
) {
    const auto xb = X_arr.request();
    const auto ub = u_arr.request();
    const auto tb = t_arr.request();
    const auto nb = name_arr.request();

    const int64_t N = static_cast<int64_t>(xb.shape[0]);
    const int64_t M = static_cast<int64_t>(tb.size);
    const double* X = static_cast<const double*>(xb.ptr);
    const double* u = static_cast<const double*>(ub.ptr);
    const int64_t* t = static_cast<const int64_t*>(tb.ptr);
    const int64_t* name = static_cast<const int64_t*>(nb.ptr);

    py::array_t<int64_t> out_arr(static_cast<py::ssize_t>(M));
    int64_t* out = static_cast<int64_t*>(out_arr.request().ptr);
    std::fill(out, out + M, static_cast<int64_t>(-1));
    if (N <= 0 || M <= 0 || !(reach > 0.0) || !std::isfinite(reach)) {
        return out_arr;
    }

    const int nt = clamp_threads(n_threads);
    (void)nt;
    {
        py::gil_scoped_release release;
        const double inv_reach = 1.0 / reach;
        const double reach2 = reach * reach;
        const double lim_u = 0.25 * reach2;

        // O(N) sparse hash grid mapping occupied (gx, gy) -> compact cell_id
        size_t cap = 1024;
        while (cap < static_cast<size_t>(N) / 4 && cap < (static_cast<size_t>(1) << 24)) {
            cap <<= 1;
        }
        std::vector<int64_t> ht(cap, -1);
        std::vector<int64_t> cell_gx;
        std::vector<int64_t> cell_gy;
        std::vector<int64_t> cell_cnt;
        cell_gx.reserve(cap / 2);
        cell_gy.reserve(cap / 2);
        cell_cnt.reserve(cap / 2);
        std::vector<int64_t> tx_cell(static_cast<size_t>(N), 0);

        auto rehash = [&](size_t new_cap) {
            std::vector<int64_t> new_ht(new_cap, -1);
            const size_t mask = new_cap - 1;
            const int64_t nc = static_cast<int64_t>(cell_gx.size());
            for (int64_t cid = 0; cid < nc; ++cid) {
                size_t pos = static_cast<size_t>(stain_hash_cell(cell_gx[static_cast<size_t>(cid)], cell_gy[static_cast<size_t>(cid)])) & mask;
                while (new_ht[pos] >= 0) {
                    pos = (pos + 1) & mask;
                }
                new_ht[pos] = cid;
            }
            ht.swap(new_ht);
            cap = new_cap;
        };

        int64_t min_gx = std::numeric_limits<int64_t>::max();
        int64_t max_gx = std::numeric_limits<int64_t>::min();
        int64_t min_gy = std::numeric_limits<int64_t>::max();
        int64_t max_gy = std::numeric_limits<int64_t>::min();
        constexpr double kMaxGridCoord = 4.5e18;  // well inside int64_t range with +/-1 margin
        for (int64_t p = 0; p < N; ++p) {
            const double fx = std::floor(X[2 * p] * inv_reach);
            const double fy = std::floor(X[2 * p + 1] * inv_reach);
            if (!std::isfinite(fx) || !std::isfinite(fy) || std::abs(fx) > kMaxGridCoord || std::abs(fy) > kMaxGridCoord) {
                throw std::invalid_argument("stain_nearest_alike_sparse: coordinate exceeds grid index bounds");
            }
            const int64_t gx = static_cast<int64_t>(fx);
            const int64_t gy = static_cast<int64_t>(fy);
            if (gx < min_gx) min_gx = gx;
            if (gx > max_gx) max_gx = gx;
            if (gy < min_gy) min_gy = gy;
            if (gy > max_gy) max_gy = gy;
            if (cell_gx.size() * 2 >= cap) {
                rehash(cap * 2);
            }
            const size_t mask = cap - 1;
            size_t pos = static_cast<size_t>(stain_hash_cell(gx, gy)) & mask;
            int64_t cid = -1;
            while (true) {
                const int64_t cur = ht[pos];
                if (cur < 0) {
                    cid = static_cast<int64_t>(cell_gx.size());
                    cell_gx.push_back(gx);
                    cell_gy.push_back(gy);
                    cell_cnt.push_back(1);
                    ht[pos] = cid;
                    break;
                }
                if (cell_gx[static_cast<size_t>(cur)] == gx && cell_gy[static_cast<size_t>(cur)] == gy) {
                    cid = cur;
                    cell_cnt[static_cast<size_t>(cur)] += 1;
                    break;
                }
                pos = (pos + 1) & mask;
            }
            tx_cell[static_cast<size_t>(p)] = cid;
        }

        const size_t n_cells = cell_gx.size();
        std::vector<int64_t> cell_start(n_cells + 1, 0);
        for (size_t cid = 0; cid < n_cells; ++cid) {
            cell_start[cid + 1] = cell_start[cid] + cell_cnt[cid];
        }
        std::vector<int64_t> at = cell_start;
        std::vector<int64_t> order(static_cast<size_t>(N), 0);
        for (int64_t p = 0; p < N; ++p) {
            const size_t cid = static_cast<size_t>(tx_cell[static_cast<size_t>(p)]);
            order[static_cast<size_t>(at[cid]++)] = p;
        }
        tx_cell.clear();
        tx_cell.shrink_to_fit();
        at.clear();
        at.shrink_to_fit();
        cell_cnt.clear();
        cell_cnt.shrink_to_fit();

        const size_t mask = cap - 1;
        auto lookup_cell = [&](int64_t gx, int64_t gy) -> int64_t {
            size_t pos = static_cast<size_t>(stain_hash_cell(gx, gy)) & mask;
            while (true) {
                const int64_t cur = ht[pos];
                if (cur < 0) return -1;
                if (cell_gx[static_cast<size_t>(cur)] == gx && cell_gy[static_cast<size_t>(cur)] == gy) {
                    return cur;
                }
                pos = (pos + 1) & mask;
            }
        };

        const double lo_gx = static_cast<double>(min_gx) - 1.0;
        const double hi_gx = static_cast<double>(max_gx) + 1.0;
        const double lo_gy = static_cast<double>(min_gy) - 1.0;
        const double hi_gy = static_cast<double>(max_gy) + 1.0;
        slices(nt, 0, M, [&](int64_t q_lo, int64_t q_hi) {
        for (int64_t q = q_lo; q < q_hi; ++q) {
            const int64_t k = t[q];
            const double ukx = u[2 * k];
            const double uky = u[2 * k + 1];
            const double x = X[2 * k] - ukx;
            const double y = X[2 * k + 1] - uky;
            const double fx = std::floor(x * inv_reach);
            const double fy = std::floor(y * inv_reach);
            if (!std::isfinite(fx) || !std::isfinite(fy) || fx < lo_gx || fx > hi_gx || fy < lo_gy || fy > hi_gy) {
                out[q] = -1;
                continue;
            }
            const int64_t gi = static_cast<int64_t>(fx);
            const int64_t gj = static_cast<int64_t>(fy);
            double best = reach2;
            int64_t o = -1;
            for (int64_t da = -1; da <= 1; ++da) {
                for (int64_t db = -1; db <= 1; ++db) {
                    const int64_t cid = lookup_cell(gi + da, gj + db);
                    if (cid < 0) continue;
                    const int64_t s0 = cell_start[static_cast<size_t>(cid)];
                    const int64_t s1 = cell_start[static_cast<size_t>(cid + 1)];
                    for (int64_t s = s0; s < s1; ++s) {
                        const int64_t p = order[static_cast<size_t>(s)];
                        const double dx = X[2 * p] - x;
                        const double dy = X[2 * p + 1] - y;
                        const double d = dx * dx + dy * dy;
                        if (d > best) continue;
                        const double dux = u[2 * p] - ukx;
                        const double duy = u[2 * p + 1] - uky;
                        if (dux * dux + duy * duy >= lim_u) continue;
                        bool take_p = (d < best || o < 0);
                        if (!take_p) {
                            const double px = X[2 * p];
                            const double ox = X[2 * o];
                            if (px != ox) {
                                take_p = (px < ox);
                            } else {
                                const double py_v = X[2 * p + 1];
                                const double oy_v = X[2 * o + 1];
                                if (py_v != oy_v) {
                                    take_p = (py_v < oy_v);
                                } else {
                                    take_p = (name[p] < name[o]);
                                }
                            }
                        }
                        if (take_p) {
                            best = d;
                            o = p;
                        }
                    }
                }
            }
            out[q] = o;
        }
        });
    }
    return out_arr;
}


}  // namespace


PYBIND11_MODULE(_stain, m) {
    m.def("stain_sorted", &stain_sorted_cpp);
    m.def("stain_taps", &stain_taps_cpp);
    m.def("stain_profile", &stain_profile_cpp);
    m.def("stain_divide", &stain_divide_cpp);
    m.def("stain_all_places", &stain_all_places_cpp);
    m.def("stain_evidence", &stain_evidence_impl);
    m.def("stain_listen", &stain_listen_cpp);
    m.def("stain_ask", &stain_ask_cpp);
    m.def("stain_beside", &stain_beside_cpp);
    m.def("stain_flow", &stain_flow_cpp);
    m.def("stain_cut", &stain_cut_cpp);
    m.def("stain_from_others", &stain_from_others_cpp);
    m.def("stain_under", &stain_under_cpp);
    m.def("stain_nearest_alike_sparse", &stain_nearest_alike_sparse_cpp);
}
