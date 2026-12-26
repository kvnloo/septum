// All workers belong to one segmentation call (shared septum_mt::Team).
// No global pool, no dormant threads across calls.
namespace flow {
using septum_mt::Team;

using i64=int64_t;
using i32=int32_t;
using u16=uint16_t;
using byte=uint8_t;

inline void require(bool ok,const char* why){if(!ok) throw std::invalid_argument(why);}
template<class A> void fixed(const A& a,std::initializer_list<i64> dims){
    require(a.ndim()==static_cast<i64>(dims.size()),"unexpected array rank");
    int j=0;for(auto n:dims) require(a.shape(j++)==n,"incompatible array extent");
    require(reinterpret_cast<uintptr_t>(a.data())%alignof(typename A::value_type)==0,"unaligned state");
}

// The ranked graph never changes throughout the outer loop. The ordered
// density kernels and their normalization are computed once. The mutable
// distance matrix is internal solver scratch, not caller data. Each edge
// distance that can be needed to propagate a surface is reconstructible from
// final coordinates or has an exact exception stored in the corresponding row.
class Engine {
    Team team;
    ArrF64 coords,w;
    const double* xy;
    ArrI32 prior,g;
    ArrF64Mut kw;
    i64 n,d,k,kp,lim,cells,genes;
    std::vector<int16_t> offsets;
    std::vector<i32> wide;
    std::vector<i64> special;
    std::vector<double> ds0, norm;

    inline i64 neighbor(i64 i,i64 e) const noexcept {
        return wide.empty()?i+offsets[e]:wide[e];
    }
    inline double metric(i64 i,i64 j)const noexcept {
        const double* x=xy;
        const double u=x[d*i]-x[d*j],v=x[d*i+1]-x[d*j+1];
        double a=u*u+v*v;
        if(d==3){const double z=x[d*i+2]-x[d*j+2];a+=z*z;}
        return std::sqrt(a);
    }
    inline double distance(i64 i,i64 j,i64 r) const noexcept {
        return special.empty()||special[i]<0?metric(i,j):ds0[special[i]+r];
    }
public:
    Engine(ArrF64 points,ArrI32 seq,ArrF64 distances,ArrF64 weights,ArrI32 ids,ArrI32 codes,
           double h,i64 candidates,i64 n_cells,i64 n_genes,int nt,bool consume_distances=false)
    :team(nt),coords(points),w(weights),prior(ids),g(codes),k(candidates),cells(n_cells),genes(n_genes) {
        require(coords.ndim()==2 && seq.ndim()==2,"expected contiguous geometry and edges");
        n=coords.shape(0);d=coords.shape(1);kp=seq.shape(1);lim=std::min<i64>(kp,13);
        require(n>0 && n<=INT32_MAX && (d==2||d==3) && kp>0 && kp<=n && h>0,"invalid geometry");
        require(k>0 && k<=32 && cells>0 && cells<=INT32_MAX && genes>0 && genes<=INT32_MAX,"invalid state dimensions");
        fixed(coords,{n,d});fixed(seq,{n,kp});fixed(distances,{n,kp});fixed(w,{n});fixed(prior,{n});fixed(g,{n});
        const bool is_w = (distances.flags() & py::detail::npy_api::NPY_ARRAY_WRITEABLE_) != 0;
        if (consume_distances && is_w) {
            kw = py::reinterpret_borrow<ArrF64Mut>(distances);
        } else {
            kw = ArrF64Mut({n, kp});
            std::copy_n(distances.data(), n * kp, kw.mutable_data());
        }
        xy=coords.data();const auto* nn=seq.data();auto* weight=kw.mutable_data();
        const double inv=0.5/(h*h);
        py::gil_scoped_release release;
        offsets.resize(n*kp);norm.resize(n);
        std::atomic<bool> overflow{false};
        // Check representability before overwriting any distances. Distances
        // are used only by the geodesic update, never after its first 13 ranks.
        special.resize(n,-1);
        team.each(n,[&](i64 a,i64 b,int){
            for(i64 i=a;i<b;++i){
                require(g.data()[i]>=0 && g.data()[i]<genes && prior.data()[i]>=0 && prior.data()[i]<=cells,"invalid node code");
                for(i64 q=0;q<kp;++q) {
                    const auto e=i*kp+q;const i64 j=nn[e];
                    require(j>=0 && j<n,"invalid target");
                    const i64 delta=j-i;
                    if(delta<INT16_MIN||delta>INT16_MAX) overflow.store(true,std::memory_order_relaxed);
                    else offsets[e]=static_cast<int16_t>(delta);
                    if(q<lim && metric(i,j)!=weight[e]) special[i]=0;
                }
            }
        });
        if(overflow.load()){wide.assign(nn,nn+n*kp);std::vector<int16_t>().swap(offsets);}
        i64 count=0;for(auto& j:special) if(j==0) {j=count;count+=lim;}
        if(!count) std::vector<i64>().swap(special);
        ds0.resize(count);
        team.each(n,[&](i64 a,i64 b,int){
            for(i64 i=a;i<b;++i){
                double z=0.0;
                if(!special.empty() && special[i]>=0) std::copy_n(weight+i*kp,lim,ds0.data()+special[i]);
                for(i64 q=0;q<kp;++q){
                    const i64 e=i*kp+q,j=nn[e];
                    if(j==i){weight[e]=0.0;continue;}
                    const double dd=weight[e];
                    weight[e]=w.data()[j]*std::exp(-dd*dd*inv);
                    z+=weight[e];
                }
                norm[i]=z;
            }
        });
    }
    py::array_t<i32> adjacent(i64 m)const {
        require(m>=0 && m<=kp,"invalid rank");
        py::array_t<i32> out({n,m});auto* p=out.mutable_data();
        for(i64 i=0;i<n;++i)for(i64 j=0;j<m;++j) p[i*m+j]=static_cast<i32>(neighbor(i,i*kp+j));
        return out;
    }

    // A transition reads other rows solely through their dominant state. Freeze
    // those witnesses before any overwrite. Every store after the barrier is
    // local; a replaced slot cannot revert (the new owner is active and its
    // insertion weight is at least the strict replacement limit).
    bool refresh(ArrI32Mut c,ArrF64Mut surf,ArrBoolMut known,ArrF64Mut posterior,ArrBool active,const kept::Surface* shell) {
        if(shell)require(shell->n==n,"wrong number of hull coordinates");
        fixed(c,{n,k});fixed(surf,{n,k});fixed(known,{n,k});fixed(posterior,{n,k});fixed(active,{cells});
        auto* cand=c.mutable_data();auto* ds=surf.mutable_data();auto* hs=known.mutable_data();
        auto* p=posterior.mutable_data();auto* on=active.data();auto* anchor=prior.data();
        struct Dominant {double p,d; i32 id; bool boundary;};
        py::gil_scoped_release release;
        std::vector<Dominant> best(n);
        team.each(n,[&](i64 lo,i64 hi,int){
            for(i64 i=lo;i<hi;++i){
                double bp=0; i64 e=-1;
                for(i64 t=i*k;t<i*k+k;++t){
                    const i32 cell=cand[t];require(cell>=0 && cell<=cells,"invalid candidate");
                    if(cell && on[cell-1] && p[t]>bp){bp=p[t];e=t;}
                }
                if(e>=0 && bp>=0.25) best[i]={bp,ds[e],cand[e],hs[e]};
            }
        });
        std::vector<byte> updated(team.size());
        team.each(n,[&](i64 lo,i64 hi,int tid){
            bool changed=false;
            for(i64 i=lo;i<hi;++i){
                const i64 offset=i*k;
                double cost[32];
                i64 worst=-1;double minimum=0.05;
                for(i64 s=0;s<k;++s){
                    const i64 t=offset+s;const i32 x=cand[t];
                    if(x>0 && on[x-1]) {cost[s]=p[t];if(x==anchor[i]) continue;}
                    else {
                        if(x>0) changed=true;
                        cand[t]=0;ds[t]=kHuge;hs[t]=false;p[t]=0.0;cost[s]=-1.0;
                    }
                    if(cost[s]<minimum){minimum=cost[s];worst=s;}
                }
                i32 last=0;
                for(i64 q=0;q<lim && worst>=0;++q) {
                    const i64 j=neighbor(i,i*kp+q);
                    if(i==j) continue;
                    const auto& b=best[j];
                    if(!b.id || b.id==last) continue;
                    last=b.id;
                    if(std::find(cand+offset,cand+offset+k,b.id)!=cand+offset+k) continue;
                    changed=true;last=0;
                    const i64 t=offset+worst;
                    cand[t]=b.id;p[t]=0.0;
                    hs[t]=b.boundary && b.d<1e8;
                    ds[t]=hs[t]?b.d+distance(i,j,q):kHuge;
                    if(shell&&hs[t])shell->update(i,b.id,ds[t]);
                    cost[worst]=b.p*0.2;
                    worst=-1;minimum=0.05;
                    for(i64 s=0;s<k;++s){
                        if(anchor[i]>0 && cand[offset+s]==anchor[i]) continue;
                        if(cost[s]<minimum){minimum=cost[s];worst=s;}
                    }
                }
            }
            updated[tid]=changed;
        });
        return std::find(updated.begin(),updated.end(),true)!=updated.end();
    }

    // Grouped evidence in transcript and slot order, equivalent to a stable
    // cell/gene sort. The dense scratch is legal only when it fits in fewer
    // entries than the original cell-incident slot vector.
    py::tuple histogram(ArrI32 cand,ArrF64 post) {
        fixed(cand,{n,k});fixed(post,{n,k});
        if(cells>n*k/genes){
            auto [a,b,x]=build_cell_gene_csr(cand,post,g,w,cells,team.size());
            return py::make_tuple(a,b,x);
        }
        const auto* c=cand.data();const auto* p=post.data();const auto* weights=w.data();const auto* code=g.data();
        py::array_t<i32> starts(cells+1);auto* ip=starts.mutable_data();
        std::vector<double> counts;
        {
            py::gil_scoped_release release;
            // All real contributions are nonnegative. A separate negative value
            // preserves structural zeros even if the first product underflows.
            counts.assign(cells*genes,-1.0);
            for(i64 i=0;i<n;++i){
                const auto gi=code[i];const double wi=weights[i];
                for(i64 t=i*k;t<i*k+k;++t){
                    if(c[t]>0 && p[t]>1.e-4){
                        require(c[t]<=cells && gi>=0 && gi<genes,"out-of-range expression slot");
                        auto& v=counts[(c[t]-1)*genes+gi];
                        const double z=wi*p[t];
                        if(v<0)v=z;else v+=z;
                    }
                }
            }
            team.each(cells,[&](i64 a,i64 b,int){
                for(i64 i=a;i<b;++i){i32 z=0;for(i64 j=i*genes;j<i*genes+genes;++j) z+=(counts[j]>=0);ip[i+1]=z;}
            });
            ip[0]=0;
            for(i64 i=0;i<cells;++i){
                require(ip[i+1]<=INT32_MAX-ip[i],"CSR row storage exceeds signed local address range");
                ip[i+1]+=ip[i];
            }
        }
        py::array_t<i32> cols(ip[cells]);py::array_t<double> values(ip[cells]);
        i32* out=cols.mutable_data();double* data=values.mutable_data();
        {
            py::gil_scoped_release release;
            team.each(cells,[&](i64 a,i64 b,int){
                for(i64 i=a;i<b;++i){
                    i64 t=ip[i];
                    for(i32 j=0;j<genes;++j){const auto v=counts[i*genes+j];if(v>=0){out[t]=j;data[t++]=v;}}
                }
            });
        }
        return py::make_tuple(starts,cols,values);
    }

    struct Best {double p[3];i32 c[3];};
    static void top(const i32* c,const double* p,int slots,Best& out) {
        // Ignore only values the existing KDE reader stops before. Higher
        // probability wins; equality keeps the first incident edge.
        for(int j=0;j<3 && j<slots;++j){
            int m=-1;double largest=1.e-4;
            for(int i=0;i<slots;++i){
                if(p[i]<=largest||!c[i]) continue;
                if((j && out.c[0]==c[i]) || (j==2 && out.c[1]==c[i]))continue;
                largest=p[i];m=i;
            }
            if(m<0)break;
            out.p[j]=p[m];out.c[j]=c[m];
        }
    }

    std::pair<py::array_t<double>, py::array_t<double>> logits(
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
        (void)n_threads;(void)kdefg_arr;(void)kdez_arr;
        require(cand_arr.ndim()==2 && phitype_arr.ndim()==2 && coords_arr.ndim()==2,"invalid model rank");
        fixed(cand_arr,{this->n,k});fixed(ds_arr,{this->n,k});fixed(pprev_arr,{this->n,k});
        fixed(coords_arr,{this->n,d});fixed(g_arr,{this->n});fixed(prior_arr,{this->n});fixed(w_arr,{this->n});
        fixed(lam_arr,{this->n});fixed(lam_bg_arr,{this->n});fixed(bf_gate_arr,{this->n});
        fixed(active_arr,{cells});fixed(logdet_arr,{cells});fixed(mu_arr,{cells,d});fixed(prec_arr,{cells,d,d});
        fixed(surf_eta_arr,{cells});fixed(surf_off_arr,{cells});fixed(surf_w_arr,{cells});fixed(surf_tau_arr,{cells});
        fixed(cell_mn_arr,{cells});fixed(cell_mc_arr,{cells});fixed(cell_zn_arr,{cells});fixed(cell_zc_arr,{cells});
        fixed(mnuc_g_arr,{genes});fixed(mcyto_g_arr,{genes});fixed(pbg_arr,{genes});fixed(pavg_arr,{genes});fixed(beta_g_arr,{genes});
        if(use_gene){
            auto t=phitype_arr.shape(0);
            fixed(qtype_arr,{cells,t});fixed(phitype_arr,{t,genes});
            fixed(indptr_arr,{cells+1});fixed(indices_arr,{indices_arr.size()});fixed(data_arr,{indices_arr.size()});
        }
        const int64_t n = this->n;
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
        {
            const auto* link=kw.data();const auto* kdez=norm.data();
            py::gil_scoped_release release;
            std::vector<Best> best;
            if(use_kde)best.resize(n);
            team.each(n,[&](i64 lo,i64 hi,int){
                for(i64 i=lo;i<hi;++i){
                    require(g[i]>=0 && g[i]<genes,"invalid gene");
                    for(i64 s=i*k;s<i*k+k;++s)require(cand[s]>=0 && cand[s]<=cells,"invalid cell");
                    if(use_kde) top(cand+i*k,pprev+i*k,static_cast<int>(k),best[i]);
                }
            });
            const bool dense=use_gene && cells<=n*k_cand/genes;
            std::vector<double> predicted,observed;
            if(dense){predicted.resize(cells*genes);observed.resize(cells*genes);}
            if(use_gene){
                const auto entries=indices_arr.size();
                team.each(cells,[&](i64 lo,i64 hi,int){
                    for(i64 c=lo;c<hi;++c){
                        const i64 a=indptr[c],b=indptr[c+1];
                        require(a>=0 && a<=b && b<=entries,"invalid CSR range");
                        for(i64 e=a;e<b;++e){
                            require(indices[e]>=0 && indices[e]<genes && (a==e||indices[e]>indices[e-1]),"not canonical CSR");
                            if(dense) observed[c*genes+indices[e]]=data[e];
                        }
                        if(!dense)continue;
                        double* m=predicted.data()+c*genes;
                        // Outer loop on type, not gene: each element keeps the
                        // left-to-right reduction while columns can be vectorized.
                        for(i64 t=0;t<k_types;++t){
                            const double q=qtype[c*k_types+t];const double* x=phitype+t*genes;
                            for(i64 j=0;j<genes;++j)m[j]+=q*x[j];
                        }
                    }
                });
            }
            std::vector<double> lbg(genes),la(genes),lc(genes);
            for(i64 j=0;j<genes;++j){
                lbg[j]=std::log(std::max(pbg[j],kEps));
                if(use_gene){
                    la[j]=std::log(std::max((pavg[j]*mnuc_g[j])/std::max(z_fg_n,kEps),kEps));
                    lc[j]=std::log(std::max((pavg[j]*mcyto_g[j])/std::max(z_fg_c,kEps),kEps));
                }
            }
            team.each(n,[&](i64 row_begin,i64 row_end,int){
                for(i64 i=row_begin;i<row_end;++i){
                    const auto* own=cand+i*k;
                    double support[32]={};
                    if(use_kde){
                        for(i64 e=i*kp;e<i*kp+kp;++e){
                            const auto j=neighbor(i,e);if(j==i)continue;
                            const auto& b=best[j];const double z=link[e];
                            for(int h=0;h<3 && b.c[h]>0;++h){
                                const auto at=std::find(own,own+k,b.c[h])-own;
                                if(at<k)support[at]+=z*b.p[h];
                            }
                        }
                    }
                    const int32_t gi = g[i];
                    const double wi = w[i];
                    const int32_t pi = prior[i];
                    const bool is_nuc = (pi > 0);
                    const double log_pbg=lbg[gi];
                    const double log_lam_hat = log_lam_med + r_dens * (std::log(std::max(lam[i], kEps)) - log_lam_med);
                    const double base_fg = (log_lam_hat - std::log(std::max(lam_bg_vec[i], kEps))) + bf_gate_vec[i];

                    const double kz = use_kde ? std::max(kdez[i], kEps) : 1.0;
                    const double alp_kde = kde_smooth * kz;
                    double kdefg_max = 0.0;
                    if (use_kde) {
                        const int64_t cb0 = i * k_cand;
                        for (int64_t s0 = 0; s0 < k_cand; ++s0) {
                            const int32_t c0 = cand[cb0 + s0];
                            if (c0 > 0 && active[c0 - 1] && support[s0] > kdefg_max) {
                                kdefg_max = support[s0];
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
                    const double log_pavg_c=is_nuc?la[gi]:lc[gi];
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
                            ? std::log((support[s] + alp_kde) / (kdefg_max + alp_kde))
                            : 0.0;

                        double term_gene = 0.0;
                        if (use_gene) {
                            double mu_cg,n_cg;
                            if(dense){
                                const i64 p=ci*genes+gi;mu_cg=predicted[p];n_cg=observed[p];
                            }else{
                                const auto* qc=qtype+ci*k_types;
                                mu_cg=0.;
                                for(i64 t=0;t<k_types;++t)mu_cg+=qc[t]*phitype[t*n_genes+gi];
                                n_cg=csr_lookup(indptr,indices,data,ci,gi);
                            }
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

    // Only entries of the price vector may change within the dual solve.
    // Retain every row whose incident prices are all bitwise unchanged.
    py::tuple balance(ArrF64 L0_arr,ArrF64 Lfg_arr,ArrI32 cand_arr,
          ArrF64 bcap_arr,ArrBool active_arr,double gamma,ArrF64 vinit_arr,
          bool has_vinit,int max_iter,double tol,ArrF64Mut out0,ArrF64Mut out,double damping) {
        fixed(L0_arr,{n});fixed(Lfg_arr,{n,k});fixed(cand_arr,{n,k});
        fixed(bcap_arr,{cells});fixed(active_arr,{cells});fixed(vinit_arr,{cells});
        fixed(out0,{n});fixed(out,{n,k});
        require(max_iter>0 && damping>0 && damping<=1,"invalid update");
        const i64 n_cells=cells,k_cand=k;
        const auto* L0=L0_arr.data();const auto* Lfg=Lfg_arr.data();
        const auto* cand=cand_arr.data();const auto* weights=w.data();
        const auto* bcap=bcap_arr.data();const auto* active=active_arr.data();
        auto* p0=out0.mutable_data();auto* p=out.mutable_data();
        py::array_t<double> v_arr(cells);auto* v=v_arr.mutable_data();
        py::array_t<i64> ids(n);auto* id=ids.mutable_data();
        std::vector<double> scratch;
        if(damping!=1)scratch.resize(n*(1+k));
        auto* P0=damping==1?p0:scratch.data();auto* Pfg=damping==1?p:scratch.data()+n;
        std::vector<byte> delta(cells+1,0);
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

        auto row_update = [&](bool first) {
            team.each(n,[&](i64 row_begin,i64 row_end,int){
                for (i64 i=row_begin;i<row_end;++i){
                    const i64 cb=i*k_cand;
                    if(!first){
                        unsigned changed=0;
                        for(i64 s=0;s<k_cand;++s) changed|=delta[cand[cb+s]];
                        if(!changed) continue;
                    }
                    double mx = L0[i];
                    for (int64_t s = 0; s < k_cand; ++s) {
                        const int32_t c = cand[cb + s];
                        if (first) require(c>=0 && c<=cells,"invalid candidate");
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
                row_update(it==0);
                if (gamma <= 1e-6 || n_cells == 0) break;
                std::fill(mass.begin(), mass.end(), 0.0);
                // Strictly sequential canonical-order reduction for exact 1t == Nt.
                for (int64_t i = 0; i < n; ++i) {
                    const double wi = weights[i];
                    const int64_t cb = i * k_cand;
                    for (int64_t s = 0; s < k_cand; ++s) {
                        const int32_t c = cand[cb + s];
                        if (c > 0) {
                            const double p = Pfg[cb + s];
                            if (p > 0.0) mass[static_cast<size_t>(c - 1)] += wi * p;
                        }
                    }
                }
                bool moved=false;
                double diff = 0.0;
                for (int64_t ci = 0; ci < n_cells; ++ci) {
                    if (!active[ci]) { v[ci] = kNegHuge; continue; }
                    const double lm = std::log(std::max(mass[static_cast<size_t>(ci)], 1e-30));
                    double vn = gamma * (v[ci] + log_b[static_cast<size_t>(ci)] - lm);
                    if (vn > 0.0) vn = 0.0;
                    const double dv = std::abs(vn - v[ci]);
                    if (dv > diff) diff = dv;
                    delta[ci+1]=std::memcmp(&vn,v+ci,sizeof(double))!=0;
                    moved|=delta[ci+1];
                    v[ci] = vn;
                }
                if (diff < tol) {
                    if(moved)row_update(false);
                    break;
                }
            }
            team.each(n,[&](i64 a,i64 b,int){
                for(i64 i=a;i<b;++i){
                    if(damping!=1) p0[i]=(1.-damping)*p0[i]+damping*P0[i];
                    double best=p0[i];i32 best_id=0;
                    for(i64 t=i*k;t<i*k+k;++t){
                        if(damping!=1)p[t]=(1.-damping)*p[t]+damping*Pfg[t];
                        const auto c=cand[t];
                        if(c>0 && (p[t]>best || (p[t]==best && c<best_id))){best_id=c;best=p[t];}
                    }
                    id[i]=best_id;
                }
            });
        }
        return py::make_tuple(ids,v_arr,n_it);
    }
};
} // namespace flow
