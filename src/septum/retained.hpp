// Order and geometry retained in the public call. No cross-call state.
namespace kept {
using ix=int64_t;
inline void expect(bool ok){if(!ok)throw std::invalid_argument("invalid geometry record");}
// Canonical order is the total tuple, with source row as a final stable tie.
py::array_t<ix> rows(const ArrF64& x,const ArrF64& y,const ArrF64& z,const ArrI32& g,
                     const ArrF64& f,const ArrF64& u,const ArrF64& v,const ArrF64& r,
                     const ArrI32& prior,const ArrF64& w,int nt){
    const ix n=x.size(),m=f.size();
    expect(y.size()==n&&z.size()==n&&g.size()==n&&prior.size()==n&&w.size()==n&&u.size()==m&&v.size()==m&&r.size()==m);
    py::array_t<ix> result(n);
    const double *a=x.data(),*b=y.data(),*c=z.data(),*F=f.data(),*U=u.data(),*V=v.data(),*R=r.data(),*W=w.data();
    const auto *h=g.data(),*p=prior.data();auto *out=result.mutable_data();
    auto before=[&](ix i,ix j){
        if(a[i]!=a[j])return a[i]<a[j];
        if(b[i]!=b[j])return b[i]<b[j];
        if(c[i]!=c[j])return c[i]<c[j];
        const auto q=h[i],s=h[j];
        if(F[q]!=F[s])return F[q]<F[s];
        if(U[q]!=U[s])return U[q]<U[s];
        if(V[q]!=V[s])return V[q]<V[s];
        if(R[q]!=R[s])return R[q]<R[s];
        if(p[i]!=p[j])return p[i]<p[j];
        if(W[i]!=W[j])return W[i]<W[j];
        return i<j;
    };
    {
        py::gil_scoped_release release;
        for(ix i=0;i<m;++i)expect(std::isfinite(F[i])&&std::isfinite(U[i])&&std::isfinite(V[i])&&std::isfinite(R[i]));
        const auto hw=std::thread::hardware_concurrency();
        ix parts=std::max<ix>(1,std::min<ix>({nt,n,hw?ix(hw):ix(nt)}));
        auto split=[&](ix i){return std::min(i,parts)*n/parts;};
        slices(nt,0,parts,[&](ix lo,ix hi){
            for(ix s=lo;s<hi;++s){
                const ix left=split(s),right=split(s+1);
                for(ix i=left;i<right;++i){
                    expect(h[i]>=0&&h[i]<m&&std::isfinite(a[i])&&std::isfinite(b[i])&&std::isfinite(c[i])&&std::isfinite(W[i]));
                    out[i]=i;
                }
                std::sort(out+left,out+right,before);
            }
        });
        for(ix k=1;k<parts;k*=2){
            slices(nt,0,(parts+2*k-1)/(2*k),[&](ix lo,ix hi){
                for(ix j=lo;j<hi;++j){
                    const ix first=j*(2*k);
                    if(first+k<parts)std::inplace_merge(out+split(first),out+split(first+k),out+split(first+2*k),before);
                }
            });
        }
    }
    return result;
}

// Valid clipped surfaces are entirely stationary. On an insertion only
// that slot is new. After a merge the next reference projection must be
// global, and must not occur until the original algorithm requests it.
class Surface {
    ArrF64 pts,means,hx,hy;ArrI64 span;ArrBool valid;
    const double *p,*q,*x,*y;const int64_t* off;const bool *live;
public:
    ix n,d,b;
    Surface(ArrF64 P,ArrF64 M,ArrI64 I,ArrF64 X,ArrF64 Y,ArrBool V):pts(P),means(M),hx(X),hy(Y),span(I),valid(V){
        expect(pts.ndim()==2&&means.ndim()==2);n=pts.shape(0);d=pts.shape(1);b=means.shape(0);
        expect((d==2||d==3)&&d==means.shape(1)&&span.size()==b+1&&valid.size()==b&&hx.size()==hy.size());
        p=pts.data();q=means.data();x=hx.data();y=hy.data();off=span.data();live=valid.data();
        for(ix i=0;i<b;++i)expect(off[i]>=0&&off[i]<=off[i+1]&&off[i+1]<=hx.size());
    }
    inline void update(ix i,ix label,double& score)const noexcept {
        if(label<=0||label>b||!live[label-1])return;
        const ix start=off[label-1],end=off[label];if(end-start<2)return;
        const double xx=p[d*i],yy=p[d*i+1];bool inside=end-start>=3;
        double low=std::numeric_limits<double>::infinity();
        for(ix h=start;h<end;++h){
            const auto s=(h+1==end?start:h+1);
            if(inside&&cross2d(x[h],y[h],x[s],y[s],xx,yy)<0.)inside=false;
            low=std::min(low,pt_seg_dist2(xx,yy,x[h],y[h],x[s],y[s]));
        }
        const double in=inside?0.:std::sqrt(std::max(low,0.));
        const double dz=d==3?std::abs(p[d*i+2]-q[d*(label-1)+2]):0.;
        score=dz>0.?std::hypot(in,dz):in;
    }
    void apply(ArrI32 choices,ArrF64Mut distance,ArrBool known,int nt)const{
        expect(choices.ndim()==2&&choices.shape(0)==n&&distance.size()==choices.size()&&known.size()==choices.size());
        const auto k=choices.shape(1);const auto* c=choices.data();auto *r=distance.mutable_data();const bool* h=known.data();
        py::gil_scoped_release release;
        slices(nt,0,n,[&](ix lo,ix hi){for(ix i=lo;i<hi;++i)for(ix e=i*k;e<i*k+k;++e)if(h[e])update(i,c[e],r[e]);});
    }
};
}
