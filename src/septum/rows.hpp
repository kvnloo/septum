// Canonical dictionaries and final scatter. A row in the full input has a
// stable position, a coalesced row and one returned result. There is no
// floating-point parallel reduction across the entries of a group.
namespace record {
using id=int64_t;
using rank=int32_t;
void expect(bool ok){if(!ok)throw std::invalid_argument("invalid row correspondence");}

py::array_t<rank> genes(const ColumnI64& input){
    const id n=input.size();Column<id> at(input,n);
    expect(n<INT32_MAX);
    py::array_t<rank> output(n);auto* dst=output.mutable_data();
    {
        py::gil_scoped_release release;
        std::unordered_map<id,rank> dict;std::vector<id> values;
        for(id j=0;j<n;++j){
            const id c=at[j];expect(c>=0);
            auto it=dict.try_emplace(c,rank(values.size()));
            if(it.second)values.push_back(c);
            dst[j]=it.first->second;
        }
        std::vector<rank> table(values.size());
        std::sort(values.begin(),values.end());
        for(size_t j=0;j<values.size();++j)table[dict.at(values[j])]=rank(j);
        for(id j=0;j<n;++j)dst[j]=table[dst[j]];
    }
    return output;
}

py::tuple priors(const ColumnI64& labels,const ColumnF64& x_arr,const ColumnF64& y_arr,
                 const ColumnF64& z_arr,const ColumnF64& w_arr,double eps){
    const id n=labels.size();Column<id> at(labels,n);
    Column<double> x(x_arr,n),y(y_arr,n),z(z_arr,n),w(w_arr,n);
    expect(n<INT32_MAX&&eps>0.);
    struct Sum{id label;double x,y,z,w;rank slot;};
    py::array_t<rank> index(n);rank* dst=index.mutable_data();std::vector<Sum> live;
    {
        py::gil_scoped_release release;
        std::unordered_map<id,rank> dict;
        for(id j=0;j<n;++j){
            const id c=at[j];expect(c>=0);
            if(!c){dst[j]=0;continue;}
            auto it=dict.try_emplace(c,rank(live.size()));
            if(it.second)live.push_back(Sum{c,0.,0.,0.,0.,it.first->second});
            Sum& a=live[it.first->second];dst[j]=a.slot+1;
            const double u=w[j];a.w+=u;a.x+=u*x[j];a.y+=u*y[j];a.z+=u*z[j];
        }
        for(auto& a:live){
            double d=std::max(a.w,eps);a.x/=d;a.y/=d;a.z/=d;
            expect(std::isfinite(a.w)&&std::isfinite(a.x)&&std::isfinite(a.y)&&std::isfinite(a.z));
        }
        std::sort(live.begin(),live.end(),[](const Sum& a,const Sum& b){
            if(a.x!=b.x)return a.x<b.x;
            if(a.y!=b.y)return a.y<b.y;
            if(a.z!=b.z)return a.z<b.z;
            if(a.w!=b.w)return a.w>b.w;
            return a.label<b.label;
        });
    }
    py::array_t<id> original(live.size());id* raw=original.mutable_data();
    {
        py::gil_scoped_release release;
        std::vector<rank> table(live.size()+1,0);
        for(size_t j=0;j<live.size();++j){table[live[j].slot+1]=rank(j+1);raw[j]=live[j].label;}
        for(id j=0;j<n;++j)dst[j]=table[dst[j]];
    }
    return py::make_tuple(index,id(live.size()),original);
}

py::tuple restore(const ColumnI64& labels,const ColumnF64& posterior,const ColumnF64& fallback,
                  const ColumnF64& weight,const ColumnI64& order,const ColumnI64& prior,
                  const ColumnI64& inverse,id cells,double anchored,double discovered,bool preserve){
    const id n=labels.size(),nn=order.size(),p=prior.size();
    Column<id> l(labels,n),dest(order,nn),pr(prior,p),inv(inverse,inverse.size());
    Column<double> post(posterior,n),bg(fallback,n),w(weight,n);
    const bool repeated=inverse.size()!=0;
    expect(n>0&&n<=nn&&nn<INT32_MAX&&cells>=p&&cells<INT32_MAX&&
           (repeated?inverse.size()==nn:n==nn)&&anchored>0.&&discovered>0.);
    py::array_t<id> returned(nn);py::array_t<double> s(nn),b(nn);
    auto* out=returned.mutable_data();auto* scores=s.mutable_data();auto* ambient=b.mutable_data();
    id left=0;
    {
        py::gil_scoped_release release;
        std::vector<double> mass(cells+1,0.);
        std::vector<id> remap(cells+1,0);
        for(id i=0;i<n;++i){
            auto label=l[i];expect(0<=label&&label<=cells);
            if(label){mass[label]+=w[i];remap[label]=1;}
        }
        bool any=false;id fresh=0;
        for(id k=1;k<=cells;++k){
            if(!remap[k])continue;
            any=true;
            if(!(mass[k]>=(k<=p?anchored:discovered))){remap[k]=0;continue;}
            ++left;
            if(!preserve)remap[k]=left;
            else if(k<=p){remap[k]=pr[k-1];expect(remap[k]>0);}
            else remap[k]=-(++fresh);
        }
        std::fill(out,out+nn,std::numeric_limits<id>::min());
        for(id i=0;i<nn;++i){
            const id k=repeated?inv[i]:i,j=dest[i];
            expect(0<=k&&k<n&&0<=j&&j<nn&&out[j]==std::numeric_limits<id>::min());
            const id raw=l[k],label=remap[raw];out[j]=label;
            ambient[j]=std::clamp(bg[k],0.,1.);
            scores[j]=(!any||(raw>0&&label==0))?ambient[j]:std::clamp(post[k],0.,1.);
        }
    }
    return py::make_tuple(returned,s,b,left);
}
} // namespace record
