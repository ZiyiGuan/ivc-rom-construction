#pragma once
#include "quadratic.hpp"

// Middle wire groups only. Evaluate quartic representatives at seven
// projective points before the ternary difference transform. Accumulate
// products in the base field. Interpolate once per aggregate, then set
// T^4=7. No interpolation or division depends on a prover challenge.
namespace sp17 { namespace seven_moments {
namespace md=moments_detail;

struct Values {
    word v[7];
    inline Values operator-(const Values& y)const{
        Values t;
        for(word i=0;i<7;++i)t.v[i]=sub(v[i],y.v[i]);
        return t;
    }
};

inline Values encode(Ext x){
    const auto a=x.c[0],b=x.c[1],c=x.c[2],d=x.c[3];
    const auto even=add(a,c),odd=add(b,d);
    const auto a2=add(a,a),a4=add(a2,a2);
    const auto b2=add(b,b),b4=add(b2,b2);
    const auto c2=add(c,c),c4=add(c2,c2);
    const auto d2=add(d,d),d4=add(d2,d2);
    const auto u=add(a,c4),v=add(b2,add(d4,d4));
    return {{a,d,add(even,odd),sub(even,odd),add(u,v),sub(u,v),
             add(add(add(a4,a4),b4),add(c2,d))}};
}

inline const std::array<Ext,7>& interpolation(){
    static const std::array<Ext,7> out=[](){
        // (a,b) represents b^3 x(a/b) for b!=0 and x[3] at infinity.
        // The degree-six product uses the homogeneous Lagrange formula.
        constexpr word a[]{0,1,1,p-1,2,p-2,1};
        constexpr word b[]{1,0,1,1,1,1,2};
        std::array<Ext,7> h{};
        for(word i=0;i<7;++i){
            Ext num=one;
            word den=1;
            for(word j=0;j<7;++j)if(j!=i){
                num=num*Ext{{sub(0,a[j]),b[j],0,0}};
                den=mul(den,sub(mul(a[i],b[j]),mul(a[j],b[i])));
            }
            h[i]=num*inv(den);
        }
        return h;
    }();
    return out;
}

struct Sum {
    cubic_detail::Wide z[7]{};
    inline void term(const Values& x,const Values& y){
        for(word i=0;i<7;++i)z[i].accumulate(x.v[i],y.v[i]);
    }
    inline Ext result(const std::array<Ext,7>& h) const{
        md::BaseSum total{};
        for(word i=0;i<7;++i)total.add_product(h[i],z[i].finish());
        return total.finish();
    }
};

// s is the width after the earlier low bits have been fixed by basis.
// Pass nullptr for cubic. For quadratic pass Stage::coeff, which already
// includes the original D and the prefix basis. Returns the new terms
// only. The old projected diagonals are carried by the calling schedule.
inline Poly collect(const md::Raw& raw,const Poly& w,word lanes,const Poly& basis,
                    word s,word e,const Poly* coeff=nullptr){
    require(dyadic(s) && s<=word(1)<<30 && dyadic(basis.size()) && basis.size()<=(word(1)<<30)/s);
    require(e>0 && e<=detail::lg(s) && raw && lanes && lanes<=64 && lanes<=w.size());
    require(!coeff || coeff->size()==s*basis.size());
    const word g=word(1)<<e,k=md::power3(e),len=s/g*k;
    // Each non-Boolean trit equals the difference of two earlier values.
    const State positions=md::addresses(g,e);
    struct Delta {word at,high,low;};
    std::vector<Delta> delta;
    for(word i=0;i<k;++i){
        for(word h=1;h<k;h*=3)if(i/h%3==2){
            delta.push_back({i,i-h,i-2*h});
            break;
        }
    }
    const auto& h=interpolation();
    Poly output(len*lanes);
    md::rows(w.size(),lanes,[&](word id,word first,word last){
        Ext* out=output.data()+id*len;
        std::vector<Values> xs(k),ys(k);
        for(word begin=first;begin<last;begin+=md::chunk){
            std::vector<Sum> sums(len);
            for(word t=begin;t<std::min(last,begin+md::chunk);++t){
                const word* row=raw(id,t);
                require(row);
                const joint_detail::Matrix weight(w[t]);
                for(word j=0,pos=0;j<s;j+=g,pos+=k){
                    for(word i=0;i<g;++i){
                        const word h=(i+j)*basis.size();
                        const Ext x=md::project(row+h,basis);
                        const Ext y=coeff?quadratic::qdetail::dot_base(row+h,coeff->data()+h,basis.size()):x;
                        xs[positions[i]]=encode(x);
                        ys[positions[i]]=encode(weight.fold(zero,y));
                    }
                    for(auto d:delta){
                        xs[d.at]=xs[d.high]-xs[d.low];
                        ys[d.at]=ys[d.high]-ys[d.low];
                        sums[pos+d.at].term(xs[d.at],ys[d.at]);
                    }
                }
            }
            for(word off=0;off<len;off+=k)for(auto d:delta)
                out[off+d.at]=out[off+d.at]+sums[off+d.at].result(h);
        }
    });
    md::merge(output,lanes);
    return output;
}
} } // namespace sp17::seven_moments
