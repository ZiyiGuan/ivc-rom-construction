#pragma once
#include "../macro/base.hpp"
#include <type_traits>

namespace sp17 {
namespace cubic_detail {

// Delay modular reduction of a sum of products. The high carry c counts
// wraps at 2^128 = -2^32 (mod p); finish before 2^32 products.
struct Wide {
    word lo=0,hi=0,c=0;

    inline void accumulate(word x,word y) {
        const __uint128_t product=__uint128_t(x)*y;
        const __uint128_t old=(__uint128_t(hi)<<64)|lo;
        const __uint128_t value=old+product;
        lo=word(value);
        hi=word(value>>64);
        c+=value<old;
    }
    inline word finish() const {
        return sub(add(sub(lo>=p?lo-p:lo,hi>>32),(hi&eps)*eps),c<<32);
    }
};

template<bool Base>
struct Sum {
    Wide d[Base?4:7];
    inline void add_product(Ext w,word x) {
        for (int i=0;i<4;++i)d[i].accumulate(w.c[i],x);
    }
    inline void add_product(Ext w,Ext x) {
        for(int i=0;i<4;++i)for(int j=0;j<4;++j)
            d[i+j].accumulate(w.c[i],x.c[j]);
    }
    inline Ext finish() const {
        Ext r{};
        for(int i=0;i<4;++i)r.c[i]=d[i].finish();
        if constexpr (!Base)
            for(int i=0;i<3;++i)r.c[i]=add(r.c[i],mul(7,d[i+4].finish()));
        return r;
    }
};

inline Ext square(Ext x) {
    const word a=x.c[0], b=x.c[1], c=x.c[2], d=x.c[3];
    const word ac=mul(a,c),bd=mul(b,d),ab=mul(a,b),cd=mul(c,d);
    const word cross=add(mul(a,d),mul(b,c));
    return Ext{{add(mul(a,a),mul(7,add(mul(c,c),add(bd,bd)))),
                add(add(ab,ab),mul(14,cd)),
                add(add(mul(b,b),add(ac,ac)),mul(7,mul(d,d))),
                add(cross,cross)}};
}

// After the first fold all entries lie in span_{F_p}{1,z}. Detect this
// deterministically, so the public interface does not need the old coin.
// A failed test (including a late failure) always uses the general kernel.
inline int line_direction(const Poly& v,Ext& z) {
    for(word i=0;i<v.size();++i) {
        const auto& x=v[i];
        if(!(x.c[1]|x.c[2]|x.c[3]))continue;
        const int pivot=x.c[1]?1:(x.c[2]?2:3);
        const word inverse=inv(x.c[pivot]);
        z=x*inverse;
        z.c[0]=0;
        for(word j=i+1;j<v.size();++j) {
            const auto& y=v[j];
            const word t=y.c[pivot];
            if(pivot==1) {
                if(y.c[2]!=mul(t,z.c[2]) || y.c[3]!=mul(t,z.c[3]))return 0;
            } else if(pivot==2) {
                if(y.c[1]!=0 || y.c[3]!=mul(t,z.c[3]))return 0;
            } else if(y.c[1]!=0 || y.c[2]!=0)return 0;
        }
        return pivot;
    }
    return 0;
}

struct LineSum {
    Sum<true> a,b,c;
    inline void accumulate(Ext w,word x,word t) {
        a.add_product(w,mul(x,x));
        b.add_product(w,mul(x,t));
        c.add_product(w,mul(t,t));
    }
    inline Ext finish(Ext z,Ext zz) const {
        const Ext mid=b.finish();
        return a.finish()+(mid+mid)*z+c.finish()*zz;
    }
};

template<bool Base, word Panel, bool Line=false>
inline Poly run(const State& raw,const Poly& v,const Poly& D,const Poly& w,
                int pivot=0,Ext z={}) {
    const Ext zz=Line?square(z):zero;
    const word n=w.size(),m=D.size();
    Ext f0{}, f2{}, f3{};
    // A partial tile occupies a contiguous interval of one row. At each
    // pair accumulate the three weighted squares over rows first.
    constexpr word chunk=word(1)<<20;
    for(word top=0;top<n;top+=chunk) {
        const word count=std::min(chunk,n-top);
        for(word first=0;first<m;first+=2*Panel) {
            const word pairs=std::min(Panel,(m-first)/2);
            using SumType=std::conditional_t<Line,LineSum,Sum<Base>>;
            struct Item { SumType X, Y, Z; };
            Item tile[Panel]{};
            for(word row=top;row<top+count;++row) {
                const Ext weight=w[row];
                const word start=row*m+first;
                for(word i=0;i<pairs;++i) {
                    const word offset=start+2*i;
                    auto& item=tile[i];
                    if constexpr (Base) {
                        const word x=raw[offset], y=raw[offset+1], d=sub(y,x);
                        item.X.add_product(weight,mul(x,x));
                        item.Y.add_product(weight,mul(y,y));
                        item.Z.add_product(weight,mul(d,d));
                    } else if constexpr (Line) {
                        const auto &x=v[offset],&y=v[offset+1];
                        item.X.accumulate(weight,x.c[0],x.c[pivot]);
                        item.Y.accumulate(weight,y.c[0],y.c[pivot]);
                        item.Z.accumulate(weight,sub(y.c[0],x.c[0]),sub(y.c[pivot],x.c[pivot]));
                    } else {
                        const Ext x=v[offset], y=v[offset+1];
                        item.X.add_product(weight,square(x));
                        item.Y.add_product(weight,square(y));
                        item.Z.add_product(weight,square(y-x));
                    }
                }
            }
            for(word i=0;i<pairs;++i) {
                const word t=first+2*i;
                auto finish=[&](const SumType& a) {
                    if constexpr(Line)return a.finish(z,zz);
                    else return a.finish();
                };
                const Ext X=finish(tile[i].X), Y=finish(tile[i].Y), Z=finish(tile[i].Z);
                const Ext a=D[t], delta=D[t+1]-a;
                f0=f0+a*X;
                f2=f2+a*Z+delta*(Y-X-Z);
                f3=f3+delta*Z;
            }
        }
    }
    return Poly{f0,f2,f3};
}

} // namespace cubic_detail

// Return the constant, quadratic and cubic coefficients, in that order.
// Inputs are canonical normal-form Goldilocks field elements.
inline Poly slot_cubic(const State& raw,const Poly& v,const Poly& D,const Poly& w) {
    require(raw.empty()!=v.empty() && !w.empty() && D.size()>=2 && !(D.size()&1));
    const word size=raw.empty()?v.size():raw.size();
    require(size%w.size()==0 && size/w.size()==D.size());
    if(v.empty())return cubic_detail::run<true,32>(raw,v,D,w);
    if(w.size()>=16) {
        Ext z{};
        int pivot=cubic_detail::line_direction(v,z);
        if(pivot)return cubic_detail::run<false,16,true>(raw,v,D,w,pivot,z);
    }
    return cubic_detail::run<false,16>(raw,v,D,w);
}

inline Poly slot_fold_base(const State& raw,Ext z) {
    require(!raw.empty() && !(raw.size()&1));
    Poly out(raw.size()/2);
    for(word i=0;i<out.size();++i) {
        const word x=raw[2*i], d=sub(raw[2*i+1],x);
        Ext f=z*d;
        f.c[0]=add(f.c[0],x);
        out[i]=f;
    }
    return out;
}

} // namespace sp17
