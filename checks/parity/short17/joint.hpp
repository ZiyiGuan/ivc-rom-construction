#pragma once
#include "cubic.hpp"

// The joint sumcheck uses one possibly unrelated weight per coordinate.
// Pair adjacent entries. The returned order is constant, quadratic, cubic.
namespace sp17 {
namespace joint_detail {

inline bool all_base(const Poly& v) {
    for (auto& x:v)if(x.c[1]|x.c[2]|x.c[3])return false;
    return true;
}

template<bool Base>
inline Poly round_dense(const Poly& v,const Poly& w) {
    constexpr word limit=word(1)<<21;
    Ext f0{},f2{},f3{};
    for(word start=0;start<v.size();start+=limit) {
        const word end=std::min(start+limit,word(v.size()));
        cubic_detail::Sum<Base> c0{},c2{},c3{};
        for(word i=start;i<end;i+=2) {
            const Ext a=w[i],d=w[i+1]-a;
            if constexpr(Base) {
                const word x=v[i].c[0],e=sub(v[i+1].c[0],x);
                const word ee=mul(e,e),xe=mul(x,e);
                c0.add_product(a,mul(x,x));
                c2.add_product(a,ee);
                c2.add_product(d,add(xe,xe));
                c3.add_product(d,ee);
            } else {
                const Ext x=v[i],y=v[i+1];
                const Ext xx=cubic_detail::square(x),ee=cubic_detail::square(y-x);
                c0.add_product(a,xx);
                c2.add_product(a,ee);
                c2.add_product(d,cubic_detail::square(y)-xx-ee);
                c3.add_product(d,ee);
            }
        }
        f0=f0+c0.finish();
        f2=f2+c2.finish();
        f3=f3+c3.finish();
    }
    return Poly{f0,f2,f3};
}

inline Poly round_line(const Poly& v,const Poly& w,Ext z,int pivot) {
    // Evaluate at 0,1,-1,infinity so that all terms are weighted squares.
    constexpr word limit=word(1)<<21;
    const Ext zz=cubic_detail::square(z);
    Ext f0{},f1{},fm{},f3{};
    for(word start=0;start<v.size();start+=limit) {
        const word end=std::min(start+limit,word(v.size()));
        cubic_detail::LineSum c0{},c1{},cm{},c3{};
        for(word i=start;i<end;i+=2) {
            const Ext a=w[i],b=w[i+1];
            const auto& x=v[i];
            const auto& y=v[i+1];
            const word r=x.c[0],s=x.c[pivot],u=y.c[0],t=y.c[pivot];
            const word dr=sub(u,r),ds=sub(t,s);
            c0.accumulate(a,r,s);
            c1.accumulate(b,u,t);
            cm.accumulate(a+(a-b),sub(r,dr),sub(s,ds));
            c3.accumulate(b-a,dr,ds);
        }
        f0=f0+c0.finish(z,zz);
        f1=f1+c1.finish(z,zz);
        fm=fm+cm.finish(z,zz);
        f3=f3+c3.finish(z,zz);
    }
    return Poly{f0,(f1+fm)*((p+1)/2)-f0,f3};
}

// Precompute the multiplication matrix of the common challenge r.
// Fold the shift T^4=7 into r once. Use independent sums to leave
// only four modular reductions for the extension multiplication.
struct Matrix {
    word rows[4][4]{};
    Ext point;
    explicit Matrix(Ext r):point(r) {
        for(int i=0;i<4;++i)for(int j=0;j<4;++j)
            rows[i][j]=i>=j?r.c[i-j]:mul(7,r.c[i+4-j]);
    }
    inline Ext fold_base(word a,word b) const {
        Ext result=point*sub(b,a);
        result.c[0]=add(result.c[0],a);
        return result;
    }
    inline Ext fold(Ext a,Ext b) const {
        const Ext d=b-a;
        Ext result{};
        for(int i=0;i<4;++i) {
            cubic_detail::Wide sum{a.c[i],0,0};
            for(int j=0;j<4;++j)sum.accumulate(d.c[j],rows[i][j]);
            result.c[i]=sum.finish();
        }
        return result;
    }
};

inline void apply(Poly& v,const Matrix& M) {
    const word half=v.size()/2;
    if(half>=64 && all_base(v)) {
        for(word i=0;i<half;++i)v[i]=M.fold_base(v[2*i].c[0],v[2*i+1].c[0]);
    } else {
        for(word i=0;i<half;++i)v[i]=M.fold(v[2*i],v[2*i+1]);
    }
    v.resize(half);
}

} // namespace joint_detail

inline Poly joint_round(const Poly& v,const Poly& w) {
    require(v.size()==w.size() && v.size()>=2 && !(v.size()&1));
    if(joint_detail::all_base(v))return joint_detail::round_dense<true>(v,w);
    if(v.size()>=64) {
        Ext z{};
        const int pivot=cubic_detail::line_direction(v,z);
        if(pivot)return joint_detail::round_line(v,w,z,pivot);
    }
    return joint_detail::round_dense<false>(v,w);
}

inline void fold_dense(Poly& v,Ext r) {
    require(v.size()>=2 && !(v.size()&1));
    joint_detail::apply(v,joint_detail::Matrix(r));
}

inline void fold_pair(Poly& v,Poly& w,Ext r) {
    require(v.size()==w.size() && v.size()>=2 && !(v.size()&1));
    const joint_detail::Matrix M(r);
    joint_detail::apply(v,M);
    if(&v!=&w)joint_detail::apply(w,M);
}

} // namespace sp17
