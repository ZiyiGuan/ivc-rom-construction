#pragma once
#include "joint.hpp"
#include <system_error>

// Coefficient rounds on adjacent pairs of blocks. As in cubic.hpp,
// callers supply canonical Goldilocks and quartic field entries.
namespace sp17 {
namespace block_detail {

constexpr word tile=256;
constexpr word min_pairs=8192;

inline void shape(const Poly& d,const Poly& w,word L,word workers) {
    require(L && !d.empty() && d.size()==w.size() && d.size()%L==0 &&
            (d.size()/L)%2==0 && workers>=1 && workers<=64);
}

template<class Fn>
inline void parallel(word workers,Fn run) {
    if(workers==1) {run(0); return;}
    std::vector<std::thread> pool;
    pool.reserve(workers-1);
    // No allocation or throwing arithmetic in the workers. Finish any
    // unlaunched strips on the caller if the system limits threads.
    word i=1;
    try {
        for(;i<workers;++i)pool.emplace_back(run,i);
    } catch(const std::system_error&) {
        for(;i<workers;++i)run(i);
    } catch(...) {
        for(auto& t:pool)t.join();
        throw;
    }
    run(0);
    for(auto& t:pool)t.join();
}

enum class Shape { Zeros, Base, Full };

inline Shape classify(const Ext* a,const Ext* b,word n) {
    if(a->c[1]|a->c[2]|a->c[3]|b->c[1]|b->c[2]|b->c[3])return Shape::Full;
    word low=0,high=0;
    for(word i=0;i<n;++i) {
        low|=a[i].c[0]|b[i].c[0];
        high|=a[i].c[1]|b[i].c[1]|a[i].c[2]|b[i].c[2]|a[i].c[3]|b[i].c[3];
    }
    return high ? Shape::Full : (low ? Shape::Base : Shape::Zeros);
}

struct Coeff {Ext c0{},c2{};};

template<bool Base>
inline void accumulate(const Ext* x,const Ext* y,const Ext* a,const Ext* b,
                       word n,Coeff& total) {
    using ScalarSum=cubic_detail::Sum<Base>;
    ScalarSum left{},delta{};
    if constexpr (Base) {
        for(word i=0;i<n;++i) {
            const word u=x[i].c[0], v=y[i].c[0];
            left.add_product(a[i],u);
            delta.add_product(b[i]-a[i],sub(v,u));
        }
    } else {
        // Two passes over a cache tile limit live 192-bit sums.
        for(word i=0;i<n;++i)left.add_product(a[i],x[i]);
        for(word i=0;i<n;++i)delta.add_product(b[i]-a[i],y[i]-x[i]);
    }
    total.c0=total.c0+left.finish();
    total.c2=total.c2+delta.finish();
}

inline Coeff message_range(const Ext* data,const Ext* weight,word L,
                           word start,word end) {
    Coeff result{};
    for(word pos=start;pos<end;) {
        const word off=pos+pos/L*L;
        const word n=std::min({tile,end-pos,L-pos%L});
        const Ext *x=data+off,*y=x+L,*a=weight+off,*b=a+L;
        const Shape sx=classify(x,y,n);
        if(sx!=Shape::Zeros) {
            const Shape sw=classify(a,b,n);
            if(sw==Shape::Base)accumulate<true>(a,b,x,y,n,result);
            else if(sw==Shape::Full) {
                if(sx==Shape::Base)accumulate<true>(x,y,a,b,n,result);
                else accumulate<false>(x,y,a,b,n,result);
            }
        }
        pos+=n;
    }
    return result;
}

// Use the same precomputed quartic matrix as the joint sumcheck.
using Matrix=joint_detail::Matrix;

inline void fold_tile(Ext* dst,const Ext* x,const Ext* y,word n,const Matrix& matrix) {
    const auto kind=classify(x,y,n);
    if(kind==Shape::Zeros)std::fill_n(dst,n,zero);
    else if(kind==Shape::Base) {
        for(word j=0;j<n;++j) {
            dst[j]=matrix.fold_base(x[j].c[0],y[j].c[0]);
        }
    } else {
        for(word j=0;j<n;++j)dst[j]=matrix.fold(x[j],y[j]);
    }
}

inline void fold_range(Poly& v,word L,word begin,word end,const Matrix& mat) {
    for(word base=0;base<v.size()/2;base+=L) {
        for(word j=begin;j<end;j+=tile) {
            auto* dst=v.data()+base+j;
            const auto* x=v.data()+2*base+j;
            const word n=std::min(tile,end-j);
            if(mat.point==zero || mat.point==one) {
                const auto* from=x+(mat.point==one?L:0);
                if(from!=dst)std::copy_n(from,n,dst);
            } else fold_tile(dst,x,x+L,n,mat);
        }
    }
}

} // namespace block_detail

inline Poly block_message(const Poly& data,const Poly& weight,word L,word workers=1) {
    namespace bd=block_detail;
    bd::shape(data,weight,L,workers);
    const word pairs=data.size()/2;
    workers=std::min(workers,std::max(word(1),pairs/bd::min_pairs));
    std::array<bd::Coeff,64> partial{};
    bd::parallel(workers,[&](word t) {
        const word d=pairs/workers,r=pairs%workers;
        const word start=t*d+std::min(t,r);
        partial[t]=bd::message_range(data.data(),weight.data(),L,start,start+d+(t<r));
    });
    bd::Coeff sum=partial[0];
    for(word j=1;j<workers;++j) {
        sum.c0=sum.c0+partial[j].c0;
        sum.c2=sum.c2+partial[j].c2;
    }
    return Poly{sum.c0,sum.c2};
}

inline void block_fold(Poly& data,Poly& weight,word L,Ext r,word workers=1) {
    namespace bd=block_detail;
    bd::shape(data,weight,L,workers);
    require(&data!=&weight);
    const word pairs=data.size()/2;
    workers=std::min({workers,std::max(word(1),pairs/bd::min_pairs),
                      std::max(word(1),L/64)});
    const bd::Matrix mat(r);
    // Every read and write for strip j is at an index congruent to j
    // modulo L. Process pairs in order within each strip.
    bd::parallel(workers,[&](word t) {
        const word d=L/workers,extra=L%workers;
        const word start=t*d+std::min(t,extra),end=start+d+(t<extra);
        bd::fold_range(data,L,start,end,mat);
        bd::fold_range(weight,L,start,end,mat);
    });
    data.resize(pairs);weight.resize(pairs);
}

} // namespace sp17
