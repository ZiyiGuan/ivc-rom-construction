#pragma once
#include "span.hpp"

// The weights in a direct opening have rank at most four, even with the
// shifted recurrence and a sparse list of dyadically spaced endpoints.
namespace sp17 { namespace direct { namespace rank {
constexpr word terms=4;
using Factors=std::array<Poly,terms>;
struct Weights {
    word H,L;
    Poly left;
    Factors right;
    Weights(word h,word l):H(h),L(l),left(h*terms){
        for(auto& r:right)r.resize(l);
    }
    Weights(word G,word N,word I,word length,const Poly& time,const Poly& out,const Poly& wire,
            Ext rho,Ext shift,Ext anchor,Ext zeta,const Poly* folded=nullptr,Ext theta=zero,const Poly* merged_column=nullptr):H(N*G/length),L(length),left(H*terms){
        const word m=L/G,step=N/I,bits=detail::lg(m);
        require(dyadic(H) && N==m*H && time.size()==detail::lg(N) && out.size()==G && wire.size()==G);
        for(auto& v:right)v.resize(L);
        auto knit=[&](word k,const Poly& hi,const Poly& lo,const Poly& col){
            require(hi.size()==H && lo.size()==m);
            for(word h=0;h<H;++h)left[h*terms+k]=hi[h];
            for(word j=0;j<m;++j)if(lo[j]!=zero)
                for(word i=0;i<G;++i)right[k][j*G+i]=lo[j]*col[i];
        };
        knit(0,detail::basis(time,bits,time.size()-bits),detail::basis(time,0,bits),out);
        if(merged_column){
            require(folded && folded->size()==time.size() && merged_column->size()==G);
            knit(1,detail::geom(epow(rho,m),H,shift),detail::geom(rho,m),wire);
            knit(2,detail::basis(*folded,bits,folded->size()-bits),
                 detail::basis(*folded,0,bits),*merged_column);
            return; // fourth slot is zero
        }
        // The first block omits row zero. No division by rho.
        Poly high(H),low(m);
        high[0]=one;
        Ext v=shift;
        for(word r=1;r<m;++r){low[r]=v;v=v*rho;}
        knit(1,high,low,wire);
        high[0]=zero;
        const Ext stride=epow(rho,m);
        for(word h=1;h<H;++h){high[h]=v;v=v*stride;}
        knit(2,high,detail::geom(rho,m),wire);
        if(folded){
            // Only block zero uses the first shifted factor. Its empty
            // first row can simultaneously enforce the initial state.
            require(folded->size()==time.size());
            auto row=detail::geom(zeta,G,anchor);
            std::copy(row.begin(),row.end(),right[1].begin());
            knit(3,detail::basis(*folded,bits,folded->size()-bits),
                 detail::basis(*folded,0,bits),detail::geom(theta,G,anchor*epow(zeta,G)));
            return;
        }
        // At a public start hm+r divisible by step the coefficient is
        // anchor * (zeta^G)^((hm+r)/step) times the coordinate weight.
        const Ext base=epow(zeta,G),jump=epow(base,std::max(word(1),m/step));
        high.assign(H,zero);low.assign(m,zero);v=anchor;
        for(word h=0;h<H;h+=std::max(word(1),step/m)){high[h]=v;v=v*jump;}
        v=one;for(word r=0;r<m;r+=step){low[r]=v;v=v*base;}
        knit(3,high,low,detail::geom(zeta,G));
    }
};
constexpr word bound=word(1)<<20;
template<class Entry>
inline Poly summaries(const Weights& w,word workers,Entry entry){
    const word H=w.H,L=w.L;
    const word jobs=std::min({workers,H,std::max(word(1),H*L/4096)});
    Poly y(H*terms);
    block_detail::parallel(jobs,[&](word id){
        for(word h=H*id/jobs;h<H*(id+1)/jobs;++h){
            // Even an identically zero left factor at a given h may
            // interact with another block's nonzero left factor.
            for(word j=0;j<terms;++j){
                Ext acc{};
                for(word start=0;start<L;start+=bound){
                    cubic_detail::Sum<true> total{};
                    for(word r=start;r<std::min(start+bound,L);++r)
                        total.add_product(w.right[j][r],entry(h*L+r));
                    acc=acc+total.finish();
                }
                y[h*terms+j]=acc;
            }
        }
    });
    return y;
}
template<class Entry>
inline Poly mix_blocks(const Poly& mix,word L,word workers,Entry entry){
    constexpr word strip=32;
    const word H=mix.size(),groups=(L+strip-1)/strip;
    const word jobs=std::min({workers,groups,std::max(word(1),H*L/4096)});
    Poly f(L);
    block_detail::parallel(jobs,[&](word id){
        for(word tile=groups*id/jobs;tile<groups*(id+1)/jobs;++tile){
            const word lo=tile*strip,n=std::min(strip,L-lo);
            for(word start=0;start<H;start+=bound){
                cubic_detail::Sum<true> sum[strip]{};
                for(word h=start;h<std::min(H,start+bound);++h)
                    for(word r=0;r<n;++r)sum[r].add_product(mix[h],entry(h*L+lo+r));
                for(word r=0;r<n;++r)f[lo+r]=f[lo+r]+sum[r].finish();
            }
        }
    });
    return f;
}
inline void close(detail::Ledger& book,Weights w){
    const auto& a=book.a;
    auto& io=book.io;
    auto& t=book.tables.front();
    require(io.proving() && !t.extension && t.data.size()==w.H*w.L && book.tables.size()==1);
    auto cell=[&](word i){return t.data[i].c[0];};
    Poly y=summaries(w,a.workers,cell),z;
    while(y.size()>terms){
        book.target=io.round(105,book.target,block_message(y,w.left,terms),2,a.quadpack && z.size()<2?&z:nullptr);
        z.push_back(io.challenge);block_fold(y,w.left,terms,io.challenge);
    }
    const auto mix=detail::basis(z,0,z.size());
    Poly f=mix_blocks(mix,w.L,a.workers,cell),lambda(w.L);
    for(word j=0;j<terms;++j)
        for(word i=0;i<w.L;++i)lambda[i]=lambda[i]+w.left[j]*w.right[j][i];
    Poly().swap(t.data);
    outer_prove(io.coins,*io.dst,f,lambda,book.target,a.B,a.u,a.layers,
           [&](const State& ids,Bytes& bytes){book.original_open(ids,bytes);},a.workers,a.short_tags,
           a.differences);
}
} } } // namespace sp17::direct::rank

