#pragma once
#include "block.hpp"

// Tiled forward syndromes over Goldilocks, in the same natural
// node order as the full transform in native_ntt.cpp. Take k=2b and
// t=n/k. In group g, the FFT of rows g+i*t uses root omega^t.
// At frequency h multiply by omega^(g*h) and add across groups.
namespace sp17 {
namespace syndrome_detail {

inline word rotate4(word x) {
    // rootof(4) = 2^48.  The low limb is always canonical.
    return add(sub(x << 48, x >> 48), ((x >> 16) & eps)*eps);
}

struct Schedule {
    word n, width, groups, keep, omega;
    State rev, roots;

    Schedule(word n_, word width_, word keep_):
        n(n_), width(width_), groups(0), keep(keep_),
        omega(rootof(n)), rev(width), roots(width) {
        require(keep && keep <= width && dyadic(width) && width <= n);
        groups=n/width;
        const word step = power(omega, groups);
        roots[0] = 1;
        for (word i=1; i<width; ++i) {
            rev[i] = (rev[i/2] >> 1) | ((i & 1)*(width/2));
            roots[i] = mul(roots[i-1],step);
        }
    }
};

// The buffer is bit-reversed at input, so the four branches have residues
// 0,2,1,3 respectively. Combine two adjacent binary stages.
template<word S, bool Unity>
inline void butterfly(word *a, word q, word w, word w2, word w3) {
    word *b = a+q*S, *c = b+q*S, *d = c+q*S;
    for(word j=0; j<S; ++j) {
        word x=a[j], y=Unity?b[j]:mul(b[j],w2);
        word z=Unity?c[j]:mul(c[j],w), t=Unity?d[j]:mul(d[j],w3);
        word lo=add(x,y), hi=sub(x,y), sum=add(z,t), gap=rotate4(sub(z,t));
        a[j]=add(lo,sum);
        b[j]=add(hi,gap);
        c[j]=sub(lo,sum);
        d[j]=sub(hi,gap);
    }
}

template<word S>
inline void transform(const Schedule& plan, word *a) {
    const word m=plan.width;
    word q=1;
    if (__builtin_ctzll(m)&1) {
        for(word i=0;i<m;i+=2) {
            for(word j=i*S; j<(i+1)*S; ++j) {
                word x=a[j], y=a[j+S];
                a[j]=add(x,y);
                a[j+S]=sub(x,y);
            }
        }
        q=2;
    }
    for(;q<m;q*=4) {
        const word step=m/(4*q);
        for(word base=0;base<m;base+=4*q) {
            word *dst=a+base*S;
            butterfly<S,true>(dst,q,1,1,1);
            for(word r=1;r<q;++r) {
                const word t=r*step;
                butterfly<S,false>(dst+r*S,q,plan.roots[t],
                                   plan.roots[2*t],plan.roots[3*t]);
            }
        }
    }
}

template<word S>
inline void compute_range(const State& U,word s,const Schedule& plan,
                          State& Y,word first,word last,State& scratch,State& phase) {
    const word m=plan.width, k=plan.keep;
    phase[0]=1;
    word ratio=1;
    for(word g=0;g<plan.groups;++g) {
        if(g) {
            ratio=mul(ratio,plan.omega);
            for(word h=1;h<k;++h) phase[h]=mul(phase[h-1],ratio);
        }
        for(word j=first;j<last;j+=S) {
            for(word i=0;i<m;++i) {
                const word *src=U.data()+(g+i*plan.groups)*s+j;
                word *dst=scratch.data()+plan.rev[i]*S;
                // A 64-bit input needs at most one subtraction.
                for(word a=0;a<S;++a)dst[a]=src[a]<p ? src[a] : src[a]-p;
            }
            transform<S>(plan,scratch.data());
            for(word h=0;h<k;++h) {
                word *dst=Y.data()+h*s+j;
                const word *src=scratch.data()+h*S;
                if(!g) {
                    for(word a=0;a<S;++a)dst[a]=src[a];
                } else {
                    const word factor=phase[h];
                    for(word a=0;a<S;++a)dst[a]=add(dst[a],mul(src[a],factor));
                }
            }
        }
    }
}

template<word S>
inline State compute(const State& U,word s,const Schedule& plan,word workers=1) {
    const word jobs=std::min({s/S,workers,std::max<word>(1,U.size()/65536)});
    State Y(plan.keep*s);
    std::vector<State> scratch(jobs,State(plan.width*S)),phase(jobs,State(plan.keep));
    block_detail::parallel(jobs,[&](word j){
        const word lo=S*((s/S)*j/jobs),hi=S*((s/S)*(j+1)/jobs);
        compute_range<S>(U,s,plan,Y,lo,hi,scratch[j],phase[j]);
    });
    return Y;
}

} // namespace syndrome_detail

inline State fast_syndrome(const State& U, word n, word s, word b, word workers=1) {
    require(workers>=1 && workers<=64);
    require(dyadic(n) && n<=(word(1)<<32) && dyadic(s) && dyadic(b) && b<n/2);
    require(s<=U.max_size()/n && U.size()==n*s);
    using namespace syndrome_detail;
    const word k=2*b;
    Schedule plan(n,k,k);
    // Use part of each contiguous input row. Limit the panel to 1 MiB
    // unless a single column is itself larger. S divides s.
    const word lanes=std::min(std::max(s/workers,word(1)),std::max(word(1),(word(1)<<17)/k));
    if(lanes>=32)return compute<32>(U,s,plan,workers);
    if(lanes>=16)return compute<16>(U,s,plan,workers);
    if(lanes>=8)return compute<8>(U,s,plan,workers);
    if(lanes>=4)return compute<4>(U,s,plan,workers);
    if(lanes>=2)return compute<2>(U,s,plan,workers);
    return compute<1>(U,s,plan,workers);
}
} // namespace sp17
