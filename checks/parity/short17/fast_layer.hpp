#pragma once
#include "../macro/base.hpp"

// Drop-in scalar kernels. Keep this header independent of direct.hpp so
// either the reference or the proving loop can include it before Layer.
namespace sp17 { namespace direct {
namespace fast_layer_detail {

// In F_p, 2^64 = eps, 2^96 = -1 and 2^128 = -2^32.
// Let K be the number of wraps at 2^128, with K < 2^32-1.
// sub(lo,upper) is valid even for lo>=p because upper<p. In the
// non-borrow case it can return a redundant 64-bit residue. Adding at
// most eps^2=p-2^32 keeps the exact sum below 2p, so add canonicalizes it.
inline word reduce(__uint128_t a,word K=0) {
    const word hi=word(a>>64);
    return add(sub(word(a),(K<<32)|(hi>>32)),(hi&eps)*eps);
}

struct Dot {
    __uint128_t a;
    word K;
    explicit Dot(word bias):a(bias),K(0){}
    inline void term(word x,word coefficient){
        const auto old=a;
        a+=__uint128_t(x)*coefficient;
        K+=a<old;
    }
    inline word result() const {return reduce(a,K);}
};

inline word square(word x) {return reduce(__uint128_t(x)*x);}

template<bool Fixture,class Cell>
inline word index(const Cell& c){
    if constexpr(Fixture)return c.source;
    else return c.slot;
}

template<bool Fixture,bool Reuse,class Cell>
inline void dot_rows(const State& bias,const State& offsets,const std::vector<Cell>& cells,
                     const word* src,word* dst,const word* squares) {
    for(word i=0;i<bias.size();++i){
        Dot acc(bias[i]);
        auto one_pair=[&](word j){
            const auto& e=cells[j];
            const word k=index<Fixture>(e);
            const word x=src[k];
            acc.term(x,e.b);
            acc.term(Reuse?squares[k]:square(x),e.d);
        };
        const word first=offsets[i],end=offsets[i+1];
        // Give common four-input rows a fixed trip count. The test uses
        // the actual offsets of this row, including for irregular layers.
        if(Reuse && end-first==4){
            for(word j=0;j<4;++j)one_pair(first+j);
        }else for(word j=first;j<end;++j)one_pair(j);
        dst[i]=acc.result();
    }
}

template<bool Fixture,class Cell>
inline void paired(word n,const State& bias,const State& offsets,const std::vector<Cell>& cells,
                   const word* src,word* dst,State& scratch){
    if(cells.size()<=n){
        dot_rows<Fixture,false>(bias,offsets,cells,src,dst,nullptr);
        return;
    }
    if(scratch.size()<n)scratch.resize(n);
    for(word j=0;j<n;++j)scratch[j]=square(src[j]);
    dot_rows<Fixture,true>(bias,offsets,cells,src,dst,scratch.data());
}
} // namespace fast_layer_detail

// Preconditions match Layer::eval. Row is a constructed direct::Layer.
// The source and destination are disjoint and neither aliases scratch.
// A separate scratch per worker can be reused across layers and steps.
// Construction guarantees at most 2*input <= 2^31 terms per output.
template<class Row>
inline void fast_layer(const Row& row,const word* src,word* dst,State& scratch){
    using namespace fast_layer_detail;
    if(!row.packed.empty()){
        paired<false>(row.input,row.bias,row.pair_offset,row.packed,src,dst,scratch);
        return;
    }
    for(word i=0;i<row.bias.size();++i){
        Dot acc(row.bias[i]);
        for(word j=row.offset[i];j<row.offset[i+1];++j){
            const auto& e=row.edges[j];
            const word x=src[e.index/2];
            acc.term((e.index&1)?fast_layer_detail::square(x):x,e.factor);
        }
        dst[i]=acc.result();
    }
}

// Same exact arithmetic on the serial fixture's original edge order.
// n is the actual input width. Use the same bound as direct::Layer.
template<class Array>
inline void fast_array(const Array& array,word n,const word* src,word* dst,State& scratch){
    fast_layer_detail::paired<true>(n,array.bias,array.offsets,array.cells,src,dst,scratch);
}
} } // namespace sp17::direct
