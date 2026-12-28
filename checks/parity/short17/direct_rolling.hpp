#pragma once
#include "cadence.hpp"
#include "direct.hpp"

namespace sp17 { namespace direct {
inline word span_length(const Plan& a){return a.N;}
inline Size size_of(const Machine& c,const Plan& a){
    a.validate(c);
    const word H=a.N*c.G/a.L;
    word bytes=tree_bytes(a.B*a.L,a.u,8*H,a.short_tags);
    word fields=2*detail::lg(H);
    for(const auto& layer:c.steps)fields+=2+3*detail::lg(a.N*layer.input);
    word L=a.L;
    for(const auto& layer:a.layers){
        L/=layer.radix;
        bytes+=tree_bytes(L*layer.expansion,layer.u,32*layer.radix,a.short_tags);
        fields+=2*layer.radix-1;
    }
    if(a.differences)bytes-=a.layers.empty()?8*a.u*(a.quadpack?qp::chunk(H):1):32*a.layers.back().u;
    return {bytes+32*(fields+L),8*c.G*a.intervals};
}
using Rolling=sp17::Roll<Machine,Plan>;
using Cadence=sp17::Clocked<Rolling>;
} } // namespace sp17::direct
