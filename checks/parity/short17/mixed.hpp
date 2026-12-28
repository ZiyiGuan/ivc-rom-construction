#pragma once
#include "slot.hpp"

// Prover for sum_{j,t} w[j] (B[t] raw[j,t] + D[t] raw[j,t]^2).
// Inputs and callbacks have the same conventions as prove_slot.
namespace sp17 {
namespace mixed_detail {

constexpr word chunk=word(1)<<20;

inline bool empty_weight(const Poly& a) {
    return std::all_of(a.begin(),a.end(),[](Ext x){return x==zero;});
}

// A linear combination of rows commutes with every slot fold. Compute
// it once. For wide rows use column strips and one shared output array.
template<word panel>
inline Poly column_tiles(const State& raw,const Poly& w,word s,word workers) {
    const word n=w.size(),lanes=slot_detail::jobs(workers,n,s);
    const bool striped=n<=1024 && s>=panel*lanes && s%panel==0;
    const word parts=striped?1:lanes;
    Poly partial(parts*s);
    block_detail::parallel(lanes,[&](word lane) {
        const word step=n/parts,extra=n%parts;
        const word part=striped?0:lane;
        const word begin=step*part+std::min(part,extra),end=begin+step+(part<extra);
        const word first_slot=striped?panel*((s/panel)*lane/lanes):0;
        const word stop_slot=striped?panel*((s/panel)*(lane+1)/lanes):s;
        auto* out=partial.data()+part*s;
        for(word start=begin;start<end;start+=chunk) {
            const word last=std::min(start+chunk,end);
            for(word first=first_slot;first<stop_slot;first+=panel) {
                const word count=std::min(panel,s-first);
                slot_detail::BaseSum sums[panel]{};
                for(word j=start;j<last;++j) {
                    const word* row=raw.data()+j*s+first;
                    const Ext weight=w[j];
                    for(word i=0;i<count;++i)sums[i].add_product(weight,row[i]);
                }
                for(word i=0;i<count;++i)out[first+i]=out[first+i]+sums[i].finish();
            }
        }
    });
    for(word lane=1;lane<parts;++lane)
        for(word i=0;i<s;++i)partial[i]=partial[i]+partial[lane*s+i];
    partial.resize(s);
    return partial;
}

inline Poly columns(const State& raw,const Poly& w,word s,word workers) {
    if(s<=32)return column_tiles<32>(raw,w,s,workers);
    if(s<=128)return column_tiles<128>(raw,w,s,workers);
    return column_tiles<512>(raw,w,s,workers);
}

inline Ext initial(const Poly& b,const Poly& l) {
    Ext m{};
    for(word first=0;first<b.size();first+=chunk) {
        slot_detail::Sum sum{};
        const word end=std::min(first+chunk,word(b.size()));
        for(word i=first;i<end;++i)sum.add_product(b[i],l[i]);
        m=m+sum.finish();
    }
    return m;
}

// Add the degree-at-most-two part of the round polynomial. The linear
// coefficient is implicit in the sum constraint. Both arrays are folded
// only after next() returns the challenge for the corrected message.
inline void correct(Poly& msg,const Poly& b,const Poly& l) {
    for(word first=0;first<b.size();first+=chunk) {
        slot_detail::Sum c0{},c2{};
        const word end=std::min(first+chunk,word(b.size()));
        for(word i=first;i<end;i+=2) {
            c0.add_product(b[i],l[i]);
            c2.add_product(b[i+1]-b[i],l[i+1]-l[i]);
        }
        msg[0]=msg[0]+c0.finish();
        msg[1]=msg[1]+c2.finish();
    }
}

// When all D entries vanish, the projection can wait until the last
// challenge. This path never allocates a dense quartic trace.
inline Poly project(const State& raw,const Poly& basis,word workers) {
    const word s=basis.size(),n=raw.size()/s,lanes=slot_detail::jobs(workers,n,s);
    Poly out(n);
    block_detail::parallel(lanes,[&](word lane) {
        const word step=n/lanes,extra=n%lanes;
        const word begin=step*lane+std::min(lane,extra),end=begin+step+(lane<extra);
        for(word j=begin;j<end;++j) {
            const word* row=raw.data()+j*s;
            Ext x{};
            for(word first=0;first<s;first+=chunk) {
                slot_detail::BaseSum sum{};
                const word last=std::min(first+chunk,s);
                for(word t=first;t<last;++t)sum.add_product(basis[t],row[t]);
                x=x+sum.finish();
            }
            out[j]=x;
        }
    });
    return out;
}

} // namespace mixed_detail

inline Poly prove_mixed(const State& raw,const Poly& B,const Poly& D,const Poly& w,word workers,
                        std::function<Ext(Ext)> begin,std::function<Ext(Poly)> next) {
    namespace md=mixed_detail;
    const word n=w.size(),s=D.size();
    require(dyadic(s) && B.size()==s && n && raw.size()%s==0 && raw.size()/s==n);
    require(workers && workers<=64 && bool(begin) && (s==1 || bool(next)));
    const bool linear=!md::empty_weight(B);
    if(!md::empty_weight(D)) {
        if(!linear)return prove_slot(raw,D,w,workers,std::move(begin),std::move(next));
        Poly b=B,l=md::columns(raw,w,s,workers);
        return prove_slot(raw,D,w,workers,[&](Ext m) {
            return begin(m+md::initial(b,l));
        },[&](Poly msg) {
            md::correct(msg,b,l);
            const Ext z=next(std::move(msg));
            fold_pair(b,l,z);
            return z;
        });
    }
    Poly basis{one};
    Poly b,l;
    if(linear) {
        b=B;
        l=md::columns(raw,w,s,workers);
    }
    begin(linear?md::initial(b,l):zero);
    for(word width=s;width>1;width/=2) {
        Poly msg(3);
        if(linear)md::correct(msg,b,l);
        const Ext z=next(std::move(msg));
        if(linear)fold_pair(b,l,z);
        basis=slot_detail::extend(basis,z);
    }
    return md::project(raw,basis,workers);
}
} // namespace sp17
