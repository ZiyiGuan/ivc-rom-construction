#pragma once
#include "span.hpp"

// Amortized rolling schedule with explicit anchors. All retained state is
// the previous public byte string. Jobs run to completion on first demand.
namespace sp17 {
struct Size {
    word proof,states;
    word total()const{return proof+states;}
};
inline word tree_bytes(word n,word u,word width,bool packed){
    const word cut=detail::ceil2(u);
    require(cut<=n);
    const word auth=packed?(auth_detail::opening_bits({n,u})+7)/8:
            18*(cut-u+u*(detail::lg(n)-detail::lg(cut)));
    return 32+u*width+auth;
}
inline word span_length(const Params& a){return a.k*a.ell;}
inline Size size_of(const Circuit& c,const Params& a){
    a.validate(c);
    word bytes=0,H=0;
    auto tree=[&](word n,word u,word width){
        bytes+=tree_bytes(n,u,width,a.short_tags);
    };
    auto table=[&](word length,word width){
        const word l=std::min(length,a.L);
        H+=length/l;
        tree(a.B*l,a.u,width*(length/l));
    };
    word n=a.k,s=a.slots(c);
    if(!a.joined)table(n*c.G,8);
    for(word i=0;i<a.d;++i){
        table(2*a.b*s+(a.joined && i==0?n*c.G:0),8);table(n,32);n/=a.g;
    }
    table(n*s+(a.joined && !a.d?n*c.G:0),8);
    word P=detail::lg(std::max(a.d?a.k:word(1),n*s));
    word fields=2*(a.d+1)+3*a.d*detail::lg(s)+3*P+2*detail::lg(detail::ceil2(H));
    word L=a.L;
    for(auto layer:a.layers){
        L/=layer.radix;
        fields+=2*layer.radix-1;
        tree(L*layer.expansion,layer.u,32*layer.radix);
    }
    return {bytes+32*(fields+L),8*c.G*a.intervals};
}

struct SpanAddress {
    word left,width,intervals,index;
    bool same_span(SpanAddress x) const {
        return left==x.left && width==x.width && intervals==x.intervals;
    }
    word answer()const{return left+index*(width/intervals);}
};
inline std::vector<SpanAddress> path(word t,word fanout){
    require(t && t<=word(1)<<40 && dyadic(fanout) && fanout>=4);
    std::vector<SpanAddress> out;
    word width=detail::ceil2(t),left=0;
    while(true){
        word count=std::min(width,fanout),step=width/count;
        word index=(t-left)/step;
        if(index)out.push_back({left,width,count,index});
        left+=step*index;
        if(left==t)break;
        width=step;
    }
    return out;
}

using Schedule=std::function<Params(word)>; // argument is span width in updates
template<class MachineType,class PlanType> struct Roll {
    const MachineType& c;
    word D,m;
    std::function<PlanType(word)> schedule;
    PlanType plan(SpanAddress q) const{
        require(dyadic(D) && D<=(word(1)<<40)/q.width);
        auto a=schedule(q.width);
        a.intervals=q.intervals;
        a.validate(c);
        require(span_length(a)==D*q.width);
        return a;
    }
    struct Item {
        SpanAddress q;
        size_t offset;
        Size size;
        State answer(const Bytes& proof,word G)const{
            const size_t first=offset+8*G*(q.index-1);
            State y(G);
            require(first<=proof.size() && G<=(proof.size()-first)/8);
            std::memcpy(y.data(),&proof[first],G*8);
            for(word v:y)require(v<p);
            return y;
        }
    };
    std::vector<Item> parse(word t,const Bytes& proof)const{
        std::vector<Item> jobs;
        size_t offset=0;
        if(t)for(auto q:path(t,m)){
            auto s=size_of(c,plan(q));
            require(s.total()<=proof.size()-offset);
            jobs.push_back({q,offset,s});
            offset+=s.total();
        }
        require(offset==proof.size());
        return jobs;
    }
    // The state is encoded at a prescribed location within the checkpoint.
    // The verifier is still given the claimed state as a separate input.
    State output(word t,const Bytes& proof)const{
        require(t>0);
        return parse(t,proof).back().answer(proof,c.G);
    }
    Bytes advance(const State& x,word t,const Bytes& old,word* work=nullptr,bool restart=false)const{
        require(t>0 && x.size()==c.G);
        auto previous=parse(restart?0:t-1,old);
        Bytes next;
        State state=x;
        for(auto q:path(t,m)){
            auto a=plan(q);
            const size_t offset=next.size();
            const Size size=size_of(c,a);
            auto it=std::find_if(previous.begin(),previous.end(),
                [&](const Item& earlier){return q.same_span(earlier.q);});
            if(it==previous.end()){
                auto result=prove(c,a,state);
                require(result.proof.size()==size.proof && 8*result.endpoints.size()==size.states);
                raw_append(next,result.endpoints.data(),size.states);
                append(next,result.proof);
                if(work)*work+=q.width;
            }else{
                require(it->size.total()==size.total());
                raw_append(next,&old[it->offset],size.total());
            }
            state=Item{q,offset,size}.answer(next,c.G);
        }
        return next;
    }
    bool check(const State& x,word t,const State& claimed,const Bytes& proof)const{
        if(!t)return false;
        try {
            State state=x;
            for(const auto& job:parse(t,proof)){
                const auto a=plan(job.q);
                Reader reader{proof,job.offset};
                Result result;
                for(word j=0;j<c.G*a.intervals;++j)result.endpoints.push_back(reader.scalar());
                result.proof=reader.take(job.size.proof);
                if(!verify(c,a,state,result))return false;
                state=job.answer(proof,c.G);
            }
            return state==claimed;
        }catch(const std::invalid_argument&){return false;}
    }
};
using Rolling=Roll<Circuit,Params>;
} // namespace sp17

