#pragma once
#include "rolling.hpp"

namespace sp17 {
// Expose at most one additional G-word state. A prefix that ends exactly
// at a certified boundary already includes this state in its final job.
template<class ScheduleType> struct Clocked {
    ScheduleType rolling; // The inner update contains D*stride native steps.
    word D,stride,warm; // replay all while floor(t/stride) <= warm
    word period(word t)const{
        require(dyadic(D) && dyadic(stride) && stride<=(word(1)<<40)/D);
        require(rolling.D==D*stride && t<=(word(1)<<40)/D);
        return t/stride>warm?t/stride:0;
    }
    word tail(word t)const{return t-period(t)*stride;}
    State output(word t,const Bytes& bytes)const{
        require(t>0);
        if(!tail(t))return rolling.output(period(t),bytes);
        word G=rolling.c.G;
        require(bytes.size()>=8*G);
        Reader r{bytes,bytes.size()-8*G};
        State end(G);
        for(auto& e:end)e=r.scalar();
        return end;
    }
    Bytes advance(const State& x,word t,const Bytes& old,word* work=nullptr)const{
        require(t>0 && x.size()==rolling.c.G && (t!=1 || old.empty()));
        word q=period(t),prev=period(t-1);
        Bytes result;
        if(q){
            size_t extra=tail(t-1)?8*x.size():0;
            require(old.size()>=extra);
            result.assign(old.begin(),old.end()-extra);
            if(q!=prev)result=rolling.advance(x,q,result,work,!prev);
        }
        if(tail(t)){
            const auto start=t==1?x:output(t-1,old);
            const auto end=rolling.c.run(start,D);
            raw_append(result,end.data(),8*x.size());
        }
        return result;
    }
    bool check(const State& x,word t,const State& y,const Bytes& proof)const{
        try {
            require(t && x.size()==rolling.c.G && y.size()==rolling.c.G);
            for(auto a:x)require(a<p);
            const word q=period(t),r=tail(t);
            if(!r)return rolling.check(x,q,y,proof);
            if(y!=output(t,proof))return false;
            State state=x;
            if(q){
                Bytes prefix(proof.begin(),proof.end()-8*x.size());
                state=rolling.output(q,prefix);
                if(!rolling.check(x,q,state,prefix))return false;
            }else if(proof.size()!=8*x.size())return false;
            return rolling.c.run(state,D*r)==y;
        }catch(const std::invalid_argument&){return false;}
    }
};
using Cadence=Clocked<Rolling>;
} // namespace sp17

