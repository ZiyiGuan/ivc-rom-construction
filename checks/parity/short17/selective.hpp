#pragma once
#include "qsmooth.hpp"

// A root sequence authenticating one chosen state of a fixed trajectory.
// All copies of a single span share the entire layer argument and roots.
namespace sp17 { namespace selective {
using direct::Machine;
using direct::Plan;
using direct::BoundaryClaim;

struct Layout {
    struct Stage {
        word bits,count,leaves,offset,bytes;
    };
    std::vector<Stage> stages;
    word visible=0,private_bytes=0;
    Layout(word G,word I) {
        const word n=detail::lg(I);
        require(n<=40 && G>0 && G<=(word(1)<<40)/I);
        // On ties prefer fewer stages, then larger groups closer to the input.
        struct Cost {word bytes=0,levels=0,bits=0;};
        Cost opt[41]{};
        auto choose=[&](word m,bool raw){
            Cost best{UINT64_MAX,0,0};
            for(word e=raw?0:1;e<=m;++e){
                word width=word(1)<<e;
                word full=(raw?8*G:32)*width;
                if(full>UINT32_MAX-48)break;
                word size=full-(raw?0:32)+32*(m-e)+opt[m-e].bytes;
                word levels=1+opt[m-e].levels;
                if(size<best.bytes || (size==best.bytes && levels<=best.levels))
                    best={size,levels,e};
            }
            require(best.bytes!=UINT64_MAX);
            return best;
        };
        for(word m=1;m<=n;++m)opt[m]=choose(m,false);
        const auto first=choose(n,true);
        visible=first.bytes;
        word left=n;
        do{
            const bool raw=stages.empty();
            const word e=raw?first.bits:opt[left].bits;
            left-=e;
            const word leaves=word(1)<<left,count=word(1)<<e;
            const word bytes=(raw?G*8:32)*count;
            stages.push_back({e,count,leaves,private_bytes,bytes});
            private_bytes+=leaves*bytes+(2*leaves-2)*32;
        }while(left);
    }
};

inline Bytes header(const Machine& c,const Plan& a,const State& x,const State& final,bool quad){
    a.validate(c);
    Plan one=a;one.intervals=1;
    Bytes data=one.statement(c,x,final);
    const word tag=quad?0x53454c5100000001ULL:0x53454c4300000001ULL;
    std::memcpy(data.data(),&tag,8);
    std::memcpy(data.data()+5*8,&a.intervals,8);
    return data;
}

inline Hash digest(word level,word leaves,word pos,const uint8_t* payload,word n){
    require(n<=UINT32_MAX-48 && pos && pos<2*leaves);
    const word role=pos>=leaves?1:2;
    Bytes frame=framing({0x03373154524f4853ULL,role,level,leaves,pos,n});
    raw_append(frame,payload,n);
    if(role==1)++auth_counts.leaves;else ++auth_counts.nodes;
    return auth_detail::hash(frame.data(),frame.size());
}
inline Hash pair(word level,word leaves,word pos,const Hash& l,const Hash& r){
    uint8_t buf[64];
    std::memcpy(buf,l.data(),32);std::memcpy(buf+32,r.data(),32);
    return digest(level,leaves,pos,buf,64);
}
inline Poly challenge(Coins& coins,BoundaryClaim& claim,word level,const Hash& root,word bits){
    coins.bind(300,Bytes(root.begin(),root.end()));
    if(!level)claim.theta=coins.scalar(0);
    for(word j=0;j<bits;++j)claim.time.push_back(coins.scalar(j+(level==0)));
    return detail::basis(claim.time,claim.time.size()-bits,bits);
}
inline void seal(Coins& coins,Ext value){
    Bytes msg;append(msg,value);coins.bind(301,msg);
}
inline BoundaryClaim prepare(const Layout& plan,const State& starts,word G,word stride,
                             Coins& coins,Bytes& cache){
    require(cache.empty() && starts.size()==plan.stages.front().count*plan.stages.front().leaves*G);
    cache.reserve(plan.private_bytes);
    BoundaryClaim claim;
    claim.time.resize(detail::lg(stride));
    Poly previous;
    for(word i=0;i<plan.stages.size();++i){
        auto s=plan.stages[i];
        require(cache.size()==s.offset);
        if(!i)raw_append(cache,starts.data(),8*starts.size());
        else raw_append(cache,previous.data(),32*previous.size());
        const word m=s.leaves;
        std::vector<Hash> tree(2*m);
        for(word j=0;j<m;++j)
            tree[m+j]=digest(i,m,m+j,cache.data()+s.offset+j*s.bytes,s.bytes);
        for(word j=m-1;j;--j)tree[j]=pair(i,m,j,tree[2*j],tree[2*j+1]);
        if(m>1)raw_append(cache,tree.data()+2,(2*m-2)*32);
        auto basis=challenge(coins,claim,i,tree[1],s.bits);
        if(!i){
            auto col=detail::geom(claim.theta,G);
            previous.resize(m*s.count);
            for(word j=0;j<previous.size();++j)
                previous[j]=detail::state_dot(col,starts.data()+j*G);
        }
        require(previous.size()==s.count*m);
        for(word j=0;j<m;++j){
            Ext v{};
            for(word k=0;k<s.count;++k)v=v+basis[k]*previous[j*s.count+k];
            previous[j]=v;
        }
        previous.resize(m);
    }
    require(previous.size()==1 && cache.size()==plan.private_bytes);
    claim.value=previous[0];seal(coins,claim.value);
    return claim;
}

// The selected group omits just its previously derived scalar.
// No hashing or trace work is needed between publication requests.
inline void disclose(const Layout& plan,const Bytes& cache,word j,Bytes& proof,word base=0){
    require(base<=cache.size() && plan.private_bytes<=cache.size()-base);
    const word begin=proof.size();
    for(word i=0;i<plan.stages.size();++i){
        const auto s=plan.stages[i];
        const word skip=j%s.count;
        j>>=s.bits;
        require(j<s.leaves);
        const auto* data=cache.data()+base+s.offset;
        const auto* group=data+s.bytes*j;
        if(!i)raw_append(proof,group,s.bytes);
        else{
            if(skip)raw_append(proof,group,skip*32);
            if(skip+1<s.count)raw_append(proof,group+(skip+1)*32,s.bytes-(skip+1)*32);
        }
        for(word p=j+s.leaves;p>1;p>>=1)
            raw_append(proof,data+s.bytes*s.leaves+32*((p^1)-2),32);
    }
    require(j==0 && proof.size()==begin+plan.visible);
}

inline BoundaryClaim recover(const Layout& plan,Reader& r,word G,word stride,word j,
                             Coins& coins,State& state){
    BoundaryClaim claim;
    claim.time.resize(detail::lg(stride));
    const word begin=r.pos;
    for(word i=0;i<plan.stages.size();++i){
        const auto s=plan.stages[i];
        const word skip=j%s.count;
        j>>=s.bits;require(j<s.leaves);
        Bytes payload;
        State raw;
        Poly group(s.count);
        if(!i){
            raw.resize(s.count*G);
            for(auto& v:raw){v=r.scalar();append(payload,v);}
            state.assign(raw.begin()+skip*G,raw.begin()+(skip+1)*G);
        }else{
            for(word k=0;k<s.count;++k){
                group[k]=k==skip?claim.value:r.ext();append(payload,group[k]);
            }
        }
        require(payload.size()==s.bytes);
        word p=j+s.leaves;
        Hash root=digest(i,s.leaves,p,payload.data(),payload.size());
        while(p>1){
            const Hash other=r.hash();
            root=p&1?pair(i,s.leaves,p/2,other,root):pair(i,s.leaves,p/2,root,other);
            p>>=1;
        }
        const auto basis=challenge(coins,claim,i,root,s.bits);
        if(!i){
            const auto col=detail::geom(claim.theta,G);
            for(word k=0;k<s.count;++k)group[k]=detail::state_dot(col,raw.data()+k*G);
        }
        claim.value=outer_detail::dot(group,basis);
    }
    require(j==0 && r.pos==begin+plan.visible);
    seal(coins,claim.value);
    return claim;
}


struct Prepared {
    Bytes common,cache;
    Bytes proof(const Machine& c,const Plan& a,word t)const{
        require(t && t<=a.N);
        const word j=std::min(t/(a.N/a.intervals),a.intervals-1);
        Bytes result=common;
        disclose(Layout(c.G,a.intervals),cache,j,result);
        return result;
    }
};
inline word common_size(const Machine& c,const Plan& a,bool quad){
    return 8*c.G+(quad?direct::smooth::QJob::size(c,a):direct::size_of(c,a)).proof;
}
inline State raw_starts(const State& x,const State& endpoints){
    require(x.size() && endpoints.size()>=x.size() && endpoints.size()%x.size()==0);
    State rows=x;
    rows.insert(rows.end(),endpoints.begin(),endpoints.end()-x.size());
    return rows;
}
inline Prepared prove(const Machine& c,const Plan& a,const State& x,bool quad){
    a.validate(c);
    Prepared p;
    std::vector<State> trace;
    const auto ends=c.execute(x,a.N,&trace,a.intervals,a.replay);
    State final(ends.end()-c.G,ends.end());
    Coins coins(header(c,a,x,final,quad));
    auto claim=prepare(Layout(c.G,a.intervals),raw_starts(x,ends),c.G,a.N/a.intervals,coins,p.cache);
    raw_append(p.common,final.data(),8*c.G);
    detail::Stream io(coins.state,p.common);
    if(quad)quadratic::run(c,a,x,final,std::move(trace),io,&claim);
    else direct::run(c,a,x,final,std::move(trace),io,&claim);
    require(p.common.size()==common_size(c,a,quad));
    return p;
}
inline bool verify(const Machine& c,const Plan& a,const State& x,bool quad,word t,
                   const State& y,const Bytes& proof){
    try{
        a.validate(c);
        require(t && t<=a.N && x.size()==c.G && y.size()==c.G);
        const word size=common_size(c,a,quad),stride=a.N/a.intervals;
        const Layout plan(c.G,a.intervals);
        require(size+plan.visible==proof.size());
        Reader r{proof},opening{proof,size};
        State final(c.G),anchor;
        for(auto& v:final)v=r.scalar();
        Coins coins(header(c,a,x,final,quad));
        const word j=std::min(t/stride,a.intervals-1);
        auto claim=recover(plan,opening,c.G,stride,j,coins,anchor);
        require(!opening.left());
        detail::Stream io(coins.state,r);
        if(quad)quadratic::run(c,a,x,final,{},io,&claim);
        else direct::run(c,a,x,final,{},io,&claim);
        require(r.pos==size);
        if(t==a.N)return final==y;
        return (t%stride?c.run(anchor,t%stride):anchor)==y;
    }catch(const std::invalid_argument&){return false;}
}
} } // namespace sp17::selective

// Same row windows as the explicit-anchor schedule, with an indexed
// checkpoint. The current path is a projection of the private bytes.
namespace sp17 { namespace selective {
namespace sm=direct::smooth;
template<bool Quad>
struct Indexed : std::conditional_t<Quad,sm::QJob,sm::Job>{
    using Base=std::conditional_t<Quad,sm::QJob,sm::Job>;
    static constexpr bool selective=true;
    BoundaryClaim claim;
    Bytes index;
    void pack(Bytes& dst)const{
        append(dst,claim.value);append(dst,claim.theta);
        sm::put(dst,claim.time);sm::put(dst,index);
        Base::pack(dst);
    }
    void load(Reader& r){
        claim.value=r.ext();claim.theta=r.ext();
        sm::get(r,claim.time);sm::get(r,index);Base::load(r);
    }
    void slice(const Machine& c,const Plan& a,const State& x,sm::Pass pass,word pos,word count){
        // The layer reduction consumes only y_N, which is the sole
        // stored endpoint. The starts already contain every raw anchor.
        Plan one=a;one.intervals=1;
        if(pass.layer){Base::slice(c,one,x,pass,pos,count);return;}
        this->extend_trajectory(c,one,x,pos,count);
        if(pos+count<a.N)return;
        const auto raw=extract(a,c.G);
        Coins coins(header(c,a,x,this->cur,Quad));
        claim=prepare(Layout(c.G,a.intervals),raw,c.G,a.N/a.intervals,coins,index);
        index.erase(index.begin(),index.begin()+raw.size()*8);
        const auto params=a.inside();
        detail::Stream io(coins.state,this->result.proof);
        detail::Ledger book{io,params,0,{},{}};
        book.add(a.N,c.G,false,detail::lift(this->starts));
        this->alpha=io.coins.scalar(0);this->rho=io.coins.scalar(1);
        this->seed=io.coins.state;this->out=detail::geom(this->alpha,c.G);
        this->cur.clear();
    }
    void close(const Machine& c,const Plan& a,const State& x){
        sm::Job::close(c,a,x,Quad,&claim);
        State raw=extract(a,c.G);
        Bytes cache;
        cache.reserve(raw.size()*8+index.size());
        raw_append(cache,raw.data(),raw.size()*8);append(cache,index);
        index=std::move(cache);
    }
    State extract(const Plan& a,word g)const{
        require(this->starts.size()==a.N*g);
        State raw(a.intervals*g);
        for(word i=0;i<a.intervals;++i)
            std::copy_n(this->starts.data()+g*i*(a.N/a.intervals),g,raw.data()+g*i);
        return raw;
    }
    static Size size(const Machine& c,const Plan& a){
        return {common_size(c,a,Quad)-8*c.G+Layout(c.G,a.intervals).visible,8*c.G};
    }
    static word cache_offset(const Machine& c,const Plan& a){return 8*c.G+common_size(c,a,Quad);}
    static word retained(const Machine& c,const Plan& a){
        return common_size(c,a,Quad)+Layout(c.G,a.intervals).private_bytes;
    }
    static Bytes present(const Machine& c,const Plan& a,word t,const Bytes& data){
        const word base=cache_offset(c,a);
        require(t && t<=a.N && data.size()>=base);
        Bytes dst;
        const Layout layout(c.G,a.intervals);
        dst.reserve(base+layout.visible);
        dst.insert(dst.end(),data.begin(),data.begin()+base);
        disclose(layout,data,std::min(t/(a.N/a.intervals),a.intervals-1),dst,base);
        return dst;
    }
    static bool check_at(const Machine& c,const Plan& a,const State& x,word t,const State& y,const Bytes& b){
        return verify(c,a,x,Quad,t,y,b);
    }
};
using Schedule=sm::Timeline<Indexed<false>>;
using QSchedule=sm::Timeline<Indexed<true>>;
} }
