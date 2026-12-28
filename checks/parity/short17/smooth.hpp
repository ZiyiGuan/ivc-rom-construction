#pragma once
#include "direct_rolling.hpp"
#include "input_gram.hpp"
#include "projected_tail.hpp"
#include "seven_moments.hpp"

// A single unfinished prefix argument. No persistent worker, pointer into
// a prior invocation or external witness. The direct verifier is unchanged.
namespace sp17 { namespace direct { namespace smooth {
namespace md=moments_detail;
struct Pass {
    word layer,first,bits;
    bool narrow=false,features=false,projected=false,fastmoments=false;
    static std::vector<Pass> list(const Machine& c,word N,bool narrow=false,bool features=false,
                                  bool deeper=false,bool projected=false,bool fastmoments=false){
        std::vector<Pass> v{{0,0,0}}; // trajectory
        for(word i=c.steps.size();i;--i){
            const word s=c.steps[i-1].input,m=detail::lg(s);
            const word cap=63-__builtin_clzll(4+4*s/N);
            if((features && i==2 && gram::eligible(c.G,s)) || (deeper && i==3 && gram::eligible2(c.G,s))){
                v.push_back({i,0,m,narrow,true});continue;
            }
            if(!m)v.push_back({i,0,0,narrow});
            for(word a=0;a<m;){
                bool tight=narrow && !(i==1 && s<=4);
                word e=md::group_bits(a,m-a,cap,tight);
                const bool tail=projected && i==4 && a && e==1 && a+e==m &&
                                  c.G<=4 && N>=512 && s>=(c.G==4?512:128);
                const bool seven=fastmoments && a && e>=5 && a+e<m;
                v.push_back({i,a,e,narrow,false,tail,seven});a+=e;
            }
        }
        return v;
    }
};
template<class T> void put(Bytes& dst,const std::vector<T>& src){
    append(dst,word(src.size()));raw_append(dst,src.data(),src.size()*sizeof(T));
}
template<class T> void get(Reader& r,std::vector<T>& dst){
    word n=r.scalar();require(n<=r.left()/sizeof(T));
    dst.resize(n);
    if(n)std::memcpy(dst.data(),r.data.data()+r.pos,n*sizeof(T));
    r.pos+=n*sizeof(T);
}
// Read-only table of the rows after a common prefix of height layers.
// Valid only for the duration of one slice. An empty view starts at x_t.
struct Source {
    const State* rows=nullptr;
    word height=0;
    const word* data(const Machine& c,word N,word layer,word row)const{
        require(rows && height && height<layer && row<N);
        const word width=c.steps[height].input;
        require(rows->size()==N*width);
        return rows->data()+row*width;
    }
};

struct Job {
    static constexpr bool selective=false;
    State starts,cur;
    Result result;
    Hash seed{};
    Ext alpha{},rho{},claimed{},shifted{},target{},constant{};
    Poly out,prev,B,D,w,basis,linear,q,tail,diag;
    void pack(Bytes& dst)const{
        append(dst,seed);
        for(Ext e:{alpha,rho,claimed,shifted,target,constant})append(dst,e);
        put(dst,starts);put(dst,cur);put(dst,result.endpoints);put(dst,result.proof);
        for(const auto* v:{&out,&prev,&B,&D,&w,&basis,&linear,&q,&tail,&diag})put(dst,*v);
    }
    void load(Reader& r){
        seed=r.hash();
        for(auto* e:{&alpha,&rho,&claimed,&shifted,&target,&constant})*e=r.ext();
        get(r,starts);get(r,cur);get(r,result.endpoints);get(r,result.proof);
        for(auto* v:{&out,&prev,&B,&D,&w,&basis,&linear,&q,&tail,&diag})get(r,*v);
        require(!r.left());
    }
    void extend_trajectory(const Machine& c,const Plan& plan,const State& x,word begin,word count){
        const word G=c.G,N=plan.N;
        if(!begin)cur=x;
        require(cur.size()==G && starts.size()==begin*G);
        State a(c.max_width),b(c.max_width),squares;
        std::copy(cur.begin(),cur.end(),a.begin());
        for(word j=begin;j<begin+count;++j){
            starts.insert(starts.end(),a.begin(),a.begin()+G);
            for(const auto& layer:c.steps){evaluate_row(layer,a.data(),b.data(),squares);a.swap(b);}
            if((j+1)%(N/plan.intervals)==0)
                result.endpoints.insert(result.endpoints.end(),a.begin(),a.begin()+G);
        }
        cur.assign(a.begin(),a.begin()+G);
    }
    void trajectory(const Machine& c,const Plan& plan,const State& x,word begin,word count,bool quad=false){
        extend_trajectory(c,plan,x,begin,count);
        const word G=c.G,N=plan.N;
        if(begin+count<N)return;
        const auto params=plan.inside();
        detail::Stream io(quad?quadratic::statement(c,plan,x,result.endpoints):plan.statement(c,x,result.endpoints),&result.proof,nullptr);
        detail::Ledger book{io,params,0,{},{}};
        book.add(N,G,false,detail::lift(starts));
        alpha=io.coins.scalar(0);rho=io.coins.scalar(1);
        seed=io.coins.state;out=detail::geom(alpha,G);
        cur.clear();
    }
    void close(const Machine& c,const Plan& plan,const State& x,bool quad=false,const BoundaryClaim* selected=nullptr){
        // Regenerate the tree instead of carrying it across calls.
        const auto params=plan.inside();
        Bytes root;
        detail::Stream io(seed,root);
        detail::Ledger book{io,params,0,{},{}};
        book.add(plan.N,c.G,false,detail::lift(starts));
        require(root.size()==32 && result.proof.size()>=32 &&
                std::equal(root.begin(),root.end(),result.proof.begin()));
        io.dst=&result.proof;io.coins.state=seed;
        close_layered(c,plan,x,result.endpoints,io,book,prev,out,
                      detail::geom(alpha,c.G),rho,claimed,shifted,quad?target:io.coins.scalar(0),quad,selected);
    }
    static void combine(Poly& a,Poly&& b){
        if(a.empty())a=std::move(b);
        else{
            require(a.size()==b.size());
            for(word j=0;j<a.size();++j)a[j]=a[j]+b[j];
        }
    }
    // A contiguous interval of tensor weights takes count + O(log N)
    // nodes up to a constant. Zero divisors never require an inverse.
    Poly weights(bool top,word N,word pos,word count)const {
        require(pos<N && count && count<=N-pos);
        if(top){
            Poly values(count);
            Ext z=epow(rho,pos);
            for(auto& v:values){v=z;z=z*rho;}
            return values;
        }
        require(prev.size()==detail::lg(N));
        Poly values(count);
        auto visit=[&](auto& self,word base,word size,word bits,Ext value)->void{
            if(base+size<=pos || base>=pos+count)return;
            if(size==1){values[base-pos]=value;return;}
            const Ext right=value*prev[bits-1];
            self(self,base,size/2,bits-1,value-right);
            self(self,base+size/2,size/2,bits-1,right);
        };
        visit(visit,0,N,prev.size(),one);
        return values;
    }

    void gram_slice(const Machine& c,const Plan& plan,word pos,word count,bool quad,word layer){
        const word G=c.G,N=plan.N;
        const bool top=c.steps.size()==layer,second=layer==3;
        require((second || layer==2) && starts.size()==G*N && c.steps.size()>=layer);
        gram::accumulate(q,starts.data()+pos*G,G,weights(top,N,pos,count),second);
        if(pos+count<N)return;
        detail::Stream io(seed,result.proof);
        Poly b,d,z,X,Z;
        constant=c.steps[layer-1].scatter(out,b,d);
        auto begin=[&](Ext sum){
            if(top){
                target=io.scalar(quad?210:200,sum);
                shifted=target+constant*esum(rho,N)-
                    epow(rho,N-1)*detail::state_dot(detail::geom(alpha,G),&result.endpoints[result.endpoints.size()-G]);
            }else{
                target=quad?claimed-constant:io.scalar(200,sum);
                require(target==sum && target+constant==claimed);
            }
        };
        auto next=[&](Poly msg){
            target=io.round(quad?211:201,target,std::move(msg),quad?2:3);
            return io.challenge;
        };
        gram::wire(c,plan,starts,q,b,d,quad,begin,next,z,X,Z,second);
        q.clear();
        out=detail::basis(z,0,z.size());
        if(quad){
            prev=quadratic::row_bits(io,N,top,rho,prev,X,Z,b[0],target);
            Ext u=io.scalar(213,X[0]);
            target=quadratic::descend(out,d,b[0],target,u,io.coins.scalar(0));
            claimed=target;
        }else{
            auto weight=weights(top,N,0,N);
            const auto coeff=outer_detail::dot(d,out);
            prev.clear();
            while(X.size()>1){
                next(row_message(X,weight,b[0],coeff));
                fold_pair(X,weight,io.challenge);prev.push_back(io.challenge);
            }
            claimed=io.scalar(202,X.front());
            require(target==weight[0]*claimed*(b[0]+coeff*claimed));
        }
        seed=io.coins.state;
    }

    void slice(const Machine& c,const Plan& plan,const State& x,Pass pass,word pos,word count,Source source={}){
        const word i=pass.layer,a=pass.first,e=pass.bits;
        if(!i){trajectory(c,plan,x,pos,count);return;}
        if(pass.features){gram_slice(c,plan,pos,count,false,i);return;}
        const word N=plan.N,G=c.G,s=c.steps[i-1].input,width=s>>a;
        const bool last=a+e==detail::lg(s),initial=i==c.steps.size();
        require(starts.size()==G*N && result.endpoints.size()==G*plan.intervals);
        if(!a && !pos){
            constant=c.steps[i-1].scatter(out,B,D);
            basis={one};out.clear();
        }
        require(B.size()==width && D.size()==width && basis.size()==(word(1)<<a));
        const bool reuse=pass.narrow && i==1 && s<=4;
        require(!pass.projected || (i==4 && last && a && e==1));
        require(tail.size()==(last&&!reuse&&!pass.projected?pos*width:0));
        const word lanes=std::min(plan.workers,count);
        std::vector<State> scratch,squares(lanes);
        if(!pass.projected && source.height+1<i)scratch.assign(lanes,State(2*c.max_width));
        auto raw=[&](word lane,word row)->const word*{
            const word* src=source.height?source.data(c,N,i,pos+row):starts.data()+(pos+row)*G;
            for(word r=source.height;r+1<i;++r){
                word* dst=scratch[lane].data()+(r&1)*c.max_width;
                evaluate_row(c.steps[r],src,dst,squares[lane]);src=dst;
            }
            return src;
        };
        const Poly weight=weights(initial,N,pos,count);
        Poly l0,q0,t0(last&&!pass.projected?count*width:0);
        if(pass.projected){
            // Retain the two projected polynomials in w. Once the
            // missing difference moment has fixed the coin, evaluate
            // their folded combination directly at the starting rows.
            if(!pos)w=projected_tail::compile(c,basis,nullptr,plan.workers);
            q0.resize(3);
            q0[2]=projected_tail::collect(w,starts.data()+pos*G,G,weight,plan.workers);
        }else if(s==1){
            l0.resize(1);q0.resize(1);
            for(word j=0;j<count;++j){
                word v=raw(0,j)[0];t0[j].c[0]=v;
                l0[0]=l0[0]+weight[j]*v;
                q0[0]=q0[0]+weight[j]*mul(v,v);
            }
        }else if(!a){
            l0.resize(lanes*s);md::initial(raw,weight,lanes,s,e,l0,q0,t0);
        }else if(pass.fastmoments && count>=16*lanes){
            require(!last && e>=5);
            q0=seven_moments::collect(raw,weight,lanes,basis,width,e);
        }else md::later(raw,weight,lanes,basis,width,e,q0,t0);
        combine(q,std::move(q0));if(!a)combine(linear,std::move(l0));
        if(!reuse)tail.insert(tail.end(),t0.begin(),t0.end());
        if(pos+count<N)return;
        if(reuse){
            require(last && !a);
            tail=detail::lift(starts);
        }
        require(linear.size()==width && q.size()==(width>>e)*md::power3(e));
        detail::Stream io(seed,result.proof);
        auto begin=[&](Ext sum){
            target=io.scalar(200,sum);
            if(initial)shifted=target+constant*esum(rho,N)-
                epow(rho,N-1)*detail::state_dot(detail::geom(alpha,G),&result.endpoints[result.endpoints.size()-G]);
            else require(target+constant==claimed);
        };
        slot_detail::Cubic cubic(D);
        if(s==1)begin(B.front()*linear.front()+D.front()*q.front());
        for(word r=0;r<e;++r){
            const State addr=md::addresses(width>>r,e-r);
            if(a && !r){
                require(diag.size()==addr.size());
                for(word j=0;j<addr.size();++j)q[addr[j]]=diag[j];
            }
            for(word j=0;j<cubic.delta.size();++j){
                const word k=addr[2*j];
                cubic.diag[2*j]=q[k];cubic.diag[2*j+1]=q[k+1];cubic.delta[j]=q[k+2];
            }
            if(!a && !r)begin(cubic.initial()+mixed_detail::initial(B,linear));
            const Ext z=cubic.round([&](Poly msg){
                mixed_detail::correct(msg,B,linear);
                target=io.round(201,target,std::move(msg));return io.challenge;
            });
            fold_pair(B,linear,z);
            if(r+1<e)md::contract(q,z);
            if(pass.projected)
                projected_tail::project_folded(std::move(w),z,starts,G,plan.workers,tail);
            else if(last)fold_dense(tail,z);
            basis=slot_detail::extend(basis,z);
        }
        q.clear();D=std::move(cubic.D);diag=std::move(cubic.diag);
        if(last){
            require(tail.size()==N && B.size()==1 && D.size()==1);
            w=weights(initial,N,0,N);prev.clear();
            while(tail.size()>1){
                target=io.round(201,target,row_message(tail,w,B[0],D[0]));
                fold_pair(tail,w,io.challenge);prev.push_back(io.challenge);
            }
            claimed=io.scalar(202,tail.front());
            require(target==w[0]*claimed*(B[0]+D[0]*claimed));
            out=std::move(basis);
            B.clear();linear.clear();D.clear();diag.clear();tail.clear();w.clear();
        }
        seed=io.coins.state;
    }
    static Size size(const Machine& c,const Plan& a){return size_of(c,a);}
    static bool verify_span(const Machine& c,const Plan& a,const State& x,const Result& y){
        return direct::verify(c,a,x,y);
    }
};

// Public deadlines. A job for prefix n runs on (start,stop] and is
// published at stop, remaining usable until the next replacement.
struct Window {word n=0,start=0,stop=0;};
template<class Prover=Job>
struct Timeline {
    const Machine& c;
    word horizon,warm,stride;
    std::map<word,Plan> plans;
    bool compact=false,weighted=false,cache=false,narrow=false,features=false,deeper=false,reuse=false;
    bool projected=false,fastmoments=false;
    std::vector<Window> windows()const{
        std::vector<Window> v;
        word start=0,stop=warm;
        for(const auto& item:plans){
            const word n=item.first;
            v.push_back(compact?Window{n,start,stop}:Window{n,n/4,n/2});
            start=stop;stop=n;
        }
        return v;
    }
    void validate()const{
        require(dyadic(horizon) && dyadic(warm) && dyadic(stride) &&
                warm>=2 && warm<=horizon/2 && horizon<=word(1)<<40 && stride<=warm);
        require(!plans.empty() && plans.rbegin()->first==horizon);
        word last=0;
        for(auto k:windows()){
            const auto& a=plans.at(k.n);a.validate(c);
            require(a.N==k.n && a.intervals==k.n/stride);
            require(k.start<k.stop && k.stop<k.n && (last?k.stop<=last:k.stop==warm));
            require(!last || (compact?k.n>last:k.n==2*last));
            last=k.n;
        }
    }
    word active(word t)const{
        require(t<=horizon);
        word n=0;for(auto k:windows())if(k.stop<=t)n=k.n;
        return n;
    }
    Window window(word t)const{
        for(auto k:windows())if(k.start<t && t<=k.stop)return k;
        return {};
    }
    word pending(word t)const{return window(t).n;}
    // Map a time fraction to an integer row index using a fixed public
    // weight per pass. Every row is served once, with no fractional state.
    word inherited(Window k)const{
        return Prover::selective && reuse && stride==1 && k.start ? active(k.start) : 0;
    }
    word progress(const std::vector<Pass>& passes,Window k,word t)const{
        require(k.start<=t && t<=k.stop);
        auto weight=[&](Pass p)->word{
            if(!weighted)return 1;
            if(!p.layer)return 12;
            return p.layer+word(p.first==0 && p.layer>=2)*2;
        };
        word total=0;
        for(Pass p:passes)total+=weight(p);
        const word duration=k.stop-k.start;
        const __uint128_t skipped=__uint128_t(inherited(k))*weight(passes.front());
        const __uint128_t amount=__uint128_t(total)*k.n-skipped;
        __uint128_t work=skipped+amount*(t-k.start)/duration;
        word prior=0;
        for(Pass p:passes){
            if(work<__uint128_t(k.n)*weight(p))return prior+word(work/weight(p));
            work-=__uint128_t(k.n)*weight(p);prior+=k.n;
        }
        return prior;
    }
    void service(Prover& job,Window k,word t,const State& x)const{
        const auto& a=plans.at(k.n);
        const auto passes=Pass::list(c,k.n,narrow,features,deeper,projected,fastmoments);
        const word end=progress(passes,k,t);
        for(word row=progress(passes,k,t-1);row<end;){
            word count=std::min(k.n-row%k.n,end-row);
            job.slice(c,a,x,passes.at(row/k.n),row%k.n,count);row+=count;
        }
        if(t==k.stop)job.close(c,a,x);
    }
    word public_size(word t)const{
        word n=active(t);
        return (t?8*c.G:0)+(n?Prover::size(c,plans.at(n)).total():0);
    }
    word retained_base(word t)const{
        if constexpr(Prover::selective){
            if(word n=active(t))return 8*c.G+Prover::retained(c,plans.at(n));
        }
        return public_size(t);
    }
    State output(const Bytes& bytes)const{
        Reader r{bytes};State y(c.G);for(auto& v:y)v=r.scalar();return y;
    }
    Bytes publish(word t,const Bytes& checkpoint)const{
        if constexpr(Prover::selective){
            if(t<horizon && active(t))return Prover::present(c,plans.at(active(t)),t,checkpoint);
        }
        word n=public_size(t);require(n<=checkpoint.size());
        return Bytes(checkpoint.begin(),checkpoint.begin()+n);
    }
    template<class FinalIndex=std::nullptr_t>
    Bytes advance(const State& x,word t,const Bytes& old,FinalIndex final_index=nullptr)const{
        require(t && t<=horizon && x.size()==c.G);
        const word old_len=retained_base(t-1);
        require(old.size()>=old_len);
        const bool drain=cache && active(t-1)==horizon;
        const bool indexed=Prover::selective && stride==1;
        Bytes dst;
        dst.reserve(old.size()+8*c.G);
        const Window k=window(t);const word n=k.n;
        Prover job;
        if(n && t>k.start+1){
            Reader r{old,old_len};job.load(r);
        }else require(old.size()==old_len+(drain&&!indexed?(horizon-t)*8*c.G:0));
        // The previous active index already contains the first h rows
        // and its header contains row h. A suspended job only serializes
        // the additional rows. No reference across invocations is needed.
        const word h=inherited(k);
        if constexpr(Prover::selective){
            if(h){
                require(h==active(t-1) && h<n);
                word offset=Prover::cache_offset(c,plans.at(h));
                require(offset+8*c.G*h<=old_len);
                job.starts.insert(job.starts.begin(),c.G*h,word(0));
                std::memcpy(job.starts.data(),old.data()+offset,8*c.G*h);
                if(t==k.start+1){
                    job.cur.resize(c.G);
                    std::memcpy(job.cur.data(),old.data()+8*c.G,8*c.G);
                }
            }
        }
        if(n)service(job,k,t,x);
        if(drain){
            // The final output already appears in the certified anchors.
            word offset=t==horizon?8*c.G*plans.at(horizon).intervals:old_len;
            if constexpr(Prover::selective){
                if(t==horizon)offset=8*c.G;
                else if(indexed)offset=Prover::cache_offset(c,plans.at(horizon))+8*c.G*t;
            }
            require(offset+8*c.G<=old.size());
            raw_append(dst,old.data()+offset,8*c.G);
        }else if(cache && job.starts.size()>=(t+1)*c.G){
            raw_append(dst,job.starts.data()+t*c.G,8*c.G);
        }else{
            const State y=c.run(t==1?x:output(old),1);
            raw_append(dst,y.data(),8*c.G);
        }
        if(n && t==k.stop){
            const auto& e=job.result.endpoints;
            if constexpr(Prover::selective){
                raw_append(dst,e.data()+e.size()-c.G,8*c.G);
                append(dst,job.result.proof);
                if constexpr(!std::is_same_v<FinalIndex,std::nullptr_t>){
                    if(n==horizon){
                        final_index(job,true);
                        append(dst,job.index);
                        return dst;
                    }
                }
                append(dst,job.index);
            }else{
                raw_append(dst,e.data(),8*e.size());append(dst,job.result.proof);
            }
        }else if(active(t)){
            require(old_len>=8*c.G);
            dst.insert(dst.end(),old.begin()+8*c.G,old.begin()+old_len);
        }
        require(dst.size()==retained_base(t));
        if constexpr(Prover::selective){
            if(t==horizon)return Prover::present(c,plans.at(horizon),t,dst);
        }
        if(n && t<k.stop){
            if constexpr(Prover::selective && !std::is_same_v<FinalIndex,std::nullptr_t>){
                if(n==horizon && !job.index.empty())final_index(job,false);
            }
            if(h)job.starts.erase(job.starts.begin(),job.starts.begin()+h*c.G);
            job.pack(dst);
        }
        else if(cache && n==horizon && !indexed){
            require(job.starts.size()==horizon*c.G);
            raw_append(dst,job.starts.data()+(t+1)*c.G,8*(horizon-t-1)*c.G);
        }else if(drain && t<horizon && !indexed){
            raw_append(dst,old.data()+old_len+8*c.G,8*(horizon-t-1)*c.G);
        }
        return dst;
    }
    bool check(const State& x,word t,const State& y,const Bytes& proof)const{
        try{
            require(t && t<=horizon && x.size()==c.G && y.size()==c.G);
            require(proof.size()==public_size(t) && output(proof)==y);
            const word n=active(t);
            if(!n)return c.run(x,t)==y;
            const auto& a=plans.at(n);
            if constexpr(Prover::selective){
                return Prover::check_at(c,a,x,t,y,Bytes(proof.begin()+8*c.G,proof.end()));
            }
            Result certificate;
            Reader r{proof,8*c.G};
            certificate.endpoints.resize(a.intervals*c.G);
            for(auto& v:certificate.endpoints)v=r.scalar();
            certificate.proof=r.take(r.left());
            if(!Prover::verify_span(c,a,x,certificate))return false;
            const word end=(t/stride)*c.G;
            State z(certificate.endpoints.begin()+end-c.G,certificate.endpoints.begin()+end);
            return (t%stride?c.run(z,t%stride):z)==y;
        }catch(const std::invalid_argument&){return false;}
    }
};
using Schedule=Timeline<>;
} } } // namespace sp17::direct::smooth

