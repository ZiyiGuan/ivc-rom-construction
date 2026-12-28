#pragma once
#include "span.hpp"
#ifdef SP17_COUNT_ROWS
#include <atomic>
#endif
#include "mixed.hpp"
#include "moments.hpp"
#include "rank.hpp"
#include "fast_layer.hpp"
#include "fast_scatter.hpp"

// State-only commitment for a layered, deterministic transition. The
// original input and all announced boundaries form the public statement.
namespace sp17 { namespace direct {

struct Layer {
    struct Edge{word index,factor;};
    struct Pair{word slot,b,d;};
    word input;
    State bias,offset,pair_offset;
    std::vector<Pair> packed;
    std::vector<Edge> edges;
#ifdef SP17_FAST_SCATTER
    CompiledScatter transpose;
#endif
    Layer(word n,const std::vector<Affine>& forms):input(n){
        require(dyadic(n) && dyadic(forms.size()) && n<=1ULL<<30 && forms.size()<=1ULL<<30);
        for(const auto& form:forms){
            require(form.constant<p);
            bias.push_back(form.constant);
            offset.push_back(edges.size());
            pair_offset.push_back(packed.size());
            for(auto [k,c]:form.terms){
                require(k/2<n && c && c<p);
                edges.push_back({k,c});
                if(packed.size()==pair_offset.back() || packed.back().slot!=k/2)
                    packed.push_back({k/2,0,0});
                (k&1?packed.back().d:packed.back().b)=c;
            }
        }
        offset.push_back(edges.size());
        pair_offset.push_back(packed.size());
        if(packed.size()*2!=edges.size()){
            // Preserve the single-term kernel on partially paired forms.
            std::vector<Pair>().swap(packed);
        }
#ifdef SP17_FAST_SCATTER
        transpose=CompiledScatter(*this);
#endif
    }
    word output()const{return bias.size();}
    void eval(const word* src,word* dst) const{
        if(!packed.empty()){
            for(word i=0;i<output();++i){
                word y=bias[i];
                for(word j=pair_offset[i];j<pair_offset[i+1];++j){
                    auto e=packed[j];
                    word x=src[e.slot];
                    y=add(y,mul(x,add(e.b,mul(x,e.d))));
                }
                dst[i]=y;
            }
            return;
        }
        for(word i=0;i<output();++i){
            word y=bias[i];
            for(word j=offset[i];j<offset[i+1];++j){
                auto e=edges[j];
                word x=src[e.index/2];
                if(e.index&1)x=mul(x,x);
                y=add(y,mul(e.factor,x));
            }
            dst[i]=y;
        }
    }
    Ext scatter(const Poly& u,Poly& B,Poly& D)const{
#ifdef SP17_FAST_SCATTER
        return transpose.apply(u,B,D);
#else
        return scatter_reference(u,B,D);
#endif
    }
    Ext scatter_reference(const Poly& u,Poly& B,Poly& D)const{
        require(u.size()==output());
        B.assign(input,zero);D.assign(input,zero);
        Ext c{};
        for(word i=0;i<output();++i){
            c=c+u[i]*bias[i];
            for(word j=offset[i];j<offset[i+1];++j){
                auto e=edges[j];
                auto& h=(e.index&1?D:B)[e.index/2];
                h=h+u[i]*e.factor;
            }
        }
        return c;
    }
};

#ifdef SP17_COUNT_ROWS
inline std::atomic<word> layer_calls{0};
#endif
inline void evaluate_row(const Layer& layer,const word* input,word* output,State& squares){
#ifdef SP17_COUNT_ROWS
    layer_calls.fetch_add(1,std::memory_order_relaxed);
#endif
#ifdef SP17_FAST_LAYER
    fast_layer(layer,input,output,squares);
#else
    (void)squares;
    layer.eval(input,output);
#endif
}
struct Machine {
    word G,max_width;
    std::vector<Layer> steps;
    State descriptor;
    explicit Machine(std::vector<Layer> a):G(0),max_width(0),steps(std::move(a)){
        require(!steps.empty());
        G=steps.front().input;
        word n=G;
        descriptor={G,steps.size()};
        for(const auto& layer:steps){
            require(n==layer.input);
            n=layer.output();
            max_width=std::max(max_width,n);
            descriptor.push_back(n);
            for(word j=0;j<n;++j){
                descriptor.push_back(layer.bias[j]);
                descriptor.push_back(layer.offset[j+1]-layer.offset[j]);
                for(word k=layer.offset[j];k<layer.offset[j+1];++k){
                    descriptor.push_back(layer.edges[k].index);
                    descriptor.push_back(layer.edges[k].factor);
                }
            }
        }
        require(n==G);
    }
    State run(const State& x,word n)const{return execute(x,n);}
    // Use identical layer kernels for proving and the baseline.
    State execute(const State& x,word N,std::vector<State>* trace=nullptr,word intervals=1,bool only_starts=false)const{
        require(x.size()==G && N && intervals && N%intervals==0);
        for(auto v:x)require(v<p);
        State y;
        State a(max_width),b(max_width),squares;
        std::copy(x.begin(),x.end(),a.begin());
        if(trace){
            trace->resize(only_starts?1:steps.size());
            for(word r=0;r<trace->size();++r)(*trace)[r].resize(N*steps[r].input);
        }
        for(word t=0;t<N;++t){
            for(word r=0;r<steps.size();++r){
                const auto& layer=steps[r];
                if(trace && r<trace->size())std::copy_n(a.data(),layer.input,&(*trace)[r][t*layer.input]);
                evaluate_row(layer,a.data(),b.data(),squares);
                a.swap(b);
            }
            if((t+1)%(N/intervals)==0)y.insert(y.end(),a.begin(),a.begin()+G);
        }
        return y;
    }
};

struct Plan {
    word N,L,B,u;
    Layers layers;
    word intervals=1,workers=1;
    bool short_tags=false;
    bool replay=false; // prover-only, no impact on the wire format
    bool factored=true; // independent of the statement
    bool differences=false; // Lossless terminal encoding, no new oracle frames.
    bool quadpack=false; // condition the first two block challenges
    Params inside()const{return {N,1,2,1,0,L,B,u,layers,intervals,workers,false,short_tags,differences,quadpack};}
    void validate(const Machine& c)const{
        require(!quadpack || (differences && layers.empty()));
        require(dyadic(N) && N<=(word(1)<<40)/c.max_width);
        require(workers>=1 && workers<=64);
        require(dyadic(intervals) && intervals<=N);
        outer_detail::check_plan(L,B,u,layers);
        require(c.G<=L && L<=N*c.G && N*c.G/L<=word(1)<<24);
        if(short_tags){
            require(u<=4096);
            for(auto l:layers)require(l.u<=4096);
        }
    }
    Bytes statement(const Machine& c,const State& x,const State& y) const{
        validate(c);
        require(x.size()==c.G && y.size()==intervals*c.G);
        Bytes h=framing({0x4452435400000001ULL,N,L,B,u,intervals,layers.size(),c.descriptor.size(),word(short_tags)+2*word(quadpack)});
        for(auto l:layers){append(h,l.expansion);append(h,l.radix);append(h,l.u);}
        for(word v:c.descriptor)append(h,v);
        for(word v:x){require(v<p);append(h,v);}
        for(word v:y){require(v<p);append(h,v);}
        return h;
    }
};

inline Poly row_message(const Poly& v,const Poly& w,Ext B,Ext D){
    auto c=joint_round(v,w);
    for(auto& x:c)x=x*D;
    if(B!=zero){
        for(word start=0;start<v.size();start+=word(1)<<20){
            const word end=std::min<word>(v.size(),start+(word(1)<<20));
            cubic_detail::Sum<false> lo{},hi{};
            for(word j=start;j<end;j+=2){
                lo.add_product(w[j],v[j]);
                hi.add_product(w[j+1]-w[j],v[j+1]-v[j]);
            }
            c[0]=c[0]+B*lo.finish();
            c[1]=c[1]+B*hi.finish();
        }
    }
    return c;
}

inline Ext row_at(const Poly& prev,const Poly& z,Ext rho,bool geometric){
    Ext u=one;
    if(!geometric)require(prev.size()==z.size());
    for(word j=0;j<z.size();++j){
        if(geometric){u=u*(one-z[j]+z[j]*rho);rho=rho*rho;}
        else u=u*((one-z[j])*(one-prev[j])+z[j]*prev[j]);
    }
    return u;
}

// A selective proof binds a single scalar for the whole vector of starts.
// Its temporal basis has zeros in all low bits of the interval length.
struct BoundaryClaim {Ext value{},theta{}; Poly time; word live=0;};

inline void close_layered(const Machine& c,const Plan& plan,const State& x,const State& y,
                          detail::Stream& io,detail::Ledger& book,const Poly& prev,
                          const Poly& out,const Poly& wire,Ext rho,Ext claimed,Ext shifted_target,Ext zeta,bool quadratic=false,
                          const BoundaryClaim* selected=nullptr){
    using namespace detail;
    const word N=plan.N,G=c.G;
    auto& E=book.tables.front();
    const Ext shift=quadratic?zeta*zeta:zeta;
    book.target=claimed+shift*shifted_target;
    if(selected){
        require(selected->time.size()==lg(N));
        if(selected->live){
            // Mixed rows: state advances, auxiliary gates are local.
            // Multiplying the top claim by rho makes room for x at
            // exponent zero. No inverse and no exceptional rho.
            const word live=selected->live;
            require(live<=G && x.size()==G);
            const Ext folded=shift*zeta;
            Poly mixed=wire,col=geom(selected->theta,live);
            col.resize(G);
            for(word j=live;j<G;++j){require(!x[j]);mixed[j]=mixed[j]*rho;}
            book.target=claimed+shift*(state_dot(wire,x.data())+rho*shifted_target)
                         +folded*selected->value;
            if(io.proving() && plan.factored){
                const auto v=scaled(col,folded);
                rank::close(book,rank::Weights(G,N,plan.intervals,plan.L,prev,out,mixed,
                                              rho,shift,zero,zeta,&selected->time,zero,&v));
                return;
            }
            if(io.proving()){
                E.add_term(basis(prev,0,prev.size()),out);
                E.add_term(geom(rho,N,shift),std::move(mixed));
                E.add_term(scaled(basis(selected->time,0,lg(N)),folded),std::move(col));
            }else{
                E.terms.push_back({prev,out,Kind::Multilinear});
                E.terms.push_back({{},std::move(mixed),Kind::Geometric,{},shift,rho});
                E.terms.push_back({selected->time,std::move(col),Kind::Multilinear,{},folded});
            }
            book.close();
            return;
        }
        const Ext start=shift*zeta,folded=start*epow(zeta,G);
        Poly row0=geom(zeta,G,start),col=geom(selected->theta,G);
        book.target=book.target+state_dot(row0,x.data())+folded*selected->value;
        if(io.proving() && plan.factored){
            rank::close(book,rank::Weights(G,N,plan.intervals,plan.L,prev,out,wire,
                                          rho,shift,start,zeta,&selected->time,selected->theta));
            return;
        }
        if(io.proving()){
            E.add_term(basis(prev,0,prev.size()),out);
            Poly row(N),unit(N);
            Ext v=shift;
            for(word i=1;i<N;++i){row[i]=v;v=v*rho;}
            unit[0]=one;
            E.add_term(std::move(row),wire);
            E.add_term(std::move(unit),std::move(row0));
            E.add_term(scaled(basis(selected->time,0,lg(N)),folded),std::move(col));
        }else{
            E.terms.push_back({prev,out,Kind::Multilinear});
            E.terms.push_back({{},wire,Kind::Shifted,{},shift,rho});
            E.terms.push_back({{one},std::move(row0),Kind::Sparse,{0}});
            E.terms.push_back({selected->time,std::move(col),Kind::Multilinear,{},folded});
        }
        book.close();
        return;
    }
    if(io.proving() && plan.factored){
        const auto weights=geom(zeta,G);
        const auto step=epow(zeta,G);
        Ext coefficient=shift*zeta;
        for(word j=0;j<plan.intervals;++j){
            book.target=book.target+coefficient*state_dot(weights,j?&y[(j-1)*G]:x.data());
            coefficient=coefficient*step;
        }
        rank::close(book,rank::Weights(G,N,plan.intervals,plan.L,prev,out,wire,rho,shift,shift*zeta,zeta));
        return;
    }
    if(io.proving()){
        E.add_term(basis(prev,0,prev.size()),out);
        Poly row(N);
        Ext pwr=shift;
        for(word j=1;j<N;++j){row[j]=pwr;pwr=pwr*rho;}
        E.add_term(std::move(row),wire);
    }else{
        E.terms.push_back({prev,out,Kind::Multilinear});
        E.terms.push_back({{},wire,Kind::Shifted,{},shift,rho});
    }
    const auto weights=geom(zeta,G);
    const auto step=epow(zeta,G);
    Ext coefficient=shift*zeta;
    Term anchors{{},weights,io.proving()?Kind::Full:Kind::Sparse};
    if(io.proving())anchors.row.resize(N);
    for(word j=0;j<plan.intervals;++j){
        const word pos=j*(N/plan.intervals);
        if(io.proving())anchors.row[pos]=coefficient;
        else {anchors.index.push_back(pos);anchors.row.push_back(coefficient);}
        book.target=book.target+coefficient*state_dot(weights,j?&y[(j-1)*G]:x.data());
        coefficient=coefficient*step;
    }
    E.terms.push_back(std::move(anchors));
    book.close();
}

inline void run(const Machine& c,const Plan& plan,const State& x,const State& y,
                std::vector<State> trace,detail::Stream& io,const BoundaryClaim* selected=nullptr){
    using namespace detail;
    const auto a=plan.inside();
    const word N=plan.N,G=c.G,depth=c.steps.size();
    Ledger book{io,a,0,{},{}};
    if(io.proving())require(trace.size()==(plan.replay?1:depth) && trace[0].size()==N*G);
    book.add(N,G,false,io.proving()?lift(trace[0]):Poly{});
    const Ext alpha=io.coins.scalar(0),rho=io.coins.scalar(1);
    const Poly wire=geom(alpha,G);
    Poly out=wire,prev;
    Ext claimed{},shifted_target{};
    for(word i=depth;i>0;--i){
        const auto& layer=c.steps[i-1];
        const word s=layer.input;
        Poly z,B,D,v,w;
        const Ext constant=layer.scatter(out,B,D);
        const bool initial=i==depth;
        Ext target{};
        auto begin=[&](Ext m){
            target=io.scalar(200,m);
            if(initial)shifted_target=target+constant*esum(rho,N)
                                     -epow(rho,N-1)*state_dot(wire,&y[y.size()-G]);
            else require(target+constant==claimed);
            return target;
        };
        auto next=[&](Poly coefficients){
            target=io.round(201,target,std::move(coefficients));
            z.push_back(io.challenge);
            return io.challenge;
        };
        if(io.proving()){
            w=initial?geom(rho,N):basis(prev,0,prev.size());
            if(plan.replay){
                // Keep the starts, a pair of wire rows per worker and
                // the weighted moments for the current group of bits.
                std::vector<State> scratch(a.workers,State(2*c.max_width)),squares(a.workers);
                auto raw=[&](word lane,word row)->const word*{
                    const word* src=trace[0].data()+row*G;
                    for(word r=0;r+1<i;++r){
                        word* dst=scratch[lane].data()+(r&1)*c.max_width;
                        evaluate_row(c.steps[r],src,dst,squares[lane]);
                        src=dst;
                    }
                    return src;
                };
                v=prove_moments(N,B,D,w,a.workers,begin,next,raw);
                if(i==1)State().swap(trace.front());
            }else{
                v=prove_mixed(trace[i-1],B,D,w,a.workers,begin,next);
                State().swap(trace[i-1]);
            }
        }else{
            begin({});
            while(z.size()<lg(s))next({});
        }
        require(z.size()==lg(s));
        out=basis(z,0,z.size());
        const Ext b=outer_detail::dot(B,out),d=outer_detail::dot(D,out);
        while(z.size()<lg(N*s)){
            const auto r=next(io.proving()?row_message(v,w,b,d):Poly{});
            if(io.proving())fold_pair(v,w,r);
        }
        claimed=io.scalar(202,io.proving()?v.front():zero);
        Poly time(z.begin()+lg(s),z.end());
        const auto last=row_at(prev,time,rho,initial);
        require(target==last*claimed*(b+d*claimed));
        prev=std::move(time);
    }
    close_layered(c,plan,x,y,io,book,prev,out,wire,rho,claimed,shifted_target,io.coins.scalar(0),false,selected);
}

inline Result prove(const Machine& c,const Plan& a,const State& x){
    a.validate(c);
    std::vector<State> trace;
    Result y;
    y.endpoints=c.execute(x,a.N,&trace,a.intervals,a.replay);
    detail::Stream io(a.statement(c,x,y.endpoints),&y.proof,nullptr);
    run(c,a,x,y.endpoints,std::move(trace),io);
    return y;
}

inline bool verify(const Machine& c,const Plan& a,const State& x,const Result& y){
    try{
        Reader r{y.proof};
        detail::Stream io(a.statement(c,x,y.endpoints),nullptr,&r);
        run(c,a,x,y.endpoints,{},io);
        return !r.left();
    }catch(const std::invalid_argument&){return false;}
}

} } // namespace sp17::direct

