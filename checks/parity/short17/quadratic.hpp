#pragma once
#include "direct.hpp"

// Two scalar messages per layer sumcheck bit. Weight the time endpoints
// themselves, so interpolation of the wire arrays needs no time factor.
namespace sp17 { namespace quadratic {
using direct::Layer;
using direct::Machine;
using direct::Plan;
using Raw=moments_detail::Raw;
using Next=moments_detail::Next;

inline Bytes statement(const Machine& c,const Plan& plan,const State& x,const State& y){
    Bytes header=plan.statement(c,x,y);
    const word version=0x5155414400000001ULL;
    std::memcpy(header.data(),&version,sizeof(version));
    return header;
}

// Cancel the odd part in F_p[Z]/(Z^4-7), then cancel the Z^2 part.
inline Ext inverse(Ext x){
    require(x!=zero);
    const Ext conjugate{{x.c[0],sub(0,x.c[1]),x.c[2],sub(0,x.c[3])}};
    const Ext norm=x*conjugate;
    const Ext second{{norm.c[0],0,sub(0,norm.c[2]),0}};
    return conjugate*second*inv((norm*second).c[0]);
}

namespace qdetail {
namespace md=moments_detail;

inline void accumulate(Poly& to,const Poly& from) {
    require(to.size()==from.size());
    for(word j=0;j<to.size();++j)to[j]=to[j]+from[j];
}

inline Ext dot_base(const word* row,const Ext* weights,word count) {
    Ext result{};
    for(word l=0;l<count;l+=md::chunk) {
        md::BaseSum sum{};
        for(word j=l;j<std::min(count,l+md::chunk);++j)sum.add_product(weights[j],row[j]);
        result=result+sum.finish();
    }
    return result;
}

// Sum upper-triangular Gram matrices of consecutive groups. Width <= 8.
// The base rows have no extension-field products in this inner loop.
template<word G>
inline void gram_row(Ext* gram,const word* row,word s,Ext weight) {
    for(word j=0;j<s;j+=G) {
        for(word h=0;h<G;++h)for(word k=h;k<G;++k) {
            *gram=*gram+weight*mul(row[j+h],row[j+k]);
            ++gram;
        }
    }
}

// At g=8 the same w*X_i is used both in the linear correction and
// as the left multiplicand in every upper-triangular entry of row i.
// At most 2^20 rows participate in each deferred reduction.
inline void gram8(md::BaseSum* gram,Ext* linear,const word* row,word s,Ext weight) {
    for(word j=0;j<s;j+=8)for(word i=0;i<8;++i){
        const Ext v=weight*row[j+i];
        linear[j+i]=linear[j+i]+v;
        for(word k=i;k<8;++k){
            gram->add_product(v,row[j+k]);
            ++gram;
        }
    }
}

// Convert a symmetric Gram matrix to the ternary table of products of
// two projected vectors. For each low-bit transform T and Z_j=D_j X_j,
// the output at that address is sum_t w_t (TX_t)(TZ_t).
inline Poly convert(const Poly& gram,const Poly& D,word e) {
    const word g=word(1)<<e,k=md::power3(e);
    require(g<=8 && gram.size()==D.size()*(g+1)/2);
    Poly q(D.size()/g*k);
    word at=0;
    for(word j=0;j<D.size();j+=g) {
        Ext block[64];
        for(word u=0;u<g;++u)for(word v=u;v<g;++v) {
            const Ext x=gram[at++];
            block[u*g+v]=x*D[j+v];
            if(v!=u)block[v*g+u]=x*D[j+u];
        }
        // Combine paired row and column bits in increasing order.
        // Inputs are square matrices followed by earlier ternary digits.
        Ext temp[64];
        word stride=1;
        for(word h=g;h>1;h/=2) {
            for(word a=0;a<h;a+=2)for(word b=0;b<h;b+=2)for(word t=0;t<stride;++t) {
                const word p0=(a*h+b)*stride+t;
                const word i=((a/2)*(h/2)+b/2)*3*stride+t;
                Ext x=block[p0],y=block[p0+(h+1)*stride];
                temp[i]=x;
                temp[i+stride]=y;
                temp[i+2*stride]=x+y-block[p0+stride]-block[p0+h*stride];
            }
            stride*=3;
            std::copy_n(temp,stride*(h/2)*(h/2),block);
        }
        std::copy_n(block,k,q.data()+j/g*k);
    }
    return q;
}

inline Poly time_message(const Poly& X,const Poly& Z,Ext b,const Poly& suffix,bool top){
    require(X.size()==Z.size() && X.size()==2*suffix.size());
    Ext a{},c{};
    for(word begin=0;begin<suffix.size();begin+=md::chunk) {
        slot_detail::Sum sum{},leading{};
        for(word j=begin;j<std::min(begin+md::chunk,word(suffix.size()));++j) {
            const Ext x=X[2*j],y=X[2*j+1],u=Z[2*j],v=Z[2*j+1];
            const Ext p1=y*(b+v);
            sum.add_product(suffix[j],top?p1:p1-x*(b+u));
            leading.add_product(suffix[j],(y-x)*(v-u));
        }
        a=a+sum.finish();c=c+leading.finish();
    }
    return {a,c};
}

} // namespace qdetail

// A Stage persists across groups of wire bits. Feed exactly n row weights
// in order to collect(), possibly in slices, before each advance(). The
// callback's row index is relative to the current slice. X and Z become
// X_t(z) and (D X_t)(z) after the last group. No pointer into raw persists.
struct Stage {
    word n,m,a=0,e=0,used=0;
    bool complete=false,narrow=false,reuse=false;
    Poly B,D,linear,basis{one},coeff,diag,gram,q,X,Z;
    State diff;
    // The resumable prover restores the packed arrays, then calls prepare
    // with the number of rows already in the current group.
    struct Resume{};
    Stage(Resume,word count,word width):n(count),m(0) {
        require(n && dyadic(width) && width<=(word(1)<<30) && n<=UINT64_MAX/width);
        m=__builtin_ctzll(width);
    }
    Stage(word count,const Poly& b,const Poly& d):Stage(Resume{},count,d.size()) {
        B=b;D=d;linear.resize(b.size());
        prepare();
    }
    bool done()const{return complete;}
    void prepare(word offset=0,bool defer_tail=false) {
        namespace md=moments_detail;
        require(offset<n && a<=m && D.size()==(word(1)<<m));
        used=offset;
        const word s=D.size(),width=s>>a;
        require(B.size()==width && linear.size()==width && basis.size()==(word(1)<<a));
        const word limit=63-__builtin_clzll(4+4*s/n);
        e=md::group_bits(a,m-a,limit,narrow);
        const word g=word(1)<<e,k=md::power3(e);
        require(!reuse || (!a && e==m));
        require(!defer_tail || (a && e==1 && a+e==m && !reuse));
        require(X.size()==(!reuse && !defer_tail && a+e==m?offset*width:0) && Z.size()==X.size());
        if(!a){
            if(!offset)gram.assign(s*(g+1)/2,zero);
            require(gram.size()==s*(g+1)/2);
            return;
        }
        if(!defer_tail){
            coeff.resize(s);
            for(word i=0;i<s;++i)coeff[i]=D[i]*basis[i&(basis.size()-1)];
        }
        if(!offset) {
            require(diag.size()==width);
            const auto addr=md::addresses(width,e);
            q.assign(width/g*k,zero);
            for(word j=0;j<width;++j)q[addr[j]]=diag[j];
        }
        require(q.size()==width/g*k);
        diff.clear();
        for(word j=0;j<k;++j)for(word t=j;t;t/=3)
            if(t%3==2){diff.push_back(j);break;}
    }
    void collect(const Poly& w,word workers,const Raw& raw) {
        namespace md=moments_detail;
        require(!done() && !w.empty() && w.size()<=n-used && workers && workers<=64 && bool(raw));
        const word size=w.size(),s=D.size(),lanes=slot_detail::jobs(workers,size,s);
        const word g=word(1)<<e,k=md::power3(e);
        if(!reuse && a+e==m){X.resize((used+size)*g);Z.resize((used+size)*g);}
        if(!a) {
            Poly l(s*lanes),h(gram.size()*lanes);
            md::rows(size,lanes,[&](word id,word first,word last){
                auto* sums=l.data()+id*s;
                auto* values=h.data()+id*gram.size();
                if(g==8 && X.empty() && last-first>=4 && last-first<=md::chunk){
                    std::vector<md::BaseSum> acc(gram.size());
                    for(word t=first;t<last;++t){
                        const word* row=raw(id,t);
                        require(row!=nullptr);
                        qdetail::gram8(acc.data(),sums,row,s,w[t]);
                    }
                    for(word j=0;j<gram.size();++j)values[j]=acc[j].finish();
                    return;
                }
                for(word t=first;t<last;++t){
                    const word* row=raw(id,t);
                    require(row!=nullptr);
                    const Ext weight=w[t];
                    for(word j=0;j<s;++j)sums[j]=sums[j]+weight*row[j];
                    if(g==8)qdetail::gram_row<8>(values,row,s,weight);
                    else if(g==4)qdetail::gram_row<4>(values,row,s,weight);
                    else if(g==2)qdetail::gram_row<2>(values,row,s,weight);
                    else qdetail::gram_row<1>(values,row,s,weight);
                    if(!X.empty())for(word j=0;j<s;++j) {
                        const word index=(used+t)*s+j;
                        X[index].c[0]=row[j];
                        Z[index]=D[j]*row[j];
                    }
                }
            });
            md::merge(l,lanes);md::merge(h,lanes);
            qdetail::accumulate(linear,l);qdetail::accumulate(gram,h);
        } else {
            const word width=s>>a,prefix=basis.size();
            Poly partial(q.size()*lanes);
            md::rows(size,lanes,[&](word id,word first,word last){
                Ext* sums=partial.data()+id*q.size();
                const bool delayed=last-first>=8 && last-first<=md::chunk;
                std::vector<md::ProductSum> products(delayed?q.size():0);
                Poly xx(k),zz(k);
                for(word t=first;t<last;++t){
                    const word* row=raw(id,t);
                    require(row!=nullptr);
                    const joint_detail::Matrix W(w[t]);
                    for(word j=0;j<width;j+=g) {
                        for(word b=0;b<g;++b){
                            const word index=(j+b)*prefix;
                            xx[b]=md::project(row+index,basis);
                            zz[b]=qdetail::dot_base(row+index,coeff.data()+index,prefix);
                            if(!X.empty()){
                                X[(used+t)*g+b]=xx[b];
                                Z[(used+t)*g+b]=zz[b];
                            }
                            zz[b]=W.fold(zero,zz[b]);
                        }
                        md::extend(xx.data(),g);
                        md::extend(zz.data(),g);
                        const word base=(j/g)*k;
                        if(delayed)for(word b:diff)products[base+b].accumulate(xx[b],zz[b]);
                        else for(word b:diff)sums[base+b]=sums[base+b]+xx[b]*zz[b];
                    }
                }
                if(delayed)for(word pos=0;pos<q.size();pos+=k)
                    for(word b:diff)sums[pos+b]=products[pos+b].finish();
            });
            md::merge(partial,lanes);
            qdetail::accumulate(q,partial);
        }
        used+=size;
        if(used==n && !a) {
            q=qdetail::convert(gram,D,e);
            Poly().swap(gram);
        }
    }
    Ext initial()const {
        require(!a && !done() && used==n);
        Ext result=mixed_detail::initial(B,linear);
        const auto addr=moments_detail::addresses(D.size(),e);
        for(word pos:addr)result=result+q[pos];
        return result;
    }
    void advance(const Next& next) {
        namespace md=moments_detail;
        require(!done() && used==n && (!e || bool(next)));
        for(word i=0;i<e;++i) {
            const auto addr=md::addresses(B.size(),e-i);
            Poly msg(2);
            for(word j=0;j<B.size();j+=2) {
                msg[0]=msg[0]+q[addr[j]];
                msg[1]=msg[1]+q[addr[j]+2];
            }
            mixed_detail::correct(msg,B,linear);
            const Ext r=next(std::move(msg));
            fold_pair(B,linear,r);
            md::contract(q,r);
            if(!X.empty())fold_pair(X,Z,r);
            else basis=slot_detail::extend(basis,r);
        }
        a+=e;
        complete=(a==m);
        if(!done()) {
            diag=std::move(q);
            prepare();
        }
    }
};

inline Ext time_eval(Ext target,Ext wt,bool top,Ext z,Ext message,Ext leading) {
    const Ext p0=target-wt*message;
    const Ext delta=top?message-p0:message;
    return p0+z*delta+(z*(z-one))*leading;
}

// X and Z are empty on verification. The terminal time point is returned
// separately so a suspended layer can hand its result to the next layer.
inline Poly row_bits(detail::Stream& io,word N,bool top,Ext rho,const Poly& prev,
                     Poly& X,Poly& Z,Ext b,Ext& target) {
    const word bits=detail::lg(N);
    require(top || prev.size()==bits);
    if(io.proving())require(X.size()==N && Z.size()==N);
    Poly time;
    for(word i=0;i<bits;++i) {
        Poly msg;
        if(io.proving()) {
            const auto suffix=top?detail::geom(rho*rho,X.size()/2):detail::basis(prev,i+1,bits-i-1);
            msg=qdetail::time_message(X,Z,b,suffix,top);
        }
        msg=io.send(212,2,std::move(msg));
        const Ext z=io.coins.scalar(0);
        time.push_back(z);
        target=time_eval(target,top?rho:prev[i],top,z,msg[0],msg[1]);
        if(io.proving())fold_pair(X,Z,z);
        if(top)rho=rho*rho;
    }
    return time;
}

// Return the incoming target for the next layer. Its wire coefficients
// replace the original multilinear basis in-place. The zero case gives
// a vacuous second measurement and still consumes the same challenge.
inline Ext descend(Poly& out,const Poly& D,Ext b,Ext target,Ext u,Ext beta) {
    require(out.size()==D.size());
    if(u==zero) {
        require(target==zero);
        return zero;
    }
    const Ext v=target*inverse(u)-b;
    for(word j=0;j<D.size();++j)out[j]=out[j]*(one+beta*D[j]);
    return u+beta*v;
}

inline void run(const Machine& c,const Plan& plan,const State& x,const State& y,
                std::vector<State> trace,detail::Stream& io,const direct::BoundaryClaim* selected=nullptr){
    using namespace detail;
    const auto params=plan.inside();
    const word N=plan.N,G=c.G,depth=c.steps.size();
    Ledger book{io,params,0,{},{}};
    if(io.proving())require(trace.size()==(plan.replay?1:depth) && trace[0].size()==N*G);
    book.add(N,G,false,io.proving()?lift(trace[0]):Poly{});
    const Ext alpha=io.coins.scalar(0),rho=io.coins.scalar(1);
    const Poly wire=geom(alpha,G);
    Poly out=wire,prev;
    Ext claimed{},shifted_target{},zeta{};
    for(word i=depth;i>0;--i) {
        const auto& layer=c.steps[i-1];
        const bool top=(i==depth);
        const word s=layer.input;
        Poly B,D,X,Z,z;
        const Ext constant=layer.scatter(out,B,D);
        Ext target=claimed-constant;
        auto first=[&](Ext m=zero) {
            target=io.scalar(210,m);
            shifted_target=target+constant*esum(rho,N)
                          -epow(rho,N-1)*state_dot(wire,&y[y.size()-G]);
        };
        auto next=[&](Poly msg) {
            target=io.round(211,target,std::move(msg),2);
            z.push_back(io.challenge);
            return io.challenge;
        };
        if(io.proving()) {
            require(plan.replay || trace[i-1].size()==N*s);
            const Poly w=top?geom(rho,N):basis(prev,0,prev.size());
            std::vector<State> scratch,squares(plan.workers);
            if(plan.replay && i>1)scratch.assign(plan.workers,State(2*c.max_width));
            auto raw=[&](word worker,word t)->const word*{
                if(!plan.replay)return trace[i-1].data()+t*s;
                const word* src=trace[0].data()+t*G;
                for(word j=0;j+1<i;++j) {
                    word* dst=scratch[worker].data()+(j&1)*c.max_width;
                    direct::evaluate_row(c.steps[j],src,dst,squares[worker]);
                    src=dst;
                }
                return src;
            };
            Stage stage(N,B,D);
            while(!stage.done()){
                stage.collect(w,plan.workers,raw);
                if(stage.a==0) {
                    if(top)first(stage.initial());
                    else require(target==stage.initial());
                }
                stage.advance(next);
            }
            X=std::move(stage.X);
            Z=std::move(stage.Z);
            if(!plan.replay)State().swap(trace[i-1]);
            else if(i==1)State().swap(trace[0]);
        } else {
            if(top)first();
            while(z.size()<lg(s))next({});
        }
        out=basis(z,0,z.size());
        const Ext b=outer_detail::dot(B,out);
        Poly time=row_bits(io,N,top,rho,prev,X,Z,b,target);
        const Ext u=io.scalar(213,io.proving()?X[0]:zero);
        zeta=io.coins.scalar(0);
        claimed=descend(out,D,b,target,u,zeta);
        prev=std::move(time);
    }
    direct::close_layered(c,plan,x,y,io,book,prev,out,wire,rho,claimed,shifted_target,zeta,true,selected);
}

inline Result prove(const Machine& c,const Plan& plan,const State& x){
    plan.validate(c);
    std::vector<State> trace;
    Result y;
    y.endpoints=c.execute(x,plan.N,&trace,plan.intervals,plan.replay);
    detail::Stream io(statement(c,plan,x,y.endpoints),&y.proof,nullptr);
    quadratic::run(c,plan,x,y.endpoints,std::move(trace),io);
    return y;
}

inline bool verify(const Machine& c,const Plan& plan,const State& x,const Result& y) {
    try {
        Reader r{y.proof};
        detail::Stream io(statement(c,plan,x,y.endpoints),nullptr,&r);
        quadratic::run(c,plan,x,y.endpoints,{},io);
        return !r.left();
    }catch(const std::invalid_argument&){return false;}
}

} } // namespace sp17::quadratic
