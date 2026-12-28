#pragma once
#include "quadratic.hpp"
#include "features2.hpp"

// Exact fast path for the first expansion from G inputs. This changes
// neither the step description nor the argument transcript.
namespace sp17 { namespace direct { namespace gram {
inline word dim(word g){return 1+2*g;}
inline bool eligible(word g,word w){return g<=8 && w>=64;}
inline void features(word* a,word g,const word* x){
    a[0]=1;
    for(word j=0;j<g;++j){
        a[2*j+1]=x[j];a[2*j+2]=mul(x[j],x[j]);
    }
}

inline void accumulate(Poly& K,const word* rows,word g,const Poly& weights,bool second=false){
    const word r=second?dim2(g):dim(g);
    require((second?g<=4:g<=8) && !weights.empty());
    if(K.empty())K.assign(r*r,zero);
    require(K.size()==r*r);
    // Symmetric. Each limb sums at most 2^20 products before reduction.
    for(word start=0;start<weights.size();start+=moments_detail::chunk){
        std::vector<slot_detail::BaseSum> sums(r*r);
        word a[41];
        for(word t=start;t<std::min(start+moments_detail::chunk,word(weights.size()));++t){
            (second?features2:features)(a,g,rows+g*t);
            for(word i=0;i<r;++i){
                const Ext v=weights[t]*a[i];
                for(word j=0;j<=i;++j)sums[i*r+j].add_product(v,a[j]);
            }
        }
        for(word i=0;i<r;++i)for(word j=0;j<=i;++j)
            K[j*r+i]=K[i*r+j]=K[i*r+j]+sums[i*r+j].finish();
    }
}

struct Columns {
    word r;
    Poly left,right,linear;
    Columns(const Layer& layer,const Poly& K,const Poly& D,bool quad,word workers,const State& expanded={})
      :r(expanded.empty()?dim(layer.input):dim2(layer.input)),left(r*D.size()),right(r*D.size()),linear(D.size()){
        const word s=D.size();
        require(K.size()==r*r);
        if(expanded.empty())require(eligible(layer.input,s) && s==layer.output());
        else require(eligible2(layer.input,s) && expanded.size()==r*s);
        word lanes=slot_detail::jobs(workers,s,r*r);
        moments_detail::rows(s,lanes,[&](word,word begin,word end){
            for(word j=begin;j<end;++j){
                Ext* c=left.data()+j*r;
                if(expanded.empty()){
                    c[0].c[0]=layer.bias[j];
                    for(word i=layer.offset[j];i<layer.offset[j+1];++i){
                        const auto e=layer.edges[i];
                        word& v=c[e.index+1].c[0];v=add(v,e.factor);
                    }
                }else for(word i=0;i<r;++i)c[i].c[0]=expanded[j*r+i];
                for(word i=0;i<r;++i){
                    slot_detail::BaseSum sum{};
                    for(word d=0;d<r;++d)sum.add_product(K[i*r+d],c[d].c[0]);
                    Ext v=sum.finish();
                    if(!i)linear[j]=v;
                    right[j*r+i]=quad?D[j]*v:v;
                }
            }
        });
    }
    Ext entry(word j)const{
        slot_detail::Sum sum{};
        for(word i=j*r;i<(j+1)*r;++i)sum.add_product(left[i],right[i]);
        return sum.finish();
    }
    Ext delta(word j)const{
        slot_detail::Sum sum{};
        for(word i=2*j*r;i<(2*j+1)*r;++i)
            sum.add_product(left[i+r]-left[i],right[i+r]-right[i]);
        return sum.finish();
    }
    void contract(Ext z){
        const joint_detail::Matrix m(z);
        const word n=left.size()/2;
        for(word j=0;j<n;j+=r)for(word k=0;k<r;++k){
            left[j+k]=m.fold(left[2*j+k],left[2*j+r+k]);
            right[j+k]=m.fold(right[2*j+k],right[2*j+r+k]);
        }
        left.resize(n);right.resize(n);
    }
};

// Compute exactly the same group of wire messages as the ordinary
// prover, followed by the two (or one) vectors needed by time reduction.
template<class Begin,class Next>
void wire(const Machine& c,const Plan& a,const State& starts,const Poly& K,
          Poly& B,const Poly& D,bool quad,Begin begin,Next next,
          Poly& z,Poly& X,Poly& Z,bool second=false){
    const word n=a.N,g=c.G,r=second?dim2(g):dim(g),s=D.size();
    const auto& first=c.steps.front();
    require(starts.size()==n*g && B.size()==s && z.empty());
    const State expanded=second?expand2(c):State{};
    Columns col(first,K,D,quad,a.workers,expanded);
    slot_detail::Cubic cubic(D);
    for(word j=0;j<s;++j)cubic.diag[j]=col.entry(j);
    begin(mixed_detail::initial(B,col.linear)+(quad?detail::sum(cubic.diag):cubic.initial()));
    while(B.size()>1){
        Ext coin{};
        auto send=[&](Poly message){
            mixed_detail::correct(message,B,col.linear);
            return next(std::move(message));
        };
        if(quad){
            Poly msg(2);
            for(word j=0;j<B.size()/2;++j){
                msg[0]=msg[0]+(z.empty()?cubic.diag[j*2]:col.entry(j*2));
                msg[1]=msg[1]+col.delta(j);
            }
            coin=send(std::move(msg));
        }else{
            for(word j=0;j<cubic.delta.size();++j)cubic.delta[j]=col.delta(j);
            coin=cubic.round(send);
        }
        z.push_back(coin);
        col.contract(coin);
        fold_pair(B,col.linear,coin);
    }
    Poly other;
    if(quad){
        auto basis=detail::basis(z,0,z.size());
        for(word j=0;j<s;++j)basis[j]=basis[j]*D[j];
        other.resize(r);
        if(second){
            for(word i=0;i<r;++i){
                for(word begin=0;begin<s;begin+=moments_detail::chunk){
                    slot_detail::BaseSum total{};
                    for(word h=begin;h<std::min(s,begin+moments_detail::chunk);++h)
                        total.add_product(basis[h],expanded[h*r+i]);
                    other[i]=other[i]+total.finish();
                }
            }
        }else{
            Poly b,d;
            other[0]=first.scatter(basis,b,d);
            for(word j=0;j<g;++j){other[2*j+1]=b[j];other[2*j+2]=d[j];}
        }
        Z.resize(n);
    }
    X.resize(n);
    const word lanes=slot_detail::jobs(a.workers,n,r);
    moments_detail::rows(n,lanes,[&](word,word l,word h){
        word v[41];
        for(word t=l;t<h;++t){
            (second?features2:features)(v,g,starts.data()+t*g);
            X[t]=quadratic::qdetail::dot_base(v,col.left.data(),r);
            if(quad)Z[t]=quadratic::qdetail::dot_base(v,other.data(),r);
        }
    });
}
} } }
