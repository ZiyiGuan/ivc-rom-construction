#pragma once
#include "direct.hpp"

// Monomials for two successive affine-and-square layers.  The prefix
// (1,x_0,x_0^2,...) also spans the first layer, including pure copies.
// Each variable contributes x_i^3,x_i^4 and four products per earlier
// variable.  x_i*x_i is already present in the prefix.
namespace sp17 { namespace direct { namespace gram {
inline word dim2(word g){return 1+2*g*(g+1);}
inline bool eligible2(word g,word s){return g<=4 && s>=128;}

inline void features2(word* a,word g,const word* x){
    a[0]=1;
    for(word i=0;i<g;++i){
        a[2*i+1]=x[i];
        a[2*i+2]=mul(x[i],x[i]);
    }
    word k=1+2*g;
    for(word i=0;i<g;++i){
        const word j=2*i+1,u=a[j],v=a[j+1];
        a[k++]=mul(u,v);
        a[k++]=mul(v,v);
        for(word h=1;h<j;++h){
            a[k++]=mul(u,a[h]);
            a[k++]=mul(v,a[h]);
        }
    }
}

// Each output of layer two is an ordinary base-field linear form in
// features2.  Assemble both the linear and squared form of each first
// output once, then scatter according to the second layer's actual edges.
// This uses the canonical sparse form even if Layer::packed is absent.
inline State expand2(const Machine& c){
    const word g=c.G;
    require(g<=4 && c.steps.size()>=2);
    const auto& a=c.steps[0];
    const auto& b=c.steps[1];
    const word d=1+2*g,r=dim2(g);
    State forms(a.output()*d),squares(a.output()*r);
    for(word i=0;i<a.output();++i){
        word* v=forms.data()+i*d;
        word* q=squares.data()+i*r;
        v[0]=a.bias[i];
        for(word l=a.offset[i];l<a.offset[i+1];++l){
            const auto e=a.edges[l];
            v[e.index+1]=add(v[e.index+1],e.factor);
        }
        q[0]=mul(v[0],v[0]);
        const word twice=add(v[0],v[0]);
        for(word j=1;j<d;++j)q[j]=mul(twice,v[j]);
        word k=d;
        for(word j=1;j<d;j+=2){
            const word u=v[j],w=v[j+1],uu=add(u,u),ww=add(w,w);
            q[j+1]=add(q[j+1],mul(u,u));
            q[k++]=mul(uu,w);
            q[k++]=mul(w,w);
            for(word h=1;h<j;++h){
                q[k++]=mul(uu,v[h]);
                q[k++]=mul(ww,v[h]);
            }
        }
    }
    State out(b.output()*r);
    for(word j=0;j<b.output();++j){
        word* dst=out.data()+j*r;
        dst[0]=b.bias[j];
        for(word l=b.offset[j];l<b.offset[j+1];++l){
            const auto e=b.edges[l];
            const bool square=e.index&1;
            const word n=square?r:d;
            const word* src=(square?squares:forms).data()+n*(e.index/2);
            for(word k=0;k<n;++k)dst[k]=add(dst[k],mul(e.factor,src[k]));
        }
    }
    return out;
}
} } }
