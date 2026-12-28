#pragma once
#include "input_gram.hpp"

// Specialize the final binary wire group on the inputs of layer four.
// No assumptions on the actual trajectory or the linear/square weights.
// All expanded coefficients are private prover scratch, entirely derived
// from the public layers, previous challenges and possibly D.
namespace sp17 { namespace direct { namespace projected_tail {
namespace md=moments_detail;

// phi = (1,x_i,x_i^2,...), psi = features2(x), and tau is the set of
// distinct monomials psi_i psi_j. With g=4 their lengths are 9,41,321.
// The first r entries of tau are exactly psi, via psi_0=1.
struct Layout {
    word g,r,n=0;
    uint16_t at[41][41]{};
    uint8_t left[321]{},right[321]{};
    explicit Layout(word G):g(G),r(gram::dim2(g)){
        require(dyadic(g) && g<=4);
        // Four bits per exponent. No exponent exceeds eight.
        word power_tag[41]{};
        for(word i=0;i<g;++i){
            power_tag[2*i+1]=word(1)<<(4*i);
            power_tag[2*i+2]=word(2)<<(4*i);
        }
        word count=gram::dim(g);
        for(word i=0;i<g;++i){
            word j=2*i+1;
            power_tag[count++]=power_tag[j]*3;
            power_tag[count++]=power_tag[j]*4;
            for(word h=1;h<j;++h){
                power_tag[count++]=power_tag[j]+power_tag[h];
                power_tag[count++]=power_tag[j+1]+power_tag[h];
            }
        }
        require(count==r);
        std::vector<uint16_t> id(word(1)<<(4*g),UINT16_MAX);
        for(word h=0;h<r;++h)for(word i=h;i<r;++i){
            auto& index=id[power_tag[i]+power_tag[h]];
            if(index==UINT16_MAX){
                require(n<321);
                index=n;left[n]=i;right[n]=h;
                ++n;
            }
            at[i][h]=index;
            if(!h)require(index==i);
        }
        require(n==(g==1?9:g==2?41:321));
    }
    void expand(const word* raw,word* tau)const{
        gram::features2(tau,g,raw);
        for(word j=r;j<n;++j)tau[j]=mul(tau[left[j]],tau[right[j]]);
    }
};

inline const Layout& layout(word g){
    if(g==4){static const Layout a(4);return a;}
    if(g==2){static const Layout a(2);return a;}
    static const Layout a(1);require(g==1);return a;
}

// Compile K=2 or 4 scalar observation polynomials, without materializing
// a table of 321 words per hidden wire. basis fixes the low m-1 bits.
// D is null for cubic. For quadratic it must be the original full vector.
inline Poly compile(const Machine& c,const Poly& basis,const Poly* D,word workers){
    require(c.steps.size()>=4 && workers && workers<=64);
    const auto& third=c.steps[2];
    const auto& a=layout(c.G);
    const word s=third.output(),m=third.input,r=a.r,n=a.n,k=D?4:2;
    require(basis.size()*2==s && (!D || D->size()==s));
    const State rows=gram::expand2(c);
    require(rows.size()==m*r);
    Poly linear[4],square[4],answer(n*k);
    for(word j=0;j<k;++j){
        Poly u(s);
        const word first=(j%2)*(s/2);
        for(word h=0;h<s/2;++h){
            const word v=first+h;
            u[v]=j>=2?basis[h]*(*D)[v]:basis[h];
        }
        answer[j*n]=third.scatter(u,linear[j],square[j]);
    }
    const word lanes=std::min(workers,m);
    Poly partial(k*n*lanes);
    md::rows(m,lanes,[&](word lane,word first,word last){
        // At most 2m <= 2^31 terms per wide coefficient accumulator.
        std::vector<md::BaseSum> sums(k*n);
        for(word i=first;i<last;++i){
            const word* v=rows.data()+i*r;
            // Compute coefficients of (sum_h v_h psi_h)^2. Duplicate
            // monomials coalesce, off-diagonal terms contribute twice.
            cubic_detail::Wide tmp[321]{};
            for(word j=0;j<r;++j){
                tmp[a.at[j][j]].accumulate(v[j],v[j]);
                const word twice=add(v[j],v[j]);
                for(word h=0;h<j;++h)tmp[a.at[j][h]].accumulate(twice,v[h]);
            }
            word squared[321];
            for(word j=0;j<n;++j)squared[j]=tmp[j].finish();
            for(word dst=0;dst<k;++dst){
                md::BaseSum* p=sums.data()+dst*n;
                const Ext lin=linear[dst][i],quad=square[dst][i];
                for(word h=0;h<r;++h)p[h].add_product(lin,v[h]);
                for(word h=0;h<n;++h)p[h].add_product(quad,squared[h]);
            }
        }
        for(word j=0;j<k*n;++j)partial[lane*k*n+j]=sums[j].finish();
    });
    md::merge(partial,lanes);
    for(word i=0;i<k*n;++i)answer[i]=answer[i]+partial[i];
    return answer;
}

inline Ext eval(const word* values,const Ext* column,word n){
    md::BaseSum sum{};
    for(word i=0;i<n;++i)sum.add_product(column[i],values[i]);
    return sum.finish();
}

// Inputs are a slice of G-word starts, with one weight per starting row.
// Append the projected vectors in ordinary pre-fold pair order. Return
// the only missing term, q[2]. q[0:2] already came from the previous group.
// If no output buffers are supplied, call project_folded after the coin.
inline Ext collect(const Poly& forms,const word* starts,word g,const Poly& weights,
                   word workers,Poly* X=nullptr,Poly* Z=nullptr){
    const auto& a=layout(g);
    const word n=a.n,m=weights.size(),offset=X?X->size():0;
    const bool quad=forms.size()==4*n;
    require((quad || forms.size()==2*n) && starts && m && workers && workers<=64);
    require(!Z || (X && quad && Z->size()==offset));
    require(!X || !quad || Z);
    if(X)X->resize(offset+2*m);
    if(Z)Z->resize(offset+2*m);
    const word lanes=slot_detail::jobs(workers,m,n*(quad?4:2));
    Poly sums(lanes);
    md::rows(m,lanes,[&](word lane,word first,word last){
        word v[321];
        for(word i=first;i<last;i+=md::chunk){
            slot_detail::Sum total{};
            for(word t=i;t<std::min(last,i+md::chunk);++t){
                a.expand(starts+t*g,v);
                const Ext x0=eval(v,forms.data(),n),x1=eval(v,forms.data()+n,n);
                const Ext dx=x1-x0;
                if(X){(*X)[offset+2*t]=x0;(*X)[offset+2*t+1]=x1;}
                if(quad){
                    const Ext z0=eval(v,forms.data()+2*n,n),z1=eval(v,forms.data()+3*n,n);
                    if(Z){(*Z)[offset+2*t]=z0;(*Z)[offset+2*t+1]=z1;}
                    total.add_product(weights[t],dx*(z1-z0));
                }else total.add_product(weights[t],slot_detail::square(dx));
            }
            sums[lane]=sums[lane]+total.finish();
        }
    });
    return detail::sum(sums);
}

// Optional smaller continuation. Keep just forms until the coin is
// fixed and then regenerate the final time vectors directly from starts.
inline void project_folded(Poly forms,Ext z,const State& starts,word g,word workers,
                           Poly& X,Poly* Z=nullptr){
    const auto& a=layout(g);
    const word n=a.n,m=starts.size()/g;
    require(forms.size()==n*(Z?4:2) && m && m*g==starts.size() && workers && workers<=64);
    for(word i=0;i<forms.size();i+=2*n)
        for(word j=0;j<n;++j)forms[i+j]=forms[i+j]+z*(forms[i+n+j]-forms[i+j]);
    X.resize(m);if(Z)Z->resize(m);
    const word lanes=slot_detail::jobs(workers,m,n*(Z?2:1));
    md::rows(m,lanes,[&](word,word first,word last){
        word v[321];
        for(word t=first;t<last;++t){
            a.expand(starts.data()+t*g,v);
            X[t]=eval(v,forms.data(),n);
            if(Z)(*Z)[t]=eval(v,forms.data()+2*n,n);
        }
    });
}
} } } // namespace sp17::direct::projected_tail
