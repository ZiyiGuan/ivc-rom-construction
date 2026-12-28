#pragma once
#ifndef IVC_REFERENCE_ARITH
#define IVC_CARRY_ADDITION
#endif
#include "../native_ntt.cpp"
#undef IVC_CARRY_ADDITION
#include <algorithm>
#include <array>
#include <vector>
#include <stdexcept>
#include <string>
#include <map>
#include <set>
#include <cmath>
#include <cstring>
#include <iostream>
#include <thread>
using Bytes = std::vector<uint8_t>;
using Hash = std::array<uint8_t,32>;
using State = std::vector<word>;
using Poly = std::vector<Ext>;
using Ids = std::vector<word>; // sorted unique
void require(bool);
#include "circuit.hpp"
struct Plan {
    const Circuit* circuit;
    bool deep; // open the two public weight polynomials at one off-domain point
    word W; // trace slots per inner iteration
    word G,N,B,b,t,c; // width, iterations, row steps, blowup, queries, cells per hash
    word L,n,m,omega,zeta,rounds,last; // radix 4 ending when L_i<64
    word blocks=1; // equal intervals with certified endpoints
    word stride() const { return m/blocks; }
    word dimension() const { return m+blocks-1; }
    Ext next_weight(Ext w,Ext alpha,word new_row) const {
        w=w*alpha;
        return (new_row%stride()==0) ? w*alpha : w;
    }
    Plan(word G,word N,word B,word b,word t,word c,word intervals=1,const Circuit* step=nullptr,bool outside=false);
};
constexpr Ext one{{1,0,0,0}}, zero{};
bool operator==(Ext,Ext);
[[maybe_unused]] bool operator!=(Ext,Ext);
Ext epow(Ext,word);
Ext esum(Ext,word); // sum of powers 0..n-1
word inv(word);
word rootof(word n); // principal 7^((p-1)/n)
State encode_state(const State& x); // (I+3S)x+d
void require(bool);
void append(Bytes&,const Hash&);
void append(Bytes&,const Bytes&);
void append(Bytes&,Ext);
void append(Bytes&,word);
struct Reader {
    const Bytes& data;
    size_t pos=0;
    word scalar(); // reject >=p
    Ext ext();
    Hash hash();
    Bytes take(size_t n);
    size_t left() const;
};
[[maybe_unused]] Ext sample(const Hash&);
Hash seed(const Plan&,const State& x,const State& y,const Hash& rt);
Hash challenge(const Plan&,word layer,const Hash& prev,const Hash& rt);
[[maybe_unused]] Ids positions(const Plan&,const Hash& prev,const Poly& final_coeffs);
Ids residues(const Ids&, word modulus); // sorted unique
Hash group_leaf(const Plan&,word layer,const Bytes& raw); // 4r or r exts per group, r=4
Hash link(const Hash& prev,const word *cells,word count); // count=plan.c
constexpr int trace = -1;
Hash tree(const Plan&,int layer,std::vector<Hash> leaves,const Ids& targets={},Bytes* auth=nullptr);
bool authenticate(const Plan&,int layer,word leaf_count,const Hash& root,const Ids& ids,const std::vector<Hash>& selected,Reader&); // consumes exactly auth bytes
// Proof byte order: first root, rounds roots, terminal coefficients, per layer
// opened groups (sorted group indices, point-major within each) then auth, trace
// auth, followed by trace entries row-major, sorted unique positions.
// build_fri returns prefix through layer auths inclusive. Caller appends trace auth and entries.
[[maybe_unused]] Bytes build_fri(const Plan&, const State& x,const State& y,const Hash& rt,
                const Poly& PH,const Poly& UH,const Poly& UGH, Ids& pos,word workers=1);
bool verify(const Plan&,const State& x,const State& y,const Bytes& proof);

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "this benchmark requires a little endian host"
#endif
#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#else
#include <openssl/sha.h>
#endif
static_assert(sizeof(word)==8 && sizeof(Ext)==32 && sizeof(Hash)==32);
void require(bool ok){ if(!ok) throw std::invalid_argument("invalid parameters or proof"); }
bool dyadic(word x){ return x && !(x&(x-1)); }
word inv(word x){ require(x != 0); return power(x,p-2); }
word rootof(word n){ require(dyadic(n) && n<=(word(1)<<32)); return power(7,(p-1)/n); }
Plan::Plan(word g,word steps,word block,word blow,word samples,word cells,word intervals,const Circuit* step,bool outside):
    circuit(step),deep(outside),W(step?step->W:g),G(g),N(steps),B(block),b(blow),t(samples),c(cells){
    require((step?step->G==G:(dyadic(G)&&G>=2)) && dyadic(N) && N<=(word(1)<<48) && dyadic(B) && B>=4 && B<=N);
    require((b==4||b==8) && t>0 && t<=10000 && dyadic(c) && c<=256);
    require(W<=((word(1)<<32)/b)/B);
    L=W*B; n=b*L; m=N/B;
    require(L>=64 && c<=m && (step || power(p-3,G)!=1));
    blocks=intervals;require(blocks && !(m%blocks));
    // Bound the full framed SHA input, including x and every anchor.
    require(G <= (UINT32_MAX-112ULL)/8/(blocks+1));
    if(step)require(step->descriptor().size()+1 <= (UINT32_MAX-112ULL)/8-G*(blocks+1));
    zeta=rootof(n); omega=power(zeta,b);
    rounds=0; last=L;
    while(last>=64){++rounds;last/=4;}
}
bool operator==(Ext a,Ext b){return !std::memcmp(a.c,b.c,sizeof(a.c));}
bool operator!=(Ext a,Ext b){return !(a==b);}
Ext epow(Ext a,word n){
    Ext r=one;
    for(;n;n>>=1,a=a*a) if(n&1)r=r*a;
    return r;
}
Ext esum(Ext a,word n){
    Ext r=zero,w=one,u=one;
    for(;n;n>>=1){
        if(n&1){r=r+w*u;w=w*a;}
        u=u+u*a; a=a*a;
    }
    return r;
}
State encode_state(const State& x){
    State v(x.size());
    for(size_t j=0;j<x.size();++j)v[j]=add(add(x[j],mul(3,x[(j+1)%x.size()])),j+1);
    return v;
}
void raw_append(Bytes& out,const void *data,size_t len){
    if(!len)return;
    size_t old=out.size();out.resize(old+len);
    std::memcpy(out.data()+old,data,len);
}
void append(Bytes& out,const Hash& h){raw_append(out,h.data(),32);}
void append(Bytes& out,const Bytes& b){raw_append(out,b.data(),b.size());}
void append(Bytes& out,Ext e){raw_append(out,e.c,32);}
void append(Bytes& out,word x){raw_append(out,&x,8);}
size_t Reader::left()const{require(pos<=data.size());return data.size()-pos;}
Bytes Reader::take(size_t n){
    require(n<=left());pos+=n;
    return Bytes(data.begin()+pos-n,data.begin()+pos);
}
word Reader::scalar(){
    word v;require(left()>=8);std::memcpy(&v,data.data()+pos,8);pos+=8;require(v<p);return v;
}
Ext Reader::ext(){ return Ext{{scalar(),scalar(),scalar(),scalar()}}; }
Hash Reader::hash(){
    Hash h;require(left()>=32);std::memcpy(h.data(),data.data()+pos,32);pos+=32;return h;
}
Hash digest256(const void* data,size_t n){
    Hash h;
    #if defined(__APPLE__)
    require(n<=UINT32_MAX);
    CC_SHA256(data,static_cast<CC_LONG>(n),h.data());
    #else
    SHA256(static_cast<const unsigned char*>(data),n,h.data());
    #endif
    return h;
}
Hash digest256(const Bytes& a){return digest256(a.data(),a.size());}
Bytes framing(std::initializer_list<word> v){
    Bytes a(8*v.size());std::memcpy(a.data(),v.begin(),a.size());return a;
}
Ext sample(const Hash& h){
    // v -> 1+(v mod (p^4-1)), using the quotient of v by p^4, either 0 or 1.
    word limbs[4];std::memcpy(limbs,h.data(),32);
    Ext e;
    for(int d=0;d<4;d++){
        __uint128_t rem=0;
        for(int j=3;j>=0;j--){
            rem=(rem<<64)|limbs[j];
            limbs[j]=word(rem/p);
            rem%=p;
        }
        e.c[d]=word(rem);
    }
    word carry=1+limbs[0];
    for(auto& v:e.c){
        v+=carry;
        carry=(v>=p);
        if(carry)v-=p;
    }
    return carry ? one : e;
}
Hash seed(const Plan& a,const State& x,const State& y,const Hash& root){
    require(x.size()==a.G && y.size()==a.G*a.blocks);
    Bytes s=framing({1,a.G,a.N,a.B,a.b,a.t,a.c,4,a.last});
    if(a.circuit){
        s[0]=9;
        append(s,a.blocks);
        append(s,word(a.circuit->descriptor().size()));
        for(word z:a.circuit->descriptor())append(s,z);
    }else if(a.blocks>1){s[0]=8;append(s,a.blocks);}
    // Tags 12, 13, 14 distinguish deep single, multi and circuit instances.
    if(a.deep)s[0]=a.circuit?14:(a.blocks>1?13:12);
    for(word z:x){require(z<p);append(s,z);}
    for(word z:y){require(z<p);append(s,z);}
    append(s,root);return digest256(s);
}
Hash challenge(const Plan& a,word i,const Hash& prev,const Hash& root){
    Bytes s=framing({2,i,a.n});append(s,prev);append(s,root);return digest256(s);
}
void canonicalize(Ids& ids){
    std::sort(ids.begin(),ids.end());ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
}
Ids positions(const Plan& a,const Hash& prev,const Poly& final_coeffs){
    require(final_coeffs.size()==a.last);
    Bytes s=framing({3});append(s,prev);
    for(auto& x:final_coeffs)append(s,x);
    Hash end=digest256(s);
    word in[6]={4};std::memcpy(in+1,end.data(),32);
    Ids ids;
    for(word j=0;j<a.t;j++){
        in[5]=j;
        Hash h=digest256(in,sizeof(in));
        word idx;std::memcpy(&idx,h.data(),8);
        ids.push_back(idx&(a.n-1));
    }
    canonicalize(ids);return ids;
}
Ids residues(const Ids& ids,word mod){
    Ids out;
    for(auto x:ids)out.push_back(x%mod);
    canonicalize(out);return out;
}
Hash group_leaf(const Plan& a,word i,const Bytes& raw){
    Bytes s=framing({5,i,a.n});append(s,raw);return digest256(s);
}
Hash node(const Plan& a,int i,const Hash& left,const Hash& right){
    word buf[11];buf[0]=6;buf[1]=word(i);buf[2]=a.n;
    std::memcpy(buf+3,left.data(),32);std::memcpy(buf+7,right.data(),32);
    return digest256(buf,sizeof(buf));
}
Hash link(const Hash& prev,const word* cells,word count){
    word buf[5+256];require(count<=256);
    buf[0]=7;std::memcpy(buf+1,prev.data(),32);std::memcpy(buf+5,cells,count*8);
    return digest256(buf,(count+5)*8);
}
Hash tree(const Plan& a,int layer,std::vector<Hash> leaves,const Ids& targets,Bytes* auth){
    Ids cur=targets;
    require(dyadic(leaves.size()));
    for(size_t n=leaves.size();n>1;n/=2){
        if(auth){
            Ids parents;
            for(size_t i=0;i<cur.size();++i){
                word z=cur[i];require(z<n);
                if(i+1<cur.size() && (z^1)==cur[i+1])++i;
                else append(*auth,leaves[z^1]);
                parents.push_back(z/2);
            }
            cur.swap(parents);
        }
        for(size_t i=0;i<n/2;i++)leaves[i]=node(a,layer,leaves[i*2],leaves[i*2+1]);
    }
    return leaves[0];
}
bool authenticate(const Plan& a,int layer,word n,const Hash& root,const Ids& ids,
                  const std::vector<Hash>& selected,Reader& rd){
    require(!ids.empty() && ids.size()==selected.size() && dyadic(n));
    Ids cur=ids;
    auto dig=selected;
    while(n>1){
        size_t next=0;
        for(size_t i=0;i<cur.size();i++){
            word z=cur[i];require(z<n);
            Hash self=dig[i];
            Hash other=(i+1<cur.size() && (z^1)==cur[i+1]) ? dig[++i] : rd.hash();
            cur[next]=z/2;
            dig[next++]=(z&1)?node(a,layer,other,self):node(a,layer,self,other);
        }
        cur.resize(next);dig.resize(next);n/=2;
    }
    return cur.size()==1 && cur[0]==0 && dig[0]==root;
}

// y concatenates the endpoint of every interval. There is one unused
// exponent between consecutive intervals, no dummy oracle entries.
struct Boundary {
    Ext sum,ratio;
    Poly residual;
    Boundary(const Plan& a,const State& x,const State& y,Ext alpha) : residual(a.G) {
        require(x.size()==a.G && y.size()==a.blocks*a.G);
        const word k=a.stride();
        Ext shift=epow(alpha,k+1);
        sum=esum(alpha,k)*esum(shift,a.blocks);
        ratio=epow(shift,a.blocks); // alpha^(M+1)
        State start=a.circuit?x:encode_state(x);
        for(word j=0;j<a.G;j++)residual[j]=one*start[j];
        Ext weight=epow(alpha,k);
        for(word l=0;l<a.blocks;++l){
            // End of this interval and, except at the end, start of next.
            Ext coeff=(l+1==a.blocks?zero:alpha)*weight-weight;
            for(word j=0;j<a.G;j++){
                word v=a.circuit?y[l*a.G+j]:add(add(y[l*a.G+j],mul(3,y[l*a.G+(j+1)%a.G])),j+1);
                residual[j]=residual[j]+coeff*v;
            }
            weight=weight*shift;
        }
    }
};

// Transpose the linear constraints after multiplying equation j by rho^j.
// A and D weight the present P and U. The part from the G output equations
// (only that part) acquires the extra factor alpha at the row boundary.
struct Transpose {
    Poly A,D,tailA,tailD,lambda;
    Ext tau=one,constant{},tail_constant{},boundary{};
    Transpose(const Plan& q,const Boundary& bd):
        A(q.W),D(q.W),tailA(q.W),tailD(q.W),lambda(q.G){
        for(word j=0;j<q.W;j++){
            const Ext r=tau;
            tau=tau*bd.ratio;
            if(j<q.G){
                lambda[j]=r;
                boundary=boundary+r*bd.residual[j];
            }
            if(!q.circuit){
                A[(j+2)%q.W]=r;
                D[j]=D[j]+r;
                D[(j+1)%q.W]=D[(j+1)%q.W]+r*3;
                constant=constant+r*sub(j,(j+2)%q.W);
                continue;
            }
            const auto& f=q.circuit->forms[j];
            // For local wires subtract the wire in this time slot.
            // For outputs subtract the input in the NEXT time slot.
            if(j>=q.G)A[j]=A[j]-r;
            constant=constant+r*f.constant;
            if(j<q.G)tail_constant=tail_constant+r*f.constant;
            for(auto [slot,v]:f.terms){
                Ext t=r*v;
                auto& z=(slot&1)?D:A;
                z[slot/2]=z[slot/2]+t;
                if(j<q.G){
                    auto& tail=(slot&1)?tailD:tailA;
                    tail[slot/2]=tail[slot/2]+t;
                }
            }
        }
        if(!q.circuit){tailA=A;tailD=D;tail_constant=constant;}
        constant=constant*bd.sum;
        tail_constant=tail_constant*bd.sum;
    }
    Ext offset(const Plan& q,Ext alpha,Ext wlast)const{
        return (zero-constant*q.B-wlast*((alpha-one)*tail_constant+boundary))*inv(q.L);
    }
};

template<class F>
void parallel_for(word count,word threads,const F& task){
    threads=std::min(count,threads);
    require(threads>0 && threads<=64);
    std::vector<std::thread> pool;
    auto worker=[&](word j){
        task(count*j/threads,count*(j+1)/threads);
    };
    for(word j=1;j<threads;j++)pool.emplace_back(worker,j);
    worker(0);
    for(auto& t:pool)t.join();
}

