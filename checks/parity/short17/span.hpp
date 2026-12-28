#pragma once
#include "outer.hpp"
#include "syndrome.hpp"
#include "cubic.hpp"
#include "fourier.hpp"
#include "encode.hpp"
#include "joint.hpp"
#include "block.hpp"
#include "slot.hpp"
#include "quadpack.hpp"

// Short deterministic span. The public circuit and plan are trusted inputs.
// This reference deliberately keeps the complete trace and trees in memory.
namespace sp17 {
struct Params {
    word k,ell,g,b,d,L,B,u;
    Layers layers;
    word intervals=1;
    word workers=1; // Local tuning only, not transcript data.
    bool joined=false; // One commitment for the starts and first raw table.
    bool short_tags=false;
    bool differences=false; // Terminal wire codec for the single direct table.
    bool quadpack=false;
    word slots(const Circuit& c) const { return c.W*ell; }
    void validate(const Circuit& c) const {
        require(!differences && !quadpack); // Generic slot arguments have multiple tables.
        if(short_tags){
            require(u<=4096);
            for(auto l:layers)require(l.u<=4096);
        }
        require(workers>=1 && workers<=64);
        require(dyadic(c.G) && dyadic(c.W) && dyadic(k) && dyadic(ell));
        require(dyadic(g) && g>=2 && dyadic(b) && d<=30);
        require(k<=word(1)<<32 && ell<=word(1)<<32 && b<=word(1)<<31);
        require(dyadic(intervals) && k%intervals==0);
        outer_detail::check_plan(L,B,u,layers);
        require(slots(c)<=L && k<=(word(1)<<40)/slots(c));
        word n=k;
        auto fits=[&](word len){
            word width=std::min(len,L);
            require(width*B>=u && len/width<=(word(1)<<24));
        };
        fits(k*c.G);
        if(joined){
            require(L<=k*c.G && L<=(d?2*b:k)*slots(c));
            require((k*c.G+(d?2*b:k)*slots(c))/L<=(word(1)<<24));
        }
        for (word i=0;i<d;++i) {
            require(n>2*b && n%g==0 && g<=k);
            fits(2*b*slots(c)); fits(n);
            n/=g;
        }
        fits(n*slots(c));
    }
};
struct Result { State endpoints; Bytes proof; };

namespace detail {
inline word lg(word v){ require(dyadic(v)); return __builtin_ctzll(v); }
inline word ceil2(word v){ word t=1; while(t<v) t*=2; return t; }
inline Poly geom(Ext x,word n,Ext a=one){
    Poly v(n);
    for (Ext& t:v) {t=a;a=a*x;}
    return v;
}
inline Poly basis(const Poly& z,word l,word n){
    require(l+n<=z.size());
    Poly v(word(1)<<n);v[0]=one;
    for(word j=0,m=1;j<n;++j,m*=2){
        for(word i=0;i<m;++i){
            v[i+m]=v[i]*z[l+j];
            v[i]=v[i]-v[i+m];
        }
    }
    return v;
}
inline void fold(Poly& v,Ext z){
    word n=v.size()/2;
    for(word j=0;j<n;++j) v[j]=v[2*j]+(v[2*j+1]-v[2*j])*z;
    v.resize(n);
}
inline Poly scaled(Poly v,Ext a){ for(auto& t:v)t=t*a; return v; }
inline Ext sum(const Poly& v){ Ext t{}; for(auto x:v)t=t+x; return t; }
inline Ext state_dot(const Poly& w,const word* v){
    Ext t{};
    for(word i=0;i<w.size();++i) t=t+w[i]*v[i];
    return t;
}
inline Poly lift(const State& v){
    Poly out(v.size());
    for(word i=0;i<v.size();++i) out[i].c[0]=v[i];
    return out;
}
inline Bytes statement(const Circuit& c,const Params& a,const State& x,const State& y){
    a.validate(c);
    require(x.size()==c.G && y.size()==a.intervals*c.G);
    Bytes data=framing({0x5350414e00000001ULL,a.k,a.ell,a.g,a.b,a.d,a.L,a.B,a.u,
                        a.intervals,a.layers.size(),c.descriptor().size()});
    if(a.joined)data[0]=3;
    if(a.short_tags)data[0]|=4;
    for(auto f:a.layers){ append(data,f.expansion); append(data,f.radix); append(data,f.u); }
    for(word v:c.descriptor())append(data,v);
    for(word v:x){require(v<p);append(data,v);}
    for(word v:y){require(v<p);append(data,v);}
    return data;
}

// The verifier reads exactly the prescribed scalars even at degenerate coins.
struct Stream {
    Coins coins;
    Bytes* dst;
    Reader* src;
    bool proving() const { return dst!=nullptr; }
    Stream(const Hash& seed,Reader& input):coins(Coins::Resume{},seed),dst(nullptr),src(&input){}
    Stream(const Hash& seed,Bytes& output):coins(Coins::Resume{},seed),dst(&output),src(nullptr){}
    Stream(const Bytes& header,Bytes* output,Reader* input):coins(header),dst(output),src(input){
        require(bool(dst)!=bool(src));
    }
    Poly send(word tag,word count,Poly values={}){
        if(!proving())values=outer_detail::read_fields(*src,count);
        require(values.size()==count);
        Bytes data=outer_detail::fields(values);
        if(proving()) append(*dst,data);
        coins.bind(tag,data);
        return values;
    }
    Ext scalar(word tag,Ext e={}){ return send(tag,1,{e})[0]; }
    Ext challenge{};
    Ext round(word tag,Ext target,Poly coeff,word degree=3,const Poly* conditioned=nullptr){
        // Transmit coefficients 0, 2, ..., degree. The linear coefficient
        // is inferred even if the challenge happens to be 0 or 1.
        Poly t=send(tag,degree,std::move(coeff));
        Ext c1=target-t[0]-sum(t), z=(challenge=conditioned?qp::challenge(coins,*conditioned):coins.scalar(0)), y=t.back();
        for(word j=degree-1;j>1;--j) y=y*z+t[j-1];
        return (y*z+c1)*z+t[0];
    }
};

struct Table {
    word id,R,C,width,base,count;
    bool extension;
    Poly data;
    Hash root;
    std::unique_ptr<Tree> tree;
    std::vector<Term> terms;
    void add_term(Poly row,Poly col){
        require(row.size()==R && col.size()==C);
        terms.push_back({std::move(row),std::move(col)});
    }
    State natural(const State& ids,word B) const {
        State out=ids;
        for(word& i:out)i%=B*width;
        return out;
    }
    void commit(Stream& io,const Params& a) {
        if(io.proving()){
            require(data.size()==R*C);
            auto leaves=encode_flat(data,extension,width,a.B,a.workers);
            tree=std::make_unique<Tree>(id,a.u,std::move(leaves),a.workers,a.short_tags);
            root=tree->root();
            append(*io.dst,root);
        }else root=io.src->hash();
        io.coins.bind(id,Bytes(root.begin(),root.end()));
    }
};
// The block mixing vector is a complete multilinear basis, so its
// coefficients sum to one. A common offset of every base-field column
// moves the combination by exactly that offset, even at Boolean coins.
inline void restore_base(Bytes& leaf,const Poly& mix,Ext expected){
    require(!mix.empty() && leaf.size()==mix.size()*sizeof(word));
    Reader r{leaf};
    require(r.scalar()==0);
    Ext delta{};
    for(word h=1;h<mix.size();++h)delta=delta+mix[h]*r.scalar();
    const Ext origin=expected-delta;
    require(outer_detail::base_point(origin));
    auth_detail::translate(leaf,origin,sizeof(word));
}
struct Ledger {
    Stream& io;
    const Params& a;
    word H=0;
    std::vector<Table> tables;
    Ext target{};
    word add(word rows,word cols,bool extension,Poly v){
        const word id=tables.size(),l=std::min(rows*cols,a.L);
        require(cols<=l && l%cols==0 && id<100);
        tables.push_back({id+1,rows,cols,l,H,rows*cols/l,extension,std::move(v),{},{},{}});
        if(a.joined && id==1){
            Table& first=tables[0];
            const auto& second=tables[1];
            require(!extension && first.width==l);
            if(io.proving())first.data.insert(first.data.end(),second.data.begin(),second.data.end());
            const word old=first.R;
            first.R+=rows*cols/first.C;
            first.commit(io,a);
            first.R=old;
            if(io.proving())first.data.resize(old*first.C);
        }else if(!a.joined || id>1)tables.back().commit(io,a);
        H+=tables.back().count;
        return id;
    }
    // A lifted table of width l has coefficients only at multiples of L/l.
    void original_open(const State& ids,Bytes& out) const {
        if(a.differences){
            require(!a.joined && tables.size()==1 && !tables.front().extension &&
                    tables.front().width==a.L && dyadic(H));
        }
        const word cell=a.differences && a.layers.empty()?sizeof(word)*(a.quadpack?qp::chunk(H):1):0;
        for(const auto& t:tables)if(!a.joined || t.id!=2)t.tree->open(t.natural(ids,a.B),out,cell);
    }
    void original_differences(const Poly& mix,const State& ids,const Poly& expected)const{
        require(a.differences && a.layers.empty() && !a.joined && tables.size()==1);
        const auto& t=tables.front();
        require(!t.extension && t.width==a.L && mix.size()==t.count && sum(mix)==one &&
                expected.size()==ids.size());
        if(a.quadpack){
            const qp::Solver solver(mix);
            read_open(*io.src,t.id,a.u,t.width*a.B,t.count*sizeof(word),ids,t.root,a.short_tags,
                      8*solver.width,[&](word j,Bytes& leaf){solver.restore(leaf,mix,expected[j]);});
            return;
        }
        read_open(*io.src,t.id,a.u,t.width*a.B,t.count*sizeof(word),ids,t.root,a.short_tags,
                  sizeof(word),[&](word j,Bytes& leaf){restore_base(leaf,mix,expected[j]);});
    }
    Poly original_read(const Poly& mix,const State& ids) const {
        Poly v(ids.size());
        for(const auto& t:tables){
            if(a.joined && t.id==2)continue;
            const word count=t.count+(a.joined && t.id==1?tables[1].count:0);
            auto leaves=read_open(*io.src,t.id,a.u,t.width*a.B,count*(t.extension?32:8),
                                  t.natural(ids,a.B),t.root,a.short_tags);
            for(word j=0;j<v.size();++j){
                Reader r{leaves[j]};
                for(word h=0;h<count;++h){
                    Ext w=mix[t.base+h];
                    v[j]=v[j]+(t.extension?w*r.ext():w*r.scalar());
                }
                require(!r.left());
            }
        }
        return v;
    }
    Ext contract(const Poly& mix,const Poly& beta,const Poly& terminal) const;
    void close();
};


// Evaluate the remaining contraction without ever building a table of
// R*C weights. Reversed powers factor across binary digits of each radix.
inline Ext Ledger::contract(const Poly& mix,const Poly& beta,const Poly& terminal) const{
    require(beta.size()==a.layers.size());
    Poly bits;
    word cutoff=1;
    for(word i=0;i<beta.size();++i){
        Ext x=beta[i];
        for(word r=a.layers[i].radix;r>1;r/=2){
            bits.push_back(x);
            x=x*x;
            cutoff*=2;
        }
    }
    require(terminal.size()*cutoff==a.L);
    auto weights=[&](word lower,word upper){
        Poly q(1,one);
        for(word h=lower;h<upper;++h){
            word n=q.size();
            q.resize(2*n);
            for(word j=0;j<n;++j){
                q[n+j]=q[j];
                if(h<bits.size())q[j]=q[j]*bits[h];
            }
        }
        return q;
    };
    Ext total{};
    for(const auto& t:tables){
        const word l=t.width,stride=a.L/l,chunk=t.C*stride,m=l/t.C;
        const auto wc=weights(lg(stride),lg(chunk));
        Poly wr;
        // The low zero bits introduced by a lift contribute beta powers too.
        Ext lift_factor=one;
        for(word i=0;i<lg(stride) && i<bits.size();++i)lift_factor=lift_factor*bits[i];
        for(const auto& term:t.terms){
            Poly col(std::max(word(1),chunk/cutoff));
            for(word j=0;j<t.C;++j)
                col[j*stride/cutoff]=col[j*stride/cutoff]+term.col[j]*wc[j];
            if(term.kind!=Kind::Full){
                Fragment f;
                for(word h=lg(chunk);h<bits.size();++h){
                    f.left.push_back(bits[h]);
                    f.right.push_back(one);
                }
                const word M=f.low(),n=t.R/M;
                // For the state-only argument, the high block and the
                // within-block rank are disjoint bit ranges. Separate them
                // to avoid constructing or evaluating a length-N vector.
                const bool split=tables.size()==1;
                const word middle=split?m/M:n;
                f.high.resize(middle);
                for(word i=0;i<middle;++i) {
                    Ext v{};
                    for(word j=0;j<col.size();++j)
                        v=v+col[j]*terminal[(i*M%m)*chunk/cutoff+j];
                    f.high[i]=split?v:v*mix[t.base+i*M/m];
                }
                if(split && term.kind==Kind::Multilinear){
                    Fragment high{{},{},mix};
                    const Poly zhi(term.row.begin()+lg(m),term.row.end());
                    total=total+f.mle(term.row)*high.mle(zhi)*term.scale*lift_factor;
                    continue;
                }
                if(term.kind==Kind::Digits){
                    require(split && term.row.size()>=mix.size() && f.low()*f.high.size()==m);
                    const word end=term.row.size()-mix.size();
                    Ext high{},low=f.digits(term.row,term.index,end);
                    for(word j=0;j<mix.size();++j)high=high+term.row[end+j]*mix[j];
                    total=total+low*high*term.scale*lift_factor;
                    continue;
                }
                if(term.kind==Kind::Geometric){
                    require(split);
                    Fragment high{{},{},mix};
                    total=total+f.at_power(term.rho)*high.at_power(epow(term.rho,m))*term.scale*lift_factor;
                    continue;
                }
                if(split && term.kind==Kind::Shifted){
                    Fragment high{{},{},mix};
                    const Ext r=term.rho,rm=epow(r,m-1);
                    const Ext v=f.shifted(r)*mix[0]+rm*f.at_power(r)*high.shifted(rm*r);
                    total=total+v*term.scale*lift_factor;
                    continue;
                }
                if(term.kind==Kind::Sparse){
                    if(wr.empty())wr=weights(lg(chunk),lg(chunk)+lg(M));
                    // A nonzero row j sees the product of its low and high
                    // weights. Keep the two slices separate, including lifts.
                    Ext sparse{};
                    for(word i=0;i<term.row.size();++i){
                        const word j=term.index[i];
                        const Ext h=split?f.high[(j%m)/M]*mix[j/m]:f.high[j/M];
                        sparse=sparse+term.row[i]*wr[j%M]*h;
                    }
                    total=total+sparse*lift_factor;
                    continue;
                }
                const Ext value=term.kind==Kind::Multilinear?f.mle(term.row):
                    term.kind==Kind::Shifted?f.shifted(term.rho):
                    f.moment(term.rho,term.count,term.shift,term.kind==Kind::Endpoint);
                total=total+value*term.scale*lift_factor;
                continue;
            }
            const auto base_weights=weights(lg(chunk),lg(a.L));
            Poly row(m);
            for(word i=0;i<term.row.size();++i){
                row[i%m]=row[i%m]+mix[t.base+i/m]*term.row[i];
            }
            Ext piece{};
            for(word i=0;i<m;++i){
                Ext dot{};
                for(word j=0;j<col.size();++j)
                    dot=dot+col[j]*terminal[i*chunk/cutoff+j];
                piece=piece+dot*row[i]*base_weights[i];
            }
            total=total+piece*lift_factor;
        }
    }
    return total;
}

inline void Ledger::close(){
    const word padded=ceil2(H),L=a.L;
    Poly data,weight,z;
    if(io.proving()){
        // All blocks past H are zero in both arrays. Keep only the
        // missing sibling, if any, of the last occupied block.
        const word active=H==1?1:H+(H&1);
        data.resize(active*L);
        weight.resize(active*L);
        const word jobs=std::min(a.workers,std::max(word(1),active*L/8192));
        block_detail::parallel(jobs,[&](word id){
            for(const auto& t:tables){
                const word stride=L/t.width;
                const word lo=id*t.R/jobs,hi=(id+1)*t.R/jobs;
                for(word i=lo;i<hi;++i){
                    const word offset=t.base*L+i*t.C*stride;
                    for(word j=0;j<t.C;++j)data[offset+j*stride]=t.data[i*t.C+j];
                    for(const auto& term:t.terms){
                        const Ext r=term.row[i];
                        if(r==zero)continue;
                        for(word j=0;j<t.C;++j){
                            auto& v=weight[offset+j*stride];
                            v=v+r*term.col[j];
                        }
                    }
                }
            }
        });
        for(auto& t:tables){Poly().swap(t.data);std::vector<Term>().swap(t.terms);}
    }
    for(word m=padded;m>1;m/=2){
        Poly coeff;
        if(io.proving())coeff=block_message(data,weight,L,a.workers);
        target=io.round(105,target,std::move(coeff),2,a.quadpack && z.size()<2?&z:nullptr);
        z.push_back(io.challenge);
        if(io.proving()){
            block_fold(data,weight,L,io.challenge,a.workers);
            if(m>2 && ((data.size()/L)&1)){
                data.resize(data.size()+L);
                weight.resize(weight.size()+L);
            }
        }
    }
    if(io.proving()){
        Poly(data).swap(data);
        Poly(weight).swap(weight);
        outer_prove(io.coins,*io.dst,data,weight,target,a.B,a.u,a.layers,
            [&](const State& ids,Bytes& out){original_open(ids,out);},a.workers,a.short_tags,
            a.differences);
    }else{
        Poly mix=basis(z,0,z.size());
        outer_verify_contracted(io.coins,*io.src,L,
            [&](const Poly& beta,const Poly& end){return contract(mix,beta,end);},
            target,a.B,a.u,a.layers,[&](const State& ids){return original_read(mix,ids);},
            a.short_tags,a.differences,
            [&](const State& ids,const Poly& expected){original_differences(mix,ids,expected);});
    }
}

struct Linear {
    Poly wire,B,D;
    Ext constant{},last{};
    Linear(const Circuit& c,word ell,Ext alpha):
        wire(geom(alpha,c.G)),B(ell*c.W),D(ell*c.W){
        std::copy(wire.begin(),wire.end(),B.begin());
        Ext a=epow(alpha,c.G);
        for(word t=0;t<ell;++t){
            const word base=t*c.W;
            if(t+1==ell)last=a;
            for(word v=0;v<c.W;++v){
                const Affine& f=c.forms[v];
                constant=constant+a*f.constant;
                for(auto [i,b]:f.terms){
                    Ext& y=(i&1?D:B)[base+i/2];
                    y=y+a*b;
                }
                if(v>=c.G)B[base+v]=B[base+v]-a;
                else if(t+1<ell)B[base+c.W+v]=B[base+c.W+v]-a;
                a=a*alpha;
            }
        }
    }
};

inline State select(const Coins& coins,word n,word g){
    const word bits=lg(g);
    State index(n/g);
    Hash buffer{};
    word pos=256,lane=0;
    for(word j=0;j<index.size();++j){
        word low=0;
        for(word h=0;h<bits;++h){
            if(pos==256){buffer=coins.bits(lane++);pos=0;}
            low|=word((buffer[pos/8]>>(pos%8))&1)<<h;
            ++pos;
        }
        index[j]=g*j+low;
    }
    return index;
}

inline Poly weighted_rows(word n,word b,Ext rho,bool terminal){
    if(terminal)return geom(rho,n);
    // Evaluate sum_{h<b} (rho * omega^j)^h for every j in O(n).
    // At height m, j and j+m/2 have opposite linear factors.
    require(dyadic(b) && n>=b && dyadic(n));
    Poly v(n);
    for(word j=0;j<n/b;++j)v[j]=one;
    Poly squares;
    for(word j=b;j>1;j/=2){squares.push_back(rho);rho=rho*rho;}
    for(word m=2*n/b;m<=n;m*=2){
        const word omega=rootof(m);
        const Ext r=squares.back();squares.pop_back();
        word x=1;
        for(word j=0;j<m/2;++j){
            const Ext f=v[j],g=(f*r)*x;
            v[j]=f+g; v[j+m/2]=f-g;
            x=mul(x,omega);
        }
    }
    return v;
}

inline Poly checksum(const State& U,word n,word s,word b,word workers=1){
    return lift(fast_syndrome(U,n,s,b,workers));
}

struct Stage {
    word n,raw,quadratic;
    State original,next;
    Ext rho,m{},target{},factor{};
    Linear linear;
    Poly w,slot;
    Stage(word id,const Circuit& c,const Params& a,Stream& io,State ranks,bool end):
        n(ranks.empty()?a.k:ranks.size()),raw(id),quadratic(id),original(std::move(ranks)),
        rho(io.coins.scalar(1)),linear(c,a.ell,io.coins.scalar(0)),
        w(original.empty()?Poly{}:weighted_rows(n,a.b,rho,end)){}
};

inline void slot_check(Stage& h,const Params& a,Ledger& book,const State& raw){
    auto& io=book.io;
    Poly z,D=h.linear.D,v;
    auto begin=[&](Ext m){return h.m=h.target=io.scalar(100,m);};
    auto next=[&](Poly msg){
        h.target=io.round(101,h.target,std::move(msg));
        z.push_back(io.challenge);
        fold(D,io.challenge);
        return io.challenge;
    };
    if(io.proving())v=prove_slot(raw,h.linear.D,h.w,a.workers,begin,next);
    else{
        begin({});
        while(D.size()>1)next({});
    }
    h.factor=D[0];
    h.slot=basis(z,0,z.size());
    h.quadratic=book.add(h.n,1,true,std::move(v));
    h.next=select(io.coins,h.n,a.g);
}

struct Cube {
    Poly v,w;
    Poly round() const{
        if(v.size()==1)return {w[0]*(v[0]*v[0]),zero,zero};
        return joint_round(v,w);
    }
    void fix(Ext r){
        if(v.size()==1)w[0]=w[0]*(one-r);
        else fold_pair(v,w,r);
    }
};

// The terminal message precedes tau. The first log(s) joint rounds
// consume slot coefficients from the terminal prover, then its projected
// column enters as the last ordinary row cube.
inline Ext joint(Ledger& book,std::vector<Stage>& stages,const State& raw){
    const auto& a=book.a;
    auto& io=book.io;
    auto& end=stages.back();
    const word s=end.linear.D.size();
    const word P=lg(std::max(a.d?a.k:word(1),end.n*s));
    Poly tau,z;
    Ext t{};
    std::vector<Cube> cubes;
    auto begin=[&](Ext m){
        end.m=end.target=io.scalar(100,m);
        tau=geom(io.coins.scalar(0),a.d+1);
        for(word i=0;i<=a.d;++i){
            const auto& h=stages[i];
            t=t+tau[i]*h.target;
            if(io.proving() && i<a.d)
                cubes.push_back({book.tables[h.quadratic].data,scaled(h.w,h.factor)});
        }
        return t;
    };
    auto next=[&](Poly terminal){
        Poly msg(3);
        for(word i=0;i<cubes.size();++i){
            auto coeff=cubes[i].round();
            for(word j=0;j<3;++j)msg[j]=msg[j]+tau[i]*coeff[j];
        }
        for(word j=0;j<terminal.size();++j)msg[j]=msg[j]+tau[a.d]*terminal[j];
        t=io.round(102,t,std::move(msg));
        z.push_back(io.challenge);
        for(auto& cube:cubes)cube.fix(io.challenge);
        return io.challenge;
    };
    if(io.proving()){
        auto v=prove_slot(raw,end.linear.D,end.w,a.workers,begin,next);
        require(z.size()==lg(s));
        auto factor=outer_detail::dot(end.linear.D,basis(z,0,z.size()));
        cubes.push_back({std::move(v),scaled(end.w,factor)});
    }else begin({});
    while(z.size()<P)next({});
    Poly V;
    for(const auto& cube:cubes)V.push_back(cube.v[0]);
    V=io.send(103,a.d+1,std::move(V));
    Ext check{};
    const Ext zeta=io.coins.scalar(0);
    Ext batch=one;
    for(word i=0;i<=a.d;++i){
        const auto& h=stages[i];
        word low=i==a.d?lg(s):0;
        auto& table=book.tables[h.quadratic];
        Ext coef{};
        if(h.w.empty()){
            const word bits=lg(h.n/a.b);
            Fragment f;
            for(word j=0;j<bits;++j){
                f.left.push_back(one-z[j]);
                f.right.push_back(z[j]);
            }
            f.high=basis(z,bits,lg(a.b));
            coef=f.moment(h.rho,a.b,zero,false)*h.factor;
            table.terms.push_back({z,{one},Kind::Multilinear,{},batch});
        }else{
            Poly row=basis(z,low,lg(h.n));
            Poly col=basis(z,0,low);
            coef=outer_detail::dot(h.w,row)*(i==a.d?outer_detail::dot(h.linear.D,col):h.factor);
            table.add_term(scaled(std::move(row),batch),std::move(col));
        }
        for(word j=lg(h.n)+low;j<P;++j)coef=coef*(one-z[j]);
        check=check+tau[i]*coef*(V[i]*V[i]);
        book.target=book.target+batch*V[i];
        batch=batch*zeta;
    }
    require(check==t);
    return zeta;
}

// All linear assertions share one batching challenge. Each row of a
// checksum equality has its own exponent, even at repeated endpoints.
inline Ext assertions(const Circuit& c,Ledger& book,const std::vector<Stage>& stages,
                       const State& x,const State& y,Ext zeta){
    const auto& a=book.a;
    const word s=a.slots(c);
    Table& E=book.tables[0];
    Ext batch=epow(zeta,a.d+1);
    for(word i=0;i<=a.d;++i){
        const auto& h=stages[i];
        const auto& l=h.linear;
        auto& raw=book.tables[h.raw];
        Ext begin{},end{},total{};
        if(h.w.empty()){
            begin=zero-esum(h.rho,a.b);
            end=zero-l.last*esum(h.rho*inv(rootof(h.n)),a.b);
            total=one*h.n;
            E.terms.push_back({{},l.wire,Kind::Endpoint,{},zero-batch,h.rho,l.last,a.b});
        }else if(!book.io.proving()){
            Term e{{},l.wire,Kind::Sparse};
            for(word j=0;j<h.n;++j){
                word o=h.original[j];
                if(!o)begin=begin-h.w[j];
                else {e.index.push_back(o);e.row.push_back(zero-batch*h.w[j]);}
                Ext v=h.w[j]*l.last;
                if(o+1==a.k)end=end-v;
                else {e.index.push_back(o+1);e.row.push_back(zero-batch*v);}
            }
            total=sum(h.w);
            E.terms.push_back(std::move(e));
        }else{
            Poly endpoint(a.k);
            for(word j=0;j<h.n;++j){
                word o=h.original[j];
                endpoint[o]=endpoint[o]-h.w[j];
                Ext v=h.w[j]*l.last;
                if(o+1<a.k)endpoint[o+1]=endpoint[o+1]-v;
                else end=end-v;
            }
            begin=endpoint[0];
            endpoint[0]=zero;
            total=sum(h.w);
            E.add_term(scaled(std::move(endpoint),batch),l.wire);
        }
        const Ext k=h.m+l.constant*total+begin*state_dot(l.wire,x.data())
                    +end*state_dot(l.wire,&y[y.size()-c.G]);
        Poly row=i==a.d?h.w:geom(h.rho,a.b);
        row.resize(raw.R);
        raw.add_term(scaled(std::move(row),batch),l.B);
        book.target=book.target-batch*k;
        batch=batch*zeta;

        // At i<d check H_i V_{r|i} = Y_i lambda_r. At i=d replace H_i
        // by the identity and use the actual terminal rows.
        const Poly right=geom(zeta,raw.R);
        if(h.w.empty()){
            book.tables[h.quadratic].terms.push_back({{},{one},Kind::Fourier,{},batch,zeta,zero,2*a.b});
            raw.add_term(scaled(right,zero-batch),h.slot);
            batch=batch*epow(zeta,raw.R);
            continue;
        }
        const Poly left=i==a.d?geom(zeta,h.n):weighted_rows(h.n,2*a.b,zeta,false);
        State address(h.n);
        std::iota(address.begin(),address.end(),word(0));
        for(word back=i+1;back>0;--back){
            const word r=back-1;
            const auto& prev=stages[r];
            if(r<i)for(word& v:address)v=prev.next[v];
            if(r==a.d)continue;
            if(book.io.proving()){
                Poly history(prev.n);
                for(word j=0;j<h.n;++j)history[address[j]]=batch*left[j];
                book.tables[prev.quadratic].add_term(std::move(history),{one});
            }else book.tables[prev.quadratic].terms.push_back({scaled(left,batch),{one},Kind::Sparse,address});
            raw.add_term(scaled(right,zero-batch),prev.slot);
            batch=batch*epow(zeta,raw.R);
        }
        require(raw.C==s);
    }
    if(a.intervals>1){
        Term term{};
        if(book.io.proving())term.row.resize(a.k);
        else term.kind=Kind::Sparse;
        const Poly wire=geom(zeta,c.G);
        const Ext skip=epow(zeta,c.G);
        for(word j=1;j<a.intervals;++j){
            const word index=j*(a.k/a.intervals);
            if(book.io.proving())term.row[index]=batch;
            else {term.index.push_back(index);term.row.push_back(batch);}
            book.target=book.target+batch*state_dot(wire,&y[(j-1)*c.G]);
            batch=batch*skip;
        }
        term.col=wire;
        E.terms.push_back(std::move(term));
    }
    return batch;
}

// An optional argument may bind an additional table after the starts.
// Both hooks are determined by the public format. They are never supplied
// by an untrusted proof.
struct BoundaryCheck {
    virtual void bind(Ledger& book)=0;
    virtual void check(Ledger& book,Ext batch,const State& x)=0;
    virtual ~BoundaryCheck()=default;
};

inline void run(const Circuit& c,const Params& a,const State& x,const State& y,
                State trace,Stream& io,BoundaryCheck* extra=nullptr){
    const word s=a.slots(c);
    Ledger book{io,a,0,{},{}};
    Poly starts;
    if(io.proving()){
        require(trace.size()==a.k*s);
        starts.resize(a.k*c.G);
        for(word j=0;j<a.k;++j)for(word i=0;i<c.G;++i)starts[j*c.G+i].c[0]=trace[j*s+i];
    }
    book.add(a.k,c.G,false,std::move(starts));
    if(extra)extra->bind(book);
    std::vector<Stage> stages;
    Ext zeta{};
    State ranks(io.proving() || !a.d?a.k:0);
    std::iota(ranks.begin(),ranks.end(),word(0));
    for(word i=0;i<=a.d;++i){
        const word n=i?ranks.size():a.k;
        const bool end=i==a.d;
        State selected;
        if(io.proving() && i>0){
            selected.reserve(s*n);
            for(word j:ranks) selected.insert(selected.end(),trace.begin()+j*s,trace.begin()+(j+1)*s);
        }
        const State& U=i==0?trace:selected;
        Poly table;
        if(io.proving())table=end?lift(U):checksum(U,n,s,a.b,a.workers);
        word id=book.add(end?n:2*a.b,s,false,std::move(table));
        stages.emplace_back(id,c,a,io,std::move(ranks),end);
        auto& h=stages.back();
        if(end)zeta=joint(book,stages,U);
        else{
            slot_check(h,a,book,U);
            ranks.resize(h.next.size());
            for(word j=0;j<ranks.size();++j)ranks[j]=h.original.empty()?h.next[j]:h.original[h.next[j]];
        }
    }
    State().swap(trace);
    // zeta was used for the final evaluation equations in joint().
    const Ext batch=assertions(c,book,stages,x,y,zeta);
    if(extra)extra->check(book,batch,x);
    book.close();
}
} // namespace detail

inline Result prove(const Circuit& c,const Params& a,const State& x){
    a.validate(c);
    require(x.size()==c.G);
    for(word v:x)require(v<p);
    const word s=a.slots(c);
    State trace(a.k*s),v=x;
    Result result;
    for(word j=0;j<a.k;++j){
        for(word i=0;i<a.ell;++i)c.advance(v.data(),&trace[j*s+i*c.W]);
        if((j+1)%(a.k/a.intervals)==0)result.endpoints.insert(result.endpoints.end(),v.begin(),v.end());
    }
    detail::Stream io(detail::statement(c,a,x,result.endpoints),&result.proof,nullptr);
    detail::run(c,a,x,result.endpoints,std::move(trace),io);
    return result;
}

inline bool verify(const Circuit& c,const Params& a,const State& x,const Result& result){
    try {
        Reader input{result.proof};
        detail::Stream io(detail::statement(c,a,x,result.endpoints),nullptr,&input);
        detail::run(c,a,x,result.endpoints,{},io);
        return !input.left();
    } catch(const std::invalid_argument&){return false;}
}
} // namespace sp17

