#pragma once
#include "mixed.hpp"
#include <exception>

// Same transcript as prove_mixed, supplied with a stream of regenerated
// rows. A worker uses the pointer only until its next call to raw().
namespace sp17 {
namespace moments_detail {
using Raw=std::function<const word*(word,word)>;
using Next=std::function<Ext(Poly)>;
using BaseSum=slot_detail::BaseSum;
constexpr word chunk=word(1)<<20;

// The caller thread alone handles transcript callbacks. Propagate a
// failure in the row generator after all workers have stopped reading.
template<class Func>
inline void rows(word n,word lanes,Func fn) {
    std::vector<std::exception_ptr> errors(lanes);
    block_detail::parallel(lanes,[&](word worker) {
        try {
            const word len=n/lanes,extra=n%lanes;
            const word first=worker*len+std::min(worker,extra);
            fn(worker,first,first+len+(worker<extra));
        } catch(...) {
            errors[worker]=std::current_exception();
        }
    });
    for(auto& error:errors)if(error)std::rethrow_exception(error);
}

inline word group_bits(word a,word remaining,word tail_bits,bool narrow=false) {
    // Minimize row passes, then the number of ternary table entries.
    // The first group has dedicated kernels through three bits. Each
    // later group uses at most W entries, and the terminal bits must
    // fit the projected row budget. Equal costs prefer a smaller e.
    // In a narrow suspended proof, leave one bit for the last pass.
    // The preceding groups can use at most 2W ternary entries each.
    if(narrow){
        if(!remaining)return 0;
        if(!a)return remaining==1?1:std::min(word(3),remaining-1);
        tail_bits=1;
    }else if(remaining<=2)return remaining;
    if(!a)return remaining==3?2:3;
    require(a+remaining<=30 && tail_bits>=(narrow?1:2));
    struct Cost { word passes,cells,bits; };
    Cost best[31]{};
    const word m=a+remaining;
    for(word r=1;r<=remaining;++r){
        auto& current=best[r];
        current.passes=UINT64_MAX;
        word tri=1;
        for(word e=1;e<=r;++e){
            tri*=3;
            if(tri>(word(1)<<(m-r+e+word(narrow))))break;
            if(e==r?e>tail_bits:r-e<(narrow?1:2))continue;
            const auto later=best[r-e];
            const word count=1+later.passes,entries=(tri<<(r-e))+later.cells;
            if(count<current.passes || (count==current.passes && entries<current.cells))
                current={count,entries,e};
        }
        require(current.bits);
    }
    return best[remaining].bits;
}
inline word power3(word e) {
    word k=1;
    for(word i=0;i<e;++i)k*=3;
    return k;
}

// Nine base products per quartic product by splitting into two pairs.
// Delay each diagonal or pair sum until the worker has finished its rows.
// All inputs to Wide are reduced, and a lane uses this path for at most
// chunk rows. The last reduction accounts for Z^4 = 7.
struct ProductSum {
    cubic_detail::Wide t[9];
    inline void accumulate(Ext x,Ext y) {
        for(int i=0;i<4;++i)t[i].accumulate(x.c[i],y.c[i]);
        const word x01=add(x.c[0],x.c[1]),x23=add(x.c[2],x.c[3]);
        const word y01=add(y.c[0],y.c[1]),y23=add(y.c[2],y.c[3]);
        t[4].accumulate(x01,y01);t[5].accumulate(x23,y23);
        t[6].accumulate(add(x.c[0],x.c[2]),add(y.c[0],y.c[2]));
        t[7].accumulate(add(x.c[1],x.c[3]),add(y.c[1],y.c[3]));
        t[8].accumulate(add(x01,x23),add(y01,y23));
    }
    inline Ext finish()const {
        word a[9];
        for(int i=0;i<9;++i)a[i]=t[i].finish();
        const word c01=sub(a[4],add(a[0],a[1])),c23=sub(a[5],add(a[2],a[3]));
        const word c02=sub(a[6],add(a[0],a[2])),c13=sub(a[7],add(a[1],a[3]));
        return {{add(a[0],mul(7,add(a[2],c13))),add(c01,mul(7,c23)),
                 add(add(c02,a[1]),mul(7,a[3])),sub(sub(a[8],add(a[4],a[5])),add(c02,c13))}};
    }
};

inline Ext project(const word* row,const Poly& basis) {
    if(basis.size()==2) {
        Ext t=basis[1]*sub(row[1],row[0]);
        t.c[0]=add(t.c[0],row[0]);
        return t;
    }
    Ext x{};
    for(word first=0;first<basis.size();first+=chunk) {
        BaseSum sum{};
        const word last=std::min(first+chunk,word(basis.size()));
        for(word i=first;i<last;++i)sum.add_product(basis[i],row[i]);
        x=x+sum.finish();
    }
    return x;
}

// Low digits become ternary first. Expand from the high end so that a
// suffix never overwrites an unprocessed input. Digit 2 is x1-x0.
template<class T>
inline void extend(T* x,word length) {
    for(word stride=1;length>1;stride*=3,length/=2) {
        for(word i=length/2;i-->0;) {
            const T* src=x+2*i*stride;
            T* dst=x+3*i*stride;
            for(word j=0;j<stride;++j) {
                const T a=src[j],b=src[stride+j];
                dst[j]=a;
                dst[stride+j]=b;
                if constexpr(std::is_same_v<T,word>)dst[2*stride+j]=sub(b,a);
                else dst[2*stride+j]=b-a;
            }
        }
    }
}

inline void merge(Poly& v,word lanes) {
    const word m=v.size()/lanes;
    for(word t=1;t<lanes;++t)
        for(word i=0;i<m;++i)v[i]=v[i]+v[t*m+i];
    v.resize(m);
}

template<class Cell>
inline void triple(Cell* q,Ext w,word a,word b) {
    const word d=sub(b,a);
    if constexpr(std::is_same_v<Cell,BaseSum>) {
        q[0].add_product(w,mul(a,a));
        q[1].add_product(w,mul(b,b));
        q[2].add_product(w,mul(d,d));
    }else{
        q[0]=q[0]+w*mul(a,a);
        q[1]=q[1]+w*mul(b,b);
        q[2]=q[2]+w*mul(d,d);
    }
}
template<class Cell>
inline void nine(Cell* q,Ext w,word a,word b,word c,word d) {
    triple(q,w,a,b);
    triple(q+3,w,c,d);
    triple(q+6,w,sub(c,a),sub(d,b));
}
// At the first group all transformed values are base-field elements.
// Accumulate the linear columns in the same pass, if needed.
inline void initial(const Raw& raw,const Poly& w,word lanes,word s,word e,
                    Poly& linear,Poly& q,Poly& tail) {
    const word g=word(1)<<e,k=power3(e),len=s/g*k;
    q.resize(len*lanes);
    rows(w.size(),lanes,[&](word id,word first,word last){
        auto* quad=q.data()+id*len;
        auto* l=linear.empty()?nullptr:linear.data()+id*s;
        const bool delayed=g==8 && last-first>=4 && last-first<=chunk;
        std::vector<BaseSum> acc(delayed?len:0);
        word temp[27];
        for(word i=first;i<last;++i) {
            const word* x=raw(id,i);
            require(x!=nullptr);
            const Ext weight=w[i];
            if(l)for(word j=0;j<s;++j)l[j]=l[j]+weight*x[j];
            if(!tail.empty())
                for(word j=0;j<s;++j)tail[i*s+j].c[0]=x[j];
            if(g==8) {
                auto add8=[&](auto* table){
                    for(word j=0,p0=0;j<s;j+=8,p0+=27) {
                        const auto* a=x+j;
                        nine(table+p0,weight,a[0],a[1],a[2],a[3]);
                        nine(table+p0+9,weight,a[4],a[5],a[6],a[7]);
                        nine(table+p0+18,weight,sub(a[4],a[0]),sub(a[5],a[1]),
                                         sub(a[6],a[2]),sub(a[7],a[3]));
                    }
                };
                if(delayed)add8(acc.data());else add8(quad);
            } else for(word j=0,p0=0;j<s;j+=g,p0+=k) {
                std::copy_n(x+j,g,temp);
                extend(temp,g);
                for(word b=0;b<k;++b)
                    quad[p0+b]=quad[p0+b]+weight*mul(temp[b],temp[b]);
            }
        }
        if(delayed)for(word j=0;j<len;++j)quad[j]=acc[j].finish();
    });
    merge(q,lanes);
    if(!linear.empty())merge(linear,lanes);
}

// Every later group sees the original base row. Project the already
// fixed low bits by one dot product per remaining coordinate.
inline void later(const Raw& raw,const Poly& w,word lanes,const Poly& basis,
                  word s,word e,Poly& q,Poly& tail) {
    const word g=word(1)<<e,k=power3(e),len=s/g*k;
    // The previous group already folded all pure Boolean entries.
    // Recompute only tensor addresses with a difference digit.
    State delta;
    for(word i=0;i<k;++i)
        for(word j=i;j;j/=3)
            if(j%3==2){delta.push_back(i);break;}
    q.resize(len*lanes);
    rows(w.size(),lanes,[&](word id,word first,word last){
        auto* quad=q.data()+id*len;
        const bool delayed=e>=3 && last-first>=8 && last-first<=chunk;
        Poly temp(k),other(delayed?k:0);
        std::vector<ProductSum> sums(delayed?len:0);
        for(word i=first;i<last;++i) {
            const word* x=raw(id,i);
            require(x!=nullptr);
            const joint_detail::Matrix weight(w[i]);
            for(word j=0,p0=0;j<s;j+=g,p0+=k) {
                for(word b=0;b<g;++b)
                    temp[b]=project(x+(j+b)*basis.size(),basis);
                if(!tail.empty())std::copy_n(temp.data(),g,tail.data()+i*g);
                if(delayed){
                    // Weight the shorter binary slice before transforming.
                    for(word b=0;b<g;++b)other[b]=weight.fold(zero,temp[b]);
                    extend(other.data(),g);
                    extend(temp.data(),g);
                    for(word b:delta)sums[p0+b].accumulate(temp[b],other[b]);
                }else{
                    extend(temp.data(),g);
                    for(word b:delta)
                        quad[p0+b]=quad[p0+b]+weight.fold(zero,slot_detail::square(temp[b]));
                }
            }
        }
        if(delayed)for(word pos=0;pos<len;pos+=k)
            for(word b:delta)quad[pos+b]=sums[pos+b].finish();
    });
    merge(q,lanes);
}

// Interpolate the lowest ternary digit of every slice. A quadratic
// designated by values q0,q1 and leading term q2 has value
// q0+z*(q1-q0)+z*(z-1)*q2 at z.
inline void contract(Poly& q,Ext z) {
    const joint_detail::Matrix a(z),b(z*(z-one));
    for(word j=0;j<q.size()/3;++j)
        q[j]=a.fold(q[3*j],q[3*j+1])+b.fold(zero,q[3*j+2]);
    q.resize(q.size()/3);
}

inline State addresses(word m,word e) {
    State addr(m);
    for(word step=1,pos=1;step<m;step*=2) {
        for(word j=0;j<step;++j)addr[step+j]=addr[j]+pos;
        pos*=e?3:2;
        if(e)--e;
    }
    return addr;
}

// Pure linear case. Two scans suffice for nonzero B and one for all
// zero coefficients regardless of the number of wire rounds.
inline Poly linear_only(const Raw& raw,const Poly& w,word lanes,Poly b,
                        std::function<Ext(Ext)> begin,const Next& next) {
    const word n=w.size(),s=b.size();
    const bool active=!mixed_detail::empty_weight(b);
    Poly l;
    if(active) {
        l.resize(s*lanes);
        rows(n,lanes,[&](word id,word first,word last){
            auto* p0=l.data()+id*s;
            for(word i=first;i<last;++i){
                const word* row=raw(id,i);
                require(row!=nullptr);
                for(word j=0;j<s;++j)p0[j]=p0[j]+w[i]*row[j];
            }
        });
        merge(l,lanes);
    }
    begin(active?mixed_detail::initial(b,l):zero);
    Poly basis{one};
    for(word width=s;width>1;width/=2) {
        Poly msg(3);
        if(active)mixed_detail::correct(msg,b,l);
        Ext z=next(std::move(msg));
        if(active)fold_pair(b,l,z);
        basis=slot_detail::extend(basis,z);
    }
    Poly result(n);
    rows(n,lanes,[&](word id,word first,word last){
        for(word i=first;i<last;++i) {
            const word* row=raw(id,i);
            require(row!=nullptr);
            result[i]=project(row,basis);
        }
    });
    return result;
}
} // namespace moments_detail

inline Poly prove_moments(word n,const Poly& B,const Poly& D,const Poly& w,
                          word workers,std::function<Ext(Ext)> begin,
                          std::function<Ext(Poly)> next,
                          std::function<const word*(word,word)> raw) {
    namespace md=moments_detail;
    const word s=B.size();
    require(n && n==w.size() && dyadic(s) && D.size()==s && workers && workers<=64);
    require(begin && (s==1 || next) && raw && s<=word(1)<<30 && n<=UINT64_MAX/s);
    const word lanes=slot_detail::jobs(workers,n,s);
    if(s==1) {
        Poly v(n),partial(lanes);
        md::rows(n,lanes,[&](word lane,word first,word last){
            Ext t{};
            for(word i=first;i<last;++i) {
                const word* x=raw(lane,i);
                require(x!=nullptr);
                v[i].c[0]=x[0];
                t=t+w[i]*(B[0]*x[0]+D[0]*mul(x[0],x[0]));
            }
            partial[lane]=t;
        });
        Ext t{};
        for(Ext x:partial)t=t+x;
        begin(t);
        return v;
    }
    if(mixed_detail::empty_weight(D))return md::linear_only(raw,w,lanes,B,begin,next);
    const bool linear=!mixed_detail::empty_weight(B);
    Poly b=B,l(linear?lanes*s:0),basis{one},tail;
    slot_detail::Cubic cubic(D);
    const word m=__builtin_ctzll(s);
    // At most n*2^tail_bits <= 4*(n+s) saved quartic entries.
    const word tail_bits=63-__builtin_clzll(4+4*s/n);
    for(word a=0;a<m;) {
        const word e=md::group_bits(a,m-a,tail_bits),width=s>>a;
        if(a+e==m)tail.resize(n*width);
        Poly q;
        if(!a)md::initial(raw,w,lanes,s,e,l,q,tail);
        else md::later(raw,w,lanes,basis,width,e,q,tail);
        for(word i=0;i<e;++i) {
            const State addr=md::addresses(width>>i,e-i);
            if(a && !i)for(word j=0;j<addr.size();++j)q[addr[j]]=cubic.diag[j];
            for(word j=0;j<cubic.delta.size();++j) {
                const word pos=addr[2*j];
                cubic.diag[2*j]=q[pos];
                cubic.diag[2*j+1]=q[pos+1];
                cubic.delta[j]=q[pos+2];
            }
            if(!a && !i)begin(cubic.initial()+(linear?mixed_detail::initial(b,l):zero));
            const Ext z=cubic.round([&](Poly msg){
                if(linear)mixed_detail::correct(msg,b,l);
                return next(std::move(msg));
            });
            if(linear)fold_pair(b,l,z);
            if(i+1<e)md::contract(q,z);
            if(!tail.empty())fold_dense(tail,z);
            else basis=slot_detail::extend(basis,z);
        }
        a+=e;
    }
    return tail;
}
} // namespace sp17
