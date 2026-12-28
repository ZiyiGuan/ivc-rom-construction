#pragma once
#include "block.hpp"
#include <functional>
#include <memory>

// Prover for sum_{row,column} w[row] D[column] raw[row,column]^2.
// Column bits are eliminated from low to high, exactly as in slot_cubic.
namespace sp17 {
namespace slot_detail {

using BaseSum=cubic_detail::Sum<true>;
using Sum=cubic_detail::Sum<false>;

inline word jobs(word workers,word rows,word columns) {
    return std::min({workers,rows,std::max(word(1),rows*columns/4096)});
}

// Workers own whole rows during in-place folds. Only the read-only
// first pass can split by column. Flush within 2^20 rows.
template<word Count,bool Base,class Visit>
inline std::vector<std::array<Ext,Count>> aggregate(word columns,const Poly& weights,
                                                    word workers,Visit visit) {
    constexpr word panel=Count==27?8:Base?16:64,chunk=word(1)<<20;
    using Record=std::array<Ext,Count>;
    using Tile=std::array<cubic_detail::Sum<Base>,Count>;
    const word rows=weights.size(),lanes=jobs(workers,rows,columns);
    // The first 27 moments only read the raw rows. With wide tables,
    // assign whole panels to workers instead of keeping 27 accumulators
    // per group per worker. Later in-place folds must stay row-partitioned.
    if constexpr (Count==27 && Base) {
        if(columns>=512 && columns%panel==0 && rows<=1024 && lanes>1) {
            std::vector<Record> output(columns);
            block_detail::parallel(lanes,[&](word lane) {
                const word panels=columns/panel;
                const word begin=panels*lane/lanes,end=panels*(lane+1)/lanes;
                for(word t=begin;t<end;++t) {
                    Tile sums[panel]{};
                    for(word i=0;i<rows;++i) {
                        const Ext weight=weights[i];
                        for(word j=0;j<panel;++j)
                            visit(i,t*panel+j,weight,sums[j].data());
                    }
                    for(word j=0;j<panel;++j)for(word k=0;k<Count;++k)
                        output[t*panel+j][k]=sums[j][k].finish();
                }
            });
            return output;
        }
    }
    std::vector<Record> partial(columns*lanes);
    block_detail::parallel(lanes,[&](word lane) {
        const word begin=rows*lane/lanes,end=rows*(lane+1)/lanes;
        for(word top=begin;top<end;top+=chunk) {
            const word stop=std::min(end,top+chunk);
            for(word first=0;first<columns;first+=panel) {
                const word count=std::min(columns-first,panel);
                Tile sums[panel]{};
                for(word i=top;i<stop;++i) {
                    const Ext weight=weights[i];
                    for(word j=0;j<count;++j)
                        visit(i,first+j,weight,sums[j].data());
                }
                for(word j=0;j<count;++j) {
                    auto& out=partial[lane*columns+first+j];
                    for(word k=0;k<Count;++k)out[k]=out[k]+sums[j][k].finish();
                }
            }
        }
    });
    for(word lane=1;lane<lanes;++lane)for(word j=0;j<columns;++j)
        for(word k=0;k<Count;++k)partial[j][k]=partial[j][k]+partial[lane*columns+j][k];
    partial.resize(columns);
    return partial;
}

// In F_p[T]/(T^4-7), reduce each output after summing the products.
inline Ext square(Ext v) {
    using cubic_detail::Wide;
    const word a=v.c[0],b=v.c[1],c=v.c[2],d=v.c[3];
    const word a2=add(a,a),d7=mul(d,7),d14=add(d7,d7);
    Wide r{},s{},t{},u{};
    r.accumulate(a,a);r.accumulate(b,d14);r.accumulate(c,mul(c,7));
    s.accumulate(a2,b);s.accumulate(c,d14);
    t.accumulate(a2,c);t.accumulate(b,b);t.accumulate(d,d7);
    u.accumulate(a,d);u.accumulate(b,c);
    const word x=u.finish();
    return Ext{{r.finish(),s.finish(),t.finish(),add(x,x)}};
}

inline void triple(BaseSum* a,Ext weight,word x,word y) {
    const word d=sub(y,x);
    a[0].add_product(weight,mul(x,x));
    a[1].add_product(weight,mul(y,y));
    a[2].add_product(weight,mul(d,d));
}

inline void nine(BaseSum* t,Ext weight,word a,word b,word c,word d) {
    triple(t,weight,a,b);
    triple(t+3,weight,c,d);
    triple(t+6,weight,sub(c,a),sub(d,b));
}

// Sum of squares after the fold can be recovered from the three
// moments, so each later raw scan needs only squared differences.
inline Ext folded(Ext X,Ext Y,Ext Z,Ext z,Ext zz) {
    return X+z*(Y-X)+zz*Z;
}

struct Cubic {
    Poly D,diag,delta;
    explicit Cubic(const Poly& weights):D(weights),diag(D.size()),delta(D.size()/2) {}
    // Each wide limb handles at most 8*2^20 base products per chunk.
    // The quadratic coefficient has two quartic products per pair.
    Ext initial() const {
        Ext m{};
        constexpr word chunk=word(1)<<20;
        for(word start=0;start<D.size();start+=chunk) {
            Sum acc{};
            const word end=std::min(start+chunk,word(D.size()));
            for(word j=start;j<end;++j)acc.add_product(D[j],diag[j]);
            m=m+acc.finish();
        }
        return m;
    }
    Ext round(const std::function<Ext(Poly)>& next) {
        Poly message(3);
        constexpr word chunk=word(1)<<20;
        for(word start=0;start<delta.size();start+=chunk) {
            Sum c0{},c2{},c3{};
            const word end=std::min(start+chunk,word(delta.size()));
            for(word j=start;j<end;++j) {
                const Ext x=diag[2*j],y=diag[2*j+1],d=delta[j];
                const Ext a=D[2*j],b=D[2*j+1]-a;
                c0.add_product(a,x);
                c2.add_product(a,d);
                c2.add_product(b,y-x-d);
                c3.add_product(b,d);
            }
            message[0]=message[0]+c0.finish();
            message[1]=message[1]+c2.finish();
            message[2]=message[2]+c3.finish();
        }
        const Ext z=next(std::move(message)),zz=z*(z-one);
        const joint_detail::Matrix m(z),mm(zz);
        for(word j=0;j<delta.size();++j) {
            diag[j]=m.fold(diag[2*j],diag[2*j+1])+mm.fold(zero,delta[j]);
            D[j]=m.fold(D[2*j],D[2*j+1]);
        }
        D.resize(delta.size());
        diag.resize(delta.size());
        delta.resize(delta.size()/2);
        return z;
    }
    template<class Visit>
    Ext difference(const Poly& w,word workers,const std::function<Ext(Poly)>& next,Visit visit) {
        const auto values=aggregate<1,false>(delta.size(),w,workers,visit);
        for(word j=0;j<delta.size();++j)delta[j]=values[j][0];
        return round(next);
    }
};

inline Poly extend(const Poly& a,Ext z) {
    Poly b(2*a.size());
    for(word i=0;i<a.size();++i) {
        b[i+a.size()]=a[i]*z;
        b[i]=a[i]-b[i+a.size()];
    }
    return b;
}

template<word R>
inline Ext project(const word* row,const Poly& basis) {
    BaseSum a{};
    for(word j=0;j<R;++j)a.add_product(basis[j],row[j]);
    return a.finish();
}

template<word R>
inline Poly output(const State& raw,const Poly& basis,word workers) {
    const word n=raw.size()/R,lanes=jobs(workers,n,R);
    Poly result(n);
    block_detail::parallel(lanes,[&](word lane) {
        for(word i=n*lane/lanes;i<n*(lane+1)/lanes;++i)
            result[i]=project<R>(raw.data()+i*R,basis);
    });
    return result;
}

} // namespace slot_detail

// Both callbacks run only on the caller's thread. begin receives the
// initial scalar once. next receives {constant, quadratic, cubic} once
// per slot bit and returns its challenge.
inline Poly prove_slot(const State& raw,const Poly& D,const Poly& w,word workers,
                       std::function<Ext(Ext)> begin,std::function<Ext(Poly)> next) {
    namespace sd=slot_detail;
    const word n=w.size(),s=D.size();
    require(dyadic(s) && n && raw.size()%s==0 && raw.size()/s==n);
    require(workers && workers<=64 && bool(begin) && (s==1 || bool(next)));
    sd::Cubic cubic(D);
    if(s==1) {
        const auto m=sd::aggregate<1,true>(1,w,workers,[&](word i,word,Ext a,sd::BaseSum* t) {
            t->add_product(a,mul(raw[i],raw[i]));
        });
        begin(D[0]*m[0][0]);
        Poly result(n);
        for(word i=0;i<n;++i)result[i].c[0]=raw[i];
        return result;
    }
    if(s==2) {
        const auto m=sd::aggregate<3,true>(1,w,workers,[&](word i,word,Ext a,sd::BaseSum* t) {
            sd::triple(t,a,raw[2*i],raw[2*i+1]);
        });
        cubic.diag[0]=m[0][0];cubic.diag[1]=m[0][1];cubic.delta[0]=m[0][2];
        begin(cubic.initial());
        const Ext z=cubic.round(next);
        return sd::output<2>(raw,Poly{one-z,z},workers);
    }

    // The first three bits need the 3^3 weighted squares of all tensor
    // products of (left, right, right-left) on a block of eight. These
    // statistics are computed before any challenge, then collapsed only
    // when the corresponding challenge arrives. At s=4 use the first nine.
    Ext z1{},z2{},z3{};
    {
        auto visit=[&](word i,word j,Ext a,sd::BaseSum* t) {
            const auto* f=raw.data()+i*s+8*j;
            sd::nine(t,a,f[0],f[1],f[2],f[3]);
            if(s>=8){
                sd::nine(t+9,a,f[4],f[5],f[6],f[7]);
                sd::nine(t+18,a,sub(f[4],f[0]),sub(f[5],f[1]),sub(f[6],f[2]),sub(f[7],f[3]));
            }
        };
        const auto m=sd::aggregate<27,true>(s<8 ? 1 : s/8,w,workers,visit);
        for(word j=0;j<s/4;++j)for(word k=0;k<2;++k) {
            const auto* t=m[j/2].data()+9*(j%2)+3*k;
            cubic.diag[4*j+2*k]=t[0];
            cubic.diag[4*j+2*k+1]=t[1];
            cubic.delta[2*j+k]=t[2];
        }
        begin(cubic.initial());
        z1=cubic.round(next);
        const Ext zz=z1*(z1-one);
        auto collapse=[&](const Ext* t){return sd::folded(t[0],t[1],t[2],z1,zz);};
        for(word j=0;j<s/4;++j)
            cubic.delta[j]=collapse(m[j/2].data()+9*(j%2)+6);
        z2=cubic.round(next);
        if(s>=8) {
            const Ext tt=z2*(z2-one);
            for(word j=0;j<s/8;++j) {
                const auto* t=m[j].data()+18;
                cubic.delta[j]=sd::folded(collapse(t),collapse(t+3),collapse(t+6),z2,tt);
            }
            z3=cubic.round(next);
        }
    }
    const Poly basis4=sd::extend(Poly{one-z1,z1},z2);
    if(s==4)return sd::output<4>(raw,basis4,workers);
    const Poly basis8=sd::extend(basis4,z3);
    if(s==8)return sd::output<8>(raw,basis8,workers);

    // First dense array occurs after the third challenge. Its row
    // stride remains fixed while each active row shrinks in place.
    const word stride=s/8;
    std::unique_ptr<Ext[]> v(new Ext[n*stride]);
    Ext z=cubic.difference(w,workers,next,[&](word i,word j,Ext weight,sd::Sum* t) {
        const auto* f=raw.data()+i*s+16*j;
        Ext* out=v.get()+i*stride+2*j;
        const Ext x=sd::project<8>(f,basis8),y=sd::project<8>(f+8,basis8);
        out[0]=x;out[1]=y;
        t->add_product(weight,sd::square(y-x));
    });
    while(cubic.D.size()>1) {
        const joint_detail::Matrix mat(z);
        z=cubic.difference(w,workers,next,[&](word i,word j,Ext weight,sd::Sum* t) {
            Ext* row=v.get()+i*stride;
            const Ext x=mat.fold(row[4*j],row[4*j+1]),y=mat.fold(row[4*j+2],row[4*j+3]);
            row[2*j]=x;row[2*j+1]=y;
            t->add_product(weight,sd::square(y-x));
        });
    }
    Poly result(n);
    const joint_detail::Matrix mat(z);
    const word lanes=sd::jobs(workers,n,2);
    block_detail::parallel(lanes,[&](word lane) {
        for(word i=n*lane/lanes;i<n*(lane+1)/lanes;++i)
            result[i]=mat.fold(v[i*stride],v[i*stride+1]);
    });
    return result;
}

} // namespace sp17
