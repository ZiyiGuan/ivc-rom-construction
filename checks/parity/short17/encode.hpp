#pragma once
#include "outer.hpp"
#include <type_traits>

namespace sp17 {
namespace encode_detail {

// Integrated coset twiddles. At a radix-two stage with halves of m
// coefficients, the input variable is raised to width/(2*m).
inline State twiddles(word width,word expansion) {
    State w(width*expansion);
    if (width==1) return w;
    const word z=rootof(width*expansion), step=rootof(width);
    word shift=1;
    for (word t=0;t<expansion;++t) {
        word* a=&w[t*width];
        word x=shift;
        for (word j=0;j<width/2;++j) {
            a[width/2+j]=x;
            x=mul(x,step);
        }
        for (word m=width/4;m;m/=2)
            for (word j=0;j<m;++j) a[m+j]=mul(a[2*m+j],a[2*m+j]);
        shift=mul(shift,z);
    }
    return w;
}

inline State permutation(word width) {
    State rev(width);
    for (word j=1;j<width;++j)
        rev[j]=(rev[j/2]>>1)+(j&1)*(width/2);
    return rev;
}

inline word plus(word a,word b) { return add(a,b); }
inline word minus(word a,word b) { return sub(a,b); }
inline word times(word a,word b) { return mul(a,b); }
inline Ext plus(Ext a,Ext b) { return a+b; }
inline Ext minus(Ext a,Ext b) { return a-b; }
inline Ext times(Ext a,word b) { return a*b; }

// A four-lane value is either one quartic coefficient or four different
// base polynomials. All twiddles are in the base field in both cases.
template<class T>
inline void transform(T* v,word width,const word* w) {
    word m=1;
    for (;m<=width/4;m*=4) {
        for (word start=0;start<width;start+=4*m) {
            T* a=v+start;
            for (word j=0;j<m;++j) {
                const T x=a[j], y=times(a[m+j],w[m+j]);
                const T z=a[2*m+j], t=times(a[3*m+j],w[m+j]);
                const T s=plus(x,y), d=minus(x,y);
                const T u=times(plus(z,t),w[2*m+j]);
                const T q=times(minus(z,t),w[3*m+j]);
                a[j]=plus(s,u);
                a[m+j]=plus(d,q);
                a[2*m+j]=minus(s,u);
                a[3*m+j]=minus(d,q);
            }
        }
    }
    if (m<width) {
        for (word j=0;j<m;++j) {
            const T x=v[j],y=times(v[j+m],w[j+m]);
            v[j]=plus(x,y);
            v[j+m]=minus(x,y);
        }
    }
}

// A worker owns complete (block group, coset) pairs and the corresponding
// disjoint ranges of bytes. The leaf buffers have their final sizes before
// any worker starts, and their metadata is read-only during the transforms.
template<bool Extension,bool Pack,class Leaves>
inline void range(const Poly& input,word width,word B,const State& w,const State& rev,
                  Leaves& leaves,word begin,word end) {
    using Cell=std::conditional_t<Extension||Pack,Ext,word>;
    constexpr word lanes=Pack?4:1;
    std::vector<Cell> prepared(width),work(width);
    for (word first=begin;first<end;) {
        const word group=first/B;
        const Ext* block=input.data()+group*lanes*width;
        for (word j=0;j<width;++j) {
            const word k=rev[j];
            if constexpr (Extension) prepared[j]=block[k];
            else if constexpr (Pack)
                prepared[j]=Ext{{block[k].c[0],block[k+width].c[0],
                                 block[k+2*width].c[0],block[k+3*width].c[0]}};
            else prepared[j]=block[k].c[0];
        }
        const word stop=std::min(end,(group+1)*B);
        for (;first<stop;++first) {
            const word t=(first+group)%B;
            std::copy(prepared.begin(),prepared.end(),work.begin());
            transform(work.data(),width,&w[t*width]);
            if constexpr (std::is_same_v<Leaves,FlatLeaves>)
                leaves.write(group,t,work);
            else for (word k=0;k<width;++k)
                std::memcpy(leaves[t+B*k].data()+group*sizeof(Cell),&work[k],sizeof(Cell));
        }
    }
}

template<bool Flat>
inline auto encode(const Poly& data,bool extension,word width,word B,word workers) {
    require(dyadic(width) && dyadic(B) && width<=(word(1)<<32)/B && workers);
    require(!data.empty() && data.size()%width==0);
    const word count=data.size()/width, bytes=extension?sizeof(Ext):sizeof(word);
    require(count<=(UINT32_MAX-56)/bytes);
    for (const auto& x : data) {
        require(x.c[0]<p);
        if (extension) require(x.c[1]<p && x.c[2]<p && x.c[3]<p);
        else require(!(x.c[1]|x.c[2]|x.c[3]));
    }
    const bool pack=!extension && count%4==0;
    const word jobs=(pack?count/4:count)*B;
    workers=std::min(workers,jobs);
    auto leaves=[&]() {
        if constexpr (Flat) return FlatLeaves(width,B,pack?count/4:count,pack?32:bytes);
        else {
            std::vector<Bytes> out(width*B);
            for (auto& leaf : out) leaf.resize(count*bytes);
            return out;
        }
    }();
    const State w=encode_detail::twiddles(width,B);
    const State rev=encode_detail::permutation(width);
    auto run=[&](word worker) {
        const word per=jobs/workers, extra=jobs%workers;
        const word start=worker*per+std::min(worker,extra);
        const word stop=start+per+(worker<extra);
        if (extension)
            encode_detail::range<true,false>(data,width,B,w,rev,leaves,start,stop);
        else if (pack)
            encode_detail::range<false,true>(data,width,B,w,rev,leaves,start,stop);
        else
            encode_detail::range<false,false>(data,width,B,w,rev,leaves,start,stop);
    };
    outer_detail::distribute(workers,run);
    return leaves;
}
} // namespace encode_detail

// Coefficients are contiguous in blocks of width. Leaf j contains the
// evaluations of all blocks at rootof(width*B)^j, in block order.
inline std::vector<Bytes> encode_table(const Poly& data,bool extension,word width,word B,
                                       word workers=1) {
    return encode_detail::encode<false>(data,extension,width,B,workers);
}
inline FlatLeaves encode_flat(const Poly& data,bool extension,word width,word B,word workers=1) {
    return encode_detail::encode<true>(data,extension,width,B,workers);
}
} // namespace sp17
