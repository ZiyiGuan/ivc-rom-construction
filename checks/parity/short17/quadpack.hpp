#pragma once
#include "auth.hpp"

// Recover up to four base-field origins when opening an unswitched
// base table. All authentication operates on the original words.
namespace sp17 { namespace qp {
inline constexpr Ext T{{0,1,0,0}};
inline bool outside(Ext z){return z.c[1] || z.c[2] || z.c[3];}

// Determinant of columns (1,z,w,zw), expanded on the first column.
inline bool independent(Ext z,Ext w){
    const Ext v=z*w;
    word det=0;
    for(word i=0;i<3;++i){
        const word j=1+(i+1)%3,k=1+(i+2)%3;
        det=add(det,mul(z.c[1+i],sub(mul(w.c[j],v.c[k]),mul(w.c[k],v.c[j]))));
    }
    return det!=0;
}
inline Ext choose(const Poly& z,word a,word r,word e,word d){
    require(z.size()<=1 && r && r<p && a<p && e<p && d<p);
    if(z.empty())return {{a,r,e,d}};
    Ext beta=z[0];beta.c[0]=0;
    require(beta.c[1]!=0);
    const Ext square=beta*beta;
    // beta^4=A+B beta+C beta^2 since beta has trace zero.
    const word C=add(square.c[0],square.c[0]);
    const word b=d?add(mul(d,sub(mul(e,e),C)),r):e;
    const word c=d?mul(d,e):r;
    const Ext w=one*a+beta*b+square*c+(square*beta)*d;
    require(independent(z[0],w));
    return w;
}
inline Ext challenge(const Coins& coins,const Poly& z){
    const auto lo=auth_detail::expand(coins.state,auth_detail::field,0,0);
    const auto hi=auth_detail::expand(coins.state,auth_detail::field,0,1);
    __uint128_t draws[4];
    std::memcpy(draws,lo.data(),32);std::memcpy(draws+2,hi.data(),32);
    return choose(z,draws[0]%p,1+draws[1]%(p-1),draws[2]%p,draws[3]%p);
}
inline word chunk(word H){return std::min(word(4),H);}
struct Solver {
    word width;
    word matrix[4][8]{};
    explicit Solver(const Poly& mix):width(chunk(mix.size())){
        require(dyadic(mix.size()));
        for(word i=0;i<4;++i){
            matrix[i][i+4]=1;
            for(word j=0;j<mix.size();++j)matrix[i][j%width]=add(matrix[i][j%width],mix[j].c[i]);
        }
        for(word c=0;c<width;++c){
            word r=c;
            while(r<4 && !matrix[r][c])++r;
            require(r<4);
            if(r!=c)std::swap(matrix[c],matrix[r]);
            const word scale=inv(matrix[c][c]);
            for(word j=0;j<8;++j)matrix[c][j]=mul(matrix[c][j],scale);
            for(word i=0;i<4;++i)if(i!=c){
                const word x=matrix[i][c];
                for(word j=0;j<8;++j)matrix[i][j]=sub(matrix[i][j],mul(x,matrix[c][j]));
            }
        }
    }
    void restore(Bytes& leaf,const Poly& mix,Ext expected)const{
        require(leaf.size()==8*mix.size() && chunk(mix.size())==width);
        Reader r{leaf};
        for(word j=0;j<width;++j)require(!r.scalar());
        for(word j=width;j<mix.size();++j)expected=expected-mix[j]*r.scalar();
        Ext origin{};
        for(word i=0;i<4;++i){
            for(word k=0;k<4;++k)origin.c[i]=add(origin.c[i],mul(matrix[i][4+k],expected.c[k]));
            if(i>=width)require(!origin.c[i]);
        }
        auth_detail::translate(leaf,origin,8*width);
    }
};
} }
