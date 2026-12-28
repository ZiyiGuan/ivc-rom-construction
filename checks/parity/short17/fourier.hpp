#pragma once
#include "outer.hpp"

// Adjoints for the first selection. The value at row j is a product
// of weights for its low bits and a free high index. No FFT on n rows.
namespace sp17 { namespace detail {

struct Fragment {
    Poly left,right,high; // left[t] at bit 0, right[t] at bit 1
    word low() const {return word(1)<<left.size();}
    Ext at_zero() const{
        Ext f=high[0];
        for(auto a:left)f=f*a;
        return f;
    }
    Ext mle(const Poly& z) const {
        Ext v=one;
        for(word i=0;i<left.size();++i)v=v*(left[i]+(right[i]-left[i])*z[i]);
        Poly top=high;
        for(word m=top.size(),k=left.size();m>1;m/=2,++k)
            for(word j=0;j<m/2;++j)top[j]=top[2*j]+(top[2*j+1]-top[2*j])*z[k];
        return v*top[0];
    }
    // The low-degree opening assigns an independent factor per folded
    // bit and an arbitrary vector to the remaining bits. Row weights
    // arrive as a concatenation of small radix tables, low digit first.
    Ext digits(const Poly& values,const State& sizes,word end)const{
        require(left.size()==right.size() && end<=values.size());
        word pos=0,used=0;
        Poly kept{one};
        for(word r:sizes){
            require(dyadic(r) && r>1 && r<=end-pos);
            Poly factor{one};
            while(factor.size()<r && used<left.size()){
                word n=factor.size();
                factor.resize(n*2);
                for(word j=0;j<n;++j){
                    factor[n+j]=factor[j]*right[used];
                    factor[j]=factor[j]*left[used];
                }
                ++used;
            }
            const word q=factor.size(),a=kept.size();
            require(r/q<=high.size()/a);
            kept.resize(a*(r/q));
            for(word j=r/q;j-->0;){
                Ext z{};
                for(word u=0;u<q;++u)z=z+values[pos+q*j+u]*factor[u];
                for(word u=0;u<a;++u)kept[j*a+u]=kept[u]*z;
            }
            pos+=r;
        }
        require(pos==end && used==left.size() && kept.size()==high.size());
        return outer_detail::dot(high,kept);
    }
    Ext at_power(Ext rho)const{
        Ext scale=one;
        for(word i=0;i<left.size();++i){
            scale=scale*(left[i]+rho*right[i]);
            rho=rho*rho;
        }
        return scale*outer_detail::eval(high,rho);
    }
    // Sum_{j>=1} F_j rho^(j-1). No division by a challenge.
    Ext shifted(Ext rho)const{
        Ext v=one,s{},power=rho,prev=one;
        for(word i=0;i<left.size();++i){
            s=s*left[i]+prev*v*right[i];
            v=v*(left[i]+power*right[i]);
            prev=prev*power;
            power=power*power;
        }
        Ext h{};
        for(word i=high.size()-1;i>0;--i)h=h*power+high[i];
        return s*high[0]+prev*v*h;
    }
    // sum_j (F_j + shift*F_{j+1 mod n}) sum_{h<count} (rho*omega^j)^h .
    // The origin may be omitted, before applying the cyclic shift.
    Ext moment(Ext rho,word count,Ext shift,bool omit_zero) const {
        const word n=low()*high.size(),omega=rootof(n),step=inv(omega);
        Poly top=high;
        outer_detail::transform(top,false);
        Ext value{},power_r=one;
        word x=1,y=1;
        for(word h=0;h<count;++h){
            Ext f=top[h%top.size()];
            word root=x;
            for(word k=0;k<left.size();++k){
                f=f*(left[k]+right[k]*root);
                root=mul(root,root);
            }
            if(shift!=zero)f=f*(one+shift*y);
            value=value+power_r*f;
            x=mul(x,omega);y=mul(y,step);power_r=power_r*rho;
        }
        if(omit_zero)
            value=value-at_zero()*(esum(rho,count)+shift*esum(rho*step,count));
        return value;
    }
};

enum class Kind { Full, Sparse, Fourier, Endpoint, Multilinear, Shifted, Geometric, Digits };
struct Term {
    Poly row,col;
    Kind kind=Kind::Full;
    State index{};
    Ext scale=one,rho={},shift={};
    word count=0;
};
} } // namespace sp17::detail

