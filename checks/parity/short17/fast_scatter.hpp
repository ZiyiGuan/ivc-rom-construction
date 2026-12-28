#pragma once
#include "fast_layer.hpp"

// Public transpose of a Layer's sparse forms. This header only depends on
// the arithmetic, and can be included before the Layer definition.
// Build once from a validated, immutable public layer. Rebuild when the
// public circuit changes. No oracle replies or instance data are cached.
namespace sp17 { namespace direct {
namespace scatter_detail {

struct Sum {
    using Dot=fast_layer_detail::Dot;
    Dot terms[4]{Dot{0},Dot{0},Dot{0},Dot{0}};
    inline void append(const Ext& x,word c){
        for(word i=0;i<4;++i)terms[i].term(x.c[i],c);
    }
    inline Ext finish()const{
        return {{terms[0].result(),terms[1].result(),terms[2].result(),terms[3].result()}};
    }
};

inline Ext single(const Ext& u,word b){
    if(b==1)return u;
    if(b==p-1)return zero-u;
    Ext v{};
    for(word i=0;i<4;++i)v.c[i]=fast_layer_detail::reduce(__uint128_t(u.c[i])*b);
    return v;
}
inline Ext dense(const Ext* u,const word* weights,word n){
    Sum acc{};
    for(word j=0;j<n;++j)acc.append(u[j],weights[j]);
    return acc.finish();
}
} // namespace scatter_detail

class CompiledScatter {
    struct Paired {word index,b,d;};
    struct Single {word index,factor;};
    enum class Mode { Constant,Dense,Pair,Edge };
    Mode mode=Mode::Constant;
    word input=0,output=0;
    State bias,offset,weights;
    std::vector<Paired> pairs;
    std::vector<Single> edges;

    inline void paired(const Ext* u,word i,Ext& b,Ext& d)const{
        const word start=offset[i],end=offset[i+1];
        if(end-start==1){
            const auto& e=pairs[start];
            b=scatter_detail::single(u[e.index],e.b);
            d=scatter_detail::single(u[e.index],e.d);
            return;
        }
        scatter_detail::Sum x{},y{};
        auto take=[&](word k){
            const auto& e=pairs[k];
            const auto& value=u[e.index];
            x.append(value,e.b);y.append(value,e.d);
        };
        if(end-start==4){
            for(word t=0;t<4;++t)take(start+t);
        }else for(word k=start;k<end;++k)take(k);
        b=x.finish();d=y.finish();
    }

    inline Ext unpaired(const Ext* u,word i)const{
        const word start=offset[i],end=offset[i+1];
        if(end==start)return zero;
        if(end-start==1){
            const auto& e=edges[start];
            return scatter_detail::single(u[e.index],e.factor);
        }
        scatter_detail::Sum acc{};
        for(word k=start;k<end;++k)acc.append(u[edges[k].index],edges[k].factor);
        return acc.finish();
    }

    // Count into offset[i], prefix to end positions, then place entries
    // backwards. The resulting offset vector gives the starts and sentinel.
    void prefix(){
        word total=0;
        for(auto& n:offset){total+=n;n=total;}
    }
public:
    CompiledScatter()=default;
    template<class Row>
    explicit CompiledScatter(const Row& row):input(row.input),output(row.output()){
        require(input && output && input<=(word(1)<<30) && output<=(word(1)<<30));
        if(std::any_of(row.bias.begin(),row.bias.end(),[](word v){return v!=0;}))
            bias=row.bias;
        if(row.edges.empty())return;
        if(row.packed.size()==input*output){
            // Every input supplies both terms to every output. Skip the
            // output index and keep one contiguous array per dot product.
            mode=Mode::Dense;
            weights.resize(2*input*output);
            for(word j=0;j<output;++j)for(word k=row.pair_offset[j];k<row.pair_offset[j+1];++k){
                const auto& e=row.packed[k];
                weights[2*e.slot*output+j]=e.b;
                weights[(2*e.slot+1)*output+j]=e.d;
            }
        }else if(!row.packed.empty()){
            mode=Mode::Pair;
            offset.resize(input+1);
            for(const auto& e:row.packed)++offset[e.slot];
            prefix();
            pairs.resize(row.packed.size());
            for(word j=output;j-->0;)for(word k=row.pair_offset[j];k<row.pair_offset[j+1];++k){
                const auto& e=row.packed[k];
                pairs[--offset[e.slot]]={j,e.b,e.d};
            }
        }else{
            mode=Mode::Edge;
            offset.resize(2*input+1);
            for(const auto& e:row.edges)++offset[e.index];
            prefix();
            edges.resize(row.edges.size());
            for(word j=output;j-->0;)for(word k=row.offset[j];k<row.offset[j+1];++k){
                const auto& e=row.edges[k];
                edges[--offset[e.index]]={j,e.factor};
            }
        }
    }

    // One linear or square coefficient per (input,output) in Affine's
    // canonical term map. Each limb hence sums at most 2^30 products,
    // below the carry limit of fast_layer_detail::Dot.
    Ext apply(const Poly& u,Poly& B,Poly& D)const{
        require(input && u.size()==output);
        B.resize(input);D.resize(input);
        switch(mode){
            case Mode::Constant:
                std::fill(B.begin(),B.end(),zero);std::fill(D.begin(),D.end(),zero);
                break;
            case Mode::Dense:
                for(word i=0;i<input;++i){
                    B[i]=scatter_detail::dense(u.data(),weights.data()+2*i*output,output);
                    D[i]=scatter_detail::dense(u.data(),weights.data()+(2*i+1)*output,output);
                }
                break;
            case Mode::Pair:
                for(word i=0;i<input;++i)paired(u.data(),i,B[i],D[i]);
                break;
            case Mode::Edge:
                for(word i=0;i<input;++i){
                    B[i]=unpaired(u.data(),2*i);D[i]=unpaired(u.data(),2*i+1);
                }
                break;
        }
        return bias.empty()?zero:scatter_detail::dense(u.data(),bias.data(),output);
    }
    word storage()const{
        return sizeof(*this)+(bias.capacity()+offset.capacity()+weights.capacity())*sizeof(word)+
            pairs.capacity()*sizeof(Paired)+edges.capacity()*sizeof(Single);
    }
};
} } // namespace sp17::direct
