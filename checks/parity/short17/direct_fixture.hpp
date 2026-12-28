#pragma once
#include "direct.hpp"

namespace sp17 { namespace direct {

// A family of sparse layered circuits for matched measurements.
// Every coordinate of the wide layer feeds the final reduction. Each
// source contributes both its linear term and its square.
struct Fixture {
    struct Cell {word source,b,d;};
    struct Array {
        State offsets,bias;
        std::vector<Cell> cells;
        void run(const word* a,word* b)const{
            for(word j=0;j<bias.size();++j){
                word y=bias[j];
                for(word k=offsets[j];k<offsets[j+1];++k){
                    auto c=cells[k];
                    word v=a[c.source];
                    y=add(y,mul(v,add(c.b,mul(v,c.d))));
                }
                b[j]=y;
            }
        }
    };
    word G,W;
    std::vector<Array> form;
    State widths;
    Fixture(word g,word w,word hidden,word fanin):G(g),W(w){
        require(dyadic(W) && W>=G && dyadic(G) && hidden && hidden<=64 && fanin && fanin<=W);
        widths.push_back(g);
        word key=0x55572;
        auto next=[&](){
            key^=key<<13;key^=key>>7;key^=key<<17;
            return key%(p-1)+1;
        };
        for(word r=0;r<=hidden;++r){
            Array f;
            word m=r?W:G,n=r==hidden?G:W;
            word count=r==hidden?W/G:std::min(m,fanin);
            for(word j=0;j<n;++j){
                f.offsets.push_back(f.cells.size());
                f.bias.push_back(next());
                for(word h=0;h<count;++h){
                    word k=r==hidden?j+h*G:((j*3+h*(2*r+1)+r)&(m-1));
                    f.cells.push_back({k,next(),next()});
                }
            }
            f.offsets.push_back(f.cells.size());
            widths.push_back(n);
            form.push_back(std::move(f));
        }
    }
    Machine compile()const{
        std::vector<Layer> layers;
        for(word i=0;i<form.size();++i){
            const auto& f=form[i];
            std::vector<Affine> a(f.bias.size());
            for(word j=0;j<a.size();++j){
                a[j].constant=f.bias[j];
                for(word k=f.offsets[j];k<f.offsets[j+1];++k){
                    const auto& e=f.cells[k];
                    a[j].accumulate(Affine::slot(e.source),e.b);
                    a[j].accumulate(Affine::slot(e.source,true),e.d);
                }
            }
            layers.emplace_back(widths[i],a);
        }
        return Machine(std::move(layers));
    }
    State run(const State& x,word N)const{
        State a(W),b(W);
        std::copy(x.begin(),x.end(),a.begin());
#ifdef SP17_FAST_LAYER
        State squares;
        for(word j=0;j<N;++j)for(word i=0;i<form.size();++i){
            fast_array(form[i],widths[i],a.data(),b.data(),squares);a.swap(b);
        }
#else
        for(word j=0;j<N;++j)for(const auto& f:form){
            f.run(a.data(),b.data());a.swap(b);
        }
#endif
        a.resize(G);
        return a;
    }
};

} } // namespace sp17::direct
