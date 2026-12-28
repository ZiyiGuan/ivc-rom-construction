#pragma once
// Included by base.hpp after word, field arithmetic, and vector definitions.
// A wire is an affine form in previous wires and their squares.
// Form j<G is an output, other forms define slots j in topological order.
struct Affine {
    word constant=0;
    std::map<word,word> terms;  // 2*j for x_j, 2*j+1 for x_j^2
    static Affine slot(word j,bool squared=false){
        Affine out;
        out.terms[2*j+unsigned(squared)]=1;
        return out;
    }
    void accumulate(const Affine& a,word factor=1){
        constant=add(constant,mul(factor,a.constant));
        for(auto [index,c]:a.terms){
            word v=add(terms[index],mul(factor,c));
            if(v)terms[index]=v;else terms.erase(index);
        }
    }
    word eval(const word* row)const{
        word v=constant;
        for(auto [index,c]:terms){
            word x=row[index/2];
            v=add(v,mul(c,(index&1)?mul(x,x):x));
        }
        return v;
    }
};
struct Circuit {
    using Emit = void(*)(word*,word*); // in-out state and trace buffer
    using Run = State(*)(State,word);
    const word G,W;
    const std::vector<Affine> forms;
    const Emit fast_trace;
    const Run fast_run;
private:
    State encoding;
public:
    const State& descriptor()const{return encoding;}
    Circuit(word inputs,std::vector<Affine> f,Emit emit=nullptr,Run run=nullptr):
        G(inputs),W(f.size()),forms(std::move(f)),fast_trace(emit),fast_run(run){
        require(0<G && G<=W && W<=word(1)<<30 && !(W&(W-1)));
        encoding={G,W};
        for(word j=0;j<W;j++){
            const auto& form=forms[j];
            require(form.constant<p);
            encoding.push_back(form.constant);
            encoding.push_back(form.terms.size());
            for(auto [k,c]:form.terms){
                require(k/2 < (j<G?W:j) && c && c<p);
                encoding.push_back(k);
                encoding.push_back(c);
            }
        }
    }
    void reference(word* state,word* trace)const{
        std::copy_n(state,G,trace);
        for(word j=G;j<W;j++)trace[j]=forms[j].eval(trace);
        for(word j=0;j<G;j++)state[j]=forms[j].eval(trace);
    }
    void advance(word* state,word* trace)const{
        if(fast_trace)fast_trace(state,trace);
        else reference(state,trace);
    }
    State run(State x,word n)const{
        require(x.size()==G);
        if(fast_run)return fast_run(std::move(x),n);
        State scratch(W);
        for(word i=0;i<n;i++)advance(x.data(),scratch.data());
        return x;
    }
};

// Public builder. A product needs only one new slot for x+y if x and y
// are already slots. Its affine output can be used by later gates.
struct CircuitBuilder {
    word G;
    std::vector<Affine> rows;
    explicit CircuitBuilder(word g):G(g),rows(g){}
    word wire(Affine a){rows.push_back(std::move(a));return rows.size()-1;}
    Affine product(word x,word y){
        require(x<rows.size() && y<rows.size());
        if(x==y)return Affine::slot(x,true);
        Affine z=Affine::slot(x);
        z.accumulate(Affine::slot(y));
        word s=wire(std::move(z));
        Affine out;
        out.accumulate(Affine::slot(s,true),(p+1)/2);
        out.accumulate(Affine::slot(x,true),(p-1)/2);
        out.accumulate(Affine::slot(y,true),(p-1)/2);
        return out;
    }
    void outputs(const std::vector<Affine>& v){
        require(v.size()==G);
        std::copy(v.begin(),v.end(),rows.begin());
        while(rows.size()&(rows.size()-1))rows.emplace_back();
    }
};
