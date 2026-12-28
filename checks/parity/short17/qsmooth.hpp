#pragma once
#include "smooth.hpp"

// Use the ordinary public Timeline and the same serialized Job fields.
// The quadratic span has a different statement domain and transcript.
namespace sp17 { namespace direct { namespace smooth {

struct QJob : Job {
    static Size size(const Machine& c,const Plan& plan) {
        Size len=size_of(c,plan);
        word saved=c.steps.size()-1;
        for(const auto& layer:c.steps)saved+=detail::lg(plan.N*layer.input);
        require(len.proof>=32*saved);
        len.proof-=32*saved;
        return len;
    }
    static bool verify_span(const Machine& c,const Plan& a,const State& x,const Result& y){
        return quadratic::verify(c,a,x,y);
    }
    void close(const Machine& c,const Plan& plan,const State& x) {
        // target stores zeta from the terminal scalar seed at the bottom.
        Job::close(c,plan,x,true);
    }

    void slice(const Machine& c,const Plan& plan,const State& x,Pass pass,word pos,word count,Source source={}) {
        const word i=pass.layer,a=pass.first,e=pass.bits;
        if(!i){trajectory(c,plan,x,pos,count,true);return;}
        if(pass.features){gram_slice(c,plan,pos,count,true,i);return;}
        const word N=plan.N,G=c.G,s=c.steps[i-1].input;
        require(starts.size()==G*N && result.endpoints.size()==G*plan.intervals);
        const bool last=a+e==detail::lg(s),top=i==c.steps.size();
        if(!a && !pos) {
            constant=c.steps[i-1].scatter(out,B,D);
            basis={one};linear.assign(s,zero);out.clear();
        }
        const auto weight=weights(top,N,pos,count);
        quadratic::Stage stage(quadratic::Stage::Resume{},N,s);
        stage.reuse=pass.narrow && i==1 && s<=4;
        stage.narrow=pass.narrow && !stage.reuse;
        stage.a=a;
        stage.B=std::move(B);stage.D=std::move(D);
        stage.basis=std::move(basis);stage.linear=std::move(linear);
        if(!pos)stage.diag=std::move(diag);
        else (a?stage.q:stage.gram)=std::move(q);
        // out is reusable from the scatter to the next layer reduction.
        stage.X=std::move(tail);stage.Z=std::move(out);
        stage.prepare(pos,pass.projected);
        require(stage.e==e);
        const word lanes=slot_detail::jobs(plan.workers,count,s);
        std::vector<State> scratch,squares(lanes);
        if(i>source.height+1 && !pass.projected)scratch.assign(lanes,State(2*c.max_width));
        auto raw=[&](word lane,word row)->const word*{
            const word* src=source.height?source.data(c,N,i,pos+row):starts.data()+(pos+row)*G;
            for(word r=source.height;r+1<i;++r) {
                word* dst=scratch[lane].data()+(r&1)*c.max_width;
                evaluate_row(c.steps[r],src,dst,squares[lane]);src=dst;
            }
            return src;
        };
        if(pass.projected){
            require(i==4 && last && e==1 && a && stage.q.size()==3);
            if(!pos)w=projected_tail::compile(c,stage.basis,&stage.D,plan.workers);
            stage.q[2]=stage.q[2]+projected_tail::collect(w,starts.data()+pos*G,G,weight,plan.workers);
            stage.used+=count;
        }else if(pass.fastmoments && count>=16*lanes){
            require(!last && e>=5 && a);
            auto partial=seven_moments::collect(raw,weight,lanes,stage.basis,s>>a,e,&stage.coeff);
            quadratic::qdetail::accumulate(stage.q,partial);
            stage.used+=count;
        }else stage.collect(weight,plan.workers,raw);
        if(pos+count==N){
            detail::Stream io(seed,result.proof);
            if(!a){
                if(top){
                    target=io.scalar(210,stage.initial());
                    shifted=target+constant*esum(rho,N)-epow(rho,N-1)*
                        detail::state_dot(detail::geom(alpha,G),&result.endpoints[result.endpoints.size()-G]);
                }else {
                    target=claimed-constant;
                    require(target==stage.initial());
                }
            }
            if(stage.reuse){
                // X and Z of the unprojected state are functions of starts.
                stage.X=detail::lift(starts);
                stage.Z.resize(starts.size());
                for(word j=0;j<starts.size();++j)stage.Z[j]=stage.D[j%s]*starts[j];
            }
            stage.advance([&](Poly msg){
                target=io.round(211,target,std::move(msg),2);
                // Stage extends the basis itself when no X has been
                // materialized, including the deferred terminal group.
                if(last && !pass.projected)stage.basis=slot_detail::extend(stage.basis,io.challenge);
                return io.challenge;
            });
            require(stage.done()==last);
            if(last){
                if(pass.projected){
                    projected_tail::project_folded(std::move(w),io.challenge,starts,G,plan.workers,stage.X,&stage.Z);
                    w.clear();
                }
                const Ext b=stage.B[0];
                prev=quadratic::row_bits(io,N,top,rho,prev,stage.X,stage.Z,b,target);
                const Ext u=io.scalar(213,stage.X[0]);
                const Ext beta=io.coins.scalar(0);
                claimed=quadratic::descend(stage.basis,stage.D,b,target,u,beta);
                target=beta;
                out=std::move(stage.basis);
                seed=io.coins.state;
                return;
            }
            seed=io.coins.state;
            diag=std::move(stage.diag);
        }else{
            q=std::move(a?stage.q:stage.gram);
            tail=std::move(stage.X);out=std::move(stage.Z);
        }
        B=std::move(stage.B);D=std::move(stage.D);
        basis=std::move(stage.basis);linear=std::move(stage.linear);
    }
};
using QSchedule=Timeline<QJob>;
} } } // namespace sp17::direct::smooth
