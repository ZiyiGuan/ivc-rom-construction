#pragma once
#include "auth.hpp"
#include "joint.hpp"
#include <exception>

#include <functional>
#include <memory>

namespace sp17 {

struct Layer { word expansion, radix, u; };
using Layers = std::vector<Layer>;

namespace outer_detail {

// The caller binds the instance and complete plan before entering this protocol.
// Each switch has four distinct challenges, plus a separate terminal seed.
inline word tag(word i, word phase) { return 1000 + 5*i + phase; }
inline word tree_id(word i) { return 1000 + i; }

inline void check_plan(word length, word expansion, word draws, const Layers& layers) {
    constexpr word max_order = word(1) << 32;
    constexpr word max_fields = (UINT32_MAX-64)/sizeof(Ext);
    require(dyadic(length) && length >= 2 && dyadic(expansion) && expansion >= 4);
    require(length <= max_order/expansion && draws && draws <= length*expansion);
    for (const auto& layer : layers) {
        require(dyadic(layer.expansion) && layer.expansion >= 4);
        require(length <= max_order/layer.expansion);
        require(dyadic(layer.radix) && layer.radix >= 2 && layer.radix <= length/2);
        require(draws <= max_fields && 2*layer.radix-2 <= max_fields);
        length /= layer.radix;
        draws = layer.u;
        require(layer.u && layer.u <= length*layer.expansion);
    }
    require(length <= max_fields);
}

inline Bytes fields(const Poly& values) {
    Bytes s;
    s.reserve(values.size()*sizeof(Ext));
    for (Ext v : values) append(s,v);
    return s;
}

inline Poly read_fields(Reader& in, word count) {
    require(count <= in.left()/sizeof(Ext));
    Poly v(count);
    for (auto& x : v) x = in.ext();
    return v;
}

// The block and joint sumchecks use the same delayed reduction. A chunk
// has at most 4*2^20 products in each wide limb.
inline Ext inner(const Ext* a,const Ext* b,word length) {
    constexpr word chunk=word(1)<<20;
    Ext value{};
    for(word j=0;j<length;j+=chunk) {
        cubic_detail::Sum<false> sum{};
        const word stop=std::min(j+chunk,length);
        for(word i=j;i<stop;++i)sum.add_product(a[i],b[i]);
        value=value+sum.finish();
    }
    return value;
}
inline Ext dot(const Poly& w, const Poly& f) {
    require(w.size()==f.size());
    return inner(w.data(),f.data(),f.size());
}

using Matrix=joint_detail::Matrix;
inline Ext muladd(const Matrix& matrix,Ext x,Ext y) {
    Ext result{};
    for(int i=0;i<4;++i) {
        cubic_detail::Wide sum{y.c[i],0,0};
        for(int j=0;j<4;++j)sum.accumulate(x.c[j],matrix.rows[i][j]);
        result.c[i]=sum.finish();
    }
    return result;
}

inline bool base_point(Ext x) {return !(x.c[1]|x.c[2]|x.c[3]);}

template<typename X>
inline Ext eval(const Poly& f, X x) {
    Ext y{};
    if constexpr(std::is_same_v<X,Ext>) {
        if(base_point(x))return eval(f,x.c[0]);
        const Matrix factor(x);
        for(auto it=f.rbegin();it!=f.rend();++it)y=muladd(factor,y,*it);
    } else {
        for(auto it=f.rbegin();it!=f.rend();++it)y=y*x+*it;
    }
    return y;
}

// For multiple transforms at a common order reuse the powers and
// bit-reversal permutation. At stage m set twiddle[m+j]=omega_(2m)^j.
struct Transform {
    State rev,twiddle;
    explicit Transform(word n) : rev(n),twiddle(n) {
        require(dyadic(n) && n<=word(1)<<32);
        if(n==1)return;
        const word root=rootof(n);
        for(word i=1;i<n;++i)rev[i]=(rev[i>>1]>>1)+(i&1)*(n/2);
        twiddle[n/2]=1;
        for(word j=1;j<n/2;++j)twiddle[n/2+j]=mul(twiddle[n/2+j-1],root);
        for(word m=n/4;m;m>>=1)
            for(word j=0;j<m;++j)twiddle[m+j]=twiddle[2*m+2*j];
    }
    // Input is bit-reversed, output in exponent order.
    void run(Poly& v,word m=1) const {
        const word n=v.size();
        for(;m<=n/4;m*=4) {
            for(word i=0;i<n;i+=4*m) {
                Ext* a=&v[i];
                for(word j=0;j<m;++j) {
                    const Ext x=a[j],y=a[m+j]*twiddle[m+j];
                    const Ext z=a[2*m+j],w=a[3*m+j]*twiddle[m+j];
                    const Ext s=x+y,d=x-y;
                    const Ext h=(z+w)*twiddle[2*m+j];
                    const Ext k=(z-w)*twiddle[3*m+j];
                    a[j]=s+h;a[m+j]=d+k;
                    a[2*m+j]=s-h;a[3*m+j]=d-k;
                }
            }
        }
        if(m<n) {
            for(word j=0;j<m;++j) {
                const Ext x=v[j],y=v[m+j]*twiddle[m+j];
                v[j]=x+y;v[m+j]=x-y;
            }
        }
    }
    void coset(const Poly& f,word shift,Poly& v) const {
        if(shift==1) {
            for(word j=0;j<f.size();++j)v[rev[j]]=f[j];
        } else {
            word twist=1;
            for(word j=0;j<f.size();++j) {
                v[rev[j]]=f[j]*twist;
                twist=mul(twist,shift);
            }
        }
        run(v);
    }
};

// Natural input and output. Inverse is unnormalized.
inline void transform(Poly& v,bool inverse) {
    Transform plan(v.size());
    for(word j=0;j<v.size();++j)if(j<plan.rev[j])std::swap(v[j],v[plan.rev[j]]);
    plan.run(v);
    if(inverse)std::reverse(v.begin()+1,v.end());
}

template<class Job>
inline void distribute(word workers,Job job) {
    if(workers==1) {job(0);return;}
    std::vector<std::thread> pool;
    std::vector<std::exception_ptr> failures(workers);
    pool.reserve(workers-1);
    auto launch=[&](word t) {
        try {job(t);}
        catch(...) {failures[t]=std::current_exception();}
    };
    try {
        for(word i=1;i<workers;++i)pool.emplace_back(launch,i);
    } catch(...) {
        for(auto& thread:pool)thread.join();
        throw;
    }
    launch(0);
    for(auto& thread:pool)thread.join();
    for(const auto& e:failures)if(e)std::rethrow_exception(e);
}

inline std::unique_ptr<Tree> commit(const Poly& f,const Layer& layer,word i,word workers=1,
                                    bool short_tags=false) {
    const word L=f.size(),B=layer.expansion,n=B*L,r=layer.radix,count=n/r;
    require(workers && workers<=64);
    std::vector<Bytes> leaves(count);
    {
        const Transform plan(L);
        const word omega=rootof(n);
        const word threads=std::min({workers,B,std::max(word(1),n/8192)});
        distribute(threads,[&](word lane) {
            const word start=B*lane/threads,end=B*(lane+1)/threads;
            word shift=power(omega,start);
            Poly v(L);
            for(word t=start;t<end;++t) {
                plan.coset(f,shift,v);
                for(word j=0;j<L/r;++j) {
                    Bytes& leaf=leaves[t+B*j];
                    leaf.resize(r*sizeof(Ext));
                    for(word d=0;d<r;++d)
                        std::memcpy(leaf.data()+d*sizeof(Ext),&v[j+d*(L/r)],sizeof(Ext));
                }
                shift=mul(shift,omega);
            }
        });
    }
    return std::make_unique<Tree>(tree_id(i),layer.u,std::move(leaves),workers,short_tags);
}

// Collapse each complete dyadic fiber by pairing values at y and -y.
// Each stage raises y and the folding point to their squares. Defer
// all divisions by two until the last stage. No challenge inversion.
struct Fiber {
    word count,r,root_inverse,normalize;
    State steps;
    std::vector<Matrix> powers;
    Poly scratch;
    Fiber(word m,word width,Ext beta) : count(m),r(width),
        root_inverse(inv(rootof(m*width))),normalize(inv(width)),scratch(width) {
        require(dyadic(width) && width>=2);
        word step=power(root_inverse,m);
        for(word k=r;k>1;k>>=1) {
            steps.push_back(step);
            powers.emplace_back(beta);
            step=mul(step,step);
            beta=cubic_detail::square(beta);
        }
    }
    Ext value(const Bytes& leaf,word j) {
        require(j<count && leaf.size()==r*sizeof(Ext));
        std::memcpy(scratch.data(),leaf.data(),leaf.size());
        for(const Ext& symbol:scratch)
            for(word digit:symbol.c)require(digit<p);
        word x=power(root_inverse,j);
        for(word level=0,m=r/2;m;++level,m>>=1) {
            const auto& factor=powers[level];
            const word step=steps[level];
            word y=x;
            for(word i=0;i<m;++i) {
                const Ext a=scratch[i],b=scratch[i+m];
                scratch[i]=muladd(factor,(a-b)*y,a+b);
                y=mul(y,step);
            }
            x=mul(x,x);
        }
        return scratch[0]*normalize;
    }
    // Interpolating a constant fiber gives that constant for every beta,
    // including zero and the evaluation nodes. No division by beta.
    void restore(Bytes& leaf,word j,Ext expected){
        Reader r{leaf};
        require(r.ext()==zero);
        const Ext origin=expected-value(leaf,j);
        auth_detail::translate(leaf,origin,sizeof(Ext));
    }
};
inline Ext fold_leaf(const Bytes& leaf,word count,word j,word r,Ext beta) {
    return Fiber(count,r,beta).value(leaf,j);
}

// Every block uses the same r powers. Reverse the array of powers for
// the weight fold. No reverse traversal of each block is needed.
inline void fold_vector(Poly& v,word r,Ext beta,bool reverse) {
    require(r>=2 && v.size()%r==0);
    Poly powers(r);
    const Matrix factor(beta);
    powers[0]=one;
    for(word i=1;i<r;++i)powers[i]=muladd(factor,powers[i-1],zero);
    if(reverse)std::reverse(powers.begin(),powers.end());
    for(word j=0;j<v.size();j+=r)
        v[j/r]=inner(v.data()+j,powers.data(),r);
    v.resize(v.size()/r);
}

inline Poly fold_short(const Poly& f,const Poly& w,word r) {
    Poly result(2*r-1);
    constexpr word chunk=word(1)<<20;
    for(word k=0;k<2*r-1;++k) {
        const word first=k<r?r-1-k:0;
        const word last=k<r?r:2*r-1-k;
        for(word top=0;top<f.size();top+=chunk) {
            cubic_detail::Sum<false> sum{};
            const word end=std::min(word(f.size()),top+chunk);
            for(word base=top;base<end;base+=r)
                for(word i=first;i<last;++i)
                    sum.add_product(w[base+i],f[base+i+k+1-r]);
            result[k]=result[k]+sum.finish();
        }
    }
    return result;
}

// Add products in the transform domain, then take a single inverse.
// The two length-r factors have zero high halves in the 2r transforms.
// Their first butterfly stage duplicates each bit-reversed real input.
inline Poly fold_fft(const Poly& f,const Poly& w,word r) {
    const word order=2*r;
    const Transform plan(order);
    Poly a(order),b(order);
    std::vector<cubic_detail::Sum<false>> sums(order);
    for(word base=0;base<f.size();base+=r) {
        for(word j=0;j<r;++j) {
            const word k=plan.rev[j];
            a[k]=a[k+1]=f[base+j];
            b[k]=b[k+1]=w[base+r-1-j];
        }
        plan.run(a,2);plan.run(b,2);
        for(word k=0;k<order;++k)sums[k].add_product(a[k],b[k]);
    }
    for(word j=0;j<order;++j)a[plan.rev[j]]=sums[j].finish();
    plan.run(a);
    const word scale=inv(order);
    std::reverse(a.begin()+1,a.end());
    require(a.back()==zero);
    a.pop_back();
    for(Ext& y:a)y=y*scale;
    return a;
}

inline Poly fold_polynomial(const Poly& f,const Poly& w,word r) {
    require(f.size()==w.size() && dyadic(r) && r>=2 && f.size()%r==0 &&
            f.size()<=word(1)<<30);
    return r<=8 || (r==16 && f.size()<256) ? fold_short(f,w,r) : fold_fft(f,w,r);
}

struct EvalTerm {Ext point,scale;};

// sum_j beta^(r-1-j) x^j = product_h (beta^(2^h)+x^(2^h)).
// The latter is valid even when beta=x and at zero.
inline void fold_terms(std::vector<EvalTerm>& terms,word r,Ext beta) {
    for(word k=r;k>1;k>>=1) {
        for(auto& term:terms) {
            if(base_point(term.point)) {
                const word x=term.point.c[0];
                Ext sum=beta;
                sum.c[0]=add(sum.c[0],x);
                term.scale=term.scale*sum;
                term.point.c[0]=mul(x,x);
            } else {
                term.scale=term.scale*(beta+term.point);
                term.point=cubic_detail::square(term.point);
            }
        }
        beta=cubic_detail::square(beta);
    }
}

template<typename X>
inline void add_eval(Poly& w,X point,Ext scale) {
    if constexpr(std::is_same_v<X,Ext>) {
        const Matrix mat(point);
        for(auto& e:w) {
            e=e+scale;
            scale=muladd(mat,scale,zero);
        }
    } else {
        for(auto& e:w) {
            e=e+scale;
            scale=scale*point;
        }
    }
}

inline State xs(const State& ids, word count) {
    const word root = rootof(count);
    State result;
    result.reserve(ids.size());
    for (word j : ids) {
        require(j<count);
        result.push_back(power(root,j));
    }
    return result;
}

// A point omega^(t+B*j) is on coset t of the subgroup of size L.
// Evaluate sparse cosets directly. On dense cosets transpose the same
// transform to insert all the geometric rows at once.
struct EvaluationPlan {
    struct Coset { word shift; State draws; };
    word L,B;
    const State& ids;
    State points;
    State sparse;
    std::vector<Coset> dense;

    EvaluationPlan(word length,word expansion,const State& positions)
        : L(length), B(expansion), ids(positions) {
        const word u=ids.size(), height=__builtin_ctzll(L);
        // Stratification puts at most one draw in each residue when B>=u.
        // Even in the dense case the bucket array is no larger than u.
        word capacity=1;
        while (capacity<u) capacity*=2;
        // A full transform has L*height/2 butterflies plus a twist.
        // The decision is arithmetic only and never affects the transcript.
        if (capacity/B>1+height/2) {
            std::vector<State> buckets(B);
            for (word j=0;j<u;++j) buckets[ids[j]%B].push_back(j);
            const word omega=rootof(B*L);
            for (word t=0;t<B;++t) {
                if (buckets[t].size()>1+height/2)
                    dense.push_back({power(omega,t),std::move(buckets[t])});
                else sparse.insert(sparse.end(),buckets[t].begin(),buckets[t].end());
            }
        }
        if (dense.empty()) {
            points=xs(ids,B*L);
            return;
        }
        const word omega=rootof(B*L);
        points.resize(u);
        for (word j : sparse) points[j]=power(omega,ids[j]);
    }

    // In the direct case each lane streams the polynomial over a
    // disjoint interval of points. For the transpose it instead owns
    // a coefficient interval and starts every power at that offset.
    Poly values(const Poly& f,word workers=1) const {
        Poly result(ids.size());
        if(dense.empty()) {
            const word lanes=std::min(workers,std::max(word(1),word(ids.size())*L/32768));
            distribute(lanes,[&](word lane) {
                const word begin=ids.size()*lane/lanes,end=ids.size()*(lane+1)/lanes;
                for(auto it=f.rbegin();it!=f.rend();++it)
                    for(word j=begin;j<end;++j)result[j]=result[j]*points[j]+*it;
            });
            return result;
        }
        const Transform plan(L);
        const word lanes=std::min({workers,word(dense.size()),std::max(word(1),eval_work()/32768)});
        distribute(lanes,[&](word lane) {
            Poly v(L);
            for(word t=lane;t<dense.size();t+=lanes) {
                const auto& group=dense[t];
                plan.coset(f,group.shift,v);
                for(word j:group.draws)result[j]=v[ids[j]/B];
            }
            for(word a=lane;a<sparse.size();a+=lanes) {
                const word j=sparse[a];
                result[j]=eval(f,points[j]);
            }
        });
        return result;
    }

    void insert(Poly& w,const Poly& scales,word workers=1) const {
        if(dense.empty()) {
            const word lanes=std::min({workers,L,std::max(word(1),word(ids.size())*L/32768)});
            distribute(lanes,[&](word lane) {
                const word begin=L*lane/lanes,end=L*(lane+1)/lanes;
                Poly powers(scales);
                if(begin)for(word j=0;j<ids.size();++j)powers[j]=powers[j]*power(points[j],begin);
                for(word i=begin;i<end;++i) {
                    Ext x=w[i];
                    for(word j=0;j<ids.size();++j) {
                        x=x+powers[j];
                        powers[j]=powers[j]*points[j];
                    }
                    w[i]=x;
                }
            });
            return;
        }
        const Transform plan(L);
        const word lanes=std::min({workers,word(dense.size()),std::max(word(1),eval_work()/32768)});
        std::vector<Poly> sums(lanes-1);
        distribute(lanes,[&](word lane) {
            Poly& target=lane?sums[lane-1]:w;
            if(lane)target.resize(L);
            Poly v(L);
            for(word t=lane;t<dense.size();t+=lanes) {
                const auto& group=dense[t];
                std::fill(v.begin(),v.end(),zero);
                // The required transpose uses positive frequencies.
                for(word j:group.draws) {
                    const word k=plan.rev[ids[j]/B];
                    v[k]=v[k]+scales[j];
                }
                plan.run(v);
                word twist=1;
                for(word j=0;j<L;++j) {
                    target[j]=target[j]+v[j]*twist;
                    twist=mul(twist,group.shift);
                }
            }
            for(word a=lane;a<sparse.size();a+=lanes) {
                const word j=sparse[a];
                add_eval(target,points[j],scales[j]);
            }
        });
        for(const auto& sum:sums)for(word j=0;j<L;++j)w[j]=w[j]+sum[j];
    }

    word eval_work() const {
        const word direct=dense.empty()?ids.size():sparse.size();
        return direct*L+dense.size()*(L+L/2*__builtin_ctzll(L));
    }
};

} // namespace outer_detail

// The callback appends the previous protocol's authentication at the first
// sample, in draw order. It must not advance coins. The original word must
// equal f evaluated at the powers of rootof(B*f.size()) on an honest input.
// With differences and no switches the original-table callback is itself
// responsible for sending differences. Other initial openings are unchanged.
inline void outer_prove(Coins& coins, Bytes& out, const Poly& f, const Poly& lambda,
                        Ext c, word B, word u, const Layers& layers,
                        std::function<void(const std::vector<word>&,Bytes&)> initial, word workers=1,
                        bool short_tags=false, bool differences=false) {
    namespace od = outer_detail;
    od::check_plan(f.size(),B,u,layers);
    require(bool(initial) && od::dot(lambda,f)==c);
    Poly cur(f), w(lambda);
    std::unique_ptr<Tree> old;
    Ext old_beta=zero;
    for (word i=0; i<layers.size(); ++i) {
        const auto& layer = layers[i];
        const word r = layer.radix;
        auto tree = od::commit(cur,layer,i,workers,short_tags);
        const Hash root = tree->root();
        append(out,root);
        coins.bind(od::tag(i,0),Bytes(root.begin(),root.end()));
        const Ext a = coins.scalar(0);
        const Ext y = od::eval(cur,a);
        append(out,y);
        coins.bind(od::tag(i,1),od::fields({y}));
        const State ids = coins.positions(B*cur.size(),u);
        const size_t start=out.size();
        if (old) old->open(ids,out);
        else initial(ids,out);
        old = std::move(tree);

        const od::EvaluationPlan plan(cur.size(),B,ids);
        Poly values;
        // A preceding local tree's emitted bytes begin with the u fibers
        // in draw order. Use them if cheaper than evaluating cur afresh.
        const word prev=i?layers[i-1].radix:0;
        if (i && u*(80+prev*(8+__builtin_ctzll(prev)/2))<plan.eval_work()) {
            Reader reader{out,start};
            values.reserve(u);
            od::Fiber fiber(B*cur.size(),prev,old_beta);
            for(word j:ids)values.push_back(fiber.value(reader.take(prev*sizeof(Ext)),j));
        } else values=plan.values(cur,workers);
        // This seed binds the actual scalars, without serializing them again.
        coins.bind(od::tag(i,2),od::fields(values));
        const Ext chi = coins.scalar(0);
        Ext scale = chi;
        c = c + scale*y;
        od::add_eval(w,a,scale);
        Poly scales(u);
        for (word j=0; j<u; ++j) {
            scale = scale*chi;
            c = c + scale*values[j];
            scales[j]=scale;
        }
        plan.insert(w,scales,workers);

        const Poly A = od::fold_polynomial(cur,w,r);
        require(A[r-1]==c);
        Bytes msg;
        for (word j=0; j<A.size(); ++j) if (j!=r-1) append(msg,A[j]);
        append(out,msg);
        coins.bind(od::tag(i,3),msg);
        const Ext beta = coins.scalar(0);
        old_beta=beta;
        c = od::eval(A,beta);
        od::fold_vector(cur,r,beta,false);
        od::fold_vector(w,r,beta,true);
        B = layer.expansion;
        u = layer.u;
    }
    require(od::dot(w,cur)==c);
    const Bytes terminal = od::fields(cur);
    append(out,terminal);
    coins.bind(od::tag(layers.size(),4),terminal);
    const State ids = coins.positions(B*cur.size(),u);
    if (old) old->open(ids,out,differences?sizeof(Ext):0);
    else initial(ids,out);
}

// contract(betas,terminal) is the inner product with the original lambda
// folded in order by reversed radix powers. The callback must not include
// any evaluations introduced by the switches. initial authenticates the
// old tables at exactly the supplied positions and returns their mixed values.
// Only a no-switch difference opening needs the second callback, which
// receives the expected evaluations and authenticates reconstructed leaves.
inline void outer_verify_contracted(Coins& coins, Reader& in, word L,
        std::function<Ext(const Poly&,const Poly&)> contract, Ext c,
        word B, word u, const Layers& layers,
        std::function<Poly(const std::vector<word>&)> initial, bool short_tags=false,
        bool differences=false,
        std::function<void(const State&,const Poly&)> initial_differences={}) {
    namespace od = outer_detail;
    od::check_plan(L,B,u,layers);
    require(bool(contract) && bool(initial));
    Poly betas;
    std::vector<od::EvalTerm> terms;
    std::vector<std::pair<word,State>> batches;
    Hash old{};
    auto open_values = [&](word i,const State& ids) -> Poly {
        if (!i) {
            Poly values = initial(ids);
            require(values.size()==ids.size());
            return values;
        }
        const word r = layers[i-1].radix;
        const auto leaves = read_open(in,od::tree_id(i-1),u,B*L,r*sizeof(Ext),ids,old,short_tags);
        require(leaves.size()==ids.size());
        Poly values;
        values.reserve(ids.size());
        od::Fiber fiber(B*L,r,betas.back());
        for(word j=0;j<ids.size();++j)values.push_back(fiber.value(leaves[j],ids[j]));
        return values;
    };

    for (word i=0; i<layers.size(); ++i) {
        const auto& layer = layers[i];
        const word r = layer.radix;
        const Hash root = in.hash();
        coins.bind(od::tag(i,0),Bytes(root.begin(),root.end()));
        const Ext a = coins.scalar(0);
        const Ext y = in.ext();
        coins.bind(od::tag(i,1),od::fields({y}));
        const State ids = coins.positions(B*L,u);
        const Poly values = open_values(i,ids);
        old = root;

        coins.bind(od::tag(i,2),od::fields(values));
        const Ext chi = coins.scalar(0);
        Ext scale = chi;
        c = c + scale*y;
        terms.push_back({a,scale});
        batches.emplace_back(B,ids);
        const State points = od::xs(ids,B*L);
        for (word j=0; j<u; ++j) {
            scale = scale*chi;
            c = c + scale*values[j];
            terms.push_back({one*points[j],scale});
        }

        Poly A = od::read_fields(in,2*r-2);
        coins.bind(od::tag(i,3),od::fields(A));
        A.insert(A.begin()+r-1,c);
        const Ext beta = coins.scalar(0);
        betas.push_back(beta);
        c = od::eval(A,beta);
        od::fold_terms(terms,r,beta);
        L /= r;
        B = layer.expansion;
        u = layer.u;
    }

    const Poly terminal = od::read_fields(in,L);
    Ext final_claim = contract(betas,terminal);
    // A sampled base point omega_(B*L_old)^j has become
    // omega_(B*L)^j. Keep its original B even after rate switches.
    word offset=0;
    for(auto& entry:batches) {
        const auto& extra=terms[offset++];
        final_claim=final_claim+extra.scale*od::eval(terminal,extra.point);
        const word expansion=entry.first;
        State& ids=entry.second;
        for(auto& j:ids)j%=expansion*L;
        const Poly values=od::EvaluationPlan(L,expansion,ids).values(terminal);
        for(auto v:values)final_claim=final_claim+terms[offset++].scale*v;
    }
    require(final_claim==c);
    coins.bind(od::tag(layers.size(),4),od::fields(terminal));
    const State ids = coins.positions(B*L,u);
    const Poly expected=od::EvaluationPlan(L,B,ids).values(terminal);
    if(!differences){
        const Poly values = open_values(layers.size(),ids);
        for(word j=0;j<u;++j)require(expected[j]==values[j]);
    }else if(layers.empty()){
        require(bool(initial_differences));
        initial_differences(ids,expected);
    }else{
        const word r=layers.back().radix;
        od::Fiber fiber(B*L,r,betas.back());
        read_open(in,od::tree_id(layers.size()-1),u,B*L,r*sizeof(Ext),ids,old,
                  short_tags,sizeof(Ext),[&](word j,Bytes& leaf){
                      fiber.restore(leaf,ids[j],expected[j]);
                  });
    }
}

inline void outer_verify(Coins& coins, Reader& in, word L, const Poly& lambda, Ext c,
                         word B, word u, const Layers& layers,
                         std::function<Poly(const std::vector<word>&)> initial, bool short_tags=false,
                         bool differences=false,
                         std::function<void(const State&,const Poly&)> initial_differences={}) {
    require(lambda.size()==L);
    auto contract = [&](const Poly& betas,const Poly& terminal) {
        Poly w(lambda);
        for (word i=0; i<layers.size(); ++i)
            outer_detail::fold_vector(w,layers[i].radix,betas[i],true);
        return outer_detail::dot(w,terminal);
    };
    outer_verify_contracted(coins,in,L,contract,c,B,u,layers,std::move(initial),short_tags,
                            differences,std::move(initial_differences));
}

} // namespace sp17
