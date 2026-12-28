#pragma once
#include "../macro/base.hpp"
#include "digest_arm.hpp"
#include <exception>
#include <functional>
#include <numeric>
#include <optional>
#include <type_traits>
#include <utility>

// Binary authentication trees with short tags, and stratified draws of the
// opened positions. Digest width here is 256 bits for roots, high nodes,
// seeds and expansion cells.
namespace sp17 {

struct AuthCounts {
    word seeds=0, expansions=0, leaves=0, nodes=0, hashed_bytes=0;
    word leaf_bytes=0, sibling_bytes=0; // emitted or consumed during openings
    word calls() const { return seeds+expansions+leaves+nodes; }
    void merge(const AuthCounts& other) {
        seeds+=other.seeds; expansions+=other.expansions;
        leaves+=other.leaves; nodes+=other.nodes;
        hashed_bytes+=other.hashed_bytes;
        leaf_bytes+=other.leaf_bytes; sibling_bytes+=other.sibling_bytes;
    }
};
inline thread_local AuthCounts auth_counts;
inline void reset_auth_counts() { auth_counts = {}; }

namespace auth_detail {
constexpr word protocol = 0x01373154524f4853ULL; // "SHORT17", version 1
constexpr word packed_tree = 0x02373154524f4853ULL; // separate tree frames only
constexpr word init=1, message=2, field=3, selector=4, draw=5, leaf=6, node=7;
constexpr word short_bytes=18;

inline Hash hash(const void* data, size_t n) {
    auth_counts.hashed_bytes += n;
#if defined(SP17_ARM_SHA2) && defined(__aarch64__) && defined(__ARM_FEATURE_SHA2)
    return arm::digest(data,n);
#else
    return digest256(data,n);
#endif
}
inline Hash expand(const Hash& seed, word role, word lane, word index) {
    word frame[8]={protocol,role,lane,index};
    std::memcpy(frame+4,seed.data(),32);
    ++auth_counts.expansions;
    return hash(frame,sizeof(frame));
}
inline Ext reduce_scalar(const Hash& lo, const Hash& hi) {
    // The lowest four base-p digits are the exact residue modulo p^4.
    word a[8];
    std::memcpy(a,lo.data(),32);
    std::memcpy(a+4,hi.data(),32);
    Ext x{};
    for (word& digit: x.c) {
        __uint128_t rem=0;
        for (int j=7;j>=0;--j) {
            rem=(rem<<64)|a[j];
            a[j]=word(rem/p);
            rem%=p;
        }
        digit=word(rem);
    }
    return x;
}
inline word residue(const Hash& cell, word m) {
    require(m>0);
    word a[4];
    std::memcpy(a,cell.data(),32);
    if (dyadic(m)) return a[0]&(m-1);
    __uint128_t rem=0;
    for (int j=3;j>=0;--j) rem=((rem<<64)|a[j])%m;
    return word(rem);
}
inline word reverse_bits(word x, word width) {
#if defined(__clang__) && __has_builtin(__builtin_bitreverse64)
    return width?__builtin_bitreverse64(x)>>(64-width):0;
#else
    word y=0;
    for (;width;--width,x>>=1) y=(y<<1)|(x&1);
    return y;
#endif
}
struct Shape {
    word n, u, height=0, depth=0;
    Shape(word count,word queries):n(count),u(queries) {
        require(dyadic(n) && u && u<=n && n<=UINT64_MAX/2);
        for (word x=n;x>1;x>>=1) ++height;
        for (word x=u-1;x;x>>=1) ++depth;
        if (!depth && height) depth=1; // single query
    }
    // Return pairs of heap index and draw number in increasing heap order.
    std::vector<std::pair<word,word>> order(const std::vector<word>& ids) const {
        require(ids.size()==u);
        std::vector<std::pair<word,word>> sorted;
        sorted.reserve(u);
        for (word i=0;i<u;++i) {
            require(ids[i]<n);
            word j=reverse_bits(ids[i],height);
            if (u>1 && i<(word(1)<<(depth-1)))
                require((j>>(height-depth+1))==i);
            sorted.emplace_back(j+n,i);
        }
        std::sort(sorted.begin(),sorted.end());
        for (word i=1;i<u;++i)
            require((sorted[i-1].first>>(height-depth)) !=
                    (sorted[i].first>>(height-depth)));
        return sorted;
    }
};

// Widths depend only on parsed tree fields, never on a caller's choice
// of agreement threshold. Bits are numbered little-endian in each byte.
inline word tag_bits(word u,word level) {
    const int depth = u==1 ? 1 : 64-__builtin_clzll(u-1);
    const int s = std::min(12,int((165+u)/u))+depth-int(level);
    return word(std::max(88,s>=0 ? 132+s : (s>=-2 ? 131+s : 133+2*s)));
}
inline word opening_bits(const Shape& shape) {
    word bits=((word(1)<<shape.depth)-shape.u)*tag_bits(shape.u,shape.depth);
    for (word l=shape.depth+1;l<=shape.height;++l)
        bits+=shape.u*tag_bits(shape.u,l);
    return bits;
}
inline void copy_tag(uint8_t* dest,const uint8_t* digest,word k) {
    const word t=(k+7)/8;
    std::memcpy(dest,digest,t);
    if (k%8) dest[t-1]&=(1u<<(k%8))-1;
}
// A terminal leaf may be transmitted modulo a constant. Both base and
// extension subtraction are limbwise. The committed leaf is unchanged.
inline void append_differences(Bytes& out,const uint8_t* raw,word size,word cell){
    require((cell==sizeof(word) || cell==2*sizeof(word) || cell==sizeof(Ext)) && size>=cell && size%cell==0);
    const word begin=out.size();
    require(size-cell<=out.max_size()-begin);
    out.resize(begin+size-cell);
    Ext first{};
    std::memcpy(first.c,raw,cell);
    for(word pos=cell;pos<size;pos+=cell){
        Ext value{};
        std::memcpy(value.c,raw+pos,cell);
        const Ext delta=value-first;
        std::memcpy(out.data()+begin+pos-cell,delta.c,cell);
    }
}
// The caller has already checked that every difference is canonical.
inline void translate(Bytes& leaf,Ext origin,word cell){
    require((cell==sizeof(word) || cell==2*sizeof(word) || cell==sizeof(Ext)) && leaf.size()>=cell && leaf.size()%cell==0);
    for(word pos=0;pos<leaf.size();pos+=cell){
        Ext delta{};
        std::memcpy(delta.c,leaf.data()+pos,cell);
        const Ext value=origin+delta;
        std::memcpy(leaf.data()+pos,value.c,cell);
    }
}
struct Pack {
    Bytes& bytes;
    size_t begin;
    word bit=0;
    Pack(Bytes& out,word length):bytes(out),begin(out.size()) {
        require((length+7)/8<=out.max_size()-begin);
        out.resize(begin+(length+7)/8);
    }
    void put(const uint8_t* digest,word k) {
        auto* p=bytes.data()+begin+bit/8;
        const word offset=bit%8;
        if (!offset) copy_tag(p,digest,k);
        else {
            word carry=p[0];
            for (word i=0;i<k;i+=64) {
                const word take=std::min(word(64),k-i);
                word chunk=0;
                std::memcpy(&chunk,digest+i/8,(take+7)/8);
                if (take<64) chunk&=(word(1)<<take)-1;
                const word value=(chunk<<offset)|carry;
                std::memcpy(p+i/8,&value,std::min(word(8),(take+offset+7)/8));
                carry=chunk>>(64-offset);
                if (i+64>=k && take+offset>64) p[i/8+8]=uint8_t(carry);
            }
        }
        bit+=k;
    }
};
struct Unpack {
    const uint8_t* data;
    word bit=0;
    Unpack(Reader& in,word length) {
        const word count=(length+7)/8;
        require(in.left()>=count);
        data=count?in.data.data()+in.pos:nullptr;
        if (length%8) require((data[count-1]>>(length%8))==0);
        in.pos+=count;
    }
    void get(uint8_t* dest,word k) {
        const auto* p=data+bit/8;
        const word offset=bit%8;
        if (!offset) copy_tag(dest,p,k);
        else {
            for (word i=0;i<k;i+=64) {
                const word take=std::min(word(64),k-i);
                word chunk=0;
                std::memcpy(&chunk,p+i/8,std::min(word(8),(take+offset+7)/8));
                chunk>>=offset;
                if (take+offset>64) chunk|=word(p[i/8+8])<<(64-offset);
                std::memcpy(dest+i/8,&chunk,(take+7)/8);
            }
            if (k%8) dest[k/8]&=(1u<<(k%8))-1;
        }
        bit+=k;
    }
};
using Tag = std::array<uint8_t,short_bytes>;
struct Domain {
    const Shape& shape;
    word id, width;
    bool short_tags=false;
    Hash hash_leaf(word index,const uint8_t* data,word length,Bytes& scratch) const {
        require(length==width && width<=UINT32_MAX-7*8);
        const word prefix[]={short_tags?packed_tree:protocol,leaf,id,shape.u,shape.n,width,index};
        scratch.resize(sizeof(prefix)+width);
        std::memcpy(scratch.data(),prefix,sizeof(prefix));
        if (width) std::memcpy(scratch.data()+sizeof(prefix),data,width);
        ++auth_counts.leaves;
        return hash(scratch.data(),scratch.size());
    }
    Hash hash_leaf(word index,const Bytes& bytes,Bytes& scratch) const {
        return hash_leaf(index,bytes.data(),bytes.size(),scratch);
    }
    template<size_t BytesPerTag>
    Hash parent(word index,const std::array<uint8_t,BytesPerTag>& a,
                const std::array<uint8_t,BytesPerTag>& b) const {
        // Children are referenced only by their authenticated prefixes.
        static_assert(BytesPerTag==32 || BytesPerTag==short_bytes);
        word frame[15]={protocol,node,id,shape.u,shape.n,width,index};
        auto* children=reinterpret_cast<uint8_t*>(frame+7);
        const size_t len=(BytesPerTag==short_bytes ||
                          index*2 >= (word(1)<<shape.depth)) ? short_bytes : 32;
        std::memcpy(children,a.data(),len);
        std::memcpy(children+len,b.data(),len);
        ++auth_counts.nodes;
        return hash(frame,7*8+2*len);
    }
    Hash packed_parent(word index,const uint8_t* a,const uint8_t* b,word k) const {
        word frame[12]={packed_tree,node,id,shape.u,shape.n,width,index};
        auto* children=reinterpret_cast<uint8_t*>(frame+7);
        const word len=(k+7)/8;
        // Both inputs hold at least 18 bytes. Copy full slots, then
        // mask each partial last byte and hash only the needed prefix.
        std::memcpy(children,a,short_bytes);
        std::memcpy(children+len,b,short_bytes);
        const uint8_t mask=uint8_t((1u<<((k-1)%8+1))-1);
        children[len-1]&=mask;
        children[2*len-1]&=mask;
        ++auth_counts.nodes;
        return hash(frame,7*8+2*len);
    }
    Hash packed_root(const std::vector<Tag>& children) const {
        const word count=word(1)<<shape.depth;
        const word k=tag_bits(shape.u,shape.depth), len=(k+7)/8;
        require(children.size()>=count);
        Bytes frame=framing({packed_tree,node,id,shape.u,shape.n,width,1});
        frame.resize(56+count*len);
        for (word i=0;i<count;++i)
            copy_tag(frame.data()+56+i*len,children[i].data(),k);
        ++auth_counts.nodes;
        return hash(frame.data(),frame.size());
    }
};
} // namespace auth_detail

struct Coins {
    Hash state;
    struct Resume{};
    Coins(Resume,const Hash& seed):state(seed){}
    explicit Coins(const Bytes& public_input) {
        require(public_input.size()<=UINT32_MAX-24);
        Bytes frame=framing({auth_detail::protocol,auth_detail::init,public_input.size()});
        append(frame,public_input);
        ++auth_counts.seeds;
        state=auth_detail::hash(frame.data(),frame.size());
    }
    void bind(word tag,const Bytes& data) {
        // tag and the public plan determine the parse of data. It may
        // contain at most one full tree root and no other digest fields.
        require(data.size()<=UINT32_MAX-64);
        Bytes frame=framing({auth_detail::protocol,auth_detail::message,tag,data.size()});
        append(frame,state);
        append(frame,data);
        ++auth_counts.seeds;
        state=auth_detail::hash(frame.data(),frame.size());
    }
    Hash bits(word lane) const {
        return auth_detail::expand(state,auth_detail::selector,lane,0);
    }
    Ext scalar(word lane) const {
        const auto lo=auth_detail::expand(state,auth_detail::field,lane,0);
        const auto hi=auth_detail::expand(state,auth_detail::field,lane,1);
        return auth_detail::reduce_scalar(lo,hi);
    }
    std::vector<word> positions(word leaf_count,word u) const {
        const auth_detail::Shape shape(leaf_count,u);
        auto pick=[&](word i,word m) {
            return auth_detail::residue(
                auth_detail::expand(state,auth_detail::draw,u,i),m);
        };
        if (u==1) return {pick(0,leaf_count)};
        const word H=word(1)<<(shape.depth-1), width=leaf_count>>shape.depth;
        std::vector<word> ids(u), remaining(H);
        std::iota(remaining.begin(),remaining.end(),word(0));
        // In ordinary exponent order the prefix is in the low bits,
        // reversed. Draw one child in every parent, then optional siblings.
        for (word i=0;i<H;++i) {
            const word x=pick(i,2*width);
            ids[i]=auth_detail::reverse_bits(2*i+(x&1),shape.depth)
                 | ((x>>1)<<shape.depth);
        }
        for (word i=H;i<u;++i) {
            const word x=pick(i,remaining.size()*width);
            const word j=x/width, parent=remaining[j];
            remaining[j]=remaining.back();
            remaining.pop_back();
            ids[i]=((ids[parent] & (2*H-1)) ^ H) | ((x%width)<<shape.depth);
        }
        return ids;
    }
};

// Fixed-size payloads. One chunk from each group forms a leaf. The
// leaves of one coset are contiguous in increasing point order.
// No reordering is visible in the authenticated exponent addresses.
class FlatLeaves {
    word width_,B_,bits_,groups_,chunk_;
    Bytes storage_;
public:
    FlatLeaves(word width,word B,word groups,word chunk)
        :width_(width),B_(B),bits_(0),groups_(groups),chunk_(chunk) {
        require(dyadic(width) && dyadic(B) && width<=(word(1)<<32)/B);
        require((chunk==8 || chunk==32) && groups && groups<=(UINT32_MAX-56)/chunk);
        require(width*B<=storage_.max_size()/leaf_bytes());
        while ((word(1)<<bits_)<B) ++bits_;
        storage_.resize(width*B*leaf_bytes());
    }
    word size() const { return storage_.empty()?0:width_*B_; }
    word leaf_bytes() const { return groups_*chunk_; }
    template<class Cell>
    void write(word group,word t,const std::vector<Cell>& cells) {
        static_assert(std::is_trivially_copyable_v<Cell>);
        require(group<groups_ && t<B_ && sizeof(Cell)==chunk_ && cells.size()==width_ && size());
        uint8_t* dst=storage_.data()+t*width_*leaf_bytes()+group*chunk_;
        if (groups_==1) std::memcpy(dst,cells.data(),width_*sizeof(Cell));
        else for (word j=0;j<width_;++j)
            std::memcpy(dst+j*leaf_bytes(),&cells[j],sizeof(Cell));
    }
    const uint8_t* data(word pos) const {
        require(pos<size());
        const word j=(pos&(B_-1))*width_+(pos>>bits_);
        return storage_.data()+j*leaf_bytes();
    }
};

struct Tree {
    Tree(word id,word u,const std::vector<Bytes>& leaves,word workers=1,bool short_tags=false)
        : Tree(id,u,std::vector<Bytes>(leaves),workers,short_tags) {}
    Tree(word id,word u,std::vector<Bytes>&& leaves,word workers=1,bool short_tags=false)
        : shape_(leaves.size(),u), id_(id), leaves_(std::move(leaves)),
          cut_(std::max(word(2),word(1)<<shape_.depth)),short_tags_(short_tags) {
        build(workers);
    }
    Tree(word id,word u,FlatLeaves leaves,word workers=1,bool short_tags=false)
        : shape_(leaves.size(),u), id_(id), flat_(std::move(leaves)),
          cut_(std::max(word(2),word(1)<<shape_.depth)),short_tags_(short_tags) {
        build(workers);
    }
private:
    void build(word workers) {
        require(workers && workers<=64);
        require(!short_tags_ || (shape_.u<=4096 && shape_.n>=2));
        require(cut_<=high_.max_size() && 2*shape_.n-cut_<=low_.max_size());
        high_.resize(short_tags_?2:cut_);
        low_.resize(2*shape_.n-cut_);
        const word bytes=flat_?flat_->leaf_bytes():leaves_[0].size();
        const auth_detail::Domain domain{shape_,id_,bytes,short_tags_};
        // Workers take whole subtrees. Avoid launching many threads for
        // tiny tables. Extra partitions balance non-dyadic worker counts.
        workers=std::min(workers,std::max(word(1),shape_.n/256));
        word parts=1, bits=0;
        while (parts<workers) {parts*=2; ++bits;}
        if (parts!=workers) {parts*=4; bits+=2;}
        const word width=shape_.n/parts;
        auto range=[&](word lane) {
            const word begin=parts*lane/workers,end=parts*(lane+1)/workers;
            Bytes scratch;
            for (word tile=begin;tile<end;++tile) {
                const word residue=auth_detail::reverse_bits(tile,bits);
                for (word i=0;i<width;++i) {
                    const word pos=residue+i*parts;
                    const word j=shape_.n+tile*width+
                                 auth_detail::reverse_bits(i,shape_.height-bits);
                    if (flat_) store(j,domain.hash_leaf(j,flat_->data(pos),bytes,scratch));
                    else store(j,domain.hash_leaf(j,leaves_[pos],scratch));
                }
            }
            for (word size=width/2;size;size/=2) {
                const word first=(parts+begin)*size,stop=(parts+end)*size;
                if (short_tags_ && first<cut_) break;
                const word k=short_tags_?auth_detail::tag_bits(shape_.u,64-__builtin_clzll(first)):0;
                for (word j=first;j<stop;++j) combine(domain,j,k);
            }
        };
        if (workers==1) range(0);
        else {
            std::vector<std::thread> pool;
            pool.reserve(workers-1);
            std::vector<AuthCounts> counters(workers);
            std::vector<std::exception_ptr> errors(workers);
            auto launch=[&](word lane) {
                try { range(lane); }
                catch (...) { errors[lane]=std::current_exception(); }
                if (lane) counters[lane]=auth_counts;
            };
            // Lane zero runs on the caller's thread, which may already
            // have recorded transcript, encoding and opening work.
            try {
                for (word lane=1;lane<workers;++lane) pool.emplace_back(launch,lane);
                launch(0);
            } catch (...) { errors[0]=std::current_exception(); }
            for (auto& thread:pool) thread.join();
            for (word lane=1;lane<workers;++lane) auth_counts.merge(counters[lane]);
            for (const auto& e:errors) if (e) std::rethrow_exception(e);
        }
        for (word j=parts-1;j>=(short_tags_?cut_:1);--j)
            combine(domain,j,short_tags_?auth_detail::tag_bits(shape_.u,64-__builtin_clzll(j)):0);
        if (short_tags_) high_[1]=domain.packed_root(low_);
    }
public:
    Hash root() const { return high_[1]; }
    word digest_bytes() const { return high_.size()*sizeof(Hash)+low_.size()*sizeof(Tag); }
    void open(const std::vector<word>& indices,Bytes& out,word difference_cell=0) const {
        auto active=shape_.order(indices);
        if(difference_cell){
            const word begin=out.size();
            for(word i:indices){
                const auto* raw=flat_?flat_->data(i):leaves_[i].data();
                const word size=flat_?flat_->leaf_bytes():leaves_[i].size();
                auth_detail::append_differences(out,raw,size,difference_cell);
            }
            auth_counts.leaf_bytes+=out.size()-begin;
        } else if (flat_) {
            const word width=flat_->leaf_bytes(),begin=out.size();
            require(indices.size()<=(out.max_size()-begin)/width);
            out.resize(begin+indices.size()*width);
            for (word i=0;i<indices.size();++i)
                std::memcpy(out.data()+begin+i*width,flat_->data(indices[i]),width);
            auth_counts.leaf_bytes+=indices.size()*width;
        } else {
            for (word i:indices) {
                append(out,leaves_[i]);
                auth_counts.leaf_bytes+=leaves_[i].size();
            }
        }
        if (short_tags_) {
            const word bits=auth_detail::opening_bits(shape_);
            auth_detail::Pack tags(out,bits);
            for (word l=shape_.height;l>shape_.depth;--l) {
                const word k=auth_detail::tag_bits(shape_.u,l);
                for (auto& path:active) {
                    tags.put(low_[(path.first^1)-cut_].data(),k);
                    path.first/=2;
                }
            }
            const word k=auth_detail::tag_bits(shape_.u,shape_.depth);
            size_t used=0;
            for (word i=0;i<cut_;++i) {
                if (used<active.size() && active[used].first==cut_+i) ++used;
                else tags.put(low_[i].data(),k);
            }
            require(used==active.size() && tags.bit==bits);
            auth_counts.sibling_bytes+=(bits+7)/8;
            return;
        }
        while (active[0].first>1) {
            size_t next=0;
            for (size_t i=0;i<active.size();++i) {
                const word j=active[i].first;
                if (i+1<active.size() && active[i+1].first==(j^1)) ++i;
                else {
                    require(j>=cut_);
                    raw_append(out,low_[(j^1)-cut_].data(),auth_detail::short_bytes);
                    auth_counts.sibling_bytes+=auth_detail::short_bytes;
                }
                active[next++].first=j/2;
            }
            active.resize(next);
        }
    }
private:
    using Tag = auth_detail::Tag;
    static_assert(sizeof(Tag)==auth_detail::short_bytes);
    auth_detail::Shape shape_;
    word id_;
    std::vector<Bytes> leaves_;
    std::optional<FlatLeaves> flat_;
    word cut_;
    bool short_tags_;
    std::vector<Hash> high_;
    std::vector<Tag> low_;
    void store(word j,const Hash& value) {
        if (j<cut_) high_[j]=value;
        else std::memcpy(low_[j-cut_].data(),value.data(),sizeof(Tag));
    }
    void combine(const auth_detail::Domain& domain,word j,word k) {
        if (short_tags_) {
            store(j,domain.packed_parent(j,low_[2*j-cut_].data(),low_[2*j+1-cut_].data(),k));
        } else if (2*j<cut_) high_[j]=domain.parent(j,high_[2*j],high_[2*j+1]);
        else store(j,domain.parent(j,low_[2*j-cut_],low_[2*j+1-cut_]));
    }
};

inline std::vector<Bytes> read_open(Reader& in,word id,word u,word leaf_count,
                                   word leaf_bytes,const std::vector<word>& indices,
                                   const Hash& root,bool short_tags=false,
                                   word difference_cell=0,
                                   std::function<void(word,Bytes&)> restore={}) {
    const auth_detail::Shape shape(leaf_count,u);
    require(!short_tags || (u<=4096 && leaf_count>=2));
    auto active=shape.order(indices);
    require(difference_cell<=leaf_bytes && bool(restore)==bool(difference_cell));
    const word sent=leaf_bytes-difference_cell;
    require(!sent || u<=in.left()/sent);
    std::vector<Bytes> values;
    values.reserve(u);
    if(restore){
        // Prepend zero. Recover the constant using the already bound
        // evaluation, in draw order, before hashing the full payload.
        for(word i=0;i<u;++i){
            Bytes leaf(leaf_bytes);
            if(sent)std::memcpy(leaf.data()+difference_cell,in.data.data()+in.pos,sent);
            in.pos+=sent;
            restore(i,leaf);
            require(leaf.size()==leaf_bytes);
            values.push_back(std::move(leaf));
        }
    }else for (word i=0;i<u;++i) values.push_back(in.take(leaf_bytes));
    auth_counts.leaf_bytes+=u*sent;
    const auth_detail::Domain domain{shape,id,leaf_bytes,short_tags};
    std::vector<Hash> digests(u);
    Bytes scratch;
    for (word i=0;i<u;++i)
        digests[i]=domain.hash_leaf(active[i].first,values[active[i].second],scratch);
    if (short_tags) {
        const word bits=auth_detail::opening_bits(shape);
        auth_detail::Unpack tags(in,bits);
        auth_counts.sibling_bytes+=(bits+7)/8;
        for (word l=shape.height;l>shape.depth;--l) {
            const word k=auth_detail::tag_bits(u,l);
            for (word i=0;i<u;++i) {
                const word j=active[i].first;
                auth_detail::Tag sibling{};
                tags.get(sibling.data(),k);
                const auto self=digests[i].data();
                digests[i]=(j&1)?domain.packed_parent(j/2,sibling.data(),self,k)
                                :domain.packed_parent(j/2,self,sibling.data(),k);
                active[i].first=j/2;
            }
        }
        const word cut=word(1)<<shape.depth,k=auth_detail::tag_bits(u,shape.depth);
        std::vector<auth_detail::Tag> roots(cut);
        word used=0;
        for (word i=0;i<cut;++i) {
            if (used<u && active[used].first==cut+i)
                auth_detail::copy_tag(roots[i].data(),digests[used++].data(),k);
            else tags.get(roots[i].data(),k);
        }
        require(used==u && tags.bit==bits && domain.packed_root(roots)==root);
        return values;
    }
    while (active[0].first>1) {
        size_t next=0;
        for (size_t i=0;i<active.size();++i) {
            const word j=active[i].first;
            Hash self=digests[i], sibling{};
            if (i+1<active.size() && active[i+1].first==(j^1)) sibling=digests[++i];
            else {
                require(j>=(word(1)<<shape.depth) && in.left()>=auth_detail::short_bytes);
                std::memcpy(sibling.data(),in.data.data()+in.pos,auth_detail::short_bytes);
                in.pos+=auth_detail::short_bytes;
                auth_counts.sibling_bytes+=auth_detail::short_bytes;
            }
            active[next].first=j/2;
            digests[next++]=(j&1)?domain.parent(j/2,sibling,self):domain.parent(j/2,self,sibling);
        }
        active.resize(next);
    }
    require(digests[0]==root);
    return values;
}
} // namespace sp17
