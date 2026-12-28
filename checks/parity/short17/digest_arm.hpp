#pragma once
#include "../macro/base.hpp"
#if defined(SP17_ARM_SHA2) && defined(__aarch64__) && defined(__ARM_FEATURE_SHA2)
#include <arm_neon.h>

namespace sp17::auth_detail::arm {
struct Sha256 {
    uint32x4_t a={0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU};
    uint32x4_t e={0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U};

    // Four consecutive message words and four rounds per instruction.
    // The two halves of the state both consume the old a.
    void block(const uint8_t* src) {
        static constexpr uint32_t K[]={
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,
            0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,
            0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,
            0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,
            0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,
            0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,
            0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,
            0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,
            0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
        };
        uint32x4_t w[4],x=a,y=e;
        for (word i=0;i<4;++i)
            w[i]=vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(src+16*i)));
#if defined(__clang__)
#pragma unroll 16
#elif defined(__GNUC__)
#pragma GCC unroll 16
#endif
        for (word i=0;i<16;++i) {
            auto& u=w[i%4];
            const auto z=vaddq_u32(u,vld1q_u32(K+4*i));
            const auto old=x;
            x=vsha256hq_u32(x,y,z);
            y=vsha256h2q_u32(y,old,z);
            if (i<12) u=vsha256su1q_u32(vsha256su0q_u32(u,w[(i+1)%4]),
                                        w[(i+2)%4],w[(i+3)%4]);
        }
        a=vaddq_u32(a,x);
        e=vaddq_u32(e,y);
    }
};

inline Hash digest(const void* data,size_t n) {
    require(n<=UINT32_MAX);
    const auto* p=static_cast<const uint8_t*>(data);
    const word bits=__builtin_bswap64(word(n)*8);
    Sha256 h;
    while (n>=64) {
        h.block(p);
        p+=64;
        n-=64;
    }
    // The final message length occupies the last eight bytes, big endian.
    uint8_t tail[128]={};
    if (n) std::memcpy(tail,p,n);
    tail[n]=0x80;
    std::memcpy(tail+(n>=56?120:56),&bits,8);
    h.block(tail);
    if (n>=56) h.block(tail+64);
    Hash out;
    vst1q_u8(out.data(),vrev32q_u8(vreinterpretq_u8_u32(h.a)));
    vst1q_u8(out.data()+16,vrev32q_u8(vreinterpretq_u8_u32(h.e)));
    return out;
}
} // namespace sp17::auth_detail::arm
#endif
