// In-place radix-2 transforms over the Goldilocks field. The caller
// provides an n-word buffer, with n a power of two no larger than 2^32.
#include <cstdint>

namespace {
using word = std::uint64_t;
constexpr word eps = 0xffffffffULL;
constexpr word p = 0xffffffff00000001ULL;

inline word add(word a, word b) {
#ifdef IVC_CARRY_ADDITION
    // For canonical inputs b+eps fits and a+(b+eps) carries iff a+b>=p.
    word s = a + (b + eps);
    return s < a ? s : s - eps;
#else
    word s = a + b;
    return s + ((s < a || s >= p) ? eps : 0);
#endif
}

inline word sub(word a, word b) {
    return a - b - (a < b ? eps : 0);
}

inline word mul(word a, word b) {
    // 2^64 = eps and 2^96 = -1 modulo p.
    __uint128_t z = static_cast<__uint128_t>(a) * b;
    word lo = word(z), hi = word(z >> 64);
    return add(sub(lo >= p ? lo - p : lo, hi >> 32), (hi & eps) * eps);
}

word power(word a, word k) {
    word r = 1;
    for (; k; k >>= 1, a = mul(a, a))
        if (k & 1) r = mul(r, a);
    return r;
}

void ntt(word *a, word n, word root) {
    for (word i = 1, j = 0; i < n; ++i) {
        word bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j |= bit;
        if (i < j) {
            word x = a[i];
            a[i] = a[j];
            a[j] = x;
        }
    }
    for (word half = 1; half < n; half <<= 1) {
        word step = power(root, n / (2 * half));
        for (word i = 0; i < n; i += 2 * half) {
            word w = 1;
            for (word j = i; j < i + half; ++j) {
                word u = a[j], v = mul(a[j + half], w);
                a[j] = add(u, v);
                a[j + half] = sub(u, v);
                w = mul(w, step);
            }
        }
    }
}
} // namespace

extern "C" void packed_intt(word *a, word n, word root) {
    for (word i = 0; i < n; ++i)
        if (a[i] >= p) a[i] -= p;
    ntt(a, n, power(root, p - 2));
    word scale = power(n, p - 2);
    for (word i = 0; i < n; ++i) a[i] = mul(a[i], scale);
}

extern "C" void packed_coset_eval(word *a, word n, word shift, word root) {
    word s = 1;
    for (word i = 0; i < n; ++i) {
        a[i] = mul(a[i], s);
        s = mul(s, shift);
    }
    ntt(a, n, root);
}

// Direct comparison only: N steps of the quadratic step map on G words,
// with no proof or hashes.
// The caller supplies two separate G-word arrays. Return the result in a.
extern "C" void packed_direct(word *a, word *tmp, word G, word N) {
    word *src = a, *dst = tmp;
    for (word i = 0; i < N; ++i) {
        for (word j = 0; j < G; ++j) {
            word u = src[(j+1) & (G-1)];
            word v = add(add(src[j], add(u,add(u,u))), j+1);
            dst[j] = add(mul(v,v), src[(j+2) & (G-1)]);
        }
        word *swap = src;
        src = dst;
        dst = swap;
    }
    if (src != a)
        for (word j = 0; j < G; ++j) a[j] = src[j];
}

namespace {
// Quartic arithmetic in F_p[z]/(z^4 - 7).
struct Ext { word c[4]; };

inline Ext load4(const word *a) {
    return {a[0], a[1], a[2], a[3]};
}

inline Ext operator+(Ext a, Ext b) {
    for (int i = 0; i < 4; ++i) a.c[i] = add(a.c[i], b.c[i]);
    return a;
}

inline Ext operator-(Ext a, Ext b) {
    for (int i = 0; i < 4; ++i) a.c[i] = sub(a.c[i], b.c[i]);
    return a;
}

inline Ext operator*(Ext a, word b) {
    for (word &x : a.c) x = mul(x, b);
    return a;
}

#if defined(IVC_SHORT17_PRODUCT) && !defined(IVC_REFERENCE_ARITH)
// For canonical inputs, a dot product of four coordinates fits in
// 130 bits. Each carry at bit 128 contributes -2^32 modulo p.
inline word dot_four(const Ext& a,word b0,word b1,word b2,word b3) {
    __uint128_t first=__uint128_t(a.c[0])*b0,second=__uint128_t(a.c[2])*b2;
    __uint128_t left=first+__uint128_t(a.c[1])*b1;
    __uint128_t right=second+__uint128_t(a.c[3])*b3;
    __uint128_t total=left+right;
    const word carry=(left<first)+(right<second)+(total<left);
    const word lo=word(total),hi=word(total>>64);
    return sub(add(sub(lo>=p?lo-p:lo,hi>>32),(hi&eps)*eps),carry<<32);
}
inline Ext operator*(Ext a, Ext b) {
    const word m1=mul(7,b.c[1]),m2=mul(7,b.c[2]),m3=mul(7,b.c[3]);
    return {{dot_four(a,b.c[0],m3,m2,m1),
             dot_four(a,b.c[1],b.c[0],m3,m2),
             dot_four(a,b.c[2],b.c[1],b.c[0],m3),
             dot_four(a,b.c[3],b.c[2],b.c[1],b.c[0])}};
}
#else
inline Ext operator*(Ext a, Ext b) {
    word c[7] = {};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            c[i+j] = add(c[i+j], mul(a.c[i], b.c[j]));
    for (int i = 0; i < 3; ++i) c[i] = add(c[i], mul(7, c[i+4]));
    return load4(c);
}
#endif
} // namespace

// Evaluate the weight polynomials of P and U at X, summing over the W
// slots. The input is 12 header words followed by W triples of quartic
// scalars (A'_j, D'_j, lambda_j).
extern "C" void packed_weights(word *out, const word *data, word X, word B, word W) {
    const word h = data[0], hinv = data[1], oinv = data[2], winv = data[3];
    const Ext tau = load4(data+4), extra = load4(data+8);
    data += 12;
    Ext lambda{}, moment{};
    for (word j = 0; j < W; ++j, X = mul(X, oinv), data += 12) {
        // Gamma_n(t) = product of 1+t^(2^i) for dyadic n, including t=1.
        Ext cur{1}, prev{1}, t = tau * X;
        word corr = 1, x = X, u = h, v = hinv;
        for (word n = B; n > 1; n >>= 1) {
            cur = cur + cur*t;
            prev = prev + (prev*t)*v;
            corr = mul(corr, add(1, mul(u, x)));
            t = t*t;
            x = mul(x, x);
            u = mul(u, u);
            v = mul(v, v);
        }
        cur = cur + extra*corr;
        word selector = winv;
        for (word n = W; n > 1; n >>= 1) {
            selector = mul(selector, add(1, x));
            x = mul(x, x);
        }
        lambda = lambda + (load4(data)*cur - load4(data+8)*prev)*selector;
        moment = moment + (load4(data+4)*cur)*selector;
    }
    for (int i = 0; i < 4; ++i) {
        out[i] = lambda.c[i];
        out[i+4] = moment.c[i];
    }
}
