//! The packed kernels on AVX-512F and AVX-512 IFMA, and all unsafe code of
//! this crate: one vector load, one vector store, and the calls into the
//! kernels after the CPU check. Each operation below is one instruction (or
//! a constant load); model.rs defines the same operations in portable Rust,
//! and the tests compare the two lane by lane.
use super::*;
use core::arch::x86_64::*;

type V = __m512i;
type Mask = __mmask8;

/// Proof that this CPU has AVX-512F and AVX-512 IFMA: detect is the only
/// constructor.
#[derive(Clone, Copy)]
pub(crate) struct Avx512(());
impl Avx512 {
    /// std caches the CPUID result and also checks that the operating
    /// system saves the 512-bit registers.
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        (is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512ifma")).then_some(Self(()))
    }
}

macro_rules! packed {
    ($($f:item)*) => { $(
        #[inline]
        #[target_feature(enable = "avx512f,avx512ifma")]
        $f
    )* };
}

packed! {
fn load(x: &[u64; 8]) -> V {
    // SAFETY: x points to 64 readable bytes, and loadu needs no alignment.
    unsafe { _mm512_loadu_si512(x.as_ptr().cast()) }
}
fn store(y: &mut [u64; 8], x: V) {
    // SAFETY: y points to 64 writable bytes that nothing else refers to
    // (it is an exclusive reference), and storeu needs no alignment.
    unsafe { _mm512_storeu_si512(y.as_mut_ptr().cast(), x) }
}
fn splat(x: u64) -> V { _mm512_set1_epi64(x as i64) }
// a in the low four lanes, b in the high four.
fn splat2(a: u64, b: u64) -> V { _mm512_mask_set1_epi64(splat(a), 0xf0, b as i64) }
fn add(a: V, b: V) -> V { _mm512_add_epi64(a, b) }
fn sub(a: V, b: V) -> V { _mm512_sub_epi64(a, b) }
fn and(a: V, b: V) -> V { _mm512_and_si512(a, b) }
fn min(a: V, b: V) -> V { _mm512_min_epu64(a, b) }
fn max(a: V, b: V) -> V { _mm512_max_epu64(a, b) }
fn shr<const N: u32>(a: V) -> V { _mm512_srli_epi64::<N>(a) }
fn shl<const N: u32>(a: V) -> V { _mm512_slli_epi64::<N>(a) }
// Unsigned a < b per lane.
fn lt(a: V, b: V) -> Mask { _mm512_cmplt_epu64_mask(a, b) }
// a + b and a - b in the lanes of m, a elsewhere.
fn add_if(a: V, m: Mask, b: V) -> V { _mm512_mask_add_epi64(a, m, a, b) }
fn sub_if(a: V, m: Mask, b: V) -> V { _mm512_mask_sub_epi64(a, m, a, b) }
// Product of the low 32 bits of each lane.
fn mul32(a: V, b: V) -> V { _mm512_mul_epu32(a, b) }
// s plus the low (high) 52 bits of the product of the low 52 bits.
fn lo52(s: V, a: V, b: V) -> V { _mm512_madd52lo_epu64(s, a, b) }
fn hi52(s: V, a: V, b: V) -> V { _mm512_madd52hi_epu64(s, a, b) }
// The low 32 bits of lo, and the low 32 bits of hi above them.
fn join32(lo: V, hi: V) -> V { _mm512_mask_shuffle_epi32::<0b10_10_00_00>(lo, 0xaaaa, hi) }
// Lane i is lane idx[i] mod 8 of a.
fn perm(a: V, idx: V) -> V { _mm512_permutexvar_epi64(idx, a) }
// Lane i is lane idx[i] mod 16 of (a, b).
fn perm2(a: V, idx: V, b: V) -> V { _mm512_permutex2var_epi64(a, idx, b) }
// Lane K of each half, four times.
fn quad<const K: i32>(a: V) -> V {
    match K {
        0 => _mm512_permutex_epi64::<0b00_00_00_00>(a),
        1 => _mm512_permutex_epi64::<0b01_01_01_01>(a),
        2 => _mm512_permutex_epi64::<0b10_10_10_10>(a),
        _ => _mm512_permutex_epi64::<0b11_11_11_11>(a),
    }
}
// The even (odd) lanes of a and b, interleaved.
fn even(a: V, b: V) -> V { _mm512_unpacklo_epi64(a, b) }
fn odd(a: V, b: V) -> V { _mm512_unpackhi_epi64(a, b) }
// Lane pairs 0 and 2 (1 and 3) of a, then of b.
fn pairs02(a: V, b: V) -> V { _mm512_shuffle_i64x2::<0b10_00_10_00>(a, b) }
fn pairs13(a: V, b: V) -> V { _mm512_shuffle_i64x2::<0b11_01_11_01>(a, b) }
// The low (high) halves of a and b.
fn lows(a: V, b: V) -> V { _mm512_shuffle_i64x2::<0b01_00_01_00>(a, b) }
fn highs(a: V, b: V) -> V { _mm512_shuffle_i64x2::<0b11_10_11_10>(a, b) }
}

include!("kernels.rs");

macro_rules! forward {
    ($($name:ident $([const $n:ident])? ($($arg:ident: $ty:ty),*) $(-> $ret:ty)?;)*) => {
        impl Packed for Avx512 { $(
            #[inline]
            fn $name $(<const $n: usize>)? (self, $($arg: $ty),*) $(-> $ret)? {
                // SAFETY: an Avx512 value exists only after detect found
                // AVX-512F and AVX-512 IFMA, the only features the kernel
                // is compiled for. It is otherwise a safe function.
                unsafe { $name $(::<$n>)? ($($arg),*) }
            }
        )* }
    };
}
packed_api!(forward);

#[cfg(test)]
#[allow(dead_code)]
pub(super) mod ops {
    //! Every operation on plain words, for the comparison with model.rs.
    use super::*;
    type W = [u64; 8];
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn lane0(a: V) -> u64 {
        let mut y = [0; 8];
        store(&mut y, a);
        y[0]
    }
    macro_rules! on_words {
        ($($name:ident = |$a:ident, $b:ident, $c:ident| $e:expr;)*) => { $(
            pub(in crate::simd) fn $name(_: Avx512, a: &W, b: &W, c: &W) -> W {
                #[target_feature(enable = "avx512f,avx512ifma")]
                fn run(a: &W, b: &W, c: &W) -> W {
                    let ($a, $b, $c) = (load(a), load(b), load(c));
                    let mut y = [0; 8];
                    store(&mut y, $e);
                    y
                }
                // SAFETY: as in forward!, the Avx512 argument proves that
                // the CPU has both features.
                unsafe { run(a, b, c) }
            }
        )* };
    }
    include!("ops_list.rs");
}
