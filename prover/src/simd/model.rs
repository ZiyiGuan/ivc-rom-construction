//! A software model of the AVX-512 instructions that avx512.rs uses, one
//! portable function per instruction, and the packed kernels compiled on it.
//! It lets the kernel source run, and be tested, on any machine: the unit
//! tests use it everywhere, and the cargo feature simd-model runs the whole
//! prover on it (slowly). Without that feature no prover run uses it.
#![cfg_attr(not(any(test, feature = "simd-model")), allow(dead_code))]
use super::*;

#[derive(Clone, Copy)]
struct V([u64; 8]);
type Mask = u8;

#[derive(Clone, Copy)]
pub(crate) struct Model(());
impl Model {
    #[cfg_attr(all(target_arch = "x86_64", not(feature = "simd-model")), allow(dead_code))]
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        cfg!(feature = "simd-model").then_some(Self(()))
    }
    #[cfg(test)]
    pub(crate) fn for_tests() -> Self {
        Self(())
    }
}

macro_rules! packed {
    ($($f:item)*) => { $( #[inline] $f )* };
}

#[inline(always)]
fn each(f: impl Fn(usize) -> u64) -> V {
    V(std::array::from_fn(f))
}
const LOW52: u64 = (1 << 52) - 1;

packed! {
fn load(x: &[u64; 8]) -> V { V(*x) }
fn store(y: &mut [u64; 8], x: V) { *y = x.0 }
fn splat(x: u64) -> V { V([x; 8]) }
fn splat2(a: u64, b: u64) -> V { each(|i| if i < 4 { a } else { b }) }
fn add(a: V, b: V) -> V { each(|i| a.0[i].wrapping_add(b.0[i])) }
fn sub(a: V, b: V) -> V { each(|i| a.0[i].wrapping_sub(b.0[i])) }
fn and(a: V, b: V) -> V { each(|i| a.0[i] & b.0[i]) }
fn min(a: V, b: V) -> V { each(|i| a.0[i].min(b.0[i])) }
fn max(a: V, b: V) -> V { each(|i| a.0[i].max(b.0[i])) }
fn shr<const N: u32>(a: V) -> V { each(|i| a.0[i] >> N) }
fn shl<const N: u32>(a: V) -> V { each(|i| a.0[i] << N) }
fn lt(a: V, b: V) -> Mask { (0..8).map(|i| u8::from(a.0[i] < b.0[i]) << i).sum() }
fn add_if(a: V, m: Mask, b: V) -> V { each(|i| if m >> i & 1 == 1 { a.0[i].wrapping_add(b.0[i]) } else { a.0[i] }) }
fn sub_if(a: V, m: Mask, b: V) -> V { each(|i| if m >> i & 1 == 1 { a.0[i].wrapping_sub(b.0[i]) } else { a.0[i] }) }
fn mul32(a: V, b: V) -> V { each(|i| (a.0[i] & 0xffff_ffff) * (b.0[i] & 0xffff_ffff)) }
fn lo52(s: V, a: V, b: V) -> V {
    each(|i| s.0[i].wrapping_add(((a.0[i] & LOW52) as u128 * (b.0[i] & LOW52) as u128) as u64 & LOW52))
}
fn hi52(s: V, a: V, b: V) -> V {
    each(|i| s.0[i].wrapping_add((((a.0[i] & LOW52) as u128 * (b.0[i] & LOW52) as u128) >> 52) as u64))
}
fn join32(lo: V, hi: V) -> V { each(|i| lo.0[i] & 0xffff_ffff | hi.0[i] << 32) }
fn perm(a: V, idx: V) -> V { each(|i| a.0[idx.0[i] as usize & 7]) }
fn perm2(a: V, idx: V, b: V) -> V {
    each(|i| { let j = idx.0[i] as usize & 15; if j < 8 { a.0[j] } else { b.0[j - 8] } })
}
fn quad<const K: i32>(a: V) -> V { each(|i| a.0[(i & 4) + K as usize]) }
fn even(a: V, b: V) -> V { each(|i| if i & 1 == 0 { a.0[i] } else { b.0[i - 1] }) }
fn odd(a: V, b: V) -> V { each(|i| if i & 1 == 0 { a.0[i + 1] } else { b.0[i] }) }
fn pairs02(a: V, b: V) -> V { V([a.0[0], a.0[1], a.0[4], a.0[5], b.0[0], b.0[1], b.0[4], b.0[5]]) }
fn pairs13(a: V, b: V) -> V { V([a.0[2], a.0[3], a.0[6], a.0[7], b.0[2], b.0[3], b.0[6], b.0[7]]) }
fn lows(a: V, b: V) -> V { each(|i| if i < 4 { a.0[i] } else { b.0[i - 4] }) }
fn highs(a: V, b: V) -> V { each(|i| if i < 4 { a.0[i + 4] } else { b.0[i] }) }
}

include!("kernels.rs");

macro_rules! forward {
    ($($name:ident $([const $n:ident])? ($($arg:ident: $ty:ty),*) $(-> $ret:ty)?;)*) => {
        impl Packed for Model { $(
            #[inline]
            fn $name $(<const $n: usize>)? (self, $($arg: $ty),*) $(-> $ret)? {
                $name $(::<$n>)? ($($arg),*)
            }
        )* }
    };
}
packed_api!(forward);

#[cfg(test)]
#[allow(dead_code)]
pub(super) mod ops {
    //! Every operation on plain words, for the comparison with avx512.rs.
    use super::*;
    type W = [u64; 8];
    fn lane0(a: V) -> u64 {
        a.0[0]
    }
    macro_rules! on_words {
        ($($name:ident = |$a:ident, $b:ident, $c:ident| $e:expr;)*) => { $(
            pub(in crate::simd) fn $name(_: Model, a: &W, b: &W, c: &W) -> W {
                let ($a, $b, $c) = (load(a), load(b), load(c));
                let mut y = [0; 8];
                store(&mut y, $e);
                y
            }
        )* };
    }
    include!("ops_list.rs");
}
