//! Goldilocks p = 2^64 - 2^32 + 1 on canonical u64 words, and its
//! extensions F_p[Z]/(Z^D - W) on [u64; D] in coefficient order
//! (1, Z, ..., Z^(D-1)), with delayed reduction.
//!
//! The quartic case D = 4, W = 7 is the field of crate::E in the default
//! build: field.rs maps a+bZ+cZ^2+dZ^3 to the arkworks tower and the proof
//! encodes exactly these four words. With the cargo feature cubic, crate::E
//! is F_p[U]/(U^3 - 7), the case D = 3, W = 7. Module ext names the field
//! of crate::E. The tests check ext against arkworks in either build, and
//! D = 3 and D = 4 against schoolbook arithmetic mod p.
//!
//! A sum of u64 x u64 products is held in a u128 plus a count of carries
//! out of it (Acc), using 2^64 = 2^32 - 1, 2^96 = -1 and 2^128 = -2^32
//! (mod p), and reduced once at the end. Every function returns canonical
//! words, so results are equal word for word to the arkworks ones. The
//! technique is the usual Goldilocks practice (plonky2 reduce128, Plonky3)
//! and the repository's C++ reference (fast_layer.hpp). No unsafe code.
pub const P: u64 = 0xffff_ffff_0000_0001;
const EPS: u64 = 0xffff_ffff;

#[inline(always)]
pub fn add(a: u64, b: u64) -> u64 {
    let (s, c) = a.overflowing_add(b);
    let (t, borrow) = s.overflowing_sub(P);
    if c || !borrow {
        t
    } else {
        s
    }
}
#[inline(always)]
pub fn sub(a: u64, b: u64) -> u64 {
    let (d, borrow) = a.overflowing_sub(b);
    if borrow {
        d.wrapping_add(P)
    } else {
        d
    }
}
#[inline(always)]
pub fn neg(a: u64) -> u64 {
    if a == 0 {
        0
    } else {
        P - a
    }
}
/// Canonical residue of any 128-bit value.
#[inline(always)]
pub fn reduce128(x: u128) -> u64 {
    let lo = x as u64;
    let hi = (x >> 64) as u64;
    let hh = hi >> 32;
    let hl = hi & EPS;
    let (t0, borrow) = lo.overflowing_sub(hh);
    let t0 = t0.wrapping_sub(EPS & 0u64.wrapping_sub(borrow as u64));
    let t1 = hl * EPS;
    let (r, carry) = t0.overflowing_add(t1);
    let r = r.wrapping_add(EPS & 0u64.wrapping_sub(carry as u64));
    if r >= P {
        r - P
    } else {
        r
    }
}
#[inline(always)]
pub fn mul(a: u64, b: u64) -> u64 {
    reduce128(a as u128 * b as u128)
}
/// Canonical residue of any u64.
#[inline(always)]
pub fn canonical(x: u64) -> u64 {
    if x >= P {
        x - P
    } else {
        x
    }
}

/// A sum of products: value = lo + over * 2^128.
#[derive(Clone, Copy, Default, Debug)]
pub struct Acc {
    pub lo: u128,
    pub over: u64,
}
impl Acc {
    #[inline(always)]
    pub fn new(x: u64) -> Self {
        Self {
            lo: x as u128,
            over: 0,
        }
    }
    #[inline(always)]
    pub fn mac(&mut self, a: u64, b: u64) {
        self.add128(a as u128 * b as u128);
    }
    #[inline(always)]
    pub fn add128(&mut self, v: u128) {
        let (s, c) = self.lo.overflowing_add(v);
        self.lo = s;
        self.over += c as u64;
    }
    #[inline(always)]
    pub fn merge(&mut self, other: &Acc) {
        self.add128(other.lo);
        self.over += other.over;
    }
    #[inline(always)]
    pub fn get(&self) -> u64 {
        let r = reduce128(self.lo);
        if self.over == 0 {
            r
        } else {
            // 2^128 = -2^32 (mod p).
            sub(r, reduce128((self.over as u128) << 32))
        }
    }
}

/// D accumulators for sums of extension x base products.
#[derive(Clone, Copy, Debug)]
pub struct AccE<const D: usize>(pub [Acc; D]);
impl<const D: usize> Default for AccE<D> {
    fn default() -> Self {
        Self([Acc::default(); D])
    }
}
impl<const D: usize> AccE<D> {
    #[inline(always)]
    pub fn mac(&mut self, a: &[u64; D], x: u64) {
        for k in 0..D {
            self.0[k].mac(a[k], x);
        }
    }
    #[inline(always)]
    pub fn merge(&mut self, other: &Self) {
        for k in 0..D {
            self.0[k].merge(&other.0[k]);
        }
    }
    #[inline(always)]
    pub fn get(&self) -> [u64; D] {
        get(&self.0)
    }
}

#[inline(always)]
pub fn zero<const D: usize>() -> [u64; D] {
    [0; D]
}
#[inline(always)]
pub fn one<const D: usize>() -> [u64; D] {
    std::array::from_fn(|k| u64::from(k == 0))
}
#[inline(always)]
pub fn eadd<const D: usize>(a: &[u64; D], b: &[u64; D]) -> [u64; D] {
    std::array::from_fn(|k| add(a[k], b[k]))
}
#[inline(always)]
pub fn esub<const D: usize>(a: &[u64; D], b: &[u64; D]) -> [u64; D] {
    std::array::from_fn(|k| sub(a[k], b[k]))
}
#[inline(always)]
pub fn eneg<const D: usize>(a: &[u64; D]) -> [u64; D] {
    std::array::from_fn(|k| neg(a[k]))
}
#[inline(always)]
pub fn emul_base<const D: usize>(a: &[u64; D], x: u64) -> [u64; D] {
    std::array::from_fn(|k| mul(a[k], x))
}
#[inline(always)]
pub fn get<const D: usize>(o: &[Acc; D]) -> [u64; D] {
    std::array::from_fn(|k| o[k].get())
}
/// b with its wrapped coefficients premultiplied by W (entry 0 unused).
#[inline(always)]
pub fn wrap<const D: usize, const W: u64>(b: &[u64; D]) -> [u64; D] {
    std::array::from_fn(|k| if k == 0 { 0 } else { mul(b[k], W) })
}
/// Accumulate the product a * b into o, given bw = wrap(b).
#[inline(always)]
pub fn emac_wrapped<const D: usize>(o: &mut [Acc; D], a: &[u64; D], b: &[u64; D], bw: &[u64; D]) {
    for i in 0..D {
        for j in 0..D {
            if i + j < D {
                o[i + j].mac(a[i], b[j]);
            } else {
                o[i + j - D].mac(a[i], bw[j]);
            }
        }
    }
}
/// Accumulate the product a * b without premultiplying: the wrapped
/// terms go to hi and are multiplied by W once, in split_get.
#[inline(always)]
pub fn emac<const D: usize>(lo: &mut [Acc; D], hi: &mut [Acc; D], a: &[u64; D], b: &[u64; D]) {
    for i in 0..D {
        for j in 0..D {
            if i + j < D {
                lo[i + j].mac(a[i], b[j]);
            } else {
                hi[i + j - D].mac(a[i], b[j]);
            }
        }
    }
}
#[inline(always)]
pub fn split_get<const D: usize, const W: u64>(lo: &[Acc; D], hi: &[Acc; D]) -> [u64; D] {
    std::array::from_fn(|k| {
        if k + 1 < D {
            add(lo[k].get(), mul(hi[k].get(), W))
        } else {
            lo[k].get()
        }
    })
}
#[inline(always)]
pub fn emul<const D: usize, const W: u64>(a: &[u64; D], b: &[u64; D]) -> [u64; D] {
    let mut lo = [Acc::default(); D];
    let mut hi = [Acc::default(); D];
    emac(&mut lo, &mut hi, a, b);
    split_get::<D, W>(&lo, &hi)
}
/// An extension-valued sum of products, reduced once.
#[derive(Clone, Copy, Debug)]
pub struct Dot<const D: usize> {
    pub lo: [Acc; D],
    pub hi: [Acc; D],
}
impl<const D: usize> Default for Dot<D> {
    fn default() -> Self {
        Self {
            lo: [Acc::default(); D],
            hi: [Acc::default(); D],
        }
    }
}
impl<const D: usize> Dot<D> {
    #[inline(always)]
    pub fn mac(&mut self, a: &[u64; D], b: &[u64; D]) {
        emac(&mut self.lo, &mut self.hi, a, b);
    }
    #[inline(always)]
    pub fn merge(&mut self, other: &Self) {
        for k in 0..D {
            self.lo[k].merge(&other.lo[k]);
            self.hi[k].merge(&other.hi[k]);
        }
    }
    #[inline(always)]
    pub fn get<const W: u64>(&self) -> [u64; D] {
        split_get::<D, W>(&self.lo, &self.hi)
    }
}

/// The field of crate::E: D = 4, Z^4 = 7.
/// The extension of crate::E on words: D = field::DEG, Z^D = W = 7 in
/// both builds (the quartic tower U^2 = 7, Z^2 = U gives Z^4 = 7; the
/// cubic field is U^3 = 7). Entry points of the fast kernels convert
/// crate::E with of/to/vec/back and pick D and W from here.
pub mod ext {
    pub const D: usize = crate::field::DEG;
    pub const W: u64 = 7;
    pub type X = [u64; D];
    pub const ZERO: X = [0; D];
    pub const ONE: X = {
        let mut o = [0; D];
        o[0] = 1;
        o
    };
    #[inline(always)]
    pub fn of(e: crate::E) -> X {
        e.coeffs()
    }
    #[inline(always)]
    pub fn to(x: X) -> crate::E {
        crate::E::from_coeffs(x)
    }
    #[inline(always)]
    pub fn mul(a: &X, b: &X) -> X {
        super::emul::<D, W>(a, b)
    }
    #[inline(always)]
    pub fn add(a: &X, b: &X) -> X {
        super::eadd(a, b)
    }
    #[inline(always)]
    pub fn sub(a: &X, b: &X) -> X {
        super::esub(a, b)
    }
    #[inline(always)]
    pub fn wrap(b: &X) -> X {
        super::wrap::<D, W>(b)
    }
    pub fn vec(v: &[crate::E]) -> Vec<X> {
        v.iter().map(|&e| of(e)).collect()
    }
    pub fn back(v: &[X]) -> Vec<crate::E> {
        v.iter().map(|&x| to(x)).collect()
    }
    /// Multilinear basis in the order of field::basis.
    pub fn basis(bits: &[X]) -> Vec<X> {
        let mut out = Vec::with_capacity(1 << bits.len());
        out.push(ONE);
        for x in bits {
            for i in 0..out.len() {
                let hi = mul(&out[i], x);
                out[i] = sub(&out[i], &hi);
                out.push(hi)
            }
        }
        out
    }
    /// The tensor of (1, p_0) x (1, p_1) x ..., in the order of
    /// record.rs reconstruct: entry i is the product of p_k over the set
    /// bits k of i.
    pub fn reconstruct(p: &[X]) -> Vec<X> {
        let mut v = Vec::with_capacity(1 << p.len());
        v.push(ONE);
        for x in p {
            for i in 0..v.len() {
                let y = mul(&v[i], x);
                v.push(y)
            }
        }
        v
    }
    /// f(x) = sum_i f_i x^i for x in the base field (Horner).
    pub fn eval_base(f: &[X], x: u64) -> X {
        let mut acc = ZERO;
        for c in f.iter().rev() {
            acc = add(&super::emul_base(&acc, x), c);
        }
        acc
    }
    /// f(x) for x in the extension (Horner).
    pub fn eval(f: &[X], x: &X) -> X {
        let mut acc = ZERO;
        for c in f.iter().rev() {
            acc = add(&mul(&acc, x), c);
        }
        acc
    }
    /// dot(a, b) with one reduction per coefficient.
    pub fn dot(a: &[X], b: &[X]) -> X {
        assert_eq!(a.len(), b.len());
        let mut s = super::Dot::<D>::default();
        for (x, y) in a.iter().zip(b) {
            s.mac(x, y);
        }
        s.get::<W>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::E;
    fn sample(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        match *seed & 7 {
            0 => 0,
            1 => 1,
            2 => P - 1,
            3 => P - 2,
            4 => EPS,
            5 => EPS + 1,
            _ => *seed % P,
        }
    }
    // Schoolbook arithmetic with u128 % p, independent of both backends.
    fn slow_mul(a: u64, b: u64) -> u64 {
        ((a as u128 * b as u128) % P as u128) as u64
    }
    fn slow_add(a: u64, b: u64) -> u64 {
        ((a as u128 + b as u128) % P as u128) as u64
    }
    fn slow_ext<const D: usize>(a: &[u64; D], b: &[u64; D], w: u64) -> [u64; D] {
        let mut c = [0u64; D];
        for i in 0..D {
            for j in 0..D {
                let t = slow_mul(a[i], b[j]);
                let (k, t) = if i + j < D {
                    (i + j, t)
                } else {
                    (i + j - D, slow_mul(t, w))
                };
                c[k] = slow_add(c[k], t);
            }
        }
        c
    }

    #[test]
    fn base_and_ext_match_arkworks() {
        let mut s = 0x9e3779b97f4a7c15u64;
        for _ in 0..20000 {
            let a = sample(&mut s);
            let b = sample(&mut s);
            assert_eq!(add(a, b), crate::add(a, b));
            assert_eq!(sub(a, b), crate::sub(a, b));
            assert_eq!(mul(a, b), crate::mul(a, b));
            assert_eq!(neg(a), crate::sub(0, a));
            let raw = s;
            assert_eq!(canonical(raw), (raw as u128 % P as u128) as u64);
            let u: [u64; ext::D] = std::array::from_fn(|_| sample(&mut s));
            let v: [u64; ext::D] = std::array::from_fn(|_| sample(&mut s));
            let (eu, ev) = (ext::to(u), ext::to(v));
            assert_eq!(ext::mul(&u, &v), ext::of(eu * ev));
            assert_eq!(ext::add(&u, &v), ext::of(eu + ev));
            assert_eq!(ext::sub(&u, &v), ext::of(eu - ev));
            assert_eq!(eneg(&u), ext::of(-eu));
            assert_eq!(emul_base(&u, a), ext::of(eu * a));
            let mut o = [Acc::default(); ext::D];
            emac_wrapped(&mut o, &u, &v, &ext::wrap(&v));
            assert_eq!(get(&o), ext::of(eu * ev));
        }
    }

    #[test]
    fn long_accumulations_at_the_top_of_the_range() {
        let mut acc = Acc::default();
        let mut want = 0u64;
        for i in 0..100000u64 {
            let a = P - 1 - (i % 3);
            let b = P - 1 - (i % 5);
            acc.mac(a, b);
            want = crate::add(want, crate::mul(a, b));
        }
        assert!(acc.over > 0);
        assert_eq!(acc.get(), want);
        // Non-canonical operands below 2^64 are reduced exactly.
        let mut acc = Acc::new(u64::MAX);
        acc.mac(u64::MAX, u64::MAX);
        let want = (u64::MAX as u128 % P as u128 + (u64::MAX as u128 * u64::MAX as u128) % P as u128)
            % P as u128;
        assert_eq!(acc.get() as u128, want);
        let mut s = 7u64;
        let mut dot = Dot::<{ ext::D }>::default();
        let mut ext = AccE::<{ ext::D }>::default();
        let (mut e, mut f) = (E::ZERO, E::ZERO);
        for _ in 0..5000 {
            let u: [u64; ext::D] = std::array::from_fn(|_| sample(&mut s));
            let v: [u64; ext::D] = std::array::from_fn(|_| sample(&mut s));
            let x = sample(&mut s);
            dot.mac(&u, &v);
            ext.mac(&u, x);
            e += ext::to(u) * ext::to(v);
            f += ext::to(u) * x;
        }
        assert_eq!(dot.get::<7>(), ext::of(e));
        assert_eq!(ext.get(), ext::of(f));
        let mut half = Dot::<{ ext::D }>::default();
        half.merge(&dot);
        half.merge(&dot);
        assert_eq!(half.get::<7>(), ext::of(e + e));
    }

    #[test]
    fn cubic_and_quartic_match_schoolbook() {
        let mut s = 0x1234_5678_9abc_def1u64;
        for _ in 0..20000 {
            let u: [u64; 3] = std::array::from_fn(|_| sample(&mut s));
            let v: [u64; 3] = std::array::from_fn(|_| sample(&mut s));
            assert_eq!(emul::<3, 7>(&u, &v), slow_ext(&u, &v, 7));
            assert_eq!(emul::<3, 2>(&u, &v), slow_ext(&u, &v, 2));
            let mut o = [Acc::default(); 3];
            emac_wrapped(&mut o, &u, &v, &wrap::<3, 7>(&v));
            assert_eq!(get(&o), slow_ext(&u, &v, 7));
            let u: [u64; 4] = std::array::from_fn(|_| sample(&mut s));
            let v: [u64; 4] = std::array::from_fn(|_| sample(&mut s));
            assert_eq!(emul::<4, 7>(&u, &v), slow_ext(&u, &v, 7));
        }
    }

    #[test]
    fn ext_basis_and_dot_match_field() {
        let mut s = 99u64;
        for n in 0..10 {
            let bits: Vec<[u64; ext::D]> = (0..n)
                .map(|_| std::array::from_fn(|_| sample(&mut s)))
                .collect();
            let want = crate::basis(&ext::back(&bits));
            let got = ext::basis(&bits);
            assert_eq!(ext::back(&got), want);
            let other: Vec<E> = (0..got.len())
                .map(|i| ext::to(std::array::from_fn(|k| [i as u64, P - 1, 3, i as u64 * 9][k])))
                .collect();
            assert_eq!(
                ext::to(ext::dot(&got, &ext::vec(&other))),
                crate::dot(&want, &other)
            );
        }
    }
}
