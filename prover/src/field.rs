//! arkworks fields with the existing proof's canonical coefficient order.
//! Write U = Z^2. The tower (U^2 = 7, Z^2 = U) represents
//! a+bZ+cZ²+dZ³ as (a+cU) + (b+dU)Z.
//!
//! With the cargo feature "cubic" the extension is instead the cubic
//! field F_p[U]/(U^3 - 7), arkworks Fp3 with a+bU+cU² stored as (a, b, c).
//! 7 generates F_p^* and p = 1 mod 3, so 7 is not a cube and U^3 - 7 is
//! irreducible. Elements are DEG canonical words in polynomial order, and
//! challenge scalars reduce the same two 256-bit cells modulo p^DEG.
//! The quartic build is the default and is unchanged.
use ark_ff::{
    AdditiveGroup, FftField, Field, Fp64, MontBackend, MontConfig, MontFp, PrimeField, Zero,
};
#[cfg(not(feature = "cubic"))]
use ark_ff::{Fp2, Fp2Config, Fp4, Fp4Config};
#[cfg(feature = "cubic")]
use ark_ff::{Fp3, Fp3Config};
use std::ops::*;

pub const MOD: u64 = 0xffffffff00000001;

/// Degree of the extension field over the base field.
#[cfg(not(feature = "cubic"))]
pub const DEG: usize = 4;
/// Degree of the extension field over the base field.
#[cfg(feature = "cubic")]
pub const DEG: usize = 3;
/// Bytes of one serialized extension element: DEG little-endian words.
pub const EXT_BYTES: usize = 8 * DEG;
/// Bits 16..24 of every statement header version word: zero for the
/// quartic field, so its words are unchanged, and DEG for any other field.
/// Each version word keeps one header layout.
pub const VERSION_FIELD: u64 = if DEG == 4 { 0 } else { (DEG as u64) << 16 };

#[derive(MontConfig)]
#[modulus = "18446744069414584321"]
#[generator = "7"]
pub(crate) struct Goldilocks;
pub(crate) type Base = Fp64<MontBackend<Goldilocks, 1>>;

#[cfg(feature = "cubic")]
pub(crate) struct Cubic;
#[cfg(feature = "cubic")]
impl Fp3Config for Cubic {
    type Fp = Base;
    const NONRESIDUE: Base = MontFp!("7");
    // 7^((p^i - 1)/3) and 7^(2(p^i - 1)/3) for i = 0,1,2: the cube roots
    // of unity 1, w = p - 2^32 and w^2 = 2^32 - 1.
    const FROBENIUS_COEFF_FP3_C1: &'static [Base] = &[
        MontFp!("1"),
        MontFp!("18446744065119617025"),
        MontFp!("4294967295"),
    ];
    const FROBENIUS_COEFF_FP3_C2: &'static [Base] = &[
        MontFp!("1"),
        MontFp!("4294967295"),
        MontFp!("18446744065119617025"),
    ];
    // Square roots only (never used by the protocol): p^3 - 1 = 2^32 t
    // with t odd, (t - 1)/2 in little-endian words, and 7^t, where 7 is a
    // quadratic non-residue of F_p and hence of F_{p^3}.
    const TWO_ADICITY: u32 = 32;
    const TRACE_MINUS_ONE_DIV_TWO: &'static [u64] =
        &[0x80000002fffffffe, 0x80000002fffffffc, 0x7ffffffe];
    const QUADRATIC_NONRESIDUE_TO_T: Fp3<Self> =
        Fp3::<Self>::new(MontFp!("3607031617444012685"), MontFp!("0"), MontFp!("0"));
}
#[cfg(feature = "cubic")]
type Extension = Fp3<Cubic>;
#[cfg(feature = "cubic")]
#[inline]
fn pack([a, b, c]: [Base; DEG]) -> Extension {
    Extension::new(a, b, c)
}
#[cfg(feature = "cubic")]
#[inline]
fn unpack(x: Extension) -> [Base; DEG] {
    [x.c0, x.c1, x.c2]
}

#[cfg(not(feature = "cubic"))]
struct Quadratic;
#[cfg(not(feature = "cubic"))]
impl Fp2Config for Quadratic {
    type Fp = Base;
    const NONRESIDUE: Base = MontFp!("7");
    const FROBENIUS_COEFF_FP2_C1: &'static [Base] = &[MontFp!("1"), MontFp!("-1")];
}
#[cfg(not(feature = "cubic"))]
type Pair = Fp2<Quadratic>;
#[cfg(not(feature = "cubic"))]
struct Quartic;
#[cfg(not(feature = "cubic"))]
impl Fp4Config for Quartic {
    type Fp2Config = Quadratic;
    const NONRESIDUE: Pair = Pair::new(MontFp!("0"), MontFp!("1"));
    // 7^((p^i - 1)/4), in order for i = 0,1,2,3.
    const FROBENIUS_COEFF_FP4_C1: &'static [Base] = &[
        MontFp!("1"),
        MontFp!("281474976710656"),
        MontFp!("-1"),
        MontFp!("-281474976710656"),
    ];
}
#[cfg(not(feature = "cubic"))]
type Extension = Fp4<Quartic>;
#[cfg(not(feature = "cubic"))]
#[inline]
fn pack([a, b, c, d]: [Base; DEG]) -> Extension {
    Extension::new(Pair::new(a, c), Pair::new(b, d))
}
#[cfg(not(feature = "cubic"))]
#[inline]
fn unpack(x: Extension) -> [Base; DEG] {
    [x.c0.c0, x.c1.c0, x.c0.c1, x.c1.c1]
}

#[inline]
pub(crate) fn word(x: Base) -> u64 {
    x.into_bigint().0[0]
}
#[inline]
pub fn add(x: u64, y: u64) -> u64 {
    word(Base::from(x) + Base::from(y))
}
#[inline]
pub fn sub(x: u64, y: u64) -> u64 {
    word(Base::from(x) - Base::from(y))
}
#[inline]
pub fn mul(x: u64, y: u64) -> u64 {
    word(Base::from(x) * Base::from(y))
}
pub fn power(x: u64, n: usize) -> u64 {
    word(Base::from(x).pow([n as u64]))
}
pub fn rootof(n: usize) -> u64 {
    assert!(n.is_power_of_two() && n <= 1 << 32);
    word(Base::get_root_of_unity(n as u64).unwrap())
}
pub fn lg(n: usize) -> usize {
    assert!(n.is_power_of_two());
    n.trailing_zeros() as usize
}

#[derive(Clone, Copy, Default, Debug, Eq, PartialEq)]
pub struct E(Extension);
impl E {
    pub const ZERO: Self = Self(Extension::ZERO);
    pub const ONE: Self = Self(Extension::ONE);
    /// Canonical words in polynomial order. Inputs are reduced modulo p;
    /// the proof reader rejects noncanonical words before this call.
    pub fn from_coeffs(coeffs: [u64; DEG]) -> Self {
        Self(pack(coeffs.map(Base::from)))
    }
    pub fn coeffs(self) -> [u64; DEG] {
        unpack(self.0).map(word)
    }
    pub fn pow(self, n: usize) -> Self {
        Self(self.0.pow([n as u64]))
    }
    pub fn sum_pow(mut self, mut n: usize) -> Self {
        let mut y = Self::ZERO;
        let mut u = Self::ONE;
        let mut a = Self::ONE;
        while n > 0 {
            if n & 1 != 0 {
                y += u * a;
                u *= self;
            }
            a += a * self;
            self *= self;
            n >>= 1;
        }
        y
    }
    pub fn inv(self) -> Self {
        Self(self.0.inverse().expect("inverse of zero"))
    }
    pub fn bytes(self) -> [u8; EXT_BYTES] {
        let mut b = [0; EXT_BYTES];
        for (chunk, x) in b.chunks_exact_mut(8).zip(self.coeffs()) {
            chunk.copy_from_slice(&x.to_le_bytes());
        }
        b
    }
}
impl Zero for E {
    fn zero() -> Self {
        Self::ZERO
    }
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
}
impl From<u64> for E {
    fn from(v: u64) -> Self {
        Self(Extension::from(v))
    }
}
impl Add for E {
    type Output = E;
    #[inline]
    fn add(self, b: Self) -> Self {
        Self(self.0 + b.0)
    }
}
impl Sub for E {
    type Output = E;
    #[inline]
    fn sub(self, b: Self) -> Self {
        Self(self.0 - b.0)
    }
}
impl Neg for E {
    type Output = E;
    #[inline]
    fn neg(self) -> Self {
        Self(-self.0)
    }
}
impl Mul for E {
    type Output = E;
    #[inline]
    fn mul(self, b: Self) -> Self {
        Self(self.0 * b.0)
    }
}
impl MulAssign<Base> for E {
    #[cfg(not(feature = "cubic"))]
    #[inline]
    fn mul_assign(&mut self, b: Base) {
        self.0.mul_by_fp(&b)
    }
    #[cfg(feature = "cubic")]
    #[inline]
    fn mul_assign(&mut self, b: Base) {
        self.0.mul_assign_by_fp(&b)
    }
}
impl Mul<Base> for E {
    type Output = E;
    #[inline]
    fn mul(mut self, b: Base) -> Self {
        self *= b;
        self
    }
}
impl Mul<u64> for E {
    type Output = E;
    #[inline]
    fn mul(self, b: u64) -> Self {
        self * Base::from(b)
    }
}
impl AddAssign for E {
    #[inline]
    fn add_assign(&mut self, b: Self) {
        self.0 += b.0
    }
}
impl SubAssign for E {
    #[inline]
    fn sub_assign(&mut self, b: Self) {
        self.0 -= b.0
    }
}
impl MulAssign for E {
    #[inline]
    fn mul_assign(&mut self, b: Self) {
        self.0 *= b.0
    }
}
impl std::iter::Sum for E {
    fn sum<I: Iterator<Item = Self>>(i: I) -> Self {
        i.fold(Self::ZERO, |x, y| x + y)
    }
}
pub fn geom(x: E, n: usize) -> Vec<E> {
    let mut a = E::ONE;
    (0..n)
        .map(|_| {
            let v = a;
            a *= x;
            v
        })
        .collect()
}
pub fn basis(bits: &[E]) -> Vec<E> {
    let mut out = Vec::with_capacity(1 << bits.len());
    out.push(E::ONE);
    for &x in bits {
        for i in 0..out.len() {
            let hi = out[i] * x;
            out[i] -= hi;
            out.push(hi)
        }
    }
    out
}
pub fn dot(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}
// Independent polynomial evaluator for the compressed round-message tests.
// The native grid runs over consecutive integers, not an FFT domain.
#[cfg(test)]
pub(crate) fn ark_polynomial(coeffs: &[E], point: E) -> E {
    use ark_poly::{univariate::DensePolynomial, DenseUVPolynomial, Polynomial};
    let poly = DensePolynomial::from_coefficients_vec(coeffs.iter().map(|a| a.0).collect());
    E(poly.evaluate(&point.0))
}

/// The first DEG of four coefficients, for degree-independent test fixtures.
/// With the quartic field this is from_coeffs itself.
#[doc(hidden)]
pub fn from_prefix(coeffs: [u64; 4]) -> E {
    E::from_coeffs(std::array::from_fn(|i| coeffs[i]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn multilinear_weights_match_arkworks() {
        use ark_poly::{DenseMultilinearExtension, Polynomial};
        let coin = |i: usize| from_prefix([i as u64 + 1, (i * i) as u64, 9, i as u64 * 7]);
        for n in 1..=12 {
            let table: Vec<_> = (0..1 << n).map(coin).collect();
            let poly = DenseMultilinearExtension::from_evaluations_vec(
                n,
                table.iter().map(|x| x.0).collect(),
            );
            for mut bits in [(0..n).map(coin).collect::<Vec<_>>(), vec![E::ONE; n]] {
                if n > 1 {
                    bits[1] = E::ZERO;
                }
                let point = bits.iter().map(|x| x.0).collect();
                assert_eq!(dot(&table, &basis(&bits)), E(poly.evaluate(&point)));
            }
        }
    }

    #[test]
    fn tower_basis_and_roots() {
        let z = from_prefix([0, 1, 0, 0]);
        assert_eq!(z.pow(DEG), E::from(7));
        let a = from_prefix([3, 7, MOD - 2, 94]);
        assert_eq!(a.coeffs()[..], [3, 7, MOD - 2, 94][..DEG]);
        let mut y = a;
        for i in 0..DEG {
            let mut v = a.0;
            v.frobenius_map_in_place(i);
            assert_eq!(E(v), y);
            y = y.pow(MOD as usize);
        }
        assert_eq!(a, y);
        for k in 0..=32 {
            assert_eq!(rootof(1 << k), power(7, (MOD as usize - 1) >> k));
        }
    }
    #[test]
    fn arithmetic() {
        let mut y = 3;
        let mut z = || {
            y = add(mul(y, y), 133);
            y
        };
        let mut cases = vec![0, 1, 2, MOD - 1, MOD - 2, 0xffffffff, 0xfffffffe, MOD / 2];
        cases.extend((0..256).map(|_| z()));
        for &i in &cases {
            for &j in &cases {
                let (a, b, p) = (i as u128, j as u128, MOD as u128);
                assert_eq!(add(i, j), ((a + b) % p) as u64);
                assert_eq!(sub(i, j), ((a + p - b) % p) as u64);
                assert_eq!(mul(i, j), ((a * b) % p) as u64);
            }
        }
        for &i in &cases {
            let x = from_prefix([i, z(), MOD - 1, z()]);
            let y = from_prefix([z(), i, z(), MOD - 2]);
            let mut check = [0u64; DEG];
            for a in 0..DEG {
                for b in 0..DEG {
                    let k = (a + b) % DEG;
                    let t = mul(x.coeffs()[a], y.coeffs()[b]);
                    check[k] = add(check[k], if a + b < DEG { t } else { mul(7, t) });
                }
            }
            assert_eq!((x * y).coeffs(), check);
            assert_eq!(x * x.inv(), E::ONE);
        }
    }

    // The square-root constants of the cubic configuration are never used
    // by the protocol. Check them anyway, since arkworks compiles them in.
    #[cfg(feature = "cubic")]
    #[test]
    fn cubic_constants() {
        let q = |x: u128| x % MOD as u128;
        let w = MOD - (1 << 32);
        assert_eq!(q(w as u128 * w as u128) as u64, (1u64 << 32) - 1);
        assert_eq!(power(w, 3), 1);
        assert_eq!(power(7, (MOD as usize - 1) / 3), w);
        let mut y = 0x1234_5678_9abc_def0;
        let mut next = || {
            y = add(mul(y, y), 1_000_003);
            y
        };
        for _ in 0..64 {
            let x = E::from_coeffs([next(), next(), next()]);
            let s = (x * x).0.sqrt().expect("squares have roots");
            assert!(E(s) == x || E(s) == -x);
            // 7 is a non-residue of F_p, so 7 x^2 is a non-square in F_{p^3}.
            assert!((x * x * E::from(7)).0.sqrt().is_none());
        }
    }

    // Pseudorandom element k, derived exactly as for the reference vectors.
    fn sample(k: usize) -> E {
        E::from_coeffs(std::array::from_fn(|i| {
            let h = crate::hash(format!("field sample {k} {i}").as_bytes());
            u64::from_le_bytes(h[..8].try_into().unwrap()) % MOD
        }))
    }

    // Edge coefficients as listed by the generator of the reference vectors:
    // 0, 1, 2, 7, p - 1, p - 2, then 2^32 - 1, 2^32, 2^63 and p - 2^32.
    const EDGE: [u64; 10] = [
        0,
        1,
        2,
        7,
        MOD - 1,
        MOD - 2,
        (1 << 32) - 1,
        1 << 32,
        1 << 63,
        MOD - (1 << 32),
    ];

    // Every element whose coefficients lie in `values`, in the grid order of
    // the reference vectors: the first coefficient varies slowest.
    fn grid(values: &[u64]) -> Vec<E> {
        let k = values.len();
        (0..k.pow(DEG as u32))
            .map(|i| {
                E::from_coeffs(std::array::from_fn(|j| {
                    values[i / k.pow((DEG - 1 - j) as u32) % k]
                }))
            })
            .collect()
    }

    fn digest(results: impl Iterator<Item = E>) -> String {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        for x in results {
            h.update(x.bytes());
        }
        h.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    // Axioms on edge and random elements, by the crate's own arithmetic.
    #[test]
    fn field_axioms() {
        let mut xs = grid(&EDGE[..3]);
        xs.extend(EDGE.iter().map(|&v| E::from_coeffs([v; DEG])));
        xs.extend((0..64).map(sample));
        for (i, &a) in xs.iter().enumerate() {
            let b = xs[(7 * i + 3) % xs.len()];
            let c = xs[(13 * i + 5) % xs.len()];
            assert_eq!(a + b, b + a);
            assert_eq!(a * b, b * a);
            assert_eq!((a + b) + c, a + (b + c));
            assert_eq!((a * b) * c, a * (b * c));
            assert_eq!(a * (b + c), a * b + a * c);
            assert_eq!(a + E::ZERO, a);
            assert_eq!(a * E::ONE, a);
            assert_eq!(a - a, E::ZERO);
            assert_eq!(a + (-a), E::ZERO);
            assert_eq!(a - b, a + (-b));
            assert_eq!(a * E::ZERO, E::ZERO);
            let mut m = a;
            m *= b;
            assert_eq!(m, a * b);
            if a != E::ZERO {
                assert_eq!(a * a.inv(), E::ONE);
                assert_eq!((a * b) * a.inv(), b);
            }
            // Base-field scalars act coefficientwise.
            for k in [0, 1, 7, MOD - 1, a.coeffs()[0]] {
                let expected: [u64; DEG] = a.coeffs().map(|x| mul(x, k));
                assert_eq!((a * k).coeffs(), expected);
                assert_eq!(a * k, a * E::from(k));
            }
            // Canonical words round-trip through the proof reader.
            let bytes = a.bytes();
            assert_eq!(bytes.len(), EXT_BYTES);
            let mut r = crate::Reader::new(&bytes);
            assert_eq!(r.ext().unwrap(), a);
            assert_eq!(r.left(), 0);
        }
        assert_eq!(E::from_coeffs(std::array::from_fn(|i| MOD + i as u64)), {
            E::from_coeffs(std::array::from_fn(|i| i as u64))
        });
    }

    // Against the big-integer reference vectors in tests/data/field{3,4}.txt.
    // Each build checks the file of its own degree.
    #[test]
    fn reference_vectors() {
        let text = if DEG == 3 {
            include_str!("../tests/data/field3.txt")
        } else {
            include_str!("../tests/data/field4.txt")
        };
        let mut lines = text.lines();
        assert_eq!(lines.next(), Some(format!("degree {DEG}").as_str()));
        let elem = |w: &[&str]| E::from_coeffs(std::array::from_fn(|i| w[i].parse().unwrap()));
        let mut counts = std::collections::BTreeMap::new();
        for line in lines {
            let w: Vec<&str> = line.split(' ').collect();
            let d = DEG;
            match w[0] {
                "grid" | "random" => {
                    // grid: all ordered pairs of grid elements (inverses of
                    // the nonzero ones); random: pairs (sample k, sample
                    // k + n) for k < n (inverses of the first entries).
                    let n: usize = w[2].parse().unwrap();
                    let (xs, ys) = if w[0] == "grid" {
                        let g = grid(&EDGE[..6]);
                        assert_eq!(g.len(), n);
                        (g.clone(), g)
                    } else {
                        (
                            (0..n).map(sample).collect(),
                            (n..2 * n).map(sample).collect(),
                        )
                    };
                    let pairs = || -> Box<dyn Iterator<Item = (E, E)> + '_> {
                        if w[0] == "grid" {
                            Box::new(xs.iter().flat_map(|&a| ys.iter().map(move |&b| (a, b))))
                        } else {
                            Box::new(xs.iter().copied().zip(ys.iter().copied()))
                        }
                    };
                    let got = match w[1] {
                        "mul" => digest(pairs().map(|(a, b)| a * b)),
                        "add" => digest(pairs().map(|(a, b)| a + b)),
                        "sub" => digest(pairs().map(|(a, b)| a - b)),
                        "inv" => digest(xs.iter().filter(|a| **a != E::ZERO).map(|a| a.inv())),
                        other => panic!("unknown operation {other}"),
                    };
                    assert_eq!(got, w[3], "{} {}", w[0], w[1]);
                }
                "mul" => assert_eq!(elem(&w[1..]) * elem(&w[1 + d..]), elem(&w[1 + 2 * d..])),
                "inv" => assert_eq!(elem(&w[1..]).inv(), elem(&w[1 + d..])),
                "frob" => {
                    let mut v = elem(&w[2..]).0;
                    v.frobenius_map_in_place(w[1].parse().unwrap());
                    assert_eq!(E(v), elem(&w[2 + d..]));
                }
                "pow" => {
                    let n: usize = w[1 + d].parse().unwrap();
                    assert_eq!(elem(&w[1..]).pow(n), elem(&w[2 + d..]));
                }
                "sumpow" => {
                    let n: usize = w[1 + d].parse().unwrap();
                    assert_eq!(elem(&w[1..]).sum_pow(n), elem(&w[2 + d..]));
                }
                "bytes" => {
                    let hex: String = elem(&w[1..])
                        .bytes()
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect();
                    assert_eq!(hex, w[1 + d]);
                }
                "base" => {
                    let k: u64 = w[1 + d].parse().unwrap();
                    assert_eq!(elem(&w[1..]) * k, elem(&w[2 + d..]));
                }
                "reduce" => {
                    let x: [u64; 8] = std::array::from_fn(|i| w[1 + i].parse().unwrap());
                    assert_eq!(crate::transcript::reduce_cells(x), elem(&w[9..]));
                }
                "scalar" => {
                    let state: Vec<u8> = (0..32)
                        .map(|i| u8::from_str_radix(&w[1][2 * i..2 * i + 2], 16).unwrap())
                        .collect();
                    let coins = crate::Coins {
                        state: state.try_into().unwrap(),
                    };
                    assert_eq!(coins.scalar(w[2].parse().unwrap()), elem(&w[3..]));
                }
                "read" => {
                    let data: Vec<u8> = (0..w[1].len() / 2)
                        .map(|i| u8::from_str_radix(&w[1][2 * i..2 * i + 2], 16).unwrap())
                        .collect();
                    let mut r = crate::Reader::new(&data);
                    match (r.ext(), w[2]) {
                        (Ok(x), "ok") => assert_eq!(x.bytes()[..], data[..]),
                        (Err(e), "err") => assert_eq!(e, "noncanonical word"),
                        (got, want) => panic!("read {}: {got:?}, expected {want}", w[1]),
                    }
                }
                other => panic!("unknown line {other}"),
            }
            *counts.entry(w[0]).or_insert(0) += 1;
        }
        // Every kind of check is present, so a truncated file cannot pass.
        for (kind, least) in [
            ("grid", 4),
            ("random", 4),
            ("mul", 3),
            ("inv", 3),
            ("frob", 8 * (DEG - 1)),
            ("pow", 8),
            ("sumpow", 8),
            ("bytes", 8),
            ("base", 8),
            ("reduce", 22),
            ("scalar", 12),
            ("read", 7),
        ] {
            assert_eq!(counts.get(kind).copied().unwrap_or(0), least, "{kind}");
        }
    }
}
