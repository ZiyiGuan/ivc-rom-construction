//! Space-bounded wire sumcheck. Keep the low-bit folding weights in the
//! columns until the remaining pair matrix fits. Each pass computes one
//! message over *all* rows and columns before sampling its challenge.
use super::*;

const ZERO: Pair = (E::ZERO, E::ZERO);
const MAX_PAIRS: usize = 1 << 23; // 512 MiB, excluding the caller's raw input.

// After r extra challenges, each folded pair is the sum of a block of
// 2^r consecutive columns. Scaling each column by the next bit's weight
// makes the sum of two adjacent blocks equal to fold(left, right, z).
trait Columns: Sync {
    fn width(&self) -> usize;
    fn block(&self, row: usize, start: usize, size: usize) -> Pair;
    fn scale(&mut self, size: usize, z: E);
}

impl Columns for table::Prefix {
    fn width(&self) -> usize {
        self.halves.len()
    }

    #[inline]
    fn block(&self, row: usize, start: usize, size: usize) -> Pair {
        let keys = &self.keys[row * self.width() + start..][..size];
        let halves = &self.halves[start..][..size];
        let mut sum = ZERO;
        for (&key, p) in keys.iter().zip(halves) {
            let k = key as usize;
            sum = combine(sum, combine(p[0][k & 15], p[1][k >> 4]));
        }
        sum
    }

    fn scale(&mut self, size: usize, z: E) {
        self.halves.par_iter_mut().enumerate().for_each(|(i, p)| {
            let weight = if i & size == 0 { E::ONE - z } else { z };
            for pair in p.iter_mut().flatten() {
                pair.0 *= weight;
                pair.1 *= weight;
            }
        });
    }
}

struct Dense<'a> {
    raw: &'a [u64],
    // (a,b,d) represents the pair (a X, b + d X).
    coeffs: Vec<(E, E, E)>,
}

impl Columns for Dense<'_> {
    fn width(&self) -> usize {
        self.coeffs.len()
    }

    #[inline]
    fn block(&self, row: usize, start: usize, size: usize) -> Pair {
        let raw = &self.raw[row * self.width() + start..][..size];
        let coeffs = &self.coeffs[start..][..size];
        let mut sum = ZERO;
        for (&x, &(a, b, d)) in raw.iter().zip(coeffs) {
            let x = field::Base::from(x);
            sum.0 += a * x;
            sum.1 += b + d * x;
        }
        sum
    }

    fn scale(&mut self, size: usize, z: E) {
        for (i, (a, b, d)) in self.coeffs.iter_mut().enumerate() {
            let weight = if i & size == 0 { E::ONE - z } else { z };
            *a *= weight;
            *b *= weight;
            *d *= weight;
        }
    }
}

fn reduce<C: Columns>(
    (mut bits, mut cols, mut t): (Vec<E>, C, E),
    w: &[E],
    coins: &mut Coins,
    dst: &mut Vec<u8>,
    max_pairs: usize,
) -> (Vec<E>, Vec<Pair>, E) {
    let n = w.len();
    let mut stride = cols.width();
    let mut size = 1;
    while n * stride > max_pairs.max(n) {
        // Reuse about 512 KiB of small-alphabet tables across all rows.
        let tile = (256 / size).max(2).min(stride);
        let (c, l) = (0..stride / tile)
            .into_par_iter()
            .map(|k| {
                let mut total = ZERO;
                for (j, &weight) in w.iter().enumerate() {
                    let (mut c, mut l) = ZERO;
                    for i in (k * tile..(k + 1) * tile).step_by(2) {
                        let a = cols.block(j, i * size, size);
                        let b = cols.block(j, (i + 1) * size, size);
                        c += product(a);
                        l += leading(a, b);
                    }
                    total.0 += weight * c;
                    total.1 += weight * l;
                }
                total
            })
            .reduce(|| ZERO, combine);
        let z = message(coins, dst, 211, c, l);
        bits.push(z);
        t = wire_eval(t, z, c, l);
        cols.scale(size, z);
        size *= 2;
        stride /= 2;
    }
    let mut pairs = vec![ZERO; n * stride];
    pairs
        .par_chunks_exact_mut(stride)
        .enumerate()
        .for_each(|(j, row)| {
            for (i, pair) in row.iter_mut().enumerate() {
                *pair = cols.block(j, i * size, size);
            }
        });
    drop(cols);
    finish_wire((bits, pairs, t), w, coins, dst)
}

pub(super) fn prove(
    raw: &[u64],
    b: &[E],
    d: &[E],
    w: &[E],
    t: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
) -> (Vec<E>, Vec<Pair>, E) {
    limited(raw, b, d, w, t, coins, dst, MAX_PAIRS)
}

fn limited(
    raw: &[u64],
    b: &[E],
    d: &[E],
    w: &[E],
    t: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
    max_pairs: usize,
) -> (Vec<E>, Vec<Pair>, E) {
    assert!(b.len().is_power_of_two() && !w.is_empty());
    assert_eq!(b.len(), d.len());
    assert_eq!(raw.len(), b.len() * w.len());
    if let Some(prefix) = table::prefix(raw, b, d, w, t, coins, dst) {
        return reduce(prefix, w, coins, dst, max_pairs);
    }
    let coeffs = b.iter().zip(d).map(|(&b, &d)| (E::ONE, b, d)).collect();
    reduce((vec![], Dense { raw, coeffs }, t), w, coins, dst, max_pairs)
}

/// The arkworks dense schedule alone: the reference for fast.rs.
#[cfg(test)]
pub(super) fn limited_dense(
    raw: &[u64],
    b: &[E],
    d: &[E],
    w: &[E],
    t: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
    max_pairs: usize,
) -> (Vec<E>, Vec<Pair>, E) {
    let coeffs = b.iter().zip(d).map(|(&b, &d)| (E::ONE, b, d)).collect();
    reduce((vec![], Dense { raw, coeffs }, t), w, coins, dst, max_pairs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parity_under_small_pair_limits() {
        let mut seed = 0x83654729bb461234u64;
        let mut digit = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for (width, n) in [
            (1, 8),
            (2, 8),
            (4, 1024),
            (64, 1024),
            (1024, 32),
            (2048, 1024),
        ] {
            let mut raw: Vec<_> = (0..width * n).map(|_| digit() & 3).collect();
            let mut values = |l| {
                (0..l)
                    .map(|_| E::from_coeffs(std::array::from_fn(|_| digit())))
                    .collect::<Vec<_>>()
            };
            let (b, d, w) = (values(width), values(width), values(n));
            let run = |raw: &[u64], limit| {
                let mut coins = Coins::new(b"bounded wire parity");
                let mut dst = vec![42];
                let t = E::from(73);
                let result = if let Some(cap) = limit {
                    limited(raw, &b, &d, &w, t, &mut coins, &mut dst, cap)
                } else {
                    let first = first_wire(raw, &b, &d, &w, t, &mut coins, &mut dst);
                    finish_wire(first, &w, &mut coins, &mut dst)
                };
                (result, coins.state, dst)
            };
            let expected = run(&raw, None);
            assert_eq!(expected, run(&raw, Some(8 * n)));
            if width < 2048 {
                assert_eq!(expected, run(&raw, Some(n)));
                for x in &mut raw {
                    *x = digit() % MOD;
                }
                *raw.last_mut().unwrap() = MOD - 1;
                let expected = run(&raw, None);
                assert_eq!(expected, run(&raw, Some(3 * n)));
                assert_eq!(expected, run(&raw, Some(n)));
            }
        }
    }
}
