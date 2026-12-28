//! First two wire sumchecks for values in 0..=3, as in the SHA-256 circuit.
//! For each four-wire block all rows with the same byte key have identical
//! polynomials through round two. Their weights can be summed once. The
//! transcript still contains two separate messages and two fresh challenges.
use super::*;

const ZERO: Pair = (E::ZERO, E::ZERO);
type Histogram = [E; 256];
type Halves = [[Pair; 16]; 2];

/// Whether prefix() below accepts this input: enough rows, whole blocks
/// of four wires and every value in 0..=3. The first row is checked on its
/// own first, so inputs with large values (the native SHA-256 layers) are
/// rejected without scanning or encoding the whole layer.
pub(super) fn applies(raw: &[u64], width: usize, rows: usize) -> bool {
    rows >= 1024
        && width >= 4
        && width % 4 == 0
        && raw[..width].iter().all(|&x| x <= 3)
        && raw.par_iter().all(|&x| x <= 3)
}

// Form one key per block, with the first wire in the least significant
// two bits. Check the entire input before sending anything.
fn encode(raw: &[u64]) -> Option<Vec<u8>> {
    let mut keys = vec![0; raw.len() / 4];
    let mask = keys
        .par_chunks_mut(4096)
        .zip_eq(raw.par_chunks(4 * 4096))
        .map(|(keys, raw)| {
            let mut mask = 0;
            for (key, x) in keys.iter_mut().zip(raw.chunks_exact(4)) {
                mask |= x[0] | x[1] | x[2] | x[3];
                *key = (x[0] | x[1] << 2 | x[2] << 4 | x[3] << 6) as u8;
            }
            mask
        })
        .reduce(|| 0, |a, b| a | b);
    (mask <= 3).then_some(keys)
}

// Keep each worker's group of 16 histograms local while scanning the rows.
// Every weight and histogram entry is an extension-field element.
fn histograms(keys: &[u8], w: &[E], stride: usize) -> Vec<Histogram> {
    let mut hist = vec![[E::ZERO; 256]; stride];
    hist.par_chunks_mut(16)
        .enumerate()
        .for_each(|(tile, group)| {
            for (row, &weight) in keys.chunks_exact(stride).zip(w) {
                for (h, &key) in group.iter_mut().zip(&row[tile * 16..]) {
                    h[key as usize] += weight;
                }
            }
        });
    hist
}

#[inline]
fn at(b: E, d: E, k: usize) -> Pair {
    (E::from(k as u64), b + d * (k as u64))
}

fn first(hist: &Histogram, b: &[E], d: &[E]) -> Pair {
    let mut marginals = [[E::ZERO; 16]; 2];
    for (key, &weight) in hist.iter().enumerate() {
        marginals[0][key & 15] += weight;
        marginals[1][key >> 4] += weight;
    }
    let (mut c, mut l) = ZERO;
    for (i, row) in marginals.iter().enumerate() {
        let j = 2 * i;
        for (key, &weight) in row.iter().enumerate() {
            let x = at(b[j], d[j], key & 3);
            let y = at(b[j + 1], d[j + 1], key >> 2);
            c += weight * product(x);
            l += weight * leading(x, y);
        }
    }
    (c, l)
}

fn second(hist: &Histogram, b: &[E], d: &[E], z: E, halves: &mut Halves) -> Pair {
    for (i, row) in halves.iter_mut().enumerate() {
        let j = 2 * i;
        for (key, entry) in row.iter_mut().enumerate() {
            let x = at(b[j], d[j], key & 3);
            let y = at(b[j + 1], d[j + 1], key >> 2);
            *entry = fold(x, y, z);
        }
    }
    let (mut c, mut l) = ZERO;
    let mut low = [E::ZERO; 16];
    for (key, &weight) in hist.iter().enumerate() {
        if weight != E::ZERO {
            low[key & 15] += weight;
            l += weight * leading(halves[0][key & 15], halves[1][key >> 4]);
        }
    }
    for (x, weight) in halves[0].iter().zip(low) {
        c += weight * product(*x);
    }
    (c, l)
}

/// The folded value at a key is a sum of two preweighted table entries.
/// Keep this representation available when expanding every row is too costly.
pub(super) struct Prefix {
    pub(super) keys: Vec<u8>,
    pub(super) halves: Vec<Halves>,
}

pub(super) fn prefix(
    raw: &[u64],
    b: &[E],
    d: &[E],
    w: &[E],
    t: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
) -> Option<(Vec<E>, Prefix, E)> {
    // The largest table has 256 possible keys per column. Require at
    // least four times this many rows to amortize its initialization.
    if w.len() < 1024 || b.len() < 4 || b.len() % 4 != 0 {
        return None;
    }
    let stride = b.len() / 4;
    let keys = encode(raw)?;
    let hist = histograms(&keys, w, stride);
    let (c, l) = hist
        .par_iter()
        .enumerate()
        .map(|(i, h)| first(h, &b[4 * i..], &d[4 * i..]))
        .reduce(|| ZERO, combine);
    let z = message(coins, dst, 211, c, l);
    let t = wire_eval(t, z, c, l);
    let mut halves = vec![[[ZERO; 16]; 2]; stride];
    let (c, l) = halves
        .par_iter_mut()
        .enumerate()
        .map(|(i, p)| second(&hist[i], &b[4 * i..], &d[4 * i..], z, p))
        .reduce(|| ZERO, combine);
    drop(hist);
    let y = message(coins, dst, 211, c, l);
    let t = wire_eval(t, y, c, l);

    // The second fold is (1-y)*low + y*high. Preweight its two
    // halves so only additions remain when expanding rows.
    halves.par_iter_mut().for_each(|p| {
        for (half, weight) in p.iter_mut().zip([E::ONE - y, y]) {
            for pair in half {
                pair.0 *= weight;
                pair.1 *= weight;
            }
        }
    });
    Some((vec![z, y], Prefix { keys, halves }, t))
}

pub(super) fn first_two(
    raw: &[u64],
    b: &[E],
    d: &[E],
    w: &[E],
    t: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
) -> Option<(Vec<E>, Vec<Pair>, E)> {
    let (bits, Prefix { keys, halves }, t) = prefix(raw, b, d, w, t, coins, dst)?;
    let stride = halves.len();
    let mut pairs = vec![ZERO; keys.len()];
    pairs
        .par_chunks_exact_mut(stride)
        .zip_eq(keys.par_chunks_exact(stride))
        .for_each(|(row, keys)| {
            for ((entry, &k), p) in row.iter_mut().zip(keys).zip(&halves) {
                let k = k as usize;
                *entry = combine(p[0][k & 15], p[1][k >> 4]);
            }
        });
    Some((bits, pairs, t))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    struct Inputs {
        raw: Vec<u64>,
        b: Vec<E>,
        d: Vec<E>,
        w: Vec<E>,
    }
    impl Inputs {
        fn new(width: usize, n: usize) -> Self {
            let mut seed = 0xd343b1b3b9f6u64;
            let mut digit = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let raw = (0..width * n).map(|_| digit() & 3).collect();
            let mut values = |l| {
                (0..l)
                    .map(|_| E::from_coeffs(std::array::from_fn(|_| digit())))
                    .collect()
            };
            Self {
                raw,
                b: values(width),
                d: values(width),
                w: values(n),
            }
        }
        #[cfg(not(feature = "avx512"))]
        fn run(&self, direct: bool) -> (Vec<u8>, Hash, Vec<E>, Vec<Pair>, E) {
            let Self { raw, b, d, w } = self;
            let mut coins = Coins::new(b"wire table parity");
            let mut dst = vec![42];
            let t = E::from(73);
            let (bits, pairs, target) = if direct {
                let start = first_wire(raw, b, d, w, t, &mut coins, &mut dst);
                finish_wire(start, w, &mut coins, &mut dst)
            } else {
                wire_prove(raw, b, d, w, t, &mut coins, &mut dst)
            };
            (dst, coins.state, bits, pairs, target)
        }
        #[cfg(feature = "avx512")]
        fn run(&self, direct: bool) -> (Vec<u8>, Hash, Vec<E>, Vec<Pair>, E) {
            let Self { raw, b, d, w } = self;
            let mut coins = Coins::new(b"wire table parity");
            let mut dst = vec![42];
            let t = E::from(73);
            let (bits, pairs, target) = if direct {
                let start = first_wire(raw, b, d, w, t, &mut coins, &mut dst);
                finish_wire(start, w, &mut coins, &mut dst)
            } else {
                wire_prove(raw, b, d, w, t, &mut coins, &mut dst, &mut vec![])
            };
            (dst, coins.state, bits, pairs, target)
        }
    }

    #[test]
    fn parity_and_fallback() {
        for (width, n) in [
            (1, 1024),
            (2, 1024),
            (4, 1024),
            (8, 2048),
            (64, 512),
            (128, 1024),
        ] {
            let mut x = Inputs::new(width, n);
            assert_eq!(x.run(true), x.run(false));
            if width >= 4 && n >= 1024 {
                let mut coins = Coins::new(&[]);
                assert!(
                    first_two(&x.raw, &x.b, &x.d, &x.w, E::ZERO, &mut coins, &mut vec![]).is_some()
                );
                x.w.fill(E::ZERO);
                x.w[0] = E::ONE;
                x.w[1] = -E::ONE;
                x.raw[..2 * width].fill(3);
                assert_eq!(x.run(true), x.run(false));
                x.w.fill(E::ONE);
                for bad in [4, 1 << 42, MOD - 1] {
                    *x.raw.last_mut().unwrap() = bad;
                    let state = coins.state;
                    let mut dst = Vec::new();
                    assert!(
                        first_two(&x.raw, &x.b, &x.d, &x.w, E::ZERO, &mut coins, &mut dst)
                            .is_none()
                    );
                    assert_eq!(state, coins.state);
                    assert!(dst.is_empty());
                    assert_eq!(x.run(true), x.run(false));
                }
            }
        }
    }

    #[test]
    #[ignore = "Four-thread native wire benchmark with a large reference table"]
    fn benchmark_4096x1024() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(|| {
            let x = Inputs::new(1024, 4096);
            let reference = x.run(true);
            let mut old = vec![];
            let mut new = vec![];
            for i in 0..5 {
                for direct in [i % 2 == 0, i % 2 != 0] {
                    let start = Instant::now();
                    let result = x.run(direct);
                    let ms = start.elapsed().as_secs_f64() * 1000.;
                    if direct {
                        old.push(ms)
                    } else {
                        new.push(ms)
                    }
                    assert_eq!(reference, result);
                }
            }
            old.sort_by(f64::total_cmp);
            new.sort_by(f64::total_cmp);
            eprintln!("4096 rows x 1024 wires, four workers, sorted milliseconds");
            eprintln!("direct {old:?}");
            eprintln!("table {new:?}");
            eprintln!("median speedup {:.2}x", old[2] / new[2]);
        });
    }
}
