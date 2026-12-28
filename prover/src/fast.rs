//! Sparse row and transpose indices on canonical words (gl.rs), built once
//! outside the prover and verifier timers.
//!
//! Evaluation keeps linear and square edges apart, squares each used input
//! once, and reduces each output once (delayed reduction, as in the C++
//! reference's fast_layer.hpp). The transpose sums of `scatter` likewise
//! reduce each input coefficient once. Results are canonical words, equal
//! to the arkworks evaluation kept in the tests below as the reference.
use crate::gl::{self, ext, Acc, AccE};
#[cfg(feature = "avx512")]
use crate::simd::{self, Edges, Packed};
use crate::E;

#[derive(Debug, Clone, Default)]
struct Sparse {
    offsets: Vec<u32>,
    entries: Vec<(u32, u64)>,
}
impl Sparse {
    #[inline(always)]
    fn row(&self, j: usize) -> &[(u32, u64)] {
        &self.entries[self.offsets[j] as usize..self.offsets[j + 1] as usize]
    }
}

#[cfg(not(feature = "avx512"))]
#[derive(Clone, Debug, Default)]
pub struct Compiled {
    input: usize,
    bias: Vec<u64>,
    linear: Sparse,
    square: Sparse,
    // Inputs with at least one square coefficient.
    squared: Vec<u32>,
    // Per input: (output, linear, square) with canonical coefficients.
    transpose_offsets: Vec<u32>,
    transpose: Vec<(u32, u64, u64)>,
}

#[cfg(feature = "avx512")]
#[derive(Clone, Debug, Default)]
pub struct Compiled {
    input: usize,
    bias: Vec<u64>,
    linear: Sparse,
    square: Sparse,
    // Inputs with at least one square coefficient.
    squared: Vec<u32>,
    // Per input: (output, linear, square) with canonical coefficients.
    transpose_offsets: Vec<u32>,
    transpose: Vec<(u32, u64, u64)>,
    // For the packed evaluation: the inputs with a linear coefficient, the
    // constant of each output when those are shifted, and the most edges of
    // an output.
    shifted: Vec<u32>,
    constant: Vec<u64>,
    longest: usize,
}
#[cfg(feature = "avx512")]
/// Working storage of run_batch.
#[derive(Clone, Debug, Default)]
pub struct BatchScratch<const R: usize> {
    squares: Vec<[u64; R]>,
    // Packed evaluation: the inputs, then the squares, of 2^40 or more.
    big: Vec<bool>,
}
impl Compiled {
    #[cfg(not(feature = "avx512"))]
    pub fn new(input: usize, bias: &[u64], offset: &[usize], edges: &[(usize, u64, u64)]) -> Self {
        let output = bias.len();
        assert!(input <= 1 << 30 && output <= 1 << 30 && input > 0 && output > 0);
        assert!(edges.len() < u32::MAX as usize);
        assert_eq!(offset.len(), output + 1);
        assert_eq!(offset[0], 0);
        assert_eq!(offset[output], edges.len());
        let mut c = Self {
            input,
            bias: bias.iter().map(|&b| gl::canonical(b)).collect(),
            linear: Sparse {
                offsets: vec![0],
                entries: vec![],
            },
            square: Sparse {
                offsets: vec![0],
                entries: vec![],
            },
            squared: vec![],
            transpose_offsets: vec![],
            transpose: vec![],
        };
        let mut cols = vec![0u32; input + 1];
        let mut used = vec![false; input];
        for j in 0..output {
            let row = &edges[offset[j]..offset[j + 1]];
            assert!(row.windows(2).all(|w| w[0].0 < w[1].0));
            for &(i, x, y) in row {
                assert!(i < input);
                cols[i] += 1;
                let (x, y) = (gl::canonical(x), gl::canonical(y));
                if x != 0 {
                    c.linear.entries.push((i as u32, x));
                }
                if y != 0 {
                    c.square.entries.push((i as u32, y));
                    used[i] = true;
                }
            }
            c.linear.offsets.push(c.linear.entries.len() as u32);
            c.square.offsets.push(c.square.entries.len() as u32);
        }
        c.squared = (0..input as u32).filter(|&i| used[i as usize]).collect();
        let mut total = 0;
        for k in &mut cols {
            total += *k;
            *k = total;
        }
        let mut rev = vec![(0u32, 0u64, 0u64); edges.len()];
        for j in (0..output).rev() {
            for &(i, x, y) in &edges[offset[j]..offset[j + 1]] {
                cols[i] -= 1;
                rev[cols[i] as usize] = (j as u32, gl::canonical(x), gl::canonical(y));
            }
        }
        c.transpose_offsets = cols;
        c.transpose = rev;
        c
    }
    #[cfg(feature = "avx512")]
    pub fn new(input: usize, bias: &[u64], offset: &[usize], edges: &[(usize, u64, u64)]) -> Self {
        let output = bias.len();
        assert!(input <= 1 << 30 && output <= 1 << 30 && input > 0 && output > 0);
        assert!(edges.len() < u32::MAX as usize);
        assert_eq!(offset.len(), output + 1);
        assert_eq!(offset[0], 0);
        assert_eq!(offset[output], edges.len());
        let mut c = Self {
            input,
            bias: bias.iter().map(|&b| gl::canonical(b)).collect(),
            linear: Sparse {
                offsets: vec![0],
                entries: vec![],
            },
            square: Sparse {
                offsets: vec![0],
                entries: vec![],
            },
            squared: vec![],
            transpose_offsets: vec![],
            transpose: vec![],
            shifted: vec![],
            constant: vec![],
            longest: 0,
        };
        let mut cols = vec![0u32; input + 1];
        let mut used = vec![false; input];
        let mut shifted = vec![false; input];
        for j in 0..output {
            let row = &edges[offset[j]..offset[j + 1]];
            assert!(row.windows(2).all(|w| w[0].0 < w[1].0));
            for &(i, x, y) in row {
                assert!(i < input);
                cols[i] += 1;
                let (x, y) = (gl::canonical(x), gl::canonical(y));
                if x != 0 {
                    c.linear.entries.push((i as u32, x));
                    shifted[i] = true;
                }
                if y != 0 {
                    c.square.entries.push((i as u32, y));
                    used[i] = true;
                }
            }
            c.linear.offsets.push(c.linear.entries.len() as u32);
            c.square.offsets.push(c.square.entries.len() as u32);
            let (linear, square) = (c.linear.row(j), c.square.row(j));
            c.constant.push(simd::layer_constant(c.bias[j], linear));
            c.longest = c.longest.max(linear.len() + square.len());
        }
        c.squared = (0..input as u32).filter(|&i| used[i as usize]).collect();
        c.shifted = (0..input as u32).filter(|&i| shifted[i as usize]).collect();
        let mut total = 0;
        for k in &mut cols {
            total += *k;
            *k = total;
        }
        let mut rev = vec![(0u32, 0u64, 0u64); edges.len()];
        for j in (0..output).rev() {
            for &(i, x, y) in &edges[offset[j]..offset[j + 1]] {
                cols[i] -= 1;
                rev[cols[i] as usize] = (j as u32, gl::canonical(x), gl::canonical(y));
            }
        }
        c.transpose_offsets = cols;
        c.transpose = rev;
        c
    }
    /// Sum of the transpose rows weighted by `out`, as canonical words:
    /// (sum_j out_j bias_j, b, d) with b_i = sum_j out_j x_ji and
    /// d_i = sum_j out_j y_ji.
    pub fn scatter_words(&self, out: &[ext::X]) -> (ext::X, Vec<ext::X>, Vec<ext::X>) {
        #[cfg(feature = "meter")]
        crate::meter::count(&crate::meter::SCATTER);
        assert_eq!(out.len(), self.bias.len());
        let mut bias = AccE::<{ ext::D }>::default();
        for (o, &c) in out.iter().zip(&self.bias) {
            bias.mac(o, c);
        }
        let mut b = Vec::with_capacity(self.input);
        let mut d = Vec::with_capacity(self.input);
        for w in self.transpose_offsets.windows(2) {
            let mut l = AccE::<{ ext::D }>::default();
            let mut q = AccE::<{ ext::D }>::default();
            for &(j, x, y) in &self.transpose[w[0] as usize..w[1] as usize] {
                let o = &out[j as usize];
                l.mac(o, x);
                q.mac(o, y);
            }
            b.push(l.get());
            d.push(q.get());
        }
        (bias.get(), b, d)
    }
    pub fn scatter(&self, out: &[E]) -> (E, Vec<E>, Vec<E>) {
        let (c, b, d) = self.scatter_words(&ext::vec(out));
        (ext::to(c), ext::back(&b), ext::back(&d))
    }
    #[cfg(not(feature = "avx512"))]
    /// run on R rows at once, stored interleaved: x[i][r] is input i of
    /// row r. Each edge is read once for the R rows. Same words as run.
    #[inline]
    pub fn run_batch<const R: usize>(
        &self,
        x: &[[u64; R]],
        out: &mut [[u64; R]],
        scratch: &mut Vec<[u64; R]>,
    ) {
        let x = &x[..self.input];
        scratch.resize(self.input, [0; R]);
        for &i in &self.squared {
            let v = &x[i as usize];
            scratch[i as usize] = std::array::from_fn(|r| gl::mul(v[r], v[r]));
        }
        let sq = &scratch[..];
        for (j, (y, &bias)) in out[..self.bias.len()].iter_mut().zip(&self.bias).enumerate() {
            let mut acc = [Acc::new(bias); R];
            for &(i, c) in self.linear.row(j) {
                let v = &x[i as usize];
                for r in 0..R {
                    acc[r].mac(c, v[r]);
                }
            }
            for &(i, c) in self.square.row(j) {
                let v = &sq[i as usize];
                for r in 0..R {
                    acc[r].mac(c, v[r]);
                }
            }
            *y = std::array::from_fn(|r| acc[r].get());
        }
    }
    #[cfg(feature = "avx512")]
    /// run on R rows at once, stored interleaved: x[i][r] is input i of
    /// row r. Each edge is read once for the R rows. Same words as run.
    /// Batches of eight take the packed kernels if the CPU has them; these
    /// use x as working storage, so its content is lost.
    #[inline]
    pub fn run_batch<const R: usize>(
        &self,
        x: &mut [[u64; R]],
        out: &mut [[u64; R]],
        scratch: &mut BatchScratch<R>,
    ) {
        if R == 8 {
            if let Some(k) = simd::kernels().filter(|_| self.longest <= simd::BLOCK) {
                return self.run_packed(k, x, out, scratch);
            }
        }
        let x = &x[..self.input];
        let scratch = &mut scratch.squares;
        scratch.resize(self.input, [0; R]);
        for &i in &self.squared {
            let v = &x[i as usize];
            scratch[i as usize] = std::array::from_fn(|r| gl::mul(v[r], v[r]));
        }
        let sq = &scratch[..];
        for (j, (y, &bias)) in out[..self.bias.len()].iter_mut().zip(&self.bias).enumerate() {
            let mut acc = [Acc::new(bias); R];
            for &(i, c) in self.linear.row(j) {
                let v = &x[i as usize];
                for r in 0..R {
                    acc[r].mac(c, v[r]);
                }
            }
            for &(i, c) in self.square.row(j) {
                let v = &sq[i as usize];
                for r in 0..R {
                    acc[r].mac(c, v[r]);
                }
            }
            *y = std::array::from_fn(|r| acc[r].get());
        }
    }
    #[cfg(feature = "avx512")]
    // run_batch for R = 8 on the packed kernels.
    fn run_packed<K: Packed, const R: usize>(
        &self,
        k: K,
        x: &mut [[u64; R]],
        out: &mut [[u64; R]],
        scratch: &mut BatchScratch<R>,
    ) {
        let m = self.input;
        if scratch.big.len() < 2 * m {
            scratch.big.resize(2 * m, false);
        }
        // One more entry, so that the squares can start on a cache line.
        if scratch.squares.len() < m + 1 {
            scratch.squares.resize(m + 1, [0; R]);
        }
        let squares = scratch.squares.as_flattened_mut();
        let skip = squares.as_ptr().align_offset(64).min(7);
        let edges = Edges {
            constant: &self.constant,
            shifted: &self.shifted,
            squared: &self.squared,
            linear: (&self.linear.offsets, &self.linear.entries),
            square: (&self.square.offsets, &self.square.entries),
        };
        k.layer(
            &edges,
            x[..m].as_flattened_mut().as_chunks_mut().0,
            out[..self.bias.len()].as_flattened_mut().as_chunks_mut().0,
            squares[skip..][..8 * m].as_chunks_mut().0,
            &mut scratch.big[..2 * m],
        );
    }
    /// Evaluate the layer on x (any u64 words; read modulo p) into out.
    /// The scratch vector holds the squares of the inputs.
    #[inline]
    pub fn run(&self, x: &[u64], out: &mut [u64], scratch: &mut Vec<u64>) {
        #[cfg(feature = "meter")]
        crate::meter::count(&crate::meter::RUN);
        let x = &x[..self.input];
        scratch.resize(self.input, 0);
        for &i in &self.squared {
            let v = x[i as usize];
            scratch[i as usize] = gl::mul(v, v);
        }
        let sq = &scratch[..];
        for (j, (y, &bias)) in out[..self.bias.len()].iter_mut().zip(&self.bias).enumerate() {
            let mut acc = Acc::new(bias);
            for &(i, c) in self.linear.row(j) {
                acc.mac(c, x[i as usize]);
            }
            for &(i, c) in self.square.row(j) {
                acc.mac(c, sq[i as usize]);
            }
            *y = acc.get();
        }
    }
}

#[cfg(test)]
pub(crate) mod reference {
    //! The arkworks evaluator and transpose that fast.rs replaced; the
    //! tests compare every result with it.
    use crate::field::{word, Base};
    use crate::E;
    type Entry = (usize, Base, Base);
    pub struct Compiled {
        bias: Vec<Base>,
        forward: Vec<Vec<Entry>>,
        transpose: Vec<Vec<Entry>>,
    }
    impl Compiled {
        pub fn new(input: usize, bias: &[u64], offset: &[usize], edges: &[(usize, u64, u64)]) -> Self {
            let output = bias.len();
            let mut forward = vec![];
            let mut transpose = vec![vec![]; input];
            for j in 0..output {
                let mut row = vec![];
                for &(i, x, y) in &edges[offset[j]..offset[j + 1]] {
                    row.push((i, Base::from(x), Base::from(y)));
                    transpose[i].push((j, Base::from(x), Base::from(y)));
                }
                forward.push(row);
            }
            Self {
                bias: bias.iter().copied().map(Base::from).collect(),
                forward,
                transpose,
            }
        }
        pub fn scatter(&self, out: &[E]) -> (E, Vec<E>, Vec<E>) {
            let bias = out.iter().zip(&self.bias).map(|(&e, &c)| e * c).sum();
            let mut b = vec![];
            let mut d = vec![];
            for row in &self.transpose {
                let mut l = E::ZERO;
                let mut q = E::ZERO;
                for &(j, x, y) in row {
                    l += out[j] * x;
                    q += out[j] * y;
                }
                b.push(l);
                d.push(q);
            }
            (bias, b, d)
        }
        pub fn run(&self, x: &[u64], out: &mut [u64]) {
            for (j, row) in self.forward.iter().enumerate() {
                let mut a = self.bias[j];
                for &(i, b, d) in row {
                    let v = Base::from(x[i]);
                    a += v * b + v * v * d;
                }
                out[j] = word(a);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{add, mul, MOD};
    #[cfg(not(feature = "avx512"))]
    #[test]
    fn transpose_and_forward() {
        let mut state = 0xa4757u64;
        let mut sample = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            match state & 7 {
                0 => 0,
                1 => 1,
                2 => MOD - 1,
                3 => MOD - 2,
                _ => state % MOD,
            }
        };
        let mut scratch = Vec::new();
        for (m, n) in [
            (1, 1),
            (4, 4),
            (4, 1024),
            (1024, 4),
            (128, 128),
            (4096, 1),
            (1, 4096),
        ] {
            for kind in 0..6 {
                let input: Vec<_> = (0..m).map(|_| sample()).collect();
                let z: Vec<_> = (0..n)
                    .map(|_| E::from_coeffs(std::array::from_fn(|_| sample())))
                    .collect();
                let mut bias = vec![];
                let mut offsets = vec![0];
                let mut edges = vec![];
                let mut linear = vec![E::ZERO; m];
                let mut quadratic = vec![E::ZERO; m];
                let mut constant = E::ZERO;
                let mut outputs = vec![];
                for (j, &weight) in z.iter().enumerate() {
                    let mut v = sample();
                    bias.push(v);
                    constant += weight * v;
                    for (i, &x) in input.iter().enumerate() {
                        if kind == 0
                            || kind == 1 && i != j % m
                            || kind == 2 && (i + j) % m >= 4
                            || kind == 3 && sample() & 3 != 0
                        {
                            continue;
                        }
                        let mut b = sample();
                        let mut d = sample();
                        // Kind 5: pure linear and pure square edges.
                        if kind == 5 {
                            if (i + j) % 2 == 0 {
                                b = 0
                            } else {
                                d = 0
                            }
                        }
                        edges.push((i, b, d));
                        linear[i] += weight * b;
                        quadratic[i] += weight * d;
                        v = add(v, mul(x, add(b, mul(x, d))));
                    }
                    offsets.push(edges.len());
                    outputs.push(v);
                }
                let c = Compiled::new(m, &bias, &offsets, &edges);
                let r = reference::Compiled::new(m, &bias, &offsets, &edges);
                let mut actual = vec![u64::MAX; n + 1];
                c.run(&input, &mut actual, &mut scratch);
                assert_eq!(actual[n], u64::MAX);
                assert_eq!(&actual[..n], outputs);
                let mut old = vec![0; n];
                r.run(&input, &mut old);
                assert_eq!(old, outputs);
                assert_eq!(c.scatter(&z), (constant, linear, quadratic));
                assert_eq!(c.scatter(&z), r.scatter(&z));
                // Non-canonical inputs below 2^64 are read modulo p.
                let shifted: Vec<u64> = input
                    .iter()
                    .map(|&x| if x < u64::MAX - MOD { x + MOD } else { x })
                    .collect();
                c.run(&shifted, &mut actual, &mut scratch);
                assert_eq!(&actual[..n], outputs);
            }
        }
    }
    #[cfg(feature = "avx512")]
    #[test]
    fn transpose_and_forward() {
        let mut state = 0xa4757u64;
        let mut sample = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            match state & 7 {
                0 => 0,
                1 => 1,
                2 => MOD - 1,
                3 => MOD - 2,
                _ => state % MOD,
            }
        };
        let mut scratch = Vec::new();
        let mut batch_scratch = BatchScratch::default();
        for (m, n) in [
            (1, 1),
            (4, 4),
            (4, 1024),
            (1024, 4),
            (128, 128),
            (4096, 1),
            (1, 4096),
        ] {
            for kind in 0..6 {
                let input: Vec<_> = (0..m).map(|_| sample()).collect();
                let z: Vec<_> = (0..n)
                    .map(|_| E::from_coeffs(std::array::from_fn(|_| sample())))
                    .collect();
                let mut bias = vec![];
                let mut offsets = vec![0];
                let mut edges = vec![];
                let mut linear = vec![E::ZERO; m];
                let mut quadratic = vec![E::ZERO; m];
                let mut constant = E::ZERO;
                let mut outputs = vec![];
                for (j, &weight) in z.iter().enumerate() {
                    let mut v = sample();
                    bias.push(v);
                    constant += weight * v;
                    for (i, &x) in input.iter().enumerate() {
                        if kind == 0
                            || kind == 1 && i != j % m
                            || kind == 2 && (i + j) % m >= 4
                            || kind == 3 && sample() & 3 != 0
                        {
                            continue;
                        }
                        let mut b = sample();
                        let mut d = sample();
                        // Kind 5: pure linear and pure square edges.
                        if kind == 5 {
                            if (i + j) % 2 == 0 {
                                b = 0
                            } else {
                                d = 0
                            }
                        }
                        edges.push((i, b, d));
                        linear[i] += weight * b;
                        quadratic[i] += weight * d;
                        v = add(v, mul(x, add(b, mul(x, d))));
                    }
                    offsets.push(edges.len());
                    outputs.push(v);
                }
                let c = Compiled::new(m, &bias, &offsets, &edges);
                let r = reference::Compiled::new(m, &bias, &offsets, &edges);
                let mut actual = vec![u64::MAX; n + 1];
                c.run(&input, &mut actual, &mut scratch);
                assert_eq!(actual[n], u64::MAX);
                assert_eq!(&actual[..n], outputs);
                let mut old = vec![0; n];
                r.run(&input, &mut old);
                assert_eq!(old, outputs);
                assert_eq!(c.scatter(&z), (constant, linear, quadratic));
                assert_eq!(c.scatter(&z), r.scatter(&z));
                // Non-canonical inputs below 2^64 are read modulo p.
                let shifted: Vec<u64> = input
                    .iter()
                    .map(|&x| if x < u64::MAX - MOD { x + MOD } else { x })
                    .collect();
                c.run(&shifted, &mut actual, &mut scratch);
                assert_eq!(&actual[..n], outputs);
                // Eight different rows at once, the first the input above.
                let rows: Vec<[u64; 8]> = shifted
                    .iter()
                    .map(|&x| {
                        std::array::from_fn(|r| match r {
                            0 => x,
                            1 => x % 16,
                            2 => MOD - 1 - x % 16,
                            3 => (x >> 25).wrapping_sub(1 << 38) % MOD,
                            _ => x.rotate_left(r as u32),
                        })
                    })
                    .collect();
                let mut batch = vec![[u64::MAX; 8]; n + 1];
                c.run_batch::<8>(&mut rows.clone(), &mut batch, &mut batch_scratch);
                assert_eq!(batch[n], [u64::MAX; 8]);
                for r in 0..8 {
                    let row: Vec<u64> = rows.iter().map(|x| x[r]).collect();
                    c.run(&row, &mut actual, &mut scratch);
                    assert!((0..n).all(|j| batch[j][r] == actual[j]), "row {r}");
                }
            }
        }
    }
}
