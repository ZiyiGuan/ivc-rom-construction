//! Reconstruct the original root and openings in stripes. Each raw leaf
//! still carries every block at the given position. No partial hash inputs
//! or streaming random-oracle interface are needed.
use super::*;
use crate::cut::{Rows, MARK};

#[cfg(not(feature = "avx512"))]
pub(crate) async fn raw_replayed<F: Fn(&[u64]) -> (Vec<u64>, Vec<u64>)>(
    rows: &Rows<'_, F>,
    stripes: usize,
    ids: &[usize],
    trees: Trees,
    clock: &mut Pace,
) -> Tree {
    let a = rows.plan;
    let h = a.n * a.g / a.l;
    // Keep b*l fixed. In bit-reversed heap order each old coset
    // splits into contiguous subtrees with exactly the same positions.
    let len = a.l / stripes;
    let cosets = a.b * stripes;
    // The node rule and raw identifier of the certificate (Trees::default
    // for the installed profiles: short tags, raw id 1).
    let mut tree = AnyStream::new(trees.rule, trees.raw_id, a.u, len, cosets, 8 * h, ids);
    let w = rootof(a.l * a.b);
    let tw = ntt::twiddles(len);
    // The coset's evaluations, one column of len words per block; leaf k
    // is word k of every column, in block order.
    let mut columns: Vec<Vec<u64>> = vec![Vec::new(); h];
    // Rows per block of L coefficients, and rows per range of the pass:
    // whole blocks, starting at checkpoints.
    let m = a.l / a.g;
    let span = m.max(MARK);
    let per = rayon::current_num_threads().max(1);
    for _ in 0..cosets {
        let shift = power(w, tree.next_shift());
        // Every point X in this subcoset satisfies X^len = shift^len.
        // Fold each L-coefficient polynomial modulo this relation before FFT:
        // coefficient e of a block goes to slot e mod len, times
        // ratio^(e div len).
        let ratio = power(shift, len);
        let weight = rows.costs.as_ref().map(|c| clock.set_weight(c.raw));
        let timer = rows.trace.start();
        rows.scan_ranges(
            clock,
            span,
            per,
            |_, range, _: &mut ()| {
                let mut out = vec![];
                let mut v = vec![0u64; len];
                let mut power_at = 1u64;
                for (t, row, _) in range {
                    let start = t * a.g;
                    if len >= a.g {
                        // One stretch of len slots per row.
                        let slot = start % len;
                        let dst = &mut v[slot..slot + a.g];
                        if power_at == 1 {
                            for (y, &x) in dst.iter_mut().zip(&row) {
                                *y = gl::add(*y, x);
                            }
                        } else {
                            for (y, &x) in dst.iter_mut().zip(&row) {
                                *y = gl::add(*y, gl::mul(power_at, x));
                            }
                        }
                        if slot + a.g == len {
                            power_at = gl::mul(power_at, ratio);
                        }
                    } else {
                        for (i, &x) in row.iter().enumerate() {
                            let slot = (start + i) % len;
                            v[slot] = gl::add(v[slot], gl::mul(power_at, x));
                            if slot + 1 == len {
                                power_at = gl::mul(power_at, ratio);
                            }
                        }
                    }
                    if (start + a.g) % a.l == 0 {
                        let y = ntt::coset_rows(len, 1, shift, &tw, |i, row| row[0] = v[i]);
                        out.push((start / a.l, y));
                        v.fill(0);
                        power_at = 1;
                    }
                }
                out
            },
            |_, blocks: Vec<(usize, Vec<u64>)>| {
                for (j, y) in blocks {
                    columns[j] = y;
                }
            },
        )
        .await;
        tree.push_coset_with(|k, leaf| {
            for (cell, col) in leaf.chunks_exact_mut(8).zip(&columns) {
                cell.copy_from_slice(&col[k].to_le_bytes());
            }
        });
        if let Some(w) = weight {
            let c = clock.set_weight(w);
            rows.trace.add("raw sweep row", timer, c * a.n);
        }
        for col in columns.iter_mut() {
            *col = Vec::new();
        }
    }
    tree.finish()
}

#[cfg(feature = "avx512")]
pub(crate) async fn raw_replayed<F: Fn(&[u64]) -> (Vec<u64>, Vec<u64>)>(
    rows: &Rows<'_, F>,
    stripes: usize,
    ids: &[usize],
    trees: Trees,
    clock: &mut Pace,
) -> Tree {
    let a = rows.plan;
    let h = a.n * a.g / a.l;
    // Keep b*l fixed. In bit-reversed heap order each old coset
    // splits into contiguous subtrees with exactly the same positions.
    let len = a.l / stripes;
    let cosets = a.b * stripes;
    // The node rule and raw identifier of the certificate (Trees::default
    // for the installed profiles: short tags, raw id 1).
    let mut tree = AnyStream::new(trees.rule, trees.raw_id, a.u, len, cosets, 8 * h, ids);
    let w = rootof(a.l * a.b);
    let tw = ntt::twiddles(len);
    // The coset's evaluations, one column of len words per block; leaf k
    // is word k of every column, in block order.
    let mut columns: Vec<Vec<u64>> = vec![Vec::new(); h];
    // Rows per block of L coefficients, and rows per range of the pass:
    // whole blocks, starting at checkpoints.
    let m = a.l / a.g;
    let span = m.max(MARK);
    let per = rayon::current_num_threads().max(1);
    for _ in 0..cosets {
        let shift = power(w, tree.next_shift());
        // Every point X in this subcoset satisfies X^len = shift^len.
        // Fold each L-coefficient polynomial modulo this relation before FFT:
        // coefficient e of a block goes to slot e mod len, times
        // ratio^(e div len).
        let ratio = power(shift, len);
        let weight = rows.costs.as_ref().map(|c| clock.set_weight(c.raw));
        let timer = rows.trace.start();
        rows.scan_ranges(
            clock,
            span,
            per,
            |_, range, _: &mut ()| {
                let mut out = vec![];
                let mut v = vec![0u64; len];
                let mut power_at = 1u64;
                for (t, row, _) in range {
                    let start = t * a.g;
                    if len >= a.g {
                        // One stretch of len slots per row.
                        let slot = start % len;
                        let dst = &mut v[slot..slot + a.g];
                        if power_at == 1 {
                            for (y, &x) in dst.iter_mut().zip(&row) {
                                *y = gl::add(*y, x);
                            }
                        } else {
                            ntt::add_scaled(dst, &row, power_at);
                        }
                        if slot + a.g == len {
                            power_at = gl::mul(power_at, ratio);
                        }
                    } else {
                        for (i, &x) in row.iter().enumerate() {
                            let slot = (start + i) % len;
                            v[slot] = gl::add(v[slot], gl::mul(power_at, x));
                            if slot + 1 == len {
                                power_at = gl::mul(power_at, ratio);
                            }
                        }
                    }
                    if (start + a.g) % a.l == 0 {
                        let y = ntt::coset_rows(len, 1, shift, &tw, &ntt::Blocks { words: &v, len });
                        out.push((start / a.l, y));
                        v.fill(0);
                        power_at = 1;
                    }
                }
                out
            },
            |_, blocks: Vec<(usize, Vec<u64>)>| {
                for (j, y) in blocks {
                    columns[j] = y;
                }
            },
        )
        .await;
        tree.push_coset_with(|k, leaf| {
            for (cell, col) in leaf.chunks_exact_mut(8).zip(&columns) {
                cell.copy_from_slice(&col[k].to_le_bytes());
            }
        });
        if let Some(w) = weight {
            let c = clock.set_weight(w);
            rows.trace.add("raw sweep row", timer, c * a.n);
        }
        for col in columns.iter_mut() {
            *col = Vec::new();
        }
    }
    tree.finish()
}

impl Pending {
    pub(crate) async fn finish_replayed<F: Fn(&[u64]) -> (Vec<u64>, Vec<u64>)>(
        mut self,
        rows: &Rows<'_, F>,
        stripes: usize,
        clock: &mut Pace,
    ) -> Vec<u8> {
        let a = rows.plan;
        assert!(self.phase == Phase::Summary && self.saved.is_none());
        let h = a.n * a.g / a.l;
        // Each block needs only four inner products to begin the sumcheck.
        // The weights of a row are a row factor times a column vector per
        // product (RankOne), so a row costs three length-g dot products.
        let (left, rank) = self.rank_weights(a);
        let cols: Vec<[gl::ext::X; 3]> = (0..a.g)
            .map(|j| [0, 1, 3].map(|k| ext::of(rank.cols[k][j])))
            .collect();
        let m = a.l / a.g;
        self.sums = vec![[E::ZERO; 4]; h];
        let weight = rows.costs.as_ref().map(|c| clock.set_weight(c.summary));
        let timer = rows.trace.start();
        rows.scan_fold(
            clock,
            |_, row, _, _: &mut ()| {
                let mut d = [gl::AccE::<{ ext::D }>::default(); 3];
                for (&x, c) in row.iter().zip(&cols) {
                    if x != 0 {
                        for k in 0..3 {
                            d[k].mac(&c[k], x);
                        }
                    }
                }
                d.map(|acc| ext::to(acc.get()))
            },
            |t, d: [E; 3]| {
                let sum = &mut self.sums[t / m];
                for (i, k) in [0, 1, 3].into_iter().enumerate() {
                    sum[k] += rank.rows[k][t % m] * d[i];
                }
            },
        )
        .await;
        drop(cols);
        self.fold_sums_rank(a, left, rank);
        if let Some(c) = &rows.costs {
            clock.set_weight(c.mix);
            rows.trace.add("summary row", timer, c.summary * a.n);
        }
        let timer = rows.trace.start();
        // Replay with all block challenges known. The reduced polynomial
        // is the only data needed through the last switch.
        rows.scan_fold(
            clock,
            |_, row, _, _: &mut ()| row.to_vec(),
            |t, row| {
                let start = t * a.g;
                let alpha = self.mix[start / a.l];
                for (&x, y) in row.iter().zip(&mut self.f[start % a.l..]) {
                    *y += alpha * x;
                }
            },
        )
        .await;
        if let (Some(c), Some(w)) = (&rows.costs, weight) {
            clock.set_weight(w);
            rows.trace.add("mix row", timer, c.mix * a.n);
        }
        self.mix = Vec::new();
        self.remaining -= 2 * h;
        let timer = rows.trace.start();
        self.start_level(a);
        while matches!(self.phase, Phase::SwitchRoot | Phase::SwitchOpen) {
            // One tick per coset; a batch of small cosets runs in the poll
            // of its last tick.
            let k = self.switch_batch(a);
            if let Some(c) = &rows.costs {
                // Bounded: each coset at its level's weight, plus the
                // evaluations and fold that follow the step completing a
                // first switched root or a switched opening.
                let root = self.phase == Phase::SwitchRoot;
                let level = if root { self.i } else { self.i - 1 };
                let mut ticks = k * c.switch[level];
                let done = self.offset + k == a.layers[level].expansion;
                if done && root && self.i == 0 {
                    ticks += c.fold[0];
                }
                if done && !root && self.i < a.layers.len() {
                    ticks += c.fold[self.i];
                }
                clock.charge(ticks).await;
            } else {
                for _ in 0..k {
                    clock.charge(1).await;
                }
            }
            self.advance_inner(a, None, k);
        }
        if let Some(c) = &rows.costs {
            let ticks = a.layers.iter().zip(&c.switch).map(|(s, w)| 2 * s.expansion * w).sum::<usize>()
                + c.fold.iter().sum::<usize>();
            rows.trace.add("switches", timer, ticks);
        }
        assert!(self.phase == Phase::RawOpen && self.remaining == a.b);
        let tree = raw_replayed(rows, stripes, &self.raw_ids, self.trees, clock).await;
        self.remaining -= a.b;
        self.finish_raw(a, tree);
        self.finish().1
    }
}
