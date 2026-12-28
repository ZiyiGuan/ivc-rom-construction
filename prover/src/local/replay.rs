//! Scan the trajectory once for each wire or time challenge. At no
//! point do we materialize an entire column of time weights.
use super::*;
use crate::cut::Rows;
use crate::field::Base;

// One coefficient of basis(bits), in least-significant-bit order.
fn weight(bits: &[E], index: usize) -> E {
    bits.iter().enumerate().fold(E::ONE, |a, (j, &z)| {
        a * if index >> j & 1 == 0 { E::ONE - z } else { z }
    })
}

const ZERO: Pair = (E::ZERO, E::ZERO);

// Recompute the layer input with two alternating row buffers.
#[derive(Default)]
pub(super) struct Scratch {
    v: Vec<u64>,
    y: Vec<u64>,
    scratch: Vec<u64>,
}
impl Scratch {
    pub(super) fn layer_input<'a>(&'a mut self, layers: &[Layer], row: &'a [u64]) -> &'a [u64] {
        if layers.is_empty() {
            return row;
        }
        self.v.clear();
        self.v.extend_from_slice(row);
        for l in layers {
            self.y.resize(l.output(), 0);
            l.fast.run(&self.v, &mut self.y, &mut self.scratch);
            std::mem::swap(&mut self.v, &mut self.y);
        }
        &self.v
    }
}

// For a fixed suffix, project X and B + D X separately. Both the
// B contribution and the coefficients multiplying X are row-independent.
struct Projection {
    mix: Vec<E>,
    bias: Vec<E>,
    slope: Vec<E>,
}
impl Projection {
    fn new(bits: &[E], b: &[E], d: &[E]) -> Self {
        let mix = basis(bits);
        let bias = b
            .chunks_exact(mix.len())
            .map(|chunk| dot(chunk, &mix))
            .collect();
        let slope = d
            .iter()
            .zip(mix.iter().cycle())
            .map(|(&v, &s)| v * s)
            .collect();
        Self { mix, bias, slope }
    }

    #[inline]
    fn at(&self, row: &[u64], suffix: usize) -> Pair {
        let mut sum = (E::ZERO, self.bias[suffix]);
        let start = suffix * self.mix.len();
        for (k, &a) in self.mix.iter().enumerate() {
            let i = start + k;
            match row[i] {
                0 => (),
                1 => {
                    sum.0 += a;
                    sum.1 += self.slope[i];
                }
                x => {
                    let v = Base::from(x);
                    sum.0 += a * v;
                    sum.1 += self.slope[i] * v;
                }
            }
        }
        sum
    }

    // One row's two wire-message terms, before its time weight: the
    // loop of the sequential wire scan below.
    fn wire(&self, x: &[u64]) -> Pair {
        let mut local = ZERO;
        for i in (0..self.bias.len()).step_by(2) {
            let p = self.at(x, i);
            let q = self.at(x, i + 1);
            local.0 += product(p);
            local.1 += leading(p, q);
        }
        local
    }
}

pub(crate) async fn reduce_replayed<F: Fn(&[u64]) -> (Vec<u64>, Vec<u64>)>(
    m: &Machine,
    rows: &Rows<'_, F>,
    wire: &[E],
    rho: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
    clock: &mut Pace,
) -> Reduction {
    if let Some(groups) = rows.groups {
        return super::grouped::reduce_grouped(m, rows, groups, wire, rho, coins, dst, clock).await;
    }
    let n = rows.plan.n;
    let mut scratch = Scratch::default();
    let mut red = Reduction {
        h: E::ZERO,
        prev: vec![],
        out: wire.to_vec(),
        top: E::ZERO,
        bias: E::ZERO,
        last: E::ZERO,
    };
    for (k, layer) in m.layers.iter().enumerate().rev() {
        let top = k + 1 == m.layers.len();
        let (bias, b, d) = layer.scatter(&red.out);
        red.out = Vec::new();
        let mut t = if top {
            let mut power = E::ONE;
            rows.scan(clock, |_, row, next| {
                let live = next.len();
                red.top += power
                    * (weighted(&wire[..live], next) + weighted(&wire[live..], &row[live..])
                        - bias);
                power *= rho;
            })
            .await;
            red.bias = bias;
            coins.send(dst, 210, &[red.top]);
            red.top
        } else {
            red.h - bias
        };
        let mut bits = vec![];
        for _ in 0..lg(layer.input) {
            let proj = Projection::new(&bits, &b, &d);
            let mut c = E::ZERO;
            let mut l = E::ZERO;
            let mut power = E::ONE;
            if rows.chunk > 0 {
                // Rows in parallel; weights and sums in row order, as below.
                let prefix = &m.layers[..k];
                rows.scan_chunks(
                    clock,
                    |row, s: &mut Scratch| proj.wire(s.layer_input(prefix, row)),
                    |j, local: Pair| {
                        let w = if top { power } else { weight(&red.prev, j) };
                        c += w * local.0;
                        l += w * local.1;
                        if top {
                            power *= rho;
                        }
                    },
                )
                .await;
            } else {
                rows.scan(clock, |j, row, _| {
                    let x = scratch.layer_input(&m.layers[..k], row);
                    let w = if top { power } else { weight(&red.prev, j) };
                    let mut local = ZERO;
                    for i in (0..proj.bias.len()).step_by(2) {
                        let p = proj.at(x, i);
                        let q = proj.at(x, i + 1);
                        local.0 += product(p);
                        local.1 += leading(p, q);
                    }
                    c += w * local.0;
                    l += w * local.1;
                    if top {
                        power *= rho;
                    }
                })
                .await;
            }
            let z = message(coins, dst, 211, c, l);
            bits.push(z);
            t = wire_eval(t, z, c, l);
        }
        let proj = Projection::new(&bits, &b, &d);
        let mut time = vec![];
        let mut r = rho;
        let mut terminal = ZERO;
        for i in 0..lg(n) {
            let half = 1 << i;
            let mut c = E::ZERO;
            let mut l = E::ZERO;
            let mut power = E::ONE;
            let mut pair = [ZERO; 2];
            if rows.chunk > 0 {
                // Rows in parallel; groups and sums in row order, as below.
                let prefix = &m.layers[..k];
                rows.scan_chunks(
                    clock,
                    |row, s: &mut Scratch| proj.at(s.layer_input(prefix, row), 0),
                    |j, (p, q): Pair| {
                        if j % (2 * half) == 0 {
                            pair = [ZERO; 2];
                        }
                        let scale = weight(&time, j);
                        let v = &mut pair[(j >> i) & 1];
                        v.0 += scale * p;
                        v.1 += scale * q;
                        if (j + 1) % (2 * half) == 0 {
                            let w = if top {
                                power
                            } else {
                                weight(&red.prev[i + 1..], j >> (i + 1))
                            };
                            c += w * if top {
                                product(pair[1])
                            } else {
                                product(pair[1]) - product(pair[0])
                            };
                            l += w * leading(pair[0], pair[1]);
                            if top {
                                power *= r * r;
                            }
                        }
                    },
                )
                .await;
            } else {
                rows.scan(clock, |j, row, _| {
                    // The first i time bits are folded in each half of
                    // a consecutive group. Only the suffix gets outer weight.
                    if j % (2 * half) == 0 {
                        pair = [ZERO; 2];
                    }
                    let x = scratch.layer_input(&m.layers[..k], row);
                    let (p, q) = proj.at(x, 0);
                    let scale = weight(&time, j);
                    let v = &mut pair[(j >> i) & 1];
                    v.0 += scale * p;
                    v.1 += scale * q;
                    if (j + 1) % (2 * half) == 0 {
                        let w = if top {
                            power
                        } else {
                            weight(&red.prev[i + 1..], j >> (i + 1))
                        };
                        c += w * if top {
                            product(pair[1])
                        } else {
                            product(pair[1]) - product(pair[0])
                        };
                        l += w * leading(pair[0], pair[1]);
                        if top {
                            power *= r * r;
                        }
                    }
                })
                .await;
            }
            let z = message(coins, dst, 212, c, l);
            t = time_eval(t, z, if top { r } else { red.prev[i] }, top, c, l);
            time.push(z);
            r *= r;
            if 2 * half == n {
                terminal = fold(pair[0], pair[1], z);
            }
        }
        (red.h, red.out, red.last) = finish_layer(terminal, t, proj.mix, &b, &d, coins, dst);
        red.prev = time;
    }
    red
}
