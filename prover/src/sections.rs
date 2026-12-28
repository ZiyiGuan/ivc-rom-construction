//! Parallel sections of a layered transition. Only the original state moves
//! forward in time. Each other coordinate must equal its own row's output.
use crate::{Layer, Machine, MOD};

struct Layout {
    depth: usize,
    stride: usize,
    width: usize,
    // Offsets into the lifted row, with the start of zero padding last.
    offsets: Vec<usize>,
}

impl Layout {
    fn new(m: &Machine, k: usize) -> Self {
        assert!(k.is_power_of_two());
        let stride = m.layers.iter().map(Layer::input).max().unwrap();
        assert!(k <= (1 << 30) / stride);
        let depth = m.depth().div_ceil(k);
        let mut offsets = vec![0];
        for i in 0..k {
            let n = m.layers.get(i * depth).map_or(m.g, Layer::input);
            offsets.push(offsets[i] + n);
        }
        Self {
            depth,
            stride,
            width: k * stride,
            offsets,
        }
    }
}

impl Machine {
    /// Divide the layers into k consecutive sections of equal depth, using
    /// identity layers at the end as necessary. The first and last layers
    /// use a compact layout of the state, cuts in order, and zero padding.
    /// Hidden layers allocate one fixed-width lane per section.
    ///
    /// The last lane computes the next live state. Each earlier lane writes
    /// the *definition* of the following lane's input, so the same-row checks
    /// determine these inputs in order even on arbitrary field-valued rows.
    /// The returned machine is a row map. Iterating it as a state transition
    /// would omit the required same-row checks.
    pub fn sections(&self, k: usize) -> Machine {
        let Layout {
            depth,
            stride,
            width,
            offsets,
        } = Layout::new(self, k);
        let mut layers = Vec::with_capacity(depth);
        for r in 0..depth {
            let mut rows = vec![(0, Vec::new()); width];
            for lane in 0..k {
                let src = if r == 0 { offsets[lane] } else { lane * stride };
                let dst = if r + 1 == depth {
                    offsets[(lane + 1) % k]
                } else {
                    lane * stride
                };
                if let Some(layer) = self.layers.get(lane * depth + r) {
                    for (j, (bias, mut edges)) in layer.sparse_rows().into_iter().enumerate() {
                        for (i, _, _) in &mut edges {
                            *i += src;
                        }
                        rows[dst + j] = (bias, edges);
                    }
                } else {
                    // This can only occur after the original final layer.
                    for j in 0..self.g {
                        rows[dst + j] = (0, vec![(src + j, 1, 0)]);
                    }
                }
            }
            layers.push(Layer::new(width, rows));
        }
        Machine::new(layers).grouped(self.group)
    }

    /// Lift one live input for the paired `self.sections(k)` row map. Walk
    /// the original transition only as far as the last cut, retaining two
    /// working rows and the actual cut values. Padding is always zero.
    pub fn section_row(&self, x: &[u64], k: usize) -> Vec<u64> {
        assert_eq!(x.len(), self.g);
        assert!(x.iter().all(|&v| v < MOD));
        let Layout {
            depth,
            stride,
            width,
            offsets,
        } = Layout::new(self, k);
        let mut row = vec![0; width];
        row[..self.g].copy_from_slice(x);
        let mut v = vec![0; stride];
        let mut y = vec![0; stride];
        let mut scratch = Vec::new();
        v[..self.g].copy_from_slice(x);
        let mut start = 0;
        for i in 1..k {
            let end = (i * depth).min(self.depth());
            for layer in &self.layers[start..end] {
                layer.fast.run(&v, &mut y, &mut scratch);
                std::mem::swap(&mut v, &mut y);
            }
            let dst = &mut row[offsets[i]..offsets[i + 1]];
            dst.copy_from_slice(&v[..dst.len()]);
            start = end;
        }
        row
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::add;

    fn check(original: &Machine, k: usize) {
        let split = original.sections(k);
        let d = original.depth().div_ceil(k);
        let width = k * original.widths().into_iter().max().unwrap();
        assert_eq!(split.widths(), vec![width; d + 1]);
        assert_eq!(split.group, original.group);
        let g = original.state_width();
        let mut x: Vec<_> = (0..g).map(|i| MOD - 1 - i as u64).collect();
        for _ in 0..3 {
            let (next, trace) = original.trajectory(&x, 1, true);
            let mut expected = x.clone();
            for i in 1..k {
                expected.extend_from_slice(trace.get(i * d).unwrap_or(&next));
            }
            let used = expected.len();
            expected.resize(width, 0);
            let row = original.section_row(&x, k);
            assert_eq!(row, expected);
            let result = split.run(&row, 1);
            assert_eq!(result[..g], next);
            assert_eq!(result[g..], row[g..]);
            // The first bad proposal cannot satisfy its defining equation,
            // even if every later proposal and padding slot is changed.
            for j in g..width {
                let mut changed = row.clone();
                for a in &mut changed[j..] {
                    *a = add(*a, 1);
                }
                let evaluated = split.run(&changed, 1);
                assert_eq!(evaluated[g..=j], result[g..=j]);
                assert_ne!(evaluated[j], changed[j]);
                if j >= used {
                    assert_eq!(evaluated, result);
                }
            }
            x = next;
        }
    }

    #[test]
    fn quadratic_sections_and_padding() {
        for depth in [2, 4, 5, 8, 11, 16, 29] {
            let m = Machine::fixture(2, 8, depth - 1, 3).grouped(6);
            for k in [1, 2, 4, 8] {
                check(&m, k);
            }
        }
    }

    #[test]
    fn changing_widths_and_constant_rows() {
        let widths = [4, 1, 2, 8, 2, 4, 1, 8, 4];
        let layers = widths
            .windows(2)
            .map(|w| {
                let rows = (0..w[1])
                    .map(|i| {
                        let edges = if i == 1 {
                            vec![]
                        } else {
                            vec![(i % w[0], 7, 2)]
                        };
                        (i as u64 + 1, edges)
                    })
                    .collect();
                Layer::new(w[0], rows)
            })
            .collect();
        let m = Machine::new(layers);
        for k in [2, 4, 8] {
            check(&m, k);
        }
    }
}
