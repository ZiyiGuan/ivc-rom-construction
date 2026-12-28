//! After the 256 live coordinates, the row contains the 48 expanded
//! message words W[16..64], then the 64 consecutive pairs of new (a,e)
//! registers, then zero padding. The thin variant drops 16 message words,
//! all proposed e words and the padding. Words and digests are big-endian.
//! The verification equation compares auxiliary coordinates
//! on the same row. Only the live coordinates shift in time.

use super::*;

const WORDS: usize = 48 + 2 * 64;
const BITS: usize = WORDS * 32;
#[cfg(test)]
const NIBBLES: usize = BITS / 4;

const THIN_WORDS: usize = 32 + 64;

// Exactly 16 of W[16..64] have these residues. Differences among the
// residues are in {0,1,4,5,8} modulo 9, disjoint from {2,7,15,16} modulo 9.
// Hence every dropped word can be computed in parallel from the digest,
// the padding and earlier proposed words.
pub(super) fn recompute(t: usize) -> bool {
    matches!(t % 9, 0 | 1 | 5)
}

fn width(pack: usize) -> usize {
    assert!(matches!(pack, 1 | 4));
    (G + BITS / pack).next_power_of_two()
}

/// The honest lift of a single digest. The verifier never uses this routine.
/// Message padding is for the sole block of a 32-byte message.
pub fn register_row(x: &[u64], pack: usize) -> Vec<u64> {
    row(x, pack, false)
}

/// The live digest, 32 message words and 64 new a words. The auxiliary
/// words are packed four bits per digit, with no padding.
pub fn thin_row(x: &[u64]) -> Vec<u64> {
    row(x, 4, true)
}

fn row(x: &[u64], pack: usize, thin: bool) -> Vec<u64> {
    assert!(matches!(pack, 1 | 4));
    let end = if thin {
        G + 8 * THIN_WORDS
    } else {
        G + BITS / pack
    };
    let width = end.next_power_of_two();
    assert_eq!(x.len(), G);
    assert!(x.iter().all(|&v| v <= 1));
    let mut row = Vec::with_capacity(width);
    row.extend_from_slice(x);
    let mut emit = |word: u32| {
        for i in (0..32 / pack).rev() {
            row.push(((word >> (i * pack)) & ((1 << pack) - 1)) as u64);
        }
    };
    let mut w = [0u32; 64];
    for (slot, bits) in w.iter_mut().zip(x.chunks_exact(32)) {
        *slot = bits.iter().fold(0, |v, &b| v << 1 | b as u32);
    }
    w[8] = 1 << 31;
    w[15] = G as u32;
    for t in 16..64 {
        let x = w[t - 15];
        let y = w[t - 2];
        let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
        let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
        w[t] = w[t - 16]
            .wrapping_add(s0)
            .wrapping_add(w[t - 7])
            .wrapping_add(s1);
        if !thin || !recompute(t) {
            emit(w[t]);
        }
    }
    let mut state = IV;
    for (k, w) in K.into_iter().zip(w) {
        let [a, b, c, d, e, f, g, h] = state;
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(k)
            .wrapping_add(w);
        let na = t.wrapping_add(s0).wrapping_add(maj);
        let ne = d.wrapping_add(t);
        emit(na);
        if !thin {
            emit(ne);
        }
        state = [na, a, b, c, ne, e, f, g];
    }
    assert_eq!(row.len(), end);
    row.resize(width, 0);
    row
}

/// Build a single-row checker. The caller must compare each auxiliary
/// output with its raw input cell. Each defining equation reads only the
/// digest and strictly earlier proposed words. In that order the equations
/// force the true values even if the proposals are arbitrary field elements.
/// Only downstream consumers decode the proposed nibbles.
pub fn registers(pack: usize) -> Machine {
    build(pack, false)
}

/// Check a 1,024-coordinate packed register row. The message equations
/// first determine the retained schedule words. The new a words then
/// determine the new e words by the two SHA round equations. As for
/// registers(), each proposed digit must equal its raw defining output.
pub fn thin() -> Machine {
    build(4, true)
}

fn build(pack: usize, thin: bool) -> Machine {
    let bits = if thin { 32 * THIN_WORDS } else { BITS };
    let input = if thin {
        G + 8 * THIN_WORDS
    } else {
        width(pack)
    };
    let prefix = if pack == 4 {
        decode_layers(bits / 4)
    } else {
        Vec::new()
    };
    let mut graph = Graph::new(G + bits);
    let mut proposed = Vec::<Bit>::with_capacity(bits / pack);
    let mut out = graph.hash(thin, |word| {
        let slot = G + proposed.len() * pack;
        // The graph's word arrays are least significant bit first.
        for chunk in word.chunks_exact(pack).rev() {
            let packed = chunk
                .iter()
                .rev()
                .fold(Bit::constant(0), |v, bit| v.times(2).plus(bit));
            proposed.push(packed);
        }
        std::array::from_fn(|i| Bit::wire(slot + 31 - i, 1, 0))
    });
    assert_eq!(proposed.len(), bits / pack);
    #[cfg(test)]
    tests::check_dependencies(&graph, &proposed, pack);
    out.extend(proposed);
    let m = graph.compile(out, prefix);
    assert_eq!(m.state_width(), input);
    m
}

// At digit v let x=2v-15. Complementing the digit negates x and flips
// each bit. Thus the bit interpolation polynomial is 1/2+x*P(x²) with
// P of degree at most seven. Interpolate at x=1,3,...,15.
pub(super) fn coefficients(bit: usize) -> [u64; 8] {
    let mut out = [0; 8];
    for v in 8..16u64 {
        let x = 2 * v - 15;
        let mut poly = [0; 8];
        poly[0] = sub((v >> bit) & 1, HALF);
        let mut denominator = x;
        for other in 8..16u64 {
            if other == v {
                continue;
            }
            let y = 2 * other - 15;
            denominator = mul(denominator, sub(x * x, y * y));
            for j in (1..8).rev() {
                poly[j] = sub(poly[j - 1], mul(poly[j], y * y));
            }
            poly[0] = sub(0, mul(poly[0], y * y));
        }
        let inv = ivc17::power(denominator, (MOD - 2) as usize);
        for (a, c) in out.iter_mut().zip(poly) {
            *a = add(*a, mul(c, inv));
        }
    }
    out
}

// Apply the same small affine-and-square circuit to each nibble,
// carrying the live bits and ignoring the previous layer's padding.
fn decode_layer(
    nibbles: usize,
    count: usize,
    mut emit: impl FnMut(usize, &mut Vec<SparseRow>),
) -> Layer {
    let mut rows: Vec<_> = (0..G).map(|i| (0, vec![(i, 1, 0)])).collect();
    for i in 0..nibbles {
        emit(G + i * count, &mut rows);
    }
    rows.resize(rows.len().next_power_of_two(), (0, vec![]));
    Layer::new((G + nibbles * count).next_power_of_two(), rows)
}
fn linear(i: usize) -> Bit {
    Bit::wire(i, 1, 0)
}
fn square(i: usize) -> Bit {
    Bit::wire(i, 0, 1)
}
fn cross(a: usize, b: usize, sum: usize) -> Bit {
    square(sum)
        .plus(&square(a).times(NEG))
        .plus(&square(b).times(NEG))
        .times(HALF)
}

// Four layers suffice for degree 15. The inputs of layers 1,2,3 (zero
// based) need full-field storage, then all hidden values lie in 0..=3.
fn decode_layers(nibbles: usize) -> Vec<Layer> {
    let coeffs = [3, 2, 1, 0].map(coefficients);
    vec![
        decode_layer(nibbles, 1, |i, rows| {
            let x = Bit((MOD - 15, vec![(i, 2, 0)]));
            let x2 = Bit((225, vec![(i, MOD - 60, 4)]));
            rows.push(x.plus(&x2).0);
            rows.push(x.0);
            rows.push(x2.0);
        }),
        decode_layer(nibbles, 3, |i, rows| {
            let x = linear(i + 1);
            let x3 = cross(i + 1, i + 2, i);
            let x4 = square(i + 2);
            rows.push(x.0.clone());
            rows.push(x3.0.clone());
            rows.push(x4.0.clone());
            rows.push(x.plus(&x4).0);
            rows.push(x3.plus(&x4).0);
        }),
        decode_layer(nibbles, 5, |i, rows| {
            let odds = [
                linear(i),
                linear(i + 1),
                cross(i, i + 2, i + 3),
                cross(i + 1, i + 2, i + 4),
            ];
            let x8 = square(i + 2);
            for y in &odds {
                rows.push(y.0.clone());
            }
            rows.push(x8.0.clone());
            for y in odds {
                rows.push(y.plus(&x8).0);
            }
        }),
        decode_layer(nibbles, 9, |i, rows| {
            for c in &coeffs {
                let mut b = Bit::constant(HALF);
                for j in 0..4 {
                    let high = cross(i + j, i + 4, i + 5 + j);
                    b = b
                        .plus(&linear(i + j).times(c[j]))
                        .plus(&high.times(c[j + 4]));
                }
                rows.push(b.0);
            }
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    // Track the largest input coordinate (plus one) reachable from each
    // expression. This checks every computed register symbolically, even
    // when the test digests never exercise a particular data dependency.
    pub(super) fn check_dependencies(graph: &Graph, proposed: &[Bit], pack: usize) {
        let bound = |row: &SparseRow, deps: &[usize]| {
            row.1.iter().map(|&(i, _, _)| deps[i]).max().unwrap_or(0)
        };
        let mut deps: Vec<_> = (1..=graph.inputs).collect();
        for row in &graph.rows[graph.inputs..] {
            deps.push(bound(row, &deps));
        }
        for (word, digits) in proposed.chunks_exact(32 / pack).enumerate() {
            for digit in digits {
                assert!(bound(&digit.0, &deps) <= G + 32 * word, "word {word}");
            }
        }
    }

    #[test]
    fn decode_all_digits() {
        // Reverse the output digit's bit order to test that each decoded
        // coordinate has its intended significance.
        let mut layers = decode_layers(NIBBLES);
        let mut rows: Vec<SparseRow> = (0..G).map(|i| linear(i).0).collect();
        for i in 0..NIBBLES {
            let mut v = Bit::constant(0);
            for j in 0..4 {
                v = v.plus(&linear(G + 4 * i + j).times(1 << j));
            }
            rows.push(v.0);
        }
        rows.resize(width(4), (0, vec![]));
        layers.push(Layer::new(width(1), rows));
        let m = Machine::new(layers);
        let mut row = vec![0; width(4)];
        for (i, v) in row[G..G + NIBBLES].iter_mut().enumerate() {
            *v = (i % 16) as u64;
        }
        let (out, trace) = m.trajectory(&row, 1, true);
        for i in 0..NIBBLES {
            let v = row[G + i];
            assert_eq!(out[G + i], v.reverse_bits() >> 60);
            for j in 0..4 {
                assert_eq!(trace[4][G + 4 * i + j], (v >> (3 - j)) & 1);
            }
        }
    }

    fn check(pack: usize) {
        let m = registers(pack);
        let widths = m.widths();
        let depth = m.depth();
        eprintln!(
            "registers pack={pack}, depth={depth}, widths={widths:?}, cells={}, descriptor_words={}",
            widths[..depth].iter().sum::<usize>(),
            m.descriptor_words()
        );
        assert!(depth <= if pack == 1 { 16 } else { 20 });
        assert_eq!(widths[0], width(pack));
        let end = G + BITS / pack;
        for mut state in [[0; 32], [255; 32], std::array::from_fn(|i| i as u8)] {
            for _ in 0..3 {
                let row = register_row(&bits(&state), pack);
                let (out, trace) = m.trajectory(&row, 1, true);
                assert_eq!(row[..G], bits(&state));
                assert!(row[end..].iter().all(|&x| x == 0));
                assert_eq!(out[G..], row[G..]);
                for hidden in trace.iter().skip(if pack == 4 { 4 } else { 1 }) {
                    assert!(hidden.iter().all(|&x| x <= 3));
                }
                state = Sha256::digest(state).into();
                assert_eq!(out[..G], bits(&state));
            }
        }
        let row = register_row(&bits(&[0x5a; 32]), pack);
        // An independently generated row with this correct digest and
        // different proposed words cannot satisfy all same-row equations.
        let mut swapped = register_row(&bits(&[0xc1; 32]), pack);
        swapped[..G].copy_from_slice(&row[..G]);
        assert_ne!(m.run(&swapped, 1)[G..], swapped[G..]);
        // The first changed word cannot change its own defining output.
        // Check both in-range and arbitrary field corruptions and padding.
        for slot in [
            G,
            G + 47 * 32 / pack,
            G + 48 * 32 / pack,
            G + 49 * 32 / pack,
            end - 1,
            end,
            width(pack) - 1,
        ] {
            for bad in [row[slot] ^ 1, 16, MOD - 1] {
                let mut changed = row.clone();
                changed[slot] = bad;
                let y = m.run(&changed, 1);
                assert_eq!(y[slot], row[slot]);
                assert_ne!(y[slot], bad);
            }
        }
    }
    #[test]
    fn thin_schedule_and_rows() {
        let skipped: Vec<_> = (16..64).filter(|&i| recompute(i)).collect();
        assert_eq!(skipped.len(), 16);
        for &i in &skipped {
            for d in [2, 7, 15, 16] {
                assert!(!skipped.contains(&(i - d)));
            }
        }
        // Building the graph also checks the dependency bound for
        // every bit of every retained word, before graph compilation.
        let m = thin();
        let widths = m.widths();
        let depth = m.depth();
        eprintln!(
            "thin depth={depth}, widths={widths:?}, cells={}, descriptor_words={}",
            widths[..depth].iter().sum::<usize>(),
            m.descriptor_words()
        );
        assert_eq!(widths[0], 1024);
        assert!(depth <= 32);
        for mut x in [[0; 32], [0xff; 32], std::array::from_fn(|i| i as u8)] {
            for _ in 0..12 {
                let row = thin_row(&bits(&x));
                let (out, trace) = m.trajectory(&row, 1, true);
                assert_eq!(row.len(), 1024);
                assert_eq!(row[..G], bits(&x));
                assert!(row[G..].iter().all(|&v| v < 16));
                assert_eq!(row[G..], out[G..]);
                for layer in trace.iter().skip(4) {
                    assert!(layer.iter().all(|&v| v <= 3));
                }
                x = Sha256::digest(x).into();
                assert_eq!(out[..G], bits(&x));
            }
        }
        // Change a retained schedule or state word. The first bad
        // word must have an unchanged definition, even outside 0..15.
        let row = thin_row(&bits(&[0x5a; 32]));
        for slot in [G, G + 31 * 8 + 7, G + 32 * 8, G + 33 * 8, 1023] {
            for bad in [row[slot] ^ 1, 16, MOD - 1] {
                let mut altered = row.clone();
                altered[slot] = bad;
                let output = m.run(&altered, 1);
                assert_eq!(output[slot], row[slot]);
                assert_ne!(output[slot], bad);
            }
        }
    }
    #[test]
    fn single_bit_rows() {
        check(1);
    }
    #[test]
    fn four_bit_rows() {
        check(4);
    }
}
