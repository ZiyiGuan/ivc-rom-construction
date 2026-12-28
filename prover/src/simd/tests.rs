//! The packed kernels against the scalar code of gl.rs, word for word: on
//! the software model on every machine and on the instructions where the CPU
//! has them. ntt.rs, fast.rs and local/fast.rs test their callers.
use super::*;
use crate::gl::Acc;

// Runs the body on each instantiation: `k` is its token and `ops` its test
// module.
macro_rules! on_each {
    (|$k:ident, $ops:ident| $body:block) => {{
        {
            #[allow(unused_imports)]
            use model::ops as $ops;
            let $k = model::Model::for_tests();
            $body
        }
        #[cfg(target_arch = "x86_64")]
        if let Some($k) = avx512::Avx512::detect() {
            #[allow(unused_imports)]
            use avx512::ops as $ops;
            $body
        }
    }};
}

const EPS: u64 = 0xffff_ffff;
/// Words at which a carry, borrow, limb or range test changes.
const EDGES: [u64; 40] = [
    0,
    1,
    2,
    7,
    (1 << 19) - 1,
    1 << 19,
    (1 << 20) - 1,
    EPS - 1,
    EPS,
    EPS + 1,
    EPS + 2,
    (1 << 39) - 1,
    1 << 39,
    (1 << 40) - 1,
    1 << 40,
    (1 << 52) - 1,
    1 << 52,
    (1 << 52) + 1,
    0x7fff_ffff_ffff_ffff,
    1 << 63,
    // The largest low 52 bits below p.
    0xffef_ffff_ffff_ffff,
    P - (1 << 52),
    P - (1 << 40),
    P - (1 << 39) - 1,
    P - (1 << 39),
    P - (1 << 39) + 1,
    P - EPS - 1,
    P - EPS,
    P - (1 << 19) - 1,
    P - (1 << 19),
    P - (1 << 19) + 1,
    P - 8,
    P - 2,
    P - 1,
    // Not canonical.
    P,
    P + 1,
    P + 2,
    u64::MAX - EPS / 2,
    u64::MAX - 1,
    u64::MAX,
];

pub(crate) struct Words(pub u64);
impl Words {
    pub fn raw(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Any word, half of them edge cases.
    fn any(&mut self) -> u64 {
        let i = self.raw() as usize >> 8;
        if i & 1 == 0 {
            EDGES[(i >> 1) % EDGES.len()]
        } else {
            self.raw()
        }
    }
    /// A canonical word, half of them edge cases.
    pub fn canonical(&mut self) -> u64 {
        self.any() % P
    }
    pub fn ext(&mut self) -> [u64; 4] {
        std::array::from_fn(|_| self.canonical())
    }
    /// A canonical cell with |x| < bound as a signed residue, or one of the
    /// two extreme ones.
    fn within(&mut self, bound: u64) -> u64 {
        match self.raw() >> 20 & 7 {
            0 => bound - 1,
            1 => P - bound + 1,
            2 => 0,
            _ => gl::sub(self.raw() % (2 * bound - 1), bound - 1),
        }
    }
}
fn dot(xs: impl Iterator<Item = (u64, u64)>) -> u64 {
    xs.fold(0, |s, (a, b)| gl::add(s, gl::mul(a, b)))
}

#[cfg(target_arch = "x86_64")]
#[test]
fn instructions_match_the_model() {
    let k = avx512::Avx512::detect();
    // The benchmark step sets this so that a run on a CPU without AVX-512
    // cannot pass for a test of the instructions.
    if std::env::var_os("IVC17_REQUIRE_AVX512").is_some() {
        assert!(k.is_some(), "no AVX-512F and IFMA on this CPU");
    }
    let Some(k) = k else {
        eprintln!("no AVX-512F and IFMA on this CPU: only the model is tested");
        return;
    };
    let m = model::Model::for_tests();
    let mut words = Words(0x1357);
    for _ in 0..20000 {
        let [a, b, c]: [[u64; 8]; 3] = std::array::from_fn(|_| std::array::from_fn(|_| words.any()));
        macro_rules! on_words {
            ($($name:ident = |$a:ident, $b:ident, $c:ident| $e:expr;)*) => {{ $(
                assert_eq!(
                    avx512::ops::$name(k, &a, &b, &c),
                    model::ops::$name(m, &a, &b, &c),
                    "{} on {a:x?} {b:x?} {c:x?}", stringify!($name)
                );
            )* }};
        }
        include!("ops_list.rs");
    }
}

#[test]
fn arithmetic_matches_gl() {
    let mut words = Words(0x2468);
    let mut inputs = vec![];
    // Every pair of edge cases, then random words.
    for a in EDGES {
        for b in EDGES.chunks_exact(8) {
            inputs.push(([a; 8], b.try_into().unwrap()));
        }
    }
    for _ in 0..20000 {
        inputs.push((std::array::from_fn(|_| words.any()), std::array::from_fn(|_| words.any())));
    }
    on_each!(|k, ops| {
        for (a, b) in &inputs {
            let (a, b): (&[u64; 8], &[u64; 8]) = (a, b);
            let zero = [0; 8];
            let (ca, cb) = (a.map(gl::canonical), b.map(gl::canonical));
            let each = |f: &dyn Fn(usize) -> u64| -> [u64; 8] { std::array::from_fn(f) };
            assert_eq!(ops::t_canon(k, a, b, b), ca);
            assert_eq!(ops::t_add_p(k, &ca, &cb, &zero), each(&|i| gl::add(ca[i], cb[i])));
            assert_eq!(ops::t_sub_p(k, &ca, &cb, &zero), each(&|i| gl::sub(ca[i], cb[i])));
            assert_eq!(ops::t_mul_p(k, a, b, &zero), each(&|i| gl::mul(a[i], b[i])));
            assert_eq!(ops::t_mul_p(k, &ca, &cb, &zero), each(&|i| crate::mul(ca[i], cb[i])));
            let wide = |i: usize| a[i] as u128 + ((b[i] as u128) << 64);
            assert_eq!(ops::t_reduce128(k, a, b, &zero), each(&|i| gl::reduce128(wide(i))));
            assert_eq!(ops::t_shifted(k, a, b, b), each(&|i| gl::add(ca[i], SHIFT)));
            // Limb sums up to the stated bounds.
            let s1 = b.map(|x| x.min(u64::MAX - 4095));
            let two = |i: usize| gl::add(ca[i], gl::mul(gl::canonical(s1[i]), 1 << 52));
            assert_eq!(ops::t_reduce2(k, a, &s1, &zero), each(&two));
            let s2: [u64; 8] = std::array::from_fn(|i| b[7 - i] >> 9);
            let two_104 = gl::mul(1 << 52, 1 << 52);
            let three = |i: usize| gl::add(two(i), gl::mul(s2[i], two_104));
            assert_eq!(ops::t_reduce3(k, a, &s1, &s2), each(&three));
            let c: [u64; 8] = std::array::from_fn(|i| a[i] ^ b[(i + 3) % 8]);
            let x = [a, b, &c, b, a, &c, &c, a];
            let sum = |i: usize| x[i].iter().fold(0u64, |s, &v| s.wrapping_add(v));
            assert_eq!(ops::t_across(k, a, b, &c), each(&sum));
            assert_eq!(ops::t_transpose1(k, a, b, &c), each(&|i| x[i][1]));
            assert_eq!(ops::t_transpose6(k, a, b, &c), each(&|i| x[i][6]));
        }
    });
}

#[test]
fn block_sums_match_gl() {
    let mut words = Words(0x3579);
    let top = [0xffef_ffff_ffff_ffff; 4];
    for size in [1usize, 2, 4, 8, 16, 32, 128, 512, 1024] {
        for case in 0..12 {
            let blocks = (2 * BLOCK / size).max(2);
            let n = blocks * size;
            // Case 0: the largest limbs everywhere, for the stated bound.
            let ext = |words: &mut Words| if case == 0 { top } else { words.ext() };
            let a: Vec<[u64; 4]> = (0..n).map(|_| ext(&mut words)).collect();
            let d: Vec<[u64; 4]> = (0..n).map(|_| ext(&mut words)).collect();
            let b: Vec<[u64; 4]> = (0..blocks).map(|_| ext(&mut words)).collect();
            let x: Vec<u64> = (0..n)
                .map(|i| match case {
                    0 => top[0] - SHIFT,
                    1 => words.within(1 << 39),
                    2 => words.within(8),
                    3 => words.canonical(),
                    4 => [1 << 39, P - (1 << 39), P - (1 << 39) - 1, P - SHIFT - 2][i % 4],
                    5 => 0,
                    // Mostly small rows with a few large cells.
                    _ if words.raw() % 40 == 0 => words.canonical(),
                    _ => words.within(1 << (4 * case - 20)),
                })
                .collect();
            let cols = Columns::new(&a, &d, &b, size, blocks);
            let want: Vec<[u64; 8]> = (0..blocks)
                .map(|q| {
                    let own = q * size..(q + 1) * size;
                    std::array::from_fn(|k| {
                        if k < 4 {
                            dot(own.clone().map(|i| (a[i][k], x[i])))
                        } else {
                            gl::add(b[q][k - 4], dot(own.clone().map(|i| (d[i][k - 4], x[i]))))
                        }
                    })
                })
                .collect();
            on_each!(|k, _ops| {
                let mut got = vec![[u64::MAX; 8]; blocks];
                let per = BLOCK / size;
                for first in (0..blocks).step_by(per) {
                    k.block_sums(&cols, first, &x[first * size..][..per * size], &mut got[first..first + per]);
                }
                assert_eq!(got, want, "size {size} case {case}");
                // A single vector of cells.
                if size <= 8 {
                    let count = 8 / size;
                    let first = blocks - count;
                    let mut last = vec![[0; 8]; count];
                    k.block_sums(&cols, first, &x[first * size..], &mut last);
                    assert_eq!(last, want[first..]);
                }
            });
        }
    }
}

fn cell(words: &mut Words, case: usize) -> [u64; 8] {
    match case {
        0 => [0xffef_ffff_ffff_ffff; 8],
        1 => [P - 1; 8],
        _ => std::array::from_fn(|_| words.canonical()),
    }
}
fn half(x: &[u64; 8], k: usize) -> [u64; 4] {
    x[4 * k..4 * k + 4].try_into().unwrap()
}

#[test]
fn rounds_and_folds_match_gl() {
    let mut words = Words(0x4680);
    for len in [0usize, 2, 4, 6, 14, 64, 1024, 2046, 2048, 2050, 4100] {
        for case in 0..5 {
            let mut cells: Vec<[u64; 8]> = (0..len).map(|_| cell(&mut words, case)).collect();
            if case == 2 {
                // Differences with the largest limbs.
                for x in cells.iter_mut().step_by(2) {
                    *x = [0; 8];
                }
                for x in cells.iter_mut().skip(1).step_by(2) {
                    *x = [0xffef_ffff_ffff_ffff; 8];
                }
            }
            let mut want = [[0u64; 4]; 2];
            for pair in cells.chunks_exact(2) {
                let (x, y) = (&pair[0], &pair[1]);
                let mul = gl::emul::<4, 7>;
                want[0] = gl::eadd(&want[0], &mul(&half(x, 0), &half(x, 1)));
                let (u, v) = (gl::esub(&half(y, 0), &half(x, 0)), gl::esub(&half(y, 1), &half(x, 1)));
                want[1] = gl::eadd(&want[1], &mul(&u, &v));
            }
            let z = if case < 3 { [P - 1, 0xffef_ffff_ffff_ffff, 1, P - 2] } else { words.ext() };
            let folded: Vec<[u64; 8]> = cells
                .chunks_exact(2)
                .map(|p| {
                    let f = |k: usize| {
                        let (x, y) = (half(&p[0], k), half(&p[1], k));
                        gl::eadd(&x, &gl::emul::<4, 7>(&z, &gl::esub(&y, &x)))
                    };
                    let (u, v) = (f(0), f(1));
                    std::array::from_fn(|k| if k < 4 { u[k] } else { v[k - 4] })
                })
                .collect();
            on_each!(|k, _ops| {
                assert_eq!(k.round(&cells), want, "len {len} case {case}");
                for half in [0, 1, len / 4, len / 2] {
                    if 2 * half <= len {
                        let mut got = cells.clone();
                        k.fold(&mut got, half, &Fold::new(&z));
                        assert_eq!(got[..half], folded[..half], "len {len} case {case}");
                        assert_eq!(got[half..], cells[half..]);
                    }
                }
            });
        }
    }
}

// The steps that extend two values to (v_0, v_1, v_1 - v_0), and the same
// on two coordinates, as grouped.rs builds them.
const STEPS: [(u32, u32, u32); 5] = [(2, 1, 0), (5, 4, 3), (6, 3, 0), (7, 4, 1), (8, 5, 2)];

#[test]
fn grids_match_gl() {
    let mut words = Words(0x6135);
    let mul = gl::emul::<4, 7>;
    for case in 0..4 {
        let w = if case == 0 { [0xffef_ffff_ffff_ffff; 4] } else { words.ext() };
        // As many products as fit between two calls of settle, twice.
        let rounds = 2 * SETTLE / GRIDS + 3;
        let cells: Vec<[[u64; 8]; 4]> =
            (0..rounds * GRIDS).map(|_| std::array::from_fn(|_| cell(&mut words, case))).collect();
        let mut want = [[0; 4]; 9];
        for x in &cells {
            let mut grid = [[0; 8]; 9];
            [grid[0], grid[1], grid[3], grid[4]] = *x;
            for (d, a, b) in STEPS {
                let (a, b) = (grid[a as usize], grid[b as usize]);
                grid[d as usize] = std::array::from_fn(|k| gl::sub(a[k], b[k]));
            }
            for (want, x) in want.iter_mut().zip(&grid) {
                *want = gl::eadd(want, &mul(&half(x, 0), &half(x, 1)));
            }
        }
        on_each!(|k, _ops| {
            let mut sums = [CellSums::default(); 9];
            let mut grid = [[Line([7; 8]); GRIDS]; 9];
            let mut added = 0;
            for (i, part) in cells.chunks(GRIDS).enumerate() {
                // Fewer grids than fit must leave the others out.
                for count in if i == 0 { vec![1, GRIDS - 1] } else { vec![part.len()] } {
                    let skip = if i == 0 && count > 1 { 1 } else { 0 };
                    for (g, x) in part[skip..skip + count].iter().enumerate() {
                        for (at, x) in [0, 1, 3, 4].into_iter().zip(x) {
                            grid[at][g] = Line(*x);
                        }
                    }
                    if added + count > SETTLE {
                        k.settle(&mut sums);
                        added = 0;
                    }
                    k.grid_cells(&STEPS, count, &mut grid, &mut sums);
                    added += count;
                }
            }
            assert_eq!(sums.map(|s| s.total()), want, "case {case}");
            k.settle(&mut sums);
            assert_eq!(sums.map(|s| s.total()), want, "case {case}");
            // The row weight on the first element of each cell only.
            let mut scaled: Vec<[u64; 8]> = cells.iter().flatten().copied().collect();
            k.scale(&mut scaled, &Fold::first(&w));
            for (y, x) in scaled.iter().zip(cells.iter().flatten()) {
                assert_eq!((half(y, 0), half(y, 1)), (mul(&w, &half(x, 0)), half(x, 1)));
            }
        });
    }
}

#[test]
fn base_grids_match_gl() {
    let mut words = Words(0x7246);
    // Two coordinates: blocks of four columns, SETTLE pairs of them.
    let (span, pairs) = (4, SETTLE);
    let n = 2 * span * pairs;
    for case in 0..6 {
        let ext = |words: &mut Words| if case == 0 { [0xffef_ffff_ffff_ffff; 4] } else { words.ext() };
        let b: Vec<[u64; 4]> = (0..n).map(|_| ext(&mut words)).collect();
        let d: Vec<[u64; 4]> = (0..n).map(|_| ext(&mut words)).collect();
        let x: Vec<u64> = (0..n)
            .map(|i| match case {
                0 => [0, 0xffef_ffff_ffff_ffff][i % 2],
                1 => words.within(1 << 39),
                2 => words.within(8),
                3 => words.canonical(),
                4 => [1 << 39, P - (1 << 39), P - (1 << 39) - 1, 0][i % 4],
                _ if words.raw() % 30 == 0 => words.canonical(),
                _ => words.within(1 << 20),
            })
            .collect();
        let mut want = [[0; 4]; 9];
        for (q, x) in x.chunks_exact(span).enumerate() {
            let mut grid = [(0, [0; 4]); 9];
            for (t, at) in [0, 1, 3, 4].into_iter().enumerate() {
                let i = q * span + t;
                grid[at] = (x[t], gl::eadd(&b[i], &gl::emul_base(&d[i], x[t])));
            }
            for (d, a, b) in STEPS {
                let (a, b) = (grid[a as usize], grid[b as usize]);
                grid[d as usize] = (gl::sub(a.0, b.0), gl::esub(&a.1, &b.1));
            }
            for (want, (u, v)) in want.iter_mut().zip(&grid) {
                *want = gl::eadd(want, &gl::emul_base(v, *u));
            }
        }
        let cols = PairColumns::new(&b, &d, span);
        on_each!(|k, _ops| {
            let mut grid = [[Line([7; 8]); 2]; 9];
            let mut sums = [[Line::ZERO; 3]; 9];
            for (p, x) in x.chunks_exact(2 * span).enumerate() {
                k.grid_base(&cols, p * span, x, &[0, 1, 3, 4], &STEPS, &mut grid, &mut sums);
            }
            let mut got = [[0; 4]; 9];
            k.half_totals(&sums, &mut got);
            assert_eq!(got, want, "case {case}");
        });
    }
}

#[test]
fn moments_match_gl() {
    let mut words = Words(0x5791);
    let per = 3;
    for groups in [1usize, 2, 7, GROUPS] {
        for case in 0..14 {
            let rows = 8 * groups;
            let w: Vec<[u64; 4]> = (0..rows)
                .map(|_| if case == 0 { [0xffef_ffff_ffff_ffff; 4] } else { words.ext() })
                .collect();
            // Bounds of the cells of the two quads, and one cell at an edge.
            let (bound, edge, sizes) = match case {
                0 => ([1 << 39, 1 << 39], Some((1 << 39) - 1), [Size::Wide; 2]),
                1 => ([1 << 19, 1 << 19], None, [Size::Small; 2]),
                2 => ([1 << 19, 1 << 39], None, [Size::Small, Size::Wide]),
                3 => ([1 << 39, 8], None, [Size::Wide, Size::Small]),
                4 => ([8, 8], Some((1 << 19) - 1), [Size::Small; 2]),
                5 => ([8, 8], Some(1 << 19), [Size::Wide, Size::Small]),
                6 => ([8, 8], Some(P - (1 << 19)), [Size::Small; 2]),
                7 => ([8, 8], Some(P - (1 << 19) - 1), [Size::Wide, Size::Small]),
                8 => ([8, 8], Some((1 << 39) - 1), [Size::Wide, Size::Small]),
                9 => ([8, 8], Some(1 << 39), [Size::Large, Size::Small]),
                10 => ([8, 1 << 39], Some(P - (1 << 39)), [Size::Wide; 2]),
                11 => ([8, 8], Some(P - (1 << 39) - 1), [Size::Large, Size::Small]),
                12 => ([1, 1], None, [Size::Small; 2]),
                _ => ([8, 8], Some(words.raw() % (P - (2 << 39)) + (1 << 39)), [Size::Large, Size::Small]),
            };
            let mut x: Vec<[u64; 8]> = (0..rows)
                .map(|_| std::array::from_fn(|c| words.within(bound[c / 4])))
                .collect();
            if case == 0 {
                x.fill([(1 << 39) - 1; 8]);
            }
            // Bounds of 2^39 and 2^19 must be reached for the class to be
            // the expected one.
            for (q, &b) in bound.iter().enumerate() {
                if b == 1 << 39 {
                    x[0][4 * q + 1] = P - (1 << 39) + 1;
                }
            }
            if let Some(e) = edge {
                let at = words.raw() as usize % rows;
                x[at][at % 4] = e;
            }
            // The columns are the middle line of three per row.
            let raw: Vec<u64> = x
                .iter()
                .flat_map(|x| [[P - 1; 8], *x, [5; 8]].concat())
                .collect();
            let total = w.iter().fold([0; 4], |s, w| gl::eadd(&s, w));
            on_each!(|k, _ops| {
                let mut shifted = vec![Line::ZERO; rows * per];
                for (x, y) in raw.chunks_exact(8 * per).zip(shifted.chunks_exact_mut(per)) {
                    k.shift_cells(x, y);
                }
                assert!(shifted.iter().flat_map(|x| x.0).zip(&raw).all(|(y, &x)| y == gl::add(x, SHIFT)));
                let mut sums = [QuadSums::ZERO; 2];
                let mut tmp = MomentTmp::new();
                // Twice: the second call adds to the first.
                for _ in 0..2 {
                    let got = k.moments(&shifted[1..], per, &row_weights(&w), &mut tmp, &mut sums);
                    assert_eq!(got, sizes, "groups {groups} case {case}");
                    for (sums, size) in sums.iter_mut().zip(got) {
                        assert_eq!(sums.weigh(size, &total), size != Size::Large);
                    }
                }
                for q in 0..2 {
                    let got = sums[q].moments();
                    for (m, got) in got.iter().enumerate() {
                        let value = |r: usize| {
                            let x = &x[r][4 * q..4 * q + 4];
                            if m < 4 {
                                x[m]
                            } else {
                                gl::mul(x[PAIRS[m - 4].0], x[PAIRS[m - 4].1])
                            }
                        };
                        let want: [u64; 4] = std::array::from_fn(|c| {
                            let s = dot((0..rows).map(|r| (w[r][c], value(r))));
                            if sizes[q] == Size::Large { 0 } else { gl::add(s, s) }
                        });
                        assert_eq!(*got, want, "groups {groups} case {case} quad {q} moment {m}");
                    }
                }
            });
        }
    }
}

#[test]
fn longest_layer_rows_match_gl() {
    // BLOCK edges into one output, with the largest limbs on both sides.
    let top = 0xffef_ffff_ffff_ffff;
    let mut words = Words(0x6802);
    // Around the bound of the one-product square.
    let near = [EPS, EPS + 1, EPS + 2, 1 << 33, P - EPS, P - EPS - 1, P - EPS - 2, 3];
    for case in 0..5 {
        let m = BLOCK;
        let x: Vec<[u64; 8]> = (0..m)
            .map(|_| match case {
                0 => [top - SHIFT; 8],
                1 => std::array::from_fn(|_| words.within(1 << 39)),
                2 => {
                    let one = near[words.raw() as usize % 7];
                    std::array::from_fn(|r| if r == 5 { one } else { words.within(1 << 32) })
                }
                _ => std::array::from_fn(|_| words.any()),
            })
            .collect();
        let edges: Vec<(u32, u64)> = (0..m)
            .map(|i| (i as u32, if case < 2 { top } else { words.canonical() }))
            .collect();
        let bias = words.canonical();
        // Output 0: all linear; output 1: three quarters linear, the rest
        // squares; output 2: no edges.
        let part = 3 * m / 4;
        let linear = [&edges[..], &edges[..part]].concat();
        let square = &edges[part..];
        let constant = [layer_constant(bias, &edges), layer_constant(bias, &edges[..part]), bias];
        let shifted: Vec<u32> = edges.iter().map(|e| e.0).collect();
        let squared: Vec<u32> = square.iter().map(|e| e.0).collect();
        let layer = Edges {
            constant: &constant,
            shifted: &shifted,
            squared: &squared,
            linear: (&[0, m as u32, (m + part) as u32, (m + part) as u32], &linear),
            square: (&[0, 0, (m - part) as u32, (m - part) as u32], square),
        };
        let want: [[u64; 8]; 3] = std::array::from_fn(|j| {
            std::array::from_fn(|r| {
                let mut s = Acc::new(bias);
                for &(i, c) in &edges[..[m, part, 0][j]] {
                    s.mac(c, x[i as usize][r]);
                }
                if j == 1 {
                    for &(i, c) in square {
                        s.mac(c, gl::mul(x[i as usize][r], x[i as usize][r]));
                    }
                }
                s.get()
            })
        });
        on_each!(|k, _ops| {
            let mut out = [[0; 8]; 3];
            // Stale working storage must not matter.
            let mut squares = vec![[u64::MAX; 8]; m];
            for stale in [false, true] {
                let mut big = vec![stale; 2 * m];
                k.layer(&layer, &mut x.clone(), &mut out, &mut squares, &mut big);
                assert_eq!(out, want, "case {case}");
            }
        });
    }
}

#[test]
fn scaled_sums_and_loads_match_gl() {
    let mut words = Words(0x8024);
    for n in [0usize, 1, 7, 8, 9, 64, 2048] {
        for case in 0..4 {
            let c = [0, 1, P - 1, words.canonical()][case];
            let y: Vec<u64> = (0..n).map(|_| words.canonical()).collect();
            let x: Vec<u64> = (0..n).map(|_| words.any()).collect();
            on_each!(|k, _ops| {
                let mut got = y.clone();
                k.add_scaled(&mut got, &x, c);
                assert!((0..n).all(|i| got[i] == gl::add(y[i], gl::mul(c, x[i]))));
            });
        }
    }
    // Two calls of three and five steps into tiles of eight words.
    let coeffs: Vec<[u64; 8]> = (0..8).map(|_| cell(&mut words, 2)).collect();
    let start: [u64; 8] = std::array::from_fn(|_| words.canonical());
    let step = words.canonical();
    on_each!(|k, _ops| {
        let mut tiles = [[0u64; 8]; 8];
        let mut powers = start;
        {
            let mut tiles = tiles.each_mut().map(|t| &mut t[..]);
            k.fft_load_one(&coeffs[..3], 0, &mut powers, step, &mut tiles);
            k.fft_load_one(&coeffs[3..], 3, &mut powers, step, &mut tiles);
        }
        let mut p = start;
        for (m, x) in coeffs.iter().enumerate() {
            for e in 0..8 {
                assert_eq!(tiles[e][crate::ntt::reverse(m, 3)], gl::mul(x[e], p[e]));
                p[e] = gl::mul(p[e], step);
            }
        }
        assert_eq!(powers, p);
    });
}

#[test]
fn gather_and_spread() {
    let mut words = Words(0x7913);
    for n in [1usize, 2, 7, 8, 9, 16, 31, 2048] {
        let x: Vec<u64> = (0..8 * n).map(|_| words.any()).collect();
        on_each!(|k, _ops| {
            let mut y = vec![[0; 8]; n];
            k.gather(&x, &mut y);
            for (i, y) in y.iter().enumerate() {
                assert_eq!(*y, std::array::from_fn(|r| x[r * n + i]));
            }
            let mut z = vec![0; 8 * n];
            k.spread(&y, &mut z);
            assert_eq!(z, x);
        });
    }
}
