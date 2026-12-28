// The packed kernels. avx512.rs and model.rs include this file after
// defining the vector type V (eight words), the lane mask Mask and the
// operations on them; packed! adds the target features in avx512.rs.
//
// Products are summed in limbs of 52 bits: a pair (s0, s1) stands for
// s0 + 2^52 s1 and a triple adds 2^104 s2, per lane. lo52 and hi52 add at
// most 2^52 - 1 to a limb, so a limb takes 4,096 of them; each kernel
// states its own bound. A word is its low 52 bits, which lo52 and hi52 read
// from the word itself, plus 2^52 times its high 12 bits. Every kernel
// returns canonical words, so it equals the gl.rs code word for word.

const EPS: u64 = 0xffff_ffff;

packed! {
fn zero() -> V {
    splat(0)
}
// Canonical residue of any word.
fn canon(x: V) -> V {
    min(x, sub(x, splat(P)))
}
// a - b mod p for b <= p, canonical if a is.
fn sub_p(a: V, b: V) -> V {
    add_if(sub(a, b), lt(a, b), splat(P))
}
// a + b mod p for canonical a and b.
fn add_p(a: V, b: V) -> V {
    sub_p(a, sub(splat(P), b))
}
// Canonical residue of lo + 2^64 hi: gl::reduce128 per lane.
fn reduce128(lo: V, hi: V) -> V {
    let eps = splat(EPS);
    let top = shr::<32>(hi);
    let t = sub_if(sub(lo, top), lt(lo, top), eps);
    let u = mul32(hi, eps);
    let r = add(t, u);
    canon(add_if(r, lt(r, u), eps))
}
// a b mod p for any words a and b, with bh = b >> 32.
fn mul_p(a: V, b: V, bh: V) -> V {
    let ah = shr::<32>(a);
    let (ll, hl) = (mul32(a, b), mul32(ah, b));
    let (lh, hh) = (mul32(a, bh), mul32(ah, bh));
    let t = add(hl, shr::<32>(ll));
    let u = add(lh, and(t, splat(EPS)));
    reduce128(join32(ll, u), add(add(hh, shr::<32>(t)), shr::<32>(u)))
}
// Canonical residue of s0 + 2^52 s1, for s1 + (s0 >> 52) < 2^64.
fn reduce2(s0: V, s1: V) -> V {
    reduce128(add(s0, shl::<52>(s1)), shr::<12>(add(s1, shr::<52>(s0))))
}
// The same plus 2^104 s2 for s2 < 2^55: 2^104 = -2^8 mod p.
fn reduce3(s0: V, s1: V, s2: V) -> V {
    sub_p(reduce2(s0, s1), shl::<8>(s2))
}
// x + SHIFT mod p for any word x, below p.
fn shifted(x: V) -> V {
    sub_p(x, splat(P - SHIFT))
}
// Row i of the result is column i of x.
fn transpose(x: [V; 8]) -> [V; 8] {
    let (a0, a1) = (even(x[0], x[1]), odd(x[0], x[1]));
    let (a2, a3) = (even(x[2], x[3]), odd(x[2], x[3]));
    let (a4, a5) = (even(x[4], x[5]), odd(x[4], x[5]));
    let (a6, a7) = (even(x[6], x[7]), odd(x[6], x[7]));
    let (b0, b2) = (pairs02(a0, a2), pairs13(a0, a2));
    let (b1, b3) = (pairs02(a1, a3), pairs13(a1, a3));
    let (c0, c2) = (pairs02(a4, a6), pairs13(a4, a6));
    let (c1, c3) = (pairs02(a5, a7), pairs13(a5, a7));
    [
        pairs02(b0, c0),
        pairs02(b1, c1),
        pairs02(b2, c2),
        pairs02(b3, c3),
        pairs13(b0, c0),
        pairs13(b1, c1),
        pairs13(b2, c2),
        pairs13(b3, c3),
    ]
}
// Lane i is the sum of the lanes of x[i].
fn across(x: [V; 8]) -> V {
    let a = add(even(x[0], x[1]), odd(x[0], x[1]));
    let b = add(even(x[2], x[3]), odd(x[2], x[3]));
    let c = add(even(x[4], x[5]), odd(x[4], x[5]));
    let d = add(even(x[6], x[7]), odd(x[6], x[7]));
    let e = add(pairs02(a, b), pairs13(a, b));
    let f = add(pairs02(c, d), pairs13(c, d));
    add(pairs02(e, f), pairs13(e, f))
}

// ---- Wire sumcheck (local/fast.rs) ----

// Sums over blocks of consecutive columns: see Columns. x holds the cells
// of out.len() blocks from block `first` on. A cell x enters as
// y = x + SHIFT mod p, which is below 2^40 for |x| < 2^39; the constant
// terms of Columns take the shift out again. Then the high limb times y has
// at most 52 bits and three limb products per cell are exact; a block with
// a larger y adds the other four. At most BLOCK cells per block: s1 + t1
// stays below 3 BLOCK 2^52 + 2^12 < 2^64.
fn block_sums(cols: &Columns, first: usize, x: &[u64], out: &mut [[u64; 8]]) {
    assert!(x.len() <= BLOCK && x.len() % 8 == 0 && x.len() == out.len() * cols.size);
    let mut y = [0u64; BLOCK];
    let mut big = [false; BLOCK / 8];
    let limit = splat(1 << 40);
    for ((x, y), big) in x.as_chunks::<8>().0.iter().zip(y.as_chunks_mut::<8>().0).zip(&mut big) {
        let v = shifted(load(x));
        *big = lt(v, limit) != 0xff;
        store(y, v);
    }
    let y = &y[..x.len()];
    match cols.size {
        2 => sums_of::<2>(cols, first, y, &big, out),
        4 => sums_of::<4>(cols, first, y, &big, out),
        8 => sums_of::<8>(cols, first, y, &big, out),
        16 => sums_of::<16>(cols, first, y, &big, out),
        _ => sums_of::<0>(cols, first, y, &big, out),
    }
}
// block_sums on the shifted cells for blocks of SIZE columns, any size if
// SIZE = 0. big marks the groups of eight cells with a y of 2^40 or more.
fn sums_of<const SIZE: usize>(cols: &Columns, first: usize, y: &[u64], big: &[bool; BLOCK / 8], out: &mut [[u64; 8]]) {
    let size = if SIZE == 0 { cols.size } else { SIZE };
    let at = first * size..first * size + y.len();
    let (lo, hi) = (cols.lo[at.clone()].chunks_exact(size), cols.hi[at].chunks_exact(size));
    let blocks = lo.zip(hi).zip(&cols.constant[first..]).zip(y.chunks_exact(size)).zip(out);
    for (q, ((((lo, hi), [c0, c1]), y), out)) in blocks.enumerate() {
        let (mut s0, mut s1, mut t1) = (load(&c0.0), load(&c1.0), zero());
        for ((lo, hi), &y) in lo.iter().zip(hi).zip(y) {
            let (lo, y) = (load(&lo.0), splat(y));
            s0 = lo52(s0, lo, y);
            s1 = hi52(s1, lo, y);
            t1 = lo52(t1, load(&hi.0), y);
        }
        let mut r = add(s1, t1);
        let g = q * size / 8;
        let wide = if size <= 8 { big[g] } else { big[g..g + size / 8].contains(&true) };
        if wide {
            let mut s2 = zero();
            for ((lo, hi), &y) in lo.iter().zip(hi).zip(y) {
                let (lo, hi) = (load(&lo.0), load(&hi.0));
                let (y0, y1) = (splat(y), splat(y >> 52));
                r = lo52(r, lo, y1);
                s2 = lo52(hi52(hi52(s2, hi, y0), lo, y1), hi, y1);
            }
            r = reduce3(s0, r, s2);
        } else {
            r = reduce2(s0, r);
        }
        store(out, r);
    }
}

// Adds the lane products u v of any words to a limb triple: one product
// adds less than 2^52 to s0, 3 2^52 to s1 and 2^25 to s2.
fn add_product(s: &mut [V; 3], u: V, v: V) {
    let (uh, vh) = (shr::<52>(u), shr::<52>(v));
    s[0] = lo52(s[0], u, v);
    s[1] = lo52(lo52(hi52(s[1], u, v), u, vh), uh, v);
    s[2] = lo52(hi52(hi52(s[2], u, vh), uh, v), uh, vh);
}
// Adds the 16 products u_i v_j of a cell x = (u, v) to two limb triples:
// lanes u_0 v_0..3, u_1 v_3 v_0 v_1 v_2 and u_2 v_2 v_3 v_0 v_1,
// u_3 v_1 v_2 v_3 v_0, so that lane k and lane 4 + k belong to Z^k or to
// Z^(4 + k). idx = cell_index().
fn cell_products(s: &mut [[V; 3]; 2], x: V, idx: &[V; 4]) {
    add_product(&mut s[0], perm(x, idx[0]), perm(x, idx[1]));
    add_product(&mut s[1], perm(x, idx[2]), perm(x, idx[3]));
}
fn cell_index() -> [V; 4] {
    [
        load(&[0, 0, 0, 0, 1, 1, 1, 1]),
        load(&[4, 5, 6, 7, 7, 4, 5, 6]),
        load(&[2, 2, 2, 2, 3, 3, 3, 3]),
        load(&[6, 7, 4, 5, 5, 6, 7, 4]),
    ]
}
// The sums of x.u x.v and of (y - x).u (y - x).v over the pairs (x, y) of
// consecutive cells, in F_p[Z]/(Z^4 - 7). At most 1,024 pairs between
// reductions: s1 stays below 3,072 2^52 < 2^64.
fn round(cells: &[[u64; 8]]) -> [[u64; 4]; 2] {
    assert!(cells.len() % 2 == 0, "round() takes pairs of cells");
    let idx = cell_index();
    let mut total = [[0u64; 4]; 2];
    for part in cells.chunks(2048) {
        let mut c = [[zero(); 3]; 2];
        let mut l = [[zero(); 3]; 2];
        for [x, y] in part.as_chunks::<2>().0 {
            let (x, y) = (load(x), load(y));
            cell_products(&mut c, x, &idx);
            cell_products(&mut l, sub_p(y, x), &idx);
        }
        for (total, s) in total.iter_mut().zip([c, l]) {
            let (mut a, mut b) = ([0; 8], [0; 8]);
            store(&mut a, reduce3(s[0][0], s[0][1], s[0][2]));
            store(&mut b, reduce3(s[1][0], s[1][1], s[1][2]));
            *total = gl::eadd(total, &quartic(&a, &b));
        }
    }
    total
}

// One index i of z (y - x): the products of coefficient i of both elements
// of d = d0 + 2^40 d1 with row i of the matrix of z.
fn fold_step(s: (V, V), d0: V, d1: V, z: &FoldRow) -> (V, V) {
    let (lo, up) = (load(&z.lo.0), load(&z.lo40.0));
    let s0 = lo52(lo52(s.0, d0, lo), d1, up);
    let s1 = lo52(hi52(s.1, d0, lo), d0, load(&z.hi.0));
    (s0, lo52(hi52(s1, d1, up), d1, load(&z.hi40.0)))
}
// cells[i] = x + z (y - x) for x = cells[2 i], y = cells[2 i + 1] and
// i < half, for both elements of a cell. s1 takes 16 limb products.
fn fold(cells: &mut [[u64; 8]], half: usize, z: &Fold) {
    assert!(2 * half <= cells.len());
    for i in 0..half {
        let (x, y) = (load(&cells[2 * i]), load(&cells[2 * i + 1]));
        let d = sub_p(y, x);
        let (d0, d1) = (and(d, splat((1 << 40) - 1)), shr::<40>(d));
        let s = (and(x, splat((1 << 52) - 1)), shr::<52>(x));
        let s = fold_step(s, quad::<0>(d0), quad::<0>(d1), &z.0[0]);
        let s = fold_step(s, quad::<1>(d0), quad::<1>(d1), &z.0[1]);
        let s = fold_step(s, quad::<2>(d0), quad::<2>(d1), &z.0[2]);
        let s = fold_step(s, quad::<3>(d0), quad::<3>(d1), &z.0[3]);
        store(&mut cells[i], reduce2(s.0, s.1));
    }
}

// ---- Grouped passes of the replayed prover (local/grouped.rs) ----

// Every cell times the matrix of m.
fn scale(cells: &mut [[u64; 8]], m: &Fold) {
    for cell in cells {
        let x = load(cell);
        let (d0, d1) = (and(x, splat((1 << 40) - 1)), shr::<40>(x));
        let s = fold_step((zero(), zero()), quad::<0>(d0), quad::<0>(d1), &m.0[0]);
        let s = fold_step(s, quad::<1>(d0), quad::<1>(d1), &m.0[1]);
        let s = fold_step(s, quad::<2>(d0), quad::<2>(d1), &m.0[2]);
        let s = fold_step(s, quad::<3>(d0), quad::<3>(d1), &m.0[3]);
        store(cell, reduce2(s.0, s.1));
    }
}
// One pass over GRIDS grids side by side, of which `count` are used: the
// extension grid[d] = grid[a] - grid[b] for each step (d, a, b) in order,
// then the products of the cells of each entry, added to its sums.
fn grid_cells(steps: &[(u32, u32, u32)], count: usize, grid: &mut [[Line; GRIDS]], sums: &mut [CellSums]) {
    for &(d, a, b) in steps {
        for i in 0..count {
            let y = sub_p(load(&grid[a as usize][i].0), load(&grid[b as usize][i].0));
            store(&mut grid[d as usize][i].0, y);
        }
    }
    let idx = cell_index();
    for (cells, sums) in grid.iter().zip(sums) {
        let limb = |i: usize| load(&sums.0[i].0);
        let mut s = [[limb(0), limb(1), limb(2)], [limb(3), limb(4), limb(5)]];
        for x in &cells[..count] {
            cell_products(&mut s, load(&x.0), &idx);
        }
        for i in 0..6 {
            store(&mut sums.0[i].0, s[i / 3][i % 3]);
        }
    }
}
// Carries, after which s0 and s1 are below 2^52.
fn settle(sums: &mut [CellSums]) {
    let low = splat((1 << 52) - 1);
    for sums in sums {
        for s in sums.0.as_chunks_mut::<3>().0 {
            let s0 = load(&s[0].0);
            let s1 = add(load(&s[1].0), shr::<52>(s0));
            let s2 = add(load(&s[2].0), shr::<52>(s1));
            store(&mut s[0].0, and(s0, low));
            store(&mut s[1].0, and(s1, low));
            store(&mut s[2].0, s2);
        }
    }
}
// Two blocks of base-field cells x, one per half of a vector: u = x and
// v = b + d x are placed on a grid, extended as in grid_cells, and their
// products added to sums. `first` is the first column of the two blocks
// divided by two.
fn grid_base(
    cols: &PairColumns,
    first: usize,
    x: &[u64],
    place: &[usize],
    steps: &[(u32, u32, u32)],
    grid: &mut [[Line; 2]],
    sums: &mut [[Line; 3]],
) {
    let (x0, x1) = x.split_at(x.len() / 2);
    let limit = splat(1 << 40);
    let cols = cols.0[first..].iter();
    for (((&x0, &x1), &at), [lo, hi, c0, c1]) in x0.iter().zip(x1).zip(place).zip(cols) {
        // As in block_sums, with one column per block.
        let u = splat2(x0, x1);
        let y = shifted(u);
        let (lo, hi) = (load(&lo.0), load(&hi.0));
        let s0 = lo52(load(&c0.0), lo, y);
        let s1 = lo52(hi52(load(&c1.0), lo, y), hi, y);
        let v = if lt(y, limit) == 0xff {
            reduce2(s0, s1)
        } else {
            let yh = shr::<52>(y);
            let s2 = lo52(hi52(hi52(zero(), hi, y), lo, yh), hi, yh);
            reduce3(s0, lo52(s1, lo, yh), s2)
        };
        store(&mut grid[at][0].0, u);
        store(&mut grid[at][1].0, v);
    }
    for &(d, a, b) in steps {
        for i in 0..2 {
            let y = sub_p(load(&grid[a as usize][i].0), load(&grid[b as usize][i].0));
            store(&mut grid[d as usize][i].0, y);
        }
    }
    for ([u, v], sums) in grid.iter().zip(sums) {
        let mut s = [load(&sums[0].0), load(&sums[1].0), load(&sums[2].0)];
        add_product(&mut s, load(&u.0), load(&v.0));
        for i in 0..3 {
            store(&mut sums[i].0, s[i]);
        }
    }
}
// The two halves of each limb triple, reduced and added.
fn half_totals(sums: &[[Line; 3]], out: &mut [[u64; 4]]) {
    for (s, out) in sums.iter().zip(out) {
        let mut y = [0; 8];
        store(&mut y, reduce3(load(&s[0].0), load(&s[1].0), load(&s[2].0)));
        *out = std::array::from_fn(|k| gl::add(y[k], y[4 + k]));
    }
}

// ---- Quad moments (local/fast.rs) ----

// out = x + SHIFT mod p, cell by cell.
fn shift_cells(x: &[u64], out: &mut [Line]) {
    for (x, y) in x.as_chunks::<8>().0.iter().zip(out) {
        store(&mut y.0, shifted(load(x)));
    }
}
// Two moments: lanes 0..4 (4..8) are sum_r w_r v_r for the first (second)
// pair of value columns over the rows r, w_r the row weights. Values are v0
// below 2^40, or v0 + 2^52 v1 with v0 < 2^52 and v1 < 2^28 if WIDE. Eight
// GROUPS rows: the sums over lanes stay below 3 128 2^52 < 2^64.
fn two_moments<const WIDE: bool>(v0: [&[Line; GROUPS]; 2], v1: [&[Line; GROUPS]; 2], w: &[[Line; 8]]) -> V {
    let mut sums = [[zero(); 8]; 3];
    for m in 0..2 {
        let (mut s0, mut s1, mut t1, mut s2) = ([zero(); 4], [zero(); 4], [zero(); 4], [zero(); 4]);
        for ((w, v0), v1) in w.iter().zip(v0[m]).zip(v1[m]) {
            let v0 = load(&v0.0);
            for c in 0..4 {
                let (lo, hi) = (load(&w[c].0), load(&w[4 + c].0));
                s0[c] = lo52(s0[c], lo, v0);
                s1[c] = hi52(s1[c], lo, v0);
                t1[c] = lo52(t1[c], hi, v0);
                if WIDE {
                    let v1 = load(&v1.0);
                    s1[c] = lo52(s1[c], lo, v1);
                    s2[c] = lo52(hi52(hi52(s2[c], hi, v0), lo, v1), hi, v1);
                }
            }
        }
        for c in 0..4 {
            sums[0][4 * m + c] = s0[c];
            sums[1][4 * m + c] = add(s1[c], t1[c]);
            sums[2][4 * m + c] = s2[c];
        }
    }
    if WIDE {
        reduce3(across(sums[0]), across(sums[1]), across(sums[2]))
    } else {
        reduce2(across(sums[0]), across(sums[1]))
    }
}
// The 14 weighted moments of two quads of columns over 8 w.len() rows,
// added to sums. cells holds x + SHIFT, one line of eight columns per row,
// `per` lines apart. A quad is Small if |x| < 2^19 throughout: the moments
// are then those of x + 2^19, whose products have 40 bits. It is Wide if
// |x| < 2^39 throughout: moments of x + 2^39, products of 80 bits. Any
// other quad is Large and left to the caller.
fn moments(cells: &[Line], per: usize, w: &[[Line; 8]], tmp: &mut MomentTmp, sums: &mut [QuadSums; 2]) -> [Size; 2] {
    assert!(w.len() <= GROUPS);
    let (mut lo, mut hi) = (splat(u64::MAX), zero());
    for r in 0..8 * w.len() {
        let x = load(&cells[r * per].0);
        lo = min(lo, x);
        hi = max(hi, x);
    }
    let base = splat(SHIFT - SMALL);
    let small = !lt(lo, base) & lt(hi, splat(SHIFT + SMALL));
    let wide = lt(hi, splat(2 * SHIFT));
    for g in 0..w.len() {
        let row = |i: usize| &cells[(8 * g + i) * per].0;
        let x = transpose([
            load(row(0)), load(row(1)), load(row(2)), load(row(3)),
            load(row(4)), load(row(5)), load(row(6)), load(row(7)),
        ]);
        for (t, x) in tmp.columns.iter_mut().zip(x) {
            store(&mut t[g].0, x);
        }
    }
    let mut sizes = [Size::Large; 2];
    for (q, (size, sums)) in sizes.iter_mut().zip(sums).enumerate() {
        let own = 0x0f << (4 * q);
        let MomentTmp { columns, v0, v1 } = tmp;
        let columns = &columns[4 * q..4 * q + 4];
        if small & own == own {
            *size = Size::Small;
            for a in 0..4 {
                for g in 0..w.len() {
                    store(&mut v0[a][g].0, sub(load(&columns[a][g].0), base));
                }
            }
            for (k, &(a, b)) in PAIRS.iter().enumerate() {
                for g in 0..w.len() {
                    let y = mul32(load(&v0[a][g].0), load(&v0[b][g].0));
                    store(&mut v0[4 + k][g].0, y);
                }
            }
            for (k, sum) in sums.small.iter_mut().enumerate() {
                let v = [&v0[2 * k], &v0[2 * k + 1]];
                let y = two_moments::<false>(v, v, w);
                let y = add_p(load(&sum.0), y);
                store(&mut sum.0, y);
            }
        } else if wide & own == own {
            *size = Size::Wide;
            for (k, &(a, b)) in PAIRS.iter().enumerate() {
                for g in 0..w.len() {
                    let (x, y) = (load(&columns[a][g].0), load(&columns[b][g].0));
                    store(&mut v0[4 + k][g].0, lo52(zero(), x, y));
                    store(&mut v1[4 + k][g].0, hi52(zero(), x, y));
                }
            }
            for (k, sum) in sums.wide.iter_mut().enumerate() {
                let y = if k < 2 {
                    let v = [&columns[2 * k], &columns[2 * k + 1]];
                    two_moments::<false>(v, v, w)
                } else {
                    two_moments::<true>([&v0[2 * k], &v0[2 * k + 1]], [&v1[2 * k], &v1[2 * k + 1]], w)
                };
                let y = add_p(load(&sum.0), y);
                store(&mut sum.0, y);
            }
        }
    }
    sizes
}

// ---- Coset FFTs (ntt.rs) ----
//
// The loops over the eight rows of a radix-8 step are written out: the
// compiler then keeps the rows in registers. The const parameter SITE of
// dft8 and fft_rows makes each call a separate instance, which is inlined.

// (a, b) -> (a + t b, a - t b) for the twiddle w = (t, t >> 32).
fn butterfly<const N: usize>(r: &mut [V; N], a: usize, b: usize, w: &(V, V)) {
    let y = mul_p(r[b], w.0, w.1);
    (r[a], r[b]) = (add_p(r[a], y), sub_p(r[a], y));
}
fn butterfly_one<const N: usize>(r: &mut [V; N], a: usize, b: usize) {
    (r[a], r[b]) = (add_p(r[a], r[b]), sub_p(r[a], r[b]));
}
// Half-sizes 1, 2 and 4 on eight rows: w holds x, x^2, x^3 for x the root
// of order 8.
fn dft8<const SITE: usize>(r: &mut [V; 8], w: &[(V, V); 3]) {
    butterfly_one(r, 0, 1);
    butterfly_one(r, 2, 3);
    butterfly_one(r, 4, 5);
    butterfly_one(r, 6, 7);
    butterfly_one(r, 0, 2);
    butterfly_one(r, 4, 6);
    butterfly(r, 1, 3, &w[1]);
    butterfly(r, 5, 7, &w[1]);
    butterfly_one(r, 0, 4);
    butterfly(r, 1, 5, &w[0]);
    butterfly(r, 2, 6, &w[1]);
    butterfly(r, 3, 7, &w[2]);
}
// The stages of half-size 1, 2 and 4 of dit_rows on whole blocks of eight
// rows. One and four lanes take 64 words at a time, rows gathered so that
// every vector holds one row of each block.
fn fft_first(data: &mut [u64], lanes: usize, stages: &[u64]) {
    let root = |k: usize| (splat(stages[k]), splat(stages[k] >> 32));
    let w = [root(5), root(6), root(7)];
    if lanes % 8 == 0 {
        let per = lanes / 8;
        for block in data.as_chunks_mut::<8>().0.chunks_exact_mut(8 * per) {
            for i in 0..per {
                let mut r = [zero(); 8];
                for k in 0..8 {
                    r[k] = load(&block[k * per + i]);
                }
                dft8::<8>(&mut r, &w);
                for k in 0..8 {
                    store(&mut block[k * per + i], r[k]);
                }
            }
        }
        return;
    }
    assert!(lanes == 1 || lanes == 4);
    for b in data.as_chunks_mut::<8>().0.as_chunks_mut::<8>().0 {
        let x = [
            load(&b[0]), load(&b[1]), load(&b[2]), load(&b[3]),
            load(&b[4]), load(&b[5]), load(&b[6]), load(&b[7]),
        ];
        let y = if lanes == 1 {
            let mut r = transpose(x);
            dft8::<1>(&mut r, &w);
            transpose(r)
        } else {
            let mut r = [
                lows(x[0], x[4]), highs(x[0], x[4]), lows(x[1], x[5]), highs(x[1], x[5]),
                lows(x[2], x[6]), highs(x[2], x[6]), lows(x[3], x[7]), highs(x[3], x[7]),
            ];
            dft8::<4>(&mut r, &w);
            [
                lows(r[0], r[1]), lows(r[2], r[3]), lows(r[4], r[5]), lows(r[6], r[7]),
                highs(r[0], r[1]), highs(r[2], r[3]), highs(r[4], r[5]), highs(r[6], r[7]),
            ]
        };
        for k in 0..8 {
            store(&mut b[k], y[k]);
        }
    }
}
// The twiddles, as (t, t >> 32), of the rows in one vector: t[0] for a part
// of a row (L = 8), t[0] and t[1] for two rows (L = 4), t[0..8] for eight.
fn twiddle<const L: usize>(t: &[u64]) -> (V, V) {
    let t = match L {
        1 => load(t.first_chunk().unwrap()),
        4 => splat2(t[0], t[1]),
        _ => splat(t[0]),
    };
    (t, shr::<32>(t))
}
// lg N stages, of half-size h, 2 h, .., N h / 2 rows: parts[k] holds rows
// j0.. of the h rows from row k h on of a block of N h rows. L = 1 or 4:
// one vector holds 8 / L rows; L = 8: a row is lanes / 8 vectors.
fn fft_rows<const N: usize, const L: usize, const SITE: usize>(
    parts: [&mut [u64]; N],
    lanes: usize,
    stages: &[u64],
    h: usize,
    j0: usize,
) {
    let (rows, vectors) = if L == 8 { (1, lanes / 8) } else { (8 / L, 1) };
    let count = parts[0].len() / (8 * vectors);
    let parts = parts.map(|p| &mut p.as_chunks_mut::<8>().0[..count * vectors]);
    for i in 0..count {
        // Row m h + j of the stage of half-size d h has twiddle j of
        // stages[(d + m) h..], for m < d.
        let j = j0 + i * rows;
        let t = |k: usize| &stages[k * h + j..];
        let one = twiddle::<L>(t(1));
        let two = if N > 2 { [twiddle::<L>(t(2)), twiddle::<L>(t(3))] } else { [one; 2] };
        let four = if N > 4 {
            [twiddle::<L>(t(4)), twiddle::<L>(t(5)), twiddle::<L>(t(6)), twiddle::<L>(t(7))]
        } else {
            [one; 4]
        };
        for i in i * vectors..(i + 1) * vectors {
            let mut r = [zero(); N];
            for k in 0..N {
                r[k] = load(&parts[k][i]);
            }
            butterfly(&mut r, 0, 1, &one);
            if N > 2 {
                butterfly(&mut r, 2, 3, &one);
            }
            if N > 4 {
                butterfly(&mut r, 4, 5, &one);
                butterfly(&mut r, 6, 7, &one);
            }
            if N > 2 {
                butterfly(&mut r, 0, 2, &two[0]);
                butterfly(&mut r, 1, 3, &two[1]);
            }
            if N > 4 {
                butterfly(&mut r, 4, 6, &two[0]);
                butterfly(&mut r, 5, 7, &two[1]);
                butterfly(&mut r, 0, 4, &four[0]);
                butterfly(&mut r, 1, 5, &four[1]);
                butterfly(&mut r, 2, 6, &four[2]);
                butterfly(&mut r, 3, 7, &four[3]);
            }
            for k in 0..N {
                store(&mut parts[k][i], r[k]);
            }
        }
    }
}
fn fft_pass<const N: usize>(parts: [&mut [u64]; N], lanes: usize, stages: &[u64], h: usize, j0: usize) {
    match lanes {
        1 => fft_rows::<N, 1, 0>(parts, lanes, stages, h, j0),
        4 => fft_rows::<N, 4, 0>(parts, lanes, stages, h, j0),
        _ => fft_rows::<N, 8, 0>(parts, lanes, stages, h, j0),
    }
}
// Every stage inside a tile of rows in bit-reversed order.
fn fft_tile(data: &mut [u64], lanes: usize, stages: &[u64]) {
    fft_first(data, lanes, stages);
    match lanes {
        1 => fft_inner::<1>(data, lanes, stages),
        4 => fft_inner::<4>(data, lanes, stages),
        _ => fft_inner::<8>(data, lanes, stages),
    }
}
fn fft_inner<const L: usize>(data: &mut [u64], lanes: usize, stages: &[u64]) {
    let rows = data.len() / lanes;
    let mut h = 8;
    while h < rows {
        let n = fft_radix(rows / h);
        match n {
            8 => fft_blocks::<8, L>(data, lanes, stages, h),
            4 => fft_blocks::<4, L>(data, lanes, stages, h),
            _ => fft_blocks::<2, L>(data, lanes, stages, h),
        }
        h *= n;
    }
}
fn fft_blocks<const N: usize, const L: usize>(data: &mut [u64], lanes: usize, stages: &[u64], h: usize) {
    for block in data.chunks_exact_mut(N * h * lanes) {
        let mut parts = block.chunks_exact_mut(h * lanes);
        let parts = std::array::from_fn(|_| parts.next().unwrap());
        fft_rows::<N, L, 1>(parts, lanes, stages, h, 0);
    }
}
// y + c x mod p for canonical y and any x.
fn add_scaled(y: &mut [u64], x: &[u64], c: u64) {
    assert!(y.len() == x.len());
    let (w, wh) = (splat(c), splat(c >> 32));
    let (blocks, rest) = y.as_chunks_mut::<8>();
    for (y, x) in blocks.iter_mut().zip(x.as_chunks::<8>().0) {
        let v = add_p(load(y), mul_p(load(x), w, wh));
        store(y, v);
    }
    for (y, &x) in rest.iter_mut().zip(x.as_chunks::<8>().1) {
        *y = gl::add(*y, gl::mul(c, x));
    }
}
// fft_load for one lane and the steps m, m + 1, ..: coefficient e of
// coeffs[i], times powers[e] step^i, becomes word rev(m + i) of tiles[e].
// The powers of odd and even steps are separate chains of products.
fn fft_load_one(coeffs: &[[u64; 8]], m: usize, powers: &mut [u64; 8], step: u64, tiles: &mut [&mut [u64]; 8]) {
    let bits = tiles[0].len().trailing_zeros() as usize;
    let (s, twice) = (splat(step), gl::mul(step, step));
    let (t, th) = (splat(twice), splat(twice >> 32));
    let mut p = load(powers);
    let mut q = mul_p(p, s, shr::<32>(s));
    for (i, x) in coeffs.iter().enumerate() {
        let mut y = [0; 8];
        store(&mut y, mul_p(load(x), p, shr::<32>(p)));
        let at = crate::ntt::reverse(m + i, bits);
        for (tile, y) in tiles.iter_mut().zip(y) {
            tile[at] = y;
        }
        (p, q) = (q, mul_p(p, t, th));
    }
    store(powers, p);
}
// Coefficient e of lane c, times powers[e], becomes word c of rows[e]. The
// powers are then multiplied by step.
fn fft_load(coeffs: &[[u64; 8]], powers: &mut [u64; 8], step: u64, rows: [&mut [u64]; 8]) {
    let p = load(powers);
    let ph = shr::<32>(p);
    store(powers, mul_p(p, splat(step), splat(step >> 32)));
    if let [x0, x1, x2, x3] = coeffs {
        let mut y = [0; 8];
        let (x0, x1) = (mul_p(load(x0), p, ph), mul_p(load(x1), p, ph));
        let (x2, x3) = (mul_p(load(x2), p, ph), mul_p(load(x3), p, ph));
        let (a, b) = (even(x0, x1), even(x2, x3));
        let (c, d) = (odd(x0, x1), odd(x2, x3));
        let lo = load(&[0, 1, 8, 9, 2, 3, 10, 11]);
        let hi = load(&[4, 5, 12, 13, 6, 7, 14, 15]);
        let halves = [perm2(a, lo, b), perm2(c, lo, d), perm2(a, hi, b), perm2(c, hi, d)];
        for (e, x) in [0, 1, 4, 5].into_iter().zip(halves) {
            store(&mut y, x);
            rows[e].copy_from_slice(&y[..4]);
            rows[e + 2].copy_from_slice(&y[4..]);
        }
    } else {
        assert!(coeffs.len() % 8 == 0);
        let rows = rows.map(|r| r.as_chunks_mut::<8>().0);
        for (i, x) in coeffs.as_chunks::<8>().0.iter().enumerate() {
            let mut r = [zero(); 8];
            for k in 0..8 {
                r[k] = mul_p(load(&x[k]), p, ph);
            }
            let r = transpose(r);
            for k in 0..8 {
                store(&mut rows[k][i], r[k]);
            }
        }
    }
}

// ---- Layer evaluation (fast.rs) ----

// s plus the sum of c cells[i] over the edges (i, c), in limbs
// (s0, s1, t1, s2) with s1 + t1 for the middle one. As in block_sums, three
// limb products are exact for a cell below 2^40; one marked in `big` adds
// the other four. Without such a cell s2 is unchanged, and `wide` too.
fn add_edges(s: [V; 4], wide: &mut bool, edges: &[(u32, u64)], cells: &[[u64; 8]], big: &[bool]) -> [V; 4] {
    let big = &big[..cells.len()];
    let [mut s0, mut s1, mut t1, mut s2] = s;
    for &(i, c) in edges {
        let i = i as usize;
        let (v, c) = (load(&cells[i]), splat(c));
        let ch = shr::<52>(c);
        s0 = lo52(s0, v, c);
        s1 = hi52(s1, v, c);
        t1 = lo52(t1, v, ch);
        if big[i] {
            *wide = true;
            let vh = shr::<52>(v);
            s1 = lo52(s1, vh, c);
            s2 = lo52(hi52(hi52(s2, v, ch), vh, c), vh, ch);
        }
    }
    [s0, s1, t1, s2]
}
// One layer on eight rows, interleaved. Square edges read the reduced
// squares of the cells; linear edges read x + SHIFT, which replaces x and
// which l.constant takes out again. At most BLOCK edges per output.
fn layer(l: &Edges<'_>, x: &mut [[u64; 8]], out: &mut [[u64; 8]], squares: &mut [[u64; 8]], big: &mut [bool]) {
    let limit = splat(1 << 40);
    let (big_x, big_squares) = big.split_at_mut(x.len());
    for &i in l.squared {
        let i = i as usize;
        let v = load(&x[i]);
        // |v| as a signed residue; its square is below p if |v| < 2^32.
        let v = canon(v);
        let v = min(v, sub(splat(P), v));
        let y = if lt(v, splat(1 << 32)) == 0xff { mul32(v, v) } else { mul_p(v, v, shr::<32>(v)) };
        big_squares[i] = lt(y, limit) != 0xff;
        store(&mut squares[i], y);
    }
    for &i in l.shifted {
        let i = i as usize;
        let v = shifted(load(&x[i]));
        big_x[i] = lt(v, limit) != 0xff;
        store(&mut x[i], v);
    }
    for (j, (out, &c)) in out.iter_mut().zip(l.constant).enumerate() {
        let linear = &l.linear.1[l.linear.0[j] as usize..l.linear.0[j + 1] as usize];
        let square = &l.square.1[l.square.0[j] as usize..l.square.0[j + 1] as usize];
        if linear.is_empty() && square.is_empty() {
            // The constant is the bias, a canonical word.
            *out = [c; 8];
            continue;
        }
        let mut wide = false;
        let s = [splat(c & ((1 << 52) - 1)), splat(c >> 52), zero(), zero()];
        let s = add_edges(s, &mut wide, linear, x, big_x);
        let [s0, s1, t1, s2] = add_edges(s, &mut wide, square, squares, big_squares);
        let s1 = add(s1, t1);
        store(out, if wide { reduce3(s0, s1, s2) } else { reduce2(s0, s1) });
    }
}
// Eight rows of x.len() / 8 cells each, interleaved: out[i][r] is cell i of
// row r.
fn gather(x: &[u64], out: &mut [[u64; 8]]) {
    let n = x.len() / 8;
    assert!(x.len() == 8 * out.len());
    for i in (0..n / 8 * 8).step_by(8) {
        let row = |r: usize| x[r * n + i..].first_chunk().unwrap();
        let y = transpose([
            load(row(0)), load(row(1)), load(row(2)), load(row(3)),
            load(row(4)), load(row(5)), load(row(6)), load(row(7)),
        ]);
        for (out, y) in out[i..i + 8].iter_mut().zip(y) {
            store(out, y);
        }
    }
    for i in n / 8 * 8..n {
        out[i] = std::array::from_fn(|r| x[r * n + i]);
    }
}
// The inverse of gather.
fn spread(x: &[[u64; 8]], out: &mut [u64]) {
    let n = x.len();
    assert!(out.len() == 8 * n);
    let (blocks, rest) = x.as_chunks::<8>();
    for (b, x) in blocks.iter().enumerate() {
        let y = transpose([
            load(&x[0]), load(&x[1]), load(&x[2]), load(&x[3]),
            load(&x[4]), load(&x[5]), load(&x[6]), load(&x[7]),
        ]);
        for r in 0..8 {
            store(out[r * n + 8 * b..].first_chunk_mut().unwrap(), y[r]);
        }
    }
    for (i, x) in rest.iter().enumerate() {
        for r in 0..8 {
            out[r * n + 8 * blocks.len() + i] = x[r];
        }
    }
}
}
