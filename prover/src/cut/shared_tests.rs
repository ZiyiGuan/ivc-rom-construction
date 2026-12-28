//! Version 6 certificates, fronts, solo openings and shared tests on a
//! small nibble circuit, with tamper cases at small scale.
use super::shared::*;
use super::Cut;
use crate::open::shared::SharedPlan;
use crate::{auth::Rule, lg, pace, Layer, Machine, Pace, Plan, Record, Row, Switch, E, MOD};

const LIVE: usize = 8;
const WIDTH: usize = 16;

// The rotating nibble machine of cut/nibbles.rs.
fn machine() -> Machine {
    let copy = (0..WIDTH).map(|i| (0, vec![(i, 1, 0)])).collect();
    let mut out = vec![(0, vec![]); WIDTH];
    for (i, row) in out[..LIVE - 1].iter_mut().enumerate() {
        *row = (0, vec![(i + 1, 1, 0)]);
    }
    out[LIVE - 1] = (15, vec![(0, MOD - 1, 0)]);
    out[LIVE] = (0, vec![(0, 0, 1)]);
    Machine::new(vec![Layer::new(WIDTH, copy), Layer::new(WIDTH, out)])
}
fn lift(x: &[u64]) -> (Vec<u64>, Vec<u64>) {
    let mut row = vec![0; WIDTH];
    row[..LIVE].copy_from_slice(x);
    row[LIVE] = x[0] * x[0];
    let mut next = x.to_vec();
    next.rotate_left(1);
    next[LIVE - 1] = 15 - x[0];
    (row, next)
}
fn run(x: &[u64], n: usize) -> Vec<u64> {
    (0..n).fold(x.to_vec(), |v, _| lift(&v).1)
}
fn rows(x: &[u64], n: usize) -> Vec<u64> {
    let mut state = x.to_vec();
    let mut out = vec![];
    for _ in 0..n {
        let (row, next) = lift(&state);
        out.extend(row);
        state = next;
    }
    out
}
fn switches(list: &[(usize, usize, usize)]) -> Vec<Switch> {
    list.iter()
        .map(|&(expansion, radix, u)| Switch {
            expansion,
            radix,
            u,
        })
        .collect()
}
fn plan(n: usize, l: usize, u: usize, list: &[(usize, usize, usize)]) -> Plan {
    Plan {
        n,
        g: WIDTH,
        l,
        b: 4,
        u,
        layers: switches(list),
    }
}

struct Cover<'a> {
    cuts: Vec<Cut<'a>>,
    spans: Vec<(u64, Vec<u64>, Vec<u64>)>,
}
impl<'a> Cover<'a> {
    fn new(m: &'a Machine, plans: &'a [Plan], bits: u32, rule: Rule) -> Self {
        Self::starting(m, plans, bits, rule, vec![3, 15, 0, 9, 12, 5, 7, 1])
    }
    fn starting(m: &'a Machine, plans: &'a [Plan], bits: u32, rule: Rule, x0: Vec<u64>) -> Self {
        let mut x = x0;
        let mut s = 0;
        let mut spans = vec![];
        for a in plans {
            let y = run(&x, a.n);
            spans.push((s, x.clone(), y.clone()));
            s += a.n as u64;
            x = y;
        }
        let cuts = plans
            .iter()
            .map(|a| Cut::version6(m, a, LIVE, bits, rule, 15).with_cache())
            .collect();
        Self { cuts, spans }
    }
    fn front(&self, i: usize) -> Front {
        let (s, x, y) = &self.spans[i];
        pace::now(self.cuts[i].front_paced(*s, x, y, &mut Pace::unlimited(), lift))
    }
    fn check(&self, sp: &SharedPlan, fronts: &[Vec<u8>], opening: &[u8]) -> crate::Res<()> {
        let mut views = vec![];
        for (i, f) in fronts.iter().enumerate() {
            let (s, x, y) = &self.spans[i];
            views.push(self.cuts[i].read_front(*s, x, y, f)?);
        }
        shared_verify(sp, self.cuts.iter().zip(views).collect(), opening, &mut vec![])
    }
}

fn shared_plan(l: usize, u: usize, list: &[(usize, usize, usize)], bits: u32, rule: Rule) -> SharedPlan {
    SharedPlan {
        l,
        b: 4,
        u,
        layers: switches(list),
        bits,
        symbols: 16,
        rule,
    }
}

// Prove one shared test: every member but the last is kept by its tags,
// the last one is the arrival with its full tree.
fn prove_cover(c: &Cover<'_>, sp: &SharedPlan, keep_all: bool) -> (Vec<Vec<u8>>, Vec<u8>, Vec<Option<Kept>>) {
    let k = c.cuts.len();
    let mut fronts = vec![];
    let mut members = vec![];
    for i in 0..k {
        let f = c.front(i);
        fronts.push(f.bytes.clone());
        if i + 1 < k {
            let (_, x, _) = &c.spans[i];
            members.push(SharedMember::Older {
                cut: &c.cuts[i],
                kept: c.cuts[i].keep(f),
                starts: rows(x, c.cuts[i].plan().n),
                keep: keep_all,
            });
        } else {
            members.push(SharedMember::Arrival {
                cut: &c.cuts[i],
                front: f,
                keep: keep_all,
            });
        }
    }
    let (opening, kept) = shared_prove(sp, members);
    (fronts, opening, kept)
}

#[test]
fn shared_tests_accept_honest_covers_and_reject_tampering() {
    let m = machine();
    for rule in [Rule::Short, Rule::Full] {
        for (ns, list) in [
            (vec![32, 16], vec![(4, 4, 5)]),
            (vec![16, 16, 8], vec![(4, 2, 5), (4, 2, 5)]),
            (vec![32, 16, 16, 8], vec![(4, 4, 5)]),
        ] {
            let (l, u, bits) = (64, 7, 3);
            let plans: Vec<_> = ns.iter().map(|&n| plan(n, l, u, &list)).collect();
            let c = Cover::new(&m, &plans, bits, rule);
            let sp = shared_plan(l, u, &list, bits, rule);
            let (fronts, opening, kept) = prove_cover(&c, &sp, false);
            assert!(kept.iter().all(Option::is_none));
            let cuts: Vec<_> = c.cuts.iter().collect();
            assert_eq!(opening.len(), shared_bytes(&sp, &cuts));
            c.check(&sp, &fronts, &opening).unwrap();
            // The front of a certificate does not depend on its opening, and
            // the solo certificate is the front followed by its own opening.
            for i in 0..ns.len() {
                let (s, x, y) = &c.spans[i];
                let whole = pace::now(c.cuts[i].prove_paced_at(*s, x, y, &mut Pace::unlimited(), lift));
                assert_eq!(&whole[..fronts[i].len()], &fronts[i][..]);
                c.cuts[i].verify_at(*s, x, y, &whole).unwrap();
                let (solo, _) = pace::now(c.cuts[i].solo_paced(c.front(i), &mut Pace::unlimited(), false));
                assert_eq!(&whole[fronts[i].len()..], &solo[..]);
                let v = c.cuts[i].read_front(*s, x, y, &fronts[i]).unwrap();
                c.cuts[i].check_solo(v, &solo, &mut vec![]).unwrap();
                // Wrong span start: another statement.
                assert!(c.cuts[i].verify_at(*s + 1, x, y, &whole).is_err());
            }
            // Flip one bit of every opening byte.
            for i in 0..opening.len() {
                let mut bad = opening.clone();
                bad[i] ^= 1 << (i % 8);
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    c.check(&sp, &fronts, &bad)
                }));
                assert!(matches!(r, Ok(Err(_))), "opening byte {i}");
            }
            // ... and of every front byte.
            for j in 0..fronts.len() {
                for i in (0..fronts[j].len()).step_by(5) {
                    let mut bad = fronts.clone();
                    bad[j][i] ^= 1 << (i % 8);
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        c.check(&sp, &bad, &opening)
                    }));
                    assert!(matches!(r, Ok(Err(_))), "front {j} byte {i}");
                }
            }
            // Truncation and extension.
            assert!(c.check(&sp, &fronts, &opening[..opening.len() - 1]).is_err());
            let mut longer = opening.clone();
            longer.push(0);
            assert!(c.check(&sp, &fronts, &longer).is_err());
            // Swap two equal-length fronts and keep the opening.
            if ns[1] == ns[2.min(ns.len() - 1)] && ns.len() > 2 {
                let mut swapped = fronts.clone();
                swapped.swap(1, 2);
                assert!(c.check(&sp, &swapped, &opening).is_err());
            }
            // A noncanonical word in the first block message.
            let mut bad = opening.clone();
            bad[..8].copy_from_slice(&MOD.to_le_bytes());
            assert_eq!(c.check(&sp, &fronts, &bad), Err("noncanonical word"));
            // A nonce one short of z zero bits at the first block round
            // (the smallest nonce is the honest one; any smaller fails).
            let nonce = u64::from_le_bytes(opening[64..72].try_into().unwrap());
            if nonce > 0 {
                let mut bad = opening.clone();
                bad[64..72].copy_from_slice(&(nonce - 1).to_le_bytes());
                assert_eq!(c.check(&sp, &fronts, &bad), Err("proof of work"));
            }
        }
    }
}

// A tree opened alone, then in two shared tests with different partners,
// from its kept tags.
#[test]
fn twice_opened_tree() {
    let m = machine();
    for rule in [Rule::Short, Rule::Full] {
        let list = [(4, 4, 5)];
        let (l, u, bits) = (64, 7, 2);
        let plans = vec![plan(32, l, u, &list), plan(16, l, u, &list), plan(16, l, u, &list)];
        let c = Cover::new(&m, &plans, bits, rule);
        let sp = shared_plan(l, u, &list, bits, rule);
        // Certificate 0 alone, kept by its tags after its solo opening.
        let f0 = c.front(0);
        let front0 = f0.bytes.clone();
        let (solo, kept0) = pace::now(c.cuts[0].solo_paced(f0, &mut Pace::unlimited(), true));
        let kept0 = kept0.unwrap();
        assert!(kept0.tag_bytes() > 0);
        let (s, x, y) = &c.spans[0];
        let v = c.cuts[0].read_front(*s, x, y, &front0).unwrap();
        c.cuts[0].check_solo(v, &solo, &mut vec![]).unwrap();
        // First shared test: 0 (kept) with 1 (arrival); keep both.
        let f1 = c.front(1);
        let front1 = f1.bytes.clone();
        let (open01, kept) = shared_prove(
            &sp,
            vec![
                SharedMember::Older {
                    cut: &c.cuts[0],
                    kept: kept0,
                    starts: rows(&c.spans[0].1, 32),
                    keep: true,
                },
                SharedMember::Arrival {
                    cut: &c.cuts[1],
                    front: f1,
                    keep: true,
                },
            ],
        );
        let pair = Cover {
            cuts: plans[..2]
                .iter()
                .map(|a| Cut::version6(&m, a, LIVE, bits, rule, 15).with_cache())
                .collect(),
            spans: c.spans[..2].to_vec(),
        };
        pair.check(&sp, &[front0.clone(), front1.clone()], &open01).unwrap();
        // Second shared test: 0 and 1 again (both from tags) with 2.
        let mut kept = kept.into_iter();
        let (k0, k1) = (kept.next().unwrap().unwrap(), kept.next().unwrap().unwrap());
        let f2 = c.front(2);
        let front2 = f2.bytes.clone();
        let (open012, _) = shared_prove(
            &sp,
            vec![
                SharedMember::Older {
                    cut: &c.cuts[0],
                    kept: k0,
                    starts: rows(&c.spans[0].1, 32),
                    keep: false,
                },
                SharedMember::Older {
                    cut: &c.cuts[1],
                    kept: k1,
                    starts: rows(&c.spans[1].1, 16),
                    keep: false,
                },
                SharedMember::Arrival {
                    cut: &c.cuts[2],
                    front: f2,
                    keep: false,
                },
            ],
        );
        let fronts = [front0, front1, front2];
        c.check(&sp, &fronts, &open012).unwrap();
        // The same as proving the three-certificate cover from scratch.
        let (again, fresh, _) = prove_cover(&c, &sp, false);
        assert_eq!(again, fronts);
        assert_eq!(fresh, open012);
        // An opening of one cover with the fronts of another.
        assert!(pair.check(&sp, &fronts[..2], &open012).is_err());
        assert!(c.check(&sp, &fronts, &open01).is_err());
        // A perturbed regenerated row is caught before any byte is written.
        let mut bad_rows = rows(&c.spans[0].1, 32);
        bad_rows[3] = (bad_rows[3] + 1) % MOD;
        let f0 = c.front(0);
        let k0 = c.cuts[0].keep(f0);
        let f1 = c.front(1);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            shared_prove(
                &sp,
                vec![
                    SharedMember::Older {
                        cut: &c.cuts[0],
                        kept: k0,
                        starts: bad_rows,
                        keep: false,
                    },
                    SharedMember::Arrival {
                        cut: &c.cuts[1],
                        front: f1,
                        keep: false,
                    },
                ],
            )
        }));
        assert!(r.is_err());
    }
}

// Raw identifiers and the version 6 header.
#[test]
fn version6_headers_and_raw_identifiers() {
    let m = machine();
    let list = [(4, 4, 5)];
    let a = plan(16, 64, 7, &list);
    let b = plan(16, 64, 7, &[(4, 4, 6)]);
    let x = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let y = run(&x, 16);
    let coins = |cut: &Cut<'_>, s: u64| cut.coins(Some(s), &x, &y).state;
    let short = Cut::version6(&m, &a, LIVE, 3, Rule::Short, 15);
    let full = Cut::version6(&m, &a, LIVE, 3, Rule::Full, 15);
    let z4 = Cut::version6(&m, &a, LIVE, 4, Rule::Short, 15);
    let other = Cut::version6(&m, &b, LIVE, 3, Rule::Short, 15);
    let seen: std::collections::BTreeSet<_> = [
        coins(&short, 0),
        coins(&short, 16),
        coins(&full, 0),
        coins(&z4, 0),
        coins(&other, 0),
        Cut::grinding_nibbles(&m, &a, LIVE, 3).coins(None, &x, &y).state,
    ]
    .into_iter()
    .collect();
    assert_eq!(seen.len(), 6);
    // Raw ids 2^40 (1 + lg n) + s are distinct for disjoint spans and for
    // equal starts of different lengths.
    let id = |n: usize, s: usize| crate::open::Trees::span_id(n, s);
    let mut ids = std::collections::BTreeSet::new();
    for n in [64usize, 128, 256, 512, 1024, 4096, 8192, 16384] {
        for s in (0..32768).step_by(n) {
            assert!(ids.insert(id(n, s)));
        }
    }
    assert_eq!(id(4096, 0) >> 40, 13);
    assert_ne!(id(4096, 0), id(8192, 0));
    assert_eq!(short.trees(Some(4096)).raw_id, (5usize << 40) + 4096);
    // A version 6 certificate needs its span start, and only it.
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| short.trees(None))).is_err());
    let proof = pace::now(short.prove_paced_at(16, &x, &y, &mut Pace::unlimited(), lift));
    short.verify_at(16, &x, &y, &proof).unwrap();
    assert!(short.verify(&x, &y, &proof).is_err());
    assert!(short.verify_at(0, &x, &y, &proof).is_err());
    assert!(full.verify_at(16, &x, &y, &proof).is_err());
    assert!(z4.verify_at(16, &x, &y, &proof).is_err());
}

// A wrong step function with consistent authentication. Certificate
// 1 is proved for another machine under the public machine's identity
// (the last live nibble becomes 15 - x[1] instead of 15 - x[0]): its rows,
// front and tree are honest for that machine, and the joint opening is
// honest. The verifier, which knows only the public machine, rejects at the
// final check (as machine.rs wrong_transition_with_consistent_authentication).
#[test]
fn wrong_transition_in_a_shared_test() {
    fn lift_wrong(x: &[u64]) -> (Vec<u64>, Vec<u64>) {
        let (row, mut next) = lift(x);
        next[LIVE - 1] = 15 - x[1];
        (row, next)
    }
    let m = machine();
    let wrong = {
        let copy = (0..WIDTH).map(|i| (0, vec![(i, 1, 0)])).collect();
        let mut out = vec![(0, vec![]); WIDTH];
        for (i, row) in out[..LIVE - 1].iter_mut().enumerate() {
            *row = (0, vec![(i + 1, 1, 0)]);
        }
        out[LIVE - 1] = (15, vec![(1, MOD - 1, 0)]);
        out[LIVE] = (0, vec![(0, 0, 1)]);
        Machine::new(vec![Layer::new(WIDTH, copy), Layer::new(WIDTH, out)]).disguised_as(&m)
    };
    for rule in [Rule::Short, Rule::Full] {
        let list = [(4, 4, 5)];
        let (l, u, bits) = (64, 7, 2);
        let plans = vec![plan(32, l, u, &list), plan(16, l, u, &list)];
        let mut c = Cover::new(&m, &plans, bits, rule);
        // The false statement: certificate 1 claims the wrong machine's end.
        let (s1, x1, _) = c.spans[1].clone();
        let y1 = (0..16).fold(x1.clone(), |v, _| lift_wrong(&v).1);
        assert_ne!(y1, run(&x1, 16));
        c.spans[1].2 = y1.clone();
        let cheat = Cut::version6(&wrong, &plans[1], LIVE, bits, rule, 15).with_cache();
        // Alone, the cheat's certificate is accepted by its own machine and
        // rejected by the public one.
        let whole = pace::now(cheat.prove_paced_at(s1, &x1, &y1, &mut Pace::unlimited(), lift_wrong));
        cheat.verify_at(s1, &x1, &y1, &whole).unwrap();
        assert!(c.cuts[1].verify_at(s1, &x1, &y1, &whole).is_err());
        let sp = shared_plan(l, u, &list, bits, rule);
        let f0 = c.front(0);
        let front0 = f0.bytes.clone();
        let f1 = pace::now(cheat.front_paced(s1, &x1, &y1, &mut Pace::unlimited(), lift_wrong));
        let front1 = f1.bytes.clone();
        let (opening, _) = shared_prove(
            &sp,
            vec![
                SharedMember::Older {
                    cut: &c.cuts[0],
                    kept: c.cuts[0].keep(f0),
                    starts: rows(&c.spans[0].1, 32),
                    keep: false,
                },
                SharedMember::Arrival {
                    cut: &cheat,
                    front: f1,
                    keep: false,
                },
            ],
        );
        // The cheat's own verifier (its machine for certificate 1) accepts.
        let mixed = Cover {
            cuts: vec![
                Cut::version6(&m, &plans[0], LIVE, bits, rule, 15).with_cache(),
                Cut::version6(&wrong, &plans[1], LIVE, bits, rule, 15).with_cache(),
            ],
            spans: c.spans.clone(),
        };
        mixed.check(&sp, &[front0.clone(), front1.clone()], &opening).unwrap();
        let r = c.check(&sp, &[front0, front1], &opening);
        assert!(
            matches!(r, Err("shared wiring residual") | Err("shared zero-branch residual")),
            "{r:?}"
        );
    }
}

// The final check takes every zero-branch residual per certificate.
// Synthetic records: certificate 0's zero-branch residual cancels
// certificate 1's and the main residuals sum to zero, so a check of the
// summed residual vector would accept; the per-certificate check rejects.
#[test]
fn zero_branch_residuals_are_checked_per_certificate() {
    let m = machine();
    let e = |x: u64| crate::from_prefix([x * x + 3, 5 * x + 1, x + 7, 2 * x + 9]);
    let record = |seed: u64| -> Record {
        let rows = m
            .layers
            .iter()
            .rev()
            .enumerate()
            .map(|(k, layer)| {
                let z = seed + 20 * k as u64;
                Row {
                    i: e(z),
                    j: e(z + 1),
                    u: e(z + 2),
                    f: E::ZERO,
                    ell: e(z + 3),
                    beta: e(z + 4),
                    bits: (0..lg(layer.input)).map(|b| e(z + 5 + b as u64)).collect(),
                }
            })
            .collect();
        Record {
            alpha: e(seed + 100),
            top: e(seed + 101),
            rows,
            r0: e(seed + 102),
            r1: e(seed + 103),
            r2: e(seed + 104),
            p: (0..m.g).map(|j| e(seed + 110 + j as u64)).collect(),
        }
    };
    let res = |r: &Record| m.residuals(&r.raw(&m));
    let clone = |r: &Record| Record {
        alpha: r.alpha,
        top: r.top,
        rows: r
            .rows
            .iter()
            .map(|w| Row {
                i: w.i,
                j: w.j,
                u: w.u,
                f: w.f,
                ell: w.ell,
                beta: w.beta,
                bits: w.bits.clone(),
            })
            .collect(),
        r0: r.r0,
        r1: r.r1,
        r2: r.r2,
        p: r.p.clone(),
    };
    // Balance the main residuals through certificate 0's r0 (coefficient 1).
    let balance = |a: &mut Record, b: &Record| {
        let total = res(a)[0] + res(b)[0];
        a.r0 -= total;
        assert_eq!(res(a)[0] + res(b)[0], E::ZERO);
    };
    let mut a = record(1);
    let mut b = record(2);
    balance(&mut a, &b);
    assert!(res(&a)[1..].iter().chain(&res(&b)[1..]).all(|&v| v == E::ZERO));
    assert_eq!(combine(vec![(&m, clone(&a)), (&m, clone(&b))]), Ok(()));
    // Unbalanced main residuals.
    let mut c = clone(&a);
    c.r0 += E::ONE;
    assert_eq!(combine(vec![(&m, c), (&m, clone(&b))]), Err("shared wiring residual"));
    // A nonzero zero-branch residual in certificate 1, cancelled in the sum
    // by certificate 0's: f multiplies only its own layer's residual.
    let k = 1;
    let row = m.layers.len() - 1 - k;
    b.rows[row].f = e(77);
    let target = res(&b)[k + 1];
    assert_ne!(target, E::ZERO);
    a.rows[row].f = E::ONE;
    let unit = res(&a)[k + 1];
    assert_ne!(unit, E::ZERO);
    a.rows[row].f = -(target * unit.inv());
    balance(&mut a, &b);
    let (ra, rb) = (res(&a), res(&b));
    assert!(ra.iter().zip(&rb).all(|(&x, &y)| x + y == E::ZERO));
    assert_ne!(rb[k + 1], E::ZERO);
    assert_eq!(
        combine(vec![(&m, clone(&a)), (&m, clone(&b))]),
        Err("shared zero-branch residual")
    );
}

// Certificate 1's header binds another plan (here its "solo" plan: the
// same raw code with another switch list) instead of the joint plan the
// schedule assigns. Its front and the joint opening are otherwise honest;
// the verifier derives the assigned plan and rejects.
#[test]
fn front_under_another_plan_header() {
    let m = machine();
    for rule in [Rule::Short, Rule::Full] {
        let list = [(4, 4, 5)];
        let (l, u, bits) = (64, 7, 2);
        let plans = vec![plan(32, l, u, &list), plan(16, l, u, &list)];
        let solo = plan(16, l, u, &[(4, 2, 5), (4, 2, 5)]);
        let c = Cover::new(&m, &plans, bits, rule);
        let solo_cut = Cut::version6(&m, &solo, LIVE, bits, rule, 15).with_cache();
        let sp = shared_plan(l, u, &list, bits, rule);
        // Honest pair first.
        let (fronts, opening, _) = prove_cover(&c, &sp, false);
        c.check(&sp, &fronts, &opening).unwrap();
        let f0 = c.front(0);
        let front0 = f0.bytes.clone();
        let (s1, x1, y1) = c.spans[1].clone();
        let f1 = pace::now(solo_cut.front_paced(s1, &x1, &y1, &mut Pace::unlimited(), lift));
        assert_eq!(f1.bytes.len(), c.cuts[1].front_bytes());
        assert_ne!(f1.bytes, fronts[1]);
        let front1 = f1.bytes.clone();
        let (bad, _) = shared_prove(
            &sp,
            vec![
                SharedMember::Older {
                    cut: &c.cuts[0],
                    kept: c.cuts[0].keep(f0),
                    starts: rows(&c.spans[0].1, 32),
                    keep: false,
                },
                SharedMember::Arrival {
                    cut: &solo_cut,
                    front: f1,
                    keep: false,
                },
            ],
        );
        assert_eq!(bad.len(), opening.len());
        assert!(c.check(&sp, &[front0, front1], &bad).is_err());
    }
}

// The joint opening of one cover presented with the fronts of another
// cover of the same shape (another start state), so every length matches;
// the verifier rejects, and not by a length check.
#[test]
fn opening_of_another_cover_of_the_same_shape() {
    let m = machine();
    for rule in [Rule::Short, Rule::Full] {
        let list = [(4, 4, 5)];
        let (l, u, bits) = (64, 7, 2);
        let plans = vec![plan(32, l, u, &list), plan(16, l, u, &list)];
        let sp = shared_plan(l, u, &list, bits, rule);
        let c = Cover::new(&m, &plans, bits, rule);
        let d = Cover::starting(&m, &plans, bits, rule, vec![9, 2, 14, 0, 7, 7, 1, 12]);
        let (fc, oc, _) = prove_cover(&c, &sp, false);
        let (fd, od, _) = prove_cover(&d, &sp, false);
        assert_eq!(oc.len(), od.len());
        assert_ne!(oc, od);
        c.check(&sp, &fc, &oc).unwrap();
        d.check(&sp, &fd, &od).unwrap();
        for r in [c.check(&sp, &fc, &od), d.check(&sp, &fd, &oc)] {
            assert!(matches!(r, Err(e) if e != "shared opening length"), "{r:?}");
        }
    }
}

// The replayed (low-memory) prover: every front, solo opening and joint
// opening equals the cached prover's, byte for byte, under both node
// rules, for stripe counts 1, 2 and 4, with and without grouped layer
// passes; and the records it keeps carry no tags.
#[test]
fn replayed_fronts_and_shared_tests_match_the_cached_prover() {
    let m = machine();
    let groups = [None, Some(crate::ReplayGroups::DEFAULT), Some(crate::ReplayGroups { first: 1, mid: 2, last: 1 })];
    for rule in [Rule::Short, Rule::Full] {
        for (ns, list) in [
            (vec![32, 16], vec![(4, 4, 5)]),
            (vec![16, 16, 8], vec![(4, 2, 5), (4, 2, 5)]),
            (vec![32, 16, 16, 8], vec![(4, 4, 5)]),
        ] {
            let (l, u, bits) = (64, 7, 3);
            let plans: Vec<_> = ns.iter().map(|&n| plan(n, l, u, &list)).collect();
            let c = Cover::new(&m, &plans, bits, rule);
            let sp = shared_plan(l, u, &list, bits, rule);
            let (fronts, opening, _) = prove_cover(&c, &sp, false);
            for (gi, g) in groups.iter().enumerate() {
                let cuts: Vec<_> = plans
                    .iter()
                    .map(|a| {
                        let cut = Cut::version6(&m, a, LIVE, bits, rule, 15);
                        match g {
                            Some(g) => cut.with_replay_groups(*g),
                            None => cut,
                        }
                    })
                    .collect();
                let stripes = [1, 2, 4][gi];
                let mut members = vec![];
                for (i, cut) in cuts.iter().enumerate() {
                    let (s, x, y) = &c.spans[i];
                    let (front, solo, kept) = pace::now(cut.front_replayed(
                        *s,
                        x,
                        y,
                        stripes,
                        true,
                        &mut Pace::unlimited(),
                        &lift,
                    ));
                    assert_eq!(front, fronts[i], "front {i} rule {rule:?} groups {g:?}");
                    let (cached, _) =
                        pace::now(c.cuts[i].solo_paced(c.front(i), &mut Pace::unlimited(), false));
                    assert_eq!(solo.unwrap(), cached, "solo {i} rule {rule:?} groups {g:?}");
                    assert_eq!(kept.tag_bytes(), 0);
                    let (again, none, kept) = pace::now(cut.front_replayed(
                        *s,
                        x,
                        y,
                        stripes,
                        false,
                        &mut Pace::unlimited(),
                        &lift,
                    ));
                    assert_eq!(again, fronts[i]);
                    assert!(none.is_none());
                    members.push(ReplayedMember {
                        cut,
                        kept,
                        start: x.clone(),
                        end: y.clone(),
                    });
                }
                let (joint, records) = shared_prove_replayed(&sp, members, stripes, &lift);
                assert_eq!(joint, opening, "joint opening, rule {rule:?}, groups {g:?}, cover {ns:?}");
                assert_eq!(records.len(), ns.len());
                c.check(&sp, &fronts, &joint).unwrap();
            }
        }
    }
}
