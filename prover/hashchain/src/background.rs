//! Canonical schedule of the compiler of Section 5.2 of the paper. Time
//! counts completed updates. A job initialized at time e first advances at
//! time e + 1.

/// The aligned interval (start, start + 2^level] of updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Span {
    pub start: usize,
    pub level: usize,
}

impl Span {
    #[allow(clippy::len_without_is_empty)] // Every span contains at least one update.
    pub fn len(self) -> usize {
        assert!(self.level < usize::BITS as usize);
        1 << self.level
    }

    pub fn end(self) -> usize {
        self.start
            .checked_add(self.len())
            .expect("span end overflow")
    }

    pub fn delay(self) -> usize {
        self.len() / 2
    }

    pub fn ready_at(self) -> usize {
        self.end()
            .checked_add(self.delay())
            .expect("span deadline overflow")
    }
}

/// Ready pieces partitioning (0, t], in execution order. Level zero means
/// that the verifier recomputes the update directly.
pub fn presentation(t: usize) -> Vec<Span> {
    let mut pieces = Vec::new();
    let mut start = 0;
    while start < t {
        // Take the next maximal span, in descending order of the set bits of t.
        let level = (t - start).ilog2() as usize;
        let mut span = Span { start, level };
        start = span.end();
        // The left half is always ready. Only the right half needs unfolding,
        // and every such half has the same end as the original span.
        let elapsed = t - start;
        while elapsed < span.delay() {
            span.level -= 1;
            pieces.push(span);
            span.start = span.end();
        }
        pieces.push(span);
    }
    pieces
}

/// Jobs still pending after update t, in ascending order of level.
pub fn pending(t: usize) -> Vec<Span> {
    let mut jobs = Vec::new();
    // The delay is shorter than the period, so only the most recent
    // completed span at each level can be pending.
    for level in 1..=t.checked_ilog2().unwrap_or(0) as usize {
        let len = 1 << level;
        let end = t - t % len;
        let span = Span {
            start: end - len,
            level,
        };
        if t - end < span.delay() {
            jobs.push(span);
        }
    }
    jobs
}

/// Positive-level jobs newly initialized at t, in ascending order of level.
pub fn born(t: usize) -> Vec<Span> {
    if t == 0 {
        return Vec::new();
    }
    (1..=t.trailing_zeros() as usize)
        .map(|level| Span {
            start: t - (1 << level),
            level,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn examples() {
        assert!(presentation(0).is_empty());
        assert!(pending(0).is_empty());
        assert!(born(0).is_empty());
        let lengths = |t| {
            presentation(t)
                .into_iter()
                .map(Span::len)
                .collect::<Vec<_>>()
        };
        assert_eq!(lengths(1), [1]);
        assert_eq!(lengths(8), [4, 2, 1, 1]);
        assert_eq!(lengths(11), [4, 4, 2, 1]);
        assert_eq!(lengths(12), [8, 2, 1, 1]);
        assert_eq!(lengths(164), [64, 64, 16, 8, 8, 2, 1, 1]);
        let levels = |jobs: Vec<Span>| jobs.into_iter().map(|s| s.level).collect::<Vec<_>>();
        assert_eq!(levels(pending(164)), [1, 2, 4, 5, 7]);
        assert_eq!(levels(born(164)), [1, 2]);
    }

    #[test]
    fn compare_with_all_aligned_intervals() {
        // Independently enumerate all completed spans. Exactly the maximal
        // ready ones should appear in the presentation.
        for t in 0..=512 {
            let mut pieces = Vec::new();
            let mut jobs = Vec::new();
            let mut new = Vec::new();
            for level in 0..=9 {
                let len = 1 << level;
                for end in (len..=t).step_by(len) {
                    let start = end - len;
                    let span = Span { start, level };
                    if level > 0 && end == t {
                        new.push(span);
                    }
                    let parent_start = start - start % (2 * len);
                    if end + len / 2 > t {
                        jobs.push(span);
                    } else if parent_start + 3 * len > t {
                        pieces.push(span);
                    }
                }
            }
            pieces.sort_unstable();
            assert_eq!(presentation(t), pieces, "t={t}");
            assert_eq!(pending(t), jobs, "t={t}");
            assert_eq!(born(t), new, "t={t}");
        }
    }

    #[test]
    fn shape_and_checkpoint_availability() {
        let mut old_pieces = presentation(0);
        let mut old_jobs = pending(0);
        for t in 1usize..=16_385 {
            let pieces = presentation(t);
            let jobs = pending(t);
            let new = born(t);
            let k = t.ilog2() as usize;
            let mut counts = vec![0; k + 1];
            let mut end = 0;
            let old_boundary = |u| u == 0 || old_pieces.iter().any(|s| s.end() == u);
            for &s in &pieces {
                assert_eq!(s.start, end);
                assert_eq!(s.start % s.len(), 0);
                assert!(s.ready_at() <= t);
                assert!(old_boundary(s.start));
                if s.level > 0 && !old_pieces.contains(&s) {
                    assert!(old_jobs.contains(&s));
                    assert_eq!(s.ready_at(), t);
                }
                counts[s.level] += 1;
                end = s.end();
            }
            assert_eq!(end, t);
            assert!(pieces.len() <= k + 1);
            assert!(pieces.len() - counts[0] <= k);
            assert!(counts.iter().all(|&n| n <= 2));
            assert!(pieces.iter().map(|s| s.level).sum::<usize>() <= k * (k + 1) / 2);

            // A new job needs the start and midpoint from the previous
            // checkpoint. Its end is the newly computed state.
            for &s in &new {
                assert_eq!(s.end(), t);
                assert!(old_boundary(s.start));
                assert!(old_boundary(s.start + s.len() / 2));
            }
            let mut expected: Vec<_> = old_jobs
                .into_iter()
                .filter(|s| s.ready_at() > t)
                .chain(new)
                .collect();
            expected.sort_by_key(|s| s.level);
            assert_eq!(jobs, expected);
            assert!(jobs.iter().all(|s| (1..=k).contains(&s.level)));
            assert!(jobs.windows(2).all(|pair| pair[0].level < pair[1].level));
            old_pieces = pieces;
            old_jobs = jobs;
        }
    }
}

/// At an omitted level present the two ready children instead.
pub fn radix_four(t: usize, base: usize) -> Vec<Span> {
    let mut out = vec![];
    for mut s in presentation(t) {
        if s.level >= base && (s.level - base) % 2 == 1 {
            s.level -= 1;
            out.push(s);
            s.start = s.end();
        }
        out.push(s);
    }
    out
}

/// At each radix-four length b, prove the left child of each aligned
/// pair. At the right child's end, start a single job for the whole pair.
pub fn pair_job(s: Span, base: usize) -> bool {
    s.level >= base && ((s.level - base) % 2 == 1 || s.start & s.len() == 0)
}

/// A pair becomes ready exactly when its right child would have become
/// ready. Below the cutoff the original replay schedule is unchanged.
/// With base zero, lengths one and two are ready immediately.
pub fn pair_delay(s: Span, base: usize) -> usize {
    if s.level >= base && (s.level - base) % 2 == 1 {
        s.len() / 4
    } else {
        s.delay()
    }
}

/// Coalesce aligned siblings in the radix-four cover once both are ready.
/// A visible right child always follows its left sibling. The latter was
/// ready earlier and every larger aligned span covering it covers both.
pub fn paired(t: usize, base: usize) -> Vec<Span> {
    let mut out = Vec::<Span>::new();
    for s in radix_four(t, base) {
        if s.level < base || pair_job(s, base) {
            out.push(s);
        } else {
            let left = out.last_mut().expect("missing left sibling");
            debug_assert_eq!(left.level, s.level);
            debug_assert_eq!(left.end(), s.start);
            left.level += 1;
        }
    }
    out
}

/// The capped schedule: no span longer than 2^cap is ever proved. Every
/// aligned span of length 2^cap is proved, with the paired schedule's delay
/// for its level, and the paired schedule restarts at each such span's
/// start. The cover lists the ready aligned 2^cap-spans, then the paired
/// cover of the rest, which is shorter than 2^cap plus that delay and
/// contains only shorter proved spans and replayed pieces.
pub fn capped(t: usize, base: usize, cap: usize) -> Vec<Span> {
    assert!(cap >= base, "the cap must be a proved length");
    let len = 1usize << cap;
    let delay = pair_delay(Span { start: 0, level: cap }, base);
    let ready = t.saturating_sub(delay) / len;
    let offset = ready * len;
    let mut out: Vec<Span> = (0..ready)
        .map(|i| Span {
            start: i * len,
            level: cap,
        })
        .collect();
    out.extend(paired(t - offset, base).into_iter().map(|s| Span {
        start: s.start + offset,
        level: s.level,
    }));
    out
}

/// Spans proved by the capped schedule: those of the paired schedule
/// shorter than 2^cap, and every aligned span of length 2^cap.
pub fn capped_job(s: Span, base: usize, cap: usize) -> bool {
    s.level == cap || (s.level < cap && pair_job(s, base))
}

#[test]
fn paired_deadlines() {
    let lengths = |t| {
        paired(t, 12)
            .into_iter()
            .filter(|s| s.level >= 12)
            .map(Span::len)
            .collect::<Vec<_>>()
    };
    assert!(lengths(6_143).is_empty());
    assert_eq!(lengths(6_144), [4_096]);
    assert_eq!(lengths(10_239), [4_096]);
    assert_eq!(lengths(10_240), [8_192]);
    assert_eq!(lengths(16_384), [8_192, 4_096]);
    assert_eq!(lengths(18_432), [8_192, 8_192]);
    assert_eq!(lengths(24_576), [16_384, 4_096]);
}

#[test]
fn paired_is_maximal_ready_cover() {
    for base in [0, 1, 2, 3, 6, 12] {
        let mut old = paired(0, base);
        assert!(old.is_empty());
        for t in 1usize..=512usize.max(6 << base) {
            let pieces = paired(t, base);
            let original = radix_four(t, base);
            assert!(pieces
                .iter()
                .filter(|s| s.level < base)
                .eq(original.iter().filter(|s| s.level < base)));
            let mut pos = 0;
            for &s in &pieces {
                assert_eq!(s.start, pos);
                assert_eq!(s.start % s.len(), 0);
                assert!(s.level < base || pair_job(s, base));
                let ready = s.end() + pair_delay(s, base);
                assert!(ready <= t);
                assert!(ready == t || old.contains(&s));
                // Inspect every containing interval independently, skipping
                // the single right children for which no proof is scheduled.
                for level in s.level + 1..=t.ilog2() as usize {
                    let len = 1 << level;
                    let index = s.start / len;
                    let delay = if level < base {
                        len / 2
                    } else if (level - base) % 2 == 1 {
                        len / 4
                    } else if index % 2 == 0 {
                        len / 2
                    } else {
                        continue;
                    };
                    assert!((index + 1) * len + delay > t);
                }
                pos = s.end();
            }
            assert_eq!(pos, t);

            let boundary = |u| u == 0 || old.iter().any(|s| s.end() == u);
            for s in born(t) {
                let expected =
                    s.level >= base && ((s.level - base) % 2 == 1 || (t / s.len()) % 2 == 1);
                assert_eq!(pair_job(s, base), expected);
                if expected {
                    assert!(boundary(s.start));
                    assert!(boundary(s.start + s.len() / 2));
                }
            }
            old = pieces;
        }
    }
}

#[test]
fn radix_four_is_maximal_ready_cover() {
    for base in [2, 4, 6, 12] {
        let cutoff = 1 << base;
        let mut old = Vec::<Span>::new();
        for t in 1..=24_576 {
            let pieces = radix_four(t, base);
            let mut pos = 0;
            let mut replay = 0;
            for &s in &pieces {
                assert_eq!(pos, s.start);
                assert!(s.ready_at() <= t);
                if s.len() >= cutoff {
                    assert_eq!(replay, 0);
                    assert_eq!((s.level - base) % 2, 0);
                    let parent = Span {
                        start: s.start - s.start % (4 * s.len()),
                        level: s.level + 2,
                    };
                    assert!(parent.ready_at() > t);
                    assert!(old.contains(&s) || t == s.ready_at());
                } else {
                    replay += s.len();
                }
                pos = s.end();
            }
            assert!(replay < cutoff * 3 / 2);
            assert_eq!(pos, t);
            for s in born(t).into_iter().filter(|s| s.len() >= cutoff) {
                assert!(s.start == 0 || old.iter().any(|p| p.end() == s.start));
            }
            old = pieces;
        }
    }
}

// (base, cap): caps at the cutoff, at pair lengths (odd offset) and at
// left-child lengths (even offset), including the installed b0 = 4,096
// with n_max = 4,096 and 8,192.
#[cfg(test)]
const CAPS: [(usize, usize); 11] = [
    (2, 2),
    (2, 3),
    (2, 4),
    (3, 4),
    (3, 5),
    (4, 5),
    (4, 6),
    (6, 6),
    (6, 7),
    (12, 12),
    (12, 13),
];

#[test]
fn capped_is_maximal_ready_cover() {
    for (base, cap) in CAPS {
        let mut old = Vec::<Span>::new();
        let mut most = 0;
        for t in 1..=(12 << cap) + 777 {
            let pieces = capped(t, base, cap);
            let boundary = |u| u == 0 || old.iter().any(|s: &Span| s.end() == u);
            let (mut pos, mut replay) = (0, 0);
            for &s in &pieces {
                // A cover of (0, t] by aligned pieces, none longer than the cap.
                assert_eq!(s.start, pos);
                assert_eq!(s.start % s.len(), 0);
                assert!(s.level <= cap);
                if s.level < base {
                    replay += s.len();
                } else {
                    // Every piece at or above the cutoff is a proved span that
                    // is ready, and was already presented or became ready now.
                    assert!(capped_job(s, base, cap));
                    let ready = s.end() + pair_delay(s, base);
                    assert!(ready <= t);
                    assert!(ready == t || old.contains(&s));
                    assert!(boundary(s.start));
                }
                // Maximal: no proved span up to the cap that contains the
                // piece is ready.
                for level in s.level + 1..=cap {
                    let c = Span {
                        start: s.start - s.start % (1 << level),
                        level,
                    };
                    if level >= base && capped_job(c, base, cap) {
                        assert!(c.end() + pair_delay(c, base) > t, "t={t} {s:?} in {c:?}");
                    }
                }
                pos = s.end();
            }
            assert_eq!(pos, t);
            // The verifier recomputes less than 1.5 b0 hashes, as before.
            assert!(replay < 3 << base >> 1, "t={t} replay {replay}");
            most = most.max(replay);
            // A new job finds its start state among the previous boundaries.
            for s in born(t).into_iter().filter(|&s| s.level >= base && capped_job(s, base, cap)) {
                assert_eq!(s.end(), t);
                assert!(boundary(s.start));
                if (s.level - base) % 2 == 1 {
                    assert!(boundary(s.start + s.len() / 2));
                }
            }
            old = pieces;
        }
        assert!(most >= 1 << base, "base {base}: the replay bound is exercised");
    }
}

#[test]
fn capped_equals_paired_until_a_longer_span_is_ready() {
    for (base, cap) in CAPS {
        let len = 1usize << cap;
        // At a pair length the first difference is the ready left child of
        // length 2^(cap+1), at 3 * 2^cap. At a left-child length it is the
        // first right child, proved alone only when capped, at 2.5 * 2^cap.
        let first = if (cap - base) % 2 == 1 { 3 * len } else { 2 * len + len / 2 };
        for t in 0..first {
            assert_eq!(capped(t, base, cap), paired(t, base), "t={t}");
        }
        assert_ne!(capped(first, base, cap), paired(first, base));
        // Nothing longer than the cap is ever presented.
        for t in first..first + 8 * len {
            assert!(capped(t, base, cap).iter().all(|s| s.level <= cap));
        }
    }
    // At the installed 16,384 hashes the cap 8,192 changes no publication.
    for t in (100..=16_384).step_by(100).chain([16_384]) {
        assert_eq!(capped(t, 12, 13), paired(t, 12));
    }
    let lengths = |t| capped(t, 12, 13).into_iter().filter(|s| s.level >= 12).map(Span::len).collect::<Vec<_>>();
    assert_eq!(lengths(262_144), [[8_192; 31].as_slice(), &[4_096]].concat());
    let lengths = |t| capped(t, 12, 12).into_iter().filter(|s| s.level >= 12).map(Span::len).collect::<Vec<_>>();
    assert_eq!(lengths(16_384), [4_096; 3]);
    assert_eq!(lengths(262_144), [4_096; 63]);
}
