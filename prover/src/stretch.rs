//! Fixed transcript chains. The preceding message binding is round zero.
//! The installed statement fixes the chain lengths. Only the final seed
//! supplies challenge cells and links to the next protocol message.
//! Alternatively the statement installs proof-of-work grinding (grind.rs),
//! which ends the same three challenge kinds with a nonce binding.
use crate::{grind, lg, Coins, Plan, Reader, Res};

const BASE: u64 = 0x5345_0000_0000_0000;

/// Extend a block (0), fold (1), or position (2) binding to `rounds`
/// physical seed inputs, including the binding itself.
pub(crate) fn stretch(coins: &mut Coins, kind: u64, rounds: usize) {
    assert!(kind < 3 && (1..=65_536).contains(&rounds));
    let base = BASE + (kind << 32);
    for ordinal in 1..rounds {
        coins.bind(base + ordinal as u64, &[]);
    }
}

/// What precedes each block, fold and position challenge: a chain of
/// `rounds` inputs, or (bits > 0, rounds = 1) a z = bits proof of work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stretch {
    pub rounds: usize,
    pub bits: u32,
}
impl Stretch {
    pub fn chain(rounds: usize) -> Self {
        Self { rounds, bits: 0 }
    }
    pub fn grind(bits: u32) -> Self {
        assert!((1..=grind::MAX_BITS).contains(&bits));
        Self { rounds: 1, bits }
    }
    /// Ground points of one certificate: block scalars, one fold and one
    /// position seed per switch, and the terminal position seed.
    pub fn points(a: &Plan) -> usize {
        lg(a.n * a.g / a.l) + 2 * a.layers.len() + 1
    }
    pub fn nonce_bytes(&self, a: &Plan) -> usize {
        if self.bits > 0 {
            8 * Self::points(a)
        } else {
            0
        }
    }
    /// Prover: finish the binding before a challenge of this kind.
    pub fn prove(&self, coins: &mut Coins, dst: &mut Vec<u8>, kind: u64) {
        stretch(coins, kind, self.rounds);
        if self.bits > 0 {
            grind::prove(coins, dst, kind, self.bits);
        }
    }
    /// Verifier: the same, reading and checking a nonce when grinding.
    /// Records the offset of each nonce in the reader's data.
    pub fn check(
        &self,
        coins: &mut Coins,
        src: &mut Reader<'_>,
        kind: u64,
        marks: &mut Vec<usize>,
    ) -> Res<()> {
        stretch(coins, kind, self.rounds);
        if self.bits > 0 {
            marks.push(src.pos);
            grind::check(coins, src, kind, self.bits)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_explicit_empty_bindings() {
        for kind in 0..3 {
            let mut actual = Coins::new(b"chain test");
            actual.bind(105, &[42; 64]);
            let mut expected = actual.clone();
            let mut ordinal = 1;
            for rounds in [1, 2, 3, 64, 256, 65_536] {
                while ordinal < rounds {
                    let tag = 0x5345_0000_0000_0000 + kind * (1u64 << 32) + ordinal as u64;
                    expected.bind(tag, &[]);
                    ordinal += 1;
                }
                let mut candidate = actual.clone();
                stretch(&mut candidate, kind, rounds);
                assert_eq!(candidate.state, expected.state);
            }
        }
    }

    #[test]
    fn identity_and_separate_roles() {
        let seed = Coins::new(b"fixed prefix");
        let mut seen = std::collections::BTreeSet::new();
        for kind in 0..3 {
            let mut identity = seed.clone();
            stretch(&mut identity, kind, 1);
            assert_eq!(identity.state, seed.state);
            for rounds in [2, 3, 64] {
                let mut c = seed.clone();
                stretch(&mut c, kind, rounds);
                assert_ne!(c.state, seed.state);
                assert!(seen.insert(c.state));
            }
        }
    }

    #[test]
    fn reject_invalid_parameters() {
        for (kind, rounds) in [(3, 1), (u64::MAX, 2), (0, 0), (2, 65_537)] {
            assert!(std::panic::catch_unwind(|| {
                stretch(&mut Coins::new(b"invalid"), kind, rounds)
            })
            .is_err());
        }
    }
}
