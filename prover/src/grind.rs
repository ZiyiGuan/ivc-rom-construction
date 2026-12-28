//! Proof-of-work grinding before a ground challenge.
//!
//! With z > 0 installed, the last seed before each block (0), fold (1)
//! and position (2) challenge is the binding
//!
//! ```text
//! s' = H(PROTOCOL || 2 || 0x5347000000000000 + kind || 8 || s || nonce),
//! ```
//!
//! an ordinary transcript binding with a reserved tag and an 8-byte
//! little-endian payload. The verifier reads the nonce from the proof,
//! recomputes s' and rejects unless its first z bits, most significant
//! bit of byte 0 first, are zero. The challenge then comes from s'
//! through the usual expansion cells, which are different oracle inputs.
//! No challenge is ever taken from the digest s' itself.
//!
//! The prover returns the smallest such nonce below 2^(z+SLACK), so
//! proofs stay deterministic, and fails explicitly beyond that cap.
use crate::transcript::PROTOCOL;
use crate::*;
use rayon::prelude::*;
use sha2::block_api::compress256;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const BASE: u64 = 0x5347_0000_0000_0000;
/// Largest supported number of zero bits.
pub const MAX_BITS: u32 = 40;
/// The honest search gives up after 2^(z + SLACK) attempts at one point.
/// Each point then fails with probability (1 - 2^-z)^(2^(z+8)) < e^-256.
pub const SLACK: u32 = 8;
/// Nonces per claimed chunk of the parallel search.
const CHUNK: u64 = 1 << 12;
const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// The reserved binding tag of the proof-of-work query for this kind.
pub fn tag(kind: u64) -> u64 {
    assert!(kind < 3);
    BASE + kind
}

/// Whether the first z bits of the digest are zero, MSB of byte 0 first.
pub fn zeros(h: &Hash, z: u32) -> bool {
    assert!(z <= MAX_BITS);
    u64::from_be_bytes(h[..8].try_into().unwrap()).leading_zeros() >= z
}

/// The binding s' = Coins::bind(tag(kind), nonce) of a seed s is two SHA-256
/// blocks. The first block is fixed by s, so one compression per attempt.
struct Search {
    mid: [u32; 8],
}
impl Search {
    fn new(seed: &Hash, kind: u64) -> Self {
        let mut first = [0u8; 64];
        first[..32].copy_from_slice(&words(&[PROTOCOL, 2, tag(kind), 8]));
        first[32..].copy_from_slice(seed);
        let mut mid = IV;
        compress256(&mut mid, &[first]);
        Self { mid }
    }
    // The last block of the 72-byte message: nonce, then SHA-256 padding.
    fn block() -> [u8; 64] {
        let mut block = [0u8; 64];
        block[8] = 0x80;
        block[56..].copy_from_slice(&(72u64 * 8).to_be_bytes());
        block
    }
    fn top_of(&self, block: &[u8; 64]) -> u64 {
        let mut state = self.mid;
        compress256(&mut state, std::slice::from_ref(block));
        (state[0] as u64) << 32 | state[1] as u64
    }
    // The leading 64 bits of H(first || nonce).
    #[cfg(test)]
    fn top(&self, nonce: u64) -> u64 {
        let mut block = Self::block();
        block[..8].copy_from_slice(&nonce.to_le_bytes());
        self.top_of(&block)
    }
    // The first nonce in lo..hi with z leading zero bits, if any.
    fn scan(&self, lo: u64, hi: u64, z: u32) -> Option<u64> {
        let mut block = Self::block();
        (lo..hi).find(|&nonce| {
            block[..8].copy_from_slice(&nonce.to_le_bytes());
            self.top_of(&block).leading_zeros() >= z
        })
    }
}

/// Smallest nonce below 2^(z+SLACK) whose binding on this seed has z
/// leading zero bits, and the number of attempts made. The answer does not
/// depend on the thread count. Fails explicitly when the cap is reached.
pub fn search(seed: &Hash, kind: u64, z: u32) -> Result<(u64, u64), &'static str> {
    assert!((1..=MAX_BITS).contains(&z));
    bounded(seed, kind, z, 1u64 << (z + SLACK))
}
// Workers claim chunks of nonces in increasing order and stop once their
// next chunk starts above the best nonce found. Every chunk below the final
// answer is scanned completely, so the answer is the smallest valid nonce.
fn bounded(seed: &Hash, kind: u64, z: u32, cap: u64) -> Result<(u64, u64), &'static str> {
    let search = Search::new(seed, kind);
    let next = AtomicU64::new(0);
    let best = AtomicU64::new(cap);
    let tried = AtomicU64::new(0);
    (0..rayon::current_num_threads())
        .into_par_iter()
        .for_each(|_| loop {
            let lo = next.fetch_add(1, Relaxed).saturating_mul(CHUNK);
            if lo >= best.load(Relaxed) {
                break;
            }
            let hi = cap.min(lo + CHUNK);
            if let Some(nonce) = search.scan(lo, hi, z) {
                tried.fetch_add(nonce - lo + 1, Relaxed);
                best.fetch_min(nonce, Relaxed);
            } else {
                tried.fetch_add(hi - lo, Relaxed);
            }
        });
    match best.into_inner() {
        nonce if nonce < cap => Ok((nonce, tried.into_inner())),
        _ => Err("proof of work: no nonce below the attempt cap 2^(z+8)"),
    }
}

/// Prover: grind on the current seed, append the nonce to the proof and
/// bind it. The new seed has z leading zero bits.
pub(crate) fn prove(coins: &mut Coins, dst: &mut Vec<u8>, kind: u64, z: u32) {
    let (nonce, _attempts) = search(&coins.state, kind, z).expect("proof-of-work search");
    #[cfg(feature = "meter")]
    crate::meter::add(&crate::meter::HASH, _attempts as usize);
    dst.extend_from_slice(&nonce.to_le_bytes());
    coins.bind(tag(kind), &nonce.to_le_bytes());
    assert!(zeros(&coins.state, z), "proof-of-work midstate mismatch");
}

/// Verifier: read the 8-byte nonce, bind it and check the zero bits.
pub(crate) fn check(coins: &mut Coins, src: &mut Reader<'_>, kind: u64, z: u32) -> Res<()> {
    let nonce = src.take(8)?;
    coins.bind(tag(kind), nonce);
    if zeros(&coins.state, z) {
        Ok(())
    } else {
        Err("proof of work")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seed(i: u64) -> Hash {
        hash(&i.to_le_bytes())
    }
    fn bound(s: &Hash, kind: u64, nonce: u64) -> Hash {
        let mut c = Coins { state: *s };
        c.bind(tag(kind), &nonce.to_le_bytes());
        c.state
    }

    #[test]
    fn midstate_matches_the_binding() {
        for i in 0..64 {
            let s = seed(i);
            for kind in 0..3 {
                let search = Search::new(&s, kind);
                for nonce in [0, 1, 255, 1 << 40, u64::MAX - i] {
                    let h = bound(&s, kind, nonce);
                    let top = u64::from_be_bytes(h[..8].try_into().unwrap());
                    assert_eq!(search.top(nonce), top);
                }
            }
        }
    }

    #[test]
    fn smallest_nonce_and_determinism() {
        for z in [1, 2, 5, 8, 11] {
            for i in 0..24 {
                let s = seed(1000 + i);
                let kind = i % 3;
                let (nonce, attempts) = search(&s, kind, z).unwrap();
                assert!(attempts > nonce);
                // Brute force: every smaller nonce fails, this one passes.
                for smaller in 0..nonce {
                    assert!(!zeros(&bound(&s, kind, smaller), z));
                }
                assert!(zeros(&bound(&s, kind, nonce), z));
                // Independent of the thread count.
                for threads in [1, 3] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    assert_eq!(pool.install(|| search(&s, kind, z)).unwrap().0, nonce);
                }
            }
        }
    }

    #[test]
    fn kinds_use_distinct_queries() {
        let s = seed(7);
        let mut seen = std::collections::BTreeSet::new();
        for kind in 0..3 {
            assert!(seen.insert(bound(&s, kind, 0)));
        }
        // Chain tags and ordinary tags are different inputs.
        let mut c = Coins { state: s };
        c.bind(0x5345_0000_0000_0000 + 1, &[]);
        assert!(seen.insert(c.state));
        assert!(std::panic::catch_unwind(|| tag(3)).is_err());
    }

    #[test]
    fn prove_then_check() {
        for z in [1, 6, 12] {
            for kind in 0..3 {
                let start = Coins::new(format!("pow {z} {kind}").as_bytes());
                let mut p = start.clone();
                let mut proof = vec![1, 2, 3];
                prove(&mut p, &mut proof, kind, z);
                assert_eq!(proof.len(), 11);
                assert!(zeros(&p.state, z));
                let mut v = start.clone();
                let mut r = Reader::new(&proof[3..]);
                check(&mut v, &mut r, kind, z).unwrap();
                assert_eq!((v.state, r.left()), (p.state, 0));
                // A different kind binds a different input.
                let mut w = start.clone();
                let mut r = Reader::new(&proof[3..]);
                let other = (kind + 1) % 3;
                if check(&mut w, &mut r, other, z).is_ok() {
                    assert_ne!(w.state, p.state);
                }
                // Truncated nonce.
                assert!(
                    check(&mut start.clone(), &mut Reader::new(&proof[3..10]), kind, z).is_err()
                );
            }
        }
    }

    #[test]
    fn wrong_nonce_and_too_few_bits_are_rejected() {
        let z = 12;
        let start = Coins::new(b"reject");
        let (nonce, _) = search(&start.state, 2, z).unwrap();
        // Every smaller nonce has fewer than z zero bits and is rejected.
        for wrong in 0..nonce {
            let mut v = start.clone();
            assert!(check(&mut v, &mut Reader::new(&wrong.to_le_bytes()), 2, z).is_err());
        }
        // Find a nonce with exactly z-1 zero bits: accepted at z-1 only.
        let short = (0u64..)
            .find(|&x| {
                let h = bound(&start.state, 2, x);
                zeros(&h, z - 1) && !zeros(&h, z)
            })
            .unwrap();
        let bytes = short.to_le_bytes();
        assert!(check(&mut start.clone(), &mut Reader::new(&bytes), 2, z).is_err());
        check(&mut start.clone(), &mut Reader::new(&bytes), 2, z - 1).unwrap();
        // Flip each bit of the honest nonce.
        for bit in 0..64 {
            let bad = (nonce ^ (1 << bit)).to_le_bytes();
            let mut v = start.clone();
            if check(&mut v, &mut Reader::new(&bad), 2, z).is_ok() {
                // Another valid nonce gives another seed, never the same one.
                assert_ne!(v.state, bound(&start.state, 2, nonce));
            }
        }
    }

    #[test]
    fn cap_is_an_explicit_error() {
        // The honest cap 2^(z+8) is reached with probability below e^-256,
        // so exercise the same loop with caps just below and at the answer.
        let z = 10;
        for i in 0..8 {
            let s = seed(500 + i);
            let (nonce, attempts) = search(&s, 1, z).unwrap();
            assert!(nonce < 1 << (z + SLACK) && attempts <= 1 << (z + SLACK));
            let err = bounded(&s, 1, z, nonce).unwrap_err();
            assert_eq!(err, "proof of work: no nonce below the attempt cap 2^(z+8)");
            assert_eq!(bounded(&s, 1, z, nonce + 1).unwrap().0, nonce);
            assert_eq!(bounded(&s, 1, z, 0), Err(err));
        }
        let s = seed(3);
        assert!(std::panic::catch_unwind(|| search(&s, 0, 0)).is_err());
        assert!(std::panic::catch_unwind(|| search(&s, 0, MAX_BITS + 1)).is_err());
    }
}
