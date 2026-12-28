//! Mode "final", per batch: proves one transition of the chain, with no recursion inside.
//!
//! Committed statement (80 bytes, the only public values):
//!   n_in (u64 LE) || h_in (32) || n_out (u64 LE) || h_out (32)
//! meaning n_out > n_in and h_out = SHA-256^(n_out - n_in)(h_in).
//! Such a proof says nothing about h_in itself: a publication in this mode is checked against
//! the chain only together with every earlier batch proof, or through the aggregation proof
//! (program chain-agg) made at the end.
#![no_main]
sp1_zkvm::entrypoint!(main);

use sha2::{Digest, Sha256};

pub fn main() {
    let n_in: u64 = sp1_zkvm::io::read();
    let h_in: [u8; 32] = sp1_zkvm::io::read();
    let k: u64 = sp1_zkvm::io::read();
    assert!(k >= 1, "empty batch");
    let mut h = h_in;
    for _ in 0..k {
        h = Sha256::digest(h).into();
    }
    let n_out = n_in.checked_add(k).expect("hash count overflow");
    let mut out = [0u8; 80];
    out[0..8].copy_from_slice(&n_in.to_le_bytes());
    out[8..40].copy_from_slice(&h_in);
    out[40..48].copy_from_slice(&n_out.to_le_bytes());
    out[48..80].copy_from_slice(&h);
    sp1_zkvm::io::commit_slice(&out);
}
