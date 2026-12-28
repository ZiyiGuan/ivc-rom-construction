//! Mode "final", at the end: verifies every batch proof of program chain-step inside the zkVM
//! (deferred proofs, checked by the SP1 recursion when this execution is compressed) and checks
//! that their transitions chain from (0, h0) to (N, h_N).
//!
//! Input: the chain-step verification-key digest, h0, and the states (n_t, h_t) after every batch
//! t = 1..T, in order; the host passes the T batch proofs in the same order.
//! Committed statement (104 bytes, the only public values):
//!   step_vk (8 x u32 LE) || h0 (32) || N (u64 LE) || h_N (32)
//! The verifier checks the proof against this program's verification key and checks that
//! step_vk is the digest of chain-step's verification key.
#![no_main]
sp1_zkvm::entrypoint!(main);

use sha2::{Digest, Sha256};

fn step_statement(n_in: u64, h_in: &[u8; 32], n_out: u64, h_out: &[u8; 32]) -> [u8; 80] {
    let mut out = [0u8; 80];
    out[0..8].copy_from_slice(&n_in.to_le_bytes());
    out[8..40].copy_from_slice(h_in);
    out[40..48].copy_from_slice(&n_out.to_le_bytes());
    out[48..80].copy_from_slice(h_out);
    out
}

pub fn main() {
    let step_vk: [u32; 8] = sp1_zkvm::io::read();
    let h0: [u8; 32] = sp1_zkvm::io::read();
    let states: Vec<(u64, [u8; 32])> = sp1_zkvm::io::read();
    assert!(!states.is_empty(), "no batch");
    let (mut n, mut h) = (0u64, h0);
    for (n_t, h_t) in states.iter() {
        assert!(*n_t > n, "batches must advance");
        let pv_digest: [u8; 32] = Sha256::digest(step_statement(n, &h, *n_t, h_t)).into();
        sp1_zkvm::lib::verify::verify_sp1_proof(&step_vk, &pv_digest);
        n = *n_t;
        h = *h_t;
    }
    let mut out = [0u8; 104];
    for (i, w) in step_vk.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    out[32..64].copy_from_slice(&h0);
    out[64..72].copy_from_slice(&n.to_le_bytes());
    out[72..104].copy_from_slice(&h);
    sp1_zkvm::io::commit_slice(&out);
}
