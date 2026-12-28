//! Mode "every" (online IVC by self-recursion): publication t is one compressed SP1 proof of
//! this program. One execution verifies the previous publication's proof (a proof of this same
//! program) inside the zkVM and then applies the next batch of iterated SHA-256.
//!
//! Committed statement (104 bytes, the only public values):
//!   vk (8 x u32 little-endian) || h0 (32) || n (u64 little-endian) || h_n (32)
//! meaning h_n = SHA-256^n(h0), each SHA-256 applied to the previous raw 32-byte digest.
//! The verifier accepts a publication only if `vk` equals this program's own verification-key
//! digest, so by induction every proof verified inside the chain is a proof of this program.
//! Everything is committed in one call at the very end, so an execution that stops early
//! (a failed assertion) commits nothing and cannot carry a valid statement.
#![no_main]
sp1_zkvm::entrypoint!(main);

use sha2::{Digest, Sha256};

fn statement(vk: &[u32; 8], h0: &[u8; 32], n: u64, h: &[u8; 32]) -> [u8; 104] {
    let mut out = [0u8; 104];
    for (i, w) in vk.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    out[32..64].copy_from_slice(h0);
    out[64..72].copy_from_slice(&n.to_le_bytes());
    out[72..104].copy_from_slice(h);
    out
}

pub fn main() {
    let vk: [u32; 8] = sp1_zkvm::io::read();
    let h0: [u8; 32] = sp1_zkvm::io::read();
    let n_prev: u64 = sp1_zkvm::io::read();
    let h_prev: [u8; 32] = sp1_zkvm::io::read();
    let k: u64 = sp1_zkvm::io::read();
    assert!(k >= 1, "empty batch");
    if n_prev == 0 {
        // Base case: the chain starts at h0; there is no earlier publication.
        assert!(h_prev == h0, "the base case must start at h0");
    } else {
        // Recursive case: the previous publication is a compressed proof of this program (vk)
        // whose public values are exactly statement(vk, h0, n_prev, h_prev). The proof is not
        // read here: the SP1 recursion verifies it (deferred proof) when this execution is
        // proved in compressed mode.
        let pv_digest: [u8; 32] = Sha256::digest(statement(&vk, &h0, n_prev, &h_prev)).into();
        sp1_zkvm::lib::verify::verify_sp1_proof(&vk, &pv_digest);
    }
    let mut h = h_prev;
    for _ in 0..k {
        h = Sha256::digest(h).into();
    }
    let n = n_prev.checked_add(k).expect("hash count overflow");
    sp1_zkvm::io::commit_slice(&statement(&vk, &h0, n, &h));
}
