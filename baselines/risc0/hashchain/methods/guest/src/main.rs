//! Guest program: one publication of the iterated SHA-256 chain h_{i+1} = SHA-256(h_i).
//!
//! Input (host -> guest, risc0 serde): this program's own image ID, the start value h_0, the
//! previous publication's state (absent for the first publication) and the batch size b.
//!
//! * If there is a previous publication, the guest verifies it by composition:
//!   `env::verify(self_id, journal_{t-1})` adds the assumption "a receipt exists for image
//!   `self_id` with this journal, exit code Halted(0), no assumptions". The host resolves it
//!   with the previous receipt (mode every: inside the succinct receipt; mode final: by nesting
//!   the previous composite receipt, compressed once at the end).
//! * It then applies b hashes. Each hash of a 32-byte message is exactly one SHA-256
//!   compression of the padded block h || 0x80 || 0^23 || be64(256), done with RISC Zero's
//!   SHA-256 accelerator (`sys_sha_compress`, via `risc0_zkvm::sha::Impl::compress`).
//! * It commits the 104-byte journal self_id || h_0 || h_N || le64(N).
//!
//! A verifier with the image ID I checks the receipt against I and that the journal's self_id
//! equals I; by induction every earlier publication was then a valid receipt for I as well.
use risc0_zkvm::guest::env;
use risc0_zkvm::sha::{Digest, Impl, Sha256, SHA256_INIT};
use serde::Deserialize;

#[derive(Deserialize)]
struct Prev {
    h: [u8; 32],
    n: u64,
}

#[derive(Deserialize)]
struct Input {
    self_id: [u32; 8],
    h0: [u8; 32],
    prev: Option<Prev>,
    batch: u32,
}

const JOURNAL_LEN: usize = 104;

fn journal(self_id: &[u32; 8], h0: &[u8; 32], h: &[u8; 32], n: u64) -> [u8; JOURNAL_LEN] {
    let mut j = [0u8; JOURNAL_LEN];
    for (i, w) in self_id.iter().enumerate() {
        j[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    j[32..64].copy_from_slice(h0);
    j[64..96].copy_from_slice(h);
    j[96..104].copy_from_slice(&n.to_le_bytes());
    j
}

fn main() {
    let input: Input = env::read();
    assert!(input.batch > 0, "empty batch");
    let (start, n0) = match &input.prev {
        None => (input.h0, 0u64),
        Some(p) => {
            let prev_journal = journal(&input.self_id, &input.h0, &p.h, p.n);
            env::verify(Digest::from(input.self_id), &prev_journal[..]).unwrap();
            (p.h, p.n)
        }
    };
    // Second half of the only block of a 32-byte message: the end marker 0x80, zeros, and the
    // message length in bits (256) as a big-endian 64-bit integer in the last 8 bytes.
    let mut pad = [0u8; 32];
    pad[0] = 0x80;
    pad[30] = 0x01;
    let pad = Digest::from_bytes(pad);
    let mut h = Digest::from_bytes(start);
    for _ in 0..input.batch {
        h = *Impl::compress(&SHA256_INIT, &h, &pad);
    }
    let n = n0.checked_add(input.batch as u64).unwrap();
    let hb: [u8; 32] = h.into();
    env::commit_slice(&journal(&input.self_id, &input.h0, &hb, n));
}
