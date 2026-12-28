//! Lean guest (no_std, no serde): the same statement, journal and composition as the `guest`
//! program (hashchain-step), with less fixed overhead per publication, so that a publication
//! (verification of the previous one plus 100 hashes) fits a 2^16-cycle segment.
//!
//! Input: 28 little-endian u32 words (env::read_slice)
//!   [0..8)  self_id (this program's image ID)
//!   [8..16) h_0 (32 bytes in memory order)
//!   [16]    1 if there is a previous publication, else 0
//!   [17..25) previous h_N (32 bytes in memory order)
//!   [25],[26] previous N (low, high)
//!   [27]    batch size b
//! Journal: 26 words = 104 bytes, identical layout to hashchain-step:
//!   self_id || h_0 || h_N || le64(N).
//! Each hash of a 32-byte message is one SHA-256 compression of h || 0x80 || 0^23 || be64(256),
//! done by the SHA-256 accelerator (`sys_sha_compress`), in place on the stack.
#![no_main]
#![no_std]

use risc0_zkvm::guest::env;
use risc0_zkvm::sha::{Digest, SHA256_INIT};
use risc0_zkvm_platform::syscall::sys_sha_compress;

risc0_zkvm::guest::entry!(main);

fn main() {
    let mut w = [0u32; 28];
    env::read_slice(&mut w);
    let batch = w[27];
    assert!(batch > 0);
    let mut j = [0u32; 26];
    j[0..16].copy_from_slice(&w[0..16]); // self_id, h_0
    let mut state = [0u32; 8];
    let n0: u64;
    if w[16] == 0 {
        state.copy_from_slice(&w[8..16]);
        n0 = 0;
    } else {
        // The previous publication's journal, verified by composition.
        j[16..26].copy_from_slice(&w[17..27]);
        let mut id = [0u32; 8];
        id.copy_from_slice(&w[0..8]);
        env::verify(Digest::from(id), &j[..]).unwrap();
        state.copy_from_slice(&w[17..25]);
        n0 = (w[25] as u64) | ((w[26] as u64) << 32);
    }
    // Second half of the padded block, as little-endian words: byte 0 = 0x80, bytes 30..32 =
    // 0x01 0x00 (the big-endian 64-bit bit length 256 ends the block).
    let pad: [u32; 8] = [0x80, 0, 0, 0, 0, 0, 0, 0x0001_0000];
    let init: [u32; 8] = SHA256_INIT.into();
    for _ in 0..batch {
        let block1 = state;
        unsafe { sys_sha_compress(&mut state, &init, &block1, &pad) };
    }
    let n = n0.checked_add(batch as u64).unwrap();
    j[16..24].copy_from_slice(&state);
    j[24] = n as u32;
    j[25] = (n >> 32) as u32;
    env::commit_slice(&j);
}
