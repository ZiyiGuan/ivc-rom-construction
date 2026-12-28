//! The application hash of the `blake3-chain` build: the
//! BLAKE3 compression chain of Flock's recursion tower, exactly as `native_chain` in
//! crates/flock-prover/src/tower/chain.rs at d5050a6 defines it:
//!
//!   h_{i+1} = compress(IV, h_i, counter = 0, block_len = 64, CHUNK_START | CHUNK_END | ROOT),
//!
//! with the full 16-word output fed back as the next message block and the chaining value pinned to the
//! IV. A state is 64 bytes: the 16 words little-endian, as BLAKE3 serializes its output. Read as bytes,
//! a step is the first 64 bytes of BLAKE3's extendable output on the 64-byte state, and the `blake3`
//! crate is the native implementation the verifier recomputes with. The tower example starts from 64
//! zero bytes, as `--h0` does by default here.
//!
//! The circuit is the tower leaf's (one BLAKE3 gate per compression, out(i) wired to m(i+1), statement
//! iv, params, h_start, then h_end), built with this driver's own proof-system settings: Flock's `Fast`
//! Ligerito profile, the default Merkle hash and transcript, as the SHA-256 build. The tower's leaves use
//! FastAffine with BLAKE3 Merkle trees and transcript instead; see the README.

use flock_core::{
    circuit::{Cell, Circuit},
    field::F128,
    r1cs::BlockR1cs,
    union::SlotWitnessDest,
};
use flock_prover::{
    r1cs_hashes::blake3::{
        self as b3, BLAKE3_IV, IO_CV0, IO_M0, IO_OUT_HI0, IO_OUT_LO0, IO_PARAMS, generate_witness_batch_major_partial_into,
        params_word,
    },
    schedule::IoWord,
};

use crate::{Shape, Statement, pack_u32_words};

pub const NAME: &str = "blake3";
pub const DOMAIN: &[u8] = b"flock-blake3-chain-v1";
pub const STATEMENT: &str = "blake3-xof64-iterated-on-64-raw-bytes";
pub const STATE_BYTES: usize = 64;
pub type St = [u8; STATE_BYTES];
/// Prefix header flag bit 1: a BLAKE3-chain prefix with 64-byte states.
pub const PREFIX_FLAG: u16 = 2;
pub const NATIVE_IMPL_KEY: &str = "blake3_impl";
pub const NATIVE_IMPL: &str =
    "blake3 crate 1.8 (runtime CPU feature detection; 64 bytes of XOF output per step), as linked into the verifier";
/// M = K_LOG + nu must reach Flock's smallest embedded Ligerito config (union::MIN_DENSE_M = 22).
pub const MIN_NU: usize = 22 - b3::K_LOG;

/// The tower's flag word (tower/gates_blake3.rs): a standalone single-block root.
pub const CHUNK_START: u32 = 1 << 0;
pub const CHUNK_END: u32 = 1 << 1;
pub const ROOT: u32 = 1 << 3;
pub const CHAIN_FLAGS: u32 = CHUNK_START | CHUNK_END | ROOT;

pub type Compression = b3::Compression;

/// iv (2 words) + params (1) + m (4) + out_lo (2) + out_hi (2), in Flock's `io_schema` order.
const N_GATE_SLOTS: usize = 11;
/// iv (2) + params (1) + h_start (4), then h_end (4): the tower leaf's 11-word statement.
const N_PUBLIC: usize = 11;

pub fn schema() -> Vec<IoWord> {
    b3::io_schema()
}

pub fn build_block_r1cs(nu: usize) -> BlockR1cs {
    b3::build_block_r1cs(nu)
}

pub fn witness_into(comps: &[Compression], nu: usize, dst: SlotWitnessDest<'_>) -> Vec<u8> {
    generate_witness_batch_major_partial_into(comps, nu, dst)
}

fn le_words(h: &St) -> [u32; 16] {
    std::array::from_fn(|w| u32::from_le_bytes([h[4 * w], h[4 * w + 1], h[4 * w + 2], h[4 * w + 3]]))
}
fn words_to_le_bytes(w: &[u32; 16]) -> St {
    let mut out = [0u8; STATE_BYTES];
    for i in 0..16 {
        out[4 * i..4 * i + 4].copy_from_slice(&w[i].to_le_bytes());
    }
    out
}

/// One step with the `blake3` crate: 64 bytes of output of BLAKE3 on the 64-byte state.
fn xof64(h: &St) -> St {
    let mut out = [0u8; STATE_BYTES];
    blake3::Hasher::new().update(h).finalize_xof().fill(&mut out);
    out
}

/// The compressions of N chain steps from h_start (Flock's own `blake3_compress`, which the circuit
/// proves), and h_end. Every step is also checked against the `blake3` crate.
pub fn chain_compressions(h_start: &St, n: usize) -> (Vec<Compression>, St) {
    let mut h = *h_start;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let m = le_words(&h);
        let out = flock_hash::blake3_compress(&BLAKE3_IV, &m, 0, 64, CHAIN_FLAGS);
        let next = words_to_le_bytes(&out);
        assert_eq!(next, xof64(&h), "Flock's blake3_compress disagrees with the blake3 crate");
        v.push((BLAKE3_IV, m, 0, 64, CHAIN_FLAGS));
        h = next;
    }
    (v, h)
}

pub fn native_chain(h_start: &St, n: usize) -> St {
    let mut h = *h_start;
    for _ in 0..n {
        h = xof64(&h);
    }
    h
}

fn pub_cell(p: usize, nu: usize) -> Cell {
    Cell::new(N_GATE_SLOTS + (p >> nu), p & ((1 << nu) - 1))
}

/// The i-th output word of a gate (out_lo then out_hi: the 16 output words in order).
fn out_slot(w: usize) -> usize {
    if w < 2 { IO_OUT_LO0 + w } else { IO_OUT_HI0 + (w - 2) }
}

fn fixed_publics() -> Vec<Option<F128>> {
    let iv = pack_u32_words(&BLAKE3_IV);
    let mut v = vec![Some(iv[0]), Some(iv[1]), Some(params_word(0, 64, CHAIN_FLAGS))];
    v.extend([None; 8]);
    v
}

pub fn public_words(st: &Statement) -> Vec<F128> {
    let mut p = pack_u32_words(&BLAKE3_IV);
    p.push(params_word(0, 64, CHAIN_FLAGS));
    p.extend(pack_u32_words(&le_words(&st.h_start)));
    p.extend(pack_u32_words(&le_words(&st.h_end)));
    assert_eq!(p.len(), N_PUBLIC);
    p
}

pub fn build_circuit(shape: &Shape<'_>, n: usize, opt: bool) -> Circuit {
    assert!(n >= 2);
    let nu = shape.nu;
    let mut wires: Vec<Vec<Cell>> = Vec::with_capacity(4 * n + 12);
    for w in 0..2 {
        // IV -> every gate's chaining-value word w
        let mut c = vec![pub_cell(w, nu)];
        c.extend((0..n).map(|g| Cell::new(IO_CV0 + w, g)));
        wires.push(c);
    }
    {
        // counter, block length and flags -> every gate's params word
        let mut c = vec![pub_cell(2, nu)];
        c.extend((0..n).map(|g| Cell::new(IO_PARAMS, g)));
        wires.push(c);
    }
    for w in 0..4 {
        wires.push(vec![pub_cell(3 + w, nu), Cell::new(IO_M0 + w, 0)]);
    }
    for g in 0..n - 1 {
        for w in 0..4 {
            wires.push(vec![Cell::new(out_slot(w), g), Cell::new(IO_M0 + w, g + 1)]);
        }
    }
    for w in 0..4 {
        wires.push(vec![Cell::new(out_slot(w), n - 1), pub_cell(7 + w, nu)]);
    }
    let c = Circuit::new_with_fixed_public(shape.registry, vec![n], fixed_publics(), wires)
        .unwrap_or_else(|e| panic!("chain circuit invalid: {e:?}"));
    assert_eq!(c.cells().num_gate_slots(), N_GATE_SLOTS);
    if opt { c.with_public_columns_opened().with_live_slots_packed() } else { c }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Flock's compression, the `blake3` crate and the tower's chain agree. The 4,096-compression value
    /// from 64 zero bytes is the honest h_end of the tower example `tower 4 1024 chain128 verify`
    /// (results/followup/runs/ivc-followup-20261222/e21-flock-tower/tower/oracle.json, boundaries[4]).
    #[test]
    fn chain_is_the_towers() {
        let (comps, h) = chain_compressions(&[0u8; STATE_BYTES], 4096);
        assert_eq!(comps.len(), 4096);
        assert_eq!(h, native_chain(&[0u8; STATE_BYTES], 4096));
        let hex: String = h.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "f9b4f96e436dccf1c8c67e9bb079e827411e9683ad1e73ec4a273784c4179ce8\
             510e506ce1d844e0a1e80419aace3d7de09a6e2a27d2d60329f3ba2344592a6f"
        );
        // One step is BLAKE3 of 64 bytes: its first 32 output bytes are the ordinary BLAKE3 hash.
        let one = native_chain(&[0u8; STATE_BYTES], 1);
        assert_eq!(&one[..32], blake3::hash(&[0u8; 64]).as_bytes());
    }

    /// Native step cost of the candidate implementations (cargo test --release -- --ignored --nocapture).
    #[test]
    #[ignore]
    fn native_step_cost() {
        let n = 1 << 20;
        let time = |name: &str, f: &dyn Fn(&St, usize) -> St| {
            let mut best = f64::MAX;
            let mut out = [0u8; STATE_BYTES];
            for _ in 0..5 {
                let t = std::time::Instant::now();
                out = std::hint::black_box(f(std::hint::black_box(&[0u8; STATE_BYTES]), n));
                best = best.min(t.elapsed().as_secs_f64());
            }
            println!("{name}: {:.1} ns/step", best * 1e9 / n as f64);
            out
        };
        let a = time("blake3 crate, Hasher + XOF", &native_chain);
        let b = time("flock_hash::blake3_compress", &|h, n| {
            let mut w = le_words(h);
            for _ in 0..n {
                w = flock_hash::blake3_compress(&BLAKE3_IV, &w, 0, 64, CHAIN_FLAGS);
            }
            words_to_le_bytes(&w)
        });
        assert_eq!(a, b);
    }
}
