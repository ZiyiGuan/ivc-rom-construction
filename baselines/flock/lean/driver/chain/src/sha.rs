//! The application hash of the default build: iterated SHA-256 on 32-byte values (the paper's workload).
//! Everything here was in main.rs before the BLAKE3 build (blake.rs, feature `blake3-chain`) was added;
//! the code is unchanged, so this build proves, encodes and verifies exactly as before.

use flock_core::{
    circuit::{Cell, Circuit},
    field::F128,
    r1cs::BlockR1cs,
    union::SlotWitnessDest,
};
use flock_prover::{
    r1cs_hashes::sha2::{SHA256_IV, generate_witness_batch_major_partial_into, sha256_compress},
    schedule::IoWord,
};
use sha2::{Digest, Sha256};

use crate::{Shape, Statement, pack_u32_words};

pub const NAME: &str = "sha256";
pub const DOMAIN: &[u8] = b"flock-sha256-chain-v1";
/// The statement as the prefix parameters name it (prefix::Params::string).
pub const STATEMENT: &str = "sha256-iterated-on-32-raw-bytes";
pub const STATE_BYTES: usize = 32;
pub type St = [u8; STATE_BYTES];
/// Prefix header flag bits that name this build's chain (prefix.rs); the SHA-256 chain sets none.
pub const PREFIX_FLAG: u16 = 0;
/// The native implementation the verifier recomputes with, and its key in `replay` output.
pub const NATIVE_IMPL_KEY: &str = "sha256_impl";
pub const NATIVE_IMPL: &str = "sha2 crate 0.10 (runtime CPU feature detection), as linked into the verifier";
/// One gate row per hash; >= 7 keeps M = 15 + nu >= 22 (Flock's smallest embedded Ligerito config,
/// union::MIN_DENSE_M).
pub const MIN_NU: usize = 7;

/// SHA-256 padding of a 32-byte message: M[8] = 0x80000000, M[15] = 256 bits.
const PAD_WORDS: [u32; 8] = [0x8000_0000, 0, 0, 0, 0, 0, 0, 256];

pub type Compression = ([u32; 8], [u32; 16]);

// SHA-256 gate IO schema in 128-bit words of the row (same as Flock's test):
// h0,h1 = H_in (word cols 0,1); m0..m3 = M (cols 4..7); o0,o1 = H_out (cols 2,3).
pub fn schema() -> Vec<IoWord> {
    vec![
        IoWord::input(0),
        IoWord::input(1),
        IoWord::input(4),
        IoWord::input(5),
        IoWord::input(6),
        IoWord::input(7),
        IoWord::output(2),
        IoWord::output(3),
    ]
}
const SHA_H0: usize = 0;
const SHA_M0: usize = 2;
const SHA_O0: usize = 6;
const N_GATE_SLOTS: usize = 8;
const N_PUBLIC: usize = 8;

pub fn build_block_r1cs(nu: usize) -> BlockR1cs {
    flock_prover::r1cs_hashes::sha2::build_block_r1cs(nu)
}

pub fn witness_into(comps: &[Compression], nu: usize, dst: SlotWitnessDest<'_>) -> Vec<u8> {
    generate_witness_batch_major_partial_into(comps, nu, dst)
}

fn be_words(h: &[u8; 32]) -> [u32; 8] {
    std::array::from_fn(|w| u32::from_be_bytes([h[4 * w], h[4 * w + 1], h[4 * w + 2], h[4 * w + 3]]))
}
fn words_to_be_bytes(w: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&w[i].to_be_bytes());
    }
    out
}

/// The compressions of N chain steps from h_start, and h_end. Every step is
/// also checked against the `sha2` crate's SHA-256 of the 32-byte value.
pub fn chain_compressions(h_start: &[u8; 32], n: usize) -> (Vec<Compression>, [u8; 32]) {
    let mut h = *h_start;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let mut m = [0u32; 16];
        m[..8].copy_from_slice(&be_words(&h));
        m[8..].copy_from_slice(&PAD_WORDS);
        let out = sha256_compress(&SHA256_IV, &m);
        let next = words_to_be_bytes(&out);
        let reference: [u8; 32] = Sha256::digest(h).into();
        assert_eq!(next, reference, "Flock's sha256_compress disagrees with the sha2 crate");
        v.push((SHA256_IV, m));
        h = next;
    }
    (v, h)
}

pub fn native_chain(h_start: &[u8; 32], n: usize) -> [u8; 32] {
    let mut h = *h_start;
    for _ in 0..n {
        h = Sha256::digest(h).into();
    }
    h
}

fn pub_cell(p: usize, nu: usize) -> Cell {
    Cell::new(N_GATE_SLOTS + (p >> nu), p & ((1 << nu) - 1))
}

fn fixed_publics() -> Vec<Option<F128>> {
    let iv = pack_u32_words(&SHA256_IV);
    let pad = pack_u32_words(&PAD_WORDS);
    vec![Some(iv[0]), Some(iv[1]), Some(pad[0]), Some(pad[1]), None, None, None, None]
}

pub fn public_words(st: &Statement) -> Vec<F128> {
    let mut p = pack_u32_words(&SHA256_IV);
    p.extend(pack_u32_words(&PAD_WORDS));
    p.extend(pack_u32_words(&be_words(&st.h_start)));
    p.extend(pack_u32_words(&be_words(&st.h_end)));
    assert_eq!(p.len(), N_PUBLIC);
    p
}

pub fn build_circuit(shape: &Shape<'_>, n: usize, opt: bool) -> Circuit {
    assert!(n >= 2);
    let nu = shape.nu;
    let mut wires: Vec<Vec<Cell>> = Vec::with_capacity(2 * n + 8);
    for w in 0..2 {
        // IV -> every gate's H_in word w
        let mut c = vec![pub_cell(w, nu)];
        c.extend((0..n).map(|g| Cell::new(SHA_H0 + w, g)));
        wires.push(c);
    }
    for w in 0..2 {
        // padding -> every gate's M word 2+w (message bits 256..512)
        let mut c = vec![pub_cell(2 + w, nu)];
        c.extend((0..n).map(|g| Cell::new(SHA_M0 + 2 + w, g)));
        wires.push(c);
    }
    for w in 0..2 {
        wires.push(vec![pub_cell(4 + w, nu), Cell::new(SHA_M0 + w, 0)]);
    }
    for g in 0..n - 1 {
        for w in 0..2 {
            wires.push(vec![Cell::new(SHA_O0 + w, g), Cell::new(SHA_M0 + w, g + 1)]);
        }
    }
    for w in 0..2 {
        wires.push(vec![Cell::new(SHA_O0 + w, n - 1), pub_cell(6 + w, nu)]);
    }
    let c = Circuit::new_with_fixed_public(shape.registry, vec![n], fixed_publics(), wires)
        .unwrap_or_else(|e| panic!("chain circuit invalid: {e:?}"));
    assert_eq!(c.cells().num_gate_slots(), N_GATE_SLOTS);
    if opt { c.with_public_columns_opened().with_live_slots_packed() } else { c }
}
