//! Shared definitions for the RISC Zero hash-chain prover (`r0_hashchain`) and the fresh-process
//! verifier (`r0_verify`).
use std::time::Instant;

use anyhow::{ensure, Result};
use serde::Serialize;
use sha2::{Digest as _, Sha256};

use risc0_zkvm::ExecutorEnvBuilder;

/// The two guest programs (same statement, journal and composition; see methods/):
/// `std`  = methods/guest (hashchain-step): std, serde input, `Impl::compress`;
/// `lean` = methods/lean (hashchain-lean): no_std, raw-word input, the accelerator syscall in
///          place, so that a publication fits a 2^16-cycle segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Guest {
    Std,
    Lean,
}

impl Guest {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "std" => Ok(Guest::Std),
            "lean" => Ok(Guest::Lean),
            _ => anyhow::bail!("unknown guest {s} (std|lean)"),
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Guest::Std => "std",
            Guest::Lean => "lean",
        }
    }
    pub fn elf(&self) -> &'static [u8] {
        match self {
            Guest::Std => methods::HASHCHAIN_STEP_ELF,
            Guest::Lean => methods::HASHCHAIN_LEAN_ELF,
        }
    }
    pub fn id(&self) -> [u32; 8] {
        match self {
            Guest::Std => methods::HASHCHAIN_STEP_ID,
            Guest::Lean => methods::HASHCHAIN_LEAN_ID,
        }
    }
    pub fn id_hex(&self) -> String {
        risc0_zkvm::sha::Digest::from(self.id()).to_string()
    }

    /// Writes the guest's input for one publication.
    pub fn write_input(
        &self,
        b: &mut ExecutorEnvBuilder<'_>,
        h0: [u8; 32],
        prev: Option<&Journal>,
        batch: u32,
    ) -> Result<()> {
        match self {
            Guest::Std => {
                b.write(&GuestInput {
                    self_id: self.id(),
                    h0,
                    prev: prev.map(|j| Prev { h: j.h, n: j.n }),
                    batch,
                })?;
            }
            Guest::Lean => {
                let mut w = [0u32; 28];
                w[0..8].copy_from_slice(&self.id());
                w[8..16].copy_from_slice(&bytes_to_words(&h0));
                if let Some(j) = prev {
                    w[16] = 1;
                    w[17..25].copy_from_slice(&bytes_to_words(&j.h));
                    w[25] = j.n as u32;
                    w[26] = (j.n >> 32) as u32;
                }
                w[27] = batch;
                b.write_slice(&w);
            }
        }
        Ok(())
    }
}

fn bytes_to_words(b: &[u8; 32]) -> [u32; 8] {
    let mut w = [0u32; 8];
    for (i, x) in w.iter_mut().enumerate() {
        *x = u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
    }
    w
}

/// Journal layout committed by the guest: self_id (8 little-endian u32) || h_0 || h_N || le64(N).
pub const JOURNAL_LEN: usize = 104;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Journal {
    pub self_id: [u32; 8],
    pub h0: [u8; 32],
    pub h: [u8; 32],
    pub n: u64,
}

impl Journal {
    pub fn encode(&self) -> [u8; JOURNAL_LEN] {
        let mut j = [0u8; JOURNAL_LEN];
        for (i, w) in self.self_id.iter().enumerate() {
            j[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        j[32..64].copy_from_slice(&self.h0);
        j[64..96].copy_from_slice(&self.h);
        j[96..104].copy_from_slice(&self.n.to_le_bytes());
        j
    }

    pub fn decode(b: &[u8]) -> Result<Self> {
        ensure!(b.len() == JOURNAL_LEN, "journal has {} bytes, expected {}", b.len(), JOURNAL_LEN);
        let mut self_id = [0u32; 8];
        for (i, w) in self_id.iter_mut().enumerate() {
            *w = u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        }
        Ok(Self {
            self_id,
            h0: b[32..64].try_into().unwrap(),
            h: b[64..96].try_into().unwrap(),
            n: u64::from_le_bytes(b[96..104].try_into().unwrap()),
        })
    }
}

/// The previous publication's state, as the guest reads it (risc0 serde; field order matters).
#[derive(Serialize)]
pub struct Prev {
    pub h: [u8; 32],
    pub n: u64,
}

/// Guest input (must match `Input` in methods/guest/src/main.rs field for field).
#[derive(Serialize)]
pub struct GuestInput {
    pub self_id: [u32; 8],
    pub h0: [u8; 32],
    pub prev: Option<Prev>,
    pub batch: u32,
}

/// h -> SHA-256^k(h), natively (reference values for the checks only).
pub fn native_advance(mut h: [u8; 32], k: u64) -> [u8; 32] {
    for _ in 0..k {
        h = Sha256::digest(h).into();
    }
    h
}

/// Batch sizes of the publication schedule: full batches of `batch`, then the remainder.
pub fn schedule(n: u64, batch: u64) -> Vec<u64> {
    let mut v = vec![batch; (n / batch) as usize];
    if n % batch != 0 {
        v.push(n % batch);
    }
    v
}

pub fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Peak and current resident set of this process from /proc/self/status (Linux), in KiB.
pub fn rss_kib() -> (Option<u64>, Option<u64>) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let get = |key: &str| {
        s.lines()
            .find(|l| l.starts_with(key))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|x| x.parse::<u64>().ok())
    };
    (get("VmHWM:"), get("VmRSS:"))
}

pub fn sha256_hex(b: &[u8]) -> String {
    hex::encode(Sha256::digest(b))
}
