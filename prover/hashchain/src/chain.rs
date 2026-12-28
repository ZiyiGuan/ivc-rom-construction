//! The native workload: SHA-256 applied to the previous 32 raw bytes, with
//! standard padding (sha2 0.10; with the cargo feature hw-sha, its
//! hardware backends). `replay` is the one function every binary of this
//! crate uses to compute the chain directly: background_sha256 for the
//! verifier's uncovered hashes, the prover's boundary states and expected
//! endpoints, and replay_sha256, the standalone replay control. It is kept
//! out of line, so both binaries run the same compiled loop.
use sha2::{Digest, Sha256};

/// `num` iterations of SHA-256 from `state`.
#[inline(never)]
pub fn replay(mut state: [u8; 32], num: usize) -> [u8; 32] {
    for _ in 0..num {
        state = Sha256::digest(state).into();
    }
    state
}

/// The SHA-256 compression that sha2 0.10 dispatches to on this CPU, from
/// the same feature tests as its cpufeatures checks: SHA-NI (with SSE2,
/// SSSE3 and SSE4.1) on x86-64; on AArch64 the ARMv8 SHA-256 instructions,
/// which this crate uses only with hw-sha (sha2's asm feature). Otherwise
/// the portable code: sha2-asm's assembly on x86-64 with hw-sha, Rust
/// without it. A diagnostic for the benchmark logs.
pub fn backend() -> &'static str {
    imp::backend()
}

#[cfg(target_arch = "x86_64")]
mod imp {
    pub(super) fn backend() -> &'static str {
        let shani = std::arch::is_x86_feature_detected!("sha")
            && std::arch::is_x86_feature_detected!("sse2")
            && std::arch::is_x86_feature_detected!("ssse3")
            && std::arch::is_x86_feature_detected!("sse4.1");
        match (shani, cfg!(feature = "hw-sha")) {
            (true, _) => "x86_64 SHA-NI",
            (false, true) => "x86_64 sha2-asm (no SHA-NI)",
            (false, false) => "x86_64 portable Rust (no SHA-NI)",
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod imp {
    pub(super) fn backend() -> &'static str {
        match (cfg!(feature = "hw-sha"), std::arch::is_aarch64_feature_detected!("sha2")) {
            (true, true) => "aarch64 ARMv8 SHA-256",
            (true, false) => "aarch64 portable Rust (no SHA-256 instructions)",
            (false, _) => "aarch64 portable Rust (built without hw-sha)",
        }
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
mod imp {
    pub(super) fn backend() -> &'static str {
        "portable Rust"
    }
}

#[test]
fn chain_from_zero() {
    // Python hashlib: the first and the 16,384th state from 32 zero bytes.
    let hex = |x: [u8; 32]| x.iter().map(|b| format!("{b:02x}")).collect::<String>();
    assert_eq!(
        hex(replay([0; 32], 1)),
        "66687aadf862bd776c8fc18b8e9f8e20089714856ee233b3902a591d0d5f2925"
    );
    assert_eq!(
        hex(replay([0; 32], 16384)),
        "cff6a055443c520f3fe3b25c4a2e2bea7f1a5277cde9c99c8a91ad3325bf269f"
    );
    assert_eq!(replay(replay([0; 32], 100), 284), replay([0; 32], 384));
    assert_eq!(replay([7; 32], 0), [7; 32]);
    assert!(!backend().is_empty());
}
