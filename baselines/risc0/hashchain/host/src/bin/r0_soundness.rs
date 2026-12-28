//! Prints RISC Zero's own soundness estimates (risc0-zkp 3.0.6, src/prove/soundness.rs) for the
//! circuits and trace sizes this baseline uses: the rv32im circuit at the segment sizes seen in
//! the runs (2^17 rows; also 2^16 and the default segment limit 2^20) and the recursion circuit
//! at 2^18 rows (RECURSION_PO2; every lift/join/resolve program). The calculator's four regimes
//! (three are computed here, as in risc0-zkvm's own soundness tests):
//!   toy_model          ethSTARK Toy Problem Conjecture (the docs' 96/99-bit figures)
//!   conjectured_strict BCIKS20 Conjecture 8.4 + DEEP-FRI Conjecture 2.3 (list decoding to 1-rho)
//!   proven             proven list-decoding regime (Johnson bound, m = 16)
//! The per-proof numbers are the calculator's; how errors add up over the 3 proofs per
//! publication and over all publications is not part of it.
use risc0_circuit_recursion::CIRCUIT as RECURSION;
use risc0_circuit_rv32im::CircuitImpl as Rv32im;
use risc0_zkp::{
    adapter::TapsProvider,
    field::{
        baby_bear::{BabyBear, BabyBearExtElem},
        ExtElem,
    },
    hal::cpu::CpuHal,
    prove::soundness,
};
use serde_json::json;

type H = CpuHal<BabyBear>;

fn main() {
    let ext = BabyBearExtElem::EXT_SIZE;
    let mut rows = Vec::new();
    let rv = Rv32im;
    for po2 in [16usize, 17, 20] {
        let taps = rv.get_taps();
        let c = (1usize << po2) * ext;
        rows.push(json!({
            "circuit": "rv32im (segment proofs)",
            "po2": po2,
            "toy_model_bits": soundness::toy_model_security::<H>(taps, c),
            "conjectured_strict_bits": soundness::conjectured_strict::<H>(taps, c),
            "proven_bits": soundness::proven::<H>(taps, c),
        }));
    }
    let taps = RECURSION.get_taps();
    let c = (1usize << 18) * ext;
    rows.push(json!({
        "circuit": "recursion (lift, join, resolve)",
        "po2": 18,
        "toy_model_bits": soundness::toy_model_security::<H>(taps, c),
        "conjectured_strict_bits": soundness::conjectured_strict::<H>(taps, c),
        "proven_bits": soundness::proven::<H>(taps, c),
    }));
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "source": "risc0-zkp 3.0.6 src/prove/soundness.rs",
            "queries": risc0_zkp::QUERIES,
            "inv_rate": risc0_zkp::INV_RATE,
            "fri_fold": risc0_zkp::FRI_FOLD,
            "field": "BabyBear (p = 15*2^27 + 1), degree-4 extension",
            "ext_size": ext,
            "rows": rows,
        }))
        .unwrap()
    );
}
