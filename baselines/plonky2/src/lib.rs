//! Recursive-SNARK IVC baseline: Plonky2 cyclic recursion over an iterated SHA-256 chain.
//!
//! The chain starts from 32 zero bytes and each hash is SHA-256 of the previous raw 32-byte
//! digest (one compression of a single padded 64-byte block). One circuit is used for every
//! step. A step proof verifies the previous step proof inside the circuit (Plonky2's
//! `conditionally_verify_cyclic_proof_or_dummy`) and then applies `k` hash slots, of which the
//! first `j` (1 <= j <= k, chosen by a constrained one-hot witness) are counted. The public
//! inputs are
//!
//! * `0..8`   initial digest as eight big-endian 32-bit words,
//! * `8..16`  current digest as eight big-endian 32-bit words,
//! * `16`     number of hashes applied since the initial digest,
//! * `17..85` the circuit's own verifier data (circuit digest and constants/sigmas cap), which
//!   Plonky2's cyclic recursion places at the end and `check_cyclic_proof_verifier_data` checks.
//!
//! `direct_circuit` is the non-recursive control. It has the same `k` hash slots, one-hot count,
//! range checks on the starting words, field, configuration and proof encoding, but no inner
//! proof: its starting digest is a public input. Its 17 public inputs use the same layout, with
//! the chunk's starting digest at `0..8`, its end digest at `8..16` and its hash count at `16`.
//! A list of direct proofs proves a chain only if consecutive endpoints match, which the
//! verifier checks outside the circuit (`verify_chunk_list`).
#![deny(unsafe_code)]

#[cfg(feature = "jemalloc")]
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

use std::time::Instant;

use anyhow::{anyhow, ensure, Context as _, Result};
use plonky2::field::goldilocks_field::GoldilocksField;
use plonky2::field::types::{Field, PrimeField64};
use plonky2::gates::noop::NoopGate;
use plonky2::hash::hash_types::RichField;
use plonky2::iop::generator::generate_partial_witness;
use plonky2::iop::target::{BoolTarget, Target};
use plonky2::iop::witness::{PartialWitness, WitnessWrite};
use plonky2::plonk::circuit_builder::CircuitBuilder;
use plonky2::plonk::circuit_data::{
    CircuitConfig, CircuitData, CommonCircuitData, VerifierCircuitData, VerifierCircuitTarget,
};
use plonky2::plonk::config::PoseidonGoldilocksConfig;
use plonky2::plonk::proof::{
    CompressedProofWithPublicInputs, ProofWithPublicInputs, ProofWithPublicInputsTarget,
};
use plonky2::recursion::cyclic_recursion::check_cyclic_proof_verifier_data;
use plonky2::recursion::dummy_circuit::cyclic_base_proof;
use plonky2::util::serialization::{Buffer, Read};
use plonky2_crypto::biguint::BigUintTarget;
use plonky2_crypto::hash::sha256::CircuitBuilderHashSha2;
use plonky2_crypto::hash::HashInputTarget;
use plonky2_crypto::u32::arithmetic_u32::{CircuitBuilderU32, U32Target};
use plonky2::field::extension::Extendable;
use sha2::Digest as _;

pub const D: usize = 2;
pub type C = PoseidonGoldilocksConfig;
pub type F = GoldilocksField;
pub type Digest = [u8; 32];
pub type Proof = ProofWithPublicInputs<F, C, D>;

pub const PI_INITIAL: usize = 0;
pub const PI_CURRENT: usize = 8;
pub const PI_COUNT: usize = 16;
/// Number of application public inputs; the cyclic verifier data follows.
pub const PI_APP: usize = 17;

/// The two parameter sets. Both are *conjectured* security levels (see README).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    /// `CircuitConfig::standard_recursion_config()`: rate 1/8, 28 queries, 16 PoW bits.
    Std,
    /// Same circuit shape, 38 queries and 16 PoW bits (38 * 3 + 16 = 130 conjectured FRI bits).
    C128,
}

impl Profile {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "std" | "standard" => Ok(Profile::Std),
            "c128" | "128" => Ok(Profile::C128),
            _ => Err(anyhow!("unknown configuration {s:?}; use std or c128")),
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Profile::Std => "std",
            Profile::C128 => "c128",
        }
    }
    pub fn config(&self) -> CircuitConfig {
        let mut c = CircuitConfig::standard_recursion_config();
        if *self == Profile::C128 {
            c.fri_config.num_query_rounds = 38;
            c.security_bits = 128;
        }
        c
    }
}

pub fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

pub fn hex(x: &[u8]) -> String {
    x.iter().map(|b| format!("{b:02x}")).collect()
}

/// Big-endian 32-bit words of a digest, as SHA-256 uses them.
pub fn words(d: &Digest) -> [u32; 8] {
    core::array::from_fn(|i| u32::from_be_bytes(d[4 * i..4 * i + 4].try_into().unwrap()))
}

pub fn digest_from_words(w: &[u32; 8]) -> Digest {
    let mut d = [0u8; 32];
    for (i, x) in w.iter().enumerate() {
        d[4 * i..4 * i + 4].copy_from_slice(&x.to_be_bytes());
    }
    d
}

pub fn sha256(d: &Digest) -> Digest {
    sha2::Sha256::digest(d).into()
}

/// RustCrypto reference: `n` iterations of SHA-256 on the raw 32-byte digest, from 32 zero bytes.
pub fn native_chain(n: usize) -> Digest {
    let mut d = [0u8; 32];
    for _ in 0..n {
        d = sha256(&d);
    }
    d
}

/// SHA-256 of a 32-byte message: one compression of the padded block
/// `prev || 0x80 || 0^23 || be64(256)`, using the plonky2-crypto gadget.
pub fn sha256_gadget<FF: RichField + Extendable<DD>, const DD: usize>(
    builder: &mut CircuitBuilder<FF, DD>,
    prev: &[U32Target; 8],
) -> [U32Target; 8] {
    let mut limbs = prev.to_vec();
    limbs.push(builder.constant_u32(0x8000_0000));
    for _ in 0..6 {
        limbs.push(builder.constant_u32(0));
    }
    limbs.push(builder.constant_u32(256));
    let input = HashInputTarget {
        input: BigUintTarget { limbs },
        input_bits: 512,
        blocks: vec![],
    };
    let out = builder.hash_sha256(&input);
    assert_eq!(out.limbs.len(), 8);
    core::array::from_fn(|i| out.limbs[i])
}

pub struct StepTargets {
    pub condition: BoolTarget,
    pub inner_proof: ProofWithPublicInputsTarget<D>,
    pub verifier_data: VerifierCircuitTarget,
    /// One-hot selector: `active[j-1]` is set when the step counts `j` hashes.
    pub active: Vec<BoolTarget>,
}

/// `Probe` mirrors the real circuit gate for gate but replaces the dummy proof (which Plonky2
/// generates while building) by unconstrained targets, so that probing for the fixed point of
/// the common data is cheap. `Real` uses `conditionally_verify_cyclic_proof_or_dummy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Probe,
    Real,
}

pub fn step_circuit(
    builder: &mut CircuitBuilder<F, D>,
    k: usize,
    common: &CommonCircuitData<F, D>,
    mode: Mode,
) -> Result<StepTargets> {
    assert!(k >= 1);
    let initial = builder.add_virtual_targets(8);
    builder.register_public_inputs(&initial);
    let current = builder.add_virtual_targets(8);
    builder.register_public_inputs(&current);
    let count = builder.add_virtual_public_input();
    let verifier_data = builder.add_verifier_data_public_inputs();
    ensure!(builder.num_public_inputs() == common.num_public_inputs || mode == Mode::Probe);

    let condition = builder.add_virtual_bool_target_safe();
    let inner_proof = builder.add_virtual_proof_with_pis(common);
    let inner = inner_proof.public_inputs.clone();
    ensure!(inner.len() >= PI_APP, "inner common data has too few public inputs");
    // The initial digest is carried unchanged along the chain. (In the base case it is
    // connected to the public inputs of the unverified base proof, as in Plonky2's own test.)
    for i in 0..8 {
        builder.connect(initial[i], inner[PI_INITIAL + i]);
    }
    let start: [U32Target; 8] = core::array::from_fn(|i| {
        U32Target(builder.select(condition, inner[PI_CURRENT + i], initial[i]))
    });
    for w in &start {
        builder.range_check(w.0, 32);
    }
    let count_in = builder.mul(condition.target, inner[PI_COUNT]);

    let slots = hash_slots(builder, start, k);
    for w in 0..8 {
        builder.connect(current[w], slots.end[w]);
    }
    let count_out = builder.add(count_in, slots.used);
    builder.connect(count, count_out);

    match mode {
        Mode::Real => builder.conditionally_verify_cyclic_proof_or_dummy::<C>(
            condition,
            &inner_proof,
            common,
        )?,
        Mode::Probe => {
            let other = builder.add_virtual_proof_with_pis(common);
            let other_vd =
                builder.add_virtual_verifier_data(common.config.fri_config.cap_height);
            builder.conditionally_verify_cyclic_proof::<C>(
                condition,
                &inner_proof,
                &other,
                &other_vd,
                common,
            )?
        }
    }
    Ok(StepTargets {
        condition,
        inner_proof,
        verifier_data,
        active: slots.active,
    })
}

/// The application logic shared by `step_circuit` and `direct_circuit`.
pub struct HashSlots {
    /// One-hot selector: `active[j-1]` is set when the circuit counts `j` hashes.
    pub active: Vec<BoolTarget>,
    /// The digest after `j` hashes (the output of slot `j`).
    pub end: [Target; 8],
    /// `j`, the number of hashes counted.
    pub used: Target,
}

/// Apply `k` hash slots to `start` and select the output of slot `j`, where `j` is given by a
/// constrained one-hot witness. The caller range-checks `start` and connects `end` and `used`.
/// `step_circuit` makes the same builder calls in the same order as before this function was
/// factored out of it, so the cyclic circuits and their verifier data are unchanged
/// (`tests/direct.rs` checks the archived hashes).
pub fn hash_slots(builder: &mut CircuitBuilder<F, D>, start: [U32Target; 8], k: usize) -> HashSlots {
    let active: Vec<BoolTarget> = (0..k)
        .map(|_| builder.add_virtual_bool_target_safe())
        .collect();
    let zero = builder.zero();
    let mut selected = [zero; 8];
    let mut used = zero;
    let mut ones = zero;
    let mut state = start;
    for (i, b) in active.iter().enumerate() {
        state = sha256_gadget(builder, &state);
        for w in 0..8 {
            selected[w] = builder.mul_add(b.target, state[w].0, selected[w]);
        }
        used = builder.mul_const_add(F::from_canonical_usize(i + 1), b.target, used);
        ones = builder.add(ones, b.target);
    }
    builder.assert_one(ones);
    HashSlots {
        active,
        end: selected,
        used,
    }
}

pub struct DirectTargets {
    /// Public inputs `0..8`: the chunk's starting digest.
    pub start: Vec<Target>,
    /// One-hot selector, as in `StepTargets`.
    pub active: Vec<BoolTarget>,
}

/// The non-recursive control: `step_circuit` without the inner proof. Public inputs are the
/// starting digest (`0..8`), the digest after the counted hashes (`8..16`) and their number
/// (`16`). As in the cyclic circuit, the eight starting words are range-checked to 32 bits.
pub fn direct_circuit(builder: &mut CircuitBuilder<F, D>, k: usize) -> DirectTargets {
    assert!(k >= 1);
    let start = builder.add_virtual_targets(8);
    builder.register_public_inputs(&start);
    let end = builder.add_virtual_targets(8);
    builder.register_public_inputs(&end);
    let count = builder.add_virtual_public_input();
    let words: [U32Target; 8] = core::array::from_fn(|i| U32Target(start[i]));
    for w in &words {
        builder.range_check(w.0, 32);
    }
    let slots = hash_slots(builder, words, k);
    for w in 0..8 {
        builder.connect(end[w], slots.end[w]);
    }
    builder.connect(count, slots.used);
    DirectTargets {
        start,
        active: slots.active,
    }
}

/// Common data of a trivial circuit, used only as the starting point of the fixed-point search.
fn seed_common(config: &CircuitConfig) -> CommonCircuitData<F, D> {
    let mut builder = CircuitBuilder::<F, D>::new(config.clone());
    let t = builder.add_virtual_target();
    builder.register_public_input(t);
    while builder.num_gates() < 1 << 12 {
        builder.add_gate(NoopGate, vec![]);
    }
    let mut common = builder.build::<C>().common;
    common.num_public_inputs = PI_APP + 4 + 4 * config.fri_config.num_cap_elements();
    common
}

pub struct FixedPoint {
    pub common: CommonCircuitData<F, D>,
    pub iterations: usize,
    /// Gates placed by the step logic and the recursive verifier, before Plonky2 adds the
    /// public-input hashing, constant gates and padding at build time.
    pub gates_before_build: usize,
}

/// Iterate "build the step circuit verifying a proof with common data X" until the circuit's own
/// common data equals X; cyclic recursion requires exactly this fixed point.
pub fn fixed_point(k: usize, config: &CircuitConfig) -> Result<FixedPoint> {
    let mut common = seed_common(config);
    for iterations in 1..=8 {
        let mut builder = CircuitBuilder::<F, D>::new(config.clone());
        step_circuit(&mut builder, k, &common, Mode::Probe)?;
        let gates_before_build = builder.num_gates();
        let (data, ok) = builder.try_build_with_options::<C>(false);
        if ok {
            return Ok(FixedPoint {
                common,
                iterations,
                gates_before_build,
            });
        }
        common = data.common;
    }
    Err(anyhow!("common data did not reach a fixed point"))
}

pub struct Step {
    pub k: usize,
    pub profile: Profile,
    pub data: CircuitData<F, C, D>,
    pub targets: StepTargets,
    pub fixed_point_iterations: usize,
    pub gates_before_build: usize,
    pub probe_ms: f64,
    pub build_ms: f64,
}

impl Step {
    pub fn build(k: usize, profile: Profile) -> Result<Self> {
        Self::build_with(k, profile, |_| {})
    }

    /// `build`, calling `inspect` on the real circuit's builder just before Plonky2 builds it.
    /// The statistics binary uses this to read gate counts; the time spent in `inspect` is not
    /// included in `build_ms`.
    pub fn build_with(
        k: usize,
        profile: Profile,
        inspect: impl FnOnce(&CircuitBuilder<F, D>),
    ) -> Result<Self> {
        let config = profile.config();
        let t = Instant::now();
        let fp = fixed_point(k, &config)?;
        let probe_ms = ms(t);
        let t = Instant::now();
        let mut builder = CircuitBuilder::<F, D>::new(config);
        let targets = step_circuit(&mut builder, k, &fp.common, Mode::Real)?;
        ensure!(builder.num_gates() >= fp.gates_before_build);
        let t_inspect = Instant::now();
        inspect(&builder);
        let inspect_ms = ms(t_inspect);
        let (data, ok) = builder.try_build_with_options::<C>(true);
        ensure!(ok && data.common == fp.common, "real circuit differs from the probe");
        let build_ms = ms(t) - inspect_ms;
        Ok(Step {
            k,
            profile,
            data,
            targets,
            fixed_point_iterations: fp.iterations,
            gates_before_build: fp.gates_before_build,
            probe_ms,
            build_ms,
        })
    }

    pub fn degree_bits(&self) -> usize {
        self.data.common.degree_bits()
    }

    /// Plonky2's documented base case: a dummy proof whose public inputs carry the initial
    /// digest and the circuit's own verifier data. It is never verified (condition = false).
    pub fn base_proof(&self, initial: &Digest) -> Proof {
        let pis = words(initial)
            .iter()
            .enumerate()
            .filter(|(_, &w)| w != 0)
            .map(|(i, &w)| (PI_INITIAL + i, F::from_canonical_u32(w)))
            .collect();
        cyclic_base_proof(&self.data.common, &self.data.verifier_only, pis)
    }

    /// The prover's inputs for one step: verify `inner` (or, if `first`, the dummy) and apply
    /// `used` hashes. Plonky2's generators derive the rest of the witness.
    pub fn witness(&self, inner: &Proof, first: bool, used: usize) -> Result<PartialWitness<F>> {
        ensure!((1..=self.k).contains(&used));
        let t = &self.targets;
        let mut pw = PartialWitness::new();
        pw.set_bool_target(t.condition, !first)?;
        pw.set_proof_with_pis_target(&t.inner_proof, inner)?;
        pw.set_verifier_data_target(&t.verifier_data, &self.data.verifier_only)?;
        for (i, b) in t.active.iter().enumerate() {
            pw.set_bool_target(*b, i + 1 == used)?;
        }
        Ok(pw)
    }

    /// Prove one step: verify `inner` (or, if `first`, the dummy) and apply `used` hashes.
    pub fn prove(&self, inner: &Proof, first: bool, used: usize) -> Result<Proof> {
        let pw = self.witness(inner, first, used)?;
        if std::env::var_os("PLONKY2_TIMING").is_some() {
            // Same as CircuitData::prove, but print Plonky2's timing tree at info level.
            let mut timing =
                plonky2::util::timing::TimingTree::new("prove step", log::Level::Info);
            let proof = plonky2::plonk::prover::prove::<F, C, D>(
                &self.data.prover_only,
                &self.data.common,
                pw,
                &mut timing,
            )?;
            timing.print();
            return Ok(proof);
        }
        self.data.prove(pw)
    }

    pub fn verifier_data(&self) -> VerifierCircuitData<F, C, D> {
        self.data.verifier_data()
    }
}

/// The direct circuit for chunks of 1..=k hashes, built once.
pub struct Direct {
    pub k: usize,
    pub profile: Profile,
    pub data: CircuitData<F, C, D>,
    pub targets: DirectTargets,
    /// Gates placed by `direct_circuit`, before Plonky2 adds the public-input hashing, constant
    /// gates and padding at build time.
    pub gates_before_build: usize,
    pub build_ms: f64,
}

impl Direct {
    pub fn build(k: usize, profile: Profile) -> Result<Self> {
        Self::build_with(k, profile, |_| {})
    }

    /// As `Step::build_with`.
    pub fn build_with(
        k: usize,
        profile: Profile,
        inspect: impl FnOnce(&CircuitBuilder<F, D>),
    ) -> Result<Self> {
        ensure!(k >= 1);
        let t = Instant::now();
        let mut builder = CircuitBuilder::<F, D>::new(profile.config());
        let targets = direct_circuit(&mut builder, k);
        let gates_before_build = builder.num_gates();
        let t_inspect = Instant::now();
        inspect(&builder);
        let inspect_ms = ms(t_inspect);
        let data = builder.build::<C>();
        let build_ms = ms(t) - inspect_ms;
        ensure!(data.common.num_public_inputs == PI_APP);
        Ok(Direct {
            k,
            profile,
            data,
            targets,
            gates_before_build,
            build_ms,
        })
    }

    pub fn degree_bits(&self) -> usize {
        self.data.common.degree_bits()
    }

    /// The prover's inputs for one chunk: `used` hashes starting from `start`.
    pub fn witness(&self, start: &Digest, used: usize) -> Result<PartialWitness<F>> {
        ensure!((1..=self.k).contains(&used));
        let mut pw = PartialWitness::new();
        for (t, w) in self.targets.start.iter().zip(words(start)) {
            pw.set_target(*t, F::from_canonical_u32(w))?;
        }
        for (i, b) in self.targets.active.iter().enumerate() {
            pw.set_bool_target(*b, i + 1 == used)?;
        }
        Ok(pw)
    }

    pub fn prove(&self, start: &Digest, used: usize) -> Result<Proof> {
        self.data.prove(self.witness(start, used)?)
    }

    pub fn verifier_data(&self) -> VerifierCircuitData<F, C, D> {
        self.data.verifier_data()
    }
}

/// A proof with the time spent generating the witness (Plonky2's generators, from the prover's
/// inputs) and the time spent proving from that witness.
pub struct TimedProof {
    pub proof: Proof,
    pub witness_ms: f64,
    pub prove_ms: f64,
}

/// `CircuitData::prove`, split at the same point as `plonky2::plonk::prover::prove`: first
/// `generate_partial_witness`, then `prove_with_partition_witness`. With `PLONKY2_TIMING` set,
/// Plonky2's timing tree for the second part is logged at info level.
pub fn prove_timed(data: &CircuitData<F, C, D>, inputs: PartialWitness<F>) -> Result<TimedProof> {
    let level = if std::env::var_os("PLONKY2_TIMING").is_some() {
        log::Level::Info
    } else {
        log::Level::Debug
    };
    let mut timing = plonky2::util::timing::TimingTree::new("prove from witness", level);
    let t = Instant::now();
    let witness = generate_partial_witness(inputs, &data.prover_only, &data.common)?;
    let witness_ms = ms(t);
    let t = Instant::now();
    let proof = plonky2::plonk::prover::prove_with_partition_witness::<F, C, D>(
        &data.prover_only,
        &data.common,
        witness,
        &mut timing,
    )?;
    let prove_ms = ms(t);
    if level == log::Level::Info {
        timing.print();
    }
    Ok(TimedProof {
        proof,
        witness_ms,
        prove_ms,
    })
}

/// The statement of one direct chunk proof: it verifies under the direct circuit's verifier data,
/// and its public inputs are exactly (start digest, end digest, hash count).
pub fn verify_direct_statement(
    vd: &VerifierCircuitData<F, C, D>,
    proof: Proof,
    start: &Digest,
    end: &Digest,
    count: u64,
) -> Result<()> {
    ensure!(vd.common.num_public_inputs == PI_APP, "not the direct circuit's verifier data");
    ensure!(proof.public_inputs.len() == PI_APP, "unexpected public input length");
    ensure!(
        proof.public_inputs[..] == statement_inputs(start, end, count)[..],
        "public inputs do not match the claimed statement"
    );
    vd.verify(proof)
}

/// The chunk sizes of an `n`-hash chain published every `batch` hashes with at most `k` hashes
/// per proof: the IVC driver's steps, which the direct prover proves one proof each.
pub fn chunk_sizes(n: usize, batch: usize, k: usize) -> Vec<usize> {
    let mut done = 0;
    let mut sizes = vec![];
    for target in publications(n, batch) {
        sizes.extend(split(target - done, k));
        done = target;
    }
    sizes
}

/// Incremental check of a list of direct chunk proofs, one proof at a time (see
/// `verify_chunk_list`).
pub struct ChainCheck {
    previous: Digest,
    chunks: usize,
    hashes: u64,
}

impl Default for ChainCheck {
    fn default() -> Self {
        ChainCheck {
            previous: [0u8; 32],
            chunks: 0,
            hashes: 0,
        }
    }
}

impl ChainCheck {
    /// Check the next proof, which must cover `size` hashes from the previous end (32 zero bytes
    /// for the first). Returns its end digest.
    pub fn push(
        &mut self,
        vd: &VerifierCircuitData<F, C, D>,
        bytes: &[u8],
        size: usize,
    ) -> Result<Digest> {
        let i = self.chunks;
        let proof = decode_proof(bytes, &vd.common).with_context(|| format!("chunk {i}"))?;
        ensure!(proof.public_inputs.len() == PI_APP, "chunk {i}: unexpected public input length");
        let end = digest_of_inputs(&proof.public_inputs);
        verify_direct_statement(vd, proof, &self.previous, &end, size as u64)
            .with_context(|| format!("chunk {i} ({size} hashes) does not verify"))?;
        self.previous = end;
        self.chunks += 1;
        self.hashes += size as u64;
        Ok(end)
    }

    /// The whole list: `chunks` proofs, ending at `digest`.
    pub fn finish(&self, chunks: usize, digest: &Digest) -> Result<u64> {
        ensure!(self.chunks == chunks, "expected {chunks} chunk proofs, got {}", self.chunks);
        ensure!(self.previous == *digest, "the last chunk does not end at the claimed digest");
        Ok(self.hashes)
    }
}

/// Verify a list of direct chunk proofs as one claim: the chain of `sizes.iter().sum()` hashes
/// from 32 zero bytes ends at `digest`. Every proof must decode from exactly its bytes and verify;
/// its count must be the scheduled size; its start must be the previous proof's end (32 zero
/// bytes for the first); and the last end must be `digest`. Returns the time to decode and verify
/// each proof, in milliseconds.
pub fn verify_chunk_list(
    vd: &VerifierCircuitData<F, C, D>,
    proofs: &[impl AsRef<[u8]>],
    sizes: &[usize],
    digest: &Digest,
) -> Result<Vec<f64>> {
    ensure!(
        proofs.len() == sizes.len(),
        "expected {} chunk proofs, got {}",
        sizes.len(),
        proofs.len()
    );
    let mut check = ChainCheck::default();
    let mut times = Vec::with_capacity(proofs.len());
    for (bytes, &size) in proofs.iter().zip(sizes) {
        let t = Instant::now();
        check.push(vd, bytes.as_ref(), size)?;
        times.push(ms(t));
    }
    check.finish(sizes.len(), digest)?;
    Ok(times)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&sha2::Sha256::digest(bytes))
}

/// A `log` sink for the statistics and chunk binaries. Plonky2 reports the number of rows before
/// padding, and per gate type through `CircuitBuilder::print_gate_counts`, only as debug log
/// messages; this sink keeps those lines from Plonky2's circuit builder. With `PLONKY2_TIMING`
/// or `RUST_LOG` set, it also prints messages at info level and above to stderr.
pub mod build_log {
    use std::sync::Mutex;

    static LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());
    struct Sink {
        echo: bool,
    }
    static SINK_QUIET: Sink = Sink { echo: false };
    static SINK_ECHO: Sink = Sink { echo: true };

    fn kept(target: &str) -> bool {
        target.starts_with("plonky2::plonk::circuit_builder")
            || target.starts_with("plonky2::util::context_tree")
    }

    impl log::Log for Sink {
        fn enabled(&self, m: &log::Metadata) -> bool {
            kept(m.target()) || (self.echo && m.level() <= log::Level::Info)
        }
        fn log(&self, r: &log::Record) {
            if self.echo && r.level() <= log::Level::Info {
                eprintln!("{}", r.args());
            } else if r.level() == log::Level::Debug && kept(r.target()) {
                LINES.lock().unwrap().push(r.args().to_string());
            }
        }
        fn flush(&self) {}
    }

    fn echo() -> bool {
        std::env::var_os("PLONKY2_TIMING").is_some() || std::env::var_os("RUST_LOG").is_some()
    }

    /// Install the sink and record Plonky2's debug messages until `quiet`.
    pub fn install() {
        let sink: &'static Sink = if echo() { &SINK_ECHO } else { &SINK_QUIET };
        let _ = log::set_logger(sink);
        log::set_max_level(log::LevelFilter::Debug);
    }

    /// Stop recording (before timed proving). Only info and above still reach the sink, and only
    /// when it echoes them.
    pub fn quiet() {
        log::set_max_level(if echo() {
            log::LevelFilter::Info
        } else {
            log::LevelFilter::Off
        });
    }

    /// The lines recorded since the last call.
    pub fn take() -> Vec<String> {
        std::mem::take(&mut *LINES.lock().unwrap())
    }

    /// The last "Degree before blinding & padding" Plonky2 reported in `lines`. Without
    /// zero-knowledge blinding (the configurations here), this is the number of rows before
    /// padding to a power of two.
    pub fn rows_before_padding(lines: &[String]) -> Option<usize> {
        lines
            .iter()
            .rev()
            .find_map(|l| l.strip_prefix("Degree before blinding & padding: "))
            .and_then(|v| v.trim().parse().ok())
    }

    /// Instance counts per gate type from `print_gate_counts`.
    pub fn gate_counts(lines: &[String]) -> Vec<(String, usize)> {
        lines
            .iter()
            .filter_map(|l| {
                let (n, id) = l.strip_prefix("- ")?.split_once(" instances of ")?;
                Some((id.to_string(), n.parse().ok()?))
            })
            .collect()
    }

    /// The gate-count context tree from `print_gate_counts` (lines "| ... N gates to name").
    pub fn context_tree(lines: &[String]) -> Vec<String> {
        lines
            .iter()
            .filter(|l| l.trim_start_matches("| ").contains(" gates to "))
            .cloned()
            .collect()
    }
}

/// Median, 95th percentile (nearest rank), maximum, mean and sum of a list of times.
pub fn summary(xs: &[f64]) -> serde_json::Value {
    if xs.is_empty() {
        return serde_json::json!({"count": 0});
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    let median = if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.
    };
    let rank = |q: f64| v[((q * n as f64).ceil() as usize).clamp(1, n) - 1];
    let total: f64 = v.iter().sum();
    serde_json::json!({
        "count": n, "median": median, "p95": rank(0.95), "p99": rank(0.99), "min": v[0],
        "max": v[n - 1], "mean": total / n as f64, "total": total,
    })
}

pub fn statement_inputs(initial: &Digest, digest: &Digest, count: u64) -> Vec<F> {
    let mut v: Vec<F> = words(initial)
        .iter()
        .map(|&w| F::from_canonical_u32(w))
        .collect();
    v.extend(words(digest).iter().map(|&w| F::from_canonical_u32(w)));
    v.push(F::from_canonical_u64(count));
    v
}

/// The verifier's statement: the proof verifies under the verifier data, the verifier data in
/// its public inputs is that same verifier data (cyclic recursion), and the application public
/// inputs are (initial digest, claimed digest, claimed hash count).
pub fn verify_statement(
    vd: &VerifierCircuitData<F, C, D>,
    proof: Proof,
    initial: &Digest,
    digest: &Digest,
    count: u64,
) -> Result<()> {
    ensure!(proof.public_inputs.len() == vd.common.num_public_inputs);
    ensure!(
        proof.public_inputs[..PI_APP] == statement_inputs(initial, digest, count)[..],
        "public inputs do not match the claimed statement"
    );
    check_cyclic_proof_verifier_data(&proof, &vd.verifier_only, &vd.common)?;
    vd.verify(proof)
}

/// Decode a proof that must consume the whole byte string.
pub fn decode_proof(bytes: &[u8], common: &CommonCircuitData<F, D>) -> Result<Proof> {
    let mut buffer = Buffer::new(bytes);
    let proof = buffer
        .read_proof_with_public_inputs::<F, C, D>(common)
        .map_err(|e| anyhow!("malformed proof: {e:?}"))?;
    ensure!(buffer.unread_bytes().is_empty(), "trailing bytes after proof");
    Ok(proof)
}

/// Decode a compressed proof that must consume the whole byte string.
pub fn decode_compressed(
    bytes: &[u8],
    common: &CommonCircuitData<F, D>,
) -> Result<CompressedProofWithPublicInputs<F, C, D>> {
    let mut buffer = Buffer::new(bytes);
    let proof = buffer
        .read_compressed_proof_with_public_inputs::<F, C, D>(common)
        .map_err(|e| anyhow!("malformed compressed proof: {e:?}"))?;
    ensure!(buffer.unread_bytes().is_empty(), "trailing bytes after proof");
    Ok(proof)
}

/// The cyclic verifier-data check on raw public inputs (what `check_cyclic_proof_verifier_data`
/// does for an uncompressed proof): the last 4 + 4 * cap entries must be this circuit's own
/// circuit digest and constants/sigmas cap.
pub fn check_vk_inputs(pis: &[F], vd: &VerifierCircuitData<F, C, D>) -> Result<()> {
    let mut expected: Vec<F> = vd.verifier_only.circuit_digest.elements.to_vec();
    for h in &vd.verifier_only.constants_sigmas_cap.0 {
        expected.extend(h.elements);
    }
    ensure!(pis.len() == PI_APP + expected.len(), "unexpected public input length");
    ensure!(pis[PI_APP..] == expected[..], "verifier data in public inputs differs");
    Ok(())
}

/// Statement check for a compressed proof.
pub fn verify_compressed_statement(
    vd: &VerifierCircuitData<F, C, D>,
    proof: CompressedProofWithPublicInputs<F, C, D>,
    initial: &Digest,
    digest: &Digest,
    count: u64,
) -> Result<()> {
    ensure!(proof.public_inputs.len() == vd.common.num_public_inputs);
    ensure!(
        proof.public_inputs[..PI_APP] == statement_inputs(initial, digest, count)[..],
        "public inputs do not match the claimed statement"
    );
    check_vk_inputs(&proof.public_inputs, vd)?;
    vd.verify_compressed(proof)
}

pub fn digest_of_inputs(pis: &[F]) -> Digest {
    let w: [u32; 8] =
        core::array::from_fn(|i| pis[PI_CURRENT + i].to_canonical_u64() as u32);
    digest_from_words(&w)
}

/// The digest at `PI_INITIAL..PI_INITIAL + 8`: the chain's initial digest in a cyclic proof, the
/// chunk's starting digest in a direct proof.
pub fn initial_of_inputs(pis: &[F]) -> Digest {
    let w: [u32; 8] =
        core::array::from_fn(|i| pis[PI_INITIAL + i].to_canonical_u64() as u32);
    digest_from_words(&w)
}

pub use gate_serializer::Sha256GateSerializer;

/// Gate serializer for the default Plonky2 gates plus the plonky2-crypto u32 gates. (A separate
/// module because `impl_gate_serializer!` refers to the generic parameters as `F` and `D`.)
mod gate_serializer {
    use plonky2::field::extension::Extendable;
    use plonky2::gates::arithmetic_base::ArithmeticGate;
    use plonky2::gates::arithmetic_extension::ArithmeticExtensionGate;
    use plonky2::gates::base_sum::BaseSumGate;
    use plonky2::gates::constant::ConstantGate;
    use plonky2::gates::coset_interpolation::CosetInterpolationGate;
    use plonky2::gates::exponentiation::ExponentiationGate;
    use plonky2::gates::lookup::LookupGate;
    use plonky2::gates::lookup_table::LookupTableGate;
    use plonky2::gates::multiplication_extension::MulExtensionGate;
    use plonky2::gates::noop::NoopGate;
    use plonky2::gates::poseidon::PoseidonGate;
    use plonky2::gates::poseidon_mds::PoseidonMdsGate;
    use plonky2::gates::public_input::PublicInputGate;
    use plonky2::gates::random_access::RandomAccessGate;
    use plonky2::gates::reducing::ReducingGate;
    use plonky2::gates::reducing_extension::ReducingExtensionGate;
    use plonky2::hash::hash_types::RichField;
    use plonky2::util::serialization::GateSerializer;
    use plonky2::{get_gate_tag_impl, impl_gate_serializer, read_gate_impl};
    use plonky2_crypto::u32::gates::add_many_u32::U32AddManyGate;
    use plonky2_crypto::u32::gates::arithmetic_u32::U32ArithmeticGate;
    use plonky2_crypto::u32::gates::comparison::ComparisonGate;
    use plonky2_crypto::u32::gates::interleave_u32::U32InterleaveGate;
    use plonky2_crypto::u32::gates::range_check_u32::U32RangeCheckGate;
    use plonky2_crypto::u32::gates::subtraction_u32::U32SubtractionGate;
    use plonky2_crypto::u32::gates::uninterleave_to_b32::UninterleaveToB32Gate;
    use plonky2_crypto::u32::gates::uninterleave_to_u32::UninterleaveToU32Gate;

    #[derive(Debug, Default)]
    pub struct Sha256GateSerializer;

    impl<F: RichField + Extendable<D>, const D: usize> GateSerializer<F, D> for Sha256GateSerializer {
        impl_gate_serializer! {
            Sha256GateSerializer,
            ArithmeticGate,
            ArithmeticExtensionGate<D>,
            BaseSumGate<2>,
            ConstantGate,
            CosetInterpolationGate<F, D>,
            ExponentiationGate<F, D>,
            LookupGate,
            LookupTableGate,
            MulExtensionGate<D>,
            NoopGate,
            PoseidonMdsGate<F, D>,
            PoseidonGate<F, D>,
            PublicInputGate,
            RandomAccessGate<F, D>,
            ReducingExtensionGate<D>,
            ReducingGate<D>,
            U32AddManyGate<F, D>,
            U32ArithmeticGate<F, D>,
            U32SubtractionGate<F, D>,
            U32RangeCheckGate<F, D>,
            ComparisonGate<F, D>,
            U32InterleaveGate,
            UninterleaveToU32Gate,
            UninterleaveToB32Gate
        }
    }
}

pub fn vk_to_bytes(vd: &VerifierCircuitData<F, C, D>) -> Result<Vec<u8>> {
    vd.to_bytes(&Sha256GateSerializer)
        .map_err(|e| anyhow!("serializing verifier data: {e:?}"))
}

pub fn vk_from_bytes(bytes: Vec<u8>) -> Result<VerifierCircuitData<F, C, D>> {
    VerifierCircuitData::from_bytes(bytes, &Sha256GateSerializer)
        .map_err(|e| anyhow!("reading verifier data: {e:?}"))
}

/// Peak resident set size of this process so far, in bytes (macOS reports bytes).
#[allow(unsafe_code)]
pub fn peak_rss_bytes() -> u64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    if rc != 0 {
        return 0;
    }
    let v = usage.ru_maxrss as u64;
    if cfg!(target_os = "macos") {
        v
    } else {
        v * 1024
    }
}

fn sysctl(args: &[&str]) -> String {
    std::process::Command::new("sysctl")
        .args(args)
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

/// `vm.loadavg` and `vm.swapusage`, recorded around every timed run.
pub fn machine_load() -> serde_json::Value {
    serde_json::json!({
        "loadavg": sysctl(&["-n", "vm.loadavg"]),
        "swapusage": sysctl(&["vm.swapusage"]),
        "time": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
    })
}

/// Hash counts after each publication: batches of `batch`, the last one possibly shorter.
pub fn publications(n: usize, batch: usize) -> Vec<usize> {
    let mut v: Vec<usize> = (1..=n / batch).map(|i| i * batch).collect();
    if n % batch != 0 {
        v.push(n);
    }
    v
}

/// Split a publication of `len` hashes into steps of at most `k` hashes, as evenly as possible.
pub fn split(len: usize, k: usize) -> Vec<usize> {
    let steps = len.div_ceil(k);
    (0..steps)
        .map(|i| len / steps + usize::from(i < len % steps))
        .collect()
}

