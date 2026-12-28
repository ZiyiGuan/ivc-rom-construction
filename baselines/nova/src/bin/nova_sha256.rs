//! Timed Nova IVC over iterated SHA-256, starting from 32 zero bytes.
//! All folds have one shape. A constrained counter selects the exact last digest.
//!
//! With no new environment variable set, the binary repeats the archived run. Options:
//! * `IVC17_COMPRESS_EVERY=m` also produces the compressed proof after every m-th update and
//!   after the last one, while folding continues. Each proof is encoded, decoded, verified
//!   against the expected state, and checked against a wrong fold count and a wrong seed.
//!   `IVC17_COMPRESS_DIR=dir` saves the bytes as `dir/<hashes>.bin`.
//! * `IVC17_VERIFY_DIR=dir` verifies such saved proofs in a new process (Pasta only).
//! * `IVC17_NOVA_BACKEND=bn254-hyperkzg` or `bn254-mercury` (feature `kzg`) folds over BN254
//!   and Grumpkin and compresses with HyperKZG or Mercury on BN254 and IPA on Grumpkin. The SRS
//!   uses a tau sampled in this process. That is insecure; it only stands in, at equal cost, for
//!   a powers-of-tau ceremony file.
//!
//! Measurement modes (see `measure` below) keep this circuit and fold size and leave the
//! archived path above untouched. They refuse its options and verify in a separate process:
//! * `IVC17_NOVA_MODE=fold-only|compress-once|compress-each|compress-every|uncompressed-each`
//!   with `IVC17_NOVA_OUT=dir`. `fold-only` makes no compression keys and writes the final
//!   folded instance and witness, `dir/final.bin`. The compressed modes generate the keys
//!   before folding and write `dir/proofs/<hashes>.bin` after every m-th update and the last:
//!   m is the number of updates for `compress-once`, 1 for `compress-each` and
//!   `IVC17_NOVA_EVERY=m` for `compress-every`. `uncompressed-each` writes
//!   `dir/updates/<hashes>.bin` after every update. Each run writes `dir/claims.json` (counts and
//!   digests) and, for BN254, the verifier material that depends on its SRS: `pp.bin` for
//!   uncompressed proofs or `vk.bin` for compressed ones. `IVC17_NOVA_HWM_RESET=1` resets the
//!   Linux high-water mark before folding. `IVC17_NOVA_KEYGEN_PROBE=1` times compression key
//!   generation after an uncompressed run's measured section.
//! * `IVC17_NOVA_VERIFY=dir` verifies every proof in `dir/claims.json` against its claimed
//!   digest and fold count, the final one first and `IVC17_NOVA_VERIFY_REPEATS` times (default
//!   3). `IVC17_NOVA_DELETE_VERIFIED=1` deletes each verified file of `uncompressed-each`.
#![forbid(unsafe_code)]
use ff::{Field, PrimeField, PrimeFieldBits};
#[cfg(feature = "kzg")]
use nova_snark::provider::{hyperkzg, mercury, Bn256EngineKZG, GrumpkinEngine};
use nova_snark::{
    frontend::{
        num::{AllocatedNum, Num},
        sha256, AllocatedBit, Boolean, ConstraintSystem, SynthesisError,
    },
    gadgets::utils::{alloc_constant, alloc_num_equals, conditionally_select_vec},
    nova::{CompressedSNARK, ProverKey, PublicParams, RecursiveSNARK, VerifierKey},
    provider::{ipa_pc::EvaluationEngine, PallasEngine, VestaEngine},
    spartan::snark::RelaxedR1CSSNARK,
    traits::{circuit::StepCircuit, snark::RelaxedR1CSSNARKTrait, Engine},
};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::Instant;

type State = [u8; 32];
type Spartan<E> = RelaxedR1CSSNARK<E, EvaluationEngine<E>>;
#[cfg(feature = "kzg")]
type SpartanKZG<E> = RelaxedR1CSSNARK<E, hyperkzg::EvaluationEngine<E>>;
#[cfg(feature = "kzg")]
type SpartanMercury<E> = RelaxedR1CSSNARK<E, mercury::EvaluationEngine<E>>;
type Compressed<E1, E2, S1, S2> = CompressedSNARK<E1, E2, Chain, S1, S2>;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}
fn hex(x: &[u8]) -> String {
    x.iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Clone, Debug)]
struct Chain {
    n: usize,
    batch: usize,
}
impl Chain {
    fn folds(&self) -> usize {
        self.n.div_ceil(self.batch)
    }
    fn tail(&self) -> usize {
        self.n % self.batch
    }
    fn state<F: PrimeField>(&self, x: &State, fold: usize) -> Vec<F> {
        let mut z: Vec<_> = x.iter().map(|&b| F::from(u64::from(b))).collect();
        if self.tail() != 0 {
            z.push(F::from(fold as u64))
        }
        z
    }
}

// The Nova gadget consumes and returns each byte most significant bit first.
fn pack<F: PrimeField, CS: ConstraintSystem<F>>(bits: &[Boolean]) -> Num<F> {
    assert_eq!(bits.len(), 8);
    bits.iter()
        .rev()
        .enumerate()
        .fold(Num::zero(), |s, (j, b)| {
            s.add_bool_with_coeff(CS::one(), b, F::from(1u64 << j))
        })
}
fn bind<F: PrimeField, CS: ConstraintSystem<F>>(cs: &mut CS, v: &AllocatedNum<F>, s: &Num<F>) {
    cs.enforce(
        || "bind byte",
        |lc| lc + v.get_variable(),
        |lc| lc + CS::one(),
        |_| s.lc(F::ONE),
    );
}
fn bytes<F: PrimeField, CS: ConstraintSystem<F>>(
    mut cs: CS,
    bits: &[Boolean],
) -> Result<Vec<AllocatedNum<F>>, SynthesisError> {
    assert_eq!(bits.len(), 256);
    bits.chunks_exact(8)
        .enumerate()
        .map(|(i, v)| {
            let mut ns = cs.namespace(|| format!("byte {i}"));
            let s = pack::<F, CS>(v);
            let val = AllocatedNum::alloc(ns.namespace(|| "value"), || {
                s.get_value().ok_or(SynthesisError::AssignmentMissing)
            })?;
            bind(&mut ns, &val, &s);
            Ok(val)
        })
        .collect()
}
impl<F: PrimeFieldBits> StepCircuit<F> for Chain {
    fn arity(&self) -> usize {
        32 + usize::from(self.tail() != 0)
    }
    fn synthesize<CS: ConstraintSystem<F>>(
        &self,
        cs: &mut CS,
        z: &[AllocatedNum<F>],
    ) -> Result<Vec<AllocatedNum<F>>, SynthesisError> {
        assert_eq!(z.len(), StepCircuit::<F>::arity(self));
        let mut bits = Vec::with_capacity(256);
        for (i, v) in z[..32].iter().enumerate() {
            let mut ns = cs.namespace(|| format!("input {i}"));
            let value = v.get_value().map(|x| x.to_le_bits());
            for k in (0..8).rev() {
                bits.push(Boolean::from(AllocatedBit::alloc(
                    ns.namespace(|| format!("bit {k}")),
                    value.as_ref().map(|x| x[k]),
                )?));
            }
            bind(&mut ns, v, &pack::<F, CS>(&bits[8 * i..]));
        }
        let mut shortened = None;
        for j in 1..=self.batch {
            bits = sha256(cs.namespace(|| format!("SHA256 {j}")), &bits)?;
            if j == self.tail() {
                shortened = Some(bytes(cs.namespace(|| "partial batch"), &bits)?);
            }
        }
        let complete = bytes(cs.namespace(|| "full batch"), &bits)?;
        if let Some(short) = shortened {
            // The counter is fixed to zero at the original public input.
            let next = z[32].add(
                cs.namespace(|| "increment"),
                &AllocatedNum::one::<CS>(),
            )?;
            let last =
                alloc_constant(cs.namespace(|| "fold count"), &F::from(self.folds() as u64))?;
            let is_last = alloc_num_equals(cs.namespace(|| "final update"), &next, &last)?;
            let mut out = conditionally_select_vec(
                cs.namespace(|| "active digest"),
                &short,
                &complete,
                &Boolean::from(is_last),
            )?;
            out.push(next);
            Ok(out)
        } else {
            Ok(complete)
        }
    }
}

/// Nova's compressed proof after `i` updates, produced while folding continues.
/// Times compression, encoding, decoding and verification of the encoded bytes.
#[allow(clippy::too_many_arguments)]
fn publish<E1, E2, S1, S2>(
    pp: &PublicParams<E1, E2, Chain>,
    pk: &ProverKey<E1, E2, Chain, S1, S2>,
    vk: &VerifierKey<E1, E2, Chain, S1, S2>,
    acc: &RecursiveSNARK<E1, E2, Chain>,
    (i, done, fold_ms): (usize, usize, f64),
    expected: &[E1::Scalar],
    seed: &[E1::Scalar],
    save: Option<&Path>,
) -> serde_json::Value
where
    E1: Engine<Base = <E2 as Engine>::Scalar>,
    E2: Engine<Base = <E1 as Engine>::Scalar>,
    S1: RelaxedR1CSSNARKTrait<E1>,
    S2: RelaxedR1CSSNARKTrait<E2>,
{
    let config = bincode::config::legacy();
    let t = Instant::now();
    let proof = Compressed::<E1, E2, S1, S2>::prove(pp, pk, acc).unwrap();
    let prove_ms = ms(t);
    let t = Instant::now();
    let raw = bincode::serde::encode_to_vec(&proof, config).unwrap();
    let encode_ms = ms(t);
    drop(proof);
    let t = Instant::now();
    let (p, len): (Compressed<E1, E2, S1, S2>, usize) =
        bincode::serde::decode_from_slice(&raw, config).unwrap();
    let decode_ms = ms(t);
    assert_eq!(len, raw.len());
    let t = Instant::now();
    assert_eq!(p.verify(vk, i, seed).unwrap(), expected);
    let verify_ms = ms(t);
    let mut bad = seed.to_vec();
    bad[0] += E1::Scalar::ONE;
    assert!(p.verify(vk, i + 1, seed).is_err());
    assert!(p.verify(vk, i, &bad).is_err());
    if let Some(dir) = save {
        use std::io::Write;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(dir.join(format!("{done}.bin")))
            .unwrap()
            .write_all(&raw)
            .unwrap();
    }
    eprintln!(
        "Compressed update {i} ({done} hashes): prove {:.3}s, {} bytes, verify {:.3}s",
        prove_ms / 1e3,
        raw.len(),
        verify_ms / 1e3
    );
    serde_json::json!({"update":i,"hashes":done,"fold_ms":fold_ms,"prove_ms":prove_ms,
        "encode_ms":encode_ms,"decode_ms":decode_ms,"verify_ms":verify_ms,"bytes":raw.len(),
        "sha256":hex(&Sha256::digest(&raw)),"negative_checks":2})
}

/// Checks every `<hashes>.bin` written by `IVC17_COMPRESS_DIR` in a new process.
fn verify_dir<E1, E2, S1, S2>(
    c: &Chain,
    pp: &PublicParams<E1, E2, Chain>,
    seed: &[E1::Scalar],
    dir: &Path,
) where
    E1: Engine<Base = <E2 as Engine>::Scalar>,
    E2: Engine<Base = <E1 as Engine>::Scalar>,
    S1: RelaxedR1CSSNARKTrait<E1>,
    S2: RelaxedR1CSSNARKTrait<E2>,
{
    let config = bincode::config::legacy();
    let (_, vk) = Compressed::<E1, E2, S1, S2>::setup(pp).unwrap();
    let files = std::fs::read_dir(dir).unwrap().count();
    let (mut cur, mut done, mut rows) = ([0u8; 32], 0, vec![]);
    for i in 1..=c.folds() {
        let end = (i * c.batch).min(c.n);
        for _ in done..end {
            cur = Sha256::digest(cur).into();
        }
        done = end;
        let path = dir.join(format!("{done}.bin"));
        if !path.exists() {
            continue;
        }
        let raw = std::fs::read(&path).unwrap();
        let t = Instant::now();
        let (p, len): (Compressed<E1, E2, S1, S2>, usize) =
            bincode::serde::decode_from_slice(&raw, config).unwrap();
        let decode_ms = ms(t);
        assert_eq!(len, raw.len());
        let t = Instant::now();
        assert_eq!(p.verify(&vk, i, seed).unwrap(), c.state::<E1::Scalar>(&cur, i));
        let verify_ms = ms(t);
        assert!(p.verify(&vk, i + 1, seed).is_err());
        eprintln!("Verified {} ({len} bytes) in {:.3}s", path.display(), verify_ms / 1e3);
        rows.push(serde_json::json!({"update":i,"hashes":done,"bytes":len,"digest":hex(&cur),
            "sha256":hex(&Sha256::digest(&raw)),"decode_ms":decode_ms,"verify_ms":verify_ms}));
    }
    assert!(!rows.is_empty() && rows.len() == files, "unexpected files in {}", dir.display());
    println!(
        "{}",
        serde_json::json!({"system":"nova_sha256_verify_dir","n":c.n,"batch":c.batch,
            "workers":rayon::current_num_threads(),"verified":rows})
    );
}

fn run<E1, E2, S1, S2>(n: usize, b: usize, backend: &str)
where
    E1: Engine<Base = <E2 as Engine>::Scalar>,
    E2: Engine<Base = <E1 as Engine>::Scalar>,
    S1: RelaxedR1CSSNARKTrait<E1>,
    S2: RelaxedR1CSSNARKTrait<E2>,
{
    let c = Chain { n, batch: b };
    let k = c.folds();
    let mut cur = [0u8; 32];
    let seed = c.state::<E1::Scalar>(&cur, 0);
    let t = Instant::now();
    let pp =
        PublicParams::<E1, E2, Chain>::setup(&c, &*S1::ck_floor(), &*S2::ck_floor()).unwrap();
    let setup_ms = ms(t);
    eprintln!(
        "SHA256 N={n}, B={b}, {k} updates, {:?} constraints, setup {:.2}s",
        pp.num_constraints(),
        setup_ms / 1e3
    );
    if let Some(path) = std::env::var_os("IVC17_VERIFY_SHA256") {
        assert_eq!(backend, "pasta-ipa", "the disk verifier needs a deterministic setup");
        let (_, vk) = Compressed::<E1, E2, S1, S2>::setup(&pp).unwrap();
        let raw = std::fs::read(path).unwrap();
        let (proof, len): (Compressed<E1, E2, S1, S2>, usize) =
            bincode::serde::decode_from_slice(&raw, bincode::config::legacy()).unwrap();
        assert_eq!(len, raw.len());
        for _ in 0..n {
            cur = Sha256::digest(cur).into();
        }
        let expected = c.state::<E1::Scalar>(&cur, k);
        let t = Instant::now();
        assert_eq!(proof.verify(&vk, k, &seed).unwrap(), expected);
        println!(
            "Verified {} bytes in {:.3} ms, digest {}",
            len,
            ms(t),
            hex(&cur)
        );
        return;
    }
    if let Some(dir) = std::env::var_os("IVC17_VERIFY_DIR") {
        assert_eq!(backend, "pasta-ipa", "the disk verifier needs a deterministic setup");
        return verify_dir::<E1, E2, S1, S2>(&c, &pp, &seed, Path::new(&dir));
    }
    // Optional compressed proof after every m-th update and the last; keys are made before folding.
    let per_update = std::env::var("IVC17_COMPRESS_EVERY").ok().map(|m| {
        let m: usize = m.parse().unwrap();
        assert!(m > 0);
        let t = Instant::now();
        let (pk, vk) = Compressed::<E1, E2, S1, S2>::setup(&pp).unwrap();
        let key_ms = ms(t);
        eprintln!("Compression every {m} updates, key setup {:.3}s", key_ms / 1e3);
        (m, pk, vk, key_ms)
    });
    let save = std::env::var_os("IVC17_COMPRESS_DIR").map(std::path::PathBuf::from);
    if let Some(dir) = &save {
        assert!(per_update.is_some(), "IVC17_COMPRESS_DIR needs IVC17_COMPRESS_EVERY");
        std::fs::create_dir_all(dir).unwrap();
    }
    let mut published = vec![];
    let t = Instant::now();
    let mut acc = RecursiveSNARK::<E1, E2, Chain>::new(&pp, &c, &seed).unwrap();
    let init_ms = ms(t);
    let mut steps = Vec::with_capacity(k);
    let mut trajectory = Sha256::new();
    let mut done = 0;
    let mut checked = vec![];
    let mut split = vec![];
    for i in 1..=k {
        let t = Instant::now();
        acc.prove_step(&pp, &c).unwrap();
        steps.push(ms(t) + if i == 1 { init_ms } else { 0. });
        let end = (i * b).min(n);
        for _ in done..end {
            cur = Sha256::digest(cur).into();
            trajectory.update(cur);
        }
        done = end;
        let expected = c.state::<E1::Scalar>(&cur, i);
        assert_eq!(acc.outputs(), expected);
        let measure = i == 1 || i == k || i + 1 == k || done == 10000 || done == 1000;
        if measure || done / 1000 != (i - 1) * b / 1000 {
            let elapsed = steps.iter().sum::<f64>();
            eprintln!("SHA256 {done} of {n}, {:.3}s {}", elapsed / 1e3, hex(&cur));
            if measure {
                let t = Instant::now();
                assert_eq!(acc.verify(&pp, i, &seed).unwrap(), expected);
                let check_ms = ms(t);
                checked.push(done);
                split.push(serde_json::json!({"hashes":done,"folds":i,"prove_ms":elapsed,"verify_ms":check_ms,"digest":hex(&cur)}));
            }
        }
        if let Some((m, pk, vk, _)) = &per_update {
            if i % m == 0 || i == k {
                let mut row = publish::<E1, E2, S1, S2>(
                    &pp,
                    pk,
                    vk,
                    &acc,
                    (i, done, steps[i - 1]),
                    &expected,
                    &seed,
                    save.as_deref(),
                );
                row["digest"] = hex(&cur).into();
                published.push(row);
            }
        }
    }
    assert_eq!(done, n);
    let mut bad = seed.clone();
    bad[0] += E1::Scalar::ONE;
    assert!(acc.verify(&pp, k, &bad).is_err());
    assert!(acc.verify(&pp, k + 1, &seed).is_err());
    let t = Instant::now();
    let encoded = bincode::serde::encode_to_vec(&acc, bincode::config::legacy()).unwrap();
    let encode_ms = ms(t);
    let mut result = serde_json::json!({
        "system":"nova_sha256","n":n,"batch":b,"updates":k,"hash_slots":k*b,
        "last_active":n-(k-1)*b,"workers":rayon::current_num_threads(),"seed":hex(&[0;32]),
        "digest":hex(&cur),"chain_hash":hex(&trajectory.finalize()),"constraints":pp.num_constraints(),
        "variables":pp.num_variables(),"setup_ms":setup_ms,"init_ms":init_ms,
        "prove_ms":steps.iter().sum::<f64>(),"steps_ms":steps,"peak_ms":steps.iter().copied().fold(0.,f64::max),
        "recursive_bytes":encoded.len(),"encode_ms":encode_ms,"verified":checked,"splits":split,"negative_checks":2,
    });
    drop(encoded);
    if backend != "pasta-ipa" {
        result["backend"] = backend.into();
    }
    if let Some((m, pk, vk, key_ms)) = per_update {
        drop((pk, vk));
        result["per_update_compression"] = serde_json::json!({
            "backend":backend,"every":m,"key_ms":key_ms,"updates":published});
    }
    if let Some(path) = std::env::var_os("IVC17_COMPRESS_SHA256") {
        use std::io::Write;
        let t = Instant::now();
        let (pk, vk) = Compressed::<E1, E2, S1, S2>::setup(&pp).unwrap();
        let key_ms = ms(t);
        eprintln!("Spartan compression setup {:.3}s", key_ms / 1000.);
        let t = Instant::now();
        let proof = Compressed::<E1, E2, S1, S2>::prove(&pp, &pk, &acc).unwrap();
        let compress_ms = ms(t);
        eprintln!("Final compression {:.3}s", compress_ms / 1000.);
        drop((acc, pk, pp));
        let config = bincode::config::legacy();
        let t = Instant::now();
        let raw = bincode::serde::encode_to_vec(&proof, config).unwrap();
        let encode_ms = ms(t);
        drop(proof);
        let expected = c.state::<E1::Scalar>(&cur, k);
        let mut checks = Vec::new();
        let mut parses = Vec::new();
        for i in 0..3 {
            let t = Instant::now();
            let (p, len): (Compressed<E1, E2, S1, S2>, usize) =
                bincode::serde::decode_from_slice(&raw, config).unwrap();
            assert_eq!(len, raw.len());
            parses.push(ms(t));
            let t = Instant::now();
            assert_eq!(p.verify(&vk, k, &seed).unwrap(), expected);
            checks.push(ms(t));
            eprintln!("Verified {} public bytes in {:.3}ms", len, checks[i]);
            if i == 2 {
                assert!(p.verify(&vk, k + 1, &seed).is_err());
                assert!(p.verify(&vk, k, &bad).is_err());
            }
        }
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .unwrap()
            .write_all(&raw)
            .unwrap();
        result["compression"] = serde_json::json!({
            "key_ms":key_ms,"prove_ms":compress_ms,"encode_ms":encode_ms,"verify_ms":checks,
            "decode_ms":parses,"bytes":raw.len(),"sha256":hex(&Sha256::digest(&raw)),"negative_checks":2
        });
    }
    println!("{result}");
}

// ---------------------------------------------------------------------------------------------
// Measurement modes (IVC17_NOVA_MODE) and their verifier (IVC17_NOVA_VERIFY). They use the
// circuit and folds above. `run` is the archived path and runs when neither variable is set.
// ---------------------------------------------------------------------------------------------

/// Version of the JSON that the modes print and of the `claims.json` they write.
const MODES_SCHEMA: &str = "nova_sha256_modes/1";
/// Options of the archived path. The modes and their verifier refuse them.
const ARCHIVED_VARS: [&str; 5] = [
    "IVC17_COMPRESS_EVERY",
    "IVC17_COMPRESS_DIR",
    "IVC17_COMPRESS_SHA256",
    "IVC17_VERIFY_DIR",
    "IVC17_VERIFY_SHA256",
];
/// Options of the prover in the measurement modes.
const MODE_VARS: [&str; 4] = [
    "IVC17_NOVA_OUT",
    "IVC17_NOVA_EVERY",
    "IVC17_NOVA_HWM_RESET",
    "IVC17_NOVA_KEYGEN_PROBE",
];
/// Options of the verifier of the measurement modes.
const VERIFIER_VARS: [&str; 2] = ["IVC17_NOVA_VERIFY_REPEATS", "IVC17_NOVA_DELETE_VERIFIED"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// No compression. The final folded instance and witness are written once.
    FoldOnly,
    /// One compressed proof, after the last update.
    CompressOnce,
    /// A compressed proof after every update, the cadence of the archived BN254 runs.
    CompressEach,
    /// A compressed proof after every m-th update and after the last (`IVC17_NOVA_EVERY=m`).
    CompressEvery,
    /// The uncompressed proof after every update.
    UncompressedEach,
}

impl Mode {
    const NAMES: [(Mode, &'static str); 5] = [
        (Mode::FoldOnly, "fold-only"),
        (Mode::CompressOnce, "compress-once"),
        (Mode::CompressEach, "compress-each"),
        (Mode::CompressEvery, "compress-every"),
        (Mode::UncompressedEach, "uncompressed-each"),
    ];
    fn parse(s: &str) -> Mode {
        let found = Self::NAMES.iter().find(|(_, name)| *name == s);
        found.map(|(m, _)| *m).unwrap_or_else(|| {
            panic!("unknown mode {s}; use one of {:?}", Self::NAMES.map(|(_, name)| name))
        })
    }
    fn name(self) -> &'static str {
        Self::NAMES.iter().find(|(m, _)| *m == self).unwrap().1
    }
    fn compressed(self) -> bool {
        matches!(self, Mode::CompressOnce | Mode::CompressEach | Mode::CompressEvery)
    }
    /// The updates, out of `k`, after which this mode releases a proof.
    fn releases(self, k: usize, every: Option<usize>) -> Vec<usize> {
        match (self, every) {
            (Mode::FoldOnly, None) => vec![k],
            (Mode::UncompressedEach, None) => (1..=k).collect(),
            (_, Some(m)) if self.compressed() && m > 0 => {
                (1..=k).filter(|i| i % m == 0 || *i == k).collect()
            }
            _ => panic!("mode {} does not take compression cadence {every:?}", self.name()),
        }
    }
    /// What a run releases, spelled out so that a table cannot mislabel it.
    fn describe(self, k: usize, every: Option<usize>) -> String {
        let r = self.releases(k, every).len();
        match self {
            Mode::FoldOnly => format!(
                "no short proofs: one uncompressed proof (folded instance and witness) after the \
                 last of {k} updates"
            ),
            Mode::UncompressedEach => {
                format!("no short proofs: an uncompressed proof after each of the {k} updates")
            }
            Mode::CompressOnce => {
                format!("one short (compressed) proof, after the last of {k} updates")
            }
            Mode::CompressEach => {
                format!("{r} short (compressed) proofs, one after each of the {k} updates")
            }
            Mode::CompressEvery => format!(
                "{r} short (compressed) proofs over {k} updates, one every {} updates and one \
                 after the last",
                every.unwrap()
            ),
        }
    }
    /// The file that holds the proof released after `hashes` hashes.
    fn file(self, hashes: usize) -> String {
        match self {
            Mode::FoldOnly => "final.bin".into(),
            Mode::UncompressedEach => format!("updates/{hashes}.bin"),
            _ => format!("proofs/{hashes}.bin"),
        }
    }
}

fn env_flag(key: &str) -> bool {
    match std::env::var(key).as_deref() {
        Err(_) | Ok("0") => false,
        Ok("1") => true,
        Ok(v) => panic!("{key} must be 0 or 1, not {v}"),
    }
}
fn env_usize(key: &str) -> Option<usize> {
    let v = std::env::var(key).ok()?;
    Some(v.parse().unwrap_or_else(|_| panic!("{key} must be a number, not {v}")))
}
fn refuse(vars: &[&str], why: &str) {
    for v in vars {
        assert!(std::env::var_os(v).is_none(), "{v} is set, but {why}");
    }
}

fn unhex(s: &str) -> Option<State> {
    let mut d = [0u8; 32];
    for (i, slot) in d.iter_mut().enumerate() {
        *slot = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    (hex(&d) == s).then_some(d)
}

/// The digest in an IVC state after `i` folds, if the state has that form (with its counter).
fn state_digest<F: PrimeField>(c: &Chain, z: &[F], i: usize) -> Option<State> {
    let mut d = [0u8; 32];
    for (slot, x) in d.iter_mut().zip(z.get(..32)?) {
        *slot = (0..=255u8).find(|&v| F::from(u64::from(v)) == *x)?;
    }
    (c.state::<F>(&d, i) == z).then_some(d)
}

/// Count, sum, mean, min, median, nearest-rank p95 and p99, and max; null if empty.
fn summary(xs: &[f64]) -> serde_json::Value {
    if xs.is_empty() {
        return serde_json::Value::Null;
    }
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    let rank = |p: f64| v[((p * n as f64).ceil() as usize).clamp(1, n) - 1];
    let sum: f64 = v.iter().sum();
    serde_json::json!({"count":n,"sum":sum,"mean":sum/n as f64,"min":v[0],
        "median":(v[(n-1)/2]+v[n/2])/2.,"p95":rank(0.95),"p99":rank(0.99),"max":v[n-1]})
}

/// Resident bytes of this process, current and high-water mark, where available.
#[derive(Clone, Copy, Debug, Default)]
struct Mem {
    rss: Option<u64>,
    hwm: Option<u64>,
}

/// Where memory readings come from. Chosen at run time so that every path compiles everywhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MemSource {
    /// Linux: VmRSS and VmHWM.
    Proc,
    /// macOS fallback: current RSS from ps. The wrapper records the peak from wait4's rusage.
    Ps,
    Unavailable,
}

/// The value in kB of `key`, such as VmRSS or VmHWM, in the text of /proc/<pid>/status.
fn status_kib(status: &str, key: &str) -> Option<u64> {
    status.lines().find_map(|line| {
        let value = line.strip_prefix(key)?.strip_prefix(':')?.trim();
        value.strip_suffix("kB")?.trim().parse().ok()
    })
}

fn ps_rss() -> Option<u64> {
    let pid = std::process::id().to_string();
    let out = std::process::Command::new("ps").args(["-o", "rss=", "-p", &pid]).output().ok()?;
    let kib: u64 = String::from_utf8(out.stdout).ok()?.trim().parse().ok()?;
    Some(kib * 1024)
}

impl MemSource {
    fn detect() -> Self {
        if Self::Proc.sample().rss.is_some() {
            Self::Proc
        } else if ps_rss().is_some() {
            Self::Ps
        } else {
            Self::Unavailable
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Proc => "/proc/self/status VmRSS and VmHWM",
            Self::Ps => "ps -o rss= (current RSS only, no in-process high-water mark)",
            Self::Unavailable => "unavailable",
        }
    }
    fn sample(self) -> Mem {
        match self {
            Self::Proc => match std::fs::read_to_string("/proc/self/status") {
                Ok(s) => Mem {
                    rss: status_kib(&s, "VmRSS").map(|kib| kib * 1024),
                    hwm: status_kib(&s, "VmHWM").map(|kib| kib * 1024),
                },
                Err(_) => Mem::default(),
            },
            Self::Ps => Mem { rss: ps_rss(), hwm: None },
            Self::Unavailable => Mem::default(),
        }
    }
}

/// Linux: sets VmHWM to the current RSS, so that later readings cover only what follows.
fn reset_hwm() -> Result<(), String> {
    std::fs::write("/proc/self/clear_refs", "5").map_err(|e| e.to_string())
}

/// Streams a value with bincode's legacy configuration into a new file. Returns bytes and ms.
macro_rules! write_encoded {
    ($path:expr, $value:expr) => {{
        let t = Instant::now();
        let file = std::fs::File::create_new($path).unwrap();
        let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
        let bytes =
            bincode::serde::encode_into_std_write($value, &mut w, bincode::config::legacy())
                .unwrap();
        w.into_inner().unwrap().sync_all().unwrap();
        (bytes, ms(t))
    }};
}

/// Reads a value written by `write_encoded!`, rejecting trailing bytes. Returns it and its size.
macro_rules! read_encoded {
    ($path:expr) => {{
        use std::io::Read;
        let path: PathBuf = $path;
        let file = std::fs::File::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let bytes = file.metadata().unwrap().len();
        let mut r = std::io::BufReader::with_capacity(1 << 20, file);
        let value = bincode::serde::decode_from_std_read(&mut r, bincode::config::legacy())
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(r.read(&mut [0u8; 1]).unwrap(), 0, "trailing bytes in {}", path.display());
        (value, bytes)
    }};
}

/// Selects the verifier, a measurement mode or the archived run.
fn dispatch<E1, E2, S1, S2>(n: usize, b: usize, backend: &str)
where
    E1: Engine<Base = <E2 as Engine>::Scalar>,
    E2: Engine<Base = <E1 as Engine>::Scalar>,
    S1: RelaxedR1CSSNARKTrait<E1>,
    S2: RelaxedR1CSSNARKTrait<E2>,
{
    if let Some(dir) = std::env::var_os("IVC17_NOVA_VERIFY") {
        refuse(&ARCHIVED_VARS, "IVC17_NOVA_VERIFY checks the measurement modes");
        refuse(&MODE_VARS, "IVC17_NOVA_VERIFY runs the verifier");
        refuse(&["IVC17_NOVA_MODE"], "IVC17_NOVA_VERIFY runs the verifier");
        return verify_claims::<E1, E2, S1, S2>(n, b, backend, Path::new(&dir));
    }
    if let Ok(mode) = std::env::var("IVC17_NOVA_MODE") {
        refuse(&ARCHIVED_VARS, "IVC17_NOVA_MODE replaces the archived options");
        refuse(&VERIFIER_VARS, "these are options of IVC17_NOVA_VERIFY");
        return measure::<E1, E2, S1, S2>(n, b, backend, Mode::parse(&mode));
    }
    refuse(&MODE_VARS, "it needs IVC17_NOVA_MODE");
    refuse(&VERIFIER_VARS, "it needs IVC17_NOVA_VERIFY");
    run::<E1, E2, S1, S2>(n, b, backend)
}

/// One measurement mode: setup, folds and the releases the mode asks for. Times each phase and
/// reads resident memory at the phase boundaries. Writes the proofs and `claims.json` under
/// IVC17_NOVA_OUT and prints one JSON record. Nothing is verified here: IVC17_NOVA_VERIFY does
/// that in a new process. The claimed digest is decoded from the IVC state after the last fold.
fn measure<E1, E2, S1, S2>(n: usize, b: usize, backend: &str, mode: Mode)
where
    E1: Engine<Base = <E2 as Engine>::Scalar>,
    E2: Engine<Base = <E1 as Engine>::Scalar>,
    S1: RelaxedR1CSSNARKTrait<E1>,
    S2: RelaxedR1CSSNARKTrait<E2>,
{
    use std::io::Write;
    let out = PathBuf::from(
        std::env::var_os("IVC17_NOVA_OUT").expect("IVC17_NOVA_MODE needs IVC17_NOVA_OUT=dir"),
    );
    let c = Chain { n, batch: b };
    let k = c.folds();
    let every = match mode {
        Mode::CompressOnce => Some(k),
        Mode::CompressEach => Some(1),
        Mode::CompressEvery => Some(
            env_usize("IVC17_NOVA_EVERY")
                .filter(|&m| m > 0)
                .expect("compress-every needs IVC17_NOVA_EVERY=m with m >= 1"),
        ),
        Mode::FoldOnly | Mode::UncompressedEach => None,
    };
    if mode != Mode::CompressEvery {
        refuse(&["IVC17_NOVA_EVERY"], "it applies to compress-every only");
    }
    let due = mode.releases(k, every);
    let hwm_reset = env_flag("IVC17_NOVA_HWM_RESET");
    let keygen_probe = env_flag("IVC17_NOVA_KEYGEN_PROBE");
    assert!(
        !(keygen_probe && mode.compressed()),
        "the compressed modes time key generation in their measured section"
    );
    // The BN254 SRS exists only in this process, so its verifier material is written for the
    // separate verifier. The Pasta verifier recomputes the deterministic parameters itself.
    let srs_here = backend != "pasta-ipa";
    std::fs::create_dir_all(&out).unwrap();
    if mode.compressed() {
        std::fs::create_dir(out.join("proofs")).unwrap();
    } else if mode == Mode::UncompressedEach {
        std::fs::create_dir(out.join("updates")).unwrap();
    }
    let config = bincode::config::legacy();
    let seed = c.state::<E1::Scalar>(&[0; 32], 0);
    let src = MemSource::detect();
    let at_start = src.sample();

    // The measured section: setup, compression keys, folds and releases.
    let t_prover = Instant::now();
    let t = Instant::now();
    let pp =
        PublicParams::<E1, E2, Chain>::setup(&c, &*S1::ck_floor(), &*S2::ck_floor()).unwrap();
    let setup_ms = ms(t);
    let after_setup = src.sample();
    eprintln!(
        "SHA256 N={n}, B={b}, {k} updates, {:?} constraints, mode {}, setup {:.2}s",
        pp.num_constraints(),
        mode.name(),
        setup_ms / 1e3
    );
    let (mut pk, mut keygen_ms, mut after_keygen) = (None, None, None);
    let (mut material, mut untimed_ms) = (serde_json::Value::Null, 0.);
    if every.is_some() {
        let t = Instant::now();
        let (p, vk) = Compressed::<E1, E2, S1, S2>::setup(&pp).unwrap();
        keygen_ms = Some(ms(t));
        after_keygen = Some(src.sample());
        eprintln!("Compression keys {:.3}s", ms(t) / 1e3);
        if srs_here {
            let (bytes, write_ms) = write_encoded!(out.join("vk.bin"), &vk);
            untimed_ms += write_ms;
            material = serde_json::json!({"file":"vk.bin","bytes":bytes,"write_s":write_ms/1e3});
        }
        drop(vk);
        pk = Some(p);
    }
    let reset = hwm_reset.then(reset_hwm);
    let (mut rss_per_fold, mut hwm_per_fold) = (vec![], vec![]);
    let (mut rows, mut claims) = (vec![], vec![]);
    let (mut after_fold, mut after_serialize) = (Mem::default(), Mem::default());
    let (mut digest, mut since_release) = ([0u8; 32], 0.);
    let mut steps = Vec::with_capacity(k);
    let t = Instant::now();
    let mut acc = RecursiveSNARK::<E1, E2, Chain>::new(&pp, &c, &seed).unwrap();
    let init_ms = ms(t);
    for i in 1..=k {
        let t = Instant::now();
        acc.prove_step(&pp, &c).unwrap();
        let fold_ms = ms(t) + if i == 1 { init_ms } else { 0. };
        steps.push(fold_ms);
        since_release += fold_ms;
        let done = (i * b).min(n);
        if src == MemSource::Proc {
            let m = src.sample();
            rss_per_fold.push(m.rss);
            hwm_per_fold.push(m.hwm);
        }
        if i == k {
            after_fold = src.sample();
        }
        if due.binary_search(&i).is_err() {
            if done / 1000 != (i - 1) * b / 1000 {
                let folded = steps.iter().sum::<f64>() / 1e3;
                eprintln!("SHA256 {done} of {n}, folds {folded:.3}s");
            }
            continue;
        }
        digest = state_digest::<E1::Scalar>(&c, acc.outputs(), i).expect("unexpected IVC state");
        let file = mode.file(done);
        let (raw, compress_ms, encode_ms) = match &pk {
            Some(pk) => {
                let t = Instant::now();
                let proof = Compressed::<E1, E2, S1, S2>::prove(&pp, pk, &acc).unwrap();
                let compress_ms = ms(t);
                let t = Instant::now();
                let raw = bincode::serde::encode_to_vec(&proof, config).unwrap();
                (raw, Some(compress_ms), ms(t))
            }
            None => {
                let t = Instant::now();
                let raw = bincode::serde::encode_to_vec(&acc, config).unwrap();
                (raw, None, ms(t))
            }
        };
        let t = Instant::now();
        let mut f = std::fs::File::create_new(out.join(&file)).unwrap();
        f.write_all(&raw).unwrap();
        let write_ms = ms(t);
        let t = Instant::now();
        f.sync_all().unwrap();
        let fsync_ms = ms(t);
        drop(f);
        let work = compress_ms.unwrap_or(0.) + encode_ms + write_ms;
        let interval_ms = since_release + work;
        since_release = 0.;
        if i == k {
            // The final proof's bytes are still held here.
            after_serialize = src.sample();
        }
        let kind = if mode.compressed() { "compressed" } else { "recursive" };
        // Hashing an uncompressed proof costs time; the verifier reports the digest of its bytes.
        let sha = mode.compressed().then(|| hex(&Sha256::digest(&raw)));
        eprintln!(
            "Released update {i} ({done} hashes): {kind} {} bytes, fold {:.3}s, compress {:.3}s, \
             encode {:.3}s, write {:.3}s",
            raw.len(),
            fold_ms / 1e3,
            compress_ms.unwrap_or(0.) / 1e3,
            encode_ms / 1e3,
            write_ms / 1e3
        );
        rows.push(serde_json::json!({"update":i,"hashes":done,"kind":kind,"file":file,
            "bytes":raw.len(),"sha256":sha,"fold_ms":fold_ms,"compress_ms":compress_ms,
            "encode_ms":encode_ms,"write_ms":write_ms,"fsync_ms":fsync_ms,
            "latency_ms":fold_ms+work,"interval_ms":interval_ms}));
        claims.push(serde_json::json!({"update":i,"hashes":done,"kind":kind,"file":file,
            "bytes":raw.len(),"digest":hex(&digest)}));
    }
    let prover_wall_ms = ms(t_prover) - untimed_ms;
    assert_eq!(acc.num_steps(), k);
    assert_eq!(claims.len(), due.len());
    // Not part of the prover: verifier material and the optional key generation probe.
    if !mode.compressed() && srs_here {
        let (bytes, write_ms) = write_encoded!(out.join("pp.bin"), &pp);
        material = serde_json::json!({"file":"pp.bin","bytes":bytes,"write_s":write_ms/1e3});
    }
    let after_material = src.sample();
    let probe_ms = keygen_probe.then(|| {
        let t = Instant::now();
        let keys = Compressed::<E1, E2, S1, S2>::setup(&pp).unwrap();
        let probe_ms = ms(t);
        drop(keys);
        probe_ms
    });
    let pp_digest = hex(pp.digest().to_repr().as_ref());
    let claims = serde_json::json!({"schema":MODES_SCHEMA,"system":"nova_sha256",
        "backend":backend,"mode":mode.name(),"n":n,"batch":b,"folds":k,"compress_every":every,
        "seed":hex(&[0; 32]),"pp_digest":pp_digest,"verifier_material":material["file"],
        "proofs":claims});
    std::fs::File::create_new(out.join("claims.json"))
        .unwrap()
        .write_all(&serde_json::to_vec_pretty(&claims).unwrap())
        .unwrap();

    let total = |key: &str| rows.iter().filter_map(|r| r[key].as_f64()).sum::<f64>();
    let series = |key: &str| rows.iter().filter_map(|r| r[key].as_f64()).collect::<Vec<_>>();
    let fold_ms: f64 = steps.iter().sum();
    let compress_ms = mode.compressed().then(|| total("compress_ms"));
    let (serialize_ms, write_ms) = (total("encode_ms"), total("write_ms"));
    let keys_ms = keygen_ms.unwrap_or(0.);
    let prover_ms =
        setup_ms + keys_ms + fold_ms + compress_ms.unwrap_or(0.) + serialize_ms + write_ms;
    // With IVC17_NOVA_HWM_RESET the marks after setup and keys predate the reset and the others
    // follow it. Either way the largest mark is the peak of the measured section.
    let marks = [after_setup.hwm, after_keygen.and_then(|m: Mem| m.hwm), after_fold.hwm];
    let peak = marks
        .into_iter()
        .chain(hwm_per_fold.iter().copied())
        .chain([after_serialize.hwm])
        .flatten()
        .max();
    let per_fold = |v: Vec<Option<u64>>| (!v.is_empty()).then_some(v);
    let short = if mode.compressed() { due.len() } else { 0 };
    let setup_policy = if srs_here {
        "benchmark only: the BN254 SRS uses a tau sampled in this process (nova-snark \
         test-utils), which is insecure; it stands in for a ceremony file at equal cost"
    } else {
        "transparent: deterministic Pasta generators"
    };
    let mut record = serde_json::json!({
        "system":"nova_sha256","schema":MODES_SCHEMA,"mode":mode.name(),"backend":backend,
        "setup_policy":setup_policy,"n":n,"batch":b,"updates":k,"folds":acc.num_steps(),
        "last_active":n-(k-1)*b,"workers":rayon::current_num_threads(),"compress_every":every,
        "releases":mode.describe(k, every),"short_proofs":short,
        "uncompressed_proofs":due.len()-short,"seed":hex(&[0; 32]),"digest":hex(&digest),
        "pp_digest":pp_digest,"constraints":pp.num_constraints(),"variables":pp.num_variables(),
        "in_process_checks":"none: this process verifies nothing; see IVC17_NOVA_VERIFY",
    });
    let times = serde_json::json!({
        "setup_s":setup_ms/1e3,"compression_keygen_s":keygen_ms.map(|x| x/1e3),
        "compression_keygen_probe_s":probe_ms.map(|x| x/1e3),"init_s":init_ms/1e3,
        "fold_s":fold_ms/1e3,"fold_ms":steps,"fold_ms_summary":summary(&steps),
        "compress_s":compress_ms.map(|x| x/1e3),
        "compress_ms_summary":summary(&series("compress_ms")),
        "serialize_s":serialize_ms/1e3,"write_s":write_ms/1e3,"fsync_s":total("fsync_ms")/1e3,
        "prover_s":prover_ms/1e3,"prover_excl_setup_s":(prover_ms-setup_ms-keys_ms)/1e3,
        "prover_wall_s":prover_wall_ms/1e3,
        "latency_ms_summary":summary(&series("latency_ms")),
        "interval_ms_summary":summary(&series("interval_ms")),
        "proof_bytes":rows.last().unwrap()["bytes"],
        "cumulative_bytes":rows.iter().filter_map(|r| r["bytes"].as_u64()).sum::<u64>(),
    });
    let memory = serde_json::json!({
        "rss_unit":"bytes","rss_source":src.label(),"rss_at_start":at_start.rss,
        "rss_after_setup":after_setup.rss,"hwm_after_setup":after_setup.hwm,
        "rss_after_keygen":after_keygen.and_then(|m: Mem| m.rss),
        "hwm_after_keygen":after_keygen.and_then(|m: Mem| m.hwm),
        "rss_after_fold":after_fold.rss,"hwm_after_fold":after_fold.hwm,
        "rss_after_serialize":after_serialize.rss,"hwm_after_serialize":after_serialize.hwm,
        "peak_rss":peak,"rss_after_material":after_material.rss,
        "hwm_after_material":after_material.hwm,
        "rss_per_fold":per_fold(rss_per_fold),"hwm_per_fold":per_fold(hwm_per_fold),
        "hwm_reset":reset.map(|r| serde_json::json!({"before":"the first fold",
            "ok":r.is_ok(),"error":r.err()})),
        "verifier_material":material,"releases_detail":rows,
    });
    merge(&mut record, [times, memory]);
    println!("{record}");
}

/// Adds the fields of JSON objects to another JSON object.
fn merge<const K: usize>(record: &mut serde_json::Value, parts: [serde_json::Value; K]) {
    let fields = record.as_object_mut().unwrap();
    for part in parts {
        let serde_json::Value::Object(part) = part else { unreachable!() };
        fields.extend(part);
    }
}

/// Checks each claimed proof, the final one first. `decode` must consume the bytes exactly and
/// `verify` must return the IVC state after the given number of folds from the given start.
/// Panics on any failure. Returns one row per proof, in update order, and the number of
/// negative checks.
#[allow(clippy::too_many_arguments)]
fn check_all<F: PrimeField, P>(
    c: &Chain,
    dir: &Path,
    claims: &[serde_json::Value],
    seed: &[F],
    repeats: usize,
    delete: bool,
    decode: impl Fn(&[u8]) -> Result<P, String>,
    verify: impl Fn(&P, usize, &[F]) -> Result<Vec<F>, String>,
) -> (Vec<serde_json::Value>, usize) {
    let k = c.folds();
    let mut bad_seed = seed.to_vec();
    bad_seed[0] += F::ONE;
    let mut order: Vec<_> = claims.iter().collect();
    order.rotate_right(1);
    let (mut rows, mut negatives) = (vec![], 0);
    for claim in order {
        let i = claim["update"].as_u64().unwrap() as usize;
        let path = dir.join(claim["file"].as_str().unwrap());
        let shown = path.display();
        let digest = claim["digest"].as_str().and_then(unhex);
        let digest = digest.unwrap_or_else(|| panic!("bad digest in claim {claim}"));
        let expected = c.state::<F>(&digest, i);
        let t = Instant::now();
        let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("{shown}: {e}"));
        let read_ms = ms(t);
        assert_eq!(claim["bytes"].as_u64(), Some(raw.len() as u64), "size of {shown}");
        let t = Instant::now();
        let p = decode(&raw).unwrap_or_else(|e| panic!("{shown} does not decode: {e}"));
        let decode_ms = ms(t);
        let mut verify_ms = vec![];
        let calls = if i == k { repeats } else { 1 };
        for _ in 0..calls {
            let t = Instant::now();
            let z = verify(&p, i, seed).unwrap_or_else(|e| panic!("{shown} rejected: {e}"));
            verify_ms.push(ms(t));
            assert!(z == expected, "{shown} proves another digest or fold count");
        }
        // Rejections of every proof for other fold counts and another start. The final proof
        // must also fail for a claimed digest with one bit changed and as a truncated or a
        // modified copy; each of these costs a decoding or a verification.
        let rejects = |q: &P, claimed: &[F]| verify(q, i, seed).map_or(true, |z| z != claimed);
        let mut checks = vec![
            ("count+1", verify(&p, i + 1, seed).is_err()),
            ("start", verify(&p, i, &bad_seed).is_err()),
        ];
        if i > 1 {
            checks.push(("count-1", verify(&p, i - 1, seed).is_err()));
        }
        if i == k {
            let mut wrong = digest;
            wrong[31] ^= 1;
            checks.push(("digest", rejects(&p, &c.state::<F>(&wrong, i))));
            let short = &raw[..raw.len() - 1];
            checks.push(("truncated", decode(short).map_or(true, |q| rejects(&q, &expected))));
            let mut modified = raw.clone();
            modified[raw.len() / 2] ^= 1;
            checks.push(("modified", decode(&modified).map_or(true, |q| rejects(&q, &expected))));
        }
        assert!(checks.iter().all(|(_, ok)| *ok), "{shown} passed a negative check: {checks:?}");
        negatives += checks.len();
        drop(p);
        let sha = hex(&Sha256::digest(&raw));
        if delete {
            std::fs::remove_file(&path).unwrap();
        }
        eprintln!("Verified {shown} ({} bytes) in {:.3}s", raw.len(), verify_ms[0] / 1e3);
        rows.push(serde_json::json!({"update":i,"hashes":claim["hashes"],"kind":claim["kind"],
            "file":claim["file"],"bytes":raw.len(),"sha256":sha,"digest":hex(&digest),
            "read_ms":read_ms,"decode_ms":decode_ms,"verify_ms":verify_ms,
            "negative_checks":checks.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
            "deleted":delete}));
    }
    rows.sort_by_key(|r| r["update"].as_u64());
    (rows, negatives)
}

/// Verifies, in a new process, each proof listed in `dir/claims.json` against its claimed digest
/// and fold count from 32 zero bytes, without the prover's state or trace. The schedule is
/// public, so the proofs due in the run's mode must all be listed, in order. BN254 reads the
/// parameters (`pp.bin`) or verifier key (`vk.bin`) of the run, whose SRS was sampled there.
/// Pasta recomputes them, since its setup is deterministic.
fn verify_claims<E1, E2, S1, S2>(n: usize, b: usize, backend: &str, dir: &Path)
where
    E1: Engine<Base = <E2 as Engine>::Scalar>,
    E2: Engine<Base = <E1 as Engine>::Scalar>,
    S1: RelaxedR1CSSNARKTrait<E1>,
    S2: RelaxedR1CSSNARKTrait<E2>,
{
    let claims: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("claims.json")).unwrap()).unwrap();
    let field = |key: &str| &claims[key];
    let num = |key: &str| field(key).as_u64().map(|x| x as usize);
    let c = Chain { n, batch: b };
    let k = c.folds();
    assert_eq!(field("schema"), MODES_SCHEMA);
    assert_eq!(field("backend"), backend, "use the backend of the run");
    assert!(
        num("n") == Some(n) && num("batch") == Some(b) && num("folds") == Some(k),
        "claims.json describes another chain"
    );
    assert_eq!(field("seed"), hex(&[0; 32]).as_str(), "the chain starts at 32 zero bytes");
    let mode = Mode::parse(field("mode").as_str().unwrap());
    let due = mode.releases(k, num("compress_every"));
    let proofs = field("proofs").as_array().expect("claims.json lists no proofs");
    let kind = if mode.compressed() { "compressed" } else { "recursive" };
    assert_eq!(proofs.len(), due.len(), "the schedule has {} proofs", due.len());
    for (p, &i) in proofs.iter().zip(&due) {
        let done = (i * b).min(n);
        assert!(
            p["update"].as_u64() == Some(i as u64)
                && p["hashes"].as_u64() == Some(done as u64)
                && p["kind"] == kind
                && p["file"] == mode.file(done).as_str(),
            "unexpected claim {p}, expected update {i} of the schedule"
        );
    }
    let subdir = match mode {
        Mode::FoldOnly => None,
        Mode::UncompressedEach => Some("updates"),
        _ => Some("proofs"),
    };
    if let Some(d) = subdir {
        let files = std::fs::read_dir(dir.join(d)).unwrap().count();
        assert_eq!(files, due.len(), "unexpected files in {}", dir.join(d).display());
    }
    let repeats = env_usize("IVC17_NOVA_VERIFY_REPEATS").unwrap_or(3);
    assert!(repeats > 0, "IVC17_NOVA_VERIFY_REPEATS must be positive");
    let delete = env_flag("IVC17_NOVA_DELETE_VERIFIED");
    assert!(!delete || mode == Mode::UncompressedEach, "deletion is for uncompressed-each");
    let seed = c.state::<E1::Scalar>(&[0; 32], 0);
    let config = bincode::config::legacy();
    let src = MemSource::detect();
    let at_start = src.sample();
    let recompute = backend == "pasta-ipa";
    let name = if mode.compressed() { "vk.bin" } else { "pp.bin" };
    let listed = if recompute { serde_json::Value::Null } else { name.into() };
    assert_eq!(field("verifier_material"), &listed, "unexpected verifier material");
    let material = dir.join(name);
    let source = if recompute {
        "recomputed: deterministic Pasta parameters"
    } else {
        "read from the run's file: the BN254 SRS was sampled in the prover process"
    };
    let check_pp = |pp: &PublicParams<E1, E2, Chain>| {
        let t = Instant::now();
        let d = hex(pp.digest().to_repr().as_ref());
        assert_eq!(field("pp_digest"), d.as_str(), "the parameters differ from the run's");
        ms(t)
    };
    let t = Instant::now();
    let (rows, negatives, setup_ms, digest_ms, material_bytes, after_setup) = if mode.compressed()
    {
        let (vk, bytes, digest_ms) = if recompute {
            let pp = PublicParams::<E1, E2, Chain>::setup(&c, &*S1::ck_floor(), &*S2::ck_floor())
                .unwrap();
            let digest_ms = check_pp(&pp);
            (Compressed::<E1, E2, S1, S2>::setup(&pp).unwrap().1, None, Some(digest_ms))
        } else {
            let (vk, bytes): (VerifierKey<E1, E2, Chain, S1, S2>, u64) = read_encoded!(material);
            (vk, Some(bytes), None)
        };
        let setup_ms = ms(t);
        let after_setup = src.sample();
        let decode = |raw: &[u8]| {
            let (p, len): (Compressed<E1, E2, S1, S2>, usize) =
                bincode::serde::decode_from_slice(raw, config).map_err(|e| e.to_string())?;
            (len == raw.len()).then_some(p).ok_or_else(|| "trailing bytes".to_string())
        };
        let verify = |p: &Compressed<E1, E2, S1, S2>, i: usize, z0: &[E1::Scalar]| {
            p.verify(&vk, i, z0).map_err(|e| format!("{e:?}"))
        };
        let (rows, neg) = check_all(&c, dir, proofs, &seed, repeats, delete, decode, verify);
        (rows, neg, setup_ms, digest_ms, bytes, after_setup)
    } else {
        let (pp, bytes) = if recompute {
            let pp = PublicParams::<E1, E2, Chain>::setup(&c, &*S1::ck_floor(), &*S2::ck_floor())
                .unwrap();
            (pp, None)
        } else {
            let (pp, bytes): (PublicParams<E1, E2, Chain>, u64) = read_encoded!(material);
            (pp, Some(bytes))
        };
        let setup_ms = ms(t);
        let digest_ms = check_pp(&pp);
        let after_setup = src.sample();
        let decode = |raw: &[u8]| {
            let (p, len): (RecursiveSNARK<E1, E2, Chain>, usize) =
                bincode::serde::decode_from_slice(raw, config).map_err(|e| e.to_string())?;
            (len == raw.len()).then_some(p).ok_or_else(|| "trailing bytes".to_string())
        };
        let verify = |p: &RecursiveSNARK<E1, E2, Chain>, i: usize, z0: &[E1::Scalar]| {
            p.verify(&pp, i, z0).map_err(|e| format!("{e:?}"))
        };
        let (rows, neg) = check_all(&c, dir, proofs, &seed, repeats, delete, decode, verify);
        (rows, neg, setup_ms, Some(digest_ms), bytes, after_setup)
    };
    let end = src.sample();
    let last = rows.last().unwrap();
    let calls = last["verify_ms"].as_array().unwrap();
    let times: Vec<f64> = calls.iter().filter_map(|x| x.as_f64()).collect();
    let first: Vec<f64> = rows.iter().filter_map(|r| r["verify_ms"][0].as_f64()).collect();
    let read_ms = last["read_ms"].as_f64().unwrap();
    let decode_ms = last["decode_ms"].as_f64().unwrap();
    let fresh_ms = setup_ms + digest_ms.unwrap_or(0.) + read_ms + decode_ms + times[0];
    let mut record = serde_json::json!({
        "system":"nova_sha256_verify","schema":MODES_SCHEMA,"mode":mode.name(),
        "backend":backend,"n":n,"batch":b,"folds":k,"workers":rayon::current_num_threads(),
        "verifier_setup":source,"verifier_setup_s":setup_ms/1e3,
        "pp_digest_s":digest_ms.map(|x| x/1e3),"verifier_material_bytes":material_bytes,
        "verified":rows.len(),"negative_checks":negatives,"digest":last["digest"],
    });
    let times = serde_json::json!({
        "final_read_s":read_ms/1e3,"final_decode_s":decode_ms/1e3,"verify_s":times[0]/1e3,
        "verify_steady_ms":times[1..],"fresh_verify_s":fresh_ms/1e3,
        "verify_all_s":first.iter().sum::<f64>()/1e3,"verify_ms_summary":summary(&first),
    });
    let memory = serde_json::json!({
        "rss_unit":"bytes","rss_source":src.label(),"rss_at_start":at_start.rss,
        "rss_after_setup":after_setup.rss,"hwm_after_setup":after_setup.hwm,
        "rss_at_end":end.rss,"peak_rss":end.hwm,"proofs":rows,
    });
    merge(&mut record, [times, memory]);
    println!("{record}");
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(args.len(), 2, "nova_sha256 N B");
    let (n, b) = (args[0], args[1]);
    assert!(n > 0 && b > 0 && b <= n);
    let backend = std::env::var("IVC17_NOVA_BACKEND").unwrap_or_else(|_| "pasta-ipa".into());
    match backend.as_str() {
        "pasta-ipa" => dispatch::<
            PallasEngine,
            VestaEngine,
            Spartan<PallasEngine>,
            Spartan<VestaEngine>,
        >(n, b, &backend),
        #[cfg(feature = "kzg")]
        "bn254-hyperkzg" => dispatch::<
            Bn256EngineKZG,
            GrumpkinEngine,
            SpartanKZG<Bn256EngineKZG>,
            Spartan<GrumpkinEngine>,
        >(n, b, &backend),
        #[cfg(feature = "kzg")]
        "bn254-mercury" => dispatch::<
            Bn256EngineKZG,
            GrumpkinEngine,
            SpartanMercury<Bn256EngineKZG>,
            Spartan<GrumpkinEngine>,
        >(n, b, &backend),
        other => panic!("unknown or disabled IVC17_NOVA_BACKEND {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_snark::frontend::test_cs::TestConstraintSystem;
    use nova_snark::provider::Bn256EngineKZG;

    type Pallas = <PallasEngine as Engine>::Scalar;
    // The scalar field of the BN254 backend; its circuit is the same generic code.
    type Bn254 = <Bn256EngineKZG as Engine>::Scalar;

    fn run<F: PrimeFieldBits>(c: &Chain, z: &[F], expected: &[F]) -> Option<String> {
        let mut cs = TestConstraintSystem::<F>::new();
        let input: Vec<_> = z
            .iter()
            .enumerate()
            .map(|(i, x)| {
                AllocatedNum::alloc(cs.namespace(|| format!("source {i}")), || Ok(*x)).unwrap()
            })
            .collect();
        let out = StepCircuit::<F>::synthesize(c, &mut cs, &input).unwrap();
        assert_eq!(out.len(), expected.len());
        for (i, v) in out.iter().enumerate() {
            cs.enforce(
                || format!("expected {i}"),
                |lc| lc + v.get_variable(),
                |lc| lc + TestConstraintSystem::<F>::one(),
                |lc| lc + (expected[i], TestConstraintSystem::<F>::one()),
            );
        }
        cs.which_is_unsatisfied().map(str::to_owned)
    }

    fn byte_range<F: PrimeFieldBits>() {
        let c = Chain { n: 2, batch: 1 };
        let mut start = c.state::<F>(&[0; 32], 0);
        let digest: State = Sha256::digest([0; 32]).into();
        assert_eq!(
            hex(&digest),
            "66687aadf862bd776c8fc18b8e9f8e20089714856ee233b3902a591d0d5f2925"
        );
        let expected = c.state(&digest, 1);
        assert_eq!(run(&c, &start, &expected), None);
        start[0] += F::from(256u64);
        assert!(run(&c, &start, &expected).unwrap().ends_with("bind byte"));
    }

    fn prefix_and_counter<F: PrimeFieldBits>() {
        let c = Chain { n: 3, batch: 2 };
        let mut values = vec![[0u8; 32]];
        for i in 0..4 {
            values.push(Sha256::digest(values[i]).into());
        }
        let start = c.state::<F>(&values[0], 0);
        let mid = c.state(&values[2], 1);
        assert_eq!(run(&c, &start, &mid), None);
        assert!(run(&c, &start, &c.state(&values[1], 1)).is_some());
        assert_eq!(run(&c, &mid, &c.state(&values[3], 2)), None);
        assert!(run(&c, &mid, &c.state(&values[4], 2)).is_some());
        assert!(run(&c, &mid, &c.state(&values[3], 1)).is_some());
    }

    #[test]
    fn one_hash_and_byte_range() {
        byte_range::<Pallas>();
        byte_range::<Bn254>();
    }

    #[test]
    fn last_fold_binds_prefix_and_counter() {
        prefix_and_counter::<Pallas>();
        prefix_and_counter::<Bn254>();
    }

    // An excerpt of /proc/self/status from Linux 6.8 (Ubuntu 24.04).
    const STATUS: &str = "Name:\tnova_sha256\nUmask:\t0002\nState:\tR (running)\n\
        VmPeak:\t 9032412 kB\nVmSize:\t 8902288 kB\nVmLck:\t       0 kB\nVmPin:\t       0 kB\n\
        VmHWM:\t 5291820 kB\nVmRSS:\t 3145728 kB\nRssAnon:\t 3140000 kB\nThreads:\t5\n";

    #[test]
    fn proc_status_fields() {
        assert_eq!(status_kib(STATUS, "VmRSS"), Some(3145728));
        assert_eq!(status_kib(STATUS, "VmHWM"), Some(5291820));
        assert_eq!(status_kib(STATUS, "VmSwap"), None);
        assert_eq!(status_kib(STATUS, "Threads"), None);
        assert_eq!(status_kib("VmRSSx:\t 1 kB\n", "VmRSS"), None);
    }

    #[test]
    fn release_schedules() {
        assert_eq!(Mode::FoldOnly.releases(164, None), vec![164]);
        assert_eq!(Mode::CompressOnce.releases(164, Some(164)), vec![164]);
        assert_eq!(Mode::CompressEach.releases(3, Some(1)), vec![1, 2, 3]);
        assert_eq!(Mode::CompressEvery.releases(25, Some(10)), vec![10, 20, 25]);
        assert_eq!(Mode::CompressEvery.releases(20, Some(10)), vec![10, 20]);
        assert_eq!(Mode::UncompressedEach.releases(2, None), vec![1, 2]);
        assert_eq!(Mode::CompressEvery.releases(164, Some(164)).len(), 1);
        for (m, name) in Mode::NAMES {
            assert_eq!(Mode::parse(name), m);
            assert_eq!(m.name(), name);
        }
        assert!(Mode::FoldOnly.describe(164, None).starts_with("no short proofs"));
    }

    fn digests<F: PrimeFieldBits>() {
        let c = Chain { n: 3, batch: 2 };
        let d: State = Sha256::digest([7; 32]).into();
        assert_eq!(state_digest::<F>(&c, &c.state(&d, 2), 2), Some(d));
        assert_eq!(state_digest::<F>(&c, &c.state(&d, 2), 1), None);
        let mut z = c.state::<F>(&d, 1);
        z[5] = F::from(256);
        assert_eq!(state_digest::<F>(&c, &z, 1), None);
        let full = Chain { n: 4, batch: 2 };
        assert_eq!(state_digest::<F>(&full, &full.state(&d, 2), 2), Some(d));
        assert_eq!(unhex(&hex(&d)), Some(d));
        assert_eq!(unhex(&hex(&d).to_uppercase()), None);
        assert_eq!(unhex(&hex(&d)[1..]), None);
        assert_eq!(unhex(&format!("+{}", &hex(&d)[1..])), None);
    }

    #[test]
    fn claimed_digests() {
        digests::<Pallas>();
        digests::<Bn254>();
    }

    #[test]
    fn summaries() {
        let s = summary(&[4., 1., 3., 2.]);
        assert_eq!(s["median"], 2.5);
        assert_eq!(s["max"], 4.);
        assert_eq!(s["p95"], 4.);
        let xs: Vec<f64> = (1..=164).map(f64::from).collect();
        let s = summary(&xs);
        assert_eq!((s["p95"].as_f64(), s["p99"].as_f64()), (Some(156.), Some(163.)));
        assert!(summary(&[]).is_null());
    }
}
