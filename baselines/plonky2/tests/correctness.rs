//! Correctness tests: the SHA-256 gadget against RustCrypto, the canonicity constraint added to
//! the uninterleave gates, and a small end-to-end IVC run with partial steps and tampering.
use plonky2::field::extension::FieldExtension;
use plonky2::field::types::{Field, Field64, PrimeField64};
use plonky2::hash::hash_types::HashOut;
use plonky2::iop::generator::generate_partial_witness;
use plonky2::iop::witness::{PartialWitness, Witness, WitnessWrite};
use plonky2::plonk::circuit_builder::CircuitBuilder;
use plonky2::plonk::vars::EvaluationVars;
use plonky2::gates::gate::Gate;
use plonky2_crypto::u32::arithmetic_u32::{CircuitBuilderU32, U32Target};
use plonky2_crypto::u32::gates::uninterleave_to_b32::UninterleaveToB32Gate;
use plonky2_crypto::u32::gates::uninterleave_to_u32::UninterleaveToU32Gate;
use plonky2_sha256_ivc::*;
use rand::{Rng, SeedableRng};

type FE = <F as plonky2::field::extension::Extendable<D>>::Extension;

fn special_inputs() -> Vec<Digest> {
    let mut v = vec![[0u8; 32], [0xff; 32]];
    v.push(digest_from_words(&[0x0000_ffff; 8]));
    v.push(digest_from_words(&[0x0000_0001; 8]));
    v.push(digest_from_words(&[0xffff_0000; 8]));
    v.push(digest_from_words(&[0x8000_0000; 8]));
    v.push(digest_from_words(&[0xaaaa_aaaa, 0x5555_5555, 0, 0xffff_ffff, 1, 0x7fff_ffff, 0x8000_0001, 0x0001_0000]));
    let mut d = [0u8; 32];
    while v.len() < 16 {
        v.push(d);
        d = sha256(&d);
    }
    v
}

/// 16 independent hashes per circuit; 64 batches through witness generation (1,024 inputs,
/// including edge cases and the first chain values), the first three also proved and verified.
#[test]
fn sha256_gadget_matches_rustcrypto() {
    const M: usize = 16;
    let mut builder = CircuitBuilder::<F, D>::new(Profile::Std.config());
    let inputs: Vec<[U32Target; 8]> = (0..M)
        .map(|_| core::array::from_fn(|_| builder.add_virtual_u32_target()))
        .collect();
    let outputs: Vec<[U32Target; 8]> = inputs.iter().map(|x| sha256_gadget(&mut builder, x)).collect();
    // A chained pair as used by the step circuit: H(H(x_0)).
    let twice = sha256_gadget(&mut builder, &outputs[0]);
    for o in outputs.iter().chain(std::iter::once(&twice)) {
        for w in o {
            builder.register_public_input(w.0);
        }
    }
    let data = builder.build::<C>();
    let mut rng = rand::rngs::StdRng::seed_from_u64(0x5eed_2026_1218);
    let mut checked = 0;
    for batch in 0..64 {
        let msgs: Vec<Digest> = if batch == 0 {
            special_inputs()
        } else {
            (0..M).map(|_| rng.gen()).collect()
        };
        let mut pw = PartialWitness::new();
        for (t, m) in inputs.iter().zip(&msgs) {
            for (w, v) in t.iter().zip(words(m)) {
                pw.set_target(w.0, F::from_canonical_u32(v)).unwrap();
            }
        }
        let read = |get: &dyn Fn(usize) -> u64, base: usize| -> Digest {
            digest_from_words(&core::array::from_fn(|i| get(base + i) as u32))
        };
        if batch < 3 {
            let proof = data.prove(pw).unwrap();
            let pis = proof.public_inputs.clone();
            data.verify(proof).unwrap();
            let get = |i: usize| pis[i].to_canonical_u64();
            for (j, m) in msgs.iter().enumerate() {
                assert_eq!(read(&get, 8 * j), sha256(m), "proved batch {batch} input {j}");
            }
            assert_eq!(read(&get, 8 * M), sha256(&sha256(&msgs[0])));
        } else {
            let witness = generate_partial_witness(pw, &data.prover_only, &data.common).unwrap();
            for (o, m) in outputs.iter().zip(&msgs) {
                let got: [u32; 8] =
                    core::array::from_fn(|i| witness.get_target(o[i].0).to_canonical_u64() as u32);
                assert_eq!(digest_from_words(&got), sha256(m), "batch {batch}");
            }
            let got: [u32; 8] =
                core::array::from_fn(|i| witness.get_target(twice[i].0).to_canonical_u64() as u32);
            assert_eq!(digest_from_words(&got), sha256(&sha256(&msgs[0])));
        }
        checked += M;
    }
    assert_eq!(checked, 1024);
}

fn base0(x: FE) -> u64 {
    let a: [F; D] = <FE as FieldExtension<D>>::to_basefield_array(&x);
    a[0].to_canonical_u64()
}

fn spread(x: u32) -> u64 {
    (0..32).map(|i| (((x >> i) & 1) as u64) << (2 * i)).sum()
}

/// Wires for one uninterleave operation: [x, evens, odds] then 64 big-endian bits of `rep`.
fn uninterleave_wires(x: u64, rep: u64) -> Vec<FE> {
    let bits: Vec<u64> = (0..64).map(|i| (rep >> (63 - i)) & 1).collect();
    let evens: u64 = (0..32).map(|j| bits[2 * j] << (31 - j)).sum();
    let odds: u64 = (0..32).map(|j| bits[2 * j + 1] << (31 - j)).sum();
    let mut w = vec![
        FE::from_canonical_u64(x),
        FE::from_canonical_u64(evens),
        FE::from_canonical_u64(odds),
    ];
    w.extend(bits.iter().map(|&b| FE::from_canonical_u64(b)));
    w
}

/// Without the added constraint, the 64-bit decomposition of v + p passes all of the gate's
/// original checks when v < 2^32 - 1 (both operands have zero top halves) and yields a false
/// AND/XOR. The added constraint (index 3) rejects it and is zero on honest witnesses.
#[test]
fn uninterleave_rejects_noncanonical_decomposition() {
    let p = F::ORDER;
    let hash = HashOut::<F>::ZERO;
    let (a, b) = (0x0000_1234u32, 0x0000_0f0fu32);
    let v = spread(a) + spread(b);
    assert!(v < (1 << 32) - 1);
    let forged = v + p;
    let eval_u32 = |w: &[FE]| {
        <UninterleaveToU32Gate as Gate<F, D>>::eval_unfiltered(&UninterleaveToU32Gate { num_ops: 1 }, EvaluationVars::<F, D> {
            local_constants: &[],
            local_wires: w,
            public_inputs_hash: &hash,
        })
    };
    let eval_b32 = |w: &[FE]| {
        <UninterleaveToB32Gate as Gate<F, D>>::eval_unfiltered(&UninterleaveToB32Gate { num_ops: 1 }, EvaluationVars::<F, D> {
            local_constants: &[],
            local_wires: w,
            public_inputs_hash: &hash,
        })
    };
    let honest = uninterleave_wires(v, v);
    assert_eq!(base0(honest[1]), (a & b) as u64);
    assert_eq!(base0(honest[2]), (a ^ b) as u64);
    assert!(eval_u32(&honest).iter().all(|c| *c == FE::ZERO));
    let bad = uninterleave_wires(v, forged);
    assert_ne!(bad[2], honest[2], "the forged XOR differs");
    let c = eval_u32(&bad);
    assert_eq!(c.len(), 68);
    let nonzero: Vec<usize> = (0..c.len()).filter(|&i| c[i] != FE::ZERO).collect();
    assert_eq!(nonzero, vec![3], "only the added canonicity constraint catches the forgery");
    // Same for the B32 variant, whose outputs stay interleaved.
    let to_b32 = |w: &mut Vec<FE>| {
        for i in [1, 2] {
            let x = base0(w[i]) as u32;
            w[i] = FE::from_canonical_u64(spread(x));
        }
    };
    let mut honest_b = honest.clone();
    to_b32(&mut honest_b);
    assert!(eval_b32(&honest_b).iter().all(|c| *c == FE::ZERO));
    let mut bad_b = bad.clone();
    to_b32(&mut bad_b);
    let c = eval_b32(&bad_b);
    let nonzero: Vec<usize> = (0..c.len()).filter(|&i| c[i] != FE::ZERO).collect();
    assert_eq!(nonzero, vec![3]);
}

/// k = 2, 7 hashes published at 3, 6 and 7: partial steps, verification from bytes, the
/// verifier-data round trip, the compressed form and tampering.
#[test]
fn small_ivc_chain() {
    let step = Step::build(2, Profile::Std).unwrap();
    let vd = vk_from_bytes(vk_to_bytes(&step.verifier_data()).unwrap()).unwrap();
    assert!(vd == step.verifier_data());
    let zero = [0u8; 32];
    let base = step.base_proof(&zero);
    let mut proof: Option<Proof> = None;
    let mut done = 0;
    for target in publications(7, 3) {
        for s in split(target - done, 2) {
            let p = step.prove(proof.as_ref().unwrap_or(&base), proof.is_none(), s).unwrap();
            proof = Some(p);
        }
        done = target;
        let bytes = proof.as_ref().unwrap().to_bytes();
        let p = decode_proof(&bytes, &vd.common).unwrap();
        verify_statement(&vd, p.clone(), &zero, &native_chain(done), done as u64).unwrap();
        assert!(verify_statement(&vd, p.clone(), &zero, &native_chain(done + 1), done as u64).is_err());
        assert!(verify_statement(&vd, p.clone(), &zero, &native_chain(done), done as u64 + 1).is_err());
        let mut q = p.clone();
        q.public_inputs[PI_CURRENT] += F::ONE;
        let claim = digest_of_inputs(&q.public_inputs);
        assert!(verify_statement(&vd, q, &zero, &claim, done as u64).is_err());
        let mut b = bytes.clone();
        b[bytes.len() / 2] ^= 1;
        assert!(decode_proof(&b, &vd.common)
            .and_then(|p| verify_statement(&vd, p, &zero, &native_chain(done), done as u64))
            .is_err());
    }
    assert_eq!(done, 7);
    let p = proof.unwrap();
    let c = p.clone().compress(&vd.verifier_only.circuit_digest, &vd.common).unwrap();
    let cb = c.to_bytes();
    let c2 = decode_compressed(&cb, &vd.common).unwrap();
    verify_compressed_statement(&vd, c2, &zero, &native_chain(7), 7).unwrap();
    let mut cb2 = cb.clone();
    cb2.push(0);
    assert!(decode_compressed(&cb2, &vd.common).is_err());
}

#[test]
fn schedule_helpers() {
    assert_eq!(publications(1284, 100).len(), 13);
    assert_eq!(*publications(16384, 100).last().unwrap(), 16384);
    assert_eq!(publications(16384, 100).len(), 164);
    assert_eq!(split(100, 34), vec![34, 33, 33]);
    assert_eq!(split(84, 34), vec![28, 28, 28]);
    assert_eq!(split(100, 25), vec![25; 4]);
    assert_eq!(split(84, 25), vec![21; 4]);
    assert_eq!(split(5, 2), vec![2, 2, 1]);
    assert_eq!(words(&digest_from_words(&[1, 2, 3, 4, 5, 6, 7, 8])), [1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(
        hex(&native_chain(1)),
        "66687aadf862bd776c8fc18b8e9f8e20089714856ee233b3902a591d0d5f2925"
    );
    assert_eq!(
        hex(&native_chain(16384)),
        "cff6a055443c520f3fe3b25c4a2e2bea7f1a5277cde9c99c8a91ad3325bf269f"
    );
}

/// Plonky2's gate tests for the two patched gates: low degree, and agreement of the extension,
/// packed base-field and recursive (circuit) evaluations.
#[test]
fn patched_gates_pass_plonky2_gate_tests() {
    use plonky2::gates::gate_testing::{test_eval_fns, test_low_degree};
    for ops in [1, 2] {
        test_low_degree::<F, _, D>(UninterleaveToU32Gate { num_ops: ops });
        test_low_degree::<F, _, D>(UninterleaveToB32Gate { num_ops: ops });
        test_eval_fns::<F, C, _, D>(UninterleaveToU32Gate { num_ops: ops }).unwrap();
        test_eval_fns::<F, C, _, D>(UninterleaveToB32Gate { num_ops: ops }).unwrap();
    }
}
