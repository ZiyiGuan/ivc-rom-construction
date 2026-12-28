//! Tests for the direct (non-recursive) control circuit and the chunk schedule, and a regression
//! test that the cyclic circuits are the archived ones.
use plonky2::field::types::{Field, PrimeField64};
use plonky2_sha256_ivc::*;

/// The verifier data of the archived 17-hash cyclic circuits (sha256 of the `.vk` file written by
/// plonky2_ivc), whose publications are 153,852 (std) and 205,922 (c128) bytes.
#[test]
fn cyclic_verifier_data_unchanged() {
    for (profile, expected) in [
        (Profile::Std, "24dc0746164e3fe8b32b805a8df473df9d4aef4a5c71c5b0c9adf030f366cf1f"),
        (Profile::C128, "9ed027a48840f0c2e6024ed9a72fef8f326744b4df291f41e703f7b53c8f8384"),
    ] {
        let step = Step::build(17, profile).unwrap();
        let vk = vk_to_bytes(&step.verifier_data()).unwrap();
        assert_eq!(sha256_hex(&vk), expected, "{profile:?}");
        assert_eq!(step.degree_bits(), 15);
        assert_eq!(step.data.common.num_public_inputs, 85);
    }
}

/// The archived 100-hash cyclic circuits (181,208- and 242,888-byte proofs). About two minutes:
/// `cargo test --release --locked -- --ignored`.
#[test]
#[ignore]
fn cyclic_verifier_data_unchanged_k100() {
    for (profile, expected) in [
        (Profile::Std, "b2aae68cde725b42611863225b4f178207ba8c09c323dd255b6467d94f68c5b9"),
        (Profile::C128, "06a4c4dc41a867cd78a4dfcbd3d4c72f9f69d7584d8893865e37cbe8393bcee5"),
    ] {
        let step = Step::build(100, profile).unwrap();
        let vk = vk_to_bytes(&step.verifier_data()).unwrap();
        assert_eq!(sha256_hex(&vk), expected, "{profile:?}");
        assert_eq!(step.degree_bits(), 18);
    }
}

#[test]
fn chunk_schedule_matches_the_driver() {
    let k17 = chunk_sizes(16384, 100, 17);
    assert_eq!(k17.len(), 983);
    assert_eq!(k17[..6], [17, 17, 17, 17, 16, 16]);
    assert_eq!(k17[k17.len() - 5..], [17, 17, 17, 17, 16]);
    assert_eq!(k17.iter().sum::<usize>(), 16384);
    let k100 = chunk_sizes(16384, 100, 100);
    assert_eq!(k100.len(), 164);
    assert_eq!(*k100.last().unwrap(), 84);
    assert_eq!(chunk_sizes(7, 3, 2), vec![2, 1, 2, 1, 1]);
    assert_eq!(chunk_sizes(201, 100, 17).last(), Some(&1));
    let s = summary(&[4., 1., 3., 2.]);
    assert_eq!(s["median"], 2.5);
    assert_eq!(s["max"], 4.);
    assert_eq!(s["total"], 10.);
}

/// The two circuits prove the same chunks to the same end digests; the direct proofs chain as a
/// list from 32 zero bytes, and the list check rejects wrong claims and damaged lists.
#[test]
fn direct_chunks_match_cyclic_steps_and_chain() {
    let (n, batch, k) = (7, 3, 3);
    let sizes = chunk_sizes(n, batch, k);
    assert_eq!(sizes, vec![3, 3, 1]);
    let direct = Direct::build(k, Profile::Std).unwrap();
    assert_eq!(direct.data.common.num_public_inputs, PI_APP);
    let vd = vk_from_bytes(vk_to_bytes(&direct.verifier_data()).unwrap()).unwrap();
    assert!(vd == direct.verifier_data());
    let step = Step::build(k, Profile::Std).unwrap();
    let zero = [0u8; 32];
    let base = step.base_proof(&zero);

    let mut cyclic: Option<Proof> = None;
    let mut start = zero;
    let mut done = 0;
    let mut list = vec![];
    for &s in &sizes {
        let timed = prove_timed(&direct.data, direct.witness(&start, s).unwrap()).unwrap();
        assert!(timed.witness_ms >= 0. && timed.prove_ms > 0.);
        let p = timed.proof;
        let next = prove_timed(
            &step.data,
            step.witness(cyclic.as_ref().unwrap_or(&base), cyclic.is_none(), s).unwrap(),
        )
        .unwrap()
        .proof;
        done += s;
        let end = native_chain(done);
        assert_eq!(digest_of_inputs(&p.public_inputs), end);
        assert_eq!(initial_of_inputs(&p.public_inputs), start);
        assert_eq!(p.public_inputs[PI_COUNT].to_canonical_u64(), s as u64);
        assert_eq!(p.public_inputs[PI_CURRENT..PI_COUNT], next.public_inputs[PI_CURRENT..PI_COUNT]);
        assert_eq!(next.public_inputs[PI_COUNT].to_canonical_u64(), done as u64);
        verify_statement(&step.verifier_data(), next.clone(), &zero, &end, done as u64).unwrap();
        verify_direct_statement(&vd, p.clone(), &start, &end, s as u64).unwrap();
        assert!(verify_direct_statement(&vd, p.clone(), &end, &end, s as u64).is_err());
        assert!(verify_direct_statement(&vd, p.clone(), &start, &end, s as u64 + 1).is_err());
        // A cyclic proof is not a direct proof, and the direct verifier data is not cyclic.
        assert!(verify_direct_statement(&vd, next.clone(), &start, &end, s as u64).is_err());
        assert!(verify_statement(&vd, p.clone(), &zero, &end, done as u64).is_err());
        list.push(p.to_bytes());
        cyclic = Some(next);
        start = end;
    }
    let digest = native_chain(n);
    let times = verify_chunk_list(&vd, &list, &sizes, &digest).unwrap();
    assert_eq!(times.len(), 3);
    let reject = |proofs: &[Vec<u8>], sizes: &[usize], d: &Digest| {
        assert!(verify_chunk_list(&vd, proofs, sizes, d).is_err())
    };
    reject(&list, &sizes, &native_chain(n - 1));
    reject(&list, &chunk_sizes(n + 1, batch, k), &digest);
    reject(&list[..2], &sizes, &digest);
    reject(&[list[1].clone(), list[0].clone(), list[2].clone()], &sizes, &digest);
    reject(&[list[0].clone(), list[0].clone(), list[2].clone()], &sizes, &digest);
    let mut cut = list.clone();
    cut[1].pop();
    reject(&cut, &sizes, &digest);
    let mut edited = decode_proof(&list[2], &vd.common).unwrap();
    edited.public_inputs[PI_COUNT] += F::ONE;
    let mut changed = list.clone();
    changed[2] = edited.to_bytes();
    reject(&changed, &[3, 3, 2], &digest);
}
