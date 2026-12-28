// Deadlines uses the zero-switch block sampler: quartic field only.
#![cfg(not(feature = "cubic"))]
use ivc17::{
    add, geom,
    open::{self, deadlines::Deadlines},
    Plan, E, MOD,
};

#[test]
fn adaptive_messages_and_one_shared_inner_product() {
    for blocks in [
        vec![1],
        vec![2],
        vec![3, 2],
        vec![1, 3, 2],
        vec![2; 5],
        vec![1; 8],
    ] {
        let (l, b, u) = (8, 4, 5);
        let cells = blocks.iter().sum::<usize>() * l;
        let d = Deadlines::with_blocks(&blocks, l, b, u);
        let message = |i: usize, ch: &[E]| {
            assert_eq!(ch.len(), i);
            let base = ch.last().map_or(MOD - 1, |z| z.coeffs()[0]);
            (0..blocks[i] * l)
                .map(|j| add(base, j as u64))
                .collect::<Vec<_>>()
        };
        let weights = |ch: &[E]| {
            assert_eq!(ch.len(), blocks.len());
            geom(ch.iter().copied().sum(), cells)
        };
        let (target, proof) = d.prove(b"context", message, weights);
        assert_eq!(proof.len(), d.proof_bytes());
        let ch = d.verify(b"context", target, &proof, weights).unwrap();
        let mut raw = Vec::new();
        for (i, &h) in blocks.iter().enumerate() {
            let msg = message(i, &ch[..i]);
            let shape = Plan {
                n: h,
                g: l,
                l,
                b,
                u,
                layers: vec![],
            };
            // Every root must be the ordinary commitment to its own message.
            assert_eq!(proof[32 * i..32 * (i + 1)], open::commit(&shape, &msg));
            raw.extend(msg);
        }
        let want: E = raw.iter().zip(weights(&ch)).map(|(&x, a)| a * x).sum();
        assert_eq!(target, want);
        assert!(d
            .verify(b"context", target + E::ONE, &proof, weights)
            .is_err());
        assert!(d
            .verify(b"context", target, &proof, |_| vec![E::ONE; cells - 1])
            .is_err());
        assert!(d
            .verify(b"context", target, &proof, |ch| {
                let mut w = weights(ch);
                w[0] += E::ONE;
                w
            })
            .is_err());
        assert!(d
            .verify(b"another context", target, &proof, weights)
            .is_err());
        assert!(d.verify(b"context", target, &proof[1..], weights).is_err());
        let mut trailing = proof.clone();
        trailing.push(0);
        assert!(d.verify(b"context", target, &trailing, weights).is_err());
    }
}

#[test]
fn latest_message_cannot_change_earlier_challenges() {
    let d = Deadlines::new(3, 1, 4, 4, 3);
    let weights = |ch: &[E]| geom(ch[2], 12);
    let run = |last| {
        let (t, p) = d.prove(
            b"online",
            |i, _| vec![if i == 2 { last } else { 1 }; 4],
            weights,
        );
        let ch = d.verify(b"online", t, &p, weights).unwrap();
        (ch, t, p)
    };
    let (a, t, p) = run(7);
    let (b, _, q) = run(8);
    assert_eq!(&p[..64], &q[..64]);
    assert_eq!(a[..2], b[..2]);
    assert_ne!(a[2], b[2]);
    // Root bytes, sumcheck messages, terminal polynomial, and every
    // root's raw payloads and packed siblings are all checked.
    for i in 0..p.len() {
        let mut bad = p.clone();
        bad[i] ^= 1;
        assert!(
            d.verify(b"online", t, &bad, weights).is_err(),
            "accepted altered byte {i}"
        );
    }
    let mut bad = p;
    bad[96..104].copy_from_slice(&MOD.to_le_bytes());
    assert!(d.verify(b"online", t, &bad, weights).is_err());
}
