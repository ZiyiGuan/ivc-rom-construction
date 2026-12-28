use ivc17::*;
#[test]
fn every_update() {
    let mut checks = 0;
    let mut rejects = 0;
    for g in [1, 4, 16] {
        // Zero switches: the quartic-only raw format.
        for switches in usize::from(DEG != 4)..=2 {
            let a = Plan {
                n: 32,
                g,
                l: 32,
                b: 4,
                u: 7,
                layers: vec![
                    Switch {
                        expansion: 8,
                        radix: 2,
                        u: 5
                    };
                    switches
                ],
            };
            let x = vec![7; g];
            let baseline = Machine::fixture(g, 32, 3, 3);
            let m = baseline.clone().grouped(3);
            let plain = Chain::new(&baseline, &a, 8, 9);
            let chain = Chain::new(&m, &a, 8, 9);
            let mut p = plain.begin(&x, Mode::Plain);
            let cases = [
                (&plain, Mode::Flat),
                (&chain, Mode::Flat),
                (&chain, Mode::Online),
            ];
            let mut ps = cases.map(|(s, mode)| s.begin(&x, mode));
            let mut y = x.clone();
            for t in 1..=chain.horizon() {
                y = m.run(&y, 1);
                let base = p.step(&plain);
                chain.verify(&x, t, &y, Mode::Plain, &base).unwrap();
                checks += 1;
                for ((s, mode), prover) in cases.iter().zip(&mut ps) {
                    let proof = prover.step(s);
                    assert_eq!(prover.time(), t);
                    assert_eq!(&proof[..base.len()], &base);
                    s.verify(&x, t, &y, *mode, &proof).unwrap();
                    checks += 1;
                    if matches!(t % 32, 0 | 1 | 7 | 8 | 31) {
                        let mut bad = proof.clone();
                        let mut reject = |data: &[u8]| {
                            assert!(s.verify(&x, t, &y, *mode, data).is_err());
                            rejects += 1;
                        };
                        reject(&bad[..bad.len() - 1]);
                        bad.push(0);
                        reject(&bad);
                        bad.pop();
                        let last = bad.len() - 1;
                        bad[last] ^= 1;
                        reject(&bad);
                        bad[last] ^= 1;
                        if s.count(t) >= 2 {
                            let start = g * 8;
                            let cert = s.certificate_bytes();
                            bad[start..start + 8].fill(255);
                            reject(&bad);
                            let mut z = proof.clone();
                            for k in 0..cert {
                                z.swap(start + k, start + cert + k)
                            }
                            reject(&z);
                            bad.clone_from(&proof);
                            bad[base.len()..base.len() + 8].fill(255);
                            reject(&bad);
                            bad.clone_from(&proof);
                            bad[start + 8 * g + 33] ^= 1;
                            reject(&bad);
                        }
                        let mut wrong = y.clone();
                        wrong[0] = add(wrong[0], 1);
                        bad.clone_from(&proof);
                        bad[..8 * g].copy_from_slice(&words(&wrong));
                        assert!(s.verify(&x, t, &wrong, *mode, &bad).is_err());
                        rejects += 1;
                        assert!(s.verify(&x, 0, &y, *mode, &bad).is_err());
                        assert!(s.verify(&x, s.horizon() + 1, &y, *mode, &bad).is_err());
                    }
                }
            }
        }
    }
    println!("chain checks {checks} rejected {rejects}");
}

#[test]
fn zero_terminal_and_heterogeneous_width() {
    for g in [1, 4] {
        let layers = [g, 2, 8, 1, g]
            .windows(2)
            .map(|v| Layer::new(v[0], vec![(0, vec![]); v[1]]))
            .collect();
        let m = Machine::new(layers).grouped(6);
        let a = Plan {
            n: 8,
            g,
            l: 8,
            b: 4,
            u: 3,
            // The cubic build needs a switch (no zero-switch raw format).
            layers: if DEG == 4 {
                vec![]
            } else {
                vec![Switch {
                    expansion: 4,
                    radix: 2,
                    u: 3,
                }]
            },
        };
        let c = Chain::new(&m, &a, 4, 4);
        let x = vec![0; g];
        let mut p = c.begin(&x, Mode::Online);
        for t in 1..=32 {
            let proof = p.step(&c);
            c.verify(&x, t, &x, Mode::Online, &proof).unwrap();
            let plain = &proof[..c.public_bytes(t, Mode::Plain)];
            c.verify(&x, t, &x, Mode::Plain, plain).unwrap();
        }
    }
}
