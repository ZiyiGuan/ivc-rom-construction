use ivc17::*;
#[test]
fn joint_prefixes() {
    let mut tested = 0;
    let mut rejected = 0;
    for (g, k, s) in [
        (1, 1, 0),
        (1, 8, 1),
        (4, 2, 2),
        (4, 8, 0),
        (16, 4, 1),
        (16, 16, 2),
    ] {
        // Zero switches: the quartic-only raw format.
        if DEG != 4 && s == 0 {
            continue;
        }
        for group in [0, 3, 6] {
            let m = Machine::fixture(g, 32, 3, 3).grouped(group);
            let a = Plan {
                n: 64,
                g,
                l: 32,
                b: 4,
                u: 9,
                layers: vec![
                    Switch {
                        expansion: 8,
                        radix: 2,
                        u: 7
                    };
                    s
                ],
            };
            let c = JointSpan::new(&m, &a, k);
            let x = vec![7; g];
            let mut y = x.clone();
            let mut state = c.begin(&x, 24);
            let mut reference = c.prepare(&x, 24, true);
            for t in 1..=64 {
                if t > 1 {
                    state.advance(&c, true);
                    reference.advance(&c, false)
                }
                y = m.run(&y, 1);
                let data = state.publish(&c);
                let prefix = reference.publish(&c);
                assert!(data.starts_with(&prefix));
                c.verify_prefix(&x, t, 24, &y, &data, true).unwrap();
                c.verify_prefix(&x, t, 24, &y, &prefix, false).unwrap();
                tested += 2;
                if t >= 24 && (t == 24 || t == 32 || t >= 63) {
                    let mut bad = data.clone();
                    let mut reject = |b: &[u8]| {
                        assert!(c.verify_prefix(&x, t, 24, &y, b, true).is_err());
                        rejected += 1;
                    };
                    reject(&data[..data.len() - 1]);
                    bad.push(0);
                    reject(&bad);
                    bad.pop();
                    for i in [
                        0,
                        8 * g,
                        16 * g,
                        16 * g + 35,
                        prefix.len() / 2,
                        prefix.len() - 1,
                        data.len() - 1,
                    ] {
                        bad[i] ^= 1;
                        reject(&bad);
                        bad[i] ^= 1;
                    }
                    let mut f = y.clone();
                    f[0] = add(f[0], 1);
                    bad[..g * 8].copy_from_slice(&words(&f));
                    assert!(c.verify_prefix(&x, t, 24, &f, &bad, true).is_err());
                    if k > 1 {
                        bad.clone_from(&data);
                        bad[prefix.len()..prefix.len() + 8].fill(255);
                        reject(&bad);
                    }
                    rejected += 1;
                }
            }
        }
    }
    println!("joint checks {tested}, rejects {rejected}");
}
