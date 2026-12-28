// The C++ reference implements the quartic field only.
#![cfg(not(feature = "cubic"))]
use ivc17::*;
use std::process::Command;

#[test]
#[ignore = "requires standalone reference.cpp executable named by IVC17_REFERENCE"]
fn native_parity() {
    let path = std::env::var("IVC17_REFERENCE").unwrap();
    let mut bytes = 0;
    let mut paths = 0;
    for dims in [
        vec![1, 4, 1, 2, 8, 8, 4, 3],
        vec![2, 8, 2, 3, 16, 16, 8, 9],
        vec![4, 32, 3, 3, 64, 64, 4, 7],
        vec![4, 32, 3, 3, 64, 64, 4, 7, 8, 2, 5],
        vec![4, 32, 3, 3, 64, 32, 8, 8, 8, 4, 5, 16, 2, 7],
        vec![16, 128, 4, 4, 64, 128, 8, 16],
        vec![4, 1024, 3, 4, 512, 128, 256, 67],
        vec![4, 1024, 8, 4, 128, 64, 8, 113],
    ] {
        let reference = Command::new(&path)
            .args(dims.iter().map(usize::to_string))
            .output()
            .unwrap();
        assert!(
            reference.status.success(),
            "{}",
            String::from_utf8_lossy(&reference.stderr)
        );
        let a = Plan {
            g: dims[0],
            n: dims[4],
            l: dims[5],
            b: dims[6],
            u: dims[7],
            layers: dims[8..]
                .chunks(3)
                .map(|s| Switch {
                    expansion: s[0],
                    radix: s[1],
                    u: s[2],
                })
                .collect(),
        };
        let m = Machine::fixture(a.g, dims[1], dims[2], dims[3]);
        let inst = Installed::new(&m, &a);
        let mut x: Vec<_> = (7..7 + a.g as u64).collect();
        let mut buf = vec![];
        for _ in 0..2 {
            let p = inst.prove(&x);
            buf.extend(words(&p.end));
            buf.extend(&p.common);
            buf.extend(&p.index);
            for j in 1..=a.n {
                let proof = p.proof(&a, j);
                let y = if j == a.n {
                    &p.end[..]
                } else {
                    &p.starts[j * a.g..(j + 1) * a.g]
                };
                let rec = inst.record(&x, j, y, &proof).unwrap();
                rec.check(&m).unwrap();
                buf.extend(&proof[p.common.len()..]);
                paths += 1;
            }
            x = p.end;
        }
        assert_eq!(reference.stdout.len(), buf.len(), "{dims:?}");
        if let Some(i) = buf.iter().zip(&reference.stdout).position(|(x, y)| x != y) {
            panic!(
                "byte {i} in {dims:?}: Rust {}, C++ {}",
                buf[i], reference.stdout[i]
            );
        }
        bytes += buf.len();
        println!("matched {dims:?} {}", buf.len());
    }
    println!("matched {bytes} bytes and {paths} paths");
}
