# Comparison implementations

Run the commands in this file from `baselines/`. The workload starts with 32 zero bytes. Each step hashes the preceding 32 raw bytes with SHA-256. In the IVC experiments a publication is due every 100 hashes and once at the end if the final batch is shorter. The single-proof experiments produce only a final proof. The [data guide](../results/README.md) maps the paper's tables to the original and follow-up measurements.

The paper used Ubuntu 24.04 on x86-64, with four physical cores and four workers per prover. The examples assume that CPUs 0–3 are distinct physical cores and use CPUs 4–7 for monitoring when possible. Adjust those sets for your CPU topology. Run one prover at a time and use a new output directory for each repetition. The longer runs can take hours and use tens of GiB of RAM.

Install Python 3, Rust via rustup, a C/C++ toolchain, Git and Linux util-linux. Flock and the zkVM runners also use GNU time, `/proc` and `perf stat` with access to user-space instruction and cycle counters. Cargo fetches the dependencies in the checked-in lockfiles on the first build. The zkVMs need additional guest toolchains. Leave `RUSTFLAGS`, `CARGO_TARGET_DIR` and `RUSTUP_TOOLCHAIN` unset unless a command sets them.

## Nova and Plonky2

The Rust drivers are in `nova/src/bin/nova_sha256.rs` and `plonky2/src/bin/`. Build Nova twice because the BN254 measurement enables a test-only setup feature. Plonky2's field crate uses unstable features with the pinned compiler.

```sh
rustup toolchain install 1.98.0 --profile minimal
(cd nova && cargo build --locked --release --bin nova_sha256)
(cd nova && cargo build --locked --release --features kzg --target-dir target-kzg --bin nova_sha256)
(cd plonky2 && RUSTC_BOOTSTRAP=plonky2_field cargo build --locked --release --bins)
```

For a short end-to-end check, use three hashes for Nova and seven for Plonky2. These runs exercise the partial final batch.

```sh
python3 -I native.py nova-pasta --n 3 --batch 2 --out runs/check-pasta
python3 -I native.py nova-bn254 --n 3 --batch 2 --out runs/check-bn254
python3 -I native.py plonky2 --n 7 --batch 3 --k 2 --out runs/check-plonky2
```

Tables 1 and 4 use 1,024, 4,096 and 16,384 hashes. The default is 16,384. Pass `--n 1024` or `--n 4096` for the shorter runs, or `--n 1284` for the supplement's zkVM comparison. Plonky2 uses 17 hashes per recursive step. Use `--k 100` for the alternate step size.

```sh
taskset -c 0-3 python3 -I native.py nova-bn254 --out runs/bn254
taskset -c 0-3 python3 -I native.py nova-pasta --out runs/pasta
taskset -c 0-3 python3 -I native.py plonky2 --out runs/plonky2
```

In the default `--mode archived`, `native.py` checks the digest against Python's hashlib and records process wall time, the sum of timed in-process verification calls, their difference and final proof size in `record.json`. The raw prover output remains alongside the summary. These runs omit the campaign's hardware counters and clock filtering. For the paper's numbers, use the archived measurements in [results](../results/).

* **Nova BN254 + HyperKZG** compresses at every publication. The benchmark samples its own setup secret in the proving process and verifies each compressed proof there. This test setup is unsuitable for deployment.
* **Nova Pasta + IPA** folds at every publication and compresses once at the end. The supplement's every-publication Pasta time (Table 1) is a projection. To measure a compression after every 16th publication as in Table 13 of the supplement, use the command below. The last update always triggers compression.
* **Plonky2** uses the standard cyclic recursion configuration. The wrapper verifies every saved publication in a fresh process and runs both final proof encodings through the driver's negative tests. The main comparison uses the uncompressed encoding. For the direct versus recursive comparison in Section 8.3, see [Identical chunks](plonky2/README.md#identical-chunks).

```sh
mkdir -p runs/pasta-16
RAYON_NUM_THREADS=4 IVC17_COMPRESS_EVERY=16 IVC17_COMPRESS_DIR=runs/pasta-16/proofs \
    taskset -c 0-3 nova/target/release/nova_sha256 16384 100 > runs/pasta-16/prover.json
RAYON_NUM_THREADS=4 IVC17_VERIFY_DIR=runs/pasta-16/proofs \
    taskset -c 0-3 nova/target/release/nova_sha256 16384 100
```

### Nova without compression and with smaller steps

Table 1 estimates uncompressed Nova time from the runs with compression. Table 5 measures it separately with `--mode fold-only`. This mode skips compression key generation, writes the final folded instance and witness, measures prover memory and checks the proof in a fresh process. Use the same command at 1,024, 4,096, 16,384 or 65,536 hashes.

```sh
taskset -c 0-3 python3 -I native.py nova-bn254 --mode fold-only --n 16384 --out runs/nova-fold
```

For the step-size experiment in Section 8.3, `--batch` is the number of hashes per fold and `--every` counts folds between compressions. This example folds 10 hashes at a time and compresses every 100 hashes and at the end. Both modes report `prover_s` and fresh verification timings in `record.json`.

```sh
taskset -c 0-3 python3 -I native.py nova-bn254 --mode compress-every --batch 10 --every 10 \
    --n 16384 --out runs/nova-step10
```

## Flock

Both drivers use the same unmodified [Flock revision](https://github.com/succinctlabs/flock/commit/d5050a6baaccec3270c0609dd74c9f8d75dd5f24). Check it out once and keep it in `flock/upstream/`. The two driver manifests refer to that directory. The build script checks the revision and builds each driver with `-C target-cpu=native`.

```sh
rustup toolchain install 1.100.1 --profile minimal
git clone https://github.com/succinctlabs/flock.git flock/upstream
git -C flock/upstream checkout --detach d5050a6baaccec3270c0609dd74c9f8d75dd5f24
./flock/build.sh
```

The standalone driver produces one proof for the chain (`single`), proves the entire prefix at each publication (`naive`), or proves the scheduled intervals after the chain is complete (`binary`). The compiler driver adds `incremental`, which runs the interval prover while the chain advances. Each publication waits for the proofs due by then.

```sh
taskset -c 4-7 python3 -I flock/standalone/run.py single --n 16384 --rss-interval 0.25 \
    --hwm-reset 0 --tamper --out runs/flock-single
taskset -c 4-7 python3 -I flock/standalone/run.py naive --n 16384 --hwm-reset 0 --out runs/flock-prefix
taskset -c 4-7 python3 -I flock/standalone/run.py binary --n 16384 --hwm-reset 0 --out runs/flock-binary
taskset -c 4-7 python3 -I flock/compiler/run.py incremental --n 16384 --min-hashes 4096 \
    --hwm-reset 0 --out runs/flock-incremental
```

### Original interval measurements

Table 3 of the paper and Table 8 of the supplement use the original driver. It computed the interval proofs without writing every complete prefix. The current `incremental` driver also encodes and hashes each publication. It writes them all by default. To omit these writes, invoke the binary directly with `incremental --prefix-write none`.

For Table 8 of the supplement, run `flock/compiler/run.py` with `single`, `binary` and `incremental`. The cutoff is `min(N // 4, 4096)` hashes for the two interval modes. Omit `--min-hashes` to measure the versions without a cutoff. Use three fresh verifications in round one (the default) and `--verify-procs 1` for rounds two and three. The runs without a cutoff were measured once. The compiler wrapper checks the boundary states against hashlib and verifies the component proofs in the final partition. The reported sum of their verification times excludes the time to recompute the uncovered hashes. Use `record.json` to inspect the partition and individual timings.

### Complete proofs

The paper's Table 8 compares three uses of the compiler driver. **Once** proves the entire chain directly. **Last** computes just the intervals in the final publication. **All** gives a complete prefix proof at each publication. The following commands run the first two and verify each in a fresh process.

```sh
export RAYON_NUM_THREADS=4
driver=flock/compiler/target-native/release/flock-chain
taskset -c 0-3 "$driver" prove --n 16384 --out runs/once
taskset -c 0-3 "$driver" verify --dir runs/once --reps 3
taskset -c 0-3 "$driver" final --n 16384 --every 100 --min-hashes 4096 --out runs/last
taskset -c 0-3 "$driver" verify-prefix --file runs/last/prefixes/pfx-0164.bin \
    --every 100 --min-hashes 4096 --reps 3
```

For **All**, use the [prefix harness](../results/followup/README.md#flock-prefix-proofs) with `--cutoff quarter`. It checks every publication and verifies the last one in three fresh processes. The [prefix format](flock/compiler/chain/src/prefix.rs) includes the boundary states and the proofs. The verifier recomputes uncovered hashes. The same driver also supports the [BLAKE3 chain](../results/followup/README.md#the-blake3-chain-of-flocks-tower) of Flock's recursion tower.

[`flock/recursive/`](flock/recursive/README.md) runs Flock's recursion tower on BLAKE3 and ports it to iterated SHA-256, including [larger leaves](flock/recursive/big-leaf/README.md). It gives only one final proof (Tables 2, 5 and 7). [`flock/lean/`](flock/lean/README.md) contains two optional memory-saving patches tested in a separate experiment. The paper's tables use neither patch.

## RISC Zero

Use host Rust 1.100.1 with rust-src and rustfmt. The campaign used rzup 0.6.0 with cargo-risczero and r0vm 3.2.0, Rust 1.97.0 and cpp 2024.1.5. Install these versions with rzup and check them with `rzup show`. The build pins its compiler jobs to CPUs specified by `BUILD_CPUS`.

```sh
rustup toolchain install 1.100.1 --profile minimal --component rust-src,rustfmt
rzup show
BUILD_CPUS=4-7 ./risc0/build.sh --locked
./risc0/run.sh --mode every --guest lean --n 1284 --save-all --verify-publications --out runs/every
./risc0/run.sh --mode single --guest lean --n 1284 --out runs/single
```

`run.sh` writes relative paths under `risc0/`. Use the lean guest for the reported results. The `every` run verifies the previous receipt inside the guest and proves the next batch. The `single` run proves one execution. Mode `final` measures the composite-receipt variant.

## SP1

Use host Rust 1.100.1, SP1 6.10.0 and the matching `succinct-1.96.0-64bit-v3` guest toolchain. The comparison machine supported AVX-512. Use `./sp1/build.sh` and replace `avx512` with `default` on other machines. The runs write `sp1/runs/<run>/record.json`.

```sh
rustup toolchain install 1.100.1 --profile minimal
sp1up --version v6.10.0
cargo prove install-toolchain
./sp1/build.sh --avx512
./sp1/run.sh every 1284 avx512
./sp1/run.sh once 1284 avx512
```

The guest lockfile pins [SP1's SHA-256 patch](https://github.com/sp1-patches/RustCrypto-hashes/commit/e48b656ebc806117554bb33c2f8687e4637e37ff). `every` checks the preceding proof inside the VM. `once` produces a single proof at the end. For the separate batch-proof comparison use `./sp1/run.sh final 250 avx512`. The resident-memory guard defaults to 54 GiB. Set `SP1_GUARD_MIB` to a lower value on a smaller machine. The 16,384-hash zkVM times in the supplement (Tables 1 and 3) are projections.

## Source and attribution

* The Nova driver uses [Microsoft Nova](https://github.com/microsoft/Nova) via `nova-snark` 0.76.0 (MIT). Its standalone manifest replaces a dependency on our prover crate `ivc17`, which the driver does not use, with that crate's direct dependencies at the time. The registry package versions and features match the measured build for both backends.
* [Plonky2](https://github.com/0xPolygonZero/plonky2) 1.1.0 is a registry dependency. The SHA-256 gadget is based on [Jump Crypto's code](https://github.com/JumpCrypto/plonky2-crypto/commit/5a743ced38a2b66ecd3e6945b2b7fa468324ea73), ported by [WisdomRoot](https://github.com/WisdomRoot/plonky2-crypto/commit/d57970bd3e1ec8b7821b71b7b4fb4f8f4773b4dd). Copyright 2023 Jump Crypto Services LLC. Its [MIT](plonky2/vendor/plonky2-crypto/LICENCE-MIT) and [Apache 2.0](plonky2/vendor/plonky2-crypto/LICENCE-APACHE) licence texts are included. The [local patch](plonky2/vendor/plonky2-crypto.patch) documents the gate serialization and canonicity changes already applied in the checked-in source. Each file it changes starts with a one-line notice of the change, which the patch does not include.
* [Flock](https://github.com/succinctlabs/flock), [RISC Zero](https://github.com/risc0/risc0) and [SP1](https://github.com/succinctlabs/sp1) remain external dependencies. The follow-up experiments added Nova's measurement modes, Plonky2's direct circuit, Flock's complete prefix proofs, the SHA-256 recursion port and the optional Flock memory patches. The release wrappers use local paths and return a nonzero exit code if checks fail. The Flock wrappers additionally compare each verified statement's starting state and length with the expected interval.
* The early RISC Zero and SP1 host binaries predate the single-execution modes and additional instrumentation. The guests stayed the same. The original RISC Zero host binary hashes begin with `608d88c6` for the per-publication runs and `40439fca` for the single-execution runs. The corresponding SP1 prefixes are `1e4f7c3f` and `79d2052f`. The earlier host source snapshots are unavailable here.
