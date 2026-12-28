# Incrementally Verifiable Computation in the Random Oracle Model

This repository accompanies the iterated SHA-256 experiments in Sections 1.3 and 8 of the paper. We implement the IVC compiler of Section 5.2 with two SNARGs, [our own](prover/) and [Flock](baselines/flock/). Both use space linear in the length of the interval they prove. We [estimate the cost](checks/README.md#protocol-calculations) of the SNARG of Section 6 separately.

[Supplement (PDF)](supplement/supplement.pdf) · [Experimental data](results/README.md) · [Comparison systems](baselines/README.md) · [Reference checks](checks/README.md)

## Reproduce the paper's tables

From the repository root, run the following with Python 3.9 or later. Both commands work offline with the standard library.

```sh
python3 -IB results/paper_tables.py
python3 -B results/reproduce.py
```

The [first script](results/paper_tables.py) writes `results/out/table-1.csv` through `table-9.csv`. Each row gives the measurements, run counts and sources. Ratios use unrounded values. Proof sizes are in bytes and peak resident memory is in MiB. See the [data guide](results/README.md) for the machines, timing conventions and exceptions.

| Tables | Comparison |
| --- | --- |
| 1 and 4 | Our compiler, Nova and Plonky2 with a proof every 100 hashes. Table 1 also estimates the cost of one uncompressed Nova proof. |
| 2 and 7 | Our compiler and recursive composition using Flock, with one final proof. |
| 3 | Our SNARG and Flock in the compiler, with different interval schedules. |
| 5 and 6 | A single proof of the entire chain, including a separate measurement of uncompressed Nova in Table 5. |
| 8 | Flock proving the whole chain once, giving only the last publication, or giving all publications. |
| 9 | How the maximum interval length affects the cached prover, proof size and verification. |

The [second script](results/reproduce.py) summarizes the original runs and checks the data for both figures in the [supplement](supplement/README.md). Add `--pdf` to typeset them with pdfLaTeX and pgfplots.

To check the files against the [release manifest](MANIFEST.sha256), run `shasum -a 256 --quiet -c MANIFEST.sha256` or `sha256sum --quiet -c MANIFEST.sha256` from the repository root.

## What the prover computes

Start from 32 zero bytes. Each step hashes the previous 32 bytes with SHA-256. Every 100 steps and at the end, the prover publishes the current state and a proof of the entire prefix. The verifier can check each publication independently.

For 16,384 hashes our prover uses three distinct interval proofs for all 164 publications. The last publication certifies the first 8,192 hashes and the next 4,096. The verifier recomputes the remaining 4,096 hashes. In Table 1 the cached prover took 39.3 s and used 4.6 GiB. The low-memory prover produced the same bytes in 72.0 s using 133 MiB. At the lengths tested, computing the chain directly was faster than verifying our proof.

This is a proof of concept. Theorem B.4 of the supplement applies to our configurations in Table 15 through 262,144 hashes, under its random oracle and query assumptions. It does not cover the 1,048,576-hash experiments. The systems use different assumptions and parameters. We have no end-to-end soundness bound for Flock.

## Build and verify

Use Rust 1.98.0 via rustup, Cargo, Python 3.9 or later, and a native C/C++ toolchain. The commands below target 64-bit x86 or ARM on Linux or macOS. The first Cargo invocation needs the locked crates in its cache or access to the package registry. For an offline build with a populated cache, set `CARGO_NET_OFFLINE=true`.

```sh
rustup toolchain install 1.98.0 --profile minimal
(cd prover/hashchain && cargo build --release --locked --features hw-sha,heap --bin background_sha256)
python3 -IB scripts/run.py --fixtures
python3 -IB scripts/run.py --n 1024
```

The fixture check verifies two saved final proofs for 16,384 hashes using the default profile and profile A1. The short run generates 11 publications. The Rust driver verifies each as it goes. The Python wrapper independently computes every published state and the schedule, checks the proof sizes and digests, and runs final verification in three fresh processes. If Cargo uses a custom target directory, pass `--binary PATH` to the wrapper.

On x86 CPUs with AVX-512F and AVX-512 IFMA, the optional cargo feature `avx512` adds packed kernels for the prover's hot loops: build with `--features hw-sha,heap,avx512`. It is off by default, and without it the crate compiles under `#![forbid(unsafe_code)]`. With it, one module (`prover/src/simd/avx512.rs`) uses unsafe intrinsics. The CPU is checked at run time, and the proofs are byte-identical either way. On an AWS m7i.4xlarge at 16,384 hashes, the feature made the cached prover 2.33 times and the low-memory prover 1.73 times faster (`results/followup/runs/ivc-followup-20261222f/avx-feature`). The main comparisons in the paper use the default build without this feature.

## Compare the cached and low-memory provers

```sh
python3 -IB scripts/run.py --n 16384 --save-all --out runs/cached
python3 -IB scripts/run.py --n 16384 --save-all --low-memory --out runs/low-memory
cmp runs/cached/final.bin runs/low-memory/final.bin
```

Use a new output directory for each run. Each contains the Rust output in `prover.json`, the final proof in `final.bin`, verification logs and `summary.json`. With `--save-all`, it also contains the individual proof files, whose concatenated SHA-256 digest the wrapper checks. The default is four Rayon workers. To produce one proof of the entire chain, run `python3 -IB scripts/one_proof.py --n 16384 --out runs/one-proof`. To pin a Linux run to four physical cores, prefix the command with `taskset -c 0-3` if that matches your CPU topology.

For the Table 1 comparison, repeat each configuration three times on an otherwise idle machine. Local times depend on the processor and clock rate. The wrapper reports peak live heap usage. The memory column of the paper uses peak process RSS from the measurement harness. The local wrapper does not collect hardware counters or change the CPU clock.

| `--profile` | Supported numbers of hashes | Schedule |
| --- | --- | --- |
| `native-paired-bcgm-g20` (default) | 1,024, 1,284, 4,096, 16,384, 65,536, 262,144 | Uncapped |
| `native-paired-bcgm-g20-cap8192` | Same six lengths | Cap at 8,192 hashes |
| `native-paired-bcgm-g20-cap4096` | Same six lengths | Cap at 4,096 hashes |
| `native-t128` (A1) | 1,284 and 16,384 | Uncapped, different parameters |

Use `--low-memory` for the prover that recomputes parts of the trace. Use `--bounded` to split large tasks across updates. The latter option is an empirical scheduling optimization. Both options preserve the proof bytes. At 262,144 hashes the uncapped cached prover used about 32 GiB in the experiment. Saving every publication for the longest capped runs can require more than 10 GB of disk space.

The table above lists the configurations with stored reference values in [expected.json](checks/expected.json). For the longer experiment in Section 8, the [follow-up harness](results/followup/ours_ivc.py) can run both provers with an interval cap of 8,192 hashes. This is a long benchmark. The first run supplies the reference digests in memory, and the harness checks each publication against an independent SHA-256 computation. On Linux, adjust `--cpus` to match the machine.

```sh
python3 -IB results/followup/ours_ivc.py --n 1048576 --no-reference --reps 1 --out runs/long
```

## Tests and source map

```sh
sh scripts/test.sh
PARITY=1 sh scripts/test.sh
```

The first command runs the Rust tests, verifies both fixtures, exercises both provers and checks the archived results. The second adds an independent C++17 fixture comparison for the core protocol. The optional benchmark of a large reference table is excluded from the normal Rust tests.

- [Driver and verifier](prover/hashchain/src/bin/background_sha256.rs) contain the installed parameters, proof encoding, execution loop and verification. The CLI computes the expected endpoint before starting the verifier timer. The verifier itself takes that endpoint as input.
- [Schedule](prover/hashchain/src/background.rs) defines the intervals that are ready for publication. [SHA-256 circuit](prover/hashchain/src/sha256_circuit/) contains the native representation and its tests.
- [Proof library](prover/src/) implements the arithmetic, commitments, openings and transcript.
- [Reference checks](checks/README.md) describe the stored fixtures, protocol arithmetic and cost estimates.
- [Comparison systems](baselines/README.md) covers Nova, Plonky2, Flock, RISC Zero and SP1, including toolchains, upstream revisions, third-party notices and setup limitations.

## Other experiments

- [Flock in the compiler](results/followup/README.md) includes complete prefix proofs, fresh verification and the results for longer chains.
- [Recursive Flock](baselines/flock/recursive/README.md) covers the original BLAKE3 chain, our SHA-256 port and [larger leaves](baselines/flock/recursive/big-leaf/README.md).
- [Lean Flock](baselines/flock/lean/README.md) includes two changes to reduce prover memory while preserving the proofs.

The [follow-up archive](results/followup/runs/) contains measurement logs and summaries. Large proof files are [listed by digest](results/followup/runs/omitted-binaries.sha256). The scripts support local experiments. Cloud provisioning and deployment scripts are excluded.

## Licence

Copyright (c) 2026 Ziyi Guan. Our code, data and documentation are licensed under either the [Apache License 2.0](LICENSE-APACHE) or the [MIT License](LICENSE-MIT), at your option. The supplement is part of the paper and is excluded from these licences.

Third-party material retains its own licence. The [vendored SHA-256 gadget](baselines/plonky2/vendor/) is under MIT OR Apache-2.0. The patches to Flock and the code copied from its recursion tower in [matched](baselines/flock/recursive/matched/) use Flock's MIT OR Apache-2.0 licence. The lean prover includes [changes by LayerZero Labs](baselines/flock/lean/README.md#licences-and-attribution).
