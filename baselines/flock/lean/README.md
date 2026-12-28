# Lean Flock prover: two prover-only memory patches

This separate experiment measures two prover-only patches to Flock at `d5050a6baaccec3270c0609dd74c9f8d75dd5f24`. They leave the verifier, proof format, transcript and parameters unchanged. Every proof and publication we tested on the AWS host matched the unpatched build byte for byte.

The paper's Table 8 uses unpatched Flock. Its **Once** column at 2^20 hashes comes from [l20-flock-single](../../../results/followup/runs/ivc-followup-20261222c/l20-flock-single/) (20.8 s). The unpatched comparison here comes from [lean-flock](../../../results/followup/runs/ivc-followup-20261222c/lean-flock/) (20.01 s for the same task).


| variant | patches (applied with `patch -p1` to an export of d5050a6) |
|---|---|
| base | none (upstream) |
| codeword | `patches/codeword-tree-only.patch` |
| zerocheck | `patches/zerocheck-nomat.patch` |
| both | `codeword-tree-only.patch`, then `zerocheck-nomat.patch` |

With both patches, one proof of 2^20 hashes peaks at 22,764 MiB instead of 42,206 MiB (×0.54) and takes 12% longer (22.47 s against 20.01 s). The zerocheck patch alone gives ×0.69 at no measurable cost in time.

The driver is our `compiler/chain`, unchanged: `driver/chain/` is a copy of `../compiler/chain/` (SHA-256s in `SHA256SUMS`). The step builds it against each patched export by pointing its three path dependencies there.

## What each patch changes

### codeword: never store the level-0 codeword (`codeword-tree-only.patch`)

Our driver's union circuit always commits in the lane-major layout: `UnionInstance::commit_lanes` always returns `Some(t)`, with 50 of 64 lanes for SHA-256. Upstream keeps the whole rate-1/2 codeword (t × 2D words) from the commit to the end of the opening. That is 6.25 GiB at 2^20 SHA-256, or 1.56 GiB at 2^18.

With this patch the commitment keeps only its Merkle tree, and the tree's leaves are hashed half a coset at a time. The scratch buffer for that is a quarter of the codeword. At the opening, the half-cosets that hold queried rows are encoded again from the committed stack `q`, and only the subtrees that contain a query are transformed. The statistics-ladder level-0 open (the merged transport's inner open) keeps `q` until those rows are rebuilt. Upstream recycles `q` right after the lane folds instead. The commitment, the tree, the opened rows and therefore every proof byte are unchanged.

- **Provenance.** The tree-only machinery comes from LayerZero-Labs/nullstar, commit `dc9b4942992c6928fee1c070b0f29a86042e6918` (2026-12-21), file `third-party/flock-d5050a6b/fork.diff` (SHA-256 `c3b84b34…f1123`), a patch against the same Flock commit, merged in nullstar pull request #88. We took 31 of its hunks, listed in `third-party/nullstar/tree-only-hunks.txt` (file and old start line) and given in full in `third-party/nullstar/tree-only-hunks.diff`. Those hunks cover:
  - `OpeningRows` and `MixedOpeningData`;
  - `encode_half`, `commit_tree_only` and `regenerate_rows`;
  - `AdditiveNttF128::transform_queries`, with `sub_block`/`offsets` compiled on every target;
  - the opener plumbing in `ligerito.rs` and `extension.rs`;
  - `fused_fold2_msg_base` releasing the basis before it allocates the folded witness;
  - `SumcheckProver256` holding its first witness in an `Arc`.
- **Hunks left out.** We dropped every fork.diff hunk that changes the transcript or the verifier, or that we do not need:
  - the out-of-domain draw order (prover and verifier);
  - the single-claim γ = 1 rule (prover and verifier);
  - the factored EqPoint claims;
  - `split_basis_initialized` (verifier);
  - the Keccak lane products;
  - `refresh_diagnostics`;
  - a comment edit;
  - the workspace `Cargo.toml`.
- **Our extension, marked `LEAN PATCH` in the source.** nullstar's `commit_tree_only` asserts that the layout is not lane-major, and its opener rebuilds rows only on the non-statistics path, so it could not serve our driver. We added:
  - a lane-major message grid: the first butterfly is read straight from `q[l·D + p]`, with no transposed copy;
  - `commit_lane_major_tree_only`;
  - `open_batch_merged` accepting `MixedOpeningData`;
  - `init_phase_statistics(keep_witness)`;
  - in `flock-prover/src/prover.rs`, the tree-only commit for every lane-major, non-affine profile. The affine profile keeps upstream's stored codeword.

### zerocheck: no stored round-2 tables, and free `a`/`b` after their last read (`zerocheck-nomat.patch`)

**The route our proofs take.** The union's boolean padding spec has two runs, so the zerocheck takes upstream's sparse ("support-proportional") route on every architecture. Upstream's aarch64-only memory-saving routes (compact-K and the round-2 lookahead) need a single-run spec and are never used for our proofs, so enabling them on x86 would change nothing here. Their code does have portable scalar arms.

On the sparse route, round 2 stores its two folded tables over the live span. For SHA-256 that span is about 76% of the padded domain, about 2 × 6.1 GiB at 2^20. The first tail round then writes tables half that size. The packed constraint vectors `a` and `b` (2 × 4 GiB at 2^20) stay allocated until after the boolean PIOP, and then go to the scratch pool, where they stay resident.

The patch makes three changes:
1. **Round 2 stores nothing.** It runs the same live-pair tasks and the same `fold_pair_run` kernels (NEON and AVX-512 arms included), each task folding into scratch that is thrown away. Only the messages are kept (`uni_skip_round_pair_runs_sparse_nomat`).
2. **The first tail round reads the packed rows.** It takes the round-2 values straight from the packed rows: `UniSkipFoldTable::fold_one_row(row y)` for each live position, and zero for each dead one (`fold_and_round_pair_sparse_from_packed_into`). It then writes the round-3 tables exactly as upstream does. This is the value the stored table held, because `fold_pair_run` stores exactly `fold(row y)` and its SIMD arms are documented as bit-identical to `fold_one_row`. The round is peeled out of the tail loop.
3. **`a` and `b` are freed after that round.** The RS zerocheck takes ownership of them (`prove_packed_padded_capture_s_hat_v_c_with_grinding_owned`) and frees them after that round, their last read, instead of after the PIOP. `prover.rs` hands them over through a `Mutex<Option<…>>`. The aarch64-only AG flavour still borrows them, and buffers it did not take go back to the pool as before.

The patch is gated on `n_mlv ≥ 10`, which holds for every circuit here (2^25 bits and up); below that, upstream's code runs. It is our own code. The idea follows the "no-materialize" round 2 of the Flock Challenge provers (Layr-Labs/flock-challenge-multi at `e019293e7526d87ae2acd2d54dc48a35d3a604ce`, `crates/flock-core/src/zerocheck.rs`), from which we took no code: that route is BLAKE3-specific and based on an older upstream commit.

### Optional: zerocheck4 (`patches/optional/zerocheck-nomat-round4.patch`, not measured by default)

This is an alternative to `zerocheck-nomat.patch`, applied to d5050a6 instead of it, not on top of it. It goes one round further and gates on `n_mlv ≥ 11`:
- round 3 also stores nothing; only its message is formed from the packed rows (`round_pair_sparse_from_packed_message`);
- the first stored tables are round 4's, a quarter of round 2's. They are written by `fold2_and_round_pair_sparse_from_packed_into`, which re-derives each round-3 value as `a2(2y) + ρ·(a2(2y+1) + a2(2y))` from the packed rows.

The extra cost is a second pass of scalar `fold_one_row` over the packed rows. This variant is not part of the measured configuration and was not run on the AWS host. The step measures it with `LEAN_VARIANTS="base codeword zerocheck both zerocheck4 both4"`, which adds about 5 minutes per extra variant, after its byte-identity check.

### both

Both patches applied in the order above. Apart from `flock-prover/src/prover.rs`, which both patches edit in different places, they touch different files. They apply with `--fuzz=0`.

## Results on AWS

`results/followup/runs/ivc-followup-20261222c/lean-flock/`, from `aws-step.sh` on an m7i.4xlarge (Intel Xeon Platinum 8488C, Ubuntu 24.04, Rust 1.100.1, every build with `-C target-cpu=native`).

**Byte identity.** Every variant's outputs equal the base build's byte for byte, and the base binary, which is upstream's verifier, accepted every output of every variant in a new process. Each hash below is the SHA-256 of `proof.bin`, or for `final` of the release file; the statement files (`proof.json`) are identical too (`identity/`):

| run | SHA-256 of the output (base = codeword = zerocheck = both) |
|---|---|
| prove --n 1024 | `9e95c82c9e4153bc906676741e052efa4a10dc07d863ea9ea9ea5eb2aa07972f` |
| prove --n 4096 | `92986cbaafe3bab3f1f86c09d8fb4cbeed2463a04f23219a7d1af303ead7a5e1` |
| prove --n 16384 | `adb89e093ff009deab8ca8979a445de53010a95d2da2dab77b4356546b360108` |
| prove --n 65536 | `4519920a0fb9f7d0b74f6beb352421afcc3ac6a173fc34d4f14c7b55522c6240` |
| final --n 262144 --every 100 --min-hashes 4096: `pfx-2622.bin` | `616028a3a1aedd4d8b5bfafa9649106a4cd0f9b900bf8e17112cca1a222ead5e` |
| … its 6 interval proofs, concatenated | `5704b8c36b079b91b5d3512629fd7f0dfcb04d9c0eca965689b4b517964e6b40` |

The outputs of the measurements below were also identical across variants in every run: `84625c7f…` (prove at 2^18), `4cc4c718…` (prove at 2^20), and releases of 8, 14 and 42 interval proofs for `final` at 2^20 (`results.csv`).

**Time and memory.** Medians of 3 runs, pinned to CPUs 0–3 with four Rayon workers, the order of configurations and variants reversed in the second run. *Peak* is the driver's `mem_end.process_peak_mib`; *wall* is GNU time's elapsed time of the process; *ms* is the driver's `prove_ms` or `released_ms`. `final --n 1048576 --every 100 --min-hashes 4096 --max-hashes M` proves only the intervals of the last release of our compiler's schedule, with intervals of at most M hashes (M = 0: no limit).

| configuration | variant | peak (MiB) | × base | wall (s) | × base | ms |
|---|---|---:|---:|---:|---:|---:|
| prove --n 262144 | base | 11,022 | 1.000 | 5.73 | 1.000 | 4,334 |
| | codeword | 9,422 | 0.855 | 6.34 | 1.106 | 5,023 |
| | zerocheck | 7,813 | 0.709 | 5.71 | 0.997 | 4,325 |
| | both | 6,249 | 0.567 | 6.34 | 1.106 | 4,983 |
| prove --n 1048576 | base | 42,206 | 1.000 | 20.01 | 1.000 | 17,473 |
| | codeword | 35,958 | 0.852 | 22.36 | 1.117 | 19,909 |
| | zerocheck | 29,085 | 0.689 | 20.06 | 1.002 | 17,429 |
| | both | 22,764 | 0.539 | 22.47 | 1.123 | 20,014 |
| final, M = 0 (8 proofs) | base | 21,048 | 1.000 | 21.75 | 1.000 | 21,415 |
| | codeword | 16,645 | 0.791 | 24.29 | 1.117 | 24,081 |
| | zerocheck | 16,020 | 0.761 | 21.70 | 0.998 | 21,528 |
| | both | 12,290 | 0.584 | 24.20 | 1.113 | 24,041 |
| final, M = 102,400 (14 proofs) | base | 6,288 | 1.000 | 20.89 | 1.000 | 20,720 |
| | codeword | 5,010 | 0.797 | 24.36 | 1.166 | 24,254 |
| | zerocheck | 4,875 | 0.775 | 20.61 | 0.987 | 20,448 |
| | both | 3,826 | 0.608 | 23.62 | 1.131 | 23,524 |
| final, M = 25,600 (42 proofs) | base | 2,069 | 1.000 | 22.36 | 1.000 | 22,242 |
| | codeword | 1,743 | 0.843 | 25.06 | 1.121 | 24,963 |
| | zerocheck | 1,721 | 0.832 | 21.69 | 0.970 | 21,589 |
| | both | 1,454 | 0.703 | 24.24 | 1.084 | 24,158 |

- **The zerocheck patch is free in time** (×0.97–1.00 of base's wall time) and cuts the peak by 17–31%.
- **The codeword patch costs 11–17% of the time**: its commit hashes the tree half a coset at a time, and its opening encodes the queried half-cosets again. It cuts the peak by 15–21%.
- **Together** they cut the peak by 30–46% for 8–13% more time. The saving is largest for one proof of 2^20 hashes (×0.54).

## The AWS step (`aws-step.sh`)

1. **Build the package and note its hash**, from the repository's top folder:
   ```sh
   tar -czf lean-pkg.tar.gz -C baselines/flock lean
   sha256sum lean-pkg.tar.gz
   ```
   The step accepts either layout, with or without the top folder `lean/`.
2. **Copy it to the instance** as `$HOME/lean-pkg.tar.gz`. Give the step the hash as `LEAN_PKG_SHA256`, or write it over the placeholder `@LEAN_PKG_SHA256@` in the copy that you run. The step stops if the hash is missing or wrong.
3. **Run it** with `sh -eu` and `OUT` set. `LEAN_ART` names this repository's checkout on the instance (default `$HOME/art/ivc-rom-artifact`, its path on the AWS host of the measured run); its `baselines/flock/upstream` must be a clean Flock checkout at d5050a6. The builds run offline (`CARGO_NET_OFFLINE=true`), so the crates of `driver/chain/Cargo.lock` must already be in the cargo cache, for example from `../build.sh`.

What the step does:
- **Checks:**
  - the package's hash and its `SHA256SUMS`;
  - that the Flock checkout is clean and at d5050a6, read-only (`git archive`, and `git status` with `GIT_OPTIONAL_LOCKS=0`);
  - whether the checkout's `compiler/chain` equals the packaged driver. It only reports this; it uses the packaged copy either way.
- **Builds:** four exports, patched, built in parallel with `RUSTFLAGS="-C target-cpu=native" RUSTUP_TOOLCHAIN=1.100.1 --locked` into separate target directories.
- **Byte-identity check:** prove at 2^10, 2^12, 2^14 and 2^16, plus `final --n 262144 --every 100 --min-hashes 4096`, for every variant against base. Every output is verified by the base binary. A variant that changes a byte is reported and is not measured.
- **Measurements:** pinned with `taskset -c 0-3` and `RAYON_NUM_THREADS=4`, 3 runs each, with the order of configurations and variants reversed in run 2:
  - `prove --n 262144`;
  - `prove --n 1048576`;
  - `final --n 1048576 --every 100 --min-hashes 4096 --max-hashes M` for M = 0, 102400 and 25600.
- **Recorded per run:**
  - GNU time's wall clock;
  - `mem_end.process_peak_mib`;
  - `prove_ms` or `released_ms`;
  - the number of proofs;
  - the output's size and SHA-256;
  - a verification by the base binary in a new process.

  Outputs are deleted after hashing.
- **Results:** `summary.txt`, `medians.txt` (medians and ratios to base, plus a check that the outputs are identical across variants for every configuration and run), `results.csv`, `identity/`, `build-*.log`, `binaries.sha256`, `source-*.sha256`, `env.txt`.
- **Running time:** 24 minutes on the m7i.4xlarge: builds 2, identity checks 1, measurements 21.

## The imported code

- **The shipped patches add** no dependency, no build script, and no change to any `Cargo.toml` or `Cargo.lock` (builds use `--locked`); no file, environment, process, network or thread APIs; and two `unsafe` blocks, both viewing an `F128` slice as bytes, as upstream does next to them. The new one in `zerocheck.rs` returns a slice tied to its buffer's borrow, so the buffer cannot be freed while the slice is in use.
- **The verifier.** No verifier code is changed. Every fork.diff hunk inside a verifier was left out, and on AWS every output was verified by the unpatched base binary.

## Licences and attribution

- **Flock** is © 2026 Succinct Labs, Benedikt Bunz and William Wang, licensed MIT OR Apache-2.0. Its licence texts ship with the upstream tree the patches apply to. Copies are in `third-party/nullstar/flock-LICENSE-MIT` and `flock-LICENSE-APACHE`.
- **The nullstar hunks** are LayerZero Labs' changes to Flock. nullstar states that third-party code keeps its own licence, so these changes are under Flock's MIT OR Apache-2.0. The hunks keep nullstar's `NULLSTAR FORK` markers and its header line "Modified by LayerZero Labs in 2026 (from Flock); see third-party/flock-d5050a6b/MODIFICATIONS.md". That file is in `third-party/nullstar/flock-d5050a6b-MODIFICATIONS.md`, next to nullstar's own `LICENSE-MIT` (copyright a16z, Microsoft Corporation and LayerZero Labs) and `LICENSE-APACHE` (copyright a16z), as nullstar ships them.
- **Our changes** are marked `LEAN PATCH` in every file they touch, as Apache-2.0 §4(b) requires of modified files. The files they modify are under MIT OR Apache-2.0.

## Files

- `README.md` (this file)
- `aws-step.sh`: the AWS step
- `patches/codeword-tree-only.patch` and `patches/zerocheck-nomat.patch`: unified diffs against d5050a6 (`a/` and `b/` paths, for `patch -p1`)
- `patches/optional/zerocheck-nomat-round4.patch`: the optional alternative to the zerocheck patch
- `driver/chain/`: our driver, an unchanged copy of `../compiler/chain/`
- `third-party/nullstar/`: provenance and licences of the imported hunks
- `SHA256SUMS`: every file except itself

## Limitations

- **Paths our driver never uses** are untested:
  - element (large-field) tables;
  - the `FreshZeroed` witness-buffer mode;
  - affine profiles, where the patch keeps upstream's stored codeword;
  - circuits below 2^25 bits.
- **Freed buffers.** `a`, `b` and the codeword scratch are freed instead of pooled, so in a process that proves several intervals the next proof faults fresh pages. In the `final` runs above, with 8 to 42 proofs per process, both patches together cost 8–13% more time, about as much as for one proof (11–12%).
- **Further savings, not implemented:** SIMD row folds in the from-packed kernels, which would cut the cost of the round-4 variant; building the lincheck stripes (a transposed copy of `z`, 4 GiB at 2^20) after the zerocheck instead of during witness generation; deriving `a` and `b` on the fly from `z`.
