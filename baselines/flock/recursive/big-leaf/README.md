# Large leaves for Flock's SHA-256 recursion tower

The SHA-256 port of Flock's recursion tower (`../patches/sha256-tower.patch`, with 512-hash leaves; called *stage 1* below) runs unchanged at much larger leaves once the leaf's polynomial-commitment ladder is registered. Nothing in the tower's circuits is tied to 512 hashes: the first-level node's in-circuit verifier is generated from the leaf proof's own transcript, and upstream sized the fixed outer envelope to hold its own production leaf (2^19 BLAKE3 compressions, the same commitment size as 2^18 SHA-256 hashes). `patches/big-leaf.patch` adds three certified ladders, for leaves of 2^12, 2^14 and 2^16 hashes. Leaves of 2^17 and 2^18 hashes use ladders that upstream already registers.

On an AWS m7i.4xlarge, leaves of 2^12, 2^14, 2^16, 2^17 and 2^18 hashes prove, verify in a separate process, match `hashlib`, and reject all 25 tamper cases of stage 1. The root stays about 298 kB and verifies in 55–65 ms. The recursion costs about the same per node at every leaf size (0.65–0.81 s on average), so at equal total hashes the online time falls almost in proportion to the node count, K − 1, until the leaves themselves dominate. At 2^20 hashes the online prove takes 1,454 s with 512-hash leaves (2,047 nodes), 31.8 s with 2^16-hash leaves (15 nodes) and 20.6 s with 2^18-hash leaves (3 nodes). Larger leaves need a longer setup and more memory: with 2^16-hash leaves, setup takes 16.4 s and the prover peaks at 5.9 GiB.

Tables 2 and 7 of the paper report total prover time including setup. At 2^20 hashes the 512-hash result comes from a separate [stage 1 run](../../../../results/followup/runs/ivc-followup-20261222c/l20-sha-tower/) (1,414.17 s, or 23.6 minutes, and 6,164 MiB). The instrumented run in the table below took 1,463.60 s including setup. Both comparisons use the same [65,536-hash leaf run](../../../../results/followup/runs/ivc-followup-20261222c/big-leaf/main/) (48.89 s including setup).

## Files

| Path | What it is |
| --- | --- |
| `patches/big-leaf.patch` | Goes on top of `../patches/sha256-tower.patch` (SHA-256 `1364a631…`), applied to a `git archive` export of d5050a6 with `patch -p1` (`git apply --check` also accepts it). Two source files: three `AFFINE_LADDERS` entries in `flock-core/src/pcs/ligerito/affine.rs`, and per-phase wall times in `flock-prover/src/tower/driver.rs` (printed to stderr only when `TOWER_PHASE_TIMES` is set; no effect on proof bytes). It also adjusts one unit test, as its header explains. |
| `run_big_leaf.py` | The runner: `../run_sha_tower.py` extended with the leaf size. Same oracle (`hashlib`, and the pure-Python BLAKE3 tag of `../run.py`), same driver crate (`../sha_tower`, which takes `--hashes-per-leaf`), same 25 tamper cases, same measurement code. It adds the per-phase times, an identity check against a build with the stage 1 patch alone, `--extra-env`, and an optional RSS guard (`--rss-limit-gb`). |
| `ladders/` | The ladder certificates: `mk_ladder_toml.py` (writes the native levels of an affine ladder as the TOML that the upstream script reads), `certify.sh` (regenerates every `.toml` and `.out` here, byte for byte), and the script's output for every registered, new, rejected and extra ladder. |

## 1. What fixes the leaf size

Line numbers refer to the export with the stage 1 patch applied (`crates/flock-prover/src/tower/` unless another path is given). B is hashes per leaf, ν = log2 B.

| Item | Where | Depends on B? | How |
| --- | --- | --- | --- |
| Leaf circuit | `sha256_leaf.rs:163–181` (`build_sha256_chain_shape`) | Yes | One `Sha256Gate` slot of height 2^ν; B must be a power of two (assert at line 165). The circuit digest and the chain registry digest change with B. |
| Leaf statement | `sha256_leaf.rs` (`sha256_chain_vals`, `sha256_leaf_public`) | No | 8 words `[IV ×2, PAD ×2 \| h_start ×2 \| h_end ×2]` at every B. |
| Leaf commitment | `chain.rs:579–598` (`leaf_pcs_params`), `config.rs:17` (`pcs_batch_for`) | Yes | FastAffine at rate 1/2, m = `dense_m` = ν + 15, log_n = m − 7. The L0 interleave `initial_k` is the embedded Fast config's: 6, except 4 at m28 (B = 2^13) and 5 at m29 (B = 2^14) (`flock-core/src/pcs/ligerito.rs:605`). |
| **Leaf ladder (the only hard block)** | `flock-core/src/pcs/ligerito/affine.rs:207` (`AFFINE_LADDERS`), `chain.rs:602` (`assert_leaf_supported`) | Yes | A ladder must be registered for (Fast, log_n, initial_k), or the tower refuses before any work: "no affine ladder registered for (fast-affine, log_n=20, initial_k=6)" (seen for B = 2^10, 2^12, 2^14, 2^16 with the stage 1 build). Upstream registers log_n 17, 25, 26 only: B = 2^9, 2^17, 2^18. |
| First-level node's verifier of two leaf proofs | `fl_node.rs` (`ChildTape::new`, `emit_child_region`) | Yes, mildly | Generated from each leaf proof's transcript, so it follows the ladder (levels, queries, Merkle depths) and the sumcheck rounds. From B = 2^9 to 2^18 (table below), the BLAKE3 rows of the first child region grow from 6.6k to 12.0k, the public body from 1,758 to 1,882 words and the chain-lane block from 128 to 155 words; the affine chunk rows (`el902`) stay between 4.6k and 11.0k. The node still commits at the envelope's fixed size, so its prove time does not grow. |
| Envelope limits the FL must fit | `envelope.rs:304–375`, `fl_node.rs:843, 852`, `envelope.rs:258, 662` | Fixed | Every slot ≤ 2^14 rows (ν* = 14); the leaf's L0 Merkle depth ≤ `spread_w` = 21 (depth = log_n − initial_k + 1, so m ≤ 33 at initial_k 6); outer content ≤ 26 lanes; public body ≤ 3,382 words; the chain FL's lane block is pinned at 160 words (`ENV_ACC_CHAIN_WORDS`, `fl_node.rs:291`). Upstream's comments in `envelope.rs` size these for its largest members: the m33 BLAKE3 chain leaf (`spread_w`, and an m33 chain FL of 1,977 body words and 21.86 lanes) and the leanXMSS first-level node (body and lanes). Overshoot panics ("counts* overshoot", "chain-child ladder depth … exceeds the envelope spread width", "content lanes … exceed the lane pin"); none fired. |
| Affine slot layout | `affine_walk.rs:137–151` (`AffineEnvLayouts::of`) | Yes, at B ≥ 2^16 | `ladder_n` = deepest column count + 1 over the leaf and the outer ladders: 18 up to B = 2^14 (the outer's m29 ladder dominates), 19 at 2^16, 20 at 2^17, 21 at 2^18. It changes the residual-weights gate type, so the outer registry digest and the root size change (+16 bytes per step: 297,999 bytes up to B = 2^14, then 298,015, 298,031 and 298,047). Automatic. |
| Outer shapes | `config.rs:152` (`ENVELOPE_FLOOR_M` = 29), `config.rs:44–47` | No | First-level, base and spine nodes commit at m* = 29 under SlimAffine (Slim, 22, 5) at every B. That is why the root is about 298 kB and the per-node cost is about constant. |
| Geometry and statement | `verify.rs:334–340`, `driver.rs` (`discharge_with`), `envelope.rs` (`ENV_APP_WORDS`) | Yes | `n_blocks` must be a positive multiple of 2B; the span counter's base word is g^B (app word 9); the bundle carries B, and a bundle whose B differs from the key's is refused (`VkMismatch`, `verify.rs:390`). |
| Driver | `driver.rs:210` | Yes | K even and ≥ 4, so a root covers at least 4B hashes: 2^17-hash leaves cannot make a 2^18-hash root. |
| Setup and verification key | `driver.rs:136–143`, `verify.rs:154–156` | Yes | Both prove a six-leaf reference tower at B, so their time and memory grow with B (on the AWS host, key generation took 23.7 s and the verify process peaked at 8.5 GiB at B = 2^17, and 37.6 s and 14.6 GiB at 2^18; there is no serialized key). |
| Memory | | Yes | Peak RSS of a prove process on the AWS host: 3.6–3.9 GiB (2^12 and 2^14 hashes per leaf), 5.7–5.9 GiB (2^16), 9.0 GiB (2^17) and 14.8 GiB (2^18), against 4.2 GiB (K = 512) and 6.0 GiB (K = 2,048) for 512-hash leaves (section 4). |
| Hard-coded constants | `config.rs` (`DEV_BLOCKS` = 1024, tests only); `sha_tower` default `--hashes-per-leaf 512` | No | No other constant in the tower names a leaf size. |

The first-level node's envelope usage, from the census line that each prove prints (`[envelope rows live/target]`, first first-level node of the setup tower, AWS prove logs):

| B (hashes) | leaf m | BLAKE3 rows, `b3` / `b3b` (at most 16,384 each) | `el902` rows (at most 16,384) | public body (at most 3,382) | chain-lane block (at most 160) |
| ---: | ---: | --- | ---: | ---: | ---: |
| 512 | 24 | 6,633 / 6,208 | 8,508 | 1,758 | 128 |
| 4,096 | 27 | 8,457 / 8,008 | 7,108 | 1,807 | 137 |
| 16,384 | 29 | 8,689 / 8,224 | 5,094 | 1,858 | 143 |
| 65,536 | 31 | 10,641 / 10,160 | 7,730 | 1,863 | 149 |
| 131,072 | 32 | 11,090 / 10,601 | 11,028 | 1,866 | 152 |
| 262,144 | 33 | 11,967 / 11,470 | 4,640 | 1,882 | 155 |

The base and spine nodes are the same at every B (`b3` about 9.9k and 10.3k rows, public body 2,424–2,438 words), apart from the chain-lane block, which they copy.

## 2. Reachable sizes and their ladders

**Method.** A ladder is (base profile, log_n, initial_k) → (rates, fold grinding bits). Its levels are the native affine levels (`affine.rs` `level_shapes` over `native_ks` of the embedded split config of the same m; every recursive level folds 4 variables). `ladders/mk_ladder_toml.py` writes those levels, with the query counts of `affine_ladder` (128-bit query phase with 16 grinding bits, η = 0.02), as the TOML that upstream's `scripts/affine_fold_params.py` reads. The script is run at its defaults, which are the target of every registered entry: field 2^128, **per-round target 128 bits** (`--target 128`), `--max-m 40`:

```sh
cd big-leaf/ladders
python3 -I mk_ladder_toml.py ../../../upstream/crates/flock-core/configs/ligerito/m31_fast.toml 1,3,5,7 new-fast-24-6.toml
python3 -I ../../../upstream/scripts/affine_fold_params.py new-fast-24-6.toml > new-fast-24-6.out
sh certify.sh   # all of them
```

A ladder is certified when every fold round of every level has a valid Lemma 3.1 certificate (m, D, B); the fold bits are the per-level maxima of the script's "grind" column. **Check of the method:** it reproduces all four registered entries: (Fast, 17, 6) [1,5] → [4,5]; (Fast, 25, 6) [1,3,5,7] → [4,5,5,5]; (Fast, 26, 6) [1,3,5,7,9] → [4,5,5,5,6]; (Slim, 22, 5) [2,4,6,8] → [4,5,5,5].

**New entries** (rates rise by 2 per level as in the registered ladders; the last level is kept at 2^5–2^6 columns, as upstream does for the first-level node's in-circuit residual):

| Leaf B | m | (profile, log_n, initial_k) | native columns per level | rates (log 1/ρ) | fold bits | queries | worst round (log2 ε_round) | output file |
| ---: | ---: | --- | --- | --- | --- | --- | --- | --- |
| 4,096 | 27 | (Fast, 20, 6) | 14, 10, 6 | 1, 3, 6 | 4, 5, 5 | 244, 79, 41 | −123.09 (L2, round 4) | `alt-fast-20-6-1_3_6.out` |
| 16,384 | 29 | (Fast, 22, 5) | 17, 13, 9, 5 | 1, 3, 5, 7 | 4, 5, 5, 6 | 244, 79, 48, 36 | −122.96 (L3, round 4) | `new-fast-22-5.out` |
| 65,536 | 31 | (Fast, 24, 6) | 18, 14, 10, 6 | 1, 3, 5, 7 | 4, 5, 5, 5 | 244, 79, 48, 36 | −123.09 (L3, round 4) | `new-fast-24-6.out` |

For m27, rates [1, 3, 5] leave rounds 2–4 of the 2^6-column level without a certificate (`new-fast-20-6.out`), as upstream found for its m24 level of 2^7 columns at rate 1/8; rate 1/64 certifies at 5 bits (1/128 and 1/256 also do). A fourth level of 2^2 columns has no certificate at any rate tried. Compared with the registered entries, the new ones have the same L0 (rate 1/2, 4 bits), the same L1 (rate 1/8, 5 bits) and the same per-round margin (every round at or below −122.9, against −122.8 for the registered m33 fifth level).

**Status per size** (AWS host, section 3):

| B (hashes) | m | ladder | status | needs |
| ---: | ---: | --- | --- | --- |
| 512 | 24 | registered (Fast, 17, 6) | works; same root bytes as a build with the stage 1 patch alone | nothing |
| 1,024 | 25 | not registered | refused by the tower | ladder (Fast, 18, 6): certifies as [1,5] → [4,5] or [1,3,9] → [4,5,6] (`extra-*.out`); not registered |
| 2,048 | 26 | not registered | not run | (Fast, 19, 6) [1,3,7] → [4,5,6] certifies; not registered |
| **4,096** | 27 | **new** (Fast, 20, 6) | **works** | this patch |
| 8,192 | 28 | not registered | not run | (Fast, 21, 4) [1,3,5,7] → [4,5,5,6] certifies (m28's embedded initial_k is 4); not registered |
| **16,384** | 29 | **new** (Fast, 22, 5) | **works** | this patch |
| 32,768 | 30 | not registered | not run | (Fast, 23, 6) [1,3,5,7] → [4,5,5,6] certifies; not registered |
| **65,536** | 31 | **new** (Fast, 24, 6) | **works** | this patch |
| **131,072** | 32 | registered (Fast, 25, 6) | **works** | nothing (K ≥ 4, so 2^19 hashes or more) |
| **262,144** | 33 | registered (Fast, 26, 6) | **works**, at 4 leaves (2^20 hashes) with a 14.8 GiB prove peak | nothing (K ≥ 4, so 2^20 hashes or more) |
| 524,288 | 34 | not registered | not run | (Fast, 27, 6) [1,3,5,7,9] → [4,5,5,5,6] certifies, but the first-level node refuses an L0 Merkle depth of 22 > `spread_w` = 21: an envelope re-pin, which changes every outer circuit digest |

## 3. Checks

All on the AWS host (`results/followup/runs/ivc-followup-20261222c/big-leaf/`):

- **Prove and verify in separate processes**, for every configuration of section 4: each root verified under a freshly generated key, and the certified h_end equals `hashlib`'s at every count (for example `cff6a055…269f` at 16,384 hashes and `1116b981…eceb` at 2^20). The binary's own chain and tag agree with the Python oracle; the tag is `69975b04…1d55`.
- **Tamper:** all 25 stage 1 cases were rejected, and the honest bundle accepted, at K = 4 and K = 8 for leaves of 2^12, 2^14, 2^16 and 2^17 hashes (`main/tamper.json`) and at K = 4 for 2^18 (`leaf-2p18/tamper.json`).
- **Identity with stage 1:** a build with the stage 1 patch alone and this build each proved 512-hash leaves at K = 8; both bundles are `cbac2630…7067` (297,999 bytes; `main/identity.json`). The new ladders and the phase timer change no proof bytes of the existing shape.
- **Ladder certificates:** `ladders/certify.sh` regenerates every `.toml` and `.out` byte-identically.

## 4. Measurements at equal total hashes

One prove process and one verify process per configuration, on the AWS host, pinned to CPUs 0–3 with four Rayon workers. *Setup* is `TowerProver::setup`, which proves a six-leaf reference tower at B. *Online prove* excludes setup; *prove process* is the wall time of the whole process, setup included. *Per leaf* is the median over the leaves and *per node* the mean over the nodes. *Key generation* is the verifier's, in its own process, and *verify* is `verify_root_bytes` on the serialized bundle after it. Peaks come from `wait4`.

| Total hashes | Hashes per leaf | Leaves K | Nodes | Setup (s) | Online prove (s) | Prove process (s) | Leaves, sum (s) | Per leaf (ms) | Nodes, sum (s) | Per node (ms) | Prove peak (GiB) | Key generation (s) | Verify (ms) | Verify peak (GiB) | Root (bytes) | Folder |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 262,144 | 512 | 512 | 511 | 8.47 | 348.72 | 357.66 | 18.37 | 35.9 | 329.79 | 645 | 4.23 | 8.45 | 57.7 | 3.25 | 297,999 | `leaf-512` |
| 262,144 | 4,096 | 64 | 63 | 8.93 | 49.96 | 59.30 | 5.79 | 90.7 | 44.07 | 699 | 3.55 | 8.99 | 58.9 | 3.25 | 297,999 | `main` |
| 262,144 | 16,384 | 16 | 15 | 10.33 | 15.61 | 26.36 | 4.78 | 298.0 | 10.77 | 718 | 3.66 | 10.37 | 59.7 | 3.52 | 297,999 | `main` |
| 262,144 | 65,536 | 4 | 3 | 16.11 | 6.88 | 23.42 | 4.64 | 1,156.2 | 2.17 | 722 | 5.73 | 15.86 | 55.2 | 5.35 | 298,015 | `main` |
| 1,048,576 | 512 | 2,048 | 2,047 | 8.57 | 1,454.24 | 1,463.60 | 78.29 | 38.1 | 1,373.71 | 671 | 6.04 | 8.53 | 59.5 | 3.24 | 297,999 | `leaf-512-2p20` |
| 1,048,576 | 4,096 | 256 | 255 | 8.77 | 199.00 | 208.42 | 22.95 | 89.8 | 175.66 | 689 | 3.87 | 8.90 | 58.7 | 3.23 | 297,999 | `main` |
| 1,048,576 | 16,384 | 64 | 63 | 10.28 | 63.64 | 74.54 | 19.08 | 296.2 | 44.37 | 704 | 3.86 | 10.38 | 59.3 | 3.50 | 297,999 | `main` |
| 1,048,576 | 65,536 | 16 | 15 | 16.42 | 31.78 | 48.89 | 20.00 | 1,251.4 | 11.62 | 775 | 5.87 | 16.52 | 62.1 | 5.37 | 298,015 | `main` |
| 1,048,576 | 131,072 | 8 | 7 | 23.67 | 24.74 | 49.16 | 18.86 | 2,348.8 | 5.68 | 812 | 8.98 | 23.74 | 64.3 | 8.54 | 298,031 | `main` |
| 1,048,576 | 262,144 | 4 | 3 | 37.45 | 20.58 | 58.85 | 17.88 | 4,476.0 | 2.43 | 809 | 14.78 | 37.60 | 64.9 | 14.61 | 298,047 | `leaf-2p18` |

**Reading.**

- **The per-node cost hardly depends on the leaf size**: 0.65–0.81 s on average at every B, because every node commits at the fixed m* = 29 envelope. It rises a little with B: the first-level node, whose in-circuit verifier follows the leaf proof (section 1), takes a median 0.57–0.60 s with 512-hash leaves and 0.84 s with 2^18-hash leaves.
- **So the online time falls with the node count.** At 2^18 hashes: 348.7 s with 512-hash leaves (511 nodes, 329.8 s of them in nodes), 50.0 s with 2^12 (63 nodes), 15.6 s with 2^14 (15) and 6.9 s with 2^16 (3), 51 times less than with 512. At 2^20: 1,454.2 s (512), 199.0 s (2^12), 63.6 s (2^14), 31.8 s (2^16), 24.7 s (2^17) and 20.6 s (2^18).
- **The leaves become the cost.** A leaf takes 36–38 ms at 512 hashes, 90 ms at 2^12, 0.30 s at 2^14, 1.2–1.3 s at 2^16, 2.3 s at 2^17 and 4.5 s at 2^18, so the cost per hash falls from about 70 µs to about 17–19 µs. At 2^20 the leaves take 18.9 s of the 24.7 s with 2^17-hash leaves and 17.9 s of the 20.6 s with 2^18.
- **Setup grows with the leaf**, since it proves a reference tower at B: 8.5–8.9 s up to 2^12 hashes per leaf, 10.3 s at 2^14, 16.1–16.4 s at 2^16, 23.7 s at 2^17 and 37.5 s at 2^18. With setup, the prove process at 2^20 takes 48.9 s with 2^16-hash leaves, 49.2 s with 2^17 and 58.9 s with 2^18.
- **Memory is set mostly by the leaf**: a prove peak of 3.6–3.9 GiB with 2^12- or 2^14-hash leaves, 5.7–5.9 GiB at 2^16, 9.0 GiB at 2^17 and 14.8 GiB at 2^18. It grows a little with K; for 512-hash leaves it is 4.2 GiB at K = 512 and 6.0 GiB at K = 2,048. The verifier's process needs about as much as the prover at the same B (3.2–3.5 GiB up to 2^14, 5.4 GiB at 2^16, 8.5 GiB at 2^17, 14.6 GiB at 2^18), since its key is a proved six-leaf tower.
- **Proof and verification are about constant**: a root of 297,999–298,047 bytes and 55–65 ms to verify, at every size.

## 5. Commands

Run these commands from `baselines/flock/recursive` after installing the [requirements](../README.md) for [run_sha_tower.py](../run_sha_tower.py). `WORK` is a scratch directory. Proof files stay there, and only their sizes and SHA-256 digests are kept. Each `B:K` pair gives the number of hashes per leaf and the number of leaves. `--skip-build` reuses the binaries that the first call built in `WORK`.

```sh
export RUSTUP_TOOLCHAIN=1.100.1
L="AWS m7i.4xlarge, RAYON_NUM_THREADS=4, taskset -c 0-3"
python3 -I big-leaf/run_big_leaf.py --out OUT/main --work WORK \
    --runs 4096:64 16384:16 65536:4 4096:256 16384:64 65536:16 131072:8 --reps 1 --threads 4 --taskset 0-3 \
    --tamper 4096:4 4096:8 16384:4 16384:8 65536:4 65536:8 131072:4 131072:8 --identity --jobs 8 --label "$L"
python3 -I big-leaf/run_big_leaf.py --skip-build --out OUT/leaf-2p18 --work WORK --runs 262144:4 --reps 1 \
    --threads 4 --taskset 0-3 --tamper 262144:4 --label "$L"
python3 -I big-leaf/run_big_leaf.py --skip-build --out OUT/leaf-512 --work WORK --runs 512:512 --reps 1 \
    --threads 4 --taskset 0-3 --label "$L"
python3 -I big-leaf/run_big_leaf.py --skip-build --out OUT/leaf-512-2p20 --work WORK --runs 512:2048 --reps 1 \
    --threads 4 --taskset 0-3 --label "$L"
```

Each prove and each verify runs in its own process. The runner refuses an existing output directory and exits non-zero if any check fails: a prove or verify process failing, an h_end differing from `hashlib`, a tamper case accepted, or the identity check failing. It checks that `../patches/sha256-tower.patch` is the stage 1 patch that `big-leaf.patch` was written against. The four calls took 49 minutes on the AWS host.

## 6. Limitations

- **The new ladders.** Each round is certified by upstream's `scripts/affine_fold_params.py` at upstream's target, by a method that reproduces upstream's four registered entries, so their security rests on the analysis that script implements (its Lemma 3.1). The rate schedule for m27, [1, 3, 6], departs from the +2 pattern of the registered ladders. The query counts come from `affine_ladder` unchanged.
- **One run per configuration.** Every number in section 4 comes from one prove process and one verify process.
- **The verifier's key** is a proved six-leaf tower at B, generated in the verifier's process: 23.7 s and 8.5 GiB at 2^17 hashes per leaf, 37.6 s and 14.6 GiB at 2^18. Verification itself stays at 55–65 ms.
- **Leaves of 2^19 hashes or more** need an envelope change (section 2).
- **BLAKE3 control.** The control of `../run_sha_tower.py --blake3-control` was not rerun with this patch. The patch changes no shape that the BLAKE3 tower uses (its leaf is (Fast, 17, 6), its outer nodes (Slim, 22, 5)) and adds no code path outside the timer.
- **Only the leaf size changes.** The tower still keeps one final root and gives no proof at intermediate points (`../README.md`), and K must still be even and at least 4, so a root covers at least 4B hashes.
