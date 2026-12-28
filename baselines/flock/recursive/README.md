# Flock's recursion tower

This directory runs Flock's recursion tower at the pinned revision `d5050a6baaccec3270c0609dd74c9f8d75dd5f24` (`../upstream`) on two chains:

- **BLAKE3.** The unmodified tower on its own BLAKE3 compression chain, through upstream's `tower` example and a crate that drives the tower's public API.
- **SHA-256.** A port of the tower to the paper's chain. The chain starts at 32 zero bytes, and each step is one SHA-256 compression of the previous 32 bytes with standard padding. The port is a patch to the tower module, `patches/sha256-tower.patch`, with leaves of 512 hashes. [`big-leaf/`](big-leaf/README.md) extends it to leaves of up to 2^18 hashes.

The tower proves a whole chain and keeps one final root. It gives no proof at intermediate points. The upstream checkout is never modified. Patched builds apply a patch to a `git archive` export in a scratch directory. Unpatched builds go to `target-native/`.

## Files

| Path | What it does |
| --- | --- |
| `run.py` | Runs the unmodified upstream example `tower K 1024 chain128 verify` and the matched-leaves comparison. It checks every boundary state against a pure-Python BLAKE3, probes the tower's refusals and runs the tamper tests. Each process runs under `/usr/bin/time`. |
| `matched/` | Crate `flock-tower-matched`. The main binary drives the tower through its public API (`tower-prove`, `tower-verify`) and proves the same leaves without aggregating them (`leaves-prove`, `leaves-verify`). The binary `sha_leaf` proves one SHA-256 chain leaf under the tower's leaf settings. |
| `run_sha_leaf.py` | Runs `sha_leaf` for several leaf sizes, with a BLAKE3 leaf in the same session. |
| `patches/sha256-tower.patch` | The SHA-256 port, `TowerConfig::Sha256Chain128`. |
| `sha_tower/` | Crate `flock-sha-tower`. `native` prints the chain's end and the tag. `prove --leaves K` writes `root.bin`. `verify --file root.bin` checks it, and `--tamper` adds 25 negative cases. |
| `run_sha_tower.py` | Exports the pinned revision, applies the patch and builds `sha_tower/`. It checks the binary's chain and tag against `hashlib` and a pure-Python BLAKE3, then runs one prove process and one fresh verify process per repetition, and the tamper cases. |
| `big-leaf/` | Larger SHA-256 leaves, up to 2^18 hashes: three new commitment ladders and a runner. |

## Commands

The runs used Ubuntu 24.04 on an m7i.4xlarge with Rust 1.100.1 and a clean d5050a6 checkout in `../upstream`. Run these from this directory. `WORK` is a scratch directory. Proof files stay there, and only their sizes and SHA-256 digests are kept. `run.py --build` builds the upstream example and `matched/` into `target-native/` first.

```sh
export RAYON_NUM_THREADS=4
# The unmodified BLAKE3 tower over leaves of 1,024 compressions.
taskset -c 0-3 python3 -I run.py --build --out OUT/tower --work WORK/tower --leaves 4 6 8 16 --reps 3
taskset -c 0-3 python3 -I run.py --out OUT/tower-64 --work WORK/tower-64 --leaves 64 --reps 3 \
    --skip probes checked ladders
taskset -c 0-3 python3 -I run_sha_leaf.py --out OUT/sha-leaf --work WORK/sha-leaf

# The SHA-256 tower with 512-hash leaves.
export RUSTUP_TOOLCHAIN=1.100.1
L="AWS m7i.4xlarge, RAYON_NUM_THREADS=4, taskset -c 0-3"
python3 -I run_sha_tower.py --out OUT/sha-tower --work WORK/sha-tower --leaves 8 32 --reps 3 --threads 4 \
    --taskset 0-3 --tamper-at 8 --blake3-control --label "$L"
python3 -I run_sha_tower.py --skip-build --out OUT/sha-tower-k128 --work WORK/sha-tower --leaves 128 --reps 3 \
    --tamper-at 0 --threads 4 --taskset 0-3 --label "$L"
python3 -I run_sha_tower.py --out OUT/sha-tower-long --work WORK/sha-tower --leaves 512 2048 --reps 1 --threads 4 \
    --taskset 0-3 --tamper-at 0 --label "$L"
```

The runners refuse an existing output directory. They exit non-zero if any check fails. `run_sha_tower.py` needs Python 3.9 or later, git, tar, `patch` (or `git apply`), `taskset` and `/usr/bin/time` (Ubuntu package `time`). Its crates are those of `matched/Cargo.lock`.

## The SHA-256 port

`patches/sha256-tower.patch` changes seven files under `crates/flock-prover/src/tower/`. One of them, `sha256_leaf.rs`, is new. The patch leaves the BLAKE3 tower unchanged. It adds `TowerConfig::Sha256Chain128`:

- **Leaf** (`sha256_leaf.rs`, `chain.rs`). A `Sha256Gate` over Flock's SHA-256 block R1CS, and a chain shape in which gate i maps [IV, h_i, padding] to h_{i+1}. The leaf's eight public words are [IV ×2, padding ×2 (fixed publics) | h_start ×2 | h_end ×2]. A 512-hash leaf is committed at m = 24 on the registered (Fast, 17, 6) ladder. It is proved like the BLAKE3 leaf: FastAffine at rate 1/2, with the RS zerocheck on x86.
- **First-level node** (`fl_node.rs`). The in-circuit leaf verifier uses the config's leaf R1CS. A new application arm, `FlApp::Sha256Span`, checks adjacency over two words per seam and computes the tag.
- **Tag.** The tower carries 64-byte states. For SHA-256, words 0–7 are the digest's eight big-endian words and words 8–15 are the tag, the BLAKE3 hash of IV ‖ padding as 16 little-endian 32-bit words, 64 bytes (`69975b04…1d55`). Each first-level node copy-constrains every child's IV and padding words to child 0's and computes the tag in-circuit. Node adjacency copies it up to the root.
- **Driver and verifier** (`driver.rs`, `verify.rs`, `config.rs`). These hold the zero state, the leaf R1CS of the root discharge and the tag check in `discharge_with`, which refuses a SHA-256 statement whose upper halves are not the expected tag. The bundle's config tag selects the verification key, so the SHA-256 key refuses a bundle of the BLAKE3 tower.

`sha_tower/Cargo.lock` is `matched/Cargo.lock` with the package renamed, so the port uses no new crates. The SHA-256 first-level node fits the pinned outer envelope: every table fits in 2^14 rows, and the outer registry is unchanged.

**Checks.** Every root's h_end equals `hashlib`'s iterated SHA-256, for example `cff6a055…269f` at 16,384 hashes. Each root is verified in a separate process, from the bundle bytes, under a freshly generated verification key. The 25 tamper cases cover:

- a flipped h_start, h_end or tag word;
- a tag computed from a wrong IV or padding word;
- the count off by one leaf pair, or by one;
- a changed leaf-size or config tag;
- a changed root public word;
- a flipped proof byte or a truncated bundle;
- an honest bundle against a wrong claimed h_end or count.

On the AWS host all 25 were rejected at K = 8 and the honest bundle was accepted. As a control, `flock-tower-matched` built from the patched export proves a BLAKE3 root byte-identical to the clean build's, under the same verification-key fingerprint, and each build's verifier accepts both roots.

## What the tower supports at d5050a6

- **Leaf counts.** The number of leaves K must be even and at least 4 (`driver.rs`). Leaves are paired into first-level nodes, and the spine then combines them from the end of the chain.
- **Leaf sizes.** A leaf size needs a registered commitment ladder, or the tower refuses it before any work. For the SHA-256 leaf, upstream's ladders give 512, 2^17 and 2^18 hashes. `big-leaf/` adds 2^12, 2^14 and 2^16.
- **One final root.** `Tower::prove(h_start, n_leaves)` proves everything and keeps one root. No call extends a tower or exposes an intermediate root, so a proof at every release would re-prove the whole prefix.
- **Verifier setup.** The verification key is a fully proved six-leaf reference tower, generated in the verifier's process. There is no serialized key.

## Results

The [AWS outputs](../../../results/followup/runs/) cover both chains. Tables 2, 5 and 7 of the paper use only the SHA-256 port. A chain of 1,024 hashes would give just two 512-hash leaves, fewer than the four required. The paper uses the prover's elapsed time including setup and the verifier's first call after setup.

| Folder | Contents |
| --- | --- |
| `ivc-followup-20261222/e21-flock-tower/` | The unmodified BLAKE3 tower: `tower/` (4, 6, 8 and 16 leaves, 3 runs each, with the matched comparison), `tower-64/` and `sha-leaf/` |
| `ivc-followup-20261222/e22-flock-sha-tower/` | The SHA-256 tower with 512-hash leaves: K = 8 and 32 (`sha-tower/`, 3 runs each, with the tamper cases and the BLAKE3 control) and K = 128 (`sha-tower-k128/`) |
| `ivc-followup-20261222c/l20-sha-tower/` | The SHA-256 tower at K = 512 and 2,048, that is 2^18 and 2^20 hashes, one run each |
| `ivc-followup-20261222c/big-leaf/` | Larger leaves, see [big-leaf/README.md](big-leaf/README.md) |

Each run folder holds `manifest.json`, `runs.csv`, `summary.csv` and `summary.json`. The tower runs add `oracle.json`, and the SHA-256 tower runs with tamper cases add `tamper.json`; in the BLAKE3 tower runs, `e21-flock-tower/tower/` and `tower-64/`, the tamper result is the `tamper_all_rejected` field of `summary.json`. Each prove or verify process has its own directory with `stdout.txt`, `stderr.txt` and `time.txt`. In `summary.csv`, setup is `TowerProver::setup`, which proves a six-leaf reference tower. Online proving excludes setup. Verification is `verify_root_bytes` on the serialized bundle after the verification key is generated in the same process. Peak RSS comes from `wait4`, `/usr/bin/time` and the process's own `getrusage` and VmHWM.
