# Follow-up experiments

These experiments extend the [original measurements](../README.md) with direct and recursive proofs of the chain, complete Flock prefix proofs, and additional Nova, Plonky2 and prover configurations. Run the commands below from the repository root. Use a new output directory for each run.

## Measurements in the paper

Each folder under [runs/](runs/) corresponds to one AWS instance. In the table, **A** means [ivc-followup-20261222](runs/ivc-followup-20261222/) and **C** means [ivc-followup-20261222c](runs/ivc-followup-20261222c/). The other suffixes follow the same convention. Times from different hosts can differ even for identical proofs.

| Paper | Run folders |
| --- | --- |
| Tables 5 and 6, our direct proofs | A, `e2-one-proof-r1` through `e2-one-proof-r3`, each under `run/`. At 2^18 hashes use `e2-one-proof-extra/2p18` (low-memory only, one run). |
| Table 5, uncompressed Nova | A, `e3-nova-r1` through `e3-nova-r3`, using `fold-only-*`. The single run at 2^16 is in `e3-nova-fold-2p16`. |
| Tables 2, 5 and 7, recursive Flock | A, `e22-flock-sha-tower` through 2^16. At 2^18 and 2^20 use C, `l20-sha-tower` for 512 hashes per leaf and `big-leaf/main` for 65,536. |
| Tables 6 and 8, direct Flock (**Once**) | A, `e10-flock-blake3/single/sha256-1024` and `sha256-4096` (one run each), then `s5-ours-ivc/flock-single` at 2^14, 2^16 and 2^18 (three runs each). At 2^20 use C, `l20-flock-single`. |
| Tables 2, 7 and 8, Flock in our compiler (**Last**) | A, `e23-flock-final-only/sha-*`, or C, `l20-flock-final-only/sha-*`. Tables 2 and 7 switch to C at 2^18. Table 8 switches at 2^20. This explains the two times at 2^18 (6.52 s on C, 6.39 s on A). |
| Table 8, Flock in our compiler (**All**) | A, `e1-flock-main` at 2^14 and `e1-flock-long` at 2^16 and 2^18. At 2^20 use C, `l20-flock-prefix-2p20/prefix`. Select `cut4096` in each case. See the [file ordering issue](#aws-results) at 2^20. |

For Table 8's **All** column use the elapsed time in each `prover.time.txt` (GNU time). The harness's `prover_wall_s` also includes the overhead of launching the measurement tools. For the verifier, take the median of `runs[0].steady_ms` in the three `verify-fresh-TTTT-r*.stdout` files for the final publication of each run, then the median across runs. This includes replay and excludes setup. The archived `tables/` summaries use different timers, including a verifier that checks successive publications in one process.

### Other comparisons

- **Section 8.3.** A, `e5-replay-vs-verify` compares verification and recomputation. B, `e4-plonky2-k17` compares direct and recursive proofs of the same 102 chunks. F, `nova-fold-size` varies the hashes per fold. The 45.5 s cached comparison uses `ab-ours/art2-cached-n16384-r*` on F. The AVX-512 comparison uses F, `avx-feature`, two runs of each build and prover at 2^14. The paired builds used `hw-sha,heap` and `hw-sha,heap,avx512`. The 46.2 s and 83.6 s reference times come from those runs. D, `speedup-ab` tested an earlier build.
- **Section 8.4.** A, `e7-ours-cadence` keeps the interval schedule fixed while changing which publications are emitted. The direct proofs in `e2-one-proof-*` instead prove the entire chain as one interval.
- **Section 8.6.** At 2^18, combine A's `s5-ours-ivc-long/ivc` (one run per prover) with `s5-ours-ivc-2p18-reps/ivc` (two cached runs) and `s5-ours-ivc-2p18-lowmem/ivc` (two low-memory runs). At 2^20 the cached run is on D in `l20-ours-cached-2p20` and the low-memory run on E in `l20-ours-lowmem-2p20`. Each saved only the last publication.

## Harnesses

| Script | What it runs |
| --- | --- |
| `flock_prefix.py` | The Flock compiler with a complete prefix proof at every release, verified in separate processes; `--hash blake3` runs the BLAKE3 chain of Flock's tower |
| `check_flock_prefix.py` | Independent checks of every Flock prefix proof against a `hashlib` trace |
| `test_check_flock_prefix.py` | Unit tests of `check_flock_prefix.py` (`python3 -I -B results/followup/test_check_flock_prefix.py -v`) |
| `ours_ivc.py` | Our IVC prover (cached and low-memory) at the paper's cadence, measured like the Flock prefix runs |
| `tables.py` | Summary tables (run count, median, range) from the raw `runs.csv` files of `flock_prefix.py` and `ours_ivc.py`, and from the `record.json` files of `baselines/native.py`'s Nova modes |
| `common.py` | Machine description and timed child processes (shared) |

## Flock prefix proofs

Build the drivers first with `baselines/flock/build.sh`. On a Linux benchmark host, keep the harness off the measured cores:

```sh
taskset -c 4-7 python3 -I results/followup/flock_prefix.py --n 1024 4096 16384 \
    --cutoff quarter zero --reps 3 --out results/followup/runs/flock-prefix-YYYYMMDD
```

`quarter` is the cutoff of Section A.1 of the supplement, $b_0=\min(\lfloor N/4\rfloor,4096)$ hashes. `zero` proves every interval of at least two updates. Flock stays uncapped unless `--max-hashes` is given. The configurations rotate across repetitions. Every measured process is pinned to `--cpus` (default `0-3`) with four Rayon workers. On macOS the harness runs without pinning, perf counters or RSS sampling. Treat such runs as functional checks only.

For each configuration and repetition it runs these steps, each in its own process:

1. **Prover.** `flock-chain incremental` releases `pfx-TTTT.bin` after every 100 hashes and at the end. The release timestamp is taken after the prefix is encoded. Writing the file and hashing it come afterwards and are logged separately.
2. **Steady-state verification.** `flock-chain verify-prefixes` checks every prefix in one process that keeps its setup. It reports parsing, the cover check, proof checking and replay separately.
3. **Follower verification.** `verify-prefixes --follow` checks every prefix as a verifier that saw every release and skips components it has already checked.
4. **Fresh verification.** `flock-chain verify-prefix` checks a sample of prefixes, each in a new process with setup included.
5. **Replay control.** `flock-chain replay` recomputes each prefix, and separately each release's new hashes, with the verifier's own SHA-256.
6. **Tamper tests.** `flock-chain prefix-tamper` runs 35 cases on the final prefix: 33 negative tests (wrong count, endpoint, release number and parameters; missing, extra, misaligned and reordered intervals; and truncated and corrupted framing) and two controls that must be accepted, the untampered prefix before and after them.
7. **Independent check.** `check_flock_prefix.py` parses every prefix itself. It derives the cover from a separate description of the schedule, checks every endpoint and boundary state against `hashlib`, and confirms that the verified bytes are the released bytes.

After all checks pass, `--keep sample` (the default) retains a reproducible sample of the prefix files. It always keeps the first three releases, the first with a proof, the quartiles, the last two and the largest. The size and SHA-256 of every release stay in `updates.csv`. The prover is deterministic, so a rerun regenerates any removed file.

### The BLAKE3 chain of Flock's tower

`--hash blake3` runs the same experiment on the BLAKE3 compression chain that Flock's recursion tower proves (`crates/flock-prover/src/tower/chain.rs` at d5050a6): $h_{i+1}=\mathrm{compress}(IV, h_i, 0, 64, \texttt{CHUNK\_START}|\texttt{CHUNK\_END}|\texttt{ROOT})$ on 64-byte states, starting from 64 zero bytes. As bytes, one step is the first 64 bytes of BLAKE3's output on the 64-byte state. The driver is the same source built with a cargo feature, so schedules, prefix encoding, verification, logging and checks are shared:

```sh
cd baselines/flock
RUSTFLAGS="-C target-cpu=native" RUSTUP_TOOLCHAIN=1.100.1 CARGO_TARGET_DIR="$PWD/compiler/target-native-blake3" \
    cargo build --release --locked --features blake3-chain --manifest-path compiler/chain/Cargo.toml
cd ../..
taskset -c 4-7 python3 -I results/followup/flock_prefix.py --hash blake3 --n 1024 4096 16384 \
    --cutoff quarter zero --reps 3 --out results/followup/runs/flock-prefix-blake3-YYYYMMDD
```

- **Circuit.** One BLAKE3 gate per compression with the tower leaf's wiring and 11-word statement: IV, the parameter word, $h_{\text{start}}$ and $h_{\text{end}}$. The proof-system settings are this driver's own: the `Fast` Ligerito profile, the default Merkle hash and the default transcript. The tower's leaves use `FastAffine` with BLAKE3 Merkle trees and a BLAKE3 transcript, and the affine profile accepts only leaves of $2^{10}$, $2^{18}$ and $2^{19}$ compressions. The interval lengths here are not restricted.
- **Checks.** A unit test (`chain_is_the_towers`) pins the chain: from zero, 4,096 compressions reach the end state that the unmodified tower example certifies. Every proved step is also checked against the `blake3` crate. The prover's witness uses Flock's own `blake3_compress`. The verifier replays with the `blake3` crate, the faster of the two on a sequential chain. The ignored test `native_step_cost` times both. `check_flock_prefix.py --hash blake3` replays the chain with a pure-Python BLAKE3, independent of both Rust implementations. Its check names still say "hashlib".
- **Encoding.** FLOCKPFX version 1 with 64-byte states. The header grows to 212 bytes and flag bit 1 is set. The parameter string names `domain=flock-blake3-chain-v1` and `statement=blake3-xof64-iterated-on-64-raw-bytes`. Neither build accepts the other's prefixes. Runs are labelled `system=flock-compiler-blake3`, with run IDs `flock-b3-inc-...`.
- **SHA-256 unchanged.** The SHA-256 code moved from `main.rs` to `sha.rs` unchanged. After the refactor, the default build released the same prefixes, byte for byte, as the earlier build in `runs/ivc-followup-20261222/e1-flock-main`: 432 releases at n = 1,024, 4,096 and 16,384, both cutoffs (`e10-flock-blake3/sha256-regression.txt`).


### Outputs

| File | Contents |
| --- | --- |
| `manifest.json` | Arguments, rotation order, binary and source hashes, Flock revision, toolchain, machine, git state |
| `runs.csv` | One row per run: prover time, CPU, peak RSS, setup, latency statistics, bytes, verification and replay times, check status |
| `updates.csv` | One row per release for every run: the cover, wait and release latency, bytes, digests, and per-release verification and replay times |
| `<run>/record.json` | Everything measured for one run, including each process's command line and resource use |
| `<run>/checks.json` | Each check's outcome, a regression case at $2^{14}$, the tamper results and the abandoned jobs |
| `<run>/check-python.json` | The independent checker's per-release results |

To summarize a campaign, run `python3 -I results/followup/tables.py flock-prefix DIR/runs.csv [...] --out DIR/tables`. It writes `flock-prefix-summary.csv` (unrounded) and `flock-prefix-summary.md`.

In `runs.csv`, `kind=measured` marks values taken from these processes. A failed run is kept with `kind=incomplete` and its error. Missing fields are blank. The only derived columns are `verify_over_replay` and `verify_final_over_replay`, computed before rounding.

### The prefix encoding

The format is `FLOCKPFX` version 1, specified at the top of [`prefix.rs`](../../baselines/flock/compiler/chain/src/prefix.rs). The header binds the proof system, statement, schedule and parameters through `param_id`. It then gives the release number, the exact hash count and the claimed digest. The body lists the proved intervals in chain order. It also lists one boundary state per proved interval that ends before the release, followed by the length-prefixed Flock proofs. The verifier needs only the file and its own parameters: `--every`, `--min-hashes`, `--max-hashes` and `--opt`. From these it derives the intervals that must be present and recomputes every other hash.

At $2^{14}$ hashes the final cover has two 6,400-hash proofs and 3,584 replayed hashes with the cutoff of 4,096. The first proof appears at release 96. With zero cutoff, the final cover has six proofs and 184 replayed hashes. The Rust unit tests and the harness both check these values.

### Fields worth knowing

- `latency_ms` in `publications.jsonl` keeps its earlier meaning, the wait for due proofs. `release_latency_ms` adds assembly and encoding and is the release latency.
- `cum_prefix_bytes` counts a recipient who downloads every complete prefix. `cum_follower_bytes` counts one who keeps the components already received and downloads only the headers, states and new components.
- `outcome` in `runs.csv` marks runs in which no interval proof was ever due. An example is a single release, or a cutoff no aligned interval reaches. Every release in such a run is verified by replay alone. `releases_with_proof` and `first_release_with_proof` give the details.
- `store_bytes` is the size of the interval proofs the prover still holds. A proof is dropped once a released interval contains it, since no later cover uses it.

## Our IVC prover on the same host

`ours_ivc.py` runs `background_sha256` with a publication after every 100 hashes, in the same measured wrapper as the Flock prefix runs: pinned to `--cpus`, under perf stat and `/usr/bin/time -v`, with VmRSS sampled once a second. Build it with the x86 features of the archived runs first (`cargo build --release --features hw-sha,heap` in `prover/hashchain`):

```sh
taskset -c 4-7 python3 -I results/followup/ours_ivc.py --n 16384 65536 --reps 3 \
    --out results/followup/runs/ours-ivc-YYYYMMDD
```

- **Configurations.** The default profile is `native-paired-bcgm-g20-cap8192`. It limits each interval to 8,192 hashes, as in the comparison with Flock in Section 8.6. Both provers run, cached and `--low-memory`, in rotated order across repetitions.
- **Checks.** Every run is checked with `check_run` of `scripts/run.py`, unchanged: every publication's state, spans, replay and size against a `hashlib` trace, then the final proof and the other fields of `checks/expected.json`. The final proof is then verified `--verify-reps` times, each in a fresh process. Across runs, every repetition and both provers must release the same bytes: the same `publications_sha256`, the SHA-256 of all publications in order, and the same final proof.
- **Fields.** `prover_s` is the prover's wall time minus its in-process verification of every publication, as in `scripts/run.py`. `wall_s` includes that verification. `maxrss_mib` is GNU time's peak resident set of the prover process. `verify_ms_*` is the verifier's own timing of the final proof, setup excluded.
- **Outputs.** `manifest.json`, `runs.csv`, `checks.json`, and per run `record.json`, `prover.json`, `final.bin` and the raw process output.

To summarize, run `python3 -I results/followup/tables.py ours-ivc DIR/runs.csv [...] --out DIR/tables`. It writes `ours-ivc-summary.csv` (unrounded) and `ours-ivc-summary.md`.

## Nova summaries

To summarize the Nova runs of `baselines/native.py`, run `python3 -I results/followup/tables.py nova DIR [...] --out DIR/tables`. It finds every `record.json` under the given directories, groups them by system, mode, length and compression cadence, and writes `nova-summary.csv` (unrounded) and `nova-summary.md`. Peak RSS is the whole process's unless the run reset VmHWM before folding (the table's last row says which).

## AWS results

`runs/` holds the outputs of six AWS hosts, one folder per host. Every host was an m7i.4xlarge (16 vCPUs, 64 GiB, Intel Xeon Platinum 8488C) with Ubuntu 24.04, and every measured process was pinned to CPUs 0–3. Our prover, Nova and Plonky2 were built with Rust 1.98.0, which their `rust-toolchain.toml` files pin, and Flock with Rust 1.100.1.

| Folder | Steps |
| --- | --- |
| `ivc-followup-20261222` | `e1-flock-*`: Flock in our compiler with a prefix proof every 100 hashes, 2^10 to 2^18 hashes, with cutoffs and interval caps. `e7-*`: other release cadences, for Flock and for our prover (`scripts/cadence.py`). `e10-flock-blake3`: the same on the BLAKE3 chain of Flock's tower. `e23-flock-final-only`: Flock in our compiler, last release only. `e2-one-proof-*`: one proof of our prover, cached and low-memory (`scripts/one_proof.py`). `s5-ours-ivc*`, `s6-ours-caps`: our IVC prover at the paper's cadence, and with other interval caps. `e5-replay-vs-verify`: verification against replay (`scripts/replay_vs_verify.py`). `e3-nova-*`: Nova (`baselines/native.py`). `e21-flock-tower`, `e22-flock-sha-tower`: Flock's recursion tower on BLAKE3 and on SHA-256. `tables/`: summaries of the `e1` and `e7` runs by `tables.py`. |
| `ivc-followup-20261222b` | `e4-plonky2-*`: Plonky2's direct and cyclic chunk circuits (`baselines/plonky2/chunks.py`). |
| `ivc-followup-20261222c` | `l20-flock-*`: Flock at 2^18 and 2^20 hashes: one proof, prefix proofs with cutoffs and caps, and the last release only. `l20-sha-tower`: the SHA-256 tower at 2^18 and 2^20 hashes. `big-leaf`: larger tower leaves (`baselines/flock/recursive/big-leaf`). `lean-flock`: the lean Flock prover (`baselines/flock/lean`). |
| `ivc-followup-20261222d` | `l20-ours-cached-2p20`: our cached prover at 2^20 hashes. `speedup-ab`: the AVX-512 code, now the `avx512` cargo feature, against the default build. |
| `ivc-followup-20261222e` | `l20-ours-lowmem-2p20`: our low-memory prover at 2^20 hashes. |
| `ivc-followup-20261222f` | `ab-*`: native against generic builds of each system. `avx-feature`: the `avx512` cargo feature. `l20-cap-sweep`: Flock in our compiler at 2^20 hashes, last release only, with interval caps. `nova-fold-size`: Nova with other step sizes. `ours-hugepages`: our prover with glibc's huge-page `malloc` tunable. |

The `setup-*`, `l20-setup-*` and `*-tests` steps prepare a host, build the binaries and run the test suites.

- **Step files.** Each step `NAME` has its output folder `NAME/`, the script that ran it, `NAME.step.sh`, its log `NAME.log`, and a marker `NAME.done` or `NAME.failed`. The step scripts write to `$OUT`, their output folder, and many call the harness through `$H`, a Python command; the campaign's runner set both. For `ivc-followup-20261222/e21-flock-tower`, only the output folder and the marker are included. `ivc-followup-20261222/e2-one-proof-r1.failed-0358.log` is the log of a first attempt at `e2-one-proof-r1`, which stopped at an argument error before proving anything; the step was then rerun. The hosts unpacked this repository at `~/art/ivc-rom-artifact`, and some steps used further copies such as `~/art2/ivc-rom-artifact`, so those paths appear in the logs. Host names are replaced by `redacted`. In the step scripts, shell comment lines are removed; comments inside the scripts they embed are kept. Some runners wrote a fixed `note` field meant for development runs; it is removed from these outputs. So are the `PUSH_INFO.json` files and the `push_info` field of the manifests, which recorded how the code was copied to each host; the source hashes identify the code each run used. The `setup-art2` steps compared the copied tree with the artifact's `MANIFEST.sha256` from before the follow-up; the files they list as `FAILED` are those the follow-up had changed by then.
- **Binary outputs.** We omitted 2,806 files (1.28 GB) with extensions `*.bin`, `*.proof` and `*.compressed`. [omitted-binaries.sha256](runs/omitted-binaries.sha256) lists their digests. A rerun can produce different bytes for randomized proofs and setups. For example, [Plonky2](../../baselines/plonky2/README.md) randomizes unused public-input wires.
- **Source hashes.** The manifests record the SHA-256 of the sources and harness files each run used. Most of these files changed after some of the runs: the campaign added features as it went (the BLAKE3 chain, the last-release-only mode, lengths without stored reference values), `check_flock_prefix.py` has the fix below, and this release edited comments and run labels. So most current hashes differ from the recorded ones. The SHA-256 regression above shows that the Flock driver, after its refactor, releases the same bytes as the build of `e1-flock-main`.
- **One skipped step.** `ivc-followup-20261222/e3-nova-compressed-2p14` started after its time budget and ran nothing, as its log says. Its `SKIPPED` file holds the time of the skip, and its `.done` marker means only that the step exited normally.
- **Two failed markers.**
  - `ivc-followup-20261222c/l20-flock-prefix-2p20` failed only its independent Python check (`python_independent_checks` in each run's `checks.json`). That version of `check_flock_prefix.py` sorted the release files by name as text, which puts `pfx-10000.bin` before `pfx-1001.bin` once release numbers reach five digits. Every other check of both runs passed: every release accepted by the steady and the follower verifier, the fresh verifications, the tamper cases, and the cover and the claimed digests against `hashlib`. The driver's `verify-prefixes` used the same name order in these runs: their `verify-steady.jsonl` and `verify-follow.jsonl` visit release 10,000 right after release 1,000, with releases 10,000 to 10,486 interleaved among releases 1,000 to 1,048, so the follower's per-release times and `verify_follow_max_ms` at 2^20 reflect that order. The current checker and driver order releases by number; `test_check_flock_prefix.py` and the Rust unit tests in `prefix.rs` cover the case.
  - `ivc-followup-20261222f/ab-flock` was stopped during its third repetition, because the generic build was 130 to 230 times slower than the native one. Its completed runs are kept.
