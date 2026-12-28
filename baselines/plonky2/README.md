# Plonky2: the cost of recursion

The IVC driver `plonky2_ivc` proves each step with `step_circuit`, which verifies the previous step's proof inside the circuit. The control is `direct_circuit` in [src/lib.rs](src/lib.rs). It is `step_circuit` without the inner proof. Both share `sha256_gadget`, the `k` hash slots with a constrained one-hot count (`hash_slots`), the 32-bit range checks on the starting words, the Goldilocks field, `Profile::Std` or `Profile::C128` and the proof encoding. The direct circuit takes its starting digest as a public input. Its 17 public inputs are the chunk's starting digest, its end digest and its hash count, in the same positions as the cyclic circuit's first 17. A list of direct proofs proves the chain only together with a check outside the circuit that each proof starts where the previous one ends (`verify_chunk_list`). `Mode::Probe` still contains the recursive verifier and is not the control.

`step_circuit` makes the same builder calls as the version used for the archived runs. `tests/direct.rs` checks the archived verifier data of the 17-hash circuits: SHA-256 `24dc0746…cf1f` for `std` (153,852-byte proofs) and `9ed027a4…8384` for `c128` (205,922 bytes). An ignored test does the same for the 100-hash circuits, `b2aae68c…c5b9` (181,208 bytes) and `06a4c4dc…cee5` (242,888 bytes); `chunks.py` reports these comparisons as `matches_archive`. Plonky2 randomizes unused public-input wires, so proof bytes differ between runs while their size and the verifier data stay fixed.

Build and test from this directory as in [../README.md](../README.md):

```sh
RUSTC_BOOTSTRAP=plonky2_field cargo build --locked --release --bins
RUSTC_BOOTSTRAP=plonky2_field cargo test --release --locked
RUSTC_BOOTSTRAP=plonky2_field cargo test --release --locked -- --ignored
```

## Circuit sizes

Run these from `baselines/`. Without a flag, `plonky2_stats` prints one JSON line with the rows per hash and then one per `k` for the cyclic circuit.

```sh
mkdir -p runs
plonky2/target/release/plonky2_stats std 17 100 --compare > runs/plonky2-compare-std.jsonl
plonky2/target/release/plonky2_stats c128 17 100 --compare > runs/plonky2-compare-c128.jsonl
plonky2/target/release/plonky2_stats std --capacity 15 16 17 18 > runs/plonky2-capacity-std.jsonl
```

`--compare` builds both circuits for each `k`, the cyclic one as the driver does (fixed point, then the real circuit). For each circuit it reports `gates_before_build` (gates placed by the circuit code), `rows_before_padding` (after Plonky2 adds public-input hashing and constant gates, from Plonky2's own debug message), `padded_rows`, `degree_bits`, `num_public_inputs`, gate types, instances per gate type, Plonky2's gate-count context tree and the verifier data hash. `setup_ms` is the circuit build. For the cyclic circuit it is the fixed point plus the real build, with the base proof listed separately. `difference` gives the cyclic minus direct counts, the ratios of rows before padding and padded rows, and `non_sha_rows_estimate`, the estimate that the default output reports as `non_sha_rows`: cyclic gates minus `k` times the marginal rows of one hash. `--capacity` finds the largest `k` of each circuit that fits in 2^bits rows. It builds circuits without committing to them and does not prove.

## Identical chunks

`chunks.py` runs `plonky2_chunks` once per circuit, each in its own process. Both runs prove the driver's steps: publications every 100 hashes and at the end, each split by `split` into at most `k` hashes per proof. At 16,384 hashes that is 983 chunks for `k = 17` and 164 for `k = 100`. The cyclic run proves each chunk on top of the previous proof as `plonky2_ivc` does. The direct run proves each chunk on its own from the previous chunk's end digest.

Section 8.3 compares the two circuits on 1,700 hashes (102 chunks), once in each order. The [archived runs](../../results/followup/runs/ivc-followup-20261222b/e4-plonky2-k17/) use these commands from `baselines/`. For the longer workload in Tables 1 and 4, use the cyclic driver through [native.py](../README.md#nova-and-plonky2).

```sh
taskset -c 0-3 python3 -I plonky2/chunks.py --n 1700 --k 17 --circuits direct,cyclic --out runs/chunks-k17-r1
taskset -c 0-3 python3 -I plonky2/chunks.py --n 1700 --k 17 --circuits cyclic,direct --out runs/chunks-k17-r2

# Additional runs with 100-hash chunks.
taskset -c 0-3 python3 -I plonky2/chunks.py --n 2000 --k 100 --circuits direct,cyclic --out runs/chunks-k100-r1
taskset -c 0-3 python3 -I plonky2/chunks.py --n 2000 --k 100 --circuits cyclic,direct --out runs/chunks-k100-r2
```

Each chunk is timed in three parts. Setting the prover's inputs (`inputs_ms`) is negligible. Witness generation (`witness_ms`) is Plonky2's `generate_partial_witness`. Proving (`prove_ms`) is `prove_with_partition_witness`. Their sum `chunk_ms` is the step time of the driver. Every proof is serialized, decoded and verified in the prover process outside the timers. The wrapper compares the schedule and every chunk's end digest with a `hashlib` trace. It verifies the complete direct list three times in fresh processes with `plonky2_verify_chunks`, once more with negative cases, and verifies every cyclic publication proof with `plonky2_verify`. `record.json` holds the summaries (median, p95, maximum and total), proof bytes, peak RSS and the cyclic/direct ratios. The full per-chunk records are in `direct.json` and `cyclic.json`. For the cyclic run, `prove_total_ms_with_base` adds the base proof that precedes the first step. Use `--config c128` for the 128-bit profile and `--max-chunks S` for a partial run.

`--interleaved` runs a single process (`plonky2_chunks --circuit both`) that proves every chunk with both circuits, alternating which goes first. Both circuits then see the same machine state, and `paired_cyclic_over_direct` summarizes the per-chunk ratios. It guards the time ratio against drift in load or temperature. It does not measure memory, because the process holds both circuits. Use it as a check beside the separate runs.

A partial run (`--max-chunks`) checks every chunk against the `hashlib` trace and verifies each proof in the prover process, but skips the fresh-process verification, which needs the complete list.

## Same row budget

`--capacity` shows that the recursive verifier takes 5 hash slots at each size from 2^15 to 2^18 rows. At 2^15 rows the direct circuit holds 23 hashes and the cyclic circuit 18. Under the publication rule, `k = 18` proves the same 983 chunks as `k = 17`. The direct circuit at `k = 23` proves 819 chunks (five per publication), with proofs of the same padded size. A partial run measures its time per chunk:

```sh
taskset -c 0-3 python3 -I plonky2/chunks.py --n 16384 --k 23 --circuits direct --max-chunks 100 --out runs/chunks-k23-direct
```

At 2^18 rows the publications bind before the capacity does: `k = 100` and `k = 186` both give 164 chunks of at most 100 hashes.

## Longer direct intervals

With `batch = k` and `n` a multiple of `k`, one process proves `n / k` chunks of `k` hashes each. A 400-hash proof has 2^20 rows, and peak memory roughly doubles with each doubling of the rows. The output's `peak_rss_mib` is the process's maximum resident set size. GNU time (Ubuntu package `time`) records it too.

```sh
RAYON_NUM_THREADS=4 /usr/bin/time -v taskset -c 0-3 plonky2/target/release/plonky2_chunks \
    800 400 std runs/direct-400.json --circuit direct --k 400
```
