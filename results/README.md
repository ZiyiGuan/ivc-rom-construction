# Iterated SHA-256 measurements

The paper uses two sets of measurements. The CSVs in this directory cover the original experiments, including the supplement. [Follow-up runs](followup/README.md) include the comparisons with recursive Flock, direct proofs of the chain and the Nova step-size experiments. Keep the results from different machines separate, even when the hardware and chain lengths match.

## Reproducing the paper's tables

From the repository root, run `python3 -I -B results/paper_tables.py`. This writes `table-1.csv` through `table-9.csv` under `results/out/` with measurements, ratios, run counts and source paths. Use `--out DIR` to choose a different directory.

| Paper | Experiment | Source |
| --- | --- | --- |
| Tables 1 and 4 | A proof every 100 hashes, plus an estimate for uncompressed Nova in Table 1 | [Original runs](#tables-1-and-4) |
| Tables 2 and 7 | One final proof using Flock in our compiler or recursively | [Follow-up runs](followup/README.md#measurements-in-the-paper) |
| Table 3 | Flock and our two provers in the compiler | `compiler` in [runs.csv](runs.csv), also supplement Table 8 |
| Tables 5 and 6 | One proof of the whole chain | [Follow-up runs](followup/README.md#measurements-in-the-paper) |
| Table 8 | Flock proving the chain once or giving the last or all publications | [Follow-up runs](followup/README.md#measurements-in-the-paper) |
| Table 9 | Varying the maximum interval length | `tradeoff` in [runs.csv](runs.csv), also supplement Table 4 |

Table 3 uses `flock-inccut`, `ours-cap8192` and `ours-cap8192-lowmem`. The original Flock driver computed the interval proofs due at each publication without writing every publication to disk. In Table 8 the driver saved every complete prefix in the **All** runs and a separate verifier checked them. The comparison at 2^18 hashes in Section 8.6 uses this second machine, so its times and memory differ from Table 3.

Table 9 uses the cached prover with no interval limit (`ours`), a limit of 8,192 hashes (`ours-cap8192`) or a limit of 4,096 (`ours-cap4096`).

## Reproducing the supplement's figures

Run this command from the repository root with Python 3.9 or newer. Only the standard library is required.

```sh
python3 results/reproduce.py
```

This reads the two CSVs offline and writes the following files under `results/out/`. Use `--out DIR` to choose a different directory.

- `summary.csv` gives the statistics for each experiment, configuration, chain length and thread count.
- `cutoff-estimates.csv` gives the five estimates for Flock after omitting short spans. The measured runs of the incremental compiler are in `summary.csv` under `compiler,flock-inccut`.
- `spec.json` and `ivc-rom-implementation-{systems,tradeoff}.tex` give the plotted data and standalone figure sources. The script checks the full plot specification against `reference.json`, the specification used for Figures 1 and 2 of the supplement.

To compile both figures, run `python3 results/reproduce.py --pdf`. This uses `pdflatex` with the standalone class, Times fonts, TikZ and pgfplots 1.18 or newer.

## Finding a result

Each run starts from 32 zero bytes. A publication is due after every 100 hashes and at the end of the chain. For example, filter the summary to `experiment=suite` and `n=16384` for the four-core comparison with 164 publications. The median cached prover time is 39.30 seconds. The median for the low-memory prover is 71.97 seconds.

| Experiment | What it measures |
| --- | --- |
| `suite` | Main comparison at 1,284 and 16,384 hashes, including the A1 profile and Nova phases |
| `systems` | Comparison across lengths on the same machine as `suite`. Nova and Plonky2 use the `suite` rows at 16,384 hashes. |
| `scaling` | One, eight and sixteen threads. The four-thread results are in `suite`. |
| `tradeoff` | Capped and uncapped provers, including bounded updates, on a second machine |
| `compiler` | Flock and our capped provers on a third machine |
| `arm` | Graviton4 runs at 16,384 hashes |
| `zkvm` | RISC Zero, SP1 and our provers at 1,284 hashes |

All experiments except `arm` used Intel Xeon instances. Keep experiments separate when comparing timings. For example, the `systems` and `compiler` machines ran at different clock rates.

In `runs.csv`, each of the 371 rows represents one completed run. The file contains the measurements used in the analysis, with repeated timings within a run summarized. Blank fields indicate unavailable or inapplicable metrics. The `rep` index is local to each group. The CSVs omit machine identifiers, proof files and process logs.

- `wall_s` includes setup. Except in `arm` and `zkvm`, the script subtracts time spent checking the prover's own publications, `self_verify_ms`, before taking the median. Flock verifies in separate processes. `arm` and `zkvm` report whole-process wall time.
- `rss_mib` is peak resident memory. `final_bytes` is the size of the final proof or collection of proofs. `latency_ms` is the longest update in a run.
- `verify_ms` measures verification of the final proof, except for compressed Nova on BN254, where it gives the median over all publications in the prover's process. Flock excludes verifier setup and sums the median verification times of the proofs in the final publication. For a single Flock proof or a re-proved prefix in `suite` and `systems`, the summary pools the individual final verification calls across repetitions.
- For our prover and Flock in `systems`, include calibration runs and retain timings at or above 3.5 GHz, computed as `cycles / user_s / 1e9`. The summary reports the counts kept and dropped. Flock verification and estimated latency use the original sweep without calibration or clock filtering.
- `spread_pct` is 100 times the difference between the largest and smallest prover times divided by their median. The `compression_ms` value is the median time of one Nova compression within a run.

## Tables 1 and 4

Use the four-thread rows of [runs.csv](runs.csv) on the same machine. For each length, use `nova-bn254-every` for Nova and `plonky2-std` for Plonky2.

| Hashes | Experiment | Cached prover | Low-memory prover |
| --- | --- | --- | --- |
| 1,024 and 4,096 | `systems` | `ours-cap8192` | `ours-cap8192-lowmem` |
| 16,384 | `suite` | `ours` | `ours-lowmem` |

Take the median of all three runs for each length, configuration and metric. Compute prover time as `wall_s - self_verify_ms / 1000` in each run. Use `rss_mib`, `final_bytes`, `verify_ms` and `latency_ms` for peak memory, final proof size, verification time and longest update. For compressed Nova, `verify_ms` is the median over all publications in that run. The supplement's `systems` sweep and the corresponding rows of `summary.csv` apply a 3.5 GHz cutoff to our prover. Tables 1 and 4 include all three runs, even at 1,024 and 4,096 hashes where only one run of each of our provers met that cutoff.

For uncompressed Nova in Table 1, match [nova-uncompressed.csv](nova-uncompressed.csv) to `runs.csv` by `experiment,config,n,threads,rep`. Add `setup_s` (including compression key generation) and `fold_s` in each run before taking the median. This estimate excludes compression and serialization. We measured `uncompressed_bytes` and `uncompressed_verify_ms` for the final proof in the prover's process. We omit memory because the peak was for the entire run with compression. Table 5 reports separate [fold-only runs](followup/README.md#measurements-in-the-paper) on a different machine, including peak memory and fresh verification. The CSV also includes three Pasta runs at 16,384 hashes for the supplement.

For each ratio, divide the median by the cached prover’s median for the same length and metric before rounding.

## Flock schedules

`flock-single` proves the full chain once. `flock-naive` proves each prefix from scratch. `flock-binary` and `flock-binarycut` produce interval proofs after computing the chain, without and with the cutoff respectively. `flock-inc` and `flock-inccut` produce them incrementally as the chain advances.

In the supplement, the times in footnote c of Table 6 come from `compiler,flock-binarycut`. The row with the cutoff in Table 8 uses `compiler,flock-inccut`. At 262,144 hashes these runs took 34.86 s and 28.03 s respectively.

`intervals.csv` contains 11,752 interval timings for `flock-binary` in `suite` and `systems`. Join it to those runs on `experiment,n,rep`. For an interval covering L publications, the latency estimate spreads its measured cost evenly over the following L/2 updates. The largest sum of costs assigned to an update gives `estimated_latency_ms`.

The separate cutoff estimate starts with the wall time of each original sweep run and subtracts the time spent proving spans shorter than `min(n/4, 4096)` hashes. The script rounds individual interval costs to microseconds. It then reports the median of the three estimates at each length.

## Scope and checks

The CSVs cover completed measurements. The supplement also projects costs at 16,384 hashes for RISC Zero, SP1 and Nova on Pasta with compression after every publication (Tables 1 and 3 of the supplement). Those projections are excluded from the measured runs. `reproduce.py` generates numerical summaries and figures offline.

One ARM run, `plonky2-std-k100`, has `archive_mismatch=1`. The benchmark harness compared the 100-hash circuit against the standard 17-hash reference, including its verification key and 153,852-byte proof size. The 100-hash circuit produced 181,208-byte proofs and a different key. Its digest, fresh verifications and tamper checks passed. The row retains the measured time and memory with this flag.
