"""Rebuild the implementation tables' statistics and both plots from local CSVs."""

import argparse
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median

import plots

ROOT = Path(__file__).resolve().parent
GROUP = ("experiment", "config", "n", "threads")
METRICS = (
    "wall_s", "self_verify_ms", "prover_s", "rss_mib", "final_bytes",
    "latency_ms", "estimated_latency_ms", "verify_ms", "setup_s", "fold_s",
    "longest_fold_ms", "compression_ms", "compressions", "proofs",
)


def read_csv(filename):
    with (ROOT / filename).open(newline="") as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                if k not in ("experiment", "config"):
                    row[k] = None if not v else int(v) if v.isdigit() else float(v)
            yield row


def interval_costs(run, intervals):
    # Spread each completed interval's work over its next half-length of updates.
    updates = (run["n"] + 99) // 100
    work = [0.0] * (updates + 1)
    cutoff = min(run["n"] // 4, 4096)
    all_costs, retained = [], []
    for row in intervals:
        end = row["pub_end"]
        budget = (end - row["pub_start"]) // 2
        cost = row["interval_ms"]
        for j in range(end + 1, min(end + budget, updates) + 1):
            work[j] += cost / budget
        # The original cutoff estimate used interval times rounded to microseconds.
        all_costs.append(round(cost, 3))
        if row["hashes"] >= cutoff:
            retained.append(round(cost, 3))
    run["estimated_latency_ms"] = max(work)
    return run["wall_s"] - sum(all_costs) / 1000 + sum(retained) / 1000


def summarize(key, runs):
    experiment, config, _, _ = key
    kept = runs
    if experiment == "systems" and config.startswith(("ours", "flock-")):
        kept = [r for r in runs if r["cycles"] / r["user_s"] / 1e9 >= 3.5]
    if not kept:
        raise ValueError(f"No measurements left for {key}")
    result = dict(zip(GROUP, key))
    result.update(kept=len(kept), dropped=len(runs) - len(kept),
                  archive_mismatch=sum(r["archive_mismatch"] for r in kept))
    for field in METRICS:
        values = [r[field] for r in kept if r.get(field) is not None]
        result[field] = median(values) if values else None
    times = [r["prover_s"] for r in kept]
    result["spread_pct"] = 100 * (max(times) - min(times)) / median(times)

    # Flock verification and spread estimates use the original, unfiltered runs.
    if experiment in ("suite", "systems") and config.startswith("flock-"):
        regular = [r for r in runs if not r["calibration"]]
        if config == "flock-binary":
            result["verify_ms"] = median(r["verify_ms"] for r in regular)
            result["estimated_latency_ms"] = median(r["estimated_latency_ms"] for r in regular)
        else:
            result["verify_ms"] = median(r[f"verify_call_{i}_ms"] for r in regular for i in (1, 2, 3))
    return result


def compute():
    intervals = defaultdict(list)
    for r in read_csv("intervals.csv"):
        intervals[r["experiment"], r["n"], r["rep"]].append(r)
    groups = defaultdict(list)
    estimates = defaultdict(list)
    for r in read_csv("runs.csv"):
        exp = r["experiment"]
        r["prover_s"] = r["wall_s"]
        if exp not in ("arm", "zkvm"):
            r["prover_s"] -= (r["self_verify_ms"] or 0) / 1000
        if exp in ("suite", "systems") and r["config"] == "flock-binary":
            estimate = interval_costs(r, intervals.pop((exp, r["n"], r["rep"])))
            if exp == "systems" and not r["calibration"]:
                estimates[r["n"]].append(estimate)
        groups[tuple(r[k] for k in GROUP)].append(r)
    if intervals:
        raise ValueError("Unmatched Flock interval records")
    summary = [summarize(key, runs) for key, runs in sorted(groups.items())]
    cutoff = [dict(n=n, cutoff=min(n // 4, 4096), runs=len(v), estimated_s=median(v))
              for n, v in sorted(estimates.items())]
    return summary, cutoff


def plot_data(summary):
    tradeoff = [r for r in summary if r["experiment"] == "tradeoff"]
    systems = [r for r in summary if r["experiment"] == "systems"]
    # The 16,384-hash measurements of Nova and Plonky2 are in the main suite.
    systems.extend(r for r in summary if r["experiment"] == "suite"
                   and r["n"] == 16384 and r["config"] in ("nova-bn254-every", "plonky2-std"))
    return {"fig_tradeoff": plots.tradeoff(tradeoff),
            "fig_systems": plots.systems(systems)}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "out")
    parser.add_argument("--pdf", action="store_true", help="also compile the plots with pdflatex")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    summary, cutoff = compute()
    write_csv(out / "summary.csv", summary)
    write_csv(out / "cutoff-estimates.csv", cutoff)
    spec = plot_data(summary)
    (out / "spec.json").write_text(json.dumps(spec, indent=1) + "\n")
    if spec != json.loads((ROOT / "reference.json").read_text()):
        raise ValueError("Recomputed figures differ from those of the supplement. "
                         "Compare spec.json with reference.json.")
    print(f"Checked both figures. Wrote {len(summary)} groups and {len(cutoff)} cutoff estimates to {out}.")
    for fig in spec.values():
        src = out / f"ivc-rom-implementation-{fig['name']}.tex"
        src.write_text(plots.figure(fig))
        if args.pdf:
            for _ in range(2):  # The shared legend uses cross-references.
                subprocess.run(["pdflatex", "-interaction=batchmode", "-halt-on-error", src.name],
                               cwd=out, check=True)


if __name__ == "__main__":
    main()
