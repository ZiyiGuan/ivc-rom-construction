"""Recompute Tables 1–9 of the paper from the shipped measurements, offline.

One CSV per table. Each source names paths relative to results/ or a filter
on an archived CSV. Times are in seconds or milliseconds as labeled. Proof
sizes are in bytes and peak resident memory in MiB. Divide by 1,000 for kB,
1,000,000 for MB and 1,024 for GiB. Ratios use medians before rounding.
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "followup" / "runs"
FIRST = RUNS / "ivc-followup-20261222"
LARGE = RUNS / "ivc-followup-20261222c"
MIB = 2**20
BASIC = ("prover_s", "peak_mib", "proof_bytes", "verify_ms")
UPDATES = ("prover_s", "longest_s", *BASIC[1:])
ONE = ("prover_s", "setup_ms", *BASIC[1:])
BOTH = (*ONE[:-1], "verify_setup_ms", "verify_ms")


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text())


def summarize(system, rows, expected):
    """Each row contains one repetition, including any within-run reductions."""
    if len(rows) != expected:
        raise ValueError(f"{system}: expected {expected} runs, found {len(rows)}")
    sources = [r["source"] for r in rows]
    if len(set(sources)) != expected:
        raise ValueError(f"{system}: duplicate run in {sources}")
    result = dict(system=system, runs=len(rows), source=" | ".join(sources))
    for key in rows[0]:
        if key != "source":
            result[key] = median(r[key] for r in rows)
    return result


def archived(exp, config, n, system, count=3, estimate=False):
    # Keep all repetitions, including those below the supplement's clock cutoff.
    filename = "nova-uncompressed.csv" if estimate else "runs.csv"
    rows = []
    for r in read_csv(ROOT / filename):
        if (r["experiment"], r["config"], int(r["n"]), int(r["threads"])) != (exp, config, n, 4):
            continue
        source = f"{filename}#{exp},{config},{n},4,{r['rep']}"
        if estimate:
            rows.append(dict(source=source, prover_s=float(r["setup_s"]) + float(r["fold_s"]),
                             proof_bytes=int(r["uncompressed_bytes"]),
                             verify_ms=float(r["uncompressed_verify_ms"])))
        else:
            elapsed = float(r["wall_s"]) - float(r["self_verify_ms"] or 0) / 1000
            row = dict(source=source, prover_s=elapsed, peak_mib=float(r["rss_mib"]))
            if exp != "compiler":
                row.update(longest_s=float(r["latency_ms"]) / 1000,
                           proof_bytes=int(r["final_bytes"]), verify_ms=float(r["verify_ms"]))
            rows.append(row)
    return summarize(system, rows, count)


def direct_ours(n, prover):
    dirs = [FIRST / f"e2-one-proof-r{i}/run" for i in (1, 2, 3)]
    if n == 2**18:
        dirs = [FIRST / "e2-one-proof-extra/2p18"]
    rows = []
    for base in dirs:
        path = base / f"{prover}-{n}"
        p, v = load(path / "prover.json"), load(path / "verify-1.json")
        # The summary contains process wall time. Its verifier columns pool
        # fresh processes, whereas this comparison uses the first process.
        run, = [r for r in read_csv(base / "summary.csv")
                if int(r["n"]) == n and r["prover"] == prover]
        if p["presentation_sha256"] != v["presentation_sha256"]:
            raise ValueError(f"Proof mismatch in {path}")
        rows.append(dict(source=str(path.relative_to(ROOT)), setup_ms=p["setup_ms"],
                         prover_s=float(run["wall_s"]) - p["self_verify_ms"] / 1000,
                         peak_mib=p["peak_rss_bytes"] / MIB, proof_bytes=p["public_bytes"],
                         verify_setup_ms=v["setup_ms"], verify_ms=v["verify_ms"]))
    return summarize(prover, rows, len(dirs))


def nova(n):
    steps = ["e3-nova-fold-2p16"] if n == 2**16 else [f"e3-nova-r{i}" for i in (1, 2, 3)]
    rows = []
    for step in steps:
        path = FIRST / step / f"fold-only-{n}/record.json"
        r = load(path)
        if r["mode"] != "fold-only" or r["batch"] != 100 or r["proofs_verified"] != 1:
            raise ValueError(f"Unexpected Nova run in {path}")
        rows.append(dict(source=str(path.relative_to(ROOT)), prover_s=r["prover_s"],
                         setup_ms=1000 * r["setup_s"], peak_mib=r["peak_rss"] / MIB,
                         proof_bytes=r["proof_bytes"], verify_ms=1000 * r["verify_s"]))
    return summarize("Nova uncompressed", rows, len(steps))


def elapsed(path):
    """GNU time -v reports elapsed wall time as [h:]mm:ss.ss."""
    line, = [s for s in (path / "prove.time.txt").read_text().splitlines()
             if "Elapsed (wall clock)" in s]
    seconds = 0
    for part in line.split()[-1].split(":"):
        seconds = 60 * seconds + float(part)
    return seconds


def direct_flock(n):
    if n <= 2**12:
        dirs = [FIRST / f"e10-flock-blake3/single/sha256-{n}"]
    else:
        base = LARGE / "l20-flock-single" if n == 2**20 else FIRST / "s5-ours-ivc/flock-single"
        dirs = [base / f"n{n}-r{i}" for i in (1, 2, 3)]
    rows = []
    for path in dirs:
        p, v = load(path / "prove.stdout"), load(path / "verify.stdout")
        if not v["accepted"] or v["statement"]["n"] != n:
            raise ValueError(f"Unexpected direct proof in {path}")
        # Add the final state to the bare proof for the direct SNARG comparison.
        rows.append(dict(source=str(path.relative_to(ROOT)), prover_s=elapsed(path),
                         setup_ms=p["setup_ms"], peak_mib=p["mem_end"]["process_peak_mib"],
                         proof_bytes=p["proof"]["proof_bytes"] + 32,
                         verify_setup_ms=v["verifier_setup_ms"], verify_ms=v["runs"][0]["verify_ms"]))
    return summarize("Flock", rows, len(dirs))


def recursive(n, leaf=512):
    if leaf == 2**16:
        base = LARGE / "big-leaf/main"
    elif n >= 2**18:
        base = LARGE / "l20-sha-tower/sha-tower"
    else:
        folder = "sha-tower-k128" if n == 2**16 else "sha-tower"
        base = FIRST / "e22-flock-sha-tower" / folder
    path = base / "runs.csv"
    rows = []
    runs = [r for r in read_csv(path) if int(r["n_hashes"]) == n and int(r["leaves"]) == n // leaf]
    for p in runs:
        if p["kind"] != "prove":
            continue
        v, = [r for r in runs if r["kind"] == "verify" and r["rep"] == p["rep"]]
        if v["accepted"] != "True" or v["bundle_sha256"] != p["bundle_sha256"]:
            raise ValueError(f"Unverified recursive proof in {path}")
        source = f"{path.relative_to(ROOT)}#n_hashes={n},leaves={p['leaves']},rep={p['rep']}"
        rows.append(dict(source=source,
                         prover_s=float(p["wall_s"]), setup_ms=float(p["setup_s"]) * 1000,
                         peak_mib=int(p["maxrss_bytes"]) / MIB, proof_bytes=int(p["bundle_bytes"]),
                         verify_setup_ms=float(v["vk_generate_s"]) * 1000,
                         verify_ms=json.loads(v["verify_ms_all"])[0]))
    return summarize(f"Flock recursion {leaf}", rows, 1 if n >= 2**18 else 3)


def last(n, host):
    base = FIRST / "e23-flock-final-only" if host == FIRST else LARGE / "l20-flock-final-only"
    cutoff = min(n // 4, 4096)
    rows = []
    for i in (1, 2, 3):
        path = base / f"sha-n{n}-b{cutoff}-r{i}"
        p, v = load(path / "final.stdout"), load(path / "verify.stdout")
        if not v["accepted"] or v["sha256"] != p["prefix_sha256"]:
            raise ValueError(f"Unverified final publication in {path}")
        first = v["runs"][0]
        setup = sum(t for item in p["setup_log"] for k, t in item.items() if k.endswith("_ms"))
        rows.append(dict(source=str(path.relative_to(ROOT)), prover_s=elapsed(path),
                         setup_ms=setup, peak_mib=p["mem_end"]["process_peak_mib"],
                         proof_bytes=p["prefix_bytes"], verify_setup_ms=first["setup_ms"],
                         verify_ms=first["steady_ms"]))
    return summarize("Flock compiler", rows, 3)


def prefixes(n):
    if n == 2**20:
        base = LARGE / "l20-flock-prefix-2p20/prefix"
    else:
        base = FIRST / ("e1-flock-main" if n == 2**14 else "e1-flock-long")
    count = 1 if n == 2**20 else 3
    rows = []
    for i in range(1, count + 1):
        path = base / f"flock-inc-n{n}-cut4096-r{i}/record.json"
        r = load(path)
        final = r["prover_summary"]["prefix"]["final"]
        fresh = [v for v in r["verify_fresh"] if v["t"] == final["publication"]]
        # The independent checker sorted five-digit file names incorrectly.
        # See followup/README.md. The fresh processes open the final file directly.
        expected = ["python_independent_checks"] if n == 2**20 else []
        if (r["checks_failed"] != expected or final["publication"] != (n + 99) // 100
                or len(fresh) != 3
                or not all(v["accepted"] and v["hashes"] == n for v in fresh)
                or r["verify_steady_summary"]["accepted"] != final["publication"]):
            raise ValueError(f"Unexpected prefix check outcome in {path}")
        rows.append(dict(source=str(path.relative_to(ROOT)), publications=final["publication"],
                         prover_s=r["prover"]["time_elapsed_s"], peak_mib=r["prover"]["maxrss_mib"],
                         proof_bytes=final["prefix_bytes"],
                         verify_ms=median(v["total_ms"] - v["setup_ms"] for v in fresh)))
    return summarize("All", rows, count)


def comparison(n, runs, metrics, ratios=True):
    """The first row at a given length is the denominator for every metric."""
    for r in runs:
        row = dict(hashes=n, system=r["system"], runs=r["runs"])
        for key in metrics:
            row[key] = r.get(key)
            if ratios:
                row[key + "_ratio"] = r[key] / runs[0][key] if key in r else None
        yield dict(row, source=r["source"])


def tables():
    result = {i: [] for i in range(1, 10)}
    for n in (2**10, 2**12, 2**14):
        exp, name = ("suite", "ours") if n == 2**14 else ("systems", "ours-cap8192")
        rows = [archived(exp, name, n, "cached"), archived(exp, name + "-lowmem", n, "low-memory"),
                archived(exp, "nova-bn254-every", n, "Nova compressed"),
                archived(exp, "plonky2-std", n, "Plonky2")]
        result[4].extend(comparison(n, rows, UPDATES))
        rows.insert(2, archived(exp, "nova-bn254-every", n, "Nova uncompressed estimate", estimate=True))
        result[1].extend(comparison(n, rows, BASIC))

    for n in (2**14, 2**16, 2**18):
        count = 1 if n == 2**18 else 3
        compiler = [archived("compiler", "flock-inccut", n, "Flock"),
                    archived("compiler", "ours-cap8192", n, "cached", count),
                    archived("compiler", "ours-cap8192-lowmem", n, "low-memory", 1)]
        result[3].extend(comparison(n, compiler, ("prover_s", "peak_mib")))
        caps = [archived("tradeoff", "ours", n, "uncapped", count),
                archived("tradeoff", "ours-cap8192", n, "cap 8192", count),
                archived("tradeoff", "ours-cap4096", n, "cap 4096", count)]
        result[9].extend(comparison(n, caps, UPDATES, ratios=False))

    for n in (2**10, 2**12, 2**14, 2**16, 2**18):
        modes = ["low-memory"] if n == 2**18 else ["cached", "low-memory"]
        ours = [direct_ours(n, mode) for mode in modes]
        result[6].extend(comparison(n, [direct_flock(n), *ours], BOTH))
        if n <= 2**16:
            missing = dict(system="Flock recursion 512", runs=0, source="Requires at least four leaves")
            tower = missing if n == 2**10 else recursive(n)
            result[5].extend(comparison(n, [*ours, nova(n), tower], ONE))

    for n in (2**12, 2**14, 2**16, 2**18, 2**20):
        rows = [last(n, LARGE if n >= 2**18 else FIRST), recursive(n)]
        if n >= 2**18:
            rows.append(recursive(n, leaf=2**16))
        result[7].extend(comparison(n, rows, BOTH))
        if n >= 2**14:
            result[2].extend(comparison(n, rows, BASIC))

    for n in (2**14, 2**16, 2**18, 2**20):
        # At 2^18 the prefix and recursion comparisons ran on different hosts.
        once = direct_flock(n)
        end = last(n, LARGE if n == 2**20 else FIRST)
        all_runs = prefixes(n)
        result[8].append(dict(
            hashes=n, publications=all_runs["publications"], once_s=once["prover_s"],
            last_s=end["prover_s"], all_s=all_runs["prover_s"],
            all_over_once=all_runs["prover_s"] / once["prover_s"],
            all_over_last=all_runs["prover_s"] / end["prover_s"],
            peak_mib=all_runs["peak_mib"], proof_bytes=all_runs["proof_bytes"],
            verify_ms=all_runs["verify_ms"], once_runs=once["runs"], last_runs=end["runs"],
            all_runs=all_runs["runs"], once_source=once["source"], last_source=end["source"],
            all_source=all_runs["source"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "out", help="output directory")
    args = parser.parse_args()
    data = tables()
    args.out.mkdir(parents=True, exist_ok=True)
    for number, rows in data.items():
        path = args.out / f"table-{number}.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"{path}: {len(rows)} rows")


if __name__ == "__main__":
    main()
