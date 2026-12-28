#!/usr/bin/env python3
"""Summary tables from the follow-up harnesses' raw runs.csv files.

  python3 -I results/followup/tables.py flock-prefix RUNS.csv [RUNS.csv ...] --out DIR

flock-prefix groups the runs of flock_prefix.py by (system, n, every, cutoff, max_hashes); the system names the chain
hash (flock-compiler: SHA-256; flock-compiler-blake3: the BLAKE3 chain of Flock's tower). For each group it reports the
number of runs, then the median and range of every metric. Ratios are computed per run before rounding, then
summarized the same way. It writes DIR/flock-prefix-summary.csv (unrounded) and DIR/flock-prefix-summary.md.

  python3 -I results/followup/tables.py ours-ivc RUNS.csv [RUNS.csv ...] --out DIR

ours-ivc groups the runs of ours_ivc.py by (prover, profile, n) and writes DIR/ours-ivc-summary.{csv,md} the same way.
Only runs whose checks all passed are summarized. The others are listed separately.

  python3 -I results/followup/tables.py nova DIR [DIR ...] --out DIR

nova reads the record.json files of baselines/native.py's Nova modes under the given directories, groups them by
(system, mode, n, compression cadence) and writes DIR/nova-summary.{csv,md} the same way.
"""
import argparse
import csv
import json
import os
import statistics
import sys

GROUP = ["n", "every", "min_hashes", "max_hashes"]
CHAIN_LABEL = {"flock-compiler": "SHA-256", "flock-compiler-blake3": "BLAKE3 chain"}
# (column, label, scale, digits): value shown = raw * scale.
METRICS = [
    ("prover_wall_s", "prover wall (s)", 1, 2),
    ("setup_ms", "setup (ms)", 1, 0),
    ("released_last_minus_setup_ms", "online, setup excluded (ms)", 1, 0),
    ("prover_maxrss_mib", "prover peak RSS (MiB)", 1, 0),
    ("intervals_done", "intervals proved", 1, 0),
    ("longest_interval_hashes", "longest interval proved (hashes)", 1, 0),
    ("hashes_proved", "hashes proved", 1, 0),
    ("final_n_proofs", "final proofs", 1, 0),
    ("final_replay_hashes", "final replayed hashes", 1, 0),
    ("final_prefix_bytes", "final prefix (KiB)", 1 / 1024, 1),
    ("final_meta_bytes", "final header+states (B)", 1, 0),
    ("cum_prefix_bytes", "all prefixes (MiB)", 1 / 2**20, 1),
    ("cum_follower_bytes", "follower download (MiB)", 1 / 2**20, 2),
    ("proof_store_peak_bytes", "retained proofs peak (KiB)", 1 / 1024, 0),
    ("release_median_ms", "release latency median (ms)", 1, 2),
    ("release_p95_ms", "release latency p95 (ms)", 1, 1),
    ("release_p99_ms", "release latency p99 (ms)", 1, 1),
    ("release_max_ms", "release latency max (ms)", 1, 1),
    ("verify_steady_final_ms", "verify final, steady (ms)", 1, 2),
    ("verify_steady_max_ms", "verify max over releases, steady (ms)", 1, 2),
    ("verify_fresh_final_wall_s", "verify final, fresh process (s)", 1, 3),
    ("verify_fresh_final_setup_ms", "verifier setup, fresh (ms)", 1, 0),
    ("verify_follow_sum_ms", "follower, all releases (ms)", 1, 1),
    ("verify_steady_maxrss_mib", "verifier peak RSS (MiB)", 1, 0),
    ("replay_full_ms", "native replay of N (ms)", 1, 3),
    ("verify_final_over_replay", "verify final / replay", 1, 1),
]


OURS_GROUP = ["prover", "profile", "n"]
OURS_METRICS = [
    ("prover_s", "prover, in-process verification excluded (s)", 1, 2),
    ("wall_s", "prover process wall (s)", 1, 2),
    ("self_verify_s", "in-process verification (s)", 1, 2),
    ("setup_ms", "setup (ms)", 1, 0),
    ("maxrss_mib", "prover peak RSS (MiB)", 1, 0),
    ("peak_heap_bytes", "peak live heap (MiB)", 1 / 2**20, 0),
    ("longest_update_ms", "longest update (ms)", 1, 0),
    ("updates", "publications", 1, 0),
    ("final_bytes", "final proof (KiB)", 1 / 1024, 1),
    ("publication_bytes_sum", "all publications (MiB)", 1 / 2**20, 1),
    ("publication_bytes_max", "largest publication (KiB)", 1 / 1024, 1),
    ("verify_ms_median", "verify final, fresh process (ms)", 1, 2),
    ("verify_wall_s_median", "verifier process wall (s)", 1, 3),
    ("verify_maxrss_mib", "verifier peak RSS (MiB)", 1, 0),
    ("instructions", "prover instructions (10^9)", 1e-9, 1),
]

def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fmt(v, scale, digits):
    return "–" if v is None else ("{:,.%df}" % digits).format(v * scale)


def longest_intervals(runs_csv):
    """Per run, the longest interval in any release's cover, in hashes, from the sibling updates.csv (if present)."""
    path = os.path.join(os.path.dirname(runs_csv), "updates.csv")
    out = {}
    if not os.path.exists(path):
        return out
    for r in csv.DictReader(open(path)):
        longest = 0
        for part in (r.get("cover") or "").split(","):
            if part and not part.startswith("r") and "-" in part:
                a, b = part.split("-")
                longest = max(longest, int(b) - int(a))
        out[r["run_id"]] = max(out.get(r["run_id"], 0), longest * int(r["every"]))
    return out


def flock_prefix(paths, out):
    rows, bad = [], []
    for p in paths:
        longest = longest_intervals(p)
        for r in csv.DictReader(open(p)):
            r["_source"] = p
            if r["run_id"] in longest:
                r["longest_interval_hashes"] = longest[r["run_id"]]
            (rows if r.get("checks_ok") == "True" else bad).append(r)
    groups = {}
    for r in rows:
        groups.setdefault((r.get("system") or "flock-compiler",) + tuple(int(r[k]) for k in GROUP), []).append(r)
    summary = []
    for key in sorted(groups):
        g = groups[key]
        s = dict(zip(["system"] + GROUP, key))
        s["runs"] = len(g)
        s["cutoff"] = ",".join(sorted({r["cutoff"] for r in g}))
        s["outcome"] = ",".join(sorted({r.get("outcome", "") for r in g}))
        for col, *_ in METRICS:
            v = [num(r.get(col)) for r in g]
            v = [x for x in v if x is not None]
            s[col + "_median"] = statistics.median(v) if v else None
            s[col + "_min"] = min(v) if v else None
            s[col + "_max"] = max(v) if v else None
        summary.append(s)
    os.makedirs(out, exist_ok=True)
    cols = ["system"] + GROUP + ["cutoff", "runs", "outcome"] + [c + sfx for c, *_ in METRICS for sfx in ("_median", "_min", "_max")]
    with open(os.path.join(out, "flock-prefix-summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for s in summary:
            w.writerow({k: "" if s.get(k) is None else s[k] for k in cols})
    # Markdown: one column per configuration, one row per metric (median, with the range when runs > 1).
    head = ["metric"] + ["%sN=%d, B=%d, min %d%s (%d run%s)" % ("" if s["system"] == "flock-compiler" else
                                                                 CHAIN_LABEL.get(s["system"], s["system"]) + ", ",
                                                                 s["n"], s["every"], s["min_hashes"],
                                                               ", max %d" % s["max_hashes"] if s["max_hashes"] else "",
                                                               s["runs"], "s" if s["runs"] > 1 else "") for s in summary]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for col, label, scale, digits in METRICS:
        cells = [label]
        for s in summary:
            m, lo, hi = s[col + "_median"], s[col + "_min"], s[col + "_max"]
            c = fmt(m, scale, digits)
            if s["runs"] > 1 and lo is not None and hi is not None and lo != hi:
                c += " [%s–%s]" % (fmt(lo, scale, digits), fmt(hi, scale, digits))
            cells.append(c)
        lines.append("| " + " | ".join(cells) + " |")
    text = ["# Flock compiler with complete prefix proofs", "",
            "Generated by `results/followup/tables.py flock-prefix` from %s." % ", ".join("`%s`" % p for p in paths),
            "Median over runs, with [min–max] when the runs differ. Only runs whose checks all passed are included.", ""]
    text += lines
    if bad:
        text += ["", "Runs excluded because a check failed or the run did not finish:", ""]
        text += ["- `%s` (%s): %s" % (r["run_id"], r["_source"], r.get("status")) for r in bad]
    with open(os.path.join(out, "flock-prefix-summary.md"), "w") as f:
        f.write("\n".join(text) + "\n")
    print("\n".join(text))
    return not bad


def ours_ivc(paths, out):
    rows, bad = [], []
    for p in paths:
        for r in csv.DictReader(open(p)):
            r["_source"] = p
            (rows if r.get("checks_ok") == "True" else bad).append(r)
    groups = {}
    for r in rows:
        groups.setdefault((r["prover"], r["profile"], int(r["n"])), []).append(r)
    summary = []
    for key in sorted(groups, key=lambda k: (k[1], k[2], k[0])):
        g = groups[key]
        s = dict(zip(OURS_GROUP, key), runs=len(g))
        s["same_bytes"] = len({(r["publications_sha256"], r["presentation_sha256"]) for r in g}) == 1
        for col, *_ in OURS_METRICS:
            v = [x for x in (num(r.get(col)) for r in g) if x is not None]
            s[col + "_median"] = statistics.median(v) if v else None
            s[col + "_min"] = min(v) if v else None
            s[col + "_max"] = max(v) if v else None
        summary.append(s)
    os.makedirs(out, exist_ok=True)
    cols = OURS_GROUP + ["runs", "same_bytes"] + [c + sfx for c, *_ in OURS_METRICS for sfx in ("_median", "_min", "_max")]
    with open(os.path.join(out, "ours-ivc-summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for s in summary:
            w.writerow({k: "" if s.get(k) is None else s[k] for k in cols})
    head = ["metric"] + ["%s, %s, N=%d (%d run%s)" % (s["prover"], s["profile"].replace("native-paired-bcgm-g20", "g20"),
                                                      s["n"], s["runs"], "s" if s["runs"] > 1 else "") for s in summary]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for col, label, scale, digits in OURS_METRICS:
        cells = [label]
        for s in summary:
            m, lo, hi = s[col + "_median"], s[col + "_min"], s[col + "_max"]
            c = fmt(m, scale, digits)
            if s["runs"] > 1 and lo is not None and hi is not None and lo != hi:
                c += " [%s–%s]" % (fmt(lo, scale, digits), fmt(hi, scale, digits))
            cells.append(c)
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("| " + " | ".join(["same bytes in every run"] + ["yes" if s["same_bytes"] else "NO" for s in summary]) + " |")
    text = ["# Our IVC prover, publication every 100 hashes", "",
            "Generated by `results/followup/tables.py ours-ivc` from %s." % ", ".join("`%s`" % p for p in paths),
            "Median over runs, with [min–max] when the runs differ. Only runs whose checks all passed are included.", ""]
    text += lines
    if bad:
        text += ["", "Runs excluded because a check failed or the run did not finish:", ""]
        text += ["- `%s` (%s): %s %s" % (r["run_id"], r["_source"], r.get("status"), r.get("check_error") or "") for r in bad]
    with open(os.path.join(out, "ours-ivc-summary.md"), "w") as f:
        f.write("\n".join(text) + "\n")
    print("\n".join(text))
    return not bad

NOVA_GROUP = ["system", "mode", "n", "compress_every"]
NOVA_METRICS = [
    ("prover_s", "prover, setup included (s)", 1, 1),
    ("prover_excl_setup_s", "prover, setup excluded (s)", 1, 1),
    ("wall_s", "prover process wall (s)", 1, 1),
    ("setup_s", "setup (s)", 1, 2),
    ("compression_keygen_s", "compression keys (s)", 1, 2),
    ("fold_s", "folding (s)", 1, 1),
    ("compress_s", "compression (s)", 1, 1),
    ("io_s", "serialize and write (s)", 1, 2),
    ("cpu_s", "prover CPU (s)", 1, 0),
    ("peak_rss", "prover peak RSS, VmHWM (MiB)", 1 / 2**20, 0),
    ("process_peak_rss", "prover peak RSS, wait4 (MiB)", 1 / 2**20, 0),
    ("latency_max_ms", "longest wait for a proof (ms)", 1, 0),
    ("releases_n", "proofs released", 1, 0),
    ("proof_bytes", "final proof (bytes)", 1, 0),
    ("cumulative_bytes", "all proofs (bytes)", 1, 0),
    ("verifier_material_bytes", "verifier material (bytes)", 1, 0),
    ("verify_ms", "verify final (ms)", 1, 1),
    ("verify_steady_ms_median", "verify final, steady median (ms)", 1, 1),
    ("verify_all_s", "verify all proofs (s)", 1, 2),
    ("verifier_setup_s", "verifier setup (s)", 1, 2),
    ("fresh_verify_s", "verifier process, fresh total (s)", 1, 2),
    ("verifier_peak_rss", "verifier peak RSS (MiB)", 1 / 2**20, 0),
]


def nova_records(paths):
    """record.json files of baselines/native.py's Nova modes, found under the given directories (or given directly)."""
    found = []
    for p in paths:
        if os.path.isfile(p):
            found.append(p)
        for root, _, files in os.walk(p):
            found += [os.path.join(root, f) for f in files if f == "record.json"]
    rows = []
    for f in sorted(set(found)):
        r = json.load(open(f))
        if not str(r.get("schema", "")).startswith("nova_sha256_modes/"):
            continue
        r["_source"] = f
        r["io_s"] = sum(num(r.get(k)) or 0 for k in ("serialize_s", "write_s", "fsync_s"))
        r["latency_max_ms"] = (r.get("latency_ms_summary") or {}).get("max")
        r["releases_n"] = r.get("proofs_verified")
        r["verifier_material_bytes"] = (r.get("verifier_material") or {}).get("bytes")
        r["verify_ms"] = None if r.get("verify_s") is None else 1000 * r["verify_s"]
        steady = [x for x in (r.get("verify_steady_ms") or []) if x is not None]
        r["verify_steady_ms_median"] = statistics.median(steady) if steady else None
        rows.append(r)
    return rows


def nova(paths, out):
    rows = nova_records(paths)
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r.get(k) for k in NOVA_GROUP), []).append(r)
    summary = []
    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], k[3] or 0)):
        g = groups[key]
        s = dict(zip(NOVA_GROUP, key), runs=len(g))
        s["hwm_reset"] = ",".join(sorted({"yes" if (r.get("hwm_reset") or {}).get("ok") else "no" for r in g}))
        s["same_final_bytes"] = len({r.get("proof_bytes") for r in g}) == 1
        for col, *_ in NOVA_METRICS:
            v = [x for x in (num(r.get(col)) for r in g) if x is not None]
            s[col + "_median"] = statistics.median(v) if v else None
            s[col + "_min"] = min(v) if v else None
            s[col + "_max"] = max(v) if v else None
        summary.append(s)
    os.makedirs(out, exist_ok=True)
    cols = NOVA_GROUP + ["runs", "hwm_reset", "same_final_bytes"] + [c + sfx for c, *_ in NOVA_METRICS
                                                                      for sfx in ("_median", "_min", "_max")]
    with open(os.path.join(out, "nova-summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for s in summary:
            w.writerow({k: "" if s.get(k) is None else s[k] for k in cols})
    label = {"nova-bn254": "BN254", "nova-pasta": "Pasta"}
    head = ["metric"] + ["%s, %s%s, N=%d (%d run%s)" % (label.get(s["system"], s["system"]), s["mode"],
                                                        " %d" % s["compress_every"] if s["mode"] == "compress-every" else "",
                                                        s["n"], s["runs"], "s" if s["runs"] > 1 else "") for s in summary]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for col, lab, scale, digits in NOVA_METRICS:
        cells = [lab]
        for s in summary:
            m, lo, hi = s[col + "_median"], s[col + "_min"], s[col + "_max"]
            c = fmt(m, scale, digits)
            if s["runs"] > 1 and lo is not None and hi is not None and lo != hi:
                c += " [%s–%s]" % (fmt(lo, scale, digits), fmt(hi, scale, digits))
            cells.append(c)
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("| " + " | ".join(["VmHWM reset before folding"] + [s["hwm_reset"] for s in summary]) + " |")
    text = ["# Nova (baselines/native.py modes)", "",
            "Generated by `results/followup/tables.py nova` from %d record.json files under %s."
            % (len(rows), ", ".join("`%s`" % p for p in paths)),
            "Median over runs, with [min–max] when the runs differ. native.py checks every claimed digest against "
            "hashlib and verifies every proof in a new process, so every record is of a checked run.", ""]
    text += lines
    with open(os.path.join(out, "nova-summary.md"), "w") as f:
        f.write("\n".join(text) + "\n")
    print("\n".join(text))
    return bool(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table", choices=["flock-prefix", "ours-ivc", "nova"])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ok = {"flock-prefix": flock_prefix, "ours-ivc": ours_ivc, "nova": nova}[a.table](a.runs, a.out)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
