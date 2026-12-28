#!/usr/bin/env python3
"""Prove the whole benchmark chain once with our SNARG and verify that proof.

The baseline for the cost of incrementality: one certificate of all N hashes,
(0, N], under the installed plan for spans of N hashes of the same profile,
by the prover job the IVC run uses for a span of that length (cached, or
--low-memory). For each length and prover the script runs

    background_sha256 N --profile P --one-proof [--low-memory]

with IVC17_SAVE_CERTIFICATE, checks the output against an independent
hashlib trace (endpoint, sizes, digests), checks that both provers give the
same bytes, then verifies the saved proof in fresh processes,

    background_sha256 N --profile P --one-proof FILE

It records the peak RSS of every process (wait4) and adds the proving work of
the IVC runs of the same length, recomputed here from the schedule's rules
and compared with the driver's own count. With --ivc N=DIR (a run.py output
directory), it also gives the ratio of IVC to one-proof prover time.

Any span length the profile installs is accepted (64 to 262,144 for the
default profile), since a single proof of L hashes is also the IVC job of
every span of L hashes. When single proofs of all the span lengths an IVC run
proves were measured (here or in --include directories), models.json gives
that run's proving time as the sum of their times, beside the measured one.

    python3 -IB scripts/one_proof.py --n 1024 --n 4096 --out runs/one-proof
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = "native-paired-bcgm-g20"
PROVERS = ("cached", "low-memory")
# SHA-256 of the one-proof presentation (endpoint, then the certificate of
# (0, N]) for the default profile; both provers gave these bytes. The
# certificates of 512, 4,096 and 8,192 hashes are also those of (0, N] in
# the IVC runs: the first certificate of the final proof at 1,024 hashes,
# of publication 62 at 16,384, and of checks/native-paired-bcgm-g20-16384.bin.
REFERENCE = {
    DEFAULT: {
        256: "b4b976410d1dabc32b6b373306bce8949b18906e33e4dc0a9e9e2a5c5c751a59",
        512: "1d3d886cc2247231ef46830b91c426bc546e5a0b56eacee4d1002bcf42681477",
        1024: "fc84453e7b74db9d676f46298746a9517f5630057bc0365063a99db966c50944",
        4096: "81e621f597b0a4b972af518b5432e4595cf85a478778c22f2a8e87e37b6ea4eb",
        8192: "76aeaceb52b105254d63875feb0cba5f56cf743dd5497cbc126787ad0910a374",
        16384: "2373a4d103727445eec2ecceb7be06d4f71bbefca5f9302a233e315c683f0679",
        65536: "5acf535720bd94f46fc2cdf16e8727258774932f65f9736b2468d7376977300b",
    },
}


def require(actual, expected, field):
    if actual != expected:
        raise ValueError(f"{field} was {actual!r}, expected {expected!r}")


def endpoint(n, start=bytes(32)):
    state = start
    for _ in range(n):
        state = hashlib.sha256(state).digest()
    return state


def schedule(n, cutoff, cap):
    """The IVC run's jobs up to n hashes, from the rules of background.rs.

    An aligned span of 2^level hashes at or above the cutoff is proved if its
    level is the cap, or below the cap and either an odd number of levels
    above the cutoff (pair lengths, delay 1/4 of the span) or a left child
    (delay 1/2). The job starts after the span ends and is ready at the end
    plus the delay. Spans ready by n are proved in full.
    """
    base = cutoff.bit_length() - 1
    top = n.bit_length() - 1 if cap is None else min(n.bit_length() - 1, cap.bit_length() - 1)
    done, pending = {}, []
    for level in range(base, top + 1):
        size = 1 << level
        pair = (level - base) % 2 == 1
        delay = size // 4 if pair else size // 2
        for start in range(0, n - size + 1, size):
            if not (size == cap or pair or (start // size) % 2 == 0):
                continue
            end = start + size
            if end + delay <= n:
                done[size] = done.get(size, 0) + 1
            else:
                pending.append({"start": start, "len": size, "polls": n - end, "delay": delay})
    proved = sum(size * count for size, count in done.items())
    return {
        "proved_spans": [{"len": size, "count": count} for size, count in sorted(done.items())],
        "proved_hashes": proved, "proved_over_n": proved / n,
        "pending": sorted(pending, key=lambda p: (p["len"], p["start"])),
        "pending_hash_equivalents": sum(p["len"] * p["polls"] / p["delay"] for p in pending),
    }


def profiles_at(n):
    """The sweep profiles and their schedules at n, if n is one of their runs."""
    if n not in (1024, 4096, 16384, 65536, 262144):
        return {}
    cutoff = min(n // 4, 4096)
    return {f"{DEFAULT}{suffix}": schedule(n, cutoff, cap)
            for suffix, cap in (("", None), ("-cap8192", 8192), ("-cap4096", 4096))}


def maxrss_bytes(usage):
    return usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def run(cmd, env, stdout, stderr):
    """Run cmd; return (wall seconds, peak RSS bytes of that process)."""
    with open(stdout, "x") as out, open(stderr, "x") as err:
        start = time.monotonic()
        process = subprocess.Popen(cmd, env=env, stdout=out, stderr=err)
        _, status, usage = os.wait4(process.pid, 0)
        wall = time.monotonic() - start
        process.returncode = os.waitstatus_to_exitcode(status)
    if process.returncode:
        raise RuntimeError(f"{' '.join(map(str, cmd))} failed:\n{Path(stderr).read_text()[-1500:]}")
    return wall, maxrss_bytes(usage)


def prove(args, env, n, prover, out):
    out.mkdir()
    proof = out / "one.bin"
    cmd = [str(args.binary), str(n), "--profile", args.profile, "--one-proof"]
    if prover == "low-memory":
        cmd.append("--low-memory")
    wall, rss = run(cmd, dict(env, IVC17_SAVE_CERTIFICATE=str(proof)), out / "prover.json", out / "prover.log")
    data = json.loads((out / "prover.json").read_text())
    end = endpoint(n)
    for field, value in {"mode": "one-proof", "n": n, "profile": args.profile, "prover": prover,
                         "span": [0, n], "seed": bytes(32).hex(), "digest": end.hex()}.items():
        require(data[field], value, field)
    blob = proof.read_bytes()
    require(len(blob), data["public_bytes"], "proof file length")
    require(data["certificate_bytes"], len(blob) - 32, "certificate length")
    require(blob[:32], end, "endpoint in the proof")
    digest = hashlib.sha256(blob).hexdigest()
    require(digest, data["presentation_sha256"], "proof digest")
    reference = REFERENCE.get(args.profile, {}).get(n)
    if reference is not None:
        require(digest, reference, "reference proof digest")
    # The driver's count of the IVC work at n against the one recomputed here.
    for name, work in (data["ivc_schedule"] or {}).items():
        mine = profiles_at(n)[name]
        theirs = dict(work, pending=sorted(work["pending"], key=lambda p: (p["len"], p["start"])))
        for key in ("proved_spans", "proved_hashes", "pending"):
            require(theirs[key], mine[key], f"{name} {key}")
    checks = []
    for i in range(args.verify_runs):
        vcmd = [str(args.binary), str(n), "--profile", args.profile, "--one-proof", str(proof)]
        vwall, vrss = run(vcmd, env, out / f"verify-{i + 1}.json", out / f"verify-{i + 1}.log")
        check = json.loads((out / f"verify-{i + 1}.json").read_text())
        require((check["mode"], check["presentation_sha256"]), ("one-proof-verify", digest), "verified proof")
        checks.append(dict(check, wall_s=vwall, process_peak_rss_bytes=vrss))
    row = {
        "profile": args.profile, "n": n, "prover": prover, "stripes": data["stripes"],
        "workers": data["workers"], "sha256_backend": data["sha256_backend"], "plan": data["plan"],
        "wall_s": wall, "setup_ms": data["setup_ms"], "native_ms": data["native_ms"],
        "prove_ms": data["prove_ms"], "prove_s_with_setup": (data["setup_ms"] + data["native_ms"] + data["prove_ms"]) / 1000,
        "self_verify_ms": data["self_verify_ms"], "polls": data["polls"], "delay": data["delay"],
        "certificate_bytes": data["certificate_bytes"], "proof_bytes": len(blob), "proof_sha256": digest,
        "peak_heap_bytes": data["peak_heap_bytes"], "prove_heap_bytes": data["prove_heap_bytes"],
        "setup_heap_bytes": data["setup_heap_bytes"], "peak_rss_bytes": data["peak_rss_bytes"],
        "process_peak_rss_bytes": rss, "prover_instructions": data["prover_instructions"],
        "verify_ms": statistics.median(c["verify_ms"] for c in checks),
        "verify_ms_all": [c["verify_ms"] for c in checks],
        "verify_setup_ms": statistics.median(c["setup_ms"] for c in checks),
        "verify_wall_s": statistics.median(c["wall_s"] for c in checks),
        "verify_peak_rss_bytes": max(c["process_peak_rss_bytes"] for c in checks),
        "negative_checks": checks[0]["negative_checks"] if checks else None,
        "ivc_schedule": data["ivc_schedule"] or profiles_at(n) or None,
    }
    return row, blob


def ivc_runs(specs):
    """--ivc N=DIR: a run.py output directory (prover.json, summary.json)."""
    runs = {}
    for spec in specs:
        n, _, path = spec.partition("=")
        data = json.loads((Path(path) / "prover.json").read_text())
        summary = json.loads((Path(path) / "summary.json").read_text())
        require(data["n"], int(n), f"length of {path}")
        require(data["bounded"], False, f"bounded flag of {path}")
        runs.setdefault((data["profile"], data["n"], data["prover"]), []).append(
            {"prove_ms": data["prove_ms"], "setup_ms": data["setup_ms"], "prover_s": summary["prover_s"],
             "peak_heap_bytes": data["peak_heap_bytes"], "final_bytes": data["public_bytes"],
             "prover_instructions": data["prover_instructions"]})
    return runs


def models(rows, ivc):
    """Predict each IVC run's proving time from single proofs.

    The IVC run proves the spans of its schedule (profiles_at); a span of L
    hashes is proved by the same job, with the same plan, as a single proof
    of L hashes. Where a single proof of every such length was measured, the
    sum of count * time is the IVC proving time without its scheduling,
    pacing and publication; the measured IVC time is compared with it. The
    same model is made of the instructions the provers retired, where the
    platform counts them (macOS): a comparison independent of machine load.
    """
    times, counted = {}, {}
    for row in rows:
        key = (row["profile"], row["prover"], row["n"])
        times.setdefault(key, []).append(row["prove_ms"])
        if row.get("prover_instructions") is not None:
            counted.setdefault(key, []).append(row["prover_instructions"])
    out = []
    for (profile, prover) in sorted({(r["profile"], r["prover"]) for r in rows}):
        if profile != DEFAULT:
            continue
        for n in (1024, 4096, 16384, 65536, 262144):
            for name, work in profiles_at(n).items():
                need = {s["len"]: s["count"] for s in work["proved_spans"]}
                if not all((profile, prover, length) in times for length in need):
                    continue
                model = sum(count * statistics.median(times[(profile, prover, length)])
                            for length, count in need.items())
                one = times.get((profile, prover, n))
                entry = {"profile": name, "n": n, "prover": prover, "spans": need,
                         "proved_hashes": work["proved_hashes"], "model_prove_ms": model,
                         "one_proof_ms": statistics.median(one) if one else None}
                runs = ivc.get((name, n, prover), [])
                if runs:
                    measured = statistics.median(r["prove_ms"] for r in runs)
                    entry.update(ivc_runs=len(runs), ivc_prove_ms=measured, ivc_over_model=measured / model)
                    if one:
                        entry["ivc_over_one_proof"] = measured / entry["one_proof_ms"]
                if one:
                    entry["model_over_one_proof"] = model / entry["one_proof_ms"]
                if all((profile, prover, length) in counted for length in need):
                    work_model = sum(count * statistics.median(counted[(profile, prover, length)])
                                     for length, count in need.items())
                    entry["model_instructions"] = work_model
                    one_work = counted.get((profile, prover, n))
                    if one_work:
                        entry["one_proof_instructions"] = statistics.median(one_work)
                        entry["model_over_one_proof_instructions"] = work_model / entry["one_proof_instructions"]
                    measured = [r["prover_instructions"] for r in runs if r["prover_instructions"] is not None]
                    if measured:
                        entry["ivc_instructions"] = statistics.median(measured)
                        entry["ivc_over_model_instructions"] = entry["ivc_instructions"] / work_model
                        if one_work:
                            entry["ivc_over_one_proof_instructions"] = (entry["ivc_instructions"]
                                                                        / entry["one_proof_instructions"])
                out.append(entry)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=Path,
                        default=ROOT / "prover/hashchain/target/release/background_sha256")
    parser.add_argument("--profile", default=DEFAULT)
    parser.add_argument("--n", type=int, action="append", help="chain length (repeat); default 1024")
    parser.add_argument("--provers", default=",".join(PROVERS), help="cached, low-memory or both")
    parser.add_argument("--verify-runs", type=int, default=3, help="fresh verifier processes per proof")
    parser.add_argument("--ivc", action="append", default=[], metavar="N=DIR",
                        help="a run.py output directory of the IVC run at N, for the time ratio (repeat)")
    parser.add_argument("--include", action="append", default=[], type=Path, metavar="DIR",
                        help="output directory of an earlier run of this script whose proofs join the "
                             "time model (repeat)")
    parser.add_argument("--out", type=Path, help="new output directory, temporary by default")
    args = parser.parse_args()
    if not args.binary.is_file():
        parser.error("Build background_sha256 first, or specify --binary.")
    args.binary = args.binary.resolve()
    provers = [p for p in args.provers.split(",") if p]
    if not provers or any(p not in PROVERS for p in provers):
        parser.error(f"--provers takes a comma-separated subset of {', '.join(PROVERS)}")
    env = {k: v for k, v in os.environ.items() if not k.startswith("IVC17_")}
    env.setdefault("RAYON_NUM_THREADS", "4")
    ivc = ivc_runs(args.ivc)
    earlier = [row for path in args.include for row in json.loads((path / "summary.json").read_text())]
    if args.out is None:
        with tempfile.TemporaryDirectory() as tmp:
            args.out = Path(tmp) / "out"
            return run_all(args, env, provers, ivc, earlier)
    return run_all(args, env, provers, ivc, earlier)


def run_all(args, env, provers, ivc, earlier):
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for n in args.n or [1024]:
        blobs = {}
        for prover in provers:
            row, blobs[prover] = prove(args, env, n, prover, args.out / f"{prover}-{n}")
            runs = ivc.get((args.profile, n, prover), [])
            if runs:
                ivc_ms = statistics.median(r["prove_ms"] for r in runs)
                ivc_setup = statistics.median(r["setup_ms"] for r in runs)
                row["ivc"] = {"runs": len(runs), "prove_ms": ivc_ms, "setup_ms": ivc_setup,
                              "prover_s": statistics.median(r["prover_s"] for r in runs),
                              "peak_heap_bytes": max(r["peak_heap_bytes"] for r in runs)}
                row["ivc_over_one_prove"] = ivc_ms / row["prove_ms"]
                row["ivc_over_one_with_setup"] = (ivc_ms + ivc_setup) / (1000 * row["prove_s_with_setup"])
            rows.append(row)
            print(f"{n:>7} {prover:<10} setup {row['setup_ms']:8.1f} ms  prove {row['prove_ms'] / 1000:9.2f} s  "
                  f"verify {row['verify_ms']:7.2f} ms  {row['proof_bytes']} B  heap {row['peak_heap_bytes']}  "
                  f"RSS {row['process_peak_rss_bytes']}", flush=True)
        if len(blobs) == 2:
            require(blobs["cached"] == blobs["low-memory"], True, f"identical proofs of the two provers at {n}")
    text = json.dumps(rows, indent=2)
    (args.out / "summary.json").write_text(text + "\n")
    predicted = models(earlier + rows, ivc)
    (args.out / "models.json").write_text(json.dumps(predicted, indent=2) + "\n")
    seconds = lambda ms: "-" if ms is None else f"{ms / 1000:.2f} s"
    for m in predicted:
        ratio, work = m.get("ivc_over_model"), m.get("ivc_over_model_instructions")
        print(f"model {m['profile']} N={m['n']} {m['prover']}: spans {m['spans']} -> {seconds(m['model_prove_ms'])}; "
              f"one proof of N {seconds(m['one_proof_ms'])}; IVC measured {seconds(m.get('ivc_prove_ms'))}"
              + ("" if ratio is None else f", IVC/model {ratio:.3f}")
              + ("" if work is None else f" (instructions {work:.4f}, IVC/one proof "
                                         f"{m.get('ivc_over_one_proof_instructions', float('nan')):.3f})"))
    columns = ["profile", "n", "prover", "workers", "setup_ms", "native_ms", "prove_ms", "verify_ms",
               "verify_setup_ms", "proof_bytes", "proof_sha256", "peak_heap_bytes", "prove_heap_bytes",
               "peak_rss_bytes", "process_peak_rss_bytes", "verify_peak_rss_bytes", "wall_s"]
    lines = [",".join(columns + ["ivc_proved_hashes", "ivc_cap8192_proved_hashes", "ivc_over_one_prove"])]
    for row in rows:
        work = row["ivc_schedule"] or {}
        extra = [work.get(DEFAULT, {}).get("proved_hashes", ""),
                 work.get(DEFAULT + "-cap8192", {}).get("proved_hashes", ""), row.get("ivc_over_one_prove", "")]
        lines.append(",".join("" if row[c] is None else str(row[c]) for c in columns) + ","
                     + ",".join(str(x) for x in extra))
    (args.out / "summary.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
