#!/usr/bin/env python3
"""Compare verifying a final proof with replaying the chain natively.

For each length N this measures, in separate fresh processes,

* native replay of all N hashes from the zero seed with replay_sha256, which
  runs the verifier's own replay function (same crate, features and SHA-256
  backend), timing a cold first call and R repeats in each process;
* native replay of only the hashes of the last update (24, 96 and 84 at
  1,024, 4,096 and 16,384 hashes), from the previous published state, and of
  the hashes the verifier itself recomputes, from where that stretch starts;
* final verification of the saved presentation with background_sha256 and
  IVC17_VERIFY_SPLIT=V: setup, then V verifications, each split into direct
  replay of the uncovered hashes, certificate checks (parsing included) and
  framing;
* the wall time of every process, and of an empty replay process for the
  startup cost.

Two verifiers are described. A fresh verifier knows only the seed and checks
the whole prefix (0, N]: compare its verification with full replay. A
verifier that already trusts the previous endpoint only needs the new hashes:
compare its replay of the last update with verifying the new presentation.

Presentations come from --presentation N=FILE, the bundled fixture at 16,384,
or a run of scripts/run.py (the IVC prover; with --low-memory its replayed
prover, which gives the same bytes in far less memory). Every presentation is
checked against expected.json, which lists the lengths each profile supports
(1,024 to 262,144 for the sweep profiles, capped and uncapped).

    python3 -IB scripts/replay_vs_verify.py --out runs/e5-replay
"""
import argparse
import csv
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
CHECKS = ROOT / "checks"
EXPECTED = json.loads((CHECKS / "expected.json").read_text())
DEFAULT = "native-paired-bcgm-g20"
BATCH = 100


def require(actual, expected, field):
    if actual != expected:
        raise ValueError(f"{field} was {actual!r}, expected {expected!r}")


def trace(n):
    """hashlib states 0..n of the chain from 32 zero bytes."""
    states = [bytes(32)]
    for _ in range(n):
        states.append(hashlib.sha256(states[-1]).digest())
    return states


def run(cmd, env, out_dir, label):
    """Run cmd with stdout and stderr in files; return (wall s, peak RSS bytes, stdout)."""
    out, err = out_dir / f"{label}.out", out_dir / f"{label}.err"
    with open(out, "x") as stdout, open(err, "x") as stderr:
        start = time.monotonic()
        process = subprocess.Popen(cmd, env=env, stdout=stdout, stderr=stderr)
        _, status, usage = os.wait4(process.pid, 0)
        wall = time.monotonic() - start
        process.returncode = os.waitstatus_to_exitcode(status)
    if process.returncode:
        raise RuntimeError(f"{' '.join(map(str, cmd))} failed:\n{err.read_text()[-1500:]}")
    rss = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return wall, rss, out.read_text()


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def replays(args, env, out_dir, label, count, start, end):
    """Fresh replay_sha256 processes; per-process cold, median and min."""
    rows = []
    for i in range(args.processes):
        cmd = [str(args.replay), str(count), "--start", start.hex(), "--expect", end.hex(),
               "--repeat", str(args.repeat)]
        wall, rss, text = run(cmd, env, out_dir, f"{label}-{i + 1}")
        data = json.loads(text)
        require((data["n"], data["digest"], data["checked"]), (count, end.hex(), True), label)
        rows.append(dict(data, wall_ms=1000 * wall, startup_ms=1000 * wall - data["main_ms"], rss_bytes=rss))
    return {
        "hashes": count, "start": start.hex(), "processes": rows,
        "cold_ms": median(r["cold_ms"] for r in rows), "median_ms": median(r["median_ms"] for r in rows),
        "min_ms": min(r["min_ms"] if r["min_ms"] is not None else r["cold_ms"] for r in rows),
        "per_hash_ns": median(r["per_hash_ns_median"] for r in rows),
        "startup_ms": median(r["startup_ms"] for r in rows), "wall_ms": median(r["wall_ms"] for r in rows),
        "sha256_backend": rows[0]["sha256_backend"],
    }


def presentation(args, env, n, out_dir):
    given = dict(spec.split("=", 1) for spec in args.presentation)
    if str(n) in given:
        return Path(given[str(n)]).resolve(), "given"
    fixture = CHECKS / f"{args.profile}-{n}.bin"
    if fixture.is_file():
        return fixture, "bundled fixture"
    run_dir = out_dir / f"ivc-{args.profile}-{n}"
    cmd = [sys.executable, "-IB", str(ROOT / "scripts/run.py"), "--binary", str(args.binary),
           "--n", str(n), "--profile", args.profile, "--out", str(run_dir)]
    cmd += ["--low-memory"] if args.low_memory else []
    subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
    return run_dir / "final.bin", "scripts/run.py"


def measure(args, env, n, out_dir):
    record = EXPECTED[args.profile][str(n)]
    path, source = presentation(args, env, n, out_dir)
    blob = path.read_bytes()
    require(len(blob), record["public_bytes"], f"length of {path}")
    require(hashlib.sha256(blob).hexdigest(), record["presentation_sha256"], f"digest of {path}")
    states = trace(n)
    require(blob[:32], states[n], "endpoint of the presentation")
    prev = (n - 1) // BATCH * BATCH
    # Verification in fresh processes, split into its parts.
    verify = []
    for i in range(args.processes):
        cmd = [str(args.binary), str(n), "--profile", args.profile, str(path)]
        wall, rss, text = run(cmd, dict(env, IVC17_VERIFY_SPLIT=str(args.verify_repeat)), out_dir,
                              f"verify-{n}-{i + 1}")
        human, split = text.strip().splitlines()[-2:]
        data = json.loads(split)
        require((data["mode"], data["n"], data["presentation_sha256"]),
                ("verify-split", n, record["presentation_sha256"]), "verifier output")
        require(data["negative_checks"], record["negative_checks"], "negative checks")
        verify.append(dict(data, wall_ms=1000 * wall, rss_bytes=rss, line=human))
    first = verify[0]
    covered = sum(c[1] for c in first["cover"] if c[2])
    require(covered + first["replay_hashes"], n, "cover of the presentation")
    # The replayed pieces form one stretch at the end of the cover.
    stretch = first["replayed"][0][0] if first["replayed"] else n
    require(sum(k for _, k in first["replayed"]), n - stretch, "replayed stretch")

    def part(key, cold):
        values = [v["samples"][0][key] if cold else median(s[key] for s in v["samples"][1:] or v["samples"])
                  for v in verify]
        return median(values)

    def least(key):
        return min(s[key] for v in verify for s in v["samples"])

    full = replays(args, env, out_dir, f"replay-{n}-full", n, states[0], states[n])
    new = replays(args, env, out_dir, f"replay-{n}-new", n - prev, states[prev], states[n])
    inner = replays(args, env, out_dir, f"replay-{n}-uncovered", n - stretch, states[stretch], states[n])
    require(full["sha256_backend"], first["sha256_backend"], "SHA-256 backend of the two binaries")
    verification = {
        "cold": {key: part(key, True) for key in ("total_ms", "replay_ms", "check_ms", "framing_ms")},
        "warm": {key: part(key, False) for key in ("total_ms", "replay_ms", "check_ms", "framing_ms")},
        "min_total_ms": least("total_ms"),
        "setup_ms": median(v["setup_ms"] for v in verify),
        "read_ms": median(v["read_ms"] for v in verify),
        "endpoint_ms": median(v["endpoint_ms"] for v in verify),
        "wall_ms": median(v["wall_ms"] for v in verify),
        "startup_ms": median(v["wall_ms"] - v["in_process_ms"] for v in verify),
        "rss_bytes": max(v["rss_bytes"] for v in verify),
        "certificates": first["certificates"], "replay_hashes": first["replay_hashes"],
        "cover": first["cover"], "processes": verify,
    }
    warm, cold = verification["warm"], verification["cold"]
    summary = {
        "profile": args.profile, "n": n, "presentation": str(path), "source": source,
        "presentation_bytes": len(blob), "presentation_sha256": record["presentation_sha256"],
        "sha256_backend": full["sha256_backend"], "workers": first["workers"],
        "certificates": first["certificates"], "uncovered_hashes": first["replay_hashes"],
        "new_hashes": n - prev,
        # A fresh verifier: the whole prefix (0, N] from the seed.
        "fresh_replay_cold_ms": full["cold_ms"], "fresh_replay_median_ms": full["median_ms"],
        "fresh_replay_min_ms": full["min_ms"], "replay_ns_per_hash": full["per_hash_ns"],
        "fresh_verify_cold_ms": cold["total_ms"], "fresh_verify_median_ms": warm["total_ms"],
        "fresh_verify_min_ms": verification["min_total_ms"],
        "verify_proof_checks_median_ms": warm["check_ms"], "verify_replay_median_ms": warm["replay_ms"],
        "verify_framing_median_ms": warm["framing_ms"],
        "verify_proof_checks_cold_ms": cold["check_ms"], "verify_replay_cold_ms": cold["replay_ms"],
        "verify_setup_ms": verification["setup_ms"],
        "control_replay_of_uncovered_median_ms": inner["median_ms"],
        "fresh_ratio_verify_over_replay": warm["total_ms"] / full["median_ms"],
        "fresh_ratio_cold": cold["total_ms"] / full["cold_ms"],
        "fresh_ratio_with_setup": (verification["setup_ms"] + cold["total_ms"]) / full["cold_ms"],
        # A verifier that trusts the previous endpoint: only the new hashes.
        "trusting_replay_median_ms": new["median_ms"], "trusting_replay_cold_ms": new["cold_ms"],
        "trusting_ratio_verify_over_replay": warm["total_ms"] / new["median_ms"],
        # Process costs: wall time minus the time from main (replay) or from
        # setup (verifier) to the output; the verifier's process also runs
        # its V verifications and the negative checks.
        "replay_startup_ms": full["startup_ms"], "verify_startup_ms": verification["startup_ms"],
        "verify_rss_bytes": verification["rss_bytes"],
    }
    return summary, {"summary": summary, "verification": verification, "replay_full": full,
                     "replay_new": new, "replay_uncovered": inner}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    release = ROOT / "prover/hashchain/target/release"
    parser.add_argument("--binary", type=Path, default=release / "background_sha256")
    parser.add_argument("--replay", type=Path, default=release / "replay_sha256")
    parser.add_argument("--profile", default=DEFAULT, choices=list(EXPECTED))
    parser.add_argument("--n", type=int, action="append", help="chain length (repeat); default 1024, 4096, 16384")
    parser.add_argument("--presentation", action="append", default=[], metavar="N=FILE",
                        help="saved final presentation for length N")
    parser.add_argument("--low-memory", action="store_true",
                        help="make missing presentations with run.py --low-memory (same bytes)")
    parser.add_argument("--processes", type=int, default=5, help="fresh processes per measurement")
    parser.add_argument("--repeat", type=int, default=201, help="replay calls per process after the cold one")
    parser.add_argument("--verify-repeat", type=int, default=21, help="verifications per process")
    parser.add_argument("--out", type=Path, help="new output directory, temporary by default")
    args = parser.parse_args()
    for path in (args.binary, args.replay):
        if not path.is_file():
            parser.error(f"Build {path.name} first (cargo build --release --locked --features hw-sha,heap "
                         "--bin background_sha256 --bin replay_sha256), or specify its path.")
    args.binary, args.replay = args.binary.resolve(), args.replay.resolve()
    env = {k: v for k, v in os.environ.items() if not k.startswith("IVC17_")}
    env.setdefault("RAYON_NUM_THREADS", "4")
    lengths = args.n or [1024, 4096, 16384]
    for n in lengths:
        if str(n) not in EXPECTED[args.profile]:
            parser.error(f"Supported lengths for {args.profile} are {', '.join(EXPECTED[args.profile])}")
    if args.out is None:
        with tempfile.TemporaryDirectory() as tmp:
            args.out = Path(tmp) / "out"
            return run_all(args, env, lengths)
    return run_all(args, env, lengths)


def run_all(args, env, lengths):
    args.out.mkdir(parents=True, exist_ok=False)
    # The cost of starting and ending a process that does nothing.
    empty = replays(args, env, args.out, "replay-empty", 0, bytes(32), bytes(32))
    rows, raw = [], {"empty_process": empty, "lengths": {}}
    for n in lengths:
        row, raw["lengths"][str(n)] = measure(args, env, n, args.out)
        row["empty_process_wall_ms"] = empty["wall_ms"]
        rows.append(row)
        print(f"{n:>7} hashes  replay {row['fresh_replay_median_ms']:.4f} ms (cold {row['fresh_replay_cold_ms']:.4f})  "
              f"verify {row['fresh_verify_median_ms']:.3f} ms = checks {row['verify_proof_checks_median_ms']:.3f} "
              f"+ replay {row['verify_replay_median_ms']:.4f} ({row['uncovered_hashes']} hashes) "
              f"+ framing {row['verify_framing_median_ms']:.4f}  ratio {row['fresh_ratio_verify_over_replay']:.1f}x  "
              f"| trusting: {row['new_hashes']} new hashes {row['trusting_replay_median_ms']:.4f} ms, "
              f"ratio {row['trusting_ratio_verify_over_replay']:.0f}x", flush=True)
    (args.out / "e5.json").write_text(json.dumps(raw, indent=2) + "\n")
    with open(args.out / "e5.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
