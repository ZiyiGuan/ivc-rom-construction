#!/usr/bin/env python3
"""Vary how often a proof is requested.

For a chain of N hashes and each cadence B (hashes per publication, the
last publication possibly partial), this runs the IVC prover through

    scripts/run.py --n N --profile P --batch B

which checks every publication's state, certificates, replay and size
against an independent Python trace, and the final proof against
checks/expected.json. It then compares the cadences with one another:

* the final proof is the same bytes for every B: it presents (0, N], whose
  cover does not depend on B;
* at every hash count that two cadences both publish, the publications
  agree in state, certificates, replay and size, and with --save-all in
  their bytes;
* the proving work does not depend on B: in the radix-four clock every
  pending job is polled once per hash, whatever B is. Only the number of
  presentations built, published and checked changes.

Per cadence it records the publications, the hashes in the last update,
the proving time inside the updates (prove_s) and, on macOS, the
instructions they retired (independent of load), the prover process time
without its in-process verification (prover_s, as run.py), that
verification, the cumulative and largest publication bytes, the longest
update (the largest wait for a proof), the fresh verifier's time for the
final proof and the peak live heap. With --one-proof DIR (an output
directory of scripts/one_proof.py with a proof of N hashes) the single
proof of the whole chain joins the table as the reference.

    python3 -IB scripts/cadence.py --n 16384 --out runs/cadence
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = json.loads((ROOT / "checks/expected.json").read_text())
DEFAULT = "native-paired-bcgm-g20"


def require(actual, expected, field):
    if actual != expected:
        raise ValueError(f"{field} was {actual!r}, expected {expected!r}")


def ivc(args, env, batch, out):
    """One checked run.py run at cadence batch; its row, published states and digests."""
    cmd = [sys.executable, "-IB", str(ROOT / "scripts/run.py"), "--binary", str(args.binary),
           "--n", str(args.n), "--profile", args.profile, "--batch", str(batch), "--out", str(out)]
    cmd += (["--low-memory"] if args.low_memory else []) + (["--save-all"] if args.save_all else [])
    with open(out.parent / f"{out.name}.log", "x") as log:
        process = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{(out.parent / f'{out.name}.log').read_text()[-1500:]}")
    summary = json.loads((out / "summary.json").read_text())
    prover = json.loads((out / "prover.json").read_text())
    steps = prover["steps"]
    require((prover["batch"], len(steps)), (batch, -(-args.n // batch)), f"cadence of the run at B={batch}")
    final = (out / "final.bin").read_bytes()
    published = {s["hashes"]: (s["digest"], s["certs"], s["replay"], s["public_bytes"]) for s in steps}
    blobs = {}
    if args.save_all:
        for s in steps:
            blob = (out / "publications" / f"{args.profile}-{args.n}-{s['t']}.bin").read_bytes()
            blobs[s["hashes"]] = hashlib.sha256(blob).hexdigest()
    sizes = [s["public_bytes"] for s in steps]
    row = {
        "profile": args.profile, "n": args.n, "mode": "ivc", "prover": prover["prover"],
        "workers": prover["workers"], "batch": batch, "publications": len(steps),
        "last_update_hashes": args.n - (steps[-2]["hashes"] if len(steps) > 1 else 0),
        "setup_ms": prover["setup_ms"], "prove_s": prover["prove_ms"] / 1000,
        "prover_s": summary["prover_s"], "self_verify_s": summary["self_verify_s"],
        "wall_s": summary["wall_s"], "longest_update_ms": summary["longest_update_ms"],
        "publication_bytes_sum": sum(sizes), "publication_bytes_max": max(sizes),
        "final_bytes": len(final), "final_sha256": hashlib.sha256(final).hexdigest(),
        "fresh_verify_ms": summary["verify_ms"], "peak_heap_bytes": prover["peak_heap_bytes"],
        "publications_sha256": prover["publications_sha256"],
        # Instructions retired by the prover's updates (macOS; null elsewhere).
        "prover_instructions": prover["prover_instructions"],
    }
    return row, published, blobs


def one_proof_rows(path, n, prover):
    """The single proof of (0, N] from a scripts/one_proof.py output directory."""
    rows = [r for r in json.loads((path / "summary.json").read_text()) if r["n"] == n and r["prover"] == prover]
    return [{
        "profile": r["profile"], "n": n, "mode": "one-proof", "prover": prover, "workers": r["workers"],
        "batch": None, "publications": 1, "last_update_hashes": n, "setup_ms": r["setup_ms"],
        "prove_s": r["prove_ms"] / 1000, "longest_update_ms": r["prove_ms"],
        "publication_bytes_sum": r["proof_bytes"], "publication_bytes_max": r["proof_bytes"],
        "final_bytes": r["proof_bytes"], "final_sha256": r["proof_sha256"],
        "fresh_verify_ms": r["verify_ms"], "peak_heap_bytes": r["peak_heap_bytes"],
        "prover_instructions": r.get("prover_instructions"),
    } for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=Path,
                        default=ROOT / "prover/hashchain/target/release/background_sha256")
    parser.add_argument("--profile", default=DEFAULT, choices=list(EXPECTED))
    parser.add_argument("--n", type=int, default=16384)
    parser.add_argument("--batch", type=int, action="append",
                        help="hashes per publication (repeat); default 10, 100, 1000 and N")
    parser.add_argument("--low-memory", action="store_true", help="the replayed prover (same bytes)")
    parser.add_argument("--save-all", action="store_true",
                        help="also save every publication and compare their bytes across cadences")
    parser.add_argument("--one-proof", type=Path, metavar="DIR",
                        help="scripts/one_proof.py output with a proof of N hashes, for the reference row")
    parser.add_argument("--out", type=Path, help="new output directory, temporary by default")
    args = parser.parse_args()
    if not args.binary.is_file():
        parser.error("Build background_sha256 first, or specify --binary.")
    args.binary = args.binary.resolve()
    if str(args.n) not in EXPECTED[args.profile]:
        parser.error(f"Supported lengths for {args.profile} are {', '.join(EXPECTED[args.profile])}")
    batches = sorted(set(args.batch or [10, 100, 1000, args.n]))
    if batches[0] < 1:
        parser.error("--batch takes positive values")
    env = {k: v for k, v in os.environ.items() if not k.startswith("IVC17_")}
    env.setdefault("RAYON_NUM_THREADS", "4")
    if args.out is None:
        with tempfile.TemporaryDirectory() as tmp:
            args.out = Path(tmp) / "out"
            return run_all(args, env, batches)
    return run_all(args, env, batches)


def run_all(args, env, batches):
    args.out.mkdir(parents=True, exist_ok=False)
    rows, published, blobs = [], {}, {}
    for batch in batches:
        row, published[batch], blobs[batch] = ivc(args, env, batch, args.out / f"batch-{batch}")
        rows.append(row)
        print(f"B={batch:>6}: {row['publications']:>5} publications (last {row['last_update_hashes']} hashes)  "
              f"prove {row['prove_s']:.2f} s  prover {row['prover_s']:.2f} s  "
              f"self-verify {row['self_verify_s']:.2f} s  bytes {row['publication_bytes_sum']}  "
              f"longest update {row['longest_update_ms']:.1f} ms  final verify {row['fresh_verify_ms']:.2f} ms",
              flush=True)
    # The final proof and every common prefix agree across the cadences.
    require(len({r["final_sha256"] for r in rows}), 1, "number of distinct final proofs")
    compared = 0
    for a, b in itertools.combinations(batches, 2):
        for h in sorted(published[a].keys() & published[b].keys()):
            require(published[a][h], published[b][h], f"publication of {h} hashes at B={a} and B={b}")
            if args.save_all:
                require(blobs[a][h], blobs[b][h], f"bytes of the publication of {h} hashes at B={a} and B={b}")
            compared += 1
    if args.one_proof:
        rows += one_proof_rows(args.one_proof, args.n, "low-memory" if args.low_memory else "cached")
    report = {"profile": args.profile, "n": args.n, "batches": batches, "rows": rows,
              "final_sha256": rows[0]["final_sha256"], "compared_prefixes": compared,
              "compared_bytes": args.save_all}
    (args.out / "cadence.json").write_text(json.dumps(report, indent=2) + "\n")
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out / "cadence.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Same final proof {rows[0]['final_sha256']} at every cadence; {compared} common prefixes agree"
          + (" byte for byte." if args.save_all else " (state, certificates, replay, size)."))


if __name__ == "__main__":
    main()
