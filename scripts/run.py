#!/usr/bin/env python3
"""Prove the benchmark chain locally or verify the published final proofs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "checks"
EXPECTED = json.loads((CHECKS / "expected.json").read_text())
DEFAULT = "native-paired-bcgm-g20"
BATCH = 100
# Fields of a run in expected.json that do not depend on the cadence: the
# final proof, its negative checks and the digest of all states. The others
# (publications and their totals) are those of BATCH hashes per publication.
CADENCE_FREE = ("public_bytes", "presentation_sha256", "negative_checks", "chain_hash")


def require(actual, expected, field):
    if actual != expected:
        raise ValueError(f"{field} was {actual!r}, expected {expected!r}")


def check_proof(path, record, endpoint):
    data = path.read_bytes()
    require(len(data), record["public_bytes"], "final proof length")
    require(data[:32], endpoint, "final state in proof")
    require(hashlib.sha256(data).hexdigest(), record["presentation_sha256"], "final proof digest")


def chain(n, batch=BATCH):
    """Compute the trajectory independently of Rust, including partial last batches."""
    state = bytes(32)
    trace = hashlib.sha256()
    for step in range(1, n + 1):
        state = hashlib.sha256(state).digest()
        trace.update(state)
        if step % batch == 0 or step == n:
            yield step, state, trace.hexdigest()


def cover(t, cutoff, cap):
    """Choose the longest aligned, ready span at each left boundary."""
    start = 0
    while start + cutoff <= t:
        size = cutoff
        best = 0
        while size <= t - start and (cap is None or size <= cap):
            pair = (size.bit_length() - cutoff.bit_length()) % 2 == 1
            delay = size // (4 if pair else 2)
            scheduled = size == cap or pair or (start // size) % 2 == 0
            if scheduled and start % size == 0 and start + size + delay <= t:
                best = size
            size *= 2
        if not best:
            return
        yield best
        start += best


def check_run(data, final, profile, n, low_memory, bounded, publications=None, batch=BATCH):
    expected = EXPECTED[profile][str(n)]
    for field, value in {
        "profile": profile, "n": n, "seed": bytes(32).hex(), "batch": batch,
        "prover": "low-memory" if low_memory else "cached", "bounded": bounded,
    }.items():
        require(data[field], value, field)
    cap = int(profile.split("-cap")[1]) if "-cap" in profile else None
    cutoff = 64 if n == 1284 else min(n // 4, 4096)
    require((data["cap"], data["cutoff"]), (cap, cutoff), "schedule")
    lengths = {p["n"]: p["bytes"] for p in data["plans"]}
    steps = data["steps"]
    require(len(steps), (n + batch - 1) // batch, "number of publications")
    digest = hashlib.sha256()
    for index, (step, (i, state, trace)) in enumerate(zip(steps, chain(n, batch)), start=1):
        require((step["t"], step["hashes"], step["digest"]), (index, i, state.hex()),
                f"state at publication {index}")
        spans = list(cover(i, cutoff, cap))
        require(step["certs"], spans, f"spans at publication {index}")
        require(step["replay"], i - sum(spans), "hashes replayed")
        require(step["public_bytes"], 32 + sum(lengths[size] for size in spans), "publication size")
        if publications is not None:
            blob = (publications / f"{profile}-{n}-{index}.bin").read_bytes()
            require(blob[:32], state, "published endpoint")
            require(len(blob), step["public_bytes"], "publication length")
            digest.update(blob)
    require(data["digest"], state.hex(), "final digest")
    require(data["chain_hash"], trace, "digest of all intermediate states")
    if publications is not None:
        require(digest.hexdigest(), data["publications_sha256"], "saved publications")
    sizes = [s["public_bytes"] for s in steps]
    observed = dict(data, publication_bytes_sum=sum(sizes), publication_bytes_max=max(sizes))
    for key, value in expected.items():
        if batch == BATCH or key in CADENCE_FREE:
            require(observed[key], value, key)
    check_proof(final, expected, state)


def verifier(cmd, path, env):
    return subprocess.run([*cmd, str(path)], env=env, check=True,
                          stdout=subprocess.PIPE, text=True).stdout.strip()


def run(args, out, env):
    n, profile = args.n, args.profile
    cmd = [str(args.binary.resolve()), str(n), "--profile", profile]
    proof = out / "final.bin"
    flags = (["--low-memory"] if args.low_memory else []) + (["--bounded"] if args.bounded else [])
    # Only a cadence other than the default is passed, to prover and verifier.
    cadence = ["--batch", str(args.batch)] if args.batch != BATCH else []
    proving_env = dict(env, IVC17_SAVE_CERTIFICATE=str(proof))
    publications = None
    if args.save_all:
        publications = out / "publications"
        publications.mkdir()
        proving_env["IVC17_SAVE_ALL"] = str(publications)
    with (out / "prover.json").open("x") as result, (out / "prover.log").open("x") as log:
        start = time.monotonic()
        process = subprocess.run(cmd + flags + cadence, env=proving_env, stdout=result, stderr=log)
        wall = time.monotonic() - start
    if process.returncode:
        raise RuntimeError((out / "prover.log").read_text()[-1500:])
    data = json.loads((out / "prover.json").read_text())
    check_run(data, proof, profile, n, args.low_memory, args.bounded, publications, args.batch)
    checks = [verifier(cmd + cadence, proof, env) for _ in range(3)]
    (out / "verification.txt").write_text("\n".join(checks) + "\n")
    times = [float(s.split(" in ")[-1].split()[0]) for s in checks]
    internal = sum(step["verify_ms"] for step in data["steps"]) / 1000
    report = {
        "profile": profile, "n": n, "workers": data["workers"], "mode": data["prover"],
        "bounded": args.bounded, "saved_all": args.save_all, "publications": data["updates"],
        "wall_s": wall, "self_verify_s": internal, "prover_s": wall - internal,
        "longest_update_ms": max(step["prove_ms"] for step in data["steps"]),
        "final_bytes": data["public_bytes"], "verify_ms": statistics.median(times),
        "peak_live_heap_bytes": data["peak_heap_bytes"],
        "publications_sha256": data["publications_sha256"],
    }
    if args.batch != BATCH:
        report["batch"] = args.batch
    text = json.dumps(report, indent=2)
    (out / "summary.json").write_text(text + "\n")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path,
                        default=ROOT / "prover/hashchain/target/release/background_sha256")
    parser.add_argument("--fixtures", action="store_true", help="verify the two bundled final proofs")
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--profile", default=DEFAULT, choices=list(EXPECTED))
    parser.add_argument("--low-memory", action="store_true")
    parser.add_argument("--bounded", action="store_true")
    parser.add_argument("--save-all", action="store_true", help="also save and check every publication")
    parser.add_argument("--batch", type=int, default=BATCH,
                        help="hashes per publication (default 100; other values for the sweep profiles, "
                             "checked against expected.json on the final proof and the chain only)")
    parser.add_argument("--out", type=Path, help="new output directory, temporary by default")
    args = parser.parse_args()
    if not args.binary.is_file():
        parser.error("Build background_sha256 first, or specify --binary.")
    env = {k: v for k, v in os.environ.items() if not k.startswith("IVC17_")}
    env.setdefault("RAYON_NUM_THREADS", "4")
    if args.fixtures:
        for profile in (DEFAULT, "native-t128"):
            proof = CHECKS / f"{profile}-16384.bin"
            endpoint = list(chain(16384))[-1][1]
            check_proof(proof, EXPECTED[profile]["16384"], endpoint)
            print(profile, verifier([str(args.binary.resolve()), "16384", "--profile", profile], proof, env))
        return
    if str(args.n) not in EXPECTED[args.profile]:
        parser.error(f"Supported lengths for {args.profile} are {', '.join(EXPECTED[args.profile])}")
    if args.save_all and not args.out:
        parser.error("--save-all requires --out")
    if args.batch < 1:
        parser.error("--batch takes a positive number of hashes")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        run(args, args.out.resolve(), env)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(args, Path(tmp), env)


if __name__ == "__main__":
    main()
