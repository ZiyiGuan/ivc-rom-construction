#!/usr/bin/env python3
"""Run one Nova or Plonky2 measurement. See README.md for build commands.

The default --mode archived repeats the archived configurations. The Nova modes below use the
same circuit and B-hash folds, run no checks in the prover process and verify in a new one.
BN254 hands that verifier the parameters or verifier key of its in-process SRS.

  fold-only          no compression keys or compression: setup, folds, then the final folded
                     instance and witness written once (its uncompressed proof)
  compress-once      one compressed proof after the last update (cadence = number of updates)
  compress-each      a compressed proof after every update (the archived BN254 cadence)
  compress-every     a compressed proof after every M-th update and the last (--every M)
  uncompressed-each  the uncompressed proof written after every update; the verifier checks
                     them all after the run (k proofs of about 163 MB each at B = 100)
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
MODES = ["fold-only", "compress-once", "compress-each", "compress-every", "uncompressed-each"]
SCHEMA = "nova_sha256_modes/1"


def summarize(result, n, batch):
    """Check the workload and subtract the same timers as in the reported runs."""
    schedule = list(range(batch, n, batch)) + [n]
    digest = bytes(32)
    for _ in range(n):
        digest = hashlib.sha256(digest).digest()
    if result["n"] != n or result["batch"] != batch:
        raise ValueError("Unexpected chain or publication length")
    if "publications" in result:
        rows = result["publications"]
        final = result["final"]["digest"]
        size = result["final"]["proof_bytes"]
        times = [p["verify_ms"] for p in rows]
    elif "per_update_compression" in result:
        rows = result["per_update_compression"]["updates"]
        final = result["digest"]
        size = rows[-1]["bytes"]
        times = [p["verify_ms"] for p in rows]
    else:
        rows, schedule = [], []
        final = result["digest"]
        size = result["compression"]["bytes"]
        times = result["compression"]["verify_ms"]
    if final != digest.hex() or [p["hashes"] for p in rows] != schedule:
        raise ValueError("Unexpected chain digest or proof schedule")
    return {"digest": final, "verification_in_prover_s": sum(times) / 1000,
            "final_proof_bytes": size}


def chain(counts):
    """Hex digests of the hashlib chain after each of the given numbers of hashes."""
    digest, done, out = bytes(32), 0, {}
    for count in sorted(set(counts)):
        for _ in range(count - done):
            digest = hashlib.sha256(digest).digest()
        done = count
        out[count] = digest.hex()
    return out


def timed(command, env, cwd, stdout, stderr):
    """Run to completion. Return the wall time and this child's own rusage from wait4."""
    start = time.monotonic()
    with subprocess.Popen(command, env=env, cwd=cwd, stdout=stdout, stderr=stderr) as proc:
        _, status, usage = os.wait4(proc.pid, 0)
        wall = time.monotonic() - start
        proc.returncode = os.waitstatus_to_exitcode(status)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command)
    return wall, usage


def maxrss(usage):
    """Peak resident bytes: ru_maxrss counts bytes on macOS and KiB on Linux."""
    return usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def last_json(path):
    """The JSON record on the last line. A G2 subgroup check in halo2curves 0.9.0 prints 62
    booleans to stdout whenever a BN254 SRS is read, before the verifier prints its record."""
    return json.loads(path.read_text().strip().splitlines()[-1])


def check(ok, what):
    if not ok:
        raise ValueError(what)


def run_mode(a, prover, env, out):
    """One Nova measurement mode: the prover, then the verifier in a new process."""
    backend = "bn254-hyperkzg" if a.system == "nova-bn254" else "pasta-ipa"
    k = -(-a.n // a.batch)
    every = {"compress-once": k, "compress-each": 1, "compress-every": a.every}.get(a.mode)
    hashes = [min(i * a.batch, a.n) for i in range(1, k + 1)]
    if every:
        due = [i for i in range(1, k + 1) if i % every == 0 or i == k]
    else:
        due = [k] if a.mode == "fold-only" else list(range(1, k + 1))
    expected = chain(hashes)
    command = [prover, str(a.n), str(a.batch)]
    settings = {"IVC17_NOVA_BACKEND": backend, "IVC17_NOVA_MODE": a.mode, "IVC17_NOVA_OUT": "."}
    if a.mode == "compress-every":
        settings["IVC17_NOVA_EVERY"] = str(a.every)
    if a.hwm_reset:
        settings["IVC17_NOVA_HWM_RESET"] = "1"
    if a.keygen_probe:
        settings["IVC17_NOVA_KEYGEN_PROBE"] = "1"
    with (out / "prover.stdout").open("w") as stdout, (out / "prover.stderr").open("w") as stderr:
        wall, usage = timed(command, dict(env, **settings), out, stdout, stderr)
    raw = json.loads((out / "prover.stdout").read_text())
    claims = json.loads((out / "claims.json").read_text())
    check(raw["schema"] == SCHEMA == claims["schema"] and raw["mode"] == a.mode
          and raw["backend"] == backend and (raw["n"], raw["batch"]) == (a.n, a.batch),
          "Unexpected prover record")
    check(raw["folds"] == raw["updates"] == k and raw["compress_every"] == every,
          "Unexpected fold count or compression cadence")
    rows = claims["proofs"]
    check([p["update"] for p in rows] == due
          and [p["hashes"] for p in rows] == [hashes[i - 1] for i in due],
          "Unexpected proof schedule")
    check(all(p["digest"] == expected[p["hashes"]] for p in rows)
          and raw["digest"] == expected[a.n], "Claimed digests differ from hashlib")
    check(raw["short_proofs"] == (len(due) if every else 0), "Unexpected proof count")

    verify = {"IVC17_NOVA_BACKEND": backend, "IVC17_NOVA_VERIFY": ".",
              "IVC17_NOVA_VERIFY_REPEATS": str(a.verify_repeats)}
    if a.mode == "uncompressed-each" and not a.keep_proofs:
        verify["IVC17_NOVA_DELETE_VERIFIED"] = "1"
    with (out / "verify.stdout").open("w") as stdout, (out / "verify.stderr").open("w") as stderr:
        verify_wall, verify_usage = timed(command, dict(env, **verify), out, stdout, stderr)
    v = last_json(out / "verify.stdout")
    checked = v["proofs"]
    check(v["schema"] == SCHEMA and v["mode"] == a.mode and v["verified"] == len(due)
          and [p["update"] for p in checked] == due
          and all(p["digest"] == expected[p["hashes"]] for p in checked)
          and [p["bytes"] for p in checked] == [p["bytes"] for p in rows]
          and all(r["sha256"] in (None, p["sha256"])
                  for r, p in zip(raw["releases_detail"], checked)),
          "Verification does not match the claims")

    keys = ["setup_policy", "releases", "short_proofs", "uncompressed_proofs", "updates",
            "folds", "compress_every", "digest", "workers", "setup_s", "compression_keygen_s",
            "compression_keygen_probe_s", "init_s", "fold_s", "fold_ms_summary", "compress_s",
            "compress_ms_summary", "serialize_s", "write_s", "fsync_s", "prover_s",
            "prover_excl_setup_s", "prover_wall_s", "latency_ms_summary", "interval_ms_summary",
            "proof_bytes", "cumulative_bytes", "rss_unit", "rss_source", "rss_after_setup",
            "rss_after_keygen", "rss_after_fold", "rss_after_serialize", "hwm_after_setup",
            "hwm_after_keygen", "hwm_after_fold", "hwm_after_serialize", "peak_rss",
            "hwm_reset", "verifier_material"]
    record = {"schema": SCHEMA, "system": a.system, "mode": a.mode, "backend": backend,
              "n": a.n, "batch": a.batch, "threads": a.threads}
    record.update((key, raw[key]) for key in keys)
    record.update(
        process_peak_rss=maxrss(usage), wall_s=wall, cpu_s=usage.ru_utime + usage.ru_stime,
        verify_s=v["verify_s"], verify_steady_ms=v["verify_steady_ms"],
        fresh_verify_s=v["fresh_verify_s"], verify_all_s=v["verify_all_s"],
        verify_ms_summary=v["verify_ms_summary"], verifier_setup=v["verifier_setup"],
        verifier_setup_s=v["verifier_setup_s"], pp_digest_s=v["pp_digest_s"],
        final_read_s=v["final_read_s"], final_decode_s=v["final_decode_s"],
        proofs_verified=v["verified"], negative_checks=v["negative_checks"],
        verifier_peak_rss=v["peak_rss"], verifier_process_peak_rss=maxrss(verify_usage),
        verify_wall_s=verify_wall, verify_cpu_s=verify_usage.ru_utime + verify_usage.ru_stime)
    if (raw["hwm_reset"] or {}).get("ok"):
        record["process_peak_rss_note"] = ("VmHWM was reset before the first fold, so wait4 "
                                           "reports the peak since then; peak_rss is the "
                                           "largest reading of the measured section")
    report = json.dumps(record, indent=2)
    (out / "record.json").write_text(report + "\n")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("system", choices=["nova-bn254", "nova-pasta", "plonky2"])
    parser.add_argument("--out", required=True, type=Path, help="new directory")
    parser.add_argument("--n", type=int, default=16384)
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--k", type=int, default=17, help="Plonky2 hashes per step")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--mode", choices=["archived"] + MODES, default="archived",
                        help="archived: the configuration of the archived runs (default)")
    parser.add_argument("--every", type=int, metavar="M", help="cadence for compress-every")
    parser.add_argument("--verify-repeats", type=int, default=3,
                        help="Nova modes: verifications of the final proof (default 3)")
    parser.add_argument("--hwm-reset", action="store_true",
                        help="Nova modes, Linux: reset VmHWM before the first fold")
    parser.add_argument("--keygen-probe", action="store_true",
                        help="uncompressed modes: time compression keys after the measurement")
    parser.add_argument("--keep-proofs", action="store_true",
                        help="uncompressed-each: keep the verified update proofs")
    a = parser.parse_args()
    if min(a.batch, a.threads, a.k) < 1 or a.n < a.batch:
        parser.error("Require 1 <= batch <= n and positive thread count and k")
    if a.mode != "archived" and a.system == "plonky2":
        parser.error("--mode applies to Nova")
    if (a.every is not None) != (a.mode == "compress-every") or (a.every or 1) < 1:
        parser.error("Use --every M, with M >= 1, exactly with --mode compress-every")
    nova_options = a.hwm_reset or a.keygen_probe or a.keep_proofs or a.verify_repeats != 3
    if (a.mode == "archived" and nova_options) or a.verify_repeats < 1:
        parser.error("--verify-repeats N >= 1 and the other Nova options need a Nova --mode")
    if a.keygen_probe and a.mode not in ("fold-only", "uncompressed-each"):
        parser.error("--keygen-probe applies to fold-only and uncompressed-each")
    if a.keep_proofs and a.mode != "uncompressed-each":
        parser.error("--keep-proofs applies to uncompressed-each")
    plonky = a.system == "plonky2"
    pasta = a.system == "nova-pasta"
    target = "target-kzg" if a.system == "nova-bn254" else "target"
    binaries = HERE / ("plonky2" if plonky else "nova") / target / "release"
    prover = binaries / ("plonky2_ivc" if plonky else "nova_sha256")
    if not prover.is_file():
        parser.error(f"Build {prover} first, as described in README.md")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith("IVC17_")}
    env["RAYON_NUM_THREADS"] = str(a.threads)
    if a.mode != "archived":
        return run_mode(a, prover, env, out)
    command = [prover, str(a.n), str(a.batch)]
    settings = {}
    if plonky:
        command += ["std", "run.json", "--k", str(a.k), "--save-all", "proofs"]
    elif pasta:
        settings = {"IVC17_NOVA_BACKEND": "pasta-ipa", "IVC17_COMPRESS_SHA256": "final.bin"}
    else:
        settings = {"IVC17_NOVA_BACKEND": "bn254-hyperkzg",
                    "IVC17_COMPRESS_EVERY": "1", "IVC17_COMPRESS_DIR": "proofs"}
    with (out / "prover.stdout").open("w") as stdout, (out / "prover.stderr").open("w") as stderr:
        start = time.monotonic()
        subprocess.run(command, env=dict(env, **settings), cwd=out,
                       stdout=stdout, stderr=stderr, check=True)
        wall = time.monotonic() - start
    raw = json.loads((out / ("run.json" if plonky else "prover.stdout")).read_text())
    record = summarize(raw, a.n, a.batch)
    record.update(system=a.system, n=a.n, batch=a.batch, threads=a.threads,
                  wall_s=wall, prover_s=wall - record["verification_in_prover_s"])
    with (out / "verify.log").open("w") as log:
        if pasta:
            for _ in range(3):
                subprocess.run(command, cwd=out, stdout=log, check=True,
                               env=dict(env, IVC17_VERIFY_SHA256="final.bin"))
        elif plonky:
            verify = binaries / "plonky2_verify"
            for proof, flags in [("run.proof", []), ("run.compressed", ["--compressed"])]:
                cmd = [verify, "run.vk", proof, str(a.n), *flags]
                for _ in range(3):
                    subprocess.run(cmd, cwd=out, env=env, stdout=log, check=True)
                subprocess.run(cmd + ["--negative"], cwd=out, env=env, stdout=log, check=True)
            for row in raw["publications"]:
                count = str(row["hashes"])
                subprocess.run([verify, "run.vk", f"proofs/{count}.proof", count],
                               cwd=out, env=env, stdout=log, check=True)
        else:
            log.write("BN254 verification runs in the proving process with its local SRS.\n")
    report = json.dumps(record, indent=2)
    (out / "record.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
