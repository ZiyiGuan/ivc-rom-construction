#!/usr/bin/env python3
"""Independent checks of the Flock prefix proofs (format FLOCKPFX version 1) against a hashlib trace.

--hash blake3 checks the prefixes of the BLAKE3-chain build (64-byte states, header flag bit 1) against
a pure-Python BLAKE3 compression (the one in baselines/flock/recursive/run.py, independent of Flock and
of the Rust blake3 crate) instead of hashlib; the check names keep the word "hashlib".

Written separately from baselines/flock/compiler/chain/src/prefix.rs. It parses the encoding
itself, derives each release's cover from a different description of the schedule (all due
eligible aligned intervals, keeping the maximal ones, instead of the left-to-right walk) and
replays the chain with Python's hashlib. It cannot check the Flock proofs; the Rust verifier does.

For every release t = 1..T it checks the file pfx-TTTT.bin:
  framing, magic, version and flags; the parameters and param_id; t and the exact count B_t;
  the claimed digest h_{B_t}; the proved intervals; every boundary state; no trailing bytes.
The pfx-*.bin files in DIR must be exactly those of releases 1..T, compared in release order: from release
10,000 on the names have five digits, and text order would put pfx-10000.bin between pfx-1000.bin and pfx-1001.bin.
With --prover-log (publications.jsonl) the bytes must be the ones the prover released, and with
--verifier-log (verify-prefixes output, repeatable) the verifier must have accepted every release
with the expected count and digest, on the same bytes, and listed releases 1..T once each, in release order:
the --follow verifier skips the components it has checked before, so its timings and cached counts depend on
the order in which it visited the releases.

usage: check_flock_prefix.py --dir DIR --n N --every E --min-hashes M [--max-hashes X] [--opt]
                             [--hash sha256|blake3] [--h0 HEX] [--prover-log F] [--verifier-log F ...] [--out FILE]
Exit status 0 when every check passes.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys

MAGIC = b"FLOCKPFX"
VERSION = 1
SCHEDULE = "dyadic-publications-ready-half-v1"
FLOCK_REV = "d5050a6baaccec3270c0609dd74c9f8d75dd5f24"

# The BLAKE3 compression, as in baselines/flock/recursive/run.py (checked there against the spec's test vector).
B3_IV = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19]
B3_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
B3_CHAIN_FLAGS = 1 | 2 | 8  # CHUNK_START | CHUNK_END | ROOT
M32 = 0xFFFFFFFF


def _g(s, a, b, c, d, x, y):
    s[a] = (s[a] + s[b] + x) & M32
    v = s[d] ^ s[a]
    s[d] = ((v >> 16) | (v << 16)) & M32
    s[c] = (s[c] + s[d]) & M32
    v = s[b] ^ s[c]
    s[b] = ((v >> 12) | (v << 20)) & M32
    s[a] = (s[a] + s[b] + y) & M32
    v = s[d] ^ s[a]
    s[d] = ((v >> 8) | (v << 24)) & M32
    s[c] = (s[c] + s[d]) & M32
    v = s[b] ^ s[c]
    s[b] = ((v >> 7) | (v << 25)) & M32


def b3_compress(cv, m, counter, block_len, flags):
    """The full 16-word output of the BLAKE3 compression function."""
    s = list(cv) + B3_IV[:4] + [counter & M32, (counter >> 32) & M32, block_len, flags]
    m = list(m)
    for r in range(7):
        _g(s, 0, 4, 8, 12, m[0], m[1])
        _g(s, 1, 5, 9, 13, m[2], m[3])
        _g(s, 2, 6, 10, 14, m[4], m[5])
        _g(s, 3, 7, 11, 15, m[6], m[7])
        _g(s, 0, 5, 10, 15, m[8], m[9])
        _g(s, 1, 6, 11, 12, m[10], m[11])
        _g(s, 2, 7, 8, 13, m[12], m[13])
        _g(s, 3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[i] for i in B3_PERM]
    return [s[i] ^ s[i + 8] for i in range(8)] + [s[i + 8] ^ cv[i] for i in range(8)]


def b3_step(h):
    """One step of the tower's chain on a 64-byte state (16 little-endian words)."""
    return struct.pack("<16I", *b3_compress(B3_IV, struct.unpack("<16I", h), 0, 64, B3_CHAIN_FLAGS))


assert struct.pack("<8I", *b3_compress(B3_IV, [0] * 16, 0, 0, B3_CHAIN_FLAGS)[:8]).hex() == \
    "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262", "BLAKE3('') test vector"

# Per chain: transcript domain, statement name, state bytes, header flag, one step.
CHAINS = {
    "sha256": {"domain": "flock-sha256-chain-v1", "statement": "sha256-iterated-on-32-raw-bytes", "state": 32,
               "flag": 0, "step": lambda h: hashlib.sha256(h).digest()},
    "blake3": {"domain": "flock-blake3-chain-v1", "statement": "blake3-xof64-iterated-on-64-raw-bytes", "state": 64,
               "flag": 2, "step": b3_step},
}


def param_string(every, min_hashes, max_hashes, opt, h0, chain="sha256"):
    c = CHAINS[chain]
    return ("flock-chain-prefix;version=%d;domain=%s;flock=%s;pcs=ligerito-fast;"
            "statement=%s;schedule=%s;every=%d;min_hashes=%d;"
            "max_hashes=%d;opt=%d;h0=%s" % (VERSION, c["domain"], FLOCK_REV, c["statement"], SCHEDULE, every,
                                            min_hashes, max_hashes, int(bool(opt)), h0.hex()))


def parse(b, chain="sha256"):
    S = CHAINS[chain]["state"]
    HEADER = struct.Struct("<8sHH32sQQQ%dsQQ%ds" % (S, S))
    if len(b) < HEADER.size:
        raise ValueError("shorter than the header")
    magic, version, flags, pid, every, mn, mx, h0, t, hashes, digest = HEADER.unpack_from(b, 0)
    if magic != MAGIC:
        raise ValueError("bad magic")
    if version != VERSION:
        raise ValueError("version %d" % version)
    pos = [HEADER.size]

    def take(n):
        if pos[0] + n > len(b):
            raise ValueError("truncated at byte %d" % pos[0])
        s = b[pos[0]:pos[0] + n]
        pos[0] += n
        return s

    (ni,) = struct.unpack("<I", take(4))
    intervals = [struct.unpack("<QQ", take(16)) for _ in range(ni)]
    (ns,) = struct.unpack("<I", take(4))
    states = [take(S) for _ in range(ns)]
    proof_lens = []
    for _ in range(ni):
        (n,) = struct.unpack("<Q", take(8))
        take(n)
        proof_lens.append(n)
    if pos[0] != len(b):
        raise ValueError("%d bytes after the last proof" % (len(b) - pos[0]))
    return {"flags": flags, "param_id": pid, "every": every, "min_hashes": mn, "max_hashes": mx, "h0": h0,
            "t": t, "hashes": hashes, "digest": digest, "intervals": [tuple(x) for x in intervals],
            "states": states, "proof_lens": proof_lens}


def publications(n, every):
    v = list(range(every, n, every))
    v.append(n)
    return v


# [0-9], not \d: \d and int() also accept non-ASCII digits, and int() accepts "+12", " 12" and "1_000".
RELEASE_NAME = re.compile(r"pfx-([0-9]+)\.bin")


def release_file(t):
    """The file of release t, as the driver names it (main.rs: pfx-{t:04}.bin): four digits up to 9,999, then five."""
    return "pfx-%04d.bin" % t


def release_number(name):
    """The release number of a file named pfx-<ASCII digits>.bin; None for any other name."""
    m = RELEASE_NAME.fullmatch(name)
    return int(m.group(1)) if m else None


def in_release_order(names):
    """File names sorted by release number, then the names that have none, as text. Text order alone is wrong from
    10,000 releases on (2^20 hashes, a release every 100): it puts pfx-10000.bin between pfx-1000.bin and pfx-1001.bin."""
    def key(name):
        t = release_number(name)
        return (t is None, t or 0, name)
    return sorted(names, key=key)


def expected_intervals(t, B, eligible):
    """The maximal due eligible aligned intervals of release t: (s, s+L], L = 2^k >= 2, L | s, due at s+L+L/2."""
    def due(s, L):
        return s % L == 0 and s + L + L // 2 <= t and eligible(B(s + L) - B(s))
    out = []
    L = 2
    while L <= t:
        for s in range(0, t - L + 1, L):
            if not due(s, L):
                continue
            big, covered = 2 * L, False
            while big <= t and not covered:
                a = s - s % big
                covered = a + big <= t and due(a, big)
                big *= 2
            if not covered:
                out.append((s, s + L))
        L *= 2
    return sorted(out)


def check(a):
    chain = getattr(a, "hash", None) or "sha256"
    step = CHAINS[chain]["step"]
    h0 = bytes.fromhex(a.h0) if a.h0 else bytes(CHAINS[chain]["state"])
    assert len(h0) == CHAINS[chain]["state"], "--h0 must be %d bytes" % CHAINS[chain]["state"]
    bounds = publications(a.n, a.every)
    T = len(bounds)
    B = lambda u: 0 if u == 0 else bounds[u - 1]  # noqa: E731
    eligible = lambda x: x >= a.min_hashes and (a.max_hashes == 0 or x <= a.max_hashes)  # noqa: E731
    pid = hashlib.sha256(param_string(a.every, a.min_hashes, a.max_hashes, a.opt, h0, chain).encode()).digest()
    # The hashlib trace at every publication boundary.
    trace, h, done = [h0], h0, 0
    for b in bounds:
        for _ in range(b - done):
            h = step(h)
        done = b
        trace.append(h)
    prover = {}
    if a.prover_log:
        for line in open(a.prover_log):
            if line.strip():
                r = json.loads(line)
                prover[r["publication"]] = r
    failures, rows = [], []

    def fail(t, what):
        failures.append({"t": t, "check": what})

    names = in_release_order(x for x in os.listdir(a.dir) if x.startswith("pfx-") and x.endswith(".bin"))
    want_names = [release_file(t) for t in range(1, T + 1)]
    if names != want_names:
        fail(None, "files %s... are not exactly pfx-0001..pfx-%04d" % (names[:3], T))
    file_sha = {}
    for t in range(1, T + 1):
        path = os.path.join(a.dir, release_file(t))
        if not os.path.exists(path):
            continue
        b = open(path, "rb").read()
        file_sha[t] = hashlib.sha256(b).hexdigest()
        try:
            p = parse(b, chain)
        except (ValueError, struct.error) as e:
            fail(t, "parse: %s" % e)
            continue
        want_iv = expected_intervals(t, B, eligible)
        checks = {
            "flags": p["flags"] == int(bool(a.opt)) | CHAINS[chain]["flag"],
            "params": (p["every"], p["min_hashes"], p["max_hashes"], p["h0"]) == (a.every, a.min_hashes, a.max_hashes, h0),
            "param_id": p["param_id"] == pid,
            "release_number": p["t"] == t,
            "exact_count": p["hashes"] == bounds[t - 1],
            "endpoint_equals_hashlib": p["digest"] == trace[t],
            "intervals_equal_schedule": p["intervals"] == want_iv,
            "boundary_states_equal_hashlib": p["states"] == [trace[e] for (s, e) in want_iv if e < t],
            "nonempty_components": all(x > 0 for x in p["proof_lens"]),
        }
        if prover:
            r = prover.get(t, {})
            checks["released_bytes_are_these"] = r.get("prefix_sha256") == file_sha[t] and r.get("prefix_bytes") == len(b)
        for k, ok in checks.items():
            if not ok:
                fail(t, k)
        proved = sum(B(e) - B(s) for (s, e) in want_iv)
        rows.append({"t": t, "hashes": bounds[t - 1], "n_proofs": len(want_iv), "proved_hashes": proved,
                     "replay_hashes": bounds[t - 1] - proved, "bytes": len(b), "sha256": file_sha[t],
                     "intervals": want_iv, "ok": all(checks.values())})
    verifier = []
    for vl in a.verifier_log or []:
        seen, order = {}, []
        for line in open(vl):
            if not line.strip():
                continue
            r = json.loads(line)
            rep = r.get("report", {})
            t = rep.get("t")
            seen[t] = seen.get(t, 0) + 1
            order.append(t)
            ok = (r.get("accepted") is True and t in file_sha and r.get("sha256") == file_sha[t]
                  and rep.get("hashes") == bounds[t - 1] and rep.get("digest") == trace[t].hex()
                  and rep.get("replay_hashes") + rep.get("proved_hashes") == bounds[t - 1])
            if not ok:
                fail(t, "verifier log %s: not accepted with the expected count, digest and bytes" % os.path.basename(vl))
        complete = sorted(seen) == list(range(1, T + 1)) and all(v == 1 for v in seen.values())
        if not complete:
            fail(None, "verifier log %s does not cover releases 1..%d once each" % (os.path.basename(vl), T))
        # The lines are in the order the verifier visited the releases. Before the driver sorted the files by
        # release number, it visited them in text order of their names: at 2^20, release 10,000 right
        # after 1,000. Every line was still accepted and every release was covered once, so only an order test
        # can see that.
        ordered = order == list(range(1, T + 1))
        if not ordered:
            fail(None, "verifier log %s does not list releases 1..%d in release order" % (os.path.basename(vl), T))
        verifier.append({"log": os.path.basename(vl), "releases": len(seen), "complete": complete,
                         "in_release_order": ordered})
    return {"checker": "check_flock_prefix.py", "independent_of": "chain/src/prefix.rs", "chain": chain, "n": a.n, "every": a.every,
            "min_hashes": a.min_hashes, "max_hashes": a.max_hashes, "opt": bool(a.opt), "releases": T,
            "files_checked": len(rows), "hashlib_final": trace[-1].hex(), "param_id": pid.hex(),
            "verifier_logs": verifier, "prover_log": bool(prover), "failures": failures, "ok": not failures,
            "per_release": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--every", type=int, required=True)
    ap.add_argument("--min-hashes", type=int, required=True)
    ap.add_argument("--max-hashes", type=int, default=0)
    ap.add_argument("--opt", action="store_true")
    ap.add_argument("--hash", choices=sorted(CHAINS), default="sha256")
    ap.add_argument("--h0", default=None, help="hex initial state (default: zero bytes of the chain's state size)")
    ap.add_argument("--prover-log")
    ap.add_argument("--verifier-log", action="append")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = check(a)
    s = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(s)
    print(json.dumps({k: v for k, v in res.items() if k != "per_release"}, indent=1))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
