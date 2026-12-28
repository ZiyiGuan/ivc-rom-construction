SUM=bb738333bbd1262aafaf13023540a4d5a0d8356be369a17db986c7fba36bf666
T=$HOME/art2
mkdir -p "$OUT"
rm -f "$T/SETUP_OK"
echo "$SUM  $HOME/art2.tar.gz" | sha256sum -c -
rm -rf "$T"; mkdir -p "$T"; tar xzf "$HOME/art2.tar.gz" -C "$T"
cd "$T/ivc-rom-artifact"
cp PUSH_INFO.json "$OUT/PUSH_INFO.json"
shasum -a 256 -c MANIFEST.sha256 > "$OUT/manifest-check.txt" 2>&1 || true
grep -v ': OK$' "$OUT/manifest-check.txt" || true
git clone -q "$HOME/art/ivc-rom-artifact/baselines/flock/upstream" baselines/flock/upstream
git -C baselines/flock/upstream checkout -q --detach d5050a6baaccec3270c0609dd74c9f8d75dd5f24
J=12
set -x
(cd prover/hashchain && cargo build --release --locked -j $J --features hw-sha,heap --bin background_sha256 --bin replay_sha256)
python3 -IB scripts/run.py --fixtures
sh scripts/test.sh > "$OUT/test.log" 2>&1
(cd baselines && JOBS=$J ./flock/build.sh)
(cd baselines/nova && cargo build --locked --release -j $J --bin nova_sha256)
(cd baselines/nova && cargo build --locked --release -j $J --features kzg --target-dir target-kzg --bin nova_sha256)
(cd baselines/nova && cargo test --locked --release -j $J) > "$OUT/nova-test.log" 2>&1
(cd baselines/plonky2 && RUSTC_BOOTSTRAP=plonky2_field cargo build --locked --release -j $J --bins)
(cd baselines/plonky2 && RUSTC_BOOTSTRAP=plonky2_field cargo test --locked --release -j $J) > "$OUT/plonky2-test.log" 2>&1
(cd baselines/flock/recursive && RUSTUP_TOOLCHAIN=1.100.1 RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR="$PWD/target-native" \
  cargo build --release --locked -j $J --example tower --manifest-path ../upstream/Cargo.toml -p flock-prover)
(cd baselines/flock/recursive && RUSTUP_TOOLCHAIN=1.100.1 RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR="$PWD/target-native" \
  cargo build --release --locked -j $J --manifest-path matched/Cargo.toml)
test -z "$(git -C baselines/flock/upstream status --porcelain)"
set +x
S=$OUT/smoke
mkdir -p "$S"
export RAYON_NUM_THREADS=4
python3 -IB scripts/one_proof.py --n 1024 --verify-runs 1 --out "$S/one-proof"
python3 -IB scripts/replay_vs_verify.py --n 16384 --processes 1 --repeat 21 --verify-repeat 3 --out "$S/replay"
python3 -IB scripts/cadence.py --n 1024 --save-all --out "$S/cadence"
(cd baselines && python3 -I native.py nova-bn254 --mode fold-only --hwm-reset --n 3 --batch 2 --out "$S/nova-fold-only")
(cd baselines && python3 -I native.py nova-bn254 --mode compress-once --n 3 --batch 2 --out "$S/nova-compress-once")
python3 -I baselines/plonky2/chunks.py --n 34 --k 17 --circuits direct,cyclic --out "$S/plonky2-chunks"
(cd baselines/flock/recursive && python3 -I run.py --out "$S/tower" --work "$S/tower-work" --leaves 4 --reps 1 --skip probes ladders)
rm -rf "$S/tower-work"
find "$S" \( -name pp.bin -o -name vk.bin -o -name final.bin \) -size +10M -delete
python3 - "$S" << 'PY'
import json, pathlib, sys
s = pathlib.Path(sys.argv[1])
def jl(p):
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line.startswith("{"):
            try: out.append(json.loads(line))
            except ValueError: pass
    return out
def find(obj, key):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key: yield v
            yield from find(v, key)
    elif isinstance(obj, list):
        for v in obj: yield from find(v, key)
recs = []
for p in s.rglob("*"):
    if p.is_file() and p.suffix in (".json", ".jsonl", ".stdout") and p.stat().st_size < 50_000_000:
        try: recs.append((p, json.loads(p.read_text())))
        except ValueError: recs += [(p, r) for r in jl(p)]
seen = {k: sorted({json.dumps(v)[:80] for _, r in recs for v in find(r, k)}) for k in
        ("sha256_backend", "peak_rss_bytes", "rss_source", "hwm_reset", "peak_rss")}
for k, v in seen.items(): print(k, v[:6])
checks = {"our replay reports the x86 SHA-NI backend": any("SHA-NI" in x for x in seen["sha256_backend"]),
          "our peak_rss_bytes is set on Linux": any(x != "null" for x in seen["peak_rss_bytes"]),
          "Nova reads /proc VmHWM": any("VmHWM" in x for x in seen["rss_source"]),
          "Nova peak_rss is set on Linux": any(x != "null" for x in seen["peak_rss"])}
for k, ok in checks.items(): print("OK  " if ok else "WARN", k)
PY
touch "$T/SETUP_OK"
echo SETUP_OK
