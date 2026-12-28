set -eu
: "${OUT:?OUT is not set}"
: "${H:?H is not set}"
PKG_SHA256=6a8895862805101cd84e39e72bf3559fa77f041c715ccd4f07f5b2033b9d1cd2
PKG=$HOME/avx-feature-pkg.tar.gz
A=$HOME/art2/ivc-rom-artifact
S=$HOME/avx-feature
[ -z "$(ls -A "$OUT" 2>/dev/null)" ] || { echo "OUT IS NOT EMPTY"; exit 1; }
mkdir -p "$OUT"
date -u > "$OUT/times.txt"
[ -f "$PKG" ] || { echo "NO PACKAGE $PKG"; exit 1; }
[ -f "$A/results/followup/ours_ivc.py" ] && [ -f "$A/scripts/run.py" ] && [ -f "$A/checks/expected.json" ] \
  || { echo "~/art2 IS NOT SET UP"; exit 1; }
grep -q -- '"--binary"' "$A/results/followup/ours_ivc.py" || { echo "OURS_IVC.PY HAS NO --binary"; exit 1; }
if [ -n "$PKG_SHA256" ]; then echo "$PKG_SHA256  $PKG" | sha256sum -c - || { echo "PACKAGE CHECKSUM DIFFERS"; exit 1; }; fi
grep -qw avx512f /proc/cpuinfo && grep -qw avx512ifma /proc/cpuinfo || { echo "THIS CPU HAS NO AVX-512F AND IFMA"; exit 1; }
lscpu > "$OUT/lscpu.txt"

rm -rf "$S"; mkdir -p "$S/src"
tar xzf "$PKG" -C "$S/src"
[ -f "$S/src/prover/src/simd/avx512.rs" ] && [ -f "$S/src/prover/hashchain/Cargo.toml" ] || { echo "PACKAGE LAYOUT"; exit 1; }
grep -q '^avx512 = \[\]' "$S/src/prover/Cargo.toml" || { echo "NO avx512 FEATURE IN THE PACKAGE"; exit 1; }
(cd "$S/src" && find prover -type f | LC_ALL=C sort | xargs sha256sum) > "$OUT/source.sha256"

build() { # label, features
  (cd "$S/src/prover/hashchain" && CARGO_TARGET_DIR="$S/target-$1" cargo build --release --locked -j 6 \
    --features "$2" --bin background_sha256) > "$OUT/build-$1.log" 2>&1
}
build default hw-sha,heap & p1=$!
build avx512 hw-sha,heap,avx512 & p2=$!
b1=0; b2=0
wait $p1 || b1=$?
wait $p2 || b2=$?
[ $b1 = 0 ] || { tail -n 40 "$OUT/build-default.log"; echo "BUILD FAILED default"; exit 1; }
[ $b2 = 0 ] || { tail -n 40 "$OUT/build-avx512.log"; echo "BUILD FAILED avx512"; exit 1; }
bin() { echo "$S/target-$1/release/background_sha256"; }
for v in default avx512; do
  objdump -d "$(bin $v)" > "$S/dis.txt"
  printf '%s  zmm=%s madd52=%s  %s\n' "$(sha256sum "$(bin $v)" | cut -d' ' -f1)" "$(grep -c '%zmm' "$S/dis.txt" || true)" \
    "$(grep -c vpmadd52 "$S/dis.txt" || true)" "$v"
done > "$OUT/binaries.txt"
rm -f "$S/dis.txt"; cat "$OUT/binaries.txt"
grep -q ' madd52=0  default$' "$OUT/binaries.txt" || { echo "DEFAULT BINARY HAS IFMA INSTRUCTIONS"; exit 1; }
if grep -q ' madd52=0  avx512$' "$OUT/binaries.txt"; then echo "FEATURE BINARY HAS NO IFMA INSTRUCTIONS"; exit 1; fi
date -u >> "$OUT/times.txt"

(cd "$S/src/prover" && IVC17_REQUIRE_AVX512=1 RAYON_NUM_THREADS=4 CARGO_TARGET_DIR="$S/target-test" \
  cargo test --release --locked -j 12 --features avx512) > "$OUT/tests-avx512.log" 2>&1 \
  || { tail -n 80 "$OUT/tests-avx512.log"; echo "TESTS FAILED"; exit 1; }
grep -E '^test (simd::|ntt::|fast::|local::fast::|local::grouped::|machine::).* ok$|^test result' "$OUT/tests-avx512.log" \
  > "$OUT/tests-avx512-summary.txt" || true
grep -q '^test simd::tests::instructions_match_the_model [.][.][.] ok' "$OUT/tests-avx512.log" \
  || { echo "THE INSTRUCTION TEST DID NOT RUN"; exit 1; }
if grep -q '^test .* FAILED$\|^test result: FAILED' "$OUT/tests-avx512.log"; then echo "TESTS FAILED"; exit 1; fi
grep -c '^test result: ok' "$OUT/tests-avx512.log" || { echo "NO TEST RESULTS"; exit 1; }
date -u >> "$OUT/times.txt"

cd "$A"
for v in default avx512; do
  taskset -c 0-3 python3 -IB scripts/run.py --binary "$(bin $v)" --fixtures > "$OUT/fixtures-$v.log" 2>&1 \
    || { tail -n 20 "$OUT/fixtures-$v.log"; echo "FIXTURES FAILED $v"; exit 1; }
  RAYON_NUM_THREADS=4 $H results/followup/ours_ivc.py --n 1024 1284 --reps 1 --verify-reps 1 --binary "$(bin $v)" \
    --out "$OUT/check-$v" > "$OUT/check-$v.log" 2>&1 || { tail -n 20 "$OUT/check-$v.log"; echo "BYTES DIFFER $v"; exit 1; }
  echo "stored bytes at 1,024 and 1,284 hashes: $v ok"
done
date -u >> "$OUT/times.txt"

one() { # variant, prover, repetition
  RAYON_NUM_THREADS=4 $H results/followup/ours_ivc.py --n 16384 --provers "$2" --reps 1 --verify-reps 1 \
    --binary "$(bin $1)" --out "$OUT/$1-$2-r$3" > "$OUT/$1-$2-r$3.log" 2>&1 \
    || { tail -n 20 "$OUT/$1-$2-r$3.log"; echo "RUN FAILED OR BYTES DIFFER: $1 $2 rep $3"; exit 1; }
  echo "$1 $2 rep $3: $(grep '^n=16384' "$OUT/$1-$2-r$3.log" || true)"
}
for rep in 1 2; do
  case $rep in
    1) order="default avx512";;
    2) order="avx512 default";;
  esac
  for p in cached low-memory; do
    for v in $order; do one $v $p $rep; done
  done
done
date -u >> "$OUT/times.txt"

cat > "$S/summary.py" << 'PY'
import csv, glob, json, os, statistics, sys
out = sys.argv[1]; g = {}; digests = set(); problems = []
num = lambda x: float(x) if x not in (None, "") else float("nan")
for f in sorted(glob.glob(os.path.join(out, "*-r[0-9]", "runs.csv"))):
    v = os.path.basename(os.path.dirname(f)).split("-")[0]
    for r in csv.DictReader(open(f)):
        if r["checks_ok"] != "True" or r["status"] != "done":
            problems.append("%s: %s %s" % (f, r["status"], r["check_error"]))
        try:
            faults = json.load(open(os.path.join(os.path.dirname(f), r["run_id"], "record.json")))["prove_process"].get("minor_faults")
        except Exception:
            faults = None
        g.setdefault((r["prover"], v), []).append((num(r["prover_s"]), num(r["maxrss_mib"]), num(r["sys_s"]), num(faults),
                                                   num(r["instructions"]) / 1e9, num(r["cycles"]) / 1e9))
        digests.add((r["publications_sha256"], r["presentation_sha256"], r["final_sha256"]))
med = lambda x, i: statistics.median(t[i] for t in x)
for p in ("cached", "low-memory"):
    base = g.get((p, "default"), [])
    for v in ("default", "avx512"):
        x = g.get((p, v), [])
        if len(x) != 2:
            problems.append("%s %s: %d runs, want 2" % (p, v, len(x)))
            continue
        print("%-10s %-8s prover_s median %6.2f [%s]  default/this %.2f  rss %5.0f MiB  sys %5.1f s  minor faults %9.0f  "
              "Ginstr:u %6.0f  Gcycles:u %5.0f" % (
                  p, v, med(x, 0), ", ".join("%.2f" % t[0] for t in x), med(base, 0) / med(x, 0) if base else float("nan"),
                  med(x, 1), med(x, 2), med(x, 3), med(x, 4), med(x, 5)))
# The feature build must be faster: a ratio near 1 means the packed path was not taken (the patch measured
# 2.30x cached and 1.77x low-memory on this instance type).
for p in ("cached", "low-memory"):
    b, x = g.get((p, "default"), []), g.get((p, "avx512"), [])
    if b and x and med(b, 0) / med(x, 0) < 1.2:
        problems.append("%s: default/avx512 = %.2f < 1.2, so the packed path was probably not taken" % (p, med(b, 0) / med(x, 0)))
print("distinct outputs over all 2^14 runs (both binaries, both provers): %d (must be 1)" % len(digests))
if len(digests) != 1:
    problems.append("BYTES DIFFER between runs")
for e in problems:
    print("PROBLEM:", e)
print("ALL_OK" if not problems else "PROBLEM")
sys.exit(0 if not problems else 1)
PY
python3 -I "$S/summary.py" "$OUT" > "$OUT/summary.txt" && good=1 || good=0
cat "$OUT/summary.txt"
date -u >> "$OUT/times.txt"
rm -rf "$S/target-test"
[ $good = 1 ] || { echo "SUMMARY FAILED"; exit 1; }
