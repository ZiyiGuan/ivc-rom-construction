PATCH=cc0c2e4a6fc2d2a57aa6475ab61711e5fa2071707044adefcb9a30e3d98dca71
A=$HOME/art2/ivc-rom-artifact
S=$HOME/speedup
mkdir -p "$OUT"
: "${H:?set by remote_run.sh}"
H="$H -B"
[ -f "$A/prover/src/ntt.rs" ] || { echo "~/art2 is not set up"; exit 1; }
[ -e "$HOME/art2/SETUP_OK" ] || { echo "~/art2 is not set up (step l20-setup-ours)"; exit 1; }
grep -q -- '"--binary"' "$A/results/followup/ours_ivc.py" || { echo "ours_ivc.py has no --binary"; exit 1; }
echo "$PATCH  $HOME/speedup.patch" | sha256sum -c -
grep -qw avx512ifma /proc/cpuinfo || { echo "this CPU has no AVX-512 IFMA"; exit 1; }
lscpu > "$OUT/lscpu.txt"
date -u > "$OUT/start.txt"

rm -rf "$S"; mkdir -p "$S/base" "$S/new"
tar cf "$S/prover.tar" -C "$A" --exclude=target prover
tar xf "$S/prover.tar" -C "$S/base"; tar xf "$S/prover.tar" -C "$S/new"; rm "$S/prover.tar"
(cd "$S/new" && patch -p1 --fuzz=0 < "$HOME/speedup.patch") > "$OUT/patch.log" 2>&1 || { cat "$OUT/patch.log"; exit 1; }
for t in base new; do (cd "$S/$t" && find prover -type f | LC_ALL=C sort | xargs sha256sum) > "$OUT/source-$t.sha256"; done

(cd "$S/new/prover" && IVC17_REQUIRE_AVX512=1 RAYON_NUM_THREADS=4 CARGO_TARGET_DIR="$S/target-test" \
  cargo test --release --locked -j 12) > "$OUT/tests-new.log" 2>&1 || { tail -n 80 "$OUT/tests-new.log"; echo "TESTS FAILED"; exit 1; }
grep -E '^test simd::|^test ntt::|^test result' "$OUT/tests-new.log"
grep -q '^test simd::tests::instructions_match_the_model [.][.][.] ok' "$OUT/tests-new.log"

build() { # source, label, rustflags
  (cd "$S/$1/prover/hashchain" && RUSTFLAGS="$3" CARGO_TARGET_DIR="$S/target-$1-$2" cargo build --release --locked -j 4 \
    --features hw-sha,heap --bin background_sha256) > "$OUT/build-$1-$2.log" 2>&1
}
build base gen "" & p1=$!
build new gen "" & p2=$!
build base nat "-C target-cpu=native" & p3=$!
build new nat "-C target-cpu=native" & p4=$!
rc=0; for p in $p1 $p2 $p3 $p4; do wait $p || rc=1; done
[ $rc = 0 ] || { tail -n 30 "$OUT"/build-*.log; echo "BUILD FAILED"; exit 1; }
bin() { echo "$S/target-$1/release/background_sha256"; }
for v in base-gen new-gen base-nat new-nat; do
  objdump -d "$(bin $v)" > "$S/dis.txt"
  printf '%s  zmm=%s madd52=%s  %s\n' "$(sha256sum "$(bin $v)" | cut -d' ' -f1)" "$(grep -c '%zmm' "$S/dis.txt" || true)" \
    "$(grep -c vpmadd52 "$S/dis.txt" || true)" "$v"
done > "$OUT/binaries.txt"
rm -f "$S/dis.txt"; cat "$OUT/binaries.txt"
cp "$OUT/start.txt" "$OUT/built.txt"; date -u >> "$OUT/built.txt"

cd "$A"
for v in new-gen new-nat; do
  taskset -c 0-3 python3 -IB scripts/run.py --binary "$(bin $v)" --fixtures > "$OUT/fixtures-$v.log" 2>&1 \
    || { tail -n 20 "$OUT/fixtures-$v.log"; echo "FIXTURES FAILED $v"; exit 1; }
  RAYON_NUM_THREADS=4 $H results/followup/ours_ivc.py --n 1024 1284 --reps 1 --verify-reps 1 --binary "$(bin $v)" \
    --out "$OUT/check-$v" > "$OUT/check-$v.log" 2>&1 || { tail -n 20 "$OUT/check-$v.log"; echo "BYTES DIFFER $v"; exit 1; }
  tail -n 1 "$OUT/check-$v.log"
done

one() { # variant, prover, repetition
  RAYON_NUM_THREADS=4 $H results/followup/ours_ivc.py --n 16384 --provers "$2" --reps 1 --verify-reps 1 \
    --binary "$(bin $1)" --out "$OUT/$1-$2-r$3" > "$OUT/$1-$2-r$3.log" 2>&1 || true
  tail -n 1 "$OUT/$1-$2-r$3.log"
}
for rep in 1 2 3; do
  case $rep in
    1) order="base-gen new-gen base-nat new-nat";;
    2) order="new-nat base-nat new-gen base-gen";;
    3) order="base-nat new-nat base-gen new-gen";;
  esac
  for v in $order; do one $v cached $rep; one $v low-memory $rep; done
done

cat > "$S/summary.py" << 'PY'
import csv, glob, json, os, statistics, sys
out = sys.argv[1]; g = {}; digests = set()
for f in sorted(glob.glob(os.path.join(out, "*-r[0-9]", "runs.csv"))):
    v = "-".join(os.path.basename(os.path.dirname(f)).split("-")[:2])
    for r in csv.DictReader(open(f)):
        ok = r["checks_ok"] == "True"
        rec = json.load(open(os.path.join(os.path.dirname(f), r["run_id"], "record.json")))["prove_process"]
        num = lambda x: float(x) if x not in (None, "") else float("nan")
        g.setdefault((r["prover"], v), []).append((num(r["prover_s"]), num(r["maxrss_mib"]), num(r["sys_s"]),
                                                   num(rec.get("minor_faults")), num(r["instructions"]) / 1e9, num(r["cycles"]) / 1e9, ok))
        digests.add((r["publications_sha256"], r["presentation_sha256"], r["final_sha256"]))
med = lambda x, i: statistics.median(t[i] for t in x)
good = len(digests) == 1
for p in ("cached", "low-memory"):
    for v in ("base-gen", "new-gen", "base-nat", "new-nat"):
        x = g.get((p, v), [])
        good = good and len(x) == 3 and all(t[6] for t in x)
        if x and g.get((p, "base-gen")):
            print("%-10s %-8s prover_s median %6.2f [%s]  base-gen/this %.2f  rss %5.0f MiB  sys %5.1f s  minor faults %8.0f  "
                  "Ginstr:u %6.0f  Gcycles:u %5.0f  runs %d  checks %s" % (
                      p, v, med(x, 0), ", ".join("%.2f" % t[0] for t in x), med(g[(p, "base-gen")], 0) / med(x, 0),
                      med(x, 1), med(x, 2), med(x, 3), med(x, 4), med(x, 5), len(x), all(t[6] for t in x)))
print("distinct outputs over all runs: %d (must be 1)" % len(digests))
print("ALL_OK" if good else "PROBLEM")
sys.exit(0 if good else 1)
PY
python3 -I "$S/summary.py" "$OUT" > "$OUT/summary.txt" && good=1 || good=0
cat "$OUT/summary.txt"; date -u >> "$OUT/built.txt"

for p in "" "--low-memory"; do
  (taskset -c 0-3 env RAYON_NUM_THREADS=4 perf record -q -F 499 -e cycles -o "$S/perf.data" -- "$(bin new-gen)" 16384 \
    --profile native-paired-bcgm-g20-cap8192 $p > /dev/null 2> "$OUT/perf-record$p.stderr" &&
    perf report -i "$S/perf.data" --stdio --percent-limit 0.4 2> /dev/null | head -n 90 > "$OUT/perf-new-gen$p.txt") || true
done
for v in base-gen new-gen; do (export GLIBC_TUNABLES=glibc.malloc.hugetlb=1; one $v cached thp) || true; done
rm -rf "$S/target-test" "$S/perf.data"
[ $good = 1 ]
