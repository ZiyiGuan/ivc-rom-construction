# Lean Flock provers on an AWS m7i.4xlarge (package baselines/flock/lean).
#
# Builds four prover variants of Flock at d5050a6 from exported copies of the artifact's checkout (which is
# not modified): base (upstream), codeword (patches/codeword-tree-only.patch), zerocheck
# (patches/zerocheck-nomat.patch) and both. The patches change the prover only: the verifier, the proof
# format and every parameter are upstream's. Step 1 checks that every variant's proofs and releases are
# byte-identical to the base build's (prove at 2^10-2^16, one release of final at 2^18); a variant that
# changes a byte is not measured. Step 2 measures each identical variant pinned to CPUs 0-3 with four Rayon
# workers: prove at 2^18 and 2^20, and final at 2^20 with --max-hashes 0, 102400 and 25600, 3 runs each,
# the order reversed in the second run. Every output is verified in a new process by the BASE binary (the
# upstream verifier), and its SHA-256 is compared across variants. Peak memory is the driver's process
# peak (mem_end.process_peak_mib); GNU time's maximum resident set is reset by the driver before each
# proof and is recorded only for reference.
#
# Runs with sh -eu; OUT is the output directory. Inputs: $HOME/lean-pkg.tar.gz (built from flock/lean;
# its SHA-256 must be given as LEAN_PKG_SHA256 or written over the placeholder below) and the Flock
# checkout at $LEAN_ART/baselines/flock/upstream (clean, at d5050a6), where LEAN_ART is this repository's
# checkout (default $HOME/art/ivc-rom-artifact). Builds run offline, so the crates of driver/chain/Cargo.lock
# must already be in the cargo cache. Work folder: $HOME/lean-work (deleted and recreated). On an
# m7i.4xlarge the step took 24 min: builds 2 (four in parallel), identity checks 1, measurements 21 (60 runs
# of 6-30 s plus verification). Exit status 1 if any build, identity check, proof or verification failed.
# Optional knobs (the defaults are the measured configuration): LEAN_TIME (GNU time),
# LEAN_BUILD_PAR (1 = sequential builds), LEAN_BUILD_JOBS, LEAN_ID_SIZES, LEAN_ID_FINAL_N, LEAN_CONFIGS
# (a file of "mode n max_hashes" lines), LEAN_REPS, LEAN_VARIANTS (default "base codeword zerocheck both";
# "zerocheck4" and "both4" use patches/optional/zerocheck-nomat-round4.patch instead of zerocheck-nomat.patch
# and add about 5 minutes each to the measurements). base must come first.
PKG=${LEAN_PKG_SHA256:-@LEAN_PKG_SHA256@}
TIME_BIN=${LEAN_TIME:-/usr/bin/time}
ID_SIZES=${LEAN_ID_SIZES:-1024 4096 16384 65536}
ID_FINAL_N=${LEAN_ID_FINAL_N:-262144}
REPS=${LEAN_REPS:-1 2 3}
JOBS=${LEAN_BUILD_JOBS:-4}
REV=d5050a6baaccec3270c0609dd74c9f8d75dd5f24
ART=${LEAN_ART:-$HOME/art/ivc-rom-artifact}
U=$ART/baselines/flock/upstream
W=$HOME/lean-work
mkdir -p "$OUT"
fail=0

# ---- 0. Package, checkout, environment ----
sha256sum "$HOME/lean-pkg.tar.gz" | tee "$OUT/package.sha256"
case "$PKG" in
  *[!0-9a-f]* | "") echo "LEAN_PKG_SHA256 is not set (or the placeholder was not replaced)" >&2; exit 1 ;;
esac
[ "${#PKG}" -eq 64 ] || { echo "LEAN_PKG_SHA256 must be 64 hex digits" >&2; exit 1; }
echo "$PKG  $HOME/lean-pkg.tar.gz" | sha256sum -c -
rm -rf "$W"; mkdir -p "$W/pkg" "$W/tools" "$W/id"
tar -xzf "$HOME/lean-pkg.tar.gz" -C "$W/pkg"
if [ -f "$W/pkg/lean/SHA256SUMS" ]; then P=$W/pkg/lean
elif [ -f "$W/pkg/SHA256SUMS" ]; then P=$W/pkg
else echo "no SHA256SUMS in the package" >&2; exit 1; fi
(cd "$P" && sha256sum -c --quiet SHA256SUMS)
echo "package contents match SHA256SUMS" | tee -a "$OUT/summary.txt"
test "$(git -C "$U" rev-parse HEAD)" = "$REV"
test -z "$(GIT_OPTIONAL_LOCKS=0 git -C "$U" status --porcelain)"
{
  date -u; uname -a; nproc; lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Flags' | cut -c1-400
  free -g; RUSTUP_TOOLCHAIN=1.100.1 rustc -V; RUSTUP_TOOLCHAIN=1.100.1 cargo -V
  lscpu -e; cat /sys/kernel/mm/transparent_hugepage/enabled; uptime; df -h "$HOME"
} > "$OUT/env.txt" 2>&1 || true
# The driver is the package's copy of compiler/chain (unchanged); note whether the checkout's copy differs.
A=$ART/baselines/flock/compiler/chain
(cd "$P/driver/chain" && sha256sum Cargo.toml Cargo.lock src/*.rs) > "$OUT/driver.sha256"
if [ -d "$A" ] && (cd "$A" && sha256sum Cargo.toml Cargo.lock src/*.rs 2> /dev/null) | cmp -s - "$OUT/driver.sha256"; then
  echo "driver: the package's copy equals $A" | tee -a "$OUT/summary.txt"
else
  echo "driver: the package's copy differs from (or there is no) $A; the package's copy is used" | tee -a "$OUT/summary.txt"
fi

# ---- 1. Export, patch, build ----
VARIANTS=${LEAN_VARIANTS:-base codeword zerocheck both}
case "$VARIANTS" in base*) ;; *) echo "LEAN_VARIANTS must start with base" >&2; exit 1 ;; esac
for v in $VARIANTS; do
  S=$W/src-$v; mkdir -p "$S"
  git -C "$U" archive "$REV" | tar -x -C "$S"
  case $v in
    codeword) pl="codeword-tree-only" ;;
    zerocheck) pl="zerocheck-nomat" ;;
    both) pl="codeword-tree-only zerocheck-nomat" ;;
    zerocheck4) pl="optional/zerocheck-nomat-round4" ;;
    both4) pl="codeword-tree-only optional/zerocheck-nomat-round4" ;;
    base) pl="" ;;
    *) echo "unknown variant $v" >&2; exit 1 ;;
  esac
  for p in $pl; do
    if command -v patch > /dev/null 2>&1; then
      (cd "$S" && patch -p1 --fuzz=0 --no-backup-if-mismatch -s < "$P/patches/$p.patch")
    else
      (cd "$S" && git apply -p1 "$P/patches/$p.patch")
    fi
  done
  D=$W/drv-$v; mkdir -p "$D"; cp -R "$P/driver/chain/." "$D/"
  sed "s#path = \"../../upstream/crates/#path = \"$S/crates/#" "$D/Cargo.toml" > "$D/Cargo.toml.new"
  mv "$D/Cargo.toml.new" "$D/Cargo.toml"
  [ "$(grep -c "path = \"$S/crates/" "$D/Cargo.toml")" = 3 ] || { echo "path rewrite failed for $v" >&2; exit 1; }
  (cd "$S" && find crates -name '*.rs' -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -d' ' -f1) \
    > "$OUT/source-$v.sha256"
done
build_one() {
  (cd "$W/drv-$1" && CARGO_NET_OFFLINE=true RUSTFLAGS="-C target-cpu=native" RUSTUP_TOOLCHAIN=1.100.1 CARGO_TARGET_DIR="$W/target-$1" \
    cargo build --release --locked -j "$JOBS") > "$OUT/build-$1.log" 2>&1
}
bf=0
if [ "${LEAN_BUILD_PAR:-4}" = 1 ]; then
  for v in $VARIANTS; do build_one "$v" || bf=1; done
else
  pids=""
  for v in $VARIANTS; do build_one "$v" & pids="$pids $!"; done
  for p in $pids; do wait "$p" || bf=1; done
fi
if [ "$bf" != 0 ]; then echo "BUILD FAILED" | tee -a "$OUT/summary.txt"; tail -n 30 "$OUT"/build-*.log; exit 1; fi
for v in $VARIANTS; do sha256sum "$W/target-$v/release/flock-chain"; done > "$OUT/binaries.sha256"
B0=$W/target-base/release/flock-chain
echo "built $(date -u +%H:%M:%SZ)" | tee -a "$OUT/summary.txt"

# JSON fields (dotted paths) of a file, comma-separated; '-' when missing.
cat > "$W/tools/fields.py" << 'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    d = {}
out = []
for path in sys.argv[2:]:
    v = d
    for k in path.split('.'):
        v = v.get(k) if isinstance(v, dict) else None
    if path == 'intervals' and isinstance(v, list):
        v = len(v)
    out.append('-' if v is None else str(v))
print(','.join(out))
PY

# ---- 2. Byte identity against the base build ----
I=$OUT/identity; mkdir -p "$I"; : > "$I/hashes.txt"; : > "$I/verify.txt"
for v in $VARIANTS; do
  B=$W/target-$v/release/flock-chain
  for n in $ID_SIZES; do
    d=$W/id/$v-prove-$n
    if taskset -c 0-3 env RAYON_NUM_THREADS=4 "$B" prove --n "$n" --out "$d" > "$I/$v-prove-$n.json" 2> "$I/$v-prove-$n.err"; then
      echo "$v prove $n $(sha256sum < "$d/proof.bin" | cut -d' ' -f1) $(sha256sum < "$d/proof.json" | cut -d' ' -f1)" >> "$I/hashes.txt"
      # The base binary (upstream's verifier) checks every variant's proofs.
      taskset -c 0-3 env RAYON_NUM_THREADS=4 "$B0" verify --dir "$d" > "$I/$v-verify-$n.json" 2>&1 \
        && echo "$v verify $n accepted" >> "$I/verify.txt" || { echo "$v verify $n REJECTED" >> "$I/verify.txt"; fail=1; }
    else
      echo "$v prove $n CRASHED" >> "$I/hashes.txt"; fail=1
    fi
  done
  d=$W/id/$v-final
  if taskset -c 0-3 env RAYON_NUM_THREADS=4 "$B" final --n "$ID_FINAL_N" --every 100 --min-hashes 4096 --out "$d" \
    > "$I/$v-final.json" 2> "$I/$v-final.err"; then
    echo "$v final $ID_FINAL_N $(cat "$d"/prefixes/pfx-*.bin | sha256sum | cut -d' ' -f1) $(ls "$d"/proofs/*.bin | wc -l | tr -d ' ') $(cat "$d"/proofs/*.bin | sha256sum | cut -d' ' -f1)" >> "$I/hashes.txt"
    taskset -c 0-3 env RAYON_NUM_THREADS=4 "$B0" verify-prefix --file "$(ls "$d"/prefixes/pfx-*.bin)" --every 100 --min-hashes 4096 \
      > "$I/$v-verify-final.json" 2>&1 \
      && echo "$v verify-prefix $ID_FINAL_N accepted" >> "$I/verify.txt" || { echo "$v verify-prefix $ID_FINAL_N REJECTED" >> "$I/verify.txt"; fail=1; }
  else
    echo "$v final $ID_FINAL_N CRASHED" >> "$I/hashes.txt"; fail=1
  fi
done
grep -q '^base .*CRASHED' "$I/hashes.txt" && { echo "the base build crashed" | tee -a "$OUT/summary.txt"; exit 1; }
grep '^base ' "$I/hashes.txt" | sed 's/^base //' > "$I/base.txt"
OK="base"
for v in $VARIANTS; do
  [ "$v" = base ] && continue
  grep "^$v " "$I/hashes.txt" | sed "s/^$v //" > "$I/$v.txt"
  if cmp -s "$I/base.txt" "$I/$v.txt"; then
    OK="$OK $v"; echo "identity: $v byte-identical to base (prove $ID_SIZES; final $ID_FINAL_N)" | tee -a "$OUT/summary.txt"
  else
    fail=1; echo "identity: $v DIFFERS from base; not measured" | tee -a "$OUT/summary.txt"
    diff "$I/base.txt" "$I/$v.txt" | tee -a "$OUT/summary.txt" || true
  fi
done
cat "$I/verify.txt" >> "$OUT/summary.txt"
rm -rf "$W/id"
echo "identity done $(date -u +%H:%M:%SZ)" | tee -a "$OUT/summary.txt"

# ---- 3. Measurements ----
if [ -n "${LEAN_CONFIGS:-}" ]; then cp "$LEAN_CONFIGS" "$OUT/configs.txt"; else cat > "$OUT/configs.txt" << 'CFG'
prove 262144 -
prove 1048576 -
final 1048576 0
final 1048576 102400
final 1048576 25600
CFG
fi
echo "variant,mode,n,max_hashes,rep,wall,process_peak_mib,prove_or_released_ms,process_ms,proofs,output_bytes,gnu_time_maxrss_kib_reset,output_sha256,verify,status" \
  > "$OUT/results.csv"
mkdir -p "$OUT/runs"
measure() { # variant mode n max_hashes rep
  mv_=$1; mm_=$2; mn_=$3; mc_=$4; mr_=$5
  B=$W/target-$mv_/release/flock-chain
  D=$OUT/runs/$mv_-$mm_-n$mn_-cap$mc_-r$mr_; R=$W/run
  rm -rf "$R"; mkdir -p "$D"
  if [ "$mm_" = prove ]; then set -- prove --n "$mn_" --out "$R"
  else set -- final --n "$mn_" --every 100 --min-hashes 4096 --max-hashes "$mc_" --out "$R"; fi
  if taskset -c 0-3 "$TIME_BIN" -v -o "$D/time.txt" env RAYON_NUM_THREADS=4 "$B" "$@" > "$D/stdout.json" 2> "$D/stderr.txt"
  then st=ok; else st=PROVE_FAILED; fail=1; fi
  wall=$(grep 'Elapsed (wall clock)' "$D/time.txt" | sed 's/.*: //' || true)
  rss=$(grep 'Maximum resident set size' "$D/time.txt" | sed 's/.*: //' || true)
  vr=-; h=-; ob=-
  if [ "$st" = ok ]; then
    if [ "$mm_" = prove ]; then
      o=$R/proof.bin
      taskset -c 0-3 env RAYON_NUM_THREADS=4 "$B0" verify --dir "$R" > "$D/verify.json" 2> "$D/verify.err" && vr=accepted || { vr=REJECTED; fail=1; }
      f=$(python3 -I "$W/tools/fields.py" "$D/stdout.json" mem_end.process_peak_mib proof.prove_ms process_ms_to_here)
      f="$f,1"
    else
      o=$(ls "$R"/prefixes/pfx-*.bin)
      taskset -c 0-3 env RAYON_NUM_THREADS=4 "$B0" verify-prefix --file "$o" --every 100 --min-hashes 4096 --max-hashes "$mc_" \
        > "$D/verify.json" 2> "$D/verify.err" && vr=accepted || { vr=REJECTED; fail=1; }
      f=$(python3 -I "$W/tools/fields.py" "$D/stdout.json" mem_end.process_peak_mib released_ms process_ms_to_here intervals)
    fi
    h=$(sha256sum < "$o" | cut -d' ' -f1); ob=$(wc -c < "$o" | tr -d ' ')
  else
    f="-,-,-,-"
  fi
  echo "$mv_,$mm_,$mn_,$mc_,$mr_,$wall,$f,$ob,$rss,$h,$vr,$st" | tee -a "$OUT/results.csv"
  rm -rf "$R"
}
rev_words() { r_=""; for x_ in $1; do r_="$x_ $r_"; done; echo $r_; }
for rep in $REPS; do
  if [ "$rep" = 2 ]; then tac "$OUT/configs.txt" > "$OUT/order-r$rep.txt"; vs=$(rev_words "$OK")
  else cp "$OUT/configs.txt" "$OUT/order-r$rep.txt"; vs=$OK; fi
  while read -r mode n cap; do
    for v in $vs; do measure "$v" "$mode" "$n" "$cap" "$rep" < /dev/null; done
  done < "$OUT/order-r$rep.txt"
done
echo "measurements done $(date -u +%H:%M:%SZ)" | tee -a "$OUT/summary.txt"

# ---- 4. Summary: medians per variant and configuration, and output identity across variants ----
cat > "$W/tools/summary.py" << 'PY'
import csv, statistics, sys
rows = list(csv.DictReader(open(sys.argv[1])))
def secs(w):
    try:
        p = [float(x) for x in w.split(':')]
    except ValueError:
        return None
    s = 0.0
    for x in p:
        s = s * 60 + x
    return s
def num(x):
    try:
        return float(x)
    except ValueError:
        return None
cfgs, variants = [], []
for r in rows:
    k = (r['mode'], r['n'], r['max_hashes'])
    if k not in cfgs: cfgs.append(k)
    if r['variant'] not in variants: variants.append(r['variant'])
print('medians of 3 runs (wall s; driver process peak MiB; prove_ms or released_ms); ratios to base')
bad = 0
for k in cfgs:
    base = None
    hashes = {}
    for v in variants:
        rs = [r for r in rows if (r['mode'], r['n'], r['max_hashes']) == k and r['variant'] == v]
        ok = [r for r in rs if r['status'] == 'ok' and r['verify'] == 'accepted']
        bad += len(rs) - len(ok)
        if not ok: continue
        med = lambda xs: statistics.median([x for x in xs if x is not None] or [float('nan')])
        w = med([secs(r['wall']) for r in ok])
        m = med([num(r['process_peak_mib']) for r in ok])
        t = med([num(r['prove_or_released_ms']) for r in ok])
        for r in ok: hashes.setdefault(r['rep'], {})[v] = r['output_sha256']
        if v == 'base': base = (w, m, t)
        q = lambda a, b: 'n/a' if not b else '%.3f' % (a / b)
        rat = '' if base is None else '  (x%s wall, x%s peak)' % (q(w, base[0]), q(m, base[1]))
        print('%s n=%s cap=%s %-9s wall %.2f s  peak %.0f MiB  ms %.0f  runs %d%s' % (k[0], k[1], k[2], v, w, m, t, len(ok), rat))
    same = all(len(set(h.values())) == 1 for h in hashes.values())
    print('  outputs %s across variants' % ('IDENTICAL' if same else 'DIFFER'))
    if not same: bad += 1
print('FAILED OR DIFFERENT: %d' % bad)
sys.exit(1 if bad else 0)
PY
python3 -I "$W/tools/summary.py" "$OUT/results.csv" > "$OUT/medians.txt" || fail=1
cat "$OUT/medians.txt" >> "$OUT/summary.txt"; cat "$OUT/medians.txt"
sudo -n dmesg 2>/dev/null | grep -i -E 'out of memory|oom-kill' > "$OUT/oom.txt" || true
if [ "$fail" != 0 ]; then echo "SOME CHECKS FAILED" | tee -a "$OUT/summary.txt"; exit 1; fi
echo "ALL OK $(date -u +%H:%M:%SZ)" | tee -a "$OUT/summary.txt"
