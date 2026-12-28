#!/bin/sh
# One measured run of the SP1 baseline on the benchmark machine:
#   ./run.sh MODE N [BUILD] [LABEL] [CPUS] [THREADS] [BATCH]
#   MODE = every | final | once (one proof at the end, BATCH = N); BUILD = default (host/target,
#   no target-cpu flag) | avx512
#   (host/target-avx512, SP1's recommended AVX-512 build; see build.sh); BATCH = 100 (the
#   benchmark's); another BATCH is only for diagnostics (cost per hash versus per publication)
# Holds the benchmark lock for the whole run (prover, then its verifications, one process at a
# time); waiting for the lock is outside every measurement. Every process runs pinned with
# `taskset -c CPUS` (default 0-3: four distinct physical cores on the m7i.4xlarge), with
# RAYON_NUM_THREADS=THREADS (default 4) and as many tokio worker threads, on the CPU only, through
# the timer tools/kit/timer.py: perf stat -x, -e instructions:u,cycles:u, wait4 rusage and a
# tree-RSS sample every 5 s, around /usr/bin/time -v.
# Steps: prover; 3 fresh verifications of the final proof; one fresh process verifying every saved
# publication; one fresh process with the negative checks. Then tools/record.py writes
# runs/<RUN>/record.json (one JSON record per run).
set -u
MODE=$1
N=$2
BUILD=${3:-default}
LABEL=${4:-local}
CPUS=${5:-0-3}
THREADS=${6:-4}
BATCH=${7:-100}
[ "$MODE" = once ] && BATCH=$N
# Resident-memory guard (tools/rss_sampler.py): the prover is stopped if its process tree reaches
# this many MiB (54 GiB by default, to stop it as it approaches 55 GiB).
GUARD_MIB=${SP1_GUARD_MIB:-55296}
DIR=$(cd "$(dirname "$0")" && pwd)
LOCK="${BENCHMARK_LOCK:-$DIR/../.benchmark.lock}"
if [ -z "${SP1_RUN_LOCKED:-}" ]; then
  echo "$(date -u +%H:%M:%SZ) waiting for $LOCK"
  SP1_RUN_LOCKED=$(date -u +%Y-%m-%dT%H:%M:%SZ) exec flock "$LOCK" "$0" "$@"
fi
case "$BUILD" in
  default) BIN=$DIR/host/target/release/sp1_chain ;;
  avx512) BIN=$DIR/host/target-avx512/release/sp1_chain ;;
  *) echo "unknown build $BUILD" >&2; exit 2 ;;
esac
[ -x "$BIN" ] || { echo "Build the $BUILD variant before running." >&2; exit 2; }
RUN=$DIR/runs/$(date -u +%Y%m%dT%H%M%SZ)-$MODE-$N-$BUILD-$LABEL
mkdir -p "$DIR/runs" && mkdir "$RUN" || exit 1
echo "$(date -u +%H:%M:%SZ) lock held (asked at $SP1_RUN_LOCKED); run directory $RUN"
cat > "$RUN/run-args.json" <<EOF
{"mode": "$MODE", "n": $N, "batch": $BATCH, "build": "$BUILD", "label": "$LABEL", "taskset": "$CPUS", "threads": $THREADS,
 "lock_asked_utc": "$SP1_RUN_LOCKED", "lock_acquired_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
 "binary_sha256": "$(sha256sum "$BIN" | cut -d' ' -f1)"}
EOF
timed() {
  role=$1
  shift
  python3 -I "$DIR/tools/kit/timer.py" --out "$RUN/$role.timer.json" --stdout "$RUN/$role.stdout" \
    --stderr "$RUN/$role.stderr" --sample 5 --perf-events instructions:u,cycles:u \
    --env RAYON_NUM_THREADS="$THREADS" --env SP1_CHAIN_TOKIO_THREADS="$THREADS" \
    -- taskset -c "$CPUS" /usr/bin/time -v -o "$RUN/$role.time.txt" "$@"
  echo "$(date -u +%H:%M:%SZ) $role exit $?"
}
# RSS of the prover (and its executor child) every 2 s -> rss.csv, with the memory guard.
python3 -I "$DIR/tools/rss_sampler.py" "$RUN" --interval 2 --guard-mib "$GUARD_MIB" &
RSSPID=$!
timed prover "$BIN" prove --mode "$MODE" --n "$N" --batch "$BATCH" --out "$RUN/out"
kill "$RSSPID" 2>/dev/null || true
wait "$RSSPID" 2>/dev/null
[ -f "$RUN/memguard.json" ] && echo "$(date -u +%H:%M:%SZ) MEMORY GUARD stopped the prover: $(cat "$RUN/memguard.json")"
if [ -f "$RUN/out/final.bin" ]; then
  for i in 1 2 3; do
    timed "verify$i" "$BIN" verify --mode "$MODE" --keys "$RUN/out/keys" --proof "$RUN/out/final.bin" --n "$N"
  done
  timed verifydir "$BIN" verify-dir --mode "$MODE" --keys "$RUN/out/keys" --proofs "$RUN/out/proofs" --n "$N" --batch "$BATCH"
  timed negative "$BIN" verify --mode "$MODE" --keys "$RUN/out/keys" --proof "$RUN/out/final.bin" --n "$N" --negative
fi
python3 -I "$DIR/tools/record.py" "$RUN" > "$RUN/record.json" && echo "$(date -u +%H:%M:%SZ) record $RUN/record.json"
python3 -I - "$RUN/record.json" <<'PY'
import json, sys
with open(sys.argv[1]) as file:
    record = json.load(file)
print(json.dumps({k: record[k] for k in ('status', 'checks_failed')}))
sys.exit(0 if record['status'] == 'ok' and not record['checks_failed'] else 1)
PY
