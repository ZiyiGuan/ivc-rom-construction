LATEST="2026-12-23 12:45 UTC"
if [ "$(date -u +%s)" -gt "$(date -u -d "$LATEST" +%s)" ]; then
  echo "SKIPPED: started after $LATEST (time budget)"; mkdir -p "$OUT"; date -u > "$OUT/SKIPPED"; exit 0
fi
mkdir -p "$OUT"
$H results/followup/flock_prefix.py --n 262144 --cutoff quarter 16384 65536 --reps 3 --verify-reps 1 --out "$OUT/prefix"
