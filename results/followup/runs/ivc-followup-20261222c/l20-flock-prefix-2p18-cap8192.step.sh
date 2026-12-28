LATEST="2026-12-23 13:00 UTC"
if [ "$(date -u +%s)" -gt "$(date -u -d "$LATEST" +%s)" ]; then
  echo "SKIPPED: started after $LATEST (time budget)"; mkdir -p "$OUT"; date -u > "$OUT/SKIPPED"; exit 0
fi
mkdir -p "$OUT"
$H results/followup/flock_prefix.py --n 262144 --cutoff quarter --max-hashes 8192 --reps 1 --verify-reps 1 --out "$OUT/prefix"
