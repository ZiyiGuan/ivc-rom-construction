LATEST="2026-12-23 11:00 UTC"
if [ "$(date -u +%s)" -gt "$(date -u -d "$LATEST" +%s)" ]; then
  echo "SKIPPED: started after $LATEST (time budget)"; mkdir -p "$OUT"; date -u > "$OUT/SKIPPED"; exit 0
fi
mkdir -p "$OUT"
free -m > "$OUT/free-before.txt"; df -h / > "$OUT/df-before.txt"
$H results/followup/flock_prefix.py --n 1048576 --cutoff quarter 65536 --reps 1 --verify-reps 1 --out "$OUT/prefix"
df -h / > "$OUT/df-after.txt"
