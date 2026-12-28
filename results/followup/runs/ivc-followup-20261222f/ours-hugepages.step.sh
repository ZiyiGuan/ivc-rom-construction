[ -e "$HOME/AB_SETUP_OK" ] || { echo "step ab-setup did not finish"; exit 1; }
cd "$HOME/art2/ivc-rom-artifact"
mkdir -p "$OUT"
cat /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag > "$OUT/thp.txt"
run() { # mode prover rep
  if [ "$1" = huge ]; then G="GLIBC_TUNABLES=glibc.malloc.hugetlb=1"; else G="GLIBC_TUNABLES="; fi
  env $G RAYON_NUM_THREADS=4 $H results/followup/ours_ivc.py --n 16384 --provers "$2" --reps 1 --verify-reps 1 \
    --out "$OUT/$1-$2-r$3" > "$OUT/$1-$2-r$3.log" 2>&1 || echo "$1 $2 r$3 FAILED" | tee -a "$OUT/summary.txt"
  grep -h "prover_s median" "$OUT/$1-$2-r$3.log" | sed "s/^/$1 r$3 /" | tee -a "$OUT/summary.txt"
}
for rep in 1 2 3; do
  if [ $rep = 2 ]; then run huge cached $rep; run base cached $rep; else run base cached $rep; run huge cached $rep; fi
done
run base low-memory 1; run huge low-memory 1
if grep -q FAILED "$OUT/summary.txt"; then echo "SOME RUNS FAILED"; exit 1; fi
