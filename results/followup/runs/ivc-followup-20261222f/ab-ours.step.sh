[ -e "$HOME/AB_SETUP_OK" ] || { echo "step ab-setup did not finish"; exit 1; }
mkdir -p "$OUT"
one() { # tree prover n rep
  (cd "$HOME/$1/ivc-rom-artifact" && RAYON_NUM_THREADS=4 $H results/followup/ours_ivc.py --n "$3" --provers "$2" --reps 1 \
    --verify-reps 1 --out "$OUT/$1-$2-n$3-r$4") | tail -n 1
}
for rep in 1 2 3; do
  case $rep in 1) order="art2 art2n art2l";; 2) order="art2n art2l art2";; 3) order="art2l art2 art2n";; esac
  for t in $order; do one $t cached 16384 $rep; one $t low-memory 16384 $rep; done
done
one art2 cached 65536 1; one art2l cached 65536 1
python3 -I - "$OUT" << 'PY'
import csv, glob, os, statistics, sys
out = sys.argv[1]; g = {}
for f in glob.glob(os.path.join(out, "*", "runs.csv")):
    for r in csv.DictReader(open(f)):
        t = os.path.basename(os.path.dirname(f)).split("-")[0]
        g.setdefault((r["n"], r["prover"], t), []).append((float(r["prover_s"]), float(r["maxrss_mib"]), r["checks_ok"]))
for k in sorted(g):
    v = g[k]
    print(k, "prover_s median %.2f [%s]" % (statistics.median(x[0] for x in v), ", ".join("%.2f" % x[0] for x in v)),
          "rss %.0f" % statistics.median(x[1] for x in v), "ok", all(x[2] == "True" for x in v))
PY
