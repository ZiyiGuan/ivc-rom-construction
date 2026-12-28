[ -e "$HOME/art2/SETUP_OK" ] || { echo "~/art2 is not set up (step l20-setup-flock)"; exit 1; }
mkdir -p "$OUT"
cd "$HOME/art2/ivc-rom-artifact/baselines/flock/recursive"
sha256sum -c "$R/l20-setup-flock/package.sha256"
export RUSTUP_TOOLCHAIN=1.100.1
W=$HOME/scratch/sha-tower
L="AWS m7i.4xlarge, RAYON_NUM_THREADS=4, taskset -c 0-3"
python3 -I run_sha_tower.py --out "$OUT/sha-tower" --work "$W" --leaves 512 2048 --reps 1 --threads 4 --taskset 0-3 \
  --tamper-at 0 --label "$L"
rm -rf "$W"
test -z "$(git -C ../upstream status --porcelain)"
