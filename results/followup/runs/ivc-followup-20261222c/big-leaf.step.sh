LATEST="2026-12-23 15:15 UTC"
if [ "$(date -u +%s)" -gt "$(date -u -d "$LATEST" +%s)" ]; then
  echo "SKIPPED: started after $LATEST (time budget)"; mkdir -p "$OUT"; date -u > "$OUT/SKIPPED"; exit 0
fi
[ -e "$HOME/art2/SETUP_OK" ] || { echo "~/art2 is not set up (step setup-art2 / l20-setup-flock)"; exit 1; }
T0=$(date -u +%s)
mkdir -p "$OUT"
cd "$HOME/art2/ivc-rom-artifact/baselines/flock/recursive"
sha256sum "$HOME/big-leaf-pkg.tar.gz" | tee "$OUT/package.tar.sha256"
cat > "$OUT/stage1.sha256" << 'EOF'
c185179c39786938c626791d6601042e1d13d70c119656e4b98d1724508dfd8d  run.py
14dfdf3fd8fa2e94fb398c25c2d773c1a1a10f07bc2bd1beda14d48673fdcfbd  patches/sha256-tower.patch
ab84442da805247b205bd4f981c8239137c8a17a1b01ad879af0409a61aeaf59  sha_tower/Cargo.toml
5e91ebe38099eac4426172598c1e508adfd394e8e90151675ebb334fb62266ea  sha_tower/Cargo.lock
f1a9682fe3a76381f22166e086c7cba00a9f955462acf620ae818bfbf948af6e  sha_tower/src/main.rs
EOF
sha256sum -c "$OUT/stage1.sha256"
rm -rf big-leaf
tar -xzf "$HOME/big-leaf-pkg.tar.gz"
[ -f big-leaf/run_big_leaf.py ] || { echo "the package has no big-leaf/run_big_leaf.py"; exit 1; }
sha256sum big-leaf/run_big_leaf.py big-leaf/patches/big-leaf.patch big-leaf/aws-step.sh big-leaf/README.md | tee "$OUT/package.sha256"
cat > "$OUT/big-leaf.sha256" << 'EOF'
950622a8e703e33efb1c1d8a8d06cbb9d427a3ac53868d00c6132e6983ace95a  big-leaf/run_big_leaf.py
477b668010f15797c9793752a05bdadc5e30d52937d7dc3a01bccb91d24d5a33  big-leaf/patches/big-leaf.patch
EOF
sha256sum -c "$OUT/big-leaf.sha256"
export RUSTUP_TOOLCHAIN=1.100.1
W=$HOME/scratch/big-leaf
L="AWS m7i.4xlarge, RAYON_NUM_THREADS=4, taskset -c 0-3"
free -m > "$OUT/free-before.txt"
python3 -I big-leaf/run_big_leaf.py --out "$OUT/main" --work "$W" \
  --runs 4096:64 16384:16 65536:4 4096:256 16384:64 65536:16 131072:8 --reps 1 --threads 4 --taskset 0-3 \
  --tamper 4096:4 4096:8 16384:4 16384:8 65536:4 65536:8 131072:4 131072:8 --identity --jobs 8 --label "$L" \
  || echo "main FAILED rc=$?" | tee "$OUT/main.FAILED"
python3 -I big-leaf/run_big_leaf.py --skip-build --out "$OUT/leaf-2p18" --work "$W" --runs 262144:4 --reps 1 \
  --threads 4 --taskset 0-3 --tamper 262144:4 --label "$L" || echo "2^18-hash leaves FAILED rc=$?" | tee "$OUT/leaf-2p18.FAILED"
python3 -I big-leaf/run_big_leaf.py --skip-build --out "$OUT/leaf-512" --work "$W" --runs 512:512 --reps 1 \
  --threads 4 --taskset 0-3 --label "$L" || echo "512-hash leaves at 2^18 FAILED rc=$?" | tee "$OUT/leaf-512.FAILED"
if [ $(( $(date -u +%s) - T0 )) -lt 3000 ]; then
  python3 -I big-leaf/run_big_leaf.py --skip-build --out "$OUT/leaf-512-2p20" --work "$W" --runs 512:2048 --reps 1 \
    --threads 4 --taskset 0-3 --label "$L" || echo "512-hash leaves at 2^20 FAILED rc=$?" | tee "$OUT/leaf-512-2p20.FAILED"
else
  echo "SKIPPED leaf-512-2p20: $(( ($(date -u +%s) - T0) / 60 )) minutes used" | tee "$OUT/leaf-512-2p20.SKIPPED"
fi
sudo -n dmesg 2> /dev/null | grep -i -E "out of memory|oom-kill" > "$OUT/oom.txt" || true
free -m > "$OUT/free-after.txt"
du -sb "$W" > "$OUT/work-du.txt" 2> /dev/null || true
rm -rf "$W"
echo "step wall: $(( $(date -u +%s) - T0 )) s"
test -z "$(git -C ../upstream status --porcelain)"
[ ! -e "$OUT/main.FAILED" ]
