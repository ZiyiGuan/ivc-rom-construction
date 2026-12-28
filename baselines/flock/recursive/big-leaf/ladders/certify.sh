#!/bin/sh
# Regenerates the ladder certificates in this directory:
# mk_ladder_toml.py writes the NATIVE levels of an affine ladder (affine.rs level_shapes/native_ks/
# affine_ladder, on top of the embedded split config of the same m) as a TOML, and upstream's
# scripts/affine_fold_params.py, at its defaults (--field-bits 128 --target 128 --max-m 40), evaluates
# Lemma 3.1 for every fold round of every level. A ladder is certified when every round has a valid
# (m, D, B); its fold grinding bits are the per-level maxima of the "grind" column.
#   sh certify.sh            (from this directory; about a minute, the runs are in parallel)
set -eu
UP=../../../upstream
CF=$UP/crates/flock-core/configs/ligerito
run() { python3 -I mk_ladder_toml.py "$CF/$2" "$3" "$1.toml" && python3 -I "$UP/scripts/affine_fold_params.py" "$1.toml" > "$1.out"; }
# The registered entries (the method reproduces their fold bits).
run reg-fast-17-6 m24_fast.toml 1,5 &
run reg-fast-25-6 m32_fast.toml 1,3,5,7 &
run reg-fast-26-6 m33_fast.toml 1,3,5,7,9 &
run reg-slim-22-5 m29_slim.toml 2,4,6,8 &
# The new entries of patches/big-leaf.patch.
run alt-fast-20-6-1_3_6 m27_fast.toml 1,3,6 &
run new-fast-22-5 m29_fast.toml 1,3,5,7 &
run new-fast-24-6 m31_fast.toml 1,3,5,7 &
# Rejected candidates for m27 (no certificate, or a higher rate than needed).
run new-fast-20-6 m27_fast.toml 1,3,5 &
run alt-fast-20-6-1_3_7 m27_fast.toml 1,3,7 &
run alt-fast-20-6-1_3_8 m27_fast.toml 1,3,8 &
run alt-fast-20-6-1_3_5_7 m27_fast.toml 1,3,5,7 &
# Other sizes, certified here but NOT registered by the patch and never run in the tower: 2^10, 2^11, 2^13 (m28,
# whose embedded Fast config has initial_k = 4), 2^15 and 2^19 hashes (m34: the envelope's spread_w = 21 refuses its
# L0 depth of 22 in the first-level node, so it would also need an envelope re-pin).
run extra-fast-18-6-1_5 m25_fast.toml 1,5 &
run extra-fast-18-6-1_3_7 m25_fast.toml 1,3,7 &
run extra-fast-18-6-1_3_9 m25_fast.toml 1,3,9 &
run extra-fast-19-6-1_3_6 m26_fast.toml 1,3,6 &
run extra-fast-19-6-1_3_7 m26_fast.toml 1,3,7 &
run extra-fast-21-4-1_3_5_7 m28_fast.toml 1,3,5,7 &
run extra-fast-23-6-1_3_5_7 m30_fast.toml 1,3,5,7 &
run extra-fast-27-6-1_3_5_7_9 m34_fast.toml 1,3,5,7,9 &
wait
for f in *.out; do echo "$f: $(tail -n 1 "$f")"; done
