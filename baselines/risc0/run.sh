#!/bin/sh
# Measured run of the RISC Zero baseline, holding the machine's proving lock for the whole run
# (prover, fresh verifications, tampering checks). Arguments go to run.py, for example
#   ./run.sh --n 1284 --mode every --out results/every-1284 --save-all --verify-publications
set -eu
cd "$(dirname "$0")"
unset RISC0_DEV_MODE RISC0_PROVER BONSAI_API_KEY BONSAI_API_URL 2>/dev/null || true
exec flock "${BENCHMARK_LOCK:-../.benchmark.lock}" python3 -I run.py "$@"
