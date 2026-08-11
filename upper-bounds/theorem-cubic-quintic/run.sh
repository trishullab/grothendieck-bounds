#!/usr/bin/env bash
# One-command reproduction of the cubic-quintic certificate:
#
#   K_G <= pi/(2 gamma) <= 1.7818666069360661,   gamma = 0.881545409.
#
# Stages (logs under logs/):
#   1. certify_d3h.py  — certified ||D^3 H||_{L2(T)} (combined-kernel average);
#                        the heavy stage: ~10 minutes on ~50 cores (scale WORKERS).
#   2. certify.py      — head coefficients + tail lemma + the single criterion
#                        gamma + Delta_H < b_1;  writes certificate.json.
#   3. check.py        — independent re-check from certificate.json alone.
#
# Interpreter: set FLINT to a Python >= 3.11 with python-flint 0.8.0 (FLINT 3.x/Arb).
# Exit status 0  <=>  every stage certified.
#
# Environment knobs:
#   WORKERS   parallel workers for stage 1 (default: nproc-4)
#   SKIP_D3H  =1 reuses an existing d3h_certificate.json (skip the heavy stage)

set -u
cd "$(dirname "$0")"
FLINT="${FLINT:-/home/mathevolve/.venv-flint/bin/python}"
WORKERS="${WORKERS:-$(( $(nproc) - 4 ))}"

if ! "$FLINT" -c "import flint" 2>/dev/null; then
    echo "ERROR: '$FLINT' cannot import flint. Set FLINT=/path/to/venv/bin/python (python-flint 0.8.0)." >&2
    exit 2
fi

mkdir -p logs
FAILED=0

if [ "${SKIP_D3H:-0}" != "1" ]; then
    echo "== 1/3 certify_d3h.py (heavy; ~15 min on ~50 cores, workers=$WORKERS) =="
    "$FLINT" certify_d3h.py 1024 110 200 256 "$WORKERS" 2>&1 | tee logs/certify_d3h.log
    [ "${PIPESTATUS[0]}" -ne 0 ] && FAILED=1
    grep -qF "CERTIFIED  ||D^3 H|| <=" logs/certify_d3h.log || { echo "CHECK FAILED: no D3H verdict" >&2; FAILED=1; }
else
    echo "== 1/3 skipped (SKIP_D3H=1); using existing d3h_certificate.json =="
    [ -f d3h_certificate.json ] || { echo "ERROR: d3h_certificate.json missing" >&2; exit 2; }
fi

echo "== 2/3 certify.py =="
"$FLINT" certify.py 2>&1 | tee logs/certify.log
[ "${PIPESTATUS[0]}" -ne 0 ] && FAILED=1
grep -qF "CUBIC-QUINTIC CERTIFIED: K_G <=" logs/certify.log || { echo "CHECK FAILED: no certificate verdict" >&2; FAILED=1; }

echo "== 3/3 check.py (independent) =="
"$FLINT" check.py 2>&1 | tee logs/check.log
[ "${PIPESTATUS[0]}" -ne 0 ] && FAILED=1
grep -qF "INDEPENDENT RE-CHECK PASSED" logs/check.log || { echo "CHECK FAILED: independent re-check" >&2; FAILED=1; }

if [ "$FAILED" -ne 0 ]; then
    echo "CUBIC-QUINTIC SUITE: FAILED" >&2
    exit 1
fi
echo "CUBIC-QUINTIC SUITE: ALL CHECKS PASSED"
