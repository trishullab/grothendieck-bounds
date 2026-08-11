#!/usr/bin/env bash
# Runs the complete interval-arithmetic certificate of the fiber inequality (FQ_1)
#
#     V(u) <= 3 nu beta(u) - beta(u)^2      for every ternary u: R -> {-1, 0, 1},
#
# stores every log under certificates/, and verifies the certified verdict line of each log.
# Exit status 0  <=>  every certificate check passed.
#
# Interpreter: set FLINT to a Python >= 3.11 with python-flint 0.8.0 (FLINT 3.x / Arb).
# All certificates are deterministic.  Expected wall-clock: ~1.5 minutes
# (the eight medium-c bands run in parallel).

set -u
cd "$(dirname "$0")"
FLINT="${FLINT:-/home/mathevolve/.venv-flint/bin/python}"

if ! "$FLINT" -c "import flint" 2>/dev/null; then
    echo "ERROR: '$FLINT' cannot import flint. Set FLINT=/path/to/venv/bin/python (python-flint 0.8.0)." >&2
    exit 2
fi

mkdir -p certificates
rm -f certificates/*.log          # never mix logs from different runs
FAILED=0

run() {  # run <logname> <script...>
    local name="$1"; shift
    echo "== ${name} =="
    "$FLINT" "$@" 2>&1 | tee "certificates/${name}.log"
    local rc=${PIPESTATUS[0]}
    if [ "$rc" -ne 0 ]; then echo "SCRIPT FAILED (rc=$rc): ${name}" >&2; FAILED=1; fi
    echo
}

check() {  # check <logname> <required literal string>
    if ! grep -qF "$2" "certificates/$1"; then
        echo "CHECK FAILED in $1: missing '$2'" >&2; FAILED=1
    fi
}

# ---- (i) high-budget regime: point-check + monotonicity ----------------------------------
run   01_highbeta_monotone scripts/highbeta_monotone.py
check 01_highbeta_monotone.log "(FQ_1) high-beta tail CERTIFIED"
if grep -qF "False" certificates/01_highbeta_monotone.log; then
    echo "CHECK FAILED in 01: an Arb verdict is False" >&2; FAILED=1
fi

# ---- (ii) splice constants: beta_0 < beta_*(c_M) ------------------------------------------
run   02_highbeta_refine scripts/highbeta_refine.py
check 02_highbeta_refine.log "splice CLOSED: True"

# ---- (iv) high-c tail (c >= 12): LOCAL + AWAY charts --------------------------------------
run   03_highc_local_away scripts/highc_certificate.py --away
check 03_highc_local_away.log "LOCAL + AWAY both certified"
if [ "$(grep -cF "ALL CERTIFIED" certificates/03_highc_local_away.log)" -lt 2 ]; then
    echo "CHECK FAILED in 03: expected both LOCAL and AWAY branch-and-bounds to certify" >&2; FAILED=1
fi

# ---- (iv) high-c tail: localization + far-tail allowance (feeds the 0.03 lam^2 reserve) ---
run   04_highc_remote_tail scripts/highc_remote_tail.py
check 04_highc_remote_tail.log "REMOTE TAIL CERTIFIED: True"

# ---- (iii) medium band: dual envelope, 8 parallel sub-bands, union [c_M, 12], no hole -----
echo "== 05 medium-c envelope bands (8 sub-bands, parallel) =="
BANDS=(
    "1 0.993405 1.19  12"
    "2 1.19     1.30  14"
    "3 1.30     1.45  12"
    "4 1.45     1.75   8"
    "5 1.75     3.5   24"
    "6 3.5      4.083 10"
    "7 4.0      6.0   16"
    "8 6.0      12.0  14"
)
PIDS=()
for spec in "${BANDS[@]}"; do
    read -r k cmin cmax nb <<< "$spec"
    "$FLINT" scripts/envelope_band.py "$cmin" "$cmax" 3000 "$nb" 256 \
        > "certificates/05_band_${k}_${cmin}_${cmax}.log" 2>&1 &
    PIDS+=($!)
done
for pid in "${PIDS[@]}"; do
    wait "$pid" || FAILED=1
done
for spec in "${BANDS[@]}"; do
    read -r k cmin cmax nb <<< "$spec"
    log="05_band_${k}_${cmin}_${cmax}.log"
    # the RESULT line must certify the full requested range [cmin, cmax]
    check "$log" "certified c in [$(printf '%.6f' "$cmin"), $(printf '%.6f' "$cmax")]"
    if grep -qE "FAIL band|TIME CAP" "certificates/$log"; then
        echo "CHECK FAILED in $log: band did not resolve" >&2; FAILED=1
    fi
done
grep -H "RESULT:" certificates/05_band_*.log
echo

if [ "$FAILED" -ne 0 ]; then
    echo "CERTIFICATE SUITE: FAILED" >&2
    exit 1
fi
echo "CERTIFICATE SUITE: ALL CHECKS PASSED — (FQ_1) certified"
