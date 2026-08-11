#!/bin/bash
# Persistent final-certificate pipeline.  Launch detached with:
#   nohup bash run_final.sh > logs/final_pipeline.log 2>&1 &
# Check progress anytime:  tail -f logs/final_pipeline.log
set -e
cd "$(dirname "$0")"
mkdir -p logs

echo "######## STEP 1: uniform D8 grid (actual g^(8))  $(date) ########"
uv run --with python-flint python3 certified/d8_uniform.py 96 130 88

echo ""
echo "######## STEP 2: FINAL certified B_3 + K_G with D8 remainder  $(date) ########"
uv run --with python-flint python3 certified/certify_b3_final.py 256 40 110 88

echo ""
echo "######## ALL DONE  $(date) ########"
