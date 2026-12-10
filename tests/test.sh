#!/bin/bash
# Verifier entrypoint — harbor copies tests/ to /tests and runs this after the
# agent finishes. Hardened pattern: wipe agent-planted reward files BEFORE
# grading, guarantee a zero baseline, and only fall back AFTER grading if the
# scorer crashed before writing anything (the guard matters — an unconditional
# overwrite after grading is the classic reward-destroying bug).
set -u

mkdir -p /logs/verifier

rm -f /logs/verifier/reward.* /logs/verifier/ctrf.json /logs/verifier/reward-details.json
echo 0 > /logs/verifier/reward.txt

TRUTH_DIR=/tests/data
timeout 1100 python3 -I /tests/test_outputs.py --truth "$TRUTH_DIR"

if [ ! -s /logs/verifier/reward.txt ]; then
  echo 0 > /logs/verifier/reward.txt
  printf '{"reward": 0.0}\n' > /logs/verifier/reward.json
fi

exit 0
