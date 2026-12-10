#!/bin/bash
# Reference solution — the `oracle` agent uploads solution/ and runs exactly this
# script. It must make the verifier award full marks: submission is gated on the
# oracle's mean reward reaching tests/oracle_min_reward.
set -euo pipefail

python3 /solution/oracle.py --data /app/data --out /app/output --seed 0
