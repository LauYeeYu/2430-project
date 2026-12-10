#!/usr/bin/env bash
# Live demo of the rollout simulation (rollout_sched.demo): reproduces our reported rollout
# results, slide 11 of our final talk, from the Moonlight trace on two simulated engines.
# CPU only: about 1.5 min with 32 workers (the default on a 34-core machine), 5 min with 8. Results and
# figures go to data/demo. The output fits a 100-column terminal.
#
# Usage: scripts/demo_sim.sh [stage ...] [--quick] [--out DIR] [--workers N]
#   stages: setup headline step ladder oracle figures check (default: all, in order)
#   --quick: the ladder at 328k KV tokens only (15 s instead of 75 s with 32 workers)
# Env: VENV, a synced project environment (optional); without one, uv syncs the project's own
# .venv first.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV=${VENV:-}
sync=()
if [ -n "$VENV" ] && [ -x "$VENV/bin/python" ]; then
    export UV_PROJECT_ENVIRONMENT=$VENV
    sync=(--no-sync)  # a sync would drop the engine extra installed there
fi
exec uv -q run "${sync[@]}" --with matplotlib python -m rollout_sched.demo "$@"
