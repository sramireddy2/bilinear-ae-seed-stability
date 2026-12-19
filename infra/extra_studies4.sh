#!/usr/bin/env bash
# Fourth round: waits for the earlier rounds, then evaluates seed 0 of each model type with
# only the stable / only the unstable latents kept, against random sets of the same size.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
W="$REPO/third_party/manifolds/_weights/qwen3.5-0.8b"
export PATH="$HOME/.local/bin:$PATH"
PYR="uv run --project $REPO/third_party/manifolds python"
while pgrep -f "[e]xtra_studies[23].sh" > /dev/null; do sleep 10; done
cd "$REPO"
run() { echo "[$(date -u +%H:%M:%S)] $1"; shift; "$@" 2>&1 | grep -a "Error\|error\|===\|^  " ; echo "  exit ${PIPESTATUS[0]}"; }
for s in 0 1; do
  run "ablate composite seed $s" $PYR scripts/ablate_sets.py --study runs/seed_study/composite --ae "$W/composite-l18-x16-b8-h3e-1-seed$s" --run $s \
      --eval data/eval-heldout --thetas 0.49 0.7 --out runs/seed_study/composite_ablate_seed$s.json
  run "ablate topk seed $s" $PYR scripts/ablate_sets.py --study runs/seed_study/topk --ae "$W/topk-l18-x8-k32-h0-seed$s" --run $s \
      --eval data/eval-heldout --thetas 0.49 0.7 --out runs/seed_study/topk_ablate_seed$s.json
done
echo "[$(date -u +%H:%M:%S)] all done"
