#!/usr/bin/env bash
# Third round: waits for the second round, then within-run duplicate structure of the bilinear
# models (five seeds, the authors' pretrained weights, the dense-C model) and the SAE and
# random-model studies again so that every record has the "distinct latents" table.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
W="$REPO/third_party/manifolds/_weights/qwen3.5-0.8b"
export PATH="$HOME/.local/bin:$PATH"
PYR="uv run --project $REPO/third_party/manifolds python"
S="$PYR $REPO/scripts/seed_study.py"
while pgrep -f "[e]xtra_studies2.sh" > /dev/null; do sleep 10; done
C=(); T=(); for s in 0 1 2 3 4; do C+=("$W/composite-l18-x16-b8-h3e-1-seed$s"); T+=("$W/topk-l18-x8-k32-h0-seed$s"); done
CR=("$W/composite-l18-x16-b8-h3e-1-rand-seed0" "$W/composite-l18-x16-b8-h3e-1-rand-seed1")
cd "$REPO"
run() { echo "[$(date -u +%H:%M:%S)] $1"; shift; "$@" 2>&1 | grep -a "runs:\|null \|spectra\|Error\|error\|===\|^  " ; echo "  exit ${PIPESTATUS[0]}"; }
run duplicates $PYR scripts/duplicates.py --runs "${C[@]}" "$W/pretrained/composite-l18-x16-b8-h3e-1" "$W/quadratic-l18-x16-b8-h3e-1-seed0" "${CR[@]}" --out runs/seed_study/composite_duplicates.json
run topk           $S --runs "${T[@]}"  --name topk --nulls 3 --hungarian-all
run composite_rand $S --runs "${CR[@]}" --name composite_rand
echo "[$(date -u +%H:%M:%S)] all done"
