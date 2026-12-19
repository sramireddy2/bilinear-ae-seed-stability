#!/usr/bin/env bash
# Follow-up seed studies, run on the instance after phase1:
#   NAME_centered: latents unit-normalised and each run's mean latent subtracted first
#   then the original studies again, which adds one-to-one matching and redundancy fields.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
W="$REPO/third_party/manifolds/_weights/qwen3.5-0.8b"
export PATH="$HOME/.local/bin:$PATH"
S="uv run --project $REPO/third_party/manifolds python $REPO/scripts/seed_study.py"
C=(); T=(); for s in 0 1 2 3 4; do C+=("$W/composite-l18-x16-b8-h3e-1-seed$s"); T+=("$W/topk-l18-x8-k32-h0-seed$s"); done
CR=("$W/composite-l18-x16-b8-h3e-1-rand-seed0" "$W/composite-l18-x16-b8-h3e-1-rand-seed1")
TR=("$W/topk-l18-x8-k32-h0-rand-seed0" "$W/topk-l18-x8-k32-h0-rand-seed1")
cd "$REPO"
run() { echo "[$(date -u +%H:%M:%S)] $1"; shift; "$@" 2>&1 | grep -a "runs:\|null \|spectra\|Error\|error" ; echo "  exit ${PIPESTATUS[0]}"; }
run composite_rand_centered $S --runs "${CR[@]}" --name composite_rand_centered --center
run composite_centered      $S --runs "${C[@]}"  --name composite_centered --center --nulls 2
run topk_centered           $S --runs "${T[@]}"  --name topk_centered --center --nulls 3
run topk_rand_centered      $S --runs "${TR[@]}" --name topk_rand_centered --center
run composite_rand          $S --runs "${CR[@]}" --name composite_rand
run topk_rand               $S --runs "${TR[@]}" --name topk_rand
run topk                    $S --runs "${T[@]}"  --name topk --nulls 3
run composite               $S --runs "${C[@]}"  --name composite --nulls 3 --spectra
echo "[$(date -u +%H:%M:%S)] all done"
