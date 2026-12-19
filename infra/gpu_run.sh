#!/usr/bin/env bash
# All GPU work for the project, in stages that can be re-run (finished outputs are skipped).
#
#   bash infra/gpu_run.sh setup     # environment, authors' code at the pinned commit, tests
#   bash infra/gpu_run.sh phase0    # caches, evaluation set, reproduction runs, gate table
#   bash infra/gpu_run.sh phase1    # seed study runs + analysis
#   bash infra/gpu_run.sh phase2    # sparsity sweeps, fair-baseline SAEs, L0 curves
#   bash infra/gpu_run.sh phase2b   # two more seeds for every Phase 2 setting
#   bash infra/gpu_run.sh phase0b   # training-length check on the Phase 0 gap
#   bash infra/gpu_run.sh examples  # example tokens for stable and unstable latents
#   bash infra/gpu_run.sh long      # three seeds of each model at twice the default training length
#   bash infra/gpu_run.sh long0     # the other two bilinear variants at that length
#
# Run from the repository root on the instance.
# MODEL chooses the base model; HOURS_LIMIT (setup stage) schedules a hard shutdown.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3.5-0.8B}"
BASE="$(echo "${MODEL##*/}" | tr 'A-Z' 'a-z')"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
AUTH="$REPO/third_party/manifolds"
AUTH_COMMIT=9521b897496b0287af0203415dbc127b4b74ca66
W="$AUTH/_weights/$BASE"
CACHE="$AUTH/_activations/$BASE-l18-mlp"
RCACHE="$AUTH/_activations/$BASE-rand-l18-mlp"
DATA="$REPO/data"
RUNS="$REPO/runs"
LOGS="$REPO/logs"
mkdir -p "$DATA" "$RUNS" "$LOGS"
export PATH="$HOME/.local/bin:$PATH"
PY="uv run --project $AUTH python"

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOGS/driver.log"; }

train() {  # train <folder-name> <hydra overrides...>   (authors' trainer, skipped if done)
  local name="$1"; shift
  if [ -f "$W/$name/model.safetensors" ]; then log "skip $name"; return; fi
  log "train $name"
  local t0=$(date +%s)
  (cd "$AUTH" && uv run train "$@") > "$LOGS/train-$name.log" 2>&1
  [ -f "$W/$name/model.safetensors" ] || { log "FAILED $name: expected folder not written"; exit 1; }
  echo "{\"name\": \"$name\", \"overrides\": \"$*\", \"seconds\": $(( $(date +%s) - t0 )), \"commit\": \"$(git -C "$REPO" rev-parse HEAD)\"}" > "$W/$name/run.json"
}

score() {  # score <weights-folder> <eval-set> <out-json>
  [ -f "$3" ] && return
  $PY "$REPO/scripts/eval_recon.py" --ae "$1" --eval "$2" --out "$3" --save-tensors >> "$LOGS/eval.log" 2>&1
}

score_all() {  # score_all <phase> <names...>: held-out set and the authors' protocol (cache head)
  local phase="$1"; shift
  for name in "$@"; do
    score "$W/$name" "$DATA/eval-heldout" "$RUNS/$phase/heldout/$name.json"
    score "$W/$name" "$DATA/cache-head" "$RUNS/$phase/cache_head/$name.json"
  done
}

COMPOSITE="activations=$CACHE model_name=$MODEL autoencoder.kind=composite autoencoder.d_hidden=16384 autoencoder.d_latent=8192"
TOPK="activations=$CACHE model_name=$MODEL autoencoder.kind=topk autoencoder.d_latent=8192 autoencoder.hoyer=0"
RCOMPOSITE="activations=$RCACHE model_name=$MODEL autoencoder.kind=composite autoencoder.d_hidden=16384 autoencoder.d_latent=8192"
RTOPK="activations=$RCACHE model_name=$MODEL autoencoder.kind=topk autoencoder.d_latent=8192 autoencoder.hoyer=0"

case "${1:?stage}" in
setup)
  if [ -n "${HOURS_LIMIT:-}" ]; then
    sudo shutdown -h "+$(( HOURS_LIMIT * 60 ))" "cost limit: $HOURS_LIMIT hours"
    log "hard shutdown scheduled in $HOURS_LIMIT hours"
  fi
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  if [ ! -d "$AUTH/.git" ]; then git clone https://github.com/tdooms/manifolds "$AUTH"; fi
  git -C "$AUTH" checkout -q "$AUTH_COMMIT"
  echo 3.13 > "$AUTH/.python-version"   # kahypar (authors' dependency) has no build for newer Pythons
  (cd "$AUTH" && uv sync --extra dev)
  (cd "$REPO" && $PY -m pytest tests -q) 2>&1 | tail -3 | tee -a "$LOGS/driver.log"
  nvidia-smi --query-gpu=name,memory.total --format=csv | tee -a "$LOGS/driver.log"
  ;;

phase0)
  if [ ! -f "$CACHE/manifest.json" ]; then
    log "extract training cache (1280 batches: spare tokens beyond the 1024 steps trained on)"
    (cd "$AUTH" && uv run extract model_name="$MODEL" layer=18 steps=1280) > "$LOGS/extract.log" 2>&1
  fi
  [ -f "$DATA/eval-heldout/manifest.json" ] || $PY "$REPO/scripts/extract_eval.py" --model "$MODEL" \
      --out "$DATA/eval-heldout" --sequences 1024 --seed 1234 --exclude "$CACHE" > "$LOGS/extract-eval.log" 2>&1
  [ -f "$DATA/cache-head/manifest.json" ] || $PY "$REPO/scripts/cache_head.py" --cache "$CACHE" --out "$DATA/cache-head" --tokens 65536 --part head
  [ -f "$DATA/cache-tail/manifest.json" ] || $PY "$REPO/scripts/cache_head.py" --cache "$CACHE" --out "$DATA/cache-tail" --tokens 65536 --part tail

  PRE="$W/pretrained/composite-l18-x16-b8-h3e-1"
  if [ ! -f "$PRE/model.safetensors" ]; then
    mkdir -p "$W/pretrained"
    $PY -c "from huggingface_hub import snapshot_download; snapshot_download('tdooms/qwen3.5-0.8b-scope', revision='00687d20ce8d5321e5279d55138b58358bad2408', local_dir='$W/pretrained', allow_patterns=['composite-l18-x16-b8-h3e-1/*'])"
  fi
  score "$PRE" "$DATA/eval-heldout" "$RUNS/phase0/heldout/pretrained.json"
  score "$PRE" "$DATA/cache-head" "$RUNS/phase0/cache_head/pretrained.json"

  train composite-l18-x16-b8-h3e-1-seed0 $COMPOSITE autoencoder.hoyer=0.3 seed=0 'autoencoder.tags=[seed0]'
  train topk-l18-x8-k32-h0-seed0 $TOPK autoencoder.k=32 seed=0 'autoencoder.tags=[seed0]'
  train quadratic-l18-x16-b8-h3e-1-seed0 activations=$CACHE model_name=$MODEL autoencoder.kind=quadratic \
      autoencoder.d_hidden=16384 autoencoder.d_latent=8192 autoencoder.hoyer=0.3 seed=0 'autoencoder.tags=[seed0]'
  train atomic-l18-x8-h3e-1-seed0 activations=$CACHE model_name=$MODEL autoencoder.kind=atomic \
      autoencoder.d_latent=8192 autoencoder.hoyer=0.3 seed=0 'autoencoder.tags=[seed0]'
  score_all phase0 composite-l18-x16-b8-h3e-1-seed0 topk-l18-x8-k32-h0-seed0 quadratic-l18-x16-b8-h3e-1-seed0 atomic-l18-x8-h3e-1-seed0
  $PY "$REPO/scripts/table.py" "$RUNS/phase0" | tee "$RUNS/phase0/table.txt"
  log "phase0 done: check the table against the paper before starting phase1"
  ;;

phase1)
  for s in 1 2 3 4; do
    train composite-l18-x16-b8-h3e-1-seed$s $COMPOSITE autoencoder.hoyer=0.3 seed=$s "autoencoder.tags=[seed$s]"
    train topk-l18-x8-k32-h0-seed$s $TOPK autoencoder.k=32 seed=$s "autoencoder.tags=[seed$s]"
  done
  # same seed again: how much do two runs differ when nothing is changed on purpose?
  train composite-l18-x16-b8-h3e-1-seed0-rep $COMPOSITE autoencoder.hoyer=0.3 seed=0 'autoencoder.tags=[seed0,rep]'
  train topk-l18-x8-k32-h0-seed0-rep $TOPK autoencoder.k=32 seed=0 'autoencoder.tags=[seed0,rep]'

  # random-model control
  if [ ! -f "$RCACHE/manifest.json" ]; then
    log "extract random-model cache"
    # same token sequences as the trained model's cache (the dataset stream needs ~24 GB of host memory)
    $PY "$REPO/scripts/extract_train.py" --model "$MODEL" --out "$RCACHE" --from-cache "$CACHE" > "$LOGS/extract-rand.log" 2>&1
  fi
  [ -f "$DATA/rand-cache-tail/manifest.json" ] || $PY "$REPO/scripts/cache_head.py" --cache "$RCACHE" --out "$DATA/rand-cache-tail" --tokens 65536 --part tail
  for s in 0 1; do
    train composite-l18-x16-b8-h3e-1-rand-seed$s $RCOMPOSITE autoencoder.hoyer=0.3 seed=$s "autoencoder.tags=[rand,seed$s]"
    train topk-l18-x8-k32-h0-rand-seed$s $RTOPK autoencoder.k=32 seed=$s "autoencoder.tags=[rand,seed$s]"
  done

  C=(); T=(); for s in 0 1 2 3 4; do C+=("$W/composite-l18-x16-b8-h3e-1-seed$s"); T+=("$W/topk-l18-x8-k32-h0-seed$s"); done
  score_all phase1 $(for s in 1 2 3 4; do echo composite-l18-x16-b8-h3e-1-seed$s topk-l18-x8-k32-h0-seed$s; done) \
      composite-l18-x16-b8-h3e-1-seed0-rep topk-l18-x8-k32-h0-seed0-rep
  for name in composite-l18-x16-b8-h3e-1-rand-seed0 composite-l18-x16-b8-h3e-1-rand-seed1 topk-l18-x8-k32-h0-rand-seed0 topk-l18-x8-k32-h0-rand-seed1; do
    score "$W/$name" "$DATA/rand-cache-tail" "$RUNS/phase1/rand_unseen/$name.json"
  done
  S="$REPO/scripts/seed_study.py"
  [ -f "$RUNS/seed_study/composite.json" ] || $PY $S --runs "${C[@]}" --name composite --nulls 3 --spectra > "$LOGS/study-composite.log" 2>&1
  [ -f "$RUNS/seed_study/topk.json" ]      || $PY $S --runs "${T[@]}" --name topk --nulls 3 > "$LOGS/study-topk.log" 2>&1
  [ -f "$RUNS/seed_study/composite_rand.json" ] || $PY $S --runs "$W/composite-l18-x16-b8-h3e-1-rand-seed0" "$W/composite-l18-x16-b8-h3e-1-rand-seed1" --name composite_rand >> "$LOGS/study-composite.log" 2>&1
  [ -f "$RUNS/seed_study/topk_rand.json" ]      || $PY $S --runs "$W/topk-l18-x8-k32-h0-rand-seed0" "$W/topk-l18-x8-k32-h0-rand-seed1" --name topk_rand >> "$LOGS/study-topk.log" 2>&1
  [ -f "$RUNS/seed_study/composite_same_seed.json" ] || $PY $S --runs "$W/composite-l18-x16-b8-h3e-1-seed0" "$W/composite-l18-x16-b8-h3e-1-seed0-rep" --name composite_same_seed >> "$LOGS/study-composite.log" 2>&1
  [ -f "$RUNS/seed_study/topk_same_seed.json" ]      || $PY $S --runs "$W/topk-l18-x8-k32-h0-seed0" "$W/topk-l18-x8-k32-h0-seed0-rep" --name topk_same_seed >> "$LOGS/study-topk.log" 2>&1
  log "phase1 done"
  ;;

phase2)
  names=()
  for a in 0.1 0.2 0.5 0.8; do
    tag="h$(printf '%.0e' $a | sed 's/e-0/e-/')"
    train composite-l18-x16-b8-$tag-seed0 $COMPOSITE autoencoder.hoyer=$a seed=0 'autoencoder.tags=[seed0]'
    names+=("composite-l18-x16-b8-$tag-seed0")
  done
  for k in 16 64 128; do
    train topk-l18-x8-k$k-h0-seed0 $TOPK autoencoder.k=$k seed=0 'autoencoder.tags=[seed0]'
    names+=("topk-l18-x8-k$k-h0-seed0")
  done
  # fair-baseline check: Adam, and a standard TopK SAE; learning rate chosen on validation error
  for v in authors standard; do
    for lr in 1e-4 3e-4 1e-3 3e-3; do
      $PY "$REPO/scripts/train_sae.py" --cache "$CACHE" --out "$W" --variant $v --k 32 --lr $lr >> "$LOGS/train-sae.log" 2>&1 || true
    done
  done
  best=$($PY "$REPO/scripts/table.py" --best-lr "$W" standard 32)
  log "standard TopK best learning rate at k=32: $best"
  for k in 16 64 128; do
    $PY "$REPO/scripts/train_sae.py" --cache "$CACHE" --out "$W" --variant standard --k $k --lr "$best" >> "$LOGS/train-sae.log" 2>&1 || true
  done
  for d in "$W"/topk-*adam*; do names+=("$(basename "$d")"); done
  score_all phase2 "${names[@]}"
  for name in composite-l18-x16-b8-h3e-1-seed0 "${names[@]}"; do
    case "$name" in composite-*)
      [ -f "$RUNS/phase2/posthoc/$name.json" ] || $PY "$REPO/scripts/posthoc.py" --ae "$W/$name" --eval "$DATA/eval-heldout" \
          --stats "$DATA/cache-tail" --out "$RUNS/phase2/posthoc/$name.json" --max-tokens 65536 >> "$LOGS/posthoc.log" 2>&1 ;;
    esac
  done
  $PY "$REPO/scripts/table.py" "$RUNS/phase2" | tee "$RUNS/phase2/table.txt"
  log "phase2 done"
  ;;
phase2b)
  # Seeds 1 and 2 for every Phase 2 setting, so each number has a mean and a spread over
  # three seeds. (TopK k=32 and composite alpha=0.3 already have seeds 1-4 from phase 1.)
  best=$($PY "$REPO/scripts/table.py" --best-lr "$W" standard 32)
  log "phase2b: standard TopK learning rate $best (chosen in phase 2 on seed 0)"
  names=()
  for s in 1 2; do
    for k in 16 64 128; do
      train topk-l18-x8-k$k-h0-seed$s $TOPK autoencoder.k=$k seed=$s "autoencoder.tags=[seed$s]"
      names+=("topk-l18-x8-k$k-h0-seed$s")
    done
    for k in 16 32 64 128; do
      $PY "$REPO/scripts/train_sae.py" --cache "$CACHE" --out "$W" --variant standard --k $k --lr "$best" --seed $s >> "$LOGS/train-sae.log" 2>&1 || true
    done
    $PY "$REPO/scripts/train_sae.py" --cache "$CACHE" --out "$W" --variant authors --k 32 --lr "$best" --seed $s >> "$LOGS/train-sae.log" 2>&1 || true
  done
  for s in 1 2; do
    for a in 0.1 0.2 0.5 0.8; do
      tag="h$(printf '%.0e' $a | sed 's/e-0/e-/')"
      train composite-l18-x16-b8-$tag-seed$s $COMPOSITE autoencoder.hoyer=$a seed=$s "autoencoder.tags=[seed$s]"
      names+=("composite-l18-x16-b8-$tag-seed$s")
    done
  done
  for d in "$W"/topk-*adam*-seed[12]; do names+=("$(basename "$d")"); done
  score_all phase2b "${names[@]}"
  for name in composite-l18-x16-b8-h3e-1-seed1 composite-l18-x16-b8-h3e-1-seed2 "${names[@]}"; do
    case "$name" in composite-*)
      [ -f "$RUNS/phase2b/posthoc/$name.json" ] || $PY "$REPO/scripts/posthoc.py" --ae "$W/$name" --eval "$DATA/eval-heldout" \
          --stats "$DATA/cache-tail" --out "$RUNS/phase2b/posthoc/$name.json" --max-tokens 65536 >> "$LOGS/posthoc.log" 2>&1 ;;
    esac
  done
  $PY "$REPO/scripts/table.py" "$RUNS/phase2b" | tee "$RUNS/phase2b/table.txt"
  log "phase2b done"
  ;;

long)
  # The paper's appendix lists 2,048 training steps; the released config runs 1,024. This
  # stage trains three seeds of each model for 2,048 steps on a larger cache and repeats
  # the seed analysis, next to the same analysis on the first three 1,024-step seeds.
  NB=2176                                   # batches extracted: 2,048 steps plus spare
  LCACHE="$AUTH/_activations/$BASE-l18-mlp-b$NB"
  if [ ! -f "$LCACHE/manifest.json" ]; then
    if [ -d "$RCACHE" ]; then
      log "remove the random-model cache to make room (phase1 rebuilds it from the stored sequences)"
      rm -rf "$RCACHE"
    fi
    log "extract training cache of $NB batches"
    mv "$CACHE" "$CACHE-b1280"              # the authors' extractor writes to a fixed folder name
    if ! (cd "$AUTH" && uv run extract model_name="$MODEL" layer=18 steps=$NB) > "$LOGS/extract-long.log" 2>&1; then
      rm -rf "$CACHE"; mv "$CACHE-b1280" "$CACHE"
      log "FAILED extraction of the larger cache; the first cache is back in place"; exit 1
    fi
    mv "$CACHE" "$LCACHE"; mv "$CACHE-b1280" "$CACHE"
  fi
  HELD="$DATA/eval-heldout-long"
  [ -f "$HELD/manifest.json" ] || $PY "$REPO/scripts/filter_eval.py" --eval "$DATA/eval-heldout" --exclude "$LCACHE" --out "$HELD" | tee -a "$LOGS/driver.log"

  LC=(); LT=(); SC=(); ST=()
  for s in 0 1 2; do
    train topk-l18-x8-k32-h0-steps2048-seed$s activations=$LCACHE model_name=$MODEL autoencoder.kind=topk autoencoder.d_latent=8192 \
        autoencoder.hoyer=0 autoencoder.k=32 seed=$s steps=2048 "autoencoder.tags=[steps2048,seed$s]"
    train composite-l18-x16-b8-h3e-1-steps2048-seed$s activations=$LCACHE model_name=$MODEL autoencoder.kind=composite \
        autoencoder.d_hidden=16384 autoencoder.d_latent=8192 autoencoder.hoyer=0.3 seed=$s steps=2048 "autoencoder.tags=[steps2048,seed$s]"
    LC+=("$W/composite-l18-x16-b8-h3e-1-steps2048-seed$s"); LT+=("$W/topk-l18-x8-k32-h0-steps2048-seed$s")
    SC+=("$W/composite-l18-x16-b8-h3e-1-seed$s");           ST+=("$W/topk-l18-x8-k32-h0-seed$s")
  done
  for d in "${LC[@]}" "${LT[@]}" "${SC[@]}" "${ST[@]}" "$W/composite-l18-x16-b8-h3e-1"; do
    [ -d "$d" ] || continue
    score "$d" "$HELD" "$RUNS/long/heldout/$(basename "$d").json"
    score "$d" "$DATA/cache-head" "$RUNS/long/cache_head/$(basename "$d").json"
  done
  $PY "$REPO/scripts/table.py" "$RUNS/long" | tee "$RUNS/long/table.txt"

  S="$REPO/scripts/seed_study.py"
  [ -f "$RUNS/seed_study/composite_long.json" ]   || $PY $S --runs "${LC[@]}" --name composite_long --hungarian-all > "$LOGS/study-long.log" 2>&1
  [ -f "$RUNS/seed_study/composite_3seeds.json" ] || $PY $S --runs "${SC[@]}" --name composite_3seeds --hungarian-all >> "$LOGS/study-long.log" 2>&1
  [ -f "$RUNS/seed_study/topk_long.json" ]        || $PY $S --runs "${LT[@]}" --name topk_long --hungarian-all >> "$LOGS/study-long.log" 2>&1
  [ -f "$RUNS/seed_study/topk_3seeds.json" ]      || $PY $S --runs "${ST[@]}" --name topk_3seeds --hungarian-all >> "$LOGS/study-long.log" 2>&1
  [ -f "$RUNS/seed_study/composite_long_duplicates.json" ] || $PY "$REPO/scripts/duplicates.py" --runs "${LC[@]}" \
      --out "$RUNS/seed_study/composite_long_duplicates.json" >> "$LOGS/study-long.log" 2>&1
  A="$REPO/scripts/ablate_sets.py"
  for s in 0 1 2; do
    for pair in "composite_long ${LC[$s]}" "composite_3seeds ${SC[$s]}" "topk_long ${LT[$s]}" "topk_3seeds ${ST[$s]}"; do
      set -- $pair
      [ -f "$RUNS/seed_study/$1_ablate_seed$s.json" ] || $PY $A --study "$RUNS/seed_study/$1" --ae "$2" --run $s --eval "$HELD" \
          --thetas 0.49 0.7 --out "$RUNS/seed_study/$1_ablate_seed$s.json" >> "$LOGS/study-long.log" 2>&1
    done
  done
  log "long done"
  ;;
long0)
  # The other two bilinear variants of the paper's Fig. 4 at 2,048 steps (needs the cache from `long`).
  LCACHE="$AUTH/_activations/$BASE-l18-mlp-b2176"
  HELD="$DATA/eval-heldout-long"
  train quadratic-l18-x16-b8-h3e-1-steps2048-seed0 activations=$LCACHE model_name=$MODEL autoencoder.kind=quadratic \
      autoencoder.d_hidden=16384 autoencoder.d_latent=8192 autoencoder.hoyer=0.3 seed=0 steps=2048 'autoencoder.tags=[steps2048,seed0]'
  train atomic-l18-x8-h3e-1-steps2048-seed0 activations=$LCACHE model_name=$MODEL autoencoder.kind=atomic \
      autoencoder.d_latent=8192 autoencoder.hoyer=0.3 seed=0 steps=2048 'autoencoder.tags=[steps2048,seed0]'
  for name in quadratic-l18-x16-b8-h3e-1-steps2048-seed0 atomic-l18-x8-h3e-1-steps2048-seed0 quadratic-l18-x16-b8-h3e-1-seed0 atomic-l18-x8-h3e-1-seed0; do
    score "$W/$name" "$HELD" "$RUNS/long/heldout/$name.json"
    score "$W/$name" "$DATA/cache-head" "$RUNS/long/cache_head/$name.json"
  done
  $PY "$REPO/scripts/table.py" "$RUNS/long" | tee "$RUNS/long/table.txt"
  log "long0 done"
  ;;
phase0b)
  # Follow-up to the Phase 0 gap (retrained bilinear models 5-9% above Fig. 4):
  # how the composite error depends on training length, and the atomic model at the size
  # the authors' figure script loads (16,384 latents; their README command trains 8,192).
  names=()
  for st in 512 768 1216; do
    train composite-l18-x16-b8-h3e-1-steps$st $COMPOSITE autoencoder.hoyer=0.3 seed=0 steps=$st "autoencoder.tags=[steps$st]"
    names+=("composite-l18-x16-b8-h3e-1-steps$st")
  done
  train atomic-l18-x16-h3e-1-seed0 activations=$CACHE model_name=$MODEL autoencoder.kind=atomic \
      autoencoder.d_latent=16384 autoencoder.hoyer=0.3 seed=0 'autoencoder.tags=[seed0]'
  names+=("atomic-l18-x16-h3e-1-seed0")
  score_all phase0b "${names[@]}"
  $PY "$REPO/scripts/table.py" "$RUNS/phase0b" | tee "$RUNS/phase0b/table.txt"
  log "phase0b done"
  ;;

examples)
  # top-activating held-out tokens for random stable and unstable latents of seed 0
  mkdir -p "$RUNS/examples"
  $PY "$REPO/scripts/examples.py" --study "$RUNS/seed_study/composite" --ae "$W/composite-l18-x16-b8-h3e-1-seed0" \
      --eval "$DATA/eval-heldout" --theta 0.49 --out "$RUNS/examples/composite_theta0.49.md"
  $PY "$REPO/scripts/examples.py" --study "$RUNS/seed_study/topk" --ae "$W/topk-l18-x8-k32-h0-seed0" \
      --eval "$DATA/eval-heldout" --theta 0.7 --out "$RUNS/examples/topk_theta0.7.md"
  log "examples done"
  ;;

*) echo "unknown stage $1"; exit 2 ;;
esac
