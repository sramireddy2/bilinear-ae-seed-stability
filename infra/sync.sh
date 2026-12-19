#!/usr/bin/env bash
# Laptop side: send the current commit to the GPU instance (git bundle over scp, then pull).
set -euo pipefail
IP=$(cat "$USERPROFILE/.ssh/bae_gpu.host")
OPTS="-i $USERPROFILE/.ssh/kvm_gpu -o UserKnownHostsFile=$USERPROFILE/.ssh/known_hosts_bae -o ConnectTimeout=15"
cd "$(dirname "$0")/.."
# The run script must not change under a running stage: bash reads it as it goes.
if ! git diff --quiet "$(ssh $OPTS ubuntu@$IP 'git -C ~/bae rev-parse HEAD')" HEAD -- infra/gpu_run.sh \
   && ssh $OPTS ubuntu@$IP 'pgrep -f "gpu_run.sh" >/dev/null'; then
  echo "refusing to sync: infra/gpu_run.sh changed and a stage is running on the instance" >&2; exit 1
fi
git bundle create "$TEMP/bae.bundle" --all >/dev/null 2>&1
scp -q $OPTS "$TEMP/bae.bundle" ubuntu@$IP:~/bae.bundle
ssh $OPTS ubuntu@$IP 'cd ~/bae && git pull -q ~/bae.bundle master && git log --oneline | head -1'
