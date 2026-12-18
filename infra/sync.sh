#!/usr/bin/env bash
# Laptop side: send the current commit to the GPU instance (git bundle over scp, then pull).
set -euo pipefail
IP=$(cat "$USERPROFILE/.ssh/bae_gpu.host")
OPTS="-i $USERPROFILE/.ssh/kvm_gpu -o UserKnownHostsFile=$USERPROFILE/.ssh/known_hosts_bae -o ConnectTimeout=15"
cd "$(dirname "$0")/.."
git bundle create "$TEMP/bae.bundle" --all >/dev/null 2>&1
scp -q $OPTS "$TEMP/bae.bundle" ubuntu@$IP:~/bae.bundle
ssh $OPTS ubuntu@$IP 'cd ~/bae && git pull -q ~/bae.bundle master && git log --oneline | head -1'
