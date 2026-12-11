#!/bin/bash
# Replays the recorded walk again for the paper's efficiency table, now also saving deadline-hit
# rates (isaac/flight_eval.py). Same commands as the original walk tests, written to
# runs/isaac/paper_hits/ so the original results stay untouched. Rewards must match the originals.
set -eu
source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh" && conda activate isaaclab
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=
OUT=runs/isaac/paper_hits
F() { name=$1; shift; [ -f $OUT/$name/results.json ] && { echo "skip $name"; return; }; echo "$(date +%T) $name"; python isaac/flight_eval.py --out $OUT/$name "$@" > /dev/null; }

F flight_d60_apt --deadline 60 --rules apt=runs/isaac/eval_apt_d60_v2 \
  --ppo apt_link_rssi_s0=runs/isaac/apt_d60_link_rssi_s0 apt_link_rssi_s1=runs/isaac/apt_d60_link_rssi_s1 \
        apt_link_rssi_s2=runs/isaac/apt_d60_link_rssi_s2
for k in 3 5; do for d in 100 60; do
  PPO=""
  for o in link_rssi link_rssi_team; do for s in 0 1 2; do PPO="$PPO ${o}_s$s=runs/isaac/team${k}_d${d}_${o}_s$s"; done; done
  F flight_team${k}_d$d --deadline $d --team $k --rules team=runs/isaac/eval_team${k}_d$d --ppo $PPO
done; done
echo "$(date +%T) done"
