#!/bin/bash
# Phase 2 (2026-11-30): several fixed ground stations in the apartment, link from the ESP32 recordings
# (every station assumed to behave like the measured laptop; isaac/stations_env.py). Resumable.
#   nohup scripts/queue_stations.sh > runs/isaac/queue_stations.out 2>&1 &
# 1 station (desk; same distance model, the fair baseline), 2 (desk + living room), 3 (+ kitchen);
# swarms of 3 and 5 drones; deadlines 100 and 60 ms; PPO with teammate input (3 seeds) vs tuned rules.
set -u
source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh" && conda activate isaaclab
P=${MRS_PROJECT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "${ISAACLAB:-$HOME/Drone/IsaacLab}"
LOG=$P/runs/isaac/queue_stations_logs; mkdir -p $LOG
done_run() { [ -f $P/runs/isaac/$1/DONE ]; }
T() { name=$1; shift; done_run $name && { echo "skip $name (done)"; return; }; echo "$(date +%T) train $name"; rm -rf $P/runs/isaac/$name; ./isaaclab.sh -p $P/isaac/train.py --name $name "$@" > $LOG/$name.log 2>&1 || echo "FAILED $name"; }
E() { name=$1; shift; [ -f $P/runs/isaac/$name/results.json ] && { echo "skip $name (done)"; return; }; echo "$(date +%T) eval $name"; ./isaaclab.sh -p $P/isaac/evaluate.py --out runs/isaac/$name "$@" > $LOG/$name.log 2>&1 || echo "FAILED $name"; }
R() { out=$1; shift; [ -f $P/$out ] && { echo "skip $out (done)"; return; }; echo "$(date +%T) record $out"; ./isaaclab.sh -p $P/isaac/record_episode.py --out $out "$@" > $LOG/record_$(basename $out).log 2>&1 || echo "FAILED record $out"; }
df -h / | tail -1
declare -A XY=( [1]='[[4.0, 2.0]]' [2]='[[4.0, 2.0], [9.5, 8.0]]' [3]='[[4.0, 2.0], [9.5, 8.0], [10.0, 3.0]]' )
cfg() { echo "{\"layout\": \"apartment\", \"team_size\": $2, \"episode\": {\"deadline_ms\": $3}, \"stations\": {\"xy\": ${XY[$1]}}}"; }

for k in 5 3; do for d in 100 60; do for n in 1 2 3; do
  SET="$(cfg $n $k $d)"
  PPO=""
  for s in 0 1 2; do
    T st${n}_t${k}_d${d}_link_rssi_team_s$s --obs link_rssi_team --seed $s --num_envs 510 --set "$SET"
    PPO="$PPO link_rssi_team_s$s=runs/isaac/st${n}_t${k}_d${d}_link_rssi_team_s$s"
  done
  NE=2800; [ $k -eq 3 ] && NE=1536
  E eval_st${n}_t${k}_d${d} --num_envs $NE --tune_episodes 5 --ppo $PPO --set "$SET"
done; done; done
echo "$(date +%T) ===== training + evals done"

# simulation videos: 5 drones, 100 ms, 1 / 2 / 3 stations
for n in 1 2 3; do
  R runs/videos/data/st${n}_team5_d100.npz --layout apartment --deadline 100 --team 5 --num_envs 5 --ticks 400 \
    --rules runs/isaac/eval_st${n}_t5_d100 --ppo "PPO + teammates=runs/isaac/st${n}_t5_d100_link_rssi_team_s0" \
    --extra "{\"stations\": {\"xy\": ${XY[$n]}}}"
done
cd $P && for n in 1 2 3; do [ -f runs/videos/stations${n}_team5.mp4 ] || python viz/make_videos.py st$n > runs/isaac/queue_stations_logs/video_st$n.log 2>&1 || echo "FAILED video st$n"; done
echo "$(date +%T) ===== all done"; df -h / | tail -1
