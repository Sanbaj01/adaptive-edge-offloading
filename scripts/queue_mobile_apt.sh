#!/bin/bash
# Phase 3 (2026-11-30): ONE mobile ground station in the apartment, ESP32-like link (isaac/stations_env.py).
#   static : station stays at the desk
#   route  : station drives a fixed, predetermined loop through the rooms (like a car on a set route), 0.5 m/s
#   ppo    : station driven by its own PPO (train_station.py), drones frozen = route-trained drone PPO;
#            then the drone PPO is retrained with that station PPO frozen ("two PPOs")
# Swarms of 5 and 3, 100 ms, 60 s episodes. Resumable.
#   nohup scripts/queue_mobile_apt.sh > runs/isaac/queue_mobile_apt.out 2>&1 &
set -u
source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh" && conda activate isaaclab
P=${MRS_PROJECT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "${ISAACLAB:-$HOME/Drone/IsaacLab}"
LOG=$P/runs/isaac/queue_mobile_apt_logs; mkdir -p $LOG
done_run() { [ -f $P/runs/isaac/$1/DONE ]; }
T() { name=$1; shift; done_run $name && { echo "skip $name (done)"; return; }; echo "$(date +%T) train $name"; rm -rf $P/runs/isaac/$name; ./isaaclab.sh -p $P/isaac/train.py --name $name "$@" > $LOG/$name.log 2>&1 || echo "FAILED $name"; }
S() { name=$1; shift; done_run $name && { echo "skip $name (done)"; return; }; echo "$(date +%T) train station $name"; rm -rf $P/runs/isaac/$name; ./isaaclab.sh -p $P/isaac/train_station.py --name $name "$@" > $LOG/$name.log 2>&1 || echo "FAILED $name"; }
E() { name=$1; shift; [ -f $P/runs/isaac/$name/results.json ] && { echo "skip $name (done)"; return; }; echo "$(date +%T) eval $name"; ./isaaclab.sh -p $P/isaac/evaluate.py --out runs/isaac/$name "$@" > $LOG/$name.log 2>&1 || echo "FAILED $name"; }
R() { out=$1; shift; [ -f $P/$out ] && { echo "skip $out (done)"; return; }; echo "$(date +%T) record $out"; ./isaaclab.sh -p $P/isaac/record_episode.py --out $out "$@" > $LOG/record_$(basename $out).log 2>&1 || echo "FAILED record $out"; }
df -h / | tail -1
ROUTE='[[4.0, 2.0], [3.55, 4.27], [5.09, 5.46], [7.27, 5.55], [9.18, 5.46], [10.27, 9.0], [7.73, 8.0], [7.27, 5.55], [5.09, 5.46], [3.55, 4.27]]'
st() {   # st MODE [extra json]
  echo "{\"stations\": {\"xy\": [[4.0, 2.0]], \"mobile\": $1, \"route\": $ROUTE, \"speed_mps\": 0.5${2:-}}}"
}
cfg() {  # cfg K MODE [extra]
  local s; s=$(st "$2" "${3:-}")
  echo "{\"layout\": \"apartment\", \"team_size\": $1, \"episode\": {\"deadline_ms\": 100, \"steps\": 600}, ${s:1:${#s}-2}}"
}

for k in 5 3; do
  NE=2800; [ $k -eq 3 ] && NE=1536
  EV="--num_envs $NE --episodes 2 --tune_episodes 2"
  # static and route stations: drone PPO
  for mode in static route; do
    M=null; [ $mode = route ] && M='"route"'
    for s in 0 1 2; do T mapt_${mode}_t${k}_link_rssi_team_s$s --obs link_rssi_team --seed $s --num_envs 510 --set "$(cfg $k "$M")"; done
  done
  ALL=""; for mode in static route; do for s in 0 1 2; do ALL="$ALL ${mode}_s$s=runs/isaac/mapt_${mode}_t${k}_link_rssi_team_s$s"; done; done
  E eval_mapt_static_t$k $EV --ppo $ALL --set "$(cfg $k null)"
  E eval_mapt_route_t$k $EV --ppo $ALL --set "$(cfg $k '"route"')"
  # two PPOs: station PPO (drones frozen = route-trained drone PPO), then drone PPO with that station frozen
  for s in 0 1 2; do
    S mapt_station_t${k}_s$s --seed $s --num_envs 1020 --drone runs/isaac/mapt_route_t${k}_link_rssi_team_s$s --set "$(cfg $k '"external"')"
    T mapt_stppo_t${k}_link_rssi_team_s$s --obs link_rssi_team --seed $s --num_envs 510 \
      --set "$(cfg $k '"ppo"' ", \"station_policy\": \"runs/isaac/mapt_station_t${k}_s$s\"")"
    E eval_mapt_stppo_t${k}_s$s $EV --ppo route_s$s=runs/isaac/mapt_route_t${k}_link_rssi_team_s$s stppo_s$s=runs/isaac/mapt_stppo_t${k}_link_rssi_team_s$s \
      --set "$(cfg $k '"ppo"' ", \"station_policy\": \"runs/isaac/mapt_station_t${k}_s$s\"")"
  done
done
echo "$(date +%T) ===== training + evals done"

# videos: 5 drones, static vs route vs PPO station (seed 0), same flights
R runs/videos/data/mapt_static.npz --layout apartment --deadline 100 --team 5 --num_envs 5 --ticks 600 --rules runs/isaac/eval_mapt_static_t5 \
  --ppo "PPO + teammates=runs/isaac/mapt_static_t5_link_rssi_team_s0" --extra "$(cfg 5 null)"
R runs/videos/data/mapt_route.npz --layout apartment --deadline 100 --team 5 --num_envs 5 --ticks 600 --rules runs/isaac/eval_mapt_route_t5 \
  --ppo "PPO + teammates=runs/isaac/mapt_route_t5_link_rssi_team_s0" --extra "$(cfg 5 '"route"')"
R runs/videos/data/mapt_ppo.npz --layout apartment --deadline 100 --team 5 --num_envs 5 --ticks 600 --rules runs/isaac/eval_mapt_stppo_t5_s0 \
  --ppo "PPO + teammates=runs/isaac/mapt_stppo_t5_link_rssi_team_s0" --extra "$(cfg 5 '"ppo"' ', "station_policy": "runs/isaac/mapt_station_t5_s0"')"
cd $P && { [ -f runs/videos/mobile_station_apartment.mp4 ] || python viz/make_videos.py mobile_apt > runs/isaac/queue_mobile_apt_logs/video.log 2>&1 || echo "FAILED video"; }
echo "$(date +%T) ===== all done"; df -h / | tail -1
