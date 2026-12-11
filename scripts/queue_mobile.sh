#!/bin/bash
# Mobile ground station experiments (2026-11-30). Resumable.
#   nohup scripts/queue_mobile.sh > runs/isaac/queue_mobile.out 2>&1 &
# Arena (distance + walls + zones, hidden drops off), teams of 5 drones sharing ONE ground robot
# that carries the access point + edge server; 100 ms deadline; 60 s episodes.
#   M1 "station moves by script, drones decide": drone PPO with a static vs a following station
#   M2 "two PPOs": station PPO (drones frozen = M1 follow PPO), then drone PPO retrained with that station frozen
set -u
source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh" && conda activate isaaclab
P=${MRS_PROJECT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "${ISAACLAB:-$HOME/Drone/IsaacLab}"
LOG=$P/runs/isaac/queue_mobile_logs; mkdir -p $LOG
done_run() { [ -f $P/runs/isaac/$1/DONE ]; }
T() { name=$1; shift; done_run $name && { echo "skip $name (done)"; return; }; echo "$(date +%T) train $name"; rm -rf $P/runs/isaac/$name; ./isaaclab.sh -p $P/isaac/train.py --name $name "$@" > $LOG/$name.log 2>&1 || echo "FAILED $name"; }
S() { name=$1; shift; done_run $name && { echo "skip $name (done)"; return; }; echo "$(date +%T) train station $name"; rm -rf $P/runs/isaac/$name; ./isaaclab.sh -p $P/isaac/train_station.py --name $name "$@" > $LOG/$name.log 2>&1 || echo "FAILED $name"; }
E() { name=$1; shift; [ -f $P/runs/isaac/$name/results.json ] && { echo "skip $name (done)"; return; }; echo "$(date +%T) eval $name"; ./isaaclab.sh -p $P/isaac/evaluate.py --out runs/isaac/$name "$@" > $LOG/$name.log 2>&1 || echo "FAILED $name"; }
df -h / | tail -1
# link calibrated to the ESP32 desk measurement (12 KB in ~11 ms => ~9 Mbit/s, ping ~3 ms) instead of the 4 Mbit/s placeholder
mob() { echo "{\"team_size\": 5, \"congestion\": {\"p_start\": 0.0}, \"link\": {\"bandwidth_max_mbps\": 9.0, \"rtt_min_ms\": 3}, \"episode\": {\"steps\": 600, \"deadline_ms\": 100}, \"mobile\": {\"mode\": \"$1\"${2:-}}}"; }
EV="--num_envs 2800 --episodes 2 --tune_episodes 2"

# ===== M1: drone PPO with a scripted station
for mode in static follow; do
  for o in link_rssi link_rssi_team; do for s in 0 1 2; do
    T mob_${mode}_${o}_s$s --obs $o --seed $s --num_envs 1020 --set "$(mob $mode)"
  done; done
done
ALL=""; for mode in static follow; do for o in link_rssi link_rssi_team; do for s in 0 1 2; do ALL="$ALL ${mode}_${o}_s$s=runs/isaac/mob_${mode}_${o}_s$s"; done; done; done
E eval_mob_static $EV --ppo $ALL --set "$(mob static)"
E eval_mob_follow $EV --ppo $ALL --set "$(mob follow)"
echo "$(date +%T) ===== M1 done"

# ===== M2: station PPO, then drone PPO with the station PPO frozen
for s in 0 1 2; do
  S station_s$s --seed $s --drone runs/isaac/mob_follow_link_rssi_team_s$s --set "$(mob external)"
  T mob_stppo_link_rssi_team_s$s --obs link_rssi_team --seed $s --num_envs 1020 --set "$(mob ppo ", \"station_policy\": \"runs/isaac/station_s$s\"")"
done
for s in 0 1 2; do
  PPO="follow_link_rssi_team_s$s=runs/isaac/mob_follow_link_rssi_team_s$s stppo_link_rssi_team_s$s=runs/isaac/mob_stppo_link_rssi_team_s$s"
  E eval_mob_stationppo_s$s $EV --ppo $PPO --set "$(mob ppo ", \"station_policy\": \"runs/isaac/station_s$s\"")"
done
echo "$(date +%T) ===== M2 done, all done"; df -h / | tail -1
