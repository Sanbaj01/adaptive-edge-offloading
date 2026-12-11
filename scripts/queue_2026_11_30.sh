#!/bin/bash
# Experiment queue 2026-11-30 (resumable: finished trainings/evals/flight tests are skipped).
#   nohup scripts/queue_2026_11_30.sh > runs/isaac/queue_1130.out 2>&1 &
# (A) checks on the round-4 Isaac win: full-map rule, moved zone, Fourier features with hidden drops on
# (B) teams of 3 with measured camera accuracies (normal + hard scenes, 100 + 60 ms)
# (C) teams of 5 (original accuracies, 100 + 60 ms)
set -u
source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh" && conda activate isaaclab
P=${MRS_PROJECT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "${ISAACLAB:-$HOME/Drone/IsaacLab}"
LOG=$P/runs/isaac/queue_1130_logs; mkdir -p $LOG
run_done() {
  local d=$P/runs/isaac/$1
  [ -f $d/DONE ] && return 0
  [ -f $d/run.json ] || return 1
  python3 -c "
import json,os,sys
d='$d'; ts=json.load(open(d+'/run.json'))['args']['timesteps']
sys.exit(0 if os.path.exists(f'{d}/skrl/checkpoints/agent_{ts//640*640}.pt') else 1)"
}
T() { name=$1; shift; if run_done $name; then echo "skip $name (done)"; return; fi; echo "$(date +%T) train $name"; rm -rf $P/runs/isaac/$name; ./isaaclab.sh -p $P/isaac/train.py --name $name "$@" > $LOG/$name.log 2>&1 || echo "FAILED $name"; }
E() { name=$1; shift; [ -f $P/runs/isaac/$name/results.json ] && { echo "skip $name (done)"; return; }; echo "$(date +%T) eval $name"; ./isaaclab.sh -p $P/isaac/evaluate.py --out runs/isaac/$name "$@" > $LOG/$name.log 2>&1 || echo "FAILED $name"; }
F() { name=$1; shift; [ -f $P/runs/isaac/$name/results.txt ] && { echo "skip $name (done)"; return; }; echo "$(date +%T) flight $name"; (cd $P && CUDA_VISIBLE_DEVICES= python isaac/flight_eval.py --out runs/isaac/$name "$@" > $LOG/$name.log 2>&1) || echo "FAILED $name"; }
df -h / | tail -1

# ===== (A) checks on the round-4 win (arena, zones, 100 ms)
ENC=""; for s in 0 1 2; do ENC="$ENC enc_s$s=runs/isaac/nodrop_link_posenc_s$s"; done
NODROP='{"congestion": {"p_start": 0.0}}'
MOVED='{"congestion": {"p_start": 0.0}, "radio": {"interference_zones": [[4.0, 9.0, 2.5], [9.0, 2.5, 2.5], [9.0, 15.0, 2.0]]}}'
E check_fullmap_nodrop --ppo $ENC --set "$NODROP"          # A1: rule that knows the full static map
E check_moved_zone --ppo $ENC --set "$MOVED"               # A2: zone (15,22) moved to (9,2.5) after training
DROPS=""
for s in 0 1 2; do T zones_drops_link_posenc_s$s --obs link_posenc --seed $s; DROPS="$DROPS enc_drops_s$s=runs/isaac/zones_drops_link_posenc_s$s"; done
E check_posenc_drops_on --ppo $DROPS                      # A3: Fourier features with hidden drops on (default config)
echo "$(date +%T) ===== (A) done"; df -h / | tail -1

# ===== (B) teams of 3 with measured accuracies
for setname in camera camera_hard; do
  ACC=$(python -c "import json;r=json.load(open('$P/runs/$setname/results.json'));print(json.dumps({'onboard':{'accuracy':round(r['onboard_budget']['test_acc'],4)},'edge':{'accuracy':round(r['edge']['test_acc'],4),'inference_ms':2.0}}))") || { echo "FAILED acc $setname"; continue; }
  echo "$setname accuracies: $ACC"
  for d in 100 60; do
    SET=$(python -c "import json;a=json.loads('$ACC');a.update({'layout':'apartment','team_size':3,'episode':{'deadline_ms':$d}});print(json.dumps(a))")
    PPO=""
    for o in link_rssi link_rssi_team; do for s in 0 1 2; do
      T team3m_${setname}_d${d}_${o}_s$s --obs $o --seed $s --num_envs 510 --set "$SET"
      PPO="$PPO ${o}_s$s=runs/isaac/team3m_${setname}_d${d}_${o}_s$s"
    done; done
    E eval_team3m_${setname}_d$d --num_envs 1536 --tune_episodes 5 --ppo $PPO --set "$SET"
    F flight_team3m_${setname}_d$d --deadline $d --team 3 --rules team=runs/isaac/eval_team3m_${setname}_d$d --ppo $PPO --set "$ACC"
  done
done
echo "$(date +%T) ===== (B) done"; df -h / | tail -1

# ===== (C) teams of 5 (original accuracies)
for d in 100 60; do
  SET="{\"layout\": \"apartment\", \"team_size\": 5, \"episode\": {\"deadline_ms\": $d}}"
  PPO=""
  for o in link_rssi link_rssi_team; do for s in 0 1 2; do
    T team5_d${d}_${o}_s$s --obs $o --seed $s --num_envs 510 --set "$SET"
    PPO="$PPO ${o}_s$s=runs/isaac/team5_d${d}_${o}_s$s"
  done; done
  E eval_team5_d$d --num_envs 2800 --tune_episodes 5 --ppo $PPO --set "$SET"
  F flight_team5_d$d --deadline $d --team 5 --rules team=runs/isaac/eval_team5_d$d --ppo $PPO
done
echo "$(date +%T) ===== (C) done, all done"; df -h / | tail -1
