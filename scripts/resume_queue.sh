#!/bin/bash
# Resumable experiment queue (2026-11-25). Re-run any time: finished trainings, evaluations,
# flight tests and perception results are skipped.
#   nohup scripts/resume_queue.sh > runs/isaac/resume_queue.out 2>&1 &
set -u
source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh" && conda activate isaaclab
P=${MRS_PROJECT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "${ISAACLAB:-$HOME/Drone/IsaacLab}"
LOG=$P/runs/isaac/resume_logs; mkdir -p $LOG
run_done() {   # finished = DONE marker, or the last checkpoint expected for the run's planned timesteps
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
APT60='{"layout": "apartment", "pos_relative": true, "episode": {"deadline_ms": 60}}'
APT100='{"layout": "apartment", "episode": {"deadline_ms": 100}}'
APT100REL='{"layout": "apartment", "pos_relative": true, "episode": {"deadline_ms": 100}}'
SYN60R='{"layout": "synth_real", "episode": {"deadline_ms": 60}}'
SYN100='{"layout": "synth", "episode": {"deadline_ms": 100}}'

# ===== (a) rest of steps 2-3
T synthreal_d60_link_rssi_s1 --obs link_rssi --seed 1 --timesteps 20000 --set "$SYN60R"
T synthreal_d60_link_rssi_s2 --obs link_rssi --seed 2 --timesteps 20000 --set "$SYN60R"
for s in 0 1 2; do T synthreal_d60_link_rssi_posenc_s$s --obs link_rssi_posenc --seed $s --timesteps 20000 --set "$SYN60R"; done
for o in link link_rssi link_posenc link_rssi_posenc; do for s in 0 1 2; do T apt_d100_${o}_s$s --obs $o --seed $s --set "$APT100"; done; done
for s in 0 1 2; do T synth_d100_link_rssi_s$s --obs link_rssi --seed $s --timesteps 20000 --set "$SYN100"; done

FT=""; for o in link_rssi link_rssi_posenc; do for s in 0 1 2; do FT="$FT ft_${o}_s$s=runs/isaac/ft_d60_${o}_s$s scratch2k_${o}_s$s=runs/isaac/scratch2k_d60_${o}_s$s"; done; done
SR=""; for o in link_rssi link_rssi_posenc; do for s in 0 1 2; do SR="$SR synthreal_${o}_s$s=runs/isaac/synthreal_d60_${o}_s$s"; done; done
SY=""; for s in 0 1 2; do SY="$SY synth_link_rssi_s$s=runs/isaac/synth_d60_link_rssi_s$s"; done
A100=""; for o in link link_rssi link_posenc link_rssi_posenc; do for s in 0 1 2; do A100="$A100 apt_${o}_s$s=runs/isaac/apt_d100_${o}_s$s"; done; done
S100=""; for s in 0 1 2; do S100="$S100 synth_link_rssi_s$s=runs/isaac/synth_d100_link_rssi_s$s"; done
APTR=""; for s in 0 1 2; do APTR="$APTR apt_link_rssi_s$s=runs/isaac/apt_d60_link_rssi_s$s"; done
E eval_apt_d60_ft --ppo $FT $SR $SY --set "$APT60"
E eval_synthreal_d60 --num_envs 2048 --tune_episodes 10 --ppo $SR $SY --set "$SYN60R"
E eval_apt_d100 --ppo $A100 --set "$APT100"
E eval_apt_d100_from_synth --ppo $S100 --set "$APT100REL"
E eval_synth_d100 --num_envs 2048 --tune_episodes 10 --ppo $S100 --set "$SYN100"
F flight_d60_ft_real --deadline 60 --rules apt=runs/isaac/eval_apt_d60_v2 --ppo $FT $SR $SY $APTR
F flight_d100 --deadline 100 --rules apt=runs/isaac/eval_apt_d100 synth=runs/isaac/eval_synth_d100 --ppo $A100 $S100
echo "$(date +%T) ===== steps 1-3 done"; df -h / | tail -1

# ===== (b) step 4: teams of 3
for d in 100 60; do
  SET="{\"layout\": \"apartment\", \"team_size\": 3, \"episode\": {\"deadline_ms\": $d}}"
  PPO=""
  for o in link_rssi link_rssi_team; do for s in 0 1 2; do
    T team3_d${d}_${o}_s$s --obs $o --seed $s --num_envs 510 --set "$SET"
    PPO="$PPO ${o}_s$s=runs/isaac/team3_d${d}_${o}_s$s"
  done; done
  E eval_team3_d$d --num_envs 1536 --tune_episodes 5 --ppo $PPO --set "$SET"
  F flight_team3_d$d --deadline $d --team 3 --rules team=runs/isaac/eval_team3_d$d --ppo $PPO
done
echo "$(date +%T) ===== step 4 done"; df -h / | tail -1

# ===== (c) step 5: hard scenes (smaller set; frames deleted afterwards)
cd $P
if [ -f runs/camera_hard/results.json ]; then echo "skip hard perception (done)"; else
echo "$(date +%T) render hard"
python perception/render.py --hard --n 16000 --seed 10 --out runs/camera_hard/train > /dev/null && \
python perception/render.py --hard --n 3000 --seed 11 --out runs/camera_hard/val > /dev/null && \
python perception/render.py --hard --n 5000 --seed 12 --out runs/camera_hard/test > /dev/null && \
CAMERA_SET=camera_hard python perception/train.py > runs/camera_hard/train.log 2>&1 || echo "FAILED hard perception"
rm -f runs/camera_hard/*/frames.npy
fi
echo "$(date +%T) ===== hard perception done"; df -h / | tail -1

# ===== (d) close the loop: measured accuracies in the apartment offload problem (60 ms)
cd "${ISAACLAB:-$HOME/Drone/IsaacLab}"
for setname in camera camera_hard; do
  ACC=$(python -c "import json;r=json.load(open('$P/runs/$setname/results.json'));print(json.dumps({'onboard':{'accuracy':round(r['onboard_budget']['test_acc'],4)},'edge':{'accuracy':round(r['edge']['test_acc'],4),'inference_ms':2.0}}))") || { echo "FAILED acc $setname"; continue; }
  echo "$setname accuracies: $ACC"
  SET=$(python -c "import json;a=json.loads('$ACC');a.update({'layout':'apartment','episode':{'deadline_ms':60}});print(json.dumps(a))")
  PPO=""
  for s in 0 1 2; do T measured_${setname}_d60_link_rssi_s$s --obs link_rssi --seed $s --set "$SET"; PPO="$PPO link_rssi_s$s=runs/isaac/measured_${setname}_d60_link_rssi_s$s"; done
  E eval_measured_${setname}_d60 --ppo $PPO --set "$SET"
  F flight_measured_${setname}_d60 --deadline 60 --rules apt=runs/isaac/eval_measured_${setname}_d60 --ppo $PPO --set "$ACC"
done
echo "$(date +%T) all done"; df -h / | tail -1
