# Adaptive Edge Offloading for Resource-Constrained Aerial Swarms

Code, data and results for our course project (Sanbaj Ansari, Abhijeet Pandey, 2026).

A nano drone such as the Crazyflie cannot run a good vision model on board. At every 100 ms
control tick it can either run a small onboard model (fast, less accurate) or send the camera
frame over WiFi to an edge server (more accurate, but late when the link is bad). A result
that misses the deadline scores -1, an on-time correct result +1 and an on-time wrong result 0.
We train PPO policies to make this choice and compare them with hand-written rules that are tuned
as carefully as PPO is trained, in a Gymnasium simulator, in Isaac Lab, and on WiFi recordings made
with an ESP32 board in an apartment. No real drone was available, so nothing here was flown.

- Paper (6 pages): [`paper/paper.pdf`](paper/paper.pdf)
- Full report (21 pages): [`report/MRS_project_report_formal.pdf`](report/MRS_project_report_formal.pdf)

## Contents

1. [Repository layout](#repository-layout)
2. [What you need](#what-you-need)
3. [Setup](#setup)
4. [Quick check (CPU, about 5 minutes)](#quick-check-cpu-about-5-minutes)
5. [Rebuilding the paper and the report](#rebuilding-the-paper-and-the-report)
6. [Rerunning the experiments](#rerunning-the-experiments)
7. [How exactly each run was trained](#how-exactly-each-run-was-trained)
8. [What reproduces exactly and what does not](#what-reproduces-exactly-and-what-does-not)
9. [Where each result comes from](#where-each-result-comes-from)
10. [ESP32 link recorder](#esp32-link-recorder)
11. [Known problems](#known-problems)
12. [Limitations](#limitations)

## Repository layout

| Path | Contents |
|---|---|
| `config/default.yaml` | Every number of the Stage 1 simulator (latencies, accuracies, link model, reward) |
| `offload/` | Stage 1 Gymnasium environment, link model, rules, evaluation, ESP32 trace loader and replay, generated worlds |
| `scripts/` | Stage 1 training and evaluation, generalization test, trace replay, Isaac experiment queues, `show_command.py` |
| `isaac/` | Isaac Lab environments (arena, apartment, generated worlds, teams, stations, mobile station), training, evaluation, walk replay |
| `perception/` | Camera frame renderer (PyTorch ray caster) and the onboard and edge classifiers |
| `esp32/` | ESP32 link recorder firmware and the laptop server that logs ping, 12 KB transfer time and RSSI |
| `runs/` | Saved results: raw ESP32 recordings, result tables, run configurations and the final checkpoint of every run |
| `paper/` | The paper (`paper.tex`), `paper_numbers.py`, `make_paper_figures.py`, `rerun_walk_hits.sh` |
| `report/` | The long report, its page source, `make_figures.py`, `build_pdf.sh` |
| `env/` | Exact package list of the Isaac Lab environment |
| `viz/`, `presentation/`, `explainer_video/` | Videos, slides and the explainer film sources |

## What you need

| Part | Hardware | Software |
|---|---|---|
| Stage 1, trace replay, walk replay, paper and report numbers | Any x86-64 Linux machine; CPU only | conda, Python 3.11 (`mrs` env) |
| Isaac Lab experiments | NVIDIA GPU | Isaac Sim 5.1.0, Isaac Lab 2.3.2, skrl 2.1.0 (`isaaclab` env) |
| Camera frames and classifiers | NVIDIA GPU recommended | `mrs` env |
| ESP32 recordings (optional, the data is included) | ESP32-WROOM-32 board, laptop that can run a 2.4 GHz hotspot | `arduino-cli` with the esp32 core |

We used one laptop for everything: an NVIDIA GeForce RTX 5060 Laptop GPU (8 GB, driver 595.99),
an AMD Ryzen AI 7 350 CPU and 14 GB of RAM, running Linux.

## Setup

```bash
git clone https://github.com/Abhijeet-Pand3y/adaptive-edge-offloading.git
cd adaptive-edge-offloading
export MRS_PROJECT=$PWD
```

**`mrs` environment** (Stage 1, trace replay, perception, paper and report numbers).
`requirements.txt` is the exact package list of the environment we used:

```bash
conda create -n mrs python=3.11 -y
conda activate mrs
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

**`isaaclab` environment** (everything under `isaac/`). Install Isaac Sim 5.1.0 and Isaac Lab
following the Isaac Lab documentation. We used Isaac Lab at commit `3e73d6dd` (version 2.3.2) with
skrl 2.1.0 and torch 2.7.0+cu128 on Python 3.11. The full package list is in
[`env/isaaclab_pip_freeze.txt`](env/isaaclab_pip_freeze.txt). Isaac scripts are started from the
Isaac Lab checkout with `./isaaclab.sh -p`:

```bash
export ISAACLAB=/path/to/IsaacLab          # the queue scripts default to ~/Drone/IsaacLab
export CONDA_ROOT=/path/to/miniconda3      # the queue scripts default to ~/miniconda3
```

## Quick check (CPU, about 5 minutes)

These commands rerun parts of the work from the saved models and recordings. The first and third
overwrite saved files, so `git status` afterwards shows whether anything changed.

```bash
conda activate mrs
export CUDA_VISIBLE_DEVICES=                                      # CPU only
python scripts/evaluate.py --run runs/drops_medium               # about 30 s; rewrites runs/drops_medium/scenarios.md
python scripts/trace_replay.py eval --deadline 60 > walk_d60.txt  # about 4 min; compare with runs/trace/eval_d60.txt
python report/make_figures.py                                    # rewrites report/numbers.json and report/figures/
git status --short
```

We ran these on a fresh clone on 9 December 2026. `scenarios.md`, `numbers.json` and the figures
came out unchanged, and every reward in `walk_d60.txt` matched `runs/trace/eval_d60.txt`. Two
labels differ, because they were renamed in the code after that file was saved ("map rule" is now
"map rule (surveyed apartment)"). The replay also rewrites `runs/trace/d60/eval.json` in a newer
layout with the same numbers.

## Rebuilding the paper and the report

```bash
conda activate mrs
python paper/make_paper_figures.py      # paper/figures/walk_latency_cdf.pdf
python paper/paper_numbers.py           # paper/paper_numbers.json: latency, hit rates, model sizes
tectonic -X compile paper/paper.tex     # needs XeLaTeX; we used tectonic

python report/make_figures.py           # report/figures/ and report/numbers.json
report/build_pdf.sh                     # report/MRS_project_report_formal.pdf (needs Chrome or Chromium)
```

`paper_numbers.py` reads every number the paper uses from `runs/`. The deadline-hit rates on the
recorded walk come from `paper/rerun_walk_hits.sh` (isaaclab env, CPU, about 4 minutes), which
repeats the original walk tests with a hit counter added to `isaac/flight_eval.py` and writes
`runs/isaac/paper_hits/`. `paper_numbers.py` stops with an error if those rewards differ from the
original results; they are identical.

## Rerunning the experiments

Times are for the laptop above.

**Stage 1** (mrs env, CPU, about 2 minutes per 1-million-step run):

```bash
python scripts/train.py --timesteps 1000000 --out runs/ppo   # default config: no hidden drops (as runs/drops_off)
python scripts/evaluate.py --run runs/ppo                    # sweep.csv, scenarios.md
python scripts/generalization.py                             # 14 shifted networks; needs the six randomized_* runs
```

**Trace replay and generated worlds** (mrs env, CPU). We trained 42 runs: 3 input sets on the
recorded map (300,000 steps) and 4 on generated worlds (1,000,000 steps), 3 seeds and 2 deadlines
each:

```bash
for d in 60 100; do for o in link link_rssi link_posenc; do for s in 0 1 2; do
  python scripts/trace_replay.py train --obs $o --deadline $d --seed $s
done; done; done
for d in 60 100; do for o in link link_rssi link_posenc link_rssi_posenc; do for s in 0 1 2; do
  python scripts/trace_replay.py train --obs $o --deadline $d --seed $s --timesteps 1000000 --world random
done; done; done
python scripts/trace_replay.py eval --deadline 60 > runs/trace/eval_d60.txt
python scripts/trace_replay.py eval --deadline 60 --world random > runs/trace/eval_random_d60.txt
```

**Isaac Lab** (isaaclab env, GPU, about 2 minutes per 10,000-step run and 4 minutes per
20,000-step generated-world run, plus Isaac Sim start-up). One training run and one evaluation:

```bash
cd $ISAACLAB
./isaaclab.sh -p $MRS_PROJECT/isaac/train.py --name apt_d60_link_rssi_s0 --obs link_rssi --seed 0 \
    --set '{"layout": "apartment", "episode": {"deadline_ms": 60}}'
./isaaclab.sh -p $MRS_PROJECT/isaac/evaluate.py --out runs/isaac/eval_apt_d60 \
    --ppo r=runs/isaac/apt_d60_link_rssi_s0 --set '{"layout": "apartment", "episode": {"deadline_ms": 60}}'

# Isaac policies on the recorded walk (plain python in the isaaclab env, CPU, run from this repository)
cd $MRS_PROJECT
CUDA_VISIBLE_DEVICES= python isaac/flight_eval.py --deadline 60 --out runs/isaac/flight_d60_apt_check \
    --rules apt=runs/isaac/eval_apt_d60_v2 --ppo r=runs/isaac/apt_d60_link_rssi_s0
```

The later Isaac experiments were run as resumable queues. Each script lists every training,
evaluation and walk-test command of its experiments and skips steps whose results already exist,
so delete or move a result folder to run that step again:

| Queue script | Experiments |
|---|---|
| `scripts/resume_queue.sh` | Apartment and generated worlds, fine-tuning, teams of three, hard camera scenes, measured accuracies (25 Nov) |
| `scripts/queue_2026_11_30.sh` | Checks on the arena result, teams of three with measured accuracies, teams of five |
| `scripts/queue_mobile.sh` | Mobile ground station in the arena |
| `scripts/queue_stations.sh` | One, two and three fixed ground stations |
| `scripts/queue_mobile_apt.sh` | Mobile ground station in the apartment |

```bash
nohup scripts/queue_stations.sh > runs/isaac/queue_stations.out 2>&1 &
```

**Camera frames and classifiers** (mrs env). Rendered frames are not stored in the repository
(only their labels and settings in `runs/camera*/{train,val,test}/meta.json`), so render them first:

```bash
python perception/render.py --n 24000 --seed 0 --out runs/camera/train
python perception/render.py --n 4000  --seed 1 --out runs/camera/val
python perception/render.py --n 6000  --seed 2 --out runs/camera/test
python perception/train.py                                       # runs/camera/results.json
# hard scenes: --hard with --n 16000/3000/5000 and --seed 10/11/12 into runs/camera_hard/, then
CAMERA_SET=camera_hard python perception/train.py
```

## How exactly each run was trained

`scripts/show_command.py` prints the command that trains any saved run again, from what the run
folder recorded:

```bash
python scripts/show_command.py runs/isaac/apt_d60_link_rssi_s0
python scripts/show_command.py runs/drops_medium_s1 runs/trace/random_d60/ppo_link_rssi_s0
python scripts/show_command.py --all          # all 279 training runs
```

Isaac runs keep their exact arguments in `run.json`. For Stable-Baselines3 runs (Stage 1 and trace
replay) the script reads the seed and the number of steps from `model.zip`, because the saved
`config.yaml` holds only the default values of those two. Evaluation settings are in each
evaluation's `results.json` (`"set"`, and the tuned rule parameters under `"rules"`) and in the
first line of `results.md`; the evaluation commands themselves are in the queue scripts.

## What reproduces exactly and what does not

- **Evaluations of saved models reproduce exactly.** Stage 1 evaluation, the trace replay and the
  Isaac walk replay use fixed seeds. We checked the first two on a fresh clone and the walk replay
  by running it again (`paper/rerun_walk_hits.sh`); the rewards were identical.
- **Stage 1 training is deterministic** for the current code: training twice with the same command
  gives identical weights. The earliest Stage 1 runs (`drops_off`, `drops_strong`,
  `drops_medium_s1`, `drops_medium_s2`) were trained a few hours before the last change to
  `offload/env.py`, so retraining them now gives slightly different policies. For `drops_off` the
  retrained PPO scores 0.785 instead of 0.789 on the degrading link; the rules are unchanged.
- **Isaac Lab training** on the GPU: we did not test whether it repeats bit for bit. The early
  arena runs (`link_*`, `v2_*`, `zones_*`) were made with an earlier `isaac/train.py` that did not
  record gamma (and, for `link_*`, the entropy coefficient); `show_command.py` marks them and uses
  today's defaults. The 4,000-step `link_*` runs appear to be a first trial. The arena evaluations
  record policy labels, not folders; going by the file times, they used the 10,000-step `v2_*`,
  `zones_*` and `nodrop_*` runs.

## Where each result comes from

| Report section | Result files |
|---|---|
| Stage 1 | `runs/drops_off/`, `runs/drops_medium/`, `runs/drops_strong/`, `runs/generalization/` |
| Isaac arena and checks | `runs/isaac/eval_v2`, `eval_zones`, `eval_zones_nodrop`, `eval_zones_nodrop_enc`, `check_*` |
| ESP32 recordings | `runs/esp32/*.csv` (raw rows), loaded by `offload/traces.py` |
| Trace replay, generated worlds | `runs/trace/eval_d60.txt`, `eval_d100.txt`, `eval_random_d60.txt`, `eval_random_d100.txt` |
| Isaac apartment, generated worlds | `runs/isaac/eval_apt_d60_v2`, `flight_d60_apt`, `eval_synth_d60`, `flight_d60` |
| Teams sharing one edge server | `runs/isaac/eval_team*`, `flight_team*` |
| Measured camera accuracy | `runs/camera/results.json`, `runs/camera_hard/results.json` |
| Fixed stations | `runs/isaac/eval_st{1,2,3}_t{3,5}_d{60,100}` |
| Mobile station | `runs/isaac/eval_mob_*` (arena), `runs/isaac/eval_mapt_*` (apartment) |
| Paper: latency, hit rates, model sizes | `paper/paper_numbers.json`, `runs/isaac/paper_hits/` |

Only the final checkpoint of each run is stored, because that is the one the evaluators load.
Intermediate checkpoints, TensorBoard logs and training logs were left out to keep the repository
small; training writes them again.

## ESP32 link recorder

The data used in the paper is already in `runs/esp32/` (four recordings from 15 November 2026,
three files each). To record new data:

1. Install `arduino-cli` and the esp32 core (we used version 3.3.12):
   `arduino-cli core install esp32:esp32`
2. Start a 2.4 GHz WiFi hotspot on the laptop. Copy `esp32/link_recorder/secrets.h.example` to
   `secrets.h` and enter the hotspot name, password and the laptop's address on it.
3. Compile and flash (your user needs to be in the `dialout` group to use the serial port):
   ```bash
   arduino-cli compile --fqbn esp32:esp32:esp32 esp32/link_recorder
   arduino-cli upload  --fqbn esp32:esp32:esp32 -p /dev/ttyUSB0 esp32/link_recorder
   ```
4. Run the laptop side and walk around with the board:
   ```bash
   python3 esp32/link_server.py --name my_room --note "laptop on desk"
   ```
   It echoes pings, acknowledges the 12 KB transfers, writes `runs/esp32/<time>_<name>.csv`,
   `_laptop.csv` and `_meta.json`, and serves a page on port 8000 for tagging the current spot from
   a phone. You can also type a label and press Enter.

Spot positions are in `esp32/spots.json`. `offload/traces.py` names the four recordings and how
each one is trimmed.

## Known problems

- Isaac Sim's RTX renderer crashed on our GPU driver (595 series), so the camera frames come from
  our own ray caster in `perception/render.py` instead of Isaac's camera.
- Isaac Kit swallows standard output. Read results from the files the scripts write, not from the
  terminal.
- Activate the conda environment with `conda activate`; `conda run` hung with Isaac Lab.
- Rendering videos (`viz/make_videos.py`, `explainer_video/`) is optional and not needed for any
  result.

## Limitations

No result was tested on a flying drone. The recordings come from one apartment, one evening and one
laptop hotspot, carried at chest height by a person. The 100 ms deadline, the onboard latency and
the capture time are assumptions that were never measured on the Crazyflie. See the Limitations
sections of the paper and the report.
