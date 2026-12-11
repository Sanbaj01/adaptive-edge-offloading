"""Print the command that trains a saved run again, read from what the run folder recorded.

    python scripts/show_command.py runs/isaac/apt_d60_link_rssi_s0
    python scripts/show_command.py runs/drops_medium_s1 runs/trace/random_d60/ppo_link_rssi_s0
    python scripts/show_command.py --all            # every training run in runs/

Isaac runs keep their exact command-line arguments in run.json. Stable-Baselines3 runs (Stage 1
and trace replay) keep the resolved config in config.yaml, but the seed and the number of training
steps are read from model.zip, because config.yaml only holds the default values for those two.
Evaluations are not covered: their commands are in the queue scripts (scripts/queue_*.sh,
scripts/resume_queue.sh) and their settings in results.json ("set") and results.md (first line).
"""

import argparse
import json
import shlex
import sys
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
ISAAC = "cd $ISAACLAB && ./isaaclab.sh -p $MRS_PROJECT/isaac/"


def q(v):
    return shlex.quote(str(v))


def isaac_command(d, a):
    name = d.name
    if "ticks" in a:   # reward-model diagnostic
        cmd = (f"{ISAAC}bandit.py --obs {a['obs']} --num_envs {a['num_envs']} --ticks {a['ticks']} "
               f"--p_offload {a['p_offload']} --seed {a['seed']} --set {q(a['set'])}")
        return cmd + f"\n    # writes runs/isaac/bandit_{a['obs']}; the saved copy was renamed to runs/isaac/{name}"
    if "drone" in a:   # PPO for the mobile ground station
        return (f"{ISAAC}train_station.py --name {name} --num_envs {a['num_envs']} --timesteps {a['timesteps']} "
                f"--seed {a['seed']} --drone {a['drone']} --entropy {a['entropy']} --gamma {a['gamma']} "
                f"--set {q(a['set'])}")
    cmd = (f"{ISAAC}train.py --name {name} --obs {a['obs']} --num_envs {a['num_envs']} "
           f"--timesteps {a['timesteps']} --seed {a['seed']}")
    missing = [k for k in ("entropy", "gamma") if k not in a]
    for k in ("entropy", "gamma"):
        if k in a:
            cmd += f" --{k} {a[k]}"
    cmd += f" --set {q(a['set'])}"
    if a.get("init"):
        cmd += f" --init {a['init']}"
    if missing:
        cmd += (f"\n    # trained with an earlier train.py that did not record {'/'.join(missing)}; "
                "this uses today's default")
    return cmd


def sb3_command(d):
    rel = d.relative_to(ROOT)
    cfg = yaml.safe_load(open(d / "config.yaml"))
    data = json.loads(zipfile.ZipFile(d / "model.zip").read("data"))
    seed, steps = data["seed"], data["_total_timesteps"]
    if "trace" in cfg:   # scripts/trace_replay.py run; it always writes back into the same folder
        t = cfg["trace"]
        world = " --world random" if t.get("world") == "random" else ""
        return (f"python scripts/trace_replay.py train --obs {t['obs_mode']} --deadline {cfg['episode']['deadline_ms']} "
                f"--seed {seed} --timesteps {steps}{world}\n    # overwrites {rel}; copy it first to compare")
    return (f"python scripts/train.py --config {rel}/config.yaml --seed {seed} --timesteps {steps} "
            f"--out {rel}_rerun")


def command(d):
    d = Path(d).resolve()
    if (d / "run.json").exists():
        return isaac_command(d, json.load(open(d / "run.json"))["args"])
    if (d / "config.yaml").exists() and (d / "model.zip").exists():
        return sb3_command(d)
    raise SystemExit(f"{d}: no run.json or config.yaml + model.zip (evaluation folders are not training runs)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    runs = args.runs
    if args.all:
        found = {p.parent for p in ROOT.glob("runs/**/run.json")} | {p.parent for p in ROOT.glob("runs/**/model.zip")}
        runs = sorted(str(p) for p in found)
    if not runs:
        ap.print_help()
        sys.exit(1)
    for r in runs:
        print(f"# {Path(r).resolve().relative_to(ROOT)}\n{command(r)}\n")


if __name__ == "__main__":
    main()
