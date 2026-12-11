"""Train a PPO that drives the mobile ground station (2026-11-30), with the drones' offload
decisions coming from a FROZEN drone policy (a train.py run) or a tuned rule.

Reward per team = the team's mean offload reward (shared by every member). The station
action is a continuous velocity command in [-1, 1]^2 (times speed_mps); each team member
outputs one, and the station follows their mean (all members see the same observation).

    cd $ISAACLAB
    ./isaaclab.sh -p $MRS_PROJECT/isaac/train_station.py --name station_s0 --seed 0 \\
        --drone runs/isaac/mobile_follow_link_rssi_team_s0 \\
        --set '{"team_size": 5, "mobile": {"mode": "external"}, "congestion": {"p_start": 0.0}, "episode": {"steps": 600}}'
"""

import argparse
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=1020)
parser.add_argument("--timesteps", type=int, default=10000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--name", required=True)
parser.add_argument("--drone", required=True, help="frozen drone offload policy: run dir")
parser.add_argument("--entropy", type=float, default=0.0)
parser.add_argument("--gamma", type=float, default=0.98)
parser.add_argument("--set", default="{}")
args, _ = parser.parse_known_args()

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import torch
import torch.nn as nn
from skrl.agents.torch.ppo import PPO
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed

from isaaclab_rl.skrl import SkrlVecEnvWrapper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import FEATURES, OBS_DIM
from mobile_env import MobileOffloadEnv, station_obs, station_obs_dim
from stations_env import StationsEnv
from models import load_policy
from offload_env import PROJECT, OffloadEnvCfg, load_config


def make_station_env(base):
  class StationEnv(base):
    """Agent = the team's station. Drones act with a frozen offload policy."""

    def __init__(self, cfg, drone_run, **kw):
        super().__init__(cfg, **kw)
        self.drone_pol = load_policy(os.path.join(PROJECT, drone_run), self.device)
        self.full_obs = None

    def _pre_physics_step(self, actions):
        k, T = self.team, self.num_envs // self.team
        self.st_cmd = torch.clamp(actions, -1.0, 1.0).view(T, k, 2).mean(1)
        with torch.no_grad():
            a = self.drone_pol(self.full_obs, self)
        super()._pre_physics_step(a.view(-1, 1))
        self._reward = self._reward.view(T, k).mean(1).repeat_interleave(k)

    def _get_observations(self):
        self.full_obs = super()._get_observations()["policy"]   # obs_mode "station" = full 28 features
        return {"policy": station_obs(self)}

  return StationEnv


class Policy(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True, min_log_std=-5, max_log_std=1)
        self.net = nn.Sequential(nn.Linear(observation_space.shape[0], 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(),
                                 nn.Linear(64, 2))
        self.log_std_parameter = nn.Parameter(torch.full((2,), -0.5))

    def compute(self, inputs, role=""):
        return self.net(inputs["observations"]), {"log_std": self.log_std_parameter}


class Value(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        DeterministicMixin.__init__(self, clip_actions=False)
        self.net = nn.Sequential(nn.Linear(observation_space.shape[0], 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(),
                                 nn.Linear(64, 1))

    def compute(self, inputs, role=""):
        return self.net(inputs["observations"]), {}


def main():
    set_seed(args.seed)
    params = load_config(json.loads(args.set))
    k = int(params.get("team_size", 1))
    if params.get("stations"):          # apartment, ESP32-like stations; station 0 moves (stations_env.py)
        params["stations"]["mobile"] = "external"
        Base = StationsEnv
    else:                               # arena (mobile_env.py)
        params.setdefault("mobile", {})["mode"] = "external"
        Base = MobileOffloadEnv
    FEATURES["station"] = list(range(28))          # the env computes all drone features; we return station_obs
    OBS_DIM["station"] = station_obs_dim(k)
    params["obs_mode"] = "station"
    cfg = OffloadEnvCfg()
    cfg.params = params
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.action_space = 2
    cfg.episode_length_s = params["episode"]["steps"] / 10
    env = SkrlVecEnvWrapper(make_station_env(Base)(cfg, args.drone), ml_framework="torch")
    device = env.device

    run_dir = os.path.join(PROJECT, "runs", "isaac", args.name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "run.json"), "w") as f:
        json.dump({"args": vars(args), "kind": "station", "n_obs": env.observation_space.shape[0], "params": params},
                  f, indent=1)

    models = {"policy": Policy(env.observation_space, env.action_space, device),
              "value": Value(env.observation_space, env.action_space, device)}
    rollouts = 64
    ppo_cfg = {
        "rollouts": rollouts, "learning_epochs": 5, "mini_batches": 8,
        "discount_factor": args.gamma, "gae_lambda": 0.95, "learning_rate": 3e-4,
        "state_preprocessor": RunningStandardScaler,
        "state_preprocessor_kwargs": {"size": env.observation_space, "device": device},
        "value_preprocessor": RunningStandardScaler,
        "value_preprocessor_kwargs": {"size": 1, "device": device},
        "ratio_clip": 0.2, "value_clip": 0.2, "entropy_loss_scale": args.entropy,
        "value_loss_scale": 0.5, "grad_norm_clip": 1.0,
        "experiment": {"directory": run_dir, "experiment_name": "skrl",
                       "write_interval": rollouts * 5, "checkpoint_interval": rollouts * 10},
    }
    memory = RandomMemory(memory_size=rollouts, num_envs=env.num_envs, device=device)
    agent = PPO(models=models, memory=memory, cfg=ppo_cfg, observation_space=env.observation_space,
                action_space=env.action_space, device=device)
    SequentialTrainer(cfg={"timesteps": args.timesteps, "headless": True}, env=env, agents=agent).train()
    open(os.path.join(run_dir, "DONE"), "w").write("finished\n")
    print(f"done: {run_dir}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
