"""Train the PPO offload policy in the Isaac Lab env with SKRL.

    cd $ISAACLAB
    ./isaaclab.sh -p $MRS_PROJECT/isaac/train.py --obs link_pos --seed 0
    ./isaaclab.sh -p $MRS_PROJECT/isaac/train.py --obs link --seed 0

Writes runs/isaac/<obs>_s<seed>/ (checkpoints, TensorBoard logs, run.json).
"""

import argparse
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--obs", choices=["link", "link_pos", "link_posenc", "link_rssi", "link_rssi_posenc", "link_rssi_team", "link_rssi_posenc_team"], default="link_pos")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--timesteps", type=int, default=10000, help="env steps per drone")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--name", default=None)
parser.add_argument("--entropy", type=float, default=0.05)
parser.add_argument("--gamma", type=float, default=0.95)
parser.add_argument("--set", default="{}", help="JSON overrides for the config")
parser.add_argument("--init", default=None, help="run dir to start from (fine-tuning): loads its latest checkpoint")
args, _ = parser.parse_known_args()

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import torch
from skrl.agents.torch.ppo import PPO
from skrl.memories.torch import RandomMemory
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed

from isaaclab_rl.skrl import SkrlVecEnvWrapper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from offload_env import PROJECT, OffloadEnv, OffloadEnvCfg, load_config
from models import PolicyNet, ValueNet


def main():
    set_seed(args.seed)
    params = load_config(json.loads(args.set))
    params["obs_mode"] = args.obs

    cfg = OffloadEnvCfg()
    cfg.params = params
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.episode_length_s = params["episode"]["steps"] / 10
    if params.get("mobile"):   # mobile ground station (mobile_env.py)
        from mobile_env import MobileOffloadEnv as EnvCls
    elif params.get("stations"):   # several stations in the apartment (stations_env.py)
        from stations_env import StationsEnv as EnvCls
    else:
        EnvCls = OffloadEnv
    env = SkrlVecEnvWrapper(EnvCls(cfg), ml_framework="torch")
    device = env.device

    run_dir = os.path.join(PROJECT, "runs", "isaac", args.name or f"{args.obs}_s{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "run.json"), "w") as f:
        json.dump({"args": vars(args), "obs_mode": args.obs, "n_obs": env.observation_space.shape[0], "params": params}, f, indent=1)

    models = {
        "policy": PolicyNet(env.observation_space, env.action_space, device),
        "value": ValueNet(env.observation_space, env.action_space, device),
    }
    rollouts = 64
    ppo_cfg = {
        "rollouts": rollouts,
        "learning_epochs": 5,
        "mini_batches": 8,
        "discount_factor": args.gamma,   # Stage 1 used 0.95
        "gae_lambda": 0.95,
        "learning_rate": 3e-4,
        "state_preprocessor": RunningStandardScaler,
        "state_preprocessor_kwargs": {"size": env.observation_space, "device": device},
        "value_preprocessor": RunningStandardScaler,
        "value_preprocessor_kwargs": {"size": 1, "device": device},
        "ratio_clip": 0.2,
        "value_clip": 0.2,
        "entropy_loss_scale": args.entropy,   # Stage 1 used 0.01; it collapsed to onboard-only here
        "value_loss_scale": 0.5,
        "grad_norm_clip": 1.0,
        "experiment": {
            "directory": run_dir,
            "experiment_name": "skrl",
            "write_interval": rollouts * 5,
            "checkpoint_interval": rollouts * 10,
        },
    }
    memory = RandomMemory(memory_size=rollouts, num_envs=env.num_envs, device=device)
    agent = PPO(models=models, memory=memory, cfg=ppo_cfg, observation_space=env.observation_space,
                action_space=env.action_space, device=device)

    if args.init:
        import glob
        ckpts = glob.glob(os.path.join(PROJECT, args.init, "**", "checkpoints", "agent_*.pt"), recursive=True)
        ckpt = max(ckpts, key=lambda p: int(os.path.basename(p)[6:-3]))
        agent.load(ckpt)
        print(f"initialised from {ckpt}", flush=True)

    trainer = SequentialTrainer(cfg={"timesteps": args.timesteps, "headless": True}, env=env, agents=agent)
    trainer.train()
    open(os.path.join(run_dir, "DONE"), "w").write("finished\n")   # resume_queue.sh skips finished runs
    print(f"done: {run_dir}")
    env.close()


if __name__ == "__main__":
    main()
    app.close()
