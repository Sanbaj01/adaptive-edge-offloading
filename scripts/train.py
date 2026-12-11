"""Train the PPO offload policy.

    python scripts/train.py [--config config/default.yaml] [--timesteps N] [--seed S]
                            [--set congestion.p_start=0.02 ...] [--out runs/name]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecFrameStack

from offload import ROOT, load_config
from offload.env import OffloadEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, dotted.key=value")
    ap.add_argument("--out", default=str(ROOT / "runs" / "ppo"))
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    tc = cfg["train"]
    seed = args.seed if args.seed is not None else tc["seed"]
    timesteps = args.timesteps or tc["total_timesteps"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    env = make_vec_env(lambda: OffloadEnv(cfg, scenario="train_mix"), n_envs=tc["n_envs"], seed=seed)
    n_stack = cfg["observation"].get("frame_stack", 1)
    if n_stack > 1:
        env = VecFrameStack(env, n_stack=n_stack)
    # A small MLP trains faster on CPU than on the GPU.
    model = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=1,
                tensorboard_log=str(out / "tb"), **tc["ppo"])
    model.learn(total_timesteps=timesteps, progress_bar=True)
    model.save(out / "model")
    # Keep the resolved config (with overrides) next to the model so results stay traceable.
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"saved {out / 'model.zip'}")


if __name__ == "__main__":
    main()
