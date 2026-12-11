"""Diagnostic: is there a learnable signal, separately from whether PPO finds it?

Collects ticks with random actions, fits an MLP that predicts the immediate
reward of each action from the observation, and saves it. evaluate.py runs it
as a greedy policy (argmax predicted reward). It ignores the value of probing,
so it is a lower bound on what the observation supports.

    ./isaaclab.sh -p $MRS_PROJECT/isaac/bandit.py --obs link_pos
"""

import argparse
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--obs", choices=["link", "link_pos", "link_posenc"], default="link_pos")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--ticks", type=int, default=1000)
parser.add_argument("--p_offload", type=float, default=0.3)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--set", default="{}")
args, _ = parser.parse_known_args()

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from offload_env import PROJECT, OffloadEnv, OffloadEnvCfg, load_config
from models import mlp


def main():
    torch.manual_seed(args.seed)
    params = load_config(json.loads(args.set))
    params["obs_mode"] = args.obs
    cfg = OffloadEnvCfg()
    cfg.params = params
    cfg.scene.num_envs = args.num_envs
    env = OffloadEnv(cfg)
    dev = env.device

    X, A, R = [], [], []
    with torch.no_grad():
        obs = env.reset()[0]["policy"]
        for _ in range(args.ticks):
            a = (torch.rand(env.num_envs, device=dev) < args.p_offload).long()
            nxt, rew, _, _, _ = env.step(a.view(-1, 1))
            X.append(obs.clone()); A.append(a); R.append(rew.clone())
            obs = nxt["policy"]
    X, A, R = torch.cat(X), torch.cat(A), torch.cat(R)
    mean, std = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mean) / std
    print(f"samples {len(X):,}")

    net = mlp(X.shape[1], 2).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    n_val = len(X) // 10
    perm = torch.randperm(len(X), device=dev)
    val, tr = perm[:n_val], perm[n_val:]
    for epoch in range(15):
        for idx in tr[torch.randperm(len(tr), device=dev)].split(4096):
            pred = net(Xn[idx]).gather(1, A[idx, None]).squeeze(1)
            loss = ((pred - R[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            v = ((net(Xn[val]).gather(1, A[val, None]).squeeze(1) - R[val]) ** 2).mean()
        print(f"epoch {epoch} val mse {v.item():.4f}")

    out = os.path.join(PROJECT, "runs", "isaac", f"bandit_{args.obs}")
    os.makedirs(out, exist_ok=True)
    torch.save({"net": net.state_dict(), "mean": mean, "std": std}, os.path.join(out, "bandit.pt"))
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump({"args": vars(args), "n_obs": X.shape[1], "kind": "bandit"}, f, indent=1)
    print(f"done: {out}")
    env.close()


if __name__ == "__main__":
    main()
    app.close()
