"""Compare baselines, tuned rules, the oracle and trained PPO policies in the Isaac Lab env.

    cd $ISAACLAB
    ./isaaclab.sh -p $MRS_PROJECT/isaac/evaluate.py
    ./isaaclab.sh -p $MRS_PROJECT/isaac/evaluate.py --ppo link=runs/isaac/link_s0 link_pos=runs/isaac/link_pos_s0

Every method replays exactly the same flights, link noise, drops and latency
dice (same seed, and the env draws the same random numbers whatever the
action), so differences between methods are paired. One sample = one drone's
mean reward over all its ticks.
"""

import argparse
import itertools
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--episodes", type=int, default=3, help="episodes per drone")
parser.add_argument("--seed", type=int, default=1000)
parser.add_argument("--tune_episodes", type=int, default=None, help="episodes per drone for rule tuning (default --episodes)")
parser.add_argument("--ppo", nargs="*", default=[], help="name=run_dir pairs")
parser.add_argument("--out", default=None, help="write results here (default: runs/isaac/eval)")
parser.add_argument("--set", default="{}", help="JSON overrides for the config")
args, _ = parser.parse_known_args()

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from offload_env import OFFLOAD, ONBOARD, PROJECT, STALE_STEPS, OffloadEnv, OffloadEnvCfg, load_config
from models import load_policy

TUNE_SEED = 50_000


# --------------------------------------------------------------- rules
# Each rule takes the full observation (N, 10) and per-env parameter tensors.
def always_onboard(obs, env):
    return torch.full((obs.shape[0],), ONBOARD, device=obs.device)


def always_offload(obs, env):
    return torch.full((obs.shape[0],), OFFLOAD, device=obs.device)


def oracle(obs, env):
    return env.oracle_action()


def threshold_rule(feature, thr):
    def act(obs, env):
        f = torch.where(torch.as_tensor(feature, device=obs.device) == 0, obs[:, 0], obs[:, 1])
        return (f < thr).long()
    return act


def probe_rule(ping_thr, off_thr, probe_after):
    def act(obs, env):
        ping_ok = obs[:, 0] < ping_thr
        recent_ok = obs[:, 3] < off_thr
        due = obs[:, 4] * STALE_STEPS >= probe_after
        return (ping_ok & (recent_ok | due)).long()
    return act


def map_probe_rule(ping_thr, off_thr, probe_after):
    """Probe rule that also knows the interference-zone map: never offload inside a zone."""
    base = probe_rule(ping_thr, off_thr, probe_after)

    def act(obs, env):
        return base(obs, env) * (~env.radio.in_zone(env.local_xy())).long()
    return act


def full_map_rule(obs, env):
    """Knows the whole static link map (distance, walls and zones; not the per-tick noise or hidden
    drops) and offloads wherever that map says offloading pays on average. No parameters to tune.
    Only for the arena layout (RadioMap); added 2026-11-30 as a check on the round-4 PPO win."""
    xy = env.local_xy()
    q = env.radio.quality(xy, noisy=False)
    i = torch.bucketize(q, env.q_grid).clamp(max=env.q_grid.numel() - 1)
    return env.offload_better[2 * env.radio.in_zone(xy).long(), i].long()


def rssi_rule(thr):
    """Offload if RSSI (feature 26, scaled (dBm + 60) / 30) is above a threshold."""
    def act(obs, env):
        return (obs[:, 26] > thr).long()
    return act


def rssi_team_rule(thr, cap):
    """RSSI rule that backs off when many teammates offloaded last tick (feature 27)."""
    def act(obs, env):
        return ((obs[:, 26] > thr) & (obs[:, 27] <= cap)).long()
    return act


def round_robin_rule(thr):
    """TDMA-style: each drone may offload only on its own tick (tick % team == slot), if RSSI is good."""
    def act(obs, env):
        slot = torch.arange(env.num_envs, device=obs.device) % env.team
        turn = (env.episode_length_buf % env.team) == slot
        return ((obs[:, 26] > thr) & turn).long()
    return act


# --------------------------------------------------------------- rollouts
def rollout(env, policy, ticks, seed):
    """Run `ticks` steps from a fresh reset. Returns per-env tensors of summed metrics."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    obs, _ = env.reset()
    obs = obs["policy"]
    keys = ("reward", "hit", "correct", "offload", "congested", "reward_congested", "occluded", "reward_occluded",
            "in_zone", "reward_zone")
    acc = {k: torch.zeros(env.num_envs, device=env.device) for k in keys}
    with torch.no_grad():
        for _ in range(ticks):
            occluded = (env.radio.walls_crossed(env.local_xy()) > 0).float()
            a = policy(obs, env)
            obs, rew, _, _, _ = env.step(a.view(-1, 1))
            obs = obs["policy"]
            t = env.tick
            acc["reward"] += rew
            acc["hit"] += t["hit"]
            acc["correct"] += t["correct"]
            acc["offload"] += t["offload"]
            acc["congested"] += t["congested"]
            acc["reward_congested"] += rew * t["congested"]
            acc["occluded"] += occluded
            acc["reward_occluded"] += rew * occluded
            acc["in_zone"] += t["in_zone"]
            acc["reward_zone"] += rew * t["in_zone"]
    return {k: v.cpu().numpy() for k, v in acc.items()}


def summarize(acc, ticks):
    return {
        "deadline_hit_rate": acc["hit"].sum() / (ticks * len(acc["hit"])),
        "on_time_success": acc["correct"].sum() / (ticks * len(acc["hit"])),
        "offload_rate": acc["offload"].sum() / (ticks * len(acc["hit"])),
        "mean_reward": acc["reward"].sum() / (ticks * len(acc["hit"])),
        "reward_occluded": acc["reward_occluded"].sum() / max(acc["occluded"].sum(), 1),
        "reward_congested": acc["reward_congested"].sum() / max(acc["congested"].sum(), 1),
        "reward_in_zone": acc["reward_zone"].sum() / max(acc["in_zone"].sum(), 1),
        "time_in_zone": acc["in_zone"].sum() / (ticks * len(acc["hit"])),
    }


def tune(env, family, grid, ticks):
    """Evaluate every parameter combo in parallel, splitting the drones evenly, on the tuning seed."""
    n = env.num_envs
    combos = list(itertools.product(*grid))
    k = getattr(env, "team", 1)
    per_rule = (n // len(combos)) // k * k      # whole teams share one parameter combo
    assert per_rule >= k, f"need at least {len(combos)} envs for tuning, have {n}"
    idx = torch.arange(n, device=env.device) // per_rule
    idx = idx.clamp(max=len(combos) - 1)
    cols = [torch.tensor([c[j] for c in combos], device=env.device, dtype=torch.float32)[idx]
            for j in range(len(grid))]
    acc = rollout(env, family(*cols), ticks, TUNE_SEED)
    used = len(combos) * per_rule
    per_combo = acc["reward"][:used].reshape(len(combos), per_rule).mean(axis=1)
    return combos[int(np.argmax(per_combo))]


def main():
    params = load_config(json.loads(args.set))
    params["obs_mode"] = "full"   # each policy picks its own features (offload_env.FEATURES)
    ticks_per_ep = int(params["episode"]["steps"])

    cfg = OffloadEnvCfg()
    cfg.params = params
    cfg.scene.num_envs = args.num_envs
    cfg.episode_length_s = params["episode"]["steps"] / 10
    if params.get("mobile"):   # mobile ground station (mobile_env.py)
        from mobile_env import MobileOffloadEnv as EnvCls
    elif params.get("stations"):   # several stations in the apartment (stations_env.py)
        from stations_env import StationsEnv as EnvCls
    else:
        EnvCls = OffloadEnv
    env = EnvCls(cfg)
    ticks = ticks_per_ep * args.episodes
    d = params["episode"]["deadline_ms"]

    tticks = ticks_per_ep * (args.tune_episodes or args.episodes)
    thr = tune(env, threshold_rule, [[0, 1], list(np.arange(0.05, 1.01, 0.025))], tticks)
    print(f"threshold rule: offload if {['latest', 'smoothed'][thr[0]]} ping < {thr[1] * d:.1f} ms")
    probe_grid = [[0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3], [0.7, 0.8, 0.9, 1.0, 1.2], [1, 2, 3, 5, 8, 12, 20, 50]]
    pr = tune(env, probe_rule, probe_grid, tticks)
    print(f"probe rule: ping < {pr[0] * d:.1f} ms, last offload < {pr[1] * d:.0f} ms, re-test after {pr[2]} ticks")
    mp = tune(env, map_probe_rule, probe_grid, tticks)
    rs = None
    if env.trace:
        # 1 dBm steps, -90..-45 dBm (recordings); the mobile station synthesises RSSI up to -30 dBm
        rhi = 1.01 if params.get("mobile") else 0.51
        rs = tune(env, rssi_rule, [list(np.arange(-1.0, rhi, 1 / 30))], tticks)
        print(f"rssi rule: offload if rssi > {rs[0] * 30 - 60:.0f} dBm")

    methods = {
        "always_onboard": always_onboard,
        "always_offload": always_offload,
        "threshold": threshold_rule(*thr),
        "probe_rule": probe_rule(*pr),
        "map_rule": map_probe_rule(*mp),
    }
    if rs is not None:
        methods["rssi_rule"] = rssi_rule(*rs)
    if not env.trace:
        methods["full_map_rule"] = full_map_rule
    tr = rr = None
    if env.team > 1:
        tr = tune(env, rssi_team_rule, [list(np.arange(-1.0, rhi if env.trace else 0.51, 2 / 30)), [0.0, 0.5, 1.0]], tticks)
        rr = tune(env, round_robin_rule, [list(np.arange(-1.0, rhi if env.trace else 0.51, 1 / 30))], tticks)
        methods["rssi_team_rule"] = rssi_team_rule(*tr)
        methods["round_robin_rule"] = round_robin_rule(*rr)
        print(f"rssi team rule: > {tr[0] * 30 - 60:.0f} dBm, teammates <= {tr[1]}; round robin > {rr[0] * 30 - 60:.0f} dBm")
    for spec in args.ppo:
        name, run = spec.split("=", 1)
        methods[f"ppo_{name}"] = load_policy(os.path.join(PROJECT, run), env.device)
        methods[f"ppo_{name}_sampled"] = load_policy(os.path.join(PROJECT, run), env.device, sample=True)
    methods["oracle"] = oracle

    rows, per_env = {}, {}
    for name, pol in methods.items():
        acc = rollout(env, pol, ticks, args.seed)
        per_env[name] = acc["reward"] / ticks
        rows[name] = summarize(acc, ticks)
        print(f"{name:16s} reward {rows[name]['mean_reward']:.3f}")

    # paired 95% CIs against the probe rule and against the best non-learning rule
    rules = [m for m in methods if m not in ("oracle",) and not m.startswith("ppo_")]
    best = max(rules, key=lambda m: rows[m]["mean_reward"])
    best_nomap = max([m for m in rules if m not in ("map_rule", "full_map_rule")], key=lambda m: rows[m]["mean_reward"])
    for tag, refname in (("probe", "probe_rule"), ("best", best), ("best_nomap", best_nomap)):
        ref = per_env[refname]
        for name, r in per_env.items():
            diff = r - ref
            rows[name][f"minus_{tag}"] = diff.mean()
            rows[name][f"ci95_{tag}"] = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))

    cols = list(next(iter(rows.values())))
    table = "| method | " + " | ".join(cols) + " |\n|:--|" + "--:|" * len(cols) + "\n"
    table += "".join(f"| {m} | " + " | ".join(f"{v[c]:.3f}" for c in cols) + " |\n" for m, v in rows.items())

    out = os.path.join(PROJECT, args.out or "runs/isaac/eval")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "results.md"), "w") as f:
        f.write(f"{args.num_envs} drones x {args.episodes} episodes, seed {args.seed}; best rule = {best}\n\n{table}")
    np.savez(os.path.join(out, "per_env.npz"), **per_env)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump({"best_rule": best, "best_rule_nomap": best_nomap, "set": json.loads(args.set), "rules": {"threshold": list(map(float, thr)), "probe": list(map(float, pr)),
                             "map_probe": list(map(float, mp)),
                             "rssi": None if rs is None else float(rs[0] * 30 - 60),
                             "rssi_team": None if tr is None else [float(tr[0] * 30 - 60), float(tr[1])],
                             "round_robin": None if rr is None else float(rr[0] * 30 - 60)},
                   "results": {m: {c: float(x) for c, x in v.items()} for m, v in rows.items()}}, f, indent=1)
    print("\n" + table)
    print(f"\nwrote {out}/results.md")

    env.close()


if __name__ == "__main__":
    main()
    app.close()
