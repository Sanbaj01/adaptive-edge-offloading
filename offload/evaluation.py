"""Shared evaluation helpers: rollouts, metrics, rule tuning, paired statistics."""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from offload.baselines import ProbeRule, ThresholdRule
from offload.env import OffloadEnv

TUNE_SEED = 50_000  # disjoint from eval seeds, so rules are tuned on flights they are not tested on
TUNE_EPISODES = 150


class PPOPolicy:
    """Wraps a trained PPO model as obs -> action, rebuilding the frame stack it was trained with.

    Matches SB3's VecFrameStack: zeros at episode start, newest observation last.
    """

    def __init__(self, run_dir):
        import yaml
        from stable_baselines3 import PPO
        with open(Path(run_dir) / "config.yaml") as f:
            cfg = yaml.safe_load(f)
        self.model = PPO.load(Path(run_dir) / "model", device="cpu")
        self.n_stack = cfg["observation"].get("frame_stack", 1)
        self.stack = None

    def reset(self):
        self.stack = None

    def __call__(self, obs):
        if self.n_stack > 1:
            if self.stack is None:
                self.stack = np.zeros(self.n_stack * len(obs), dtype=np.float32)
            self.stack = np.roll(self.stack, -len(obs))
            self.stack[-len(obs):] = obs
            obs = self.stack
        return int(self.model.predict(obs, deterministic=True)[0])


def run_episodes(cfg, policy, n, seed, **options):
    env = OffloadEnv(cfg)
    if hasattr(policy, "bind"):
        policy.bind(env)
    rows = []
    for i in range(n):
        obs, _ = env.reset(seed=seed + i, options=options)
        if hasattr(policy, "reset"):
            policy.reset()
        done = False
        while not done:
            obs, reward, _, done, info = env.step(policy(obs))
            rows.append({**info, "reward": reward, "episode": i})
    return pd.DataFrame(rows)


def metrics(df):
    hit = df["hit"]
    cong = df["congested"]
    return {
        "deadline_hit_rate": hit.mean(),
        # Notes' definition: correct among the steps that met the deadline.
        "success_among_hits": df.loc[hit, "correct"].mean() if hit.any() else np.nan,
        # Stricter: on time AND correct, over all steps.
        "on_time_success": (hit & df["correct"]).mean(),
        "offload_rate": df["offload"].mean(),
        "mean_reward": df["reward"].mean(),
        # Reward on the ticks with a hidden bandwidth drop, where the ping alone misleads.
        "reward_congested": df.loc[cong, "reward"].mean() if cong.any() else np.nan,
    }


def _score(args):
    cfg, policy = args
    return run_episodes(cfg, policy, TUNE_EPISODES, TUNE_SEED, scenario="train_mix")["reward"].mean()


def tune(cfg, candidates, pool):
    """Return the candidate rule with the best mean reward on the training mix."""
    scores = pool.map(_score, [(cfg, c) for c in candidates])
    return candidates[int(np.argmax(scores))]


def tune_threshold(cfg, pool, verbose=True):
    cands = [ThresholdRule(f, t) for f in (0, 1) for t in np.arange(0.05, 1.01, 0.025)]
    best = tune(cfg, cands, pool)
    name = ["latest ping", "smoothed ping"][best.feature]
    if verbose:
        print(f"threshold rule: offload if {name} < {best.threshold * cfg['episode']['deadline_ms']:.1f} ms")
    return best


def tune_probe_rule(cfg, pool, verbose=True):
    cands = [ProbeRule(p, o, k) for p, o, k in itertools.product(
        [0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3], [0.7, 0.8, 0.9, 1.0, 1.2], [1, 2, 3, 5, 8, 12, 20, 50])]
    best = tune(cfg, cands, pool)
    d = cfg["episode"]["deadline_ms"]
    if verbose:
        print(f"probe rule: offload if ping < {best.ping_thr * d:.1f} ms and last offload < "
              f"{best.offload_thr * d:.0f} ms; re-test after {best.probe_after} ticks")
    return best


def paired_diff(a, b):
    """Mean and 95% CI of per-episode reward difference a - b (same seeds, so paired)."""
    ea = a.groupby("episode")["reward"].mean()
    eb = b.groupby("episode")["reward"].mean()
    d = ea - eb
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), half
