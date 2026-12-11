"""Train and evaluate offload policies on the real ESP32 WiFi traces.

Training (PPO, rule tuning) only sees the mapping recordings; evaluation
replays the 3 recorded flight loops, which nothing was trained on.

    python scripts/trace_replay.py train --obs link_posenc --deadline 60 --seed 0
    python scripts/trace_replay.py eval  --deadline 60

    --world random: train and tune in generated worlds (offload/synth_link.py)
    instead of on the recorded spots; still tested on the real flight loops.

Results go to runs/trace/.
"""

import argparse
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from offload import ROOT, load_config
from offload.baselines import ProbeRule, ThresholdRule, always_offload, always_onboard
from offload.env import OFFLOAD, ONBOARD
from offload.trace_env import TraceEnv
from offload.traces import flight_loops, map_pools

OUT = ROOT / "runs" / "trace"
OBS_MODES = ("link", "link_rssi", "link_posenc", "link_rssi_posenc")
WORLD_ARENA = {"map": 12.0, "random": 25.0}   # position scale used in observations
TUNE_SEED, TUNE_EPISODES = 50_000, 150
EVAL_SEEDS = 20


def config(deadline):
    return load_config(None, [f"episode.deadline_ms={deadline}"])


def run_dir(obs, deadline, seed, world="map"):
    sub = f"d{deadline}" if world == "map" else f"random_d{deadline}"
    return OUT / sub / f"ppo_{obs}_s{seed}"


# ------------------------------------------------------------------ policies
class RssiRule:
    """Offload if the current RSSI is above a tuned threshold."""

    def __init__(self, thr):
        self.thr = thr

    def bind(self, env):
        self.env = env

    def __call__(self, obs):
        return OFFLOAD if self.env.ep["rssi"][self.env.t] > self.thr else ONBOARD


class MapRule:
    """Knows the measured map: offloads only where, at the nearest mapped spot,
    offloading has the higher expected reward. Reads the (possibly noisy)
    position the drone believes it is at; optionally ANDed with a probe rule."""

    def __init__(self, cfg, probe=None):
        d, e, r = cfg["episode"]["deadline_ms"], cfg["edge"], cfg["reward"]
        on = cfg["onboard"]
        overhead = e["capture_encode_ms"] + e["inference_ms"]
        rng = np.random.default_rng(0)
        p_on = np.mean(np.maximum(rng.normal(on["latency_mean_ms"], on["latency_std_ms"], 20000), 1) <= d)
        v_on = p_on * (on["accuracy"] * r["hit_correct"] + (1 - on["accuracy"]) * r["hit_wrong"]) + (1 - p_on) * r["miss"]
        self.good = {}
        for s, pool in map_pools().items():
            p = np.mean(overhead + pool["xfer"] <= d)
            v_off = p * (e["accuracy"] * r["hit_correct"] + (1 - e["accuracy"]) * r["hit_wrong"]) + (1 - p) * r["miss"]
            self.good[s] = v_off > v_on
        self.probe = probe

    def bind(self, env):
        self.env = env

    def __call__(self, obs):
        env = self.env
        p = env.ep["pos"][env.t] + env.noise[env.t]
        s = env.names[int(np.argmin(np.linalg.norm(env.spot_xy - p, axis=1)))]
        if not self.good[s]:
            return ONBOARD
        return self.probe(obs) if self.probe else OFFLOAD


class HindsightOracle:
    """Upper bound: knows this tick's actual transfer time. Offloads iff it meets the deadline."""

    def bind(self, env):
        self.env = env

    def __call__(self, obs):
        return OFFLOAD if self.env.offload_latency() <= self.env.deadline else ONBOARD


class PPOPolicy:
    def __init__(self, path):
        from stable_baselines3 import PPO
        self.model = PPO.load(path / "model", device="cpu")

    def __call__(self, obs):
        return int(self.model.predict(obs, deterministic=True)[0])


# ------------------------------------------------------------------ rollouts
def rollout(env, policy, episodes, seed):
    """Per-episode (mean reward, offload rate, ticks)."""
    if hasattr(policy, "bind"):
        policy.bind(env)
    out = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        rewards, offl = [], []
        done = False
        while not done:
            obs, r, _, done, info = env.step(policy(obs))
            rewards.append(r)
            offl.append(info["offload"])
        out.append((float(np.mean(rewards)), float(np.mean(offl)), len(rewards)))
    return out


def _tune_score(args):
    deadline, obs_mode, policy, world = args
    env = TraceEnv(config(deadline), obs_mode=obs_mode, world=world, arena_m=WORLD_ARENA[world])
    return np.mean([r for r, _, _ in rollout(env, policy, TUNE_EPISODES, TUNE_SEED)])


def tune(deadline, candidates, pool, obs_mode="link", world="map"):
    scores = pool.map(_tune_score, [(deadline, obs_mode, c, world) for c in candidates])
    return candidates[int(np.argmax(scores))], max(scores)


def evaluate_random(cfg, policy, obs_mode="link", episodes=300):
    """Held-out generated worlds (seeds never used in training or tuning). Per-episode mean reward."""
    env = TraceEnv(cfg, obs_mode=obs_mode, world="random", arena_m=WORLD_ARENA["random"])
    res = rollout(env, policy, episodes, 7_000_000)
    return np.array([r for r, _, _ in res]), float(np.mean([o for _, o, _ in res]))


def evaluate_flight(cfg, policy, obs_mode="link", pos_noise_m=0.0, arena_m=WORLD_ARENA["map"]):
    """Replay all 3 flight loops EVAL_SEEDS times. Returns per-seed tick-weighted mean reward."""
    loops = flight_loops()
    per_seed, offload = [], []
    for s in range(EVAL_SEEDS):
        env = TraceEnv(cfg, obs_mode=obs_mode, loops=loops, pos_noise_m=pos_noise_m, arena_m=arena_m)
        res = rollout(env, policy, len(loops), 1000 + 10 * s)
        ticks = np.array([n for _, _, n in res])
        per_seed.append(float(np.average([r for r, _, _ in res], weights=ticks)))
        offload.append(float(np.average([o for _, o, _ in res], weights=ticks)))
    return np.array(per_seed), float(np.mean(offload))


# ------------------------------------------------------------------ commands
def cmd_train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    import yaml
    cfg = config(args.deadline)
    out = run_dir(args.obs, args.deadline, args.seed, args.world)
    out.mkdir(parents=True, exist_ok=True)
    tc = cfg["train"]
    env = make_vec_env(lambda: TraceEnv(cfg, obs_mode=args.obs, world=args.world, arena_m=WORLD_ARENA[args.world]),
                       n_envs=tc["n_envs"], seed=args.seed)
    model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0, **tc["ppo"])
    model.learn(total_timesteps=args.timesteps)
    model.save(out / "model")
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "trace": {"obs_mode": args.obs, "seed": args.seed, "world": args.world}}, f,
                       sort_keys=False)
    print(f"saved {out}", flush=True)


def cmd_eval(args):
    cfg = config(args.deadline)
    d, world = args.deadline, args.world
    arena = WORLD_ARENA[world]
    with Pool(8) as pool:
        thr, _ = tune(d, [ThresholdRule(f, t) for f in (0, 1) for t in np.arange(0.02, 1.01, 0.02)], pool, world=world)
        probe, _ = tune(d, [ProbeRule(p, o, k) for p, o, k in itertools.product(
            [0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3], [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            [1, 2, 3, 5, 8, 12, 20, 50])], pool, world=world)
        rssi, _ = tune(d, [RssiRule(t) for t in range(-95, -54)], pool, world=world)
        if world == "map":
            map_probe, _ = tune(d, [MapRule(cfg, ProbeRule(p, o, k)) for p, o, k in itertools.product(
                [0.1, 0.2, 0.3], [0.6, 0.7, 0.8, 0.9, 1.0], [1, 3, 8, 20])], pool)
    rules = {
        "always onboard": always_onboard,
        "always offload": always_offload,
        f"ping threshold (<{thr.threshold * d:.1f} ms, feat {thr.feature})": thr,
        f"probe rule ({probe.ping_thr * d:.0f}/{probe.offload_thr * d:.0f} ms, retest {probe.probe_after})": probe,
        f"rssi rule (> {rssi.thr} dBm)": rssi,
        # the map rule needs a survey of the real apartment, whatever the training world
        "map rule (surveyed apartment)": MapRule(cfg),
    }
    if world == "map":
        rules[f"map + probe ({map_probe.probe.ping_thr * d:.0f}/{map_probe.probe.offload_thr * d:.0f} ms, "
              f"retest {map_probe.probe.probe_after})"] = map_probe
    rules["hindsight oracle"] = HindsightOracle()
    ppo = []
    for obs in OBS_MODES:
        for rd in sorted(run_dir(obs, d, 0, world).parent.glob(f"ppo_{obs}_s*")):
            ppo.append((f"PPO {obs} {rd.name[-2:]}", obs, rd))

    results, random_results = {}, {}
    for name, pol in rules.items():
        results[name] = evaluate_flight(cfg, pol, arena_m=arena)
        if world == "random" and "map" not in name:
            random_results[name] = evaluate_random(cfg, pol)
    for name, obs, rd in ppo:
        results[name] = evaluate_flight(cfg, PPOPolicy(rd), obs, arena_m=arena)
        if world == "random":
            random_results[name] = evaluate_random(cfg, PPOPolicy(rd), obs)
    for sigma in (1.0, 2.0):
        results[f"map rule, pos noise {sigma:.0f} m"] = evaluate_flight(cfg, MapRule(cfg), pos_noise_m=sigma)
        for name, obs, rd in ppo:
            if "posenc" in obs:
                results[f"{name}, pos noise {sigma:.0f} m"] = evaluate_flight(cfg, PPOPolicy(rd), obs, sigma, arena)

    out = OUT / (f"d{d}" if world == "map" else f"random_d{d}")
    out.mkdir(parents=True, exist_ok=True)
    report = {"deadline_ms": d, "world": world}
    for title, res, unit in ((f"flight replay ({EVAL_SEEDS} seeds x 3 loops)", results, "flight"),
                             ("held-out generated worlds (300 episodes)", random_results, "random")):
        if not res:
            continue
        ref_name = max((n for n in res if not n.startswith(("PPO", "hindsight")) and "noise" not in n),
                       key=lambda n: res[n][0].mean())
        ref = res[ref_name][0]
        print(f"\n=== deadline {d} ms, trained on {world} worlds: {title}, mean reward per tick ===")
        print(f"reference = best non-learning rule: {ref_name}")
        print(f"{'method':62s} {'reward':>7s} {'offload':>8s}   vs reference (95% CI)")
        table = {}
        for name, (r, off) in res.items():
            diff = r - ref
            half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff)) if diff.std() > 0 else 0.0
            print(f"{name:62s} {r.mean():7.4f} {off:8.1%}   {diff.mean():+.4f} ± {half:.4f}")
            table[name] = {"reward": r.mean(), "offload_rate": off, "diff_vs_ref": diff.mean(), "ci95": half}
        report[unit] = {"reference": ref_name, "results": table}
    with open(out / "eval.json", "w") as f:
        json.dump(report, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--obs", choices=OBS_MODES, default="link")
    t.add_argument("--deadline", type=int, default=100)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--timesteps", type=int, default=300_000)
    t.add_argument("--world", choices=("map", "random"), default="map")
    e = sub.add_parser("eval")
    e.add_argument("--deadline", type=int, default=100)
    e.add_argument("--world", choices=("map", "random"), default="map")
    args = ap.parse_args()
    {"train": cmd_train, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
