"""Test Isaac-trained policies and Isaac-tuned rules on the recorded flight (3 real walking loops).

No simulator needed: the flight already gives ping, 12 KB transfer time, RSSI and
the estimated position at every 100 ms tick (offload/traces.py). This script
builds exactly the observation the Isaac env builds (isaac/features.py, same
tick order, same initial state) and replays the loops tick by tick.

Only the onboard latency and the correctness dice are random; every method sees
the same dice (paired). One sample = one (seed, loop) mean reward.

    conda activate isaaclab
    python isaac/flight_eval.py --deadline 60 \\
        --rules apt=runs/isaac/eval_apt_d60_v2 synth=runs/isaac/eval_synth_d60 \\
        --ppo apt_rssi_posenc_s0=runs/isaac/apt_d60_link_rssi_posenc_s0 ...
"""

import argparse
import copy
import json
import math
import os
import sys

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path[:0] = [HERE, PROJECT]

from features import FEATURES, LAT_CAP, STALE_STEPS, full_features, team_latency, team_oracle  # noqa: E402
from offload.traces import flight_loops, map_pools, spots  # noqa: E402


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_cfg(deadline, overrides=None):
    with open(os.path.join(PROJECT, "config", "default.yaml")) as f:
        cfg = yaml.safe_load(f)
    for name in ("config.yaml", "apartment.yaml"):
        with open(os.path.join(HERE, name)) as f:
            _merge(cfg, yaml.safe_load(f))
    _merge(cfg, copy.deepcopy(overrides or {}))
    cfg["episode"]["deadline_ms"] = deadline
    return cfg


class Flight:
    """Batched replay for S seeds. team=1: every sample replays the same loop.

    team=k: each sample is a team of k drones sharing one access point and edge
    server (features.team_latency); drone j replays loop (i + j) % 3 from a
    random start (cyclic), so teammates are at different places at once.
    """

    def __init__(self, loops, i, cfg, seed, n_seeds, team=1, spot_xy=None, bad=None):
        self.cfg = cfg
        self.d = cfg["episode"]["deadline_ms"]
        self.alpha = cfg["observation"]["ewma_alpha"]
        self.cap = cfg["edge"]["capture_encode_ms"]
        self.inf = cfg["edge"]["inference_ms"]
        self.overhead = self.cap + self.inf
        self.team = team
        g = torch.Generator().manual_seed(seed)
        f = lambda a: torch.tensor(np.asarray(a, dtype=np.float64), dtype=torch.float32)
        T = len(loops[i]["xfer"])
        N = n_seeds * team
        cols = {k: [] for k in ("ping", "xfer", "rssi", "pos", "vel")}
        for dnum in range(N):
            lp = loops[(i + dnum % team) % len(loops)] if team > 1 else loops[i]
            L = len(lp["xfer"])
            off = int(torch.randint(L, (1,), generator=g)) if team > 1 else 0
            idx = (np.arange(T) + off) % L
            pos = f(lp["pos"])
            vel = torch.zeros_like(pos)
            vel[:-1] = (pos[1:] - pos[:-1]) * 10.0                  # planned motion over the next tick, m/s
            cols["ping"].append(f(lp["ping"])[idx])
            cols["xfer"].append(f(lp["xfer"])[idx])
            cols["rssi"].append(f(lp["rssi"])[idx])
            cols["pos"].append(pos[idx])
            cols["vel"].append(vel[idx])
        self.ping, self.xfer, self.rssi = (torch.stack(cols[k], 1) for k in ("ping", "xfer", "rssi"))   # (T, N)
        self.pos, self.vel = torch.stack(cols["pos"], 1), torch.stack(cols["vel"], 1)                     # (T, N, 2)
        self.T, self.N, self.S = T, N, n_seeds
        on = cfg["onboard"]
        self.on_lat = torch.clamp(torch.randn(T, N, generator=g) * on["latency_std_ms"] + on["latency_mean_ms"], min=1.0)
        self.u = torch.rand(T, N, generator=g)
        self.offset = torch.tensor(cfg["radio"]["spot_offset"], dtype=torch.float32)
        self.arena = cfg["arena_m"]
        if spot_xy is not None:
            near = torch.cdist(self.pos.reshape(-1, 2), spot_xy).argmin(dim=1).view(T, N)
            self.ok = ~bad[near]                                      # map rule: not at a bad spot

    def norm(self, ms):
        return torch.clamp(torch.nan_to_num(ms / self.d, posinf=LAT_CAP), max=LAT_CAP)

    def latency(self, off, t):
        if self.team > 1:
            return team_latency(off, self.xfer[t], self.team, self.cap, self.inf)
        return self.overhead + self.xfer[t]

    def oracle(self, t):
        if self.team > 1:
            return team_oracle(self.xfer[t], self.team, self.cfg, self.d)
        return (self.overhead + self.xfer[t] <= self.d).long()

    def run(self, policy):
        """policy(obs_abs, obs_rel, t) -> (N,) actions.
        Returns per-sample mean reward (S,), offload rate, deadline-hit rate and hit rate among offloads."""
        N, cfg, r, k = self.N, self.cfg, self.cfg["reward"], self.team
        z = lambda: torch.zeros(N)
        ewma_ping = torch.full((N,), cfg["link"]["rtt_min_ms"] / self.d)   # Isaac reset: rtt_ms(q=1)
        ewma_loss, last_off, ewma_off, since, team_last = z(), z() + 0.5, z() + 0.5, z() + STALE_STEPS, z()
        total, n_off, n_hit, n_off_hit = z(), z(), z(), z()
        for t in range(self.T):
            p = self.norm(self.ping[t])
            ewma_ping = (1 - self.alpha) * ewma_ping + self.alpha * p
            ewma_loss = (1 - self.alpha) * ewma_loss + self.alpha * torch.isinf(self.ping[t]).float()
            slack = torch.clamp(1.0 - ewma_off, -1.0, 1.0)
            stale = torch.clamp(since / STALE_STEPS, max=1.0)
            link6 = [p, ewma_ping, ewma_loss, last_off, stale, slack]
            rel = self.pos[t]
            obs_abs = full_features(link6, (rel + self.offset) / self.arena, self.vel[t], self.rssi[t], team_last)
            obs_rel = full_features(link6, rel / self.arena, self.vel[t], self.rssi[t], team_last)
            a = policy(obs_abs, obs_rel, t).view(-1).long()
            off = a == 1
            off_lat = self.latency(off, t)
            lat = torch.where(off, off_lat, self.on_lat[t])
            acc = torch.where(off, cfg["edge"]["accuracy"], cfg["onboard"]["accuracy"])
            correct = self.u[t] < acc
            hit = lat <= self.d
            total += torch.where(hit, torch.where(correct, r["hit_correct"], r["hit_wrong"]), r["miss"])
            n_off += off.float()
            n_hit += hit.float()
            n_off_hit += (hit & off).float()
            ln = self.norm(off_lat)
            last_off = torch.where(off, ln, last_off)
            ewma_off = torch.where(off, (1 - self.alpha) * ewma_off + self.alpha * ln, ewma_off)
            ewma_loss = torch.where(off, (1 - self.alpha) * ewma_loss + self.alpha * torch.isinf(off_lat).float(),
                                    ewma_loss)
            since = torch.where(off, 0.0, since + 1)
            if k > 1:
                cnt = off.float().view(-1, k).sum(1, keepdim=True).expand(-1, k).reshape(-1)
                team_last = (cnt - off.float()) / (k - 1)
        return (total / self.T).view(self.S, k).mean(1), n_off / self.T, n_hit.sum() / (N * self.T), (n_off_hit.sum(), n_off.sum())


def bad_spots(cfg):
    """Spots where, by the map recordings, offloading loses on average (same as TraceRadio.bad)."""
    e, r, on = cfg["edge"], cfg["reward"], cfg["onboard"]
    d = cfg["episode"]["deadline_ms"]
    oh = e["capture_encode_ms"] + e["inference_ms"]
    v = lambda p, acc: p * (acc * r["hit_correct"] + (1 - acc) * r["hit_wrong"]) + (1 - p) * r["miss"]
    g = torch.Generator().manual_seed(0)
    on_lat = torch.clamp(torch.randn(20000, generator=g) * on["latency_std_ms"] + on["latency_mean_ms"], min=1.0)
    v_on = v(float((on_lat <= d).float().mean()), on["accuracy"])
    pools, xy = map_pools(), spots()
    names = list(pools)
    bad = [v(float(((oh + np.asarray(pools[s]["xfer"])) <= d).mean()), e["accuracy"]) <= v_on for s in names]
    return torch.tensor([xy[s] for s in names], dtype=torch.float32), torch.tensor(bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--team", type=int, default=1, help="drones sharing one access point and edge server")
    ap.add_argument("--ppo", nargs="*", default=[], help="name=run_dir")
    ap.add_argument("--rules", nargs="*", default=[], help="label=eval_dir (rules tuned by isaac/evaluate.py)")
    ap.add_argument("--out", default="runs/isaac/flight_d60")
    ap.add_argument("--set", default="{}", help="JSON overrides (e.g. measured accuracies)")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    cfg = load_cfg(args.deadline, json.loads(args.set))
    loops = flight_loops()
    spot_xy, bad = bad_spots(cfg)
    K = args.team
    flights = [Flight(loops, i, cfg, 7000 + i, args.seeds, K, spot_xy, bad) for i in range(len(loops))]

    probe = lambda pt, ot, pa: lambda oa, orl, t, fl: (oa[:, 0] < pt) & ((oa[:, 3] < ot) | (oa[:, 4] * STALE_STEPS >= pa))
    methods = {
        "always_onboard": lambda oa, orl, t, fl: torch.zeros(oa.shape[0]),
        "always_offload": lambda oa, orl, t, fl: torch.ones(oa.shape[0]),
    }
    for spec in args.rules:
        label, d = spec.split("=", 1)
        with open(os.path.join(PROJECT, d, "results.json")) as f:
            rules = json.load(f)["rules"]
        methods[f"probe_rule[{label}]"] = probe(*rules["probe"])
        if rules.get("rssi") is not None:
            thr = (rules["rssi"] + 60.0) / 30.0
            methods[f"rssi_rule[{label}] (> {rules['rssi']:.0f} dBm)"] = (
                lambda thr: lambda oa, orl, t, fl: oa[:, 26] > thr)(thr)
        mp = probe(*rules["map_probe"])
        methods[f"map_rule[{label}]"] = (lambda mp: lambda oa, orl, t, fl: mp(oa, orl, t, fl) & fl.ok[t])(mp)
        if K > 1 and rules.get("rssi_team"):
            thr, cap = rules["rssi_team"]
            methods[f"rssi_team_rule[{label}] (> {thr:.0f} dBm, mates <= {cap})"] = (
                lambda thr, cap: lambda oa, orl, t, fl: (oa[:, 26] > thr) & (oa[:, 27] <= cap))((thr + 60) / 30, cap)
        if K > 1 and rules.get("round_robin") is not None:
            thr = (rules["round_robin"] + 60.0) / 30.0
            methods[f"round_robin[{label}] (> {rules['round_robin']:.0f} dBm)"] = (
                lambda thr: lambda oa, orl, t, fl: (oa[:, 26] > thr) & ((torch.arange(oa.shape[0]) % K) == t % K))(thr)

    from models import load_policy
    for spec in args.ppo:
        name, run = spec.split("=", 1)
        rd = os.path.join(PROJECT, run)
        with open(os.path.join(rd, "run.json")) as f:
            rel = bool(json.load(f)["params"].get("pos_relative", False))
        pol = load_policy(rd, "cpu")
        methods[f"ppo_{name}"] = (lambda pol, rel: lambda oa, orl, t, fl: pol(orl if rel else oa, None))(pol, rel)
    methods["hindsight_oracle"] = lambda oa, orl, t, fl: fl.oracle(t)

    results = {}
    for name, m in methods.items():
        per, offs, hits, oh, on = [], [], [], 0.0, 0.0
        for fl in flights:
            rwd, off, hit, (off_hit, n_off) = fl.run(lambda oa, orl, t, fl=fl, m=m: m(oa, orl, t, fl))
            per.append(rwd)
            offs.append(off.mean())
            hits.append(float(hit))
            oh, on = oh + float(off_hit), on + float(n_off)
        results[name] = {"per": torch.cat(per).numpy(), "offload": float(np.mean(offs)),
                         "hit": float(np.mean(hits)), "offload_hit": oh / on if on else float("nan")}
        print(f"{name:55s} {results[name]['per'].mean():.4f}", flush=True)

    rule_names = [n for n in results if not n.startswith("ppo_") and n != "hindsight_oracle"]
    best = max(rule_names, key=lambda n: results[n]["per"].mean())
    ref = results[best]["per"]
    unit = f"{args.seeds} seeds x {len(loops)} loops" + (f", teams of {K} sharing one edge server" if K > 1 else "")
    lines = [f"=== recorded flight, deadline {args.deadline} ms: {unit}, mean reward per tick ===",
             f"reference = best rule: {best}",
             f"{'method':60s} reward  offload   vs reference (95% CI)"]
    table = {}
    for n, v in results.items():
        diff = v["per"] - ref
        ci = 1.96 * diff.std(ddof=1) / math.sqrt(len(diff))
        table[n] = {"reward": float(v["per"].mean()), "offload_rate": v["offload"],
                    "deadline_hit_rate": v["hit"], "offload_hit_rate": v["offload_hit"],
                    "diff_vs_ref": float(diff.mean()), "ci95": float(ci)}
        lines.append(f"{n:60s} {v['per'].mean():.4f}  {100 * v['offload']:5.1f}%   {diff.mean():+.4f} ± {ci:.4f}")
    out = os.path.join(PROJECT, args.out)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "results.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump({"reference": best, "results": table}, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
