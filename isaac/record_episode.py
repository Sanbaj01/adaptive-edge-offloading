"""Record per-tick logs of a few drones for presentation videos (viz/make_videos.py).

Runs the Isaac env (physics only, no camera) with several methods on the SAME
flights and dice, and saves positions, link, decisions and outcomes.

    cd $ISAACLAB
    ./isaaclab.sh -p $MRS_PROJECT/isaac/record_episode.py --layout apartment --deadline 60 \\
        --rules runs/isaac/eval_apt_d60_v2 --ppo ppo=runs/isaac/apt_d60_link_rssi_s0 --out runs/videos/data/apartment.npz
"""

import argparse
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--layout", default="apartment")
parser.add_argument("--deadline", type=int, default=60)
parser.add_argument("--num_envs", type=int, default=6)
parser.add_argument("--ticks", type=int, default=400)
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--team", type=int, default=1)
parser.add_argument("--rules", default=None, help="eval dir with tuned rules (results.json)")
parser.add_argument("--ppo", nargs="*", default=[], help="name=run_dir")
parser.add_argument("--extra", default="{}", help="extra JSON overrides")
parser.add_argument("--out", required=True)
args, _ = parser.parse_known_args()

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from offload_env import PROJECT, OffloadEnv, OffloadEnvCfg, load_config
from models import load_policy


def main():
    over = {"layout": args.layout, "episode": {"deadline_ms": args.deadline}}
    if args.team > 1:
        over["team_size"] = args.team
    over.update(json.loads(args.extra))
    params = load_config(over)
    params["obs_mode"] = "full"
    cfg = OffloadEnvCfg()
    cfg.params = params
    cfg.scene.num_envs = args.num_envs
    cfg.episode_length_s = params["episode"]["steps"] / 10
    if params.get("mobile"):   # mobile ground station (mobile_env.py)
        from mobile_env import MobileOffloadEnv
        env = MobileOffloadEnv(cfg)
    elif params.get("stations"):
        from stations_env import StationsEnv
        env = StationsEnv(cfg)
    else:
        env = OffloadEnv(cfg)

    methods = {"always_offload": lambda o, e: torch.ones(o.shape[0], dtype=torch.long, device=o.device),
               "always_onboard": lambda o, e: torch.zeros(o.shape[0], dtype=torch.long, device=o.device)}
    if args.rules:
        with open(os.path.join(PROJECT, args.rules, "results.json")) as f:
            rules = json.load(f)["rules"]
        if rules.get("rssi") is not None:
            thr = (rules["rssi"] + 60) / 30
            methods[f"RSSI rule (> {rules['rssi']:.0f} dBm)"] = lambda o, e, thr=thr: (o[:, 26] > thr).long()
        if rules.get("rssi_team"):
            t, c = rules["rssi_team"]
            methods[f"RSSI+team rule"] = lambda o, e, t=(t + 60) / 30, c=c: ((o[:, 26] > t) & (o[:, 27] <= c)).long()
    for spec in args.ppo:
        name, run = spec.split("=", 1)
        methods[name] = load_policy(os.path.join(PROJECT, run), env.device)
    methods["oracle (hindsight)"] = lambda o, e: e.oracle_action()

    out = {"names": list(methods), "deadline": args.deadline, "layout": args.layout, "team": args.team,
           "arena": params["arena_m"]}
    for mi, (name, pol) in enumerate(methods.items()):
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        obs, _ = env.reset()
        obs = obs["policy"]
        rec = {k: [] for k in ("xy", "xfer", "rssi", "off", "hit", "rew", "zone", "lat", "station")}
        with torch.no_grad():
            for t in range(args.ticks):
                xy = env.local_xy().clone()
                a = pol(obs, env).view(-1).long()
                xfer = env.xfer_now.clone()
                lat = env.team_latency(a == 1) if env.team > 1 else env.overhead + xfer
                obs, rew, _, _, _ = env.step(a.view(-1, 1))
                obs = obs["policy"]
                rec["xy"].append(xy.cpu().numpy())
                rec["xfer"].append(xfer.cpu().numpy())
                rec["rssi"].append(env.rssi_now.cpu().numpy())      # rssi for the next tick; fine for display
                rec["off"].append(a.cpu().numpy())
                rec["hit"].append(env.tick["hit"].cpu().numpy())
                rec["rew"].append(rew.view(-1).cpu().numpy())
                rec["zone"].append(env.tick["in_zone"].cpu().numpy())
                rec["lat"].append(lat.cpu().numpy())
                st = env.st_xy if hasattr(env, "st_xy") else torch.zeros(1, 2)
                rec["station"].append(st.cpu().numpy())
                if hasattr(env.radio, "assoc"):
                    rec.setdefault("assoc", []).append(env.radio.assoc.cpu().numpy())
        for k, v in rec.items():
            out[f"m{mi}_{k}"] = np.stack(v)
        print(f"{name}: mean reward {np.mean(rec['rew']):.3f}", flush=True)

    # map for drawing
    radio = env.radio
    if params.get("mobile"):   # arena with a mobile station
        out["walls"] = np.array(params["radio"]["walls"])
        out["zones"] = np.array(params["radio"]["interference_zones"])
        out["waypoints"] = np.array(params["patrol"]["waypoints"])
        out["base"] = np.array(params["radio"]["base_xy"])
        out["station_mode"] = env.mode
    elif args.layout == "apartment":
        if params.get("stations"):
            out["stations"] = np.array(params["stations"]["xy"])
        out["walls"] = np.array(params["radio"]["walls"])
        out["spot_xy"] = radio.spot_xy.cpu().numpy()
        out["spot_bad"] = radio.bad.cpu().numpy()
        out["spot_names"] = np.array(radio.names)
        out["base"] = np.array(params["radio"]["base_xy"])
    else:   # generated worlds: per-drone map of typical transfer time on a grid
        G = 60
        size = radio.size.cpu().numpy()
        heat = np.zeros((args.num_envs, G, G))
        for i in range(G):
            for j in range(G):
                xy = torch.stack([radio.size * (j + 0.5) / G, radio.size * (i + 0.5) / G], 1)
                lm, hidden, burst, fail = radio.fields(xy)
                heat[:, i, j] = (lm + hidden).cpu().numpy()
        out["heat_logms"] = heat
        out["size"] = size
        out["base"] = radio.base.cpu().numpy()
        out["walls"] = radio.walls.cpu().numpy()
        out["wall_ok"] = radio.wall_ok.cpu().numpy()
        out["area_xy"] = radio.area_xy.cpu().numpy()
        out["area_r"] = radio.area_r.cpu().numpy()
        out["area_kind"] = radio.area_kind.cpu().numpy()
        out["waypoints"] = env.waypoints.cpu().numpy()
    path = os.path.join(PROJECT, args.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **out)
    print(f"wrote {path}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
