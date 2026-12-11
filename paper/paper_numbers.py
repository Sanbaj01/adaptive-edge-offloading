"""Every number in paper.tex that is not already in report/numbers.json, read from the result files.

    conda activate mrs
    python paper/paper_numbers.py          # writes paper/paper_numbers.json and prints it

Needs the walk replays with hit rates (paper/rerun_walk_hits.sh, runs/isaac/paper_hits/).
"""

import csv
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from offload.traces import flight_loops, map_pools  # noqa: E402

ISAAC = ROOT / "runs" / "isaac"
out = {}
r4 = lambda x: None if x is None else round(float(x), 4)

# ---- budget and latency constants actually used (config files)
cfg = yaml.safe_load(open(ROOT / "config" / "default.yaml"))
out["config"] = {"deadline_ms": cfg["episode"]["deadline_ms"] if "episode" in cfg else None,
                 "onboard": cfg["onboard"], "edge": cfg["edge"], "reward": cfg.get("reward")}

# ---- Stage 1: deadline-hit rate against the plan's target (> 90 % under a degrading link)
s1 = {}
for run in ("drops_off", "drops_medium", "drops_strong"):
    rows = list(csv.DictReader(open(ROOT / "runs" / run / "scenarios.csv")))
    s1[run] = {f"{r['scenario']}/{r['method']}": {k: r4(r[k]) for k in
               ("deadline_hit_rate", "on_time_success", "offload_rate", "mean_reward")} for r in rows}
out["stage1"] = s1

# ---- ESP32 walk: offload latency = capture/encode + recorded 12 KB transfer + edge inference
over = cfg["edge"]["capture_encode_ms"] + cfg["edge"]["inference_ms"]
xfer = np.concatenate([l["xfer"] for l in flight_loops()])
lat = over + xfer
walk = {"ticks": int(len(lat)), "overhead_ms": over,
        "offload_latency_median_ms": r4(np.median(lat)), "p90_ms": r4(np.percentile(lat, 90)),
        "p99_ms": r4(np.percentile(lat, 99)), "max_ms": r4(lat.max())}
for d in (100, 60):
    walk[f"share_within_{d}ms"] = r4((lat <= d).mean())
out["walk_latency"] = walk
pools = map_pools()
out["map_offload_latency_median_ms"] = {k: r4(over + np.median(v["xfer"])) for k, v in pools.items()}

# ---- perception models: size, compute, latency (runs/camera*/results.json)
per = {}
for s in ("camera", "camera_hard"):
    r = json.load(open(ROOT / "runs" / s / "results.json"))
    per[s] = {"jpeg_bytes_mean": r4(r["jpeg_bytes_mean"]), "jpeg_bytes_p95": r4(r["jpeg_bytes_p95"]),
              "jpeg_quality": r["jpeg_quality"], "majority": r4(r["majority_baseline"])}
    for m in ("onboard_tiny", "onboard_budget", "edge"):
        v = r[m]
        per[s][m] = {"acc": r4(v["test_acc"]), "params": v["params"], "macs": v["macs"], "input": v["input"],
                     "weights_kib_fp32": r4(v["params"] * 4 / 1024), "weights_kib_int8": r4(v["params"] / 1024),
                     "gap8_ms_estimate": r4(v.get("latency_ms_estimate_gap8")),
                     "gpu_ms_measured": r4(v.get("latency_ms_measured_gpu")),
                     "laptop_cpu_ms": r4(v.get("latency_ms_laptop_cpu"))}
out["perception"] = per

# ---- the offload policy itself: size and compute of the deployed actor (last checkpoint)
pol = {}
for name in ("apt_d60_link_rssi_s0", "team5_d100_link_rssi_team_s0"):
    d = ISAAC / name
    ck = max(glob.glob(str(d / "**" / "checkpoints" / "agent_*.pt"), recursive=True),
             key=lambda p: int(os.path.basename(p)[6:-3]))
    st = torch.load(ck, map_location="cpu")["policy"]
    ws = [v for k, v in st.items() if k.startswith("net.") and k.endswith("weight")]
    n = sum(v.numel() for k, v in st.items() if k.startswith("net."))
    pol[name] = {"checkpoint": os.path.relpath(ck, ROOT), "layers": [list(w.shape) for w in ws], "params": n,
                 "macs": sum(w.numel() for w in ws), "weights_kib_fp32": r4(n * 4 / 1024)}
out["policy"] = pol

# ---- simulation hit rates (Isaac evaluate.py)
sim = {}
for ev in ("eval_apt_d60_v2", "eval_team3_d100", "eval_team5_d100", "eval_team3_d60", "eval_team5_d60"):
    r = json.load(open(ISAAC / ev / "results.json"))
    sim[ev] = {"best_rule": r["best_rule"],
               "results": {k: {"hit": r4(v.get("deadline_hit_rate")), "reward": r4(v["mean_reward"]),
                               "offload": r4(v["offload_rate"])}
                           for k, v in r["results"].items() if not k.endswith("_sampled")}}
out["sim"] = sim

# ---- recorded walk with hit rates; rewards checked against the original walk results
walk_hits = {}
for f in sorted(glob.glob(str(ISAAC / "paper_hits" / "*" / "results.json"))):
    name = Path(f).parent.name
    new = json.load(open(f))
    old = json.load(open(ISAAC / name / "results.json"))
    worst = max(abs(v["reward"] - old["results"][k]["reward"]) for k, v in new["results"].items())
    assert worst < 1e-9, (name, worst)
    walk_hits[name] = {"reference": new["reference"], "max_reward_diff_vs_original": worst,
                       "results": {k: {"reward": r4(v["reward"]), "diff": r4(v["diff_vs_ref"]), "ci95": r4(v["ci95"]),
                                       "offload": r4(v["offload_rate"]), "hit": r4(v["deadline_hit_rate"]),
                                       "offload_hit": r4(v["offload_hit_rate"])}
                                   for k, v in new["results"].items()}}
out["walk"] = walk_hits

json.dump(out, open(Path(__file__).parent / "paper_numbers.json", "w"), indent=1)
print(json.dumps(out, indent=1))
