"""Real WiFi traces recorded with the ESP32 link recorder (esp32/, runs/esp32/).

Every 100 ms tick of a recording has a ping RTT, a 12 KB transfer time and the
RSSI, measured at the same moment. So a recording tells us what offloading
would have cost at every tick, whatever a policy decides: replaying it needs
no link model.

Two kinds of data:
    map pools     per-spot sequences recorded while standing still (training)
    flight loops  3 walking loops through the spots with estimated positions (test)
"""

import csv
import json
import math
from pathlib import Path

import numpy as np

from offload import ROOT

DATA = ROOT / "runs" / "esp32"
ESP32_MAC = "d4:e9:f4:bd:0f:4c"

MAP_RUN = "20261115_163451_my_room"     # room + living room, 12 spots
PATIO_RUN = "20261115_171341_map_patio"
FLIGHT_RUN = "20261115_173032_flight1"

TRIM_START_S = 15       # the user typed each label, then walked to the spot
STOP_S = 5              # flight: pause at each spot after tapping it

# Spot segments that need a different window than [label + 15 s, next label).
# (start offset, end offset) in seconds; end is relative to the next label, or
# to the first label when positive.
SPECIAL = {
    (MAP_RUN, "outside_main_door"): (TRIM_START_S, -16),   # walk back to the laptop at the end
    (PATIO_RUN, "Outside_patio"): (TRIM_START_S, 142),     # walk back after 142 s
}


def spots():
    """Spot name -> (x, y) in metres, desk (laptop) at the origin."""
    with open(ROOT / "esp32" / "spots.json") as f:
        return {k: tuple(v) for k, v in json.load(f)["spots"].items()}


def _load(run):
    with open(DATA / f"{run}_meta.json") as f:
        meta = json.load(f)
    with open(DATA / f"{run}.csv") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: float(r["est_time"]))
    t = np.array([float(r["est_time"]) for r in rows])
    ping = np.array([float(r["ping_ms"]) for r in rows])
    xfer = np.array([float(r["xfer_ms"]) for r in rows])
    rssi = np.array([float(r["rssi"]) for r in rows])
    # -1 marks a lost ping / failed transfer
    ping[ping < 0] = np.inf
    xfer[xfer < 0] = np.inf
    return meta, t, ping, xfer, rssi


def map_pools():
    """Spot name -> dict(ping, xfer, rssi) arrays recorded at that spot (contiguous, trimmed)."""
    pools = {}
    for run in (MAP_RUN, PATIO_RUN):
        meta, t, ping, xfer, rssi = _load(run)
        labels = meta["labels"]
        ends = [l["time"] for l in labels[1:]] + [meta["end"]]
        for lab, end in zip(labels, ends):
            name = lab["label"]
            if name in pools:          # Outside_patio was tapped twice; keep the first segment
                continue
            a, b = SPECIAL.get((run, name), (TRIM_START_S, 0))
            t0 = lab["time"] + a
            t1 = lab["time"] + b if b > 0 else end + b
            m = (t >= t0) & (t < t1)
            pools[name] = {"ping": ping[m], "xfer": xfer[m], "rssi": rssi[m]}
    return pools


def flight_loops():
    """The 3 flight loops, each a dict of per-tick arrays: ping, xfer, rssi, pos (n, 2), spot."""
    meta, t, ping, xfer, rssi = _load(FLIGHT_RUN)
    xy = spots()
    labels = meta["labels"]
    starts = [i for i, l in enumerate(labels) if l["label"] == "desk"]
    loops = []
    for a, b in zip(starts, starts[1:]):
        legs = labels[a:b + 1]
        m = (t >= legs[0]["time"]) & (t < legs[-1]["time"])
        tt = t[m]
        pos = np.zeros((len(tt), 2))
        spot = np.empty(len(tt), dtype=object)
        for cur, nxt in zip(legs, legs[1:]):
            k = (tt >= cur["time"]) & (tt < nxt["time"])
            p0, p1 = np.array(xy[cur["label"]]), np.array(xy[nxt["label"]])
            # Stand at the spot for STOP_S, then walk straight to the next one.
            walk = max(nxt["time"] - cur["time"] - STOP_S, 1e-6)
            frac = np.clip((tt[k] - cur["time"] - STOP_S) / walk, 0.0, 1.0)
            pos[k] = p0 + frac[:, None] * (p1 - p0)
            spot[k] = cur["label"]
        loops.append({"ping": ping[m], "xfer": xfer[m], "rssi": rssi[m], "pos": pos, "spot": spot})
    return loops


def nearest_spot(pos, xy=None):
    xy = xy or spots()
    return min(xy, key=lambda s: math.dist(pos, xy[s]))
