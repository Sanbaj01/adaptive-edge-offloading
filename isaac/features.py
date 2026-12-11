"""Observation layout shared by the Isaac env, the evaluator, the policy loader and flight_eval.py.

Full feature vector (obs_mode "full", 27 values):
    0-5   link: ping_rtt, ewma_ping, ewma_loss, last_offload, staleness, slack (all / deadline)
    6-9   x / arena, y / arena, vx / 2 m/s, vy / 2 m/s
    10-25 sin/cos of x and y at POS_FREQS cycles per arena (Fourier features)
    26    RSSI, (dBm + 60) / 30 (0 without traces)
    27    share of teammates that offloaded last tick (multi-drone; 0 for a single drone)
Position is absolute in the env, or relative to the base station when the
config sets pos_relative: true (generated worlds; then it means the same thing
in every world, and in the recorded flight the desk is the origin).
"""

import math

import torch

POS_FREQS = (1, 2, 4, 8)
LAT_CAP = 2.0
STALE_STEPS = 50

FEATURES = {
    "link": list(range(6)),
    "link_pos": list(range(10)),
    "link_posenc": list(range(26)),
    "link_rssi": list(range(6)) + [26],
    "link_rssi_posenc": list(range(27)),
    "link_rssi_team": list(range(6)) + [26, 27],
    "link_rssi_posenc_team": list(range(28)),
    "full": list(range(28)),
}
OBS_DIM = {k: len(v) for k, v in FEATURES.items()}


def full_features(link6, xy, v, rssi, team=None):
    """link6: list of 6 (N,) tensors; xy: (N, 2) already / arena; v: (N, 2) m/s; rssi: (N,) dBm or None."""
    f = list(link6) + [xy[:, 0], xy[:, 1], v[:, 0] / 2.0, v[:, 1] / 2.0]
    for fr in POS_FREQS:
        a = 2 * math.pi * fr * xy
        f += [torch.sin(a[:, 0]), torch.cos(a[:, 0]), torch.sin(a[:, 1]), torch.cos(a[:, 1])]
    f.append((rssi + 60.0) / 30.0 if rssi is not None else torch.zeros_like(link6[0]))
    f.append(team if team is not None else torch.zeros_like(link6[0]))
    return torch.stack(f, dim=1)


def team_latency(off, xfer, k, capture_ms, inference_ms):
    """Offload latency per drone when teams of k consecutive drones share one access point and edge server.

    Airtime: simultaneous transfers share the channel fairly (processor sharing), so
    drone i's transfer ends after sum_j min(x_j, x_i) over the team's offloaders.
    Edge: one inference at a time, in order of arrival: wait = rank * inference_ms.
    """
    x = xfer.reshape(-1, k)
    o = off.reshape(-1, k).bool()
    xi, xj = x[:, :, None], x[:, None, :]
    share = torch.where(o[:, None, :], torch.minimum(xi, xj), torch.zeros_like(xi * xj))
    eff = torch.nan_to_num(share, nan=0.0).sum(2)
    eff = torch.where(torch.isinf(x), torch.full_like(eff, float("inf")), eff)
    idx = torch.arange(k, device=x.device)
    before = (o[:, None, :] & ((eff[:, None, :] < eff[:, :, None]) |
                               ((eff[:, None, :] == eff[:, :, None]) & (idx[None, None, :] < idx[None, :, None])))).sum(2)
    return (capture_ms + eff + inference_ms * (1 + before.float())).reshape(-1)


def team_oracle(xfer, k, p, deadline):
    """Hindsight oracle for teams: tries every subset of offloaders per team, picks the best expected reward."""
    n = xfer.shape[0]
    r, e = p["reward"], p["edge"]
    v_off = e["accuracy"] * r["hit_correct"] + (1 - e["accuracy"]) * r["hit_wrong"]
    acc_on = p["onboard"]["accuracy"]
    v_on = acc_on * r["hit_correct"] + (1 - acc_on) * r["hit_wrong"]
    best_v = torch.full((n // k,), -1e9, device=xfer.device)
    best = torch.zeros(n // k, k, dtype=torch.bool, device=xfer.device)
    for mask in range(2 ** k):
        o = torch.tensor([(mask >> i) & 1 for i in range(k)], dtype=torch.bool, device=xfer.device)
        o = o[None].expand(n // k, k)
        lat = team_latency(o.reshape(-1), xfer, k, e["capture_encode_ms"], e["inference_ms"]).view(-1, k)
        val = torch.where(o, torch.where(lat <= deadline, v_off, r["miss"]), v_on).sum(1)
        better = val > best_v
        best_v = torch.where(better, val, best_v)
        best = torch.where(better[:, None], o, best)
    return best.reshape(-1).long()
