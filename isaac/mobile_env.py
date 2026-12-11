"""Mobile ground station (2026-11-30): a ground robot carries the access point + edge server.

Arena layout (distance + walls + interference zones, isaac/config.yaml). Teams of k
consecutive drones share one station (default 5). The link of each drone depends on
its distance to the team's station and the walls in between; the frame transfer
time is drawn from the Stage 1 link model at observation time (so the hindsight
oracle and team sharing work exactly as with the recorded traces).

Station modes (params["mobile"]["mode"]):
    static  - stays at the dock (radio.base_xy), = the old fixed base station
    follow  - scripted: drives toward the team's centroid, stops standoff_m short
    ppo     - driven by a trained station policy (train_station.py), loaded from
              params["mobile"]["station_policy"] (run dir)
    external- velocity set from outside (StationEnv during station training)

Enable with --set '{"mobile": {"mode": "follow"}, "team_size": 5, ...}' in train.py / evaluate.py.
RSSI (feature 26) is synthesised from link quality: -90 + 60 q (sees distance and walls,
not interference zones or hidden drops).
"""

import glob
import json
import math
import os

import torch
import torch.nn as nn

from features import FEATURES, OBS_DIM
from link_torch import RadioMap
from offload_env import OffloadEnv

DT = 0.1   # one tick


class MobileRadio(RadioMap):
    """RadioMap with a per-drone base position (each drone's team station)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env.device)
        self.env = env
        self.base_n = self.base.expand(env.num_envs, 2).clone()

    def base_xy(self, n):
        return self.base_n

    def walls_crossed(self, xy):
        p0 = self.base_n
        d = xy - p0
        eps = 1e-9
        inv = 1.0 / torch.where(d.abs() < eps, torch.full_like(d, eps), d)
        tx1 = (self.walls[None, :, 0] - p0[:, None, 0]) * inv[:, None, 0]
        tx2 = (self.walls[None, :, 1] - p0[:, None, 0]) * inv[:, None, 0]
        ty1 = (self.walls[None, :, 2] - p0[:, None, 1]) * inv[:, None, 1]
        ty2 = (self.walls[None, :, 3] - p0[:, None, 1]) * inv[:, None, 1]
        t_enter = torch.maximum(torch.minimum(tx1, tx2), torch.minimum(ty1, ty2))
        t_exit = torch.minimum(torch.maximum(tx1, tx2), torch.maximum(ty1, ty2))
        hit = (t_enter <= t_exit) & (t_exit >= 0.0) & (t_enter <= 1.0)
        return hit.sum(dim=1)

    def quality(self, xy, noisy=True):
        dist = torch.linalg.norm(xy - self.base_n, dim=1)
        q = torch.clamp(1.0 - (dist / self.range) ** self.exponent, min=0.0)
        q = q * self.wall_factor ** self.walls_crossed(xy).float()
        if noisy:
            q = q + torch.randn_like(q) * self.noise
        return torch.clamp(q, 0.0, 1.0)

    # trace-style interface used by OffloadEnv when env.trace is True
    def reset(self, env_ids, n):
        self.env._reset_station(env_ids)

    def step(self, xy):
        e, p = self.env, self.env.p
        c = p["congestion"]
        q = self.quality(xy)
        extra = torch.where(e.congested, c["ping_extra_ms"], 0.0)
        rtt = e.link.ping(q, extra)
        bw = torch.where(e.congested, c["bandwidth_factor"], 1.0)
        bw = bw * torch.where(self.in_zone(xy), self.zone_factor, 1.0)
        lat = e.link.offload_latency(q, bw)              # includes capture + inference
        xfer = lat - e.overhead                          # network part; inf stays inf
        rssi = -90.0 + 60.0 * q
        e.q_true = q
        return rtt, xfer, rssi


def station_obs(env):
    """Per-team station observation, broadcast to every member: (N, 2 + 6k)."""
    k, n = env.team, env.num_envs
    T = n // k
    a = env.p["arena_m"]
    st = env.st_xy                                                   # (T, 2)
    xy = env.local_xy().view(T, k, 2)
    rel = (xy - st[:, None, :]) / a
    vel = env.vel_cmd[:, :2].view(T, k, 2) / 2.0
    ping = env.ewma_ping.view(T, k, 1)
    last = env.last_offload.view(T, k, 1)
    per = torch.cat([rel, vel, ping, last], dim=2).reshape(T, 6 * k)
    o = torch.cat([st / a, per], dim=1)
    return o.repeat_interleave(k, dim=0)


def station_obs_dim(k):
    return 2 + 6 * k


class StationPolicyNet(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(), nn.Linear(64, 2))

    def forward(self, x):
        return self.net(x)


def load_station_policy(run_dir, device):
    """Deterministic (mean) station velocity command in [-1, 1]^2 from a train_station.py run."""
    with open(os.path.join(run_dir, "run.json")) as f:
        n_obs = json.load(f)["n_obs"]
    ckpt = max(glob.glob(os.path.join(run_dir, "**", "checkpoints", "agent_*.pt"), recursive=True),
               key=lambda p: int(os.path.basename(p)[6:-3]))
    state = torch.load(ckpt, map_location=device)
    net = StationPolicyNet(n_obs).to(device)
    net.load_state_dict({k: v for k, v in state["policy"].items() if k.startswith("net.")})
    sp = state["state_preprocessor"]
    mean, var = sp["running_mean"].float().to(device), sp["running_variance"].float().to(device)

    def act(obs):
        x = torch.clamp((obs - mean) / torch.sqrt(var + 1e-8), -5.0, 5.0)
        return torch.clamp(net(x), -1.0, 1.0)

    print(f"loaded station policy {ckpt}", flush=True)
    return act


class MobileOffloadEnv(OffloadEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        p = cfg.params
        k = int(p.get("team_size", 1))
        p["team_size"] = 1                     # OffloadEnv only allows teams with traces; set up below
        p.setdefault("pos_relative", True)     # drone position relative to its (moving) station
        super().__init__(cfg, render_mode, **kwargs)
        p["team_size"] = k
        self.team = k
        assert self.num_envs % k == 0
        self.trace = True                      # use the per-tick transfer-time path (team sharing, hindsight oracle)
        self.radio = MobileRadio(p["radio"], self)
        self.q_true = torch.zeros(self.num_envs, device=self.device)
        m = p.get("mobile", {})
        self.mode = m.get("mode", "follow")
        self.st_speed = float(m.get("speed_mps", 1.0))
        self.standoff = float(m.get("standoff_m", 2.0))
        self.dock = torch.tensor(p["radio"]["base_xy"], device=self.device, dtype=torch.float32)
        T = self.num_envs // k
        self.st_xy = self.dock.expand(T, 2).clone()
        self.st_cmd = torch.zeros(T, 2, device=self.device)     # external / ppo command in [-1, 1]^2
        self.st_dist = torch.zeros(T, device=self.device)       # metres driven (logged)
        self.station_pol = load_station_policy(os.path.join(_project(), m["station_policy"]), self.device) \
            if self.mode == "ppo" else None
        self.radio.base_n = self.st_xy.repeat_interleave(k, dim=0)

    # ------------------------------------------------------------ station
    def _reset_station(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device)
        teams = torch.unique(ids // self.team)
        self.st_xy[teams] = self.dock
        self.st_cmd[teams] = 0.0
        self.st_dist[teams] = 0.0
        self.radio.base_n = self.st_xy.repeat_interleave(self.team, dim=0)

    def _inside_wall(self, xy, margin=0.3):
        w = self.radio.walls
        x, y = xy[:, None, 0], xy[:, None, 1]
        return ((x > w[None, :, 0] - margin) & (x < w[None, :, 1] + margin) &
                (y > w[None, :, 2] - margin) & (y < w[None, :, 3] + margin)).any(dim=1)

    def _move_station(self):
        k, T = self.team, self.num_envs // self.team
        if self.mode == "static":
            v = torch.zeros(T, 2, device=self.device)
        elif self.mode == "follow":
            c = self.local_xy().view(T, k, 2).mean(1)
            to = c - self.st_xy
            d = torch.linalg.norm(to, dim=1, keepdim=True).clamp(min=1e-6)
            v = to / d * torch.clamp((d - self.standoff) / DT, 0.0, self.st_speed)
        else:   # "ppo" / "external": command chosen at the end of the previous observation step
            v = self.st_cmd * self.st_speed
            spd = torch.linalg.norm(v, dim=1, keepdim=True)
            v = v / spd.clamp(min=1e-6) * spd.clamp(max=self.st_speed)   # max speed in any direction
        a = self.p["arena_m"]
        new = torch.clamp(self.st_xy + v * DT, 0.0, a)
        # can't drive through walls: try the full move, else slide along one axis, else stay
        nx = torch.stack([new[:, 0], self.st_xy[:, 1]], 1)
        ny = torch.stack([self.st_xy[:, 0], new[:, 1]], 1)
        bad, bx, by = self._inside_wall(new), self._inside_wall(nx), self._inside_wall(ny)
        new = torch.where(bad[:, None], torch.where(bx[:, None], torch.where(by[:, None], self.st_xy, ny), nx), new)
        self.st_dist += torch.linalg.norm(new - self.st_xy, dim=1)
        self.st_xy = new
        self.radio.base_n = self.st_xy.repeat_interleave(k, dim=0)

    def _get_observations(self):
        self._move_station()
        out = super()._get_observations()
        if self.mode == "ppo":   # same timing as in train_station.py: obs right after this step
            with torch.no_grad():
                self.st_cmd = self.station_pol(station_obs(self))[::self.team]
        return out


def _project():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

