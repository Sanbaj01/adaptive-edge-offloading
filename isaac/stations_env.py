"""Several ground stations in the apartment (2026-11-30), link from the ESP32 recordings.

Assumption (user): every station behaves like the laptop we measured. A drone's link
is replayed from the recording of the mapped spot whose distance from the desk best
matches the drone's distance to its station (block bootstrap as in TraceRadio). Each
drone uses its nearest station. Each station has its own access point and edge server:
drones of a team that use the same station share its airtime and its edge queue
(features.team_latency, applied per station); drones on different stations don't interact.

    --set '{"layout": "apartment", "team_size": 5, "stations": {"xy": [[4, 2], [9.5, 8.0]]}}'

Station positions are env-local metres (desk / laptop = (4, 2)). With a single station
at the desk this is the "distance model" baseline (it differs from TraceRadio, which
picks the nearest spot by position).

Phase 3 (mobile, added later) reuses this env with one moving station:
    "stations": {"xy": [[4, 2]], "mobile": "route" | "ppo", ...}
"""

import torch

from features import team_latency
from link_torch import TraceRadio
from offload_env import OffloadEnv


class MultiStationRadio(TraceRadio):
    def __init__(self, cfg, full_cfg, env, station_xy):
        super().__init__(cfg, full_cfg, env.device)
        self.env = env
        desk = torch.tensor(cfg["spot_offset"], dtype=torch.float32, device=env.device)
        self.spot_d = torch.linalg.norm(self.spot_xy - desk, dim=1)          # each spot's distance from the laptop
        T = env.num_envs // env.team
        st = torch.tensor(station_xy, dtype=torch.float32, device=env.device)  # (S, 2)
        self.st = st[None].repeat(T, 1, 1)                                     # (T, S, 2) per team (mobile later)
        self.assoc = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.dist = torch.zeros(env.num_envs, device=env.device)

    def stations_per_drone(self):
        return self.st.repeat_interleave(self.env.team, dim=0)                # (N, S, 2)

    def associate(self, xy):
        d = torch.linalg.norm(xy[:, None, :] - self.stations_per_drone(), dim=2)   # (N, S)
        self.dist, self.assoc = d.min(dim=1)
        return self.dist

    def nearest(self, xy):
        """Spot whose distance from the desk matches the drone's distance to its station."""
        d = self.associate(xy)
        return (d[:, None] - self.spot_d[None, :]).abs().argmin(dim=1)

    def base_xy(self, n):
        rows = torch.arange(self.env.num_envs, device=self.env.device)
        return self.stations_per_drone()[rows, self.assoc]

    def step(self, xy):
        if self.cur is None:
            self.reset(slice(None), xy.shape[0])
        old = self.assoc.clone()
        s = self.nearest(xy)
        moved = (s != self.cur) | (self.assoc != old)     # new spot or new station: new random start
        rand = (torch.rand(xy.shape[0], device=self.device) * self.length[s]).long()
        local = torch.where(moved, rand, (self.ptr - self.start[s] + 1) % self.length[s])
        self.ptr = self.start[s] + local
        self.cur = s
        return self.ping[self.ptr], self.xfer[self.ptr], self.rssi[self.ptr]

    def in_zone(self, xy):
        return self.bad[self.nearest(xy)]


def group_latency(off, xfer, assoc, k, S, cap, inf):
    """team_latency applied separately to each station's offloaders."""
    lat = torch.full_like(xfer, float("inf"))
    for s in range(S):
        on_s = assoc == s
        l_s = team_latency(off & on_s, xfer, k, cap, inf)
        lat = torch.where(on_s, l_s, lat)
    return lat


class StationsEnv(OffloadEnv):
    """mobile (phase 3): station 0 moves.
        "route": drives a fixed, predetermined loop (stations.route, speed_mps), starting at route[0] each episode
        "ppo":   driven by a trained station policy (stations.station_policy, train_station.py)
        "external": velocity set from outside (station training)
    """

    def __init__(self, cfg, render_mode=None, **kwargs):
        p = cfg.params
        super().__init__(cfg, render_mode, **kwargs)
        sc = p["stations"]
        self.n_st = len(sc["xy"])
        self.radio = MultiStationRadio(p["radio"], p, self, sc["xy"])
        self.mode = sc.get("mobile")
        self.st_speed = float(sc.get("speed_mps", 0.5))
        T = self.num_envs // self.team
        self.st_cmd = torch.zeros(T, 2, device=self.device)
        self.st_dist = torch.zeros(T, device=self.device)
        if self.mode == "route":
            self.route = torch.tensor(sc["route"], dtype=torch.float32, device=self.device)     # (R, 2), closed loop
            self.route_idx = torch.ones(T, dtype=torch.long, device=self.device)
        if self.mode == "ppo":
            import os
            from mobile_env import load_station_policy
            proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.station_pol = load_station_policy(os.path.join(proj, sc["station_policy"]), self.device)

    # ---------------------------------------------------------------- mobile station (index 0)
    @property
    def st_xy(self):
        return self.radio.st[:, 0]

    def _inside_wall(self, xy, margin=0.1):
        w = self.radio.geom.walls
        x, y = xy[:, None, 0], xy[:, None, 1]
        return ((x > w[None, :, 0] - margin) & (x < w[None, :, 1] + margin) &
                (y > w[None, :, 2] - margin) & (y < w[None, :, 3] + margin)).any(dim=1)

    def _move_station(self):
        if self.mode is None:
            return
        cur = self.radio.st[:, 0].clone()
        if self.mode == "route":
            tgt = self.route[self.route_idx]
            to = tgt - cur
            d = torch.linalg.norm(to, dim=1, keepdim=True)
            step = torch.clamp(d, max=self.st_speed * 0.1)
            new = cur + to / d.clamp(min=1e-6) * step
            arrived = d.view(-1) < 0.05
            self.route_idx = torch.where(arrived, (self.route_idx + 1) % self.route.shape[0], self.route_idx)
        else:
            v = self.st_cmd * self.st_speed
            spd = torch.linalg.norm(v, dim=1, keepdim=True)
            v = v / spd.clamp(min=1e-6) * spd.clamp(max=self.st_speed)
            new = torch.clamp(cur + v * 0.1, 0.0, self.p["arena_m"])
            nx = torch.stack([new[:, 0], cur[:, 1]], 1)
            ny = torch.stack([cur[:, 0], new[:, 1]], 1)
            bad, bx, by = self._inside_wall(new), self._inside_wall(nx), self._inside_wall(ny)
            stuck = self._inside_wall(cur)      # already within the margin (e.g. the desk): never trap it there
            new = torch.where((bad & ~stuck)[:, None],
                              torch.where(bx[:, None], torch.where(by[:, None], cur, ny), nx), new)
        self.st_dist += torch.linalg.norm(new - cur, dim=1)
        self.radio.st[:, 0] = new

    def _get_observations(self):
        self._move_station()
        out = super()._get_observations()
        if self.mode == "ppo":
            from mobile_env import station_obs
            with torch.no_grad():
                self.st_cmd = self.station_pol(station_obs(self))[::self.team]
        return out

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if getattr(self, "mode", None) is not None:
            ids = self.drone._ALL_INDICES if env_ids is None else env_ids
            teams = torch.unique(torch.as_tensor(ids, device=self.device) // self.team)
            start = torch.tensor(self.p["stations"]["xy"][0], dtype=torch.float32, device=self.device)
            self.radio.st[teams, 0] = start
            self.st_cmd[teams] = 0.0
            self.st_dist[teams] = 0.0
            if self.mode == "route":
                self.route_idx[teams] = 1

    # sharing only among teammates on the same station
    def team_latency(self, off, xfer=None):
        e = self.p["edge"]
        return group_latency(off, self.xfer_now if xfer is None else xfer, self.radio.assoc, self.team, self.n_st,
                             e["capture_encode_ms"], e["inference_ms"])

    def team_oracle(self):
        """Hindsight oracle: best subset of offloaders per team, with per-station sharing."""
        k, n = self.team, self.num_envs
        p, d = self.p, self.deadline
        r, e = p["reward"], p["edge"]
        v_off = e["accuracy"] * r["hit_correct"] + (1 - e["accuracy"]) * r["hit_wrong"]
        acc_on = p["onboard"]["accuracy"]
        v_on = acc_on * r["hit_correct"] + (1 - acc_on) * r["hit_wrong"]
        best_v = torch.full((n // k,), -1e9, device=self.device)
        best = torch.zeros(n // k, k, dtype=torch.bool, device=self.device)
        for mask in range(2 ** k):
            o = torch.tensor([(mask >> i) & 1 for i in range(k)], dtype=torch.bool, device=self.device)
            o = o[None].expand(n // k, k).reshape(-1)
            lat = self.team_latency(o).view(-1, k)
            ov = o.view(-1, k)
            val = torch.where(ov, torch.where(lat <= d, v_off, r["miss"]), v_on).sum(1)
            better = val > best_v
            best_v = torch.where(better, val, best_v)
            best = torch.where(better[:, None], ov, best)
        return best.reshape(-1).long()

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        if self.team > 1:   # teammate feature: share of OTHER drones on my station that offloaded
            k = self.team
            off = (actions.view(-1) == 1).float().view(-1, k)
            a = self.radio.assoc.view(-1, k)
            same = (a[:, :, None] == a[:, None, :]).float()
            cnt = (same * off[:, None, :]).sum(2) - off
            self.team_last = (cnt / (k - 1)).reshape(-1)
