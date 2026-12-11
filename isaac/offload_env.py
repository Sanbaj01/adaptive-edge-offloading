"""Isaac Lab environment: a Crazyflie on a scripted patrol decides onboard vs. offload each tick.

Same decision, reward and latency model as the Stage 1 Gymnasium env
(offload/env.py), but the link quality comes from where the drone is: distance
to the base station and walls in the way. Flight is scripted; only the offload
decision is learned.

With --set '{"layout": "apartment"}' the arena is the user's apartment and
the link is replayed from the ESP32 recordings instead (radio.mode: trace).

One RL step = one 100 ms tick (sim dt 1/60 s, decimation 6).
"""

from __future__ import annotations

import copy
import math
import os
import sys
from collections.abc import Sequence

import gymnasium as gym
import torch
import yaml

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils import configclass

from isaaclab_assets.robots.quadcopter import CRAZYFLIE_CFG

from link_torch import RadioMap, SynthRadio, TorchLinkModel, TraceRadio, oracle_table

ONBOARD, OFFLOAD = 0, 1
from features import FEATURES, LAT_CAP, OBS_DIM, POS_FREQS, STALE_STEPS, full_features, team_latency, team_oracle  # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)   # for offload.traces (the ESP32 recordings)


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(overrides=None):
    """config/default.yaml (Stage 1 numbers) + isaac/config.yaml + optional overrides.

    overrides {"layout": "apartment"} also merges isaac/apartment.yaml (the
    user's apartment with the link replayed from ESP32 recordings).
    """
    with open(os.path.join(PROJECT, "config", "default.yaml")) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(PROJECT, "isaac", "config.yaml")) as f:
        _merge(cfg, yaml.safe_load(f))
    layout = (overrides or {}).get("layout")
    if layout:
        with open(os.path.join(PROJECT, "isaac", f"{layout}.yaml")) as f:
            _merge(cfg, yaml.safe_load(f))
    return _merge(cfg, copy.deepcopy(overrides or {}))


@configclass
class OffloadEnvCfg(DirectRLEnvCfg):
    decimation = 6
    episode_length_s = 20.0           # 200 ticks
    action_space = {2}                # Discrete: 0 = onboard, 1 = offload
    observation_space = 10
    state_space = 0

    sim: SimulationCfg = SimulationCfg(dt=1.0 / 60.0, render_interval=6)

    robot_cfg: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    robot_cfg.spawn.rigid_props.disable_gravity = True

    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=256, env_spacing=40.0, replicate_physics=True)

    # Plain dict from load_config(); set before constructing the env.
    params: dict = None


class OffloadEnv(DirectRLEnv):
    """Observation (obs_mode "link", 6 values, same as Stage 1):
        0 ping_rtt, 1 ewma_ping_rtt, 2 ewma_loss, 3 last_offload_lat, 4 staleness, 5 slack
    obs_mode "link_pos" appends 4 more:
        6 x / arena, 7 y / arena, 8 vx / 2 m/s, 9 vy / 2 m/s
    obs_mode "link_posenc" also appends sin/cos of x and y at POS_FREQS cycles per
    arena (Fourier features), so a small network can resolve small zones: 10 + 16.
    obs_mode "link_rssi" = link + RSSI (7); "link_rssi_posenc" = everything (27).
    See FEATURES for the index layout.
    """

    cfg: OffloadEnvCfg

    def __init__(self, cfg: OffloadEnvCfg, render_mode: str | None = None, **kwargs):
        p = cfg.params
        cfg.observation_space = OBS_DIM[p["obs_mode"]]
        super().__init__(cfg, render_mode, **kwargs)
        self.p = p
        n, dev = self.num_envs, self.device
        self.deadline = p["episode"]["deadline_ms"]
        self.alpha = p["observation"]["ewma_alpha"]
        self.link = TorchLinkModel(p["link"], p["edge"], dev)
        mode = p["radio"].get("mode", "map")
        self.trace = mode in ("trace", "synth")     # link gives a measured/generated transfer time per tick
        self.overhead = p["edge"]["capture_encode_ms"] + p["edge"]["inference_ms"]
        if mode == "synth":
            self.radio = SynthRadio(p["radio"], p, dev)
        elif mode == "trace":
            self.radio = TraceRadio(p["radio"], p, dev)
        else:
            self.radio = RadioMap(p["radio"], dev)
        self.pos_relative = bool(p.get("pos_relative", False))
        # multi-drone: consecutive drones form teams sharing one access point and one edge server
        self.team = int(p.get("team_size", 1))
        assert n % self.team == 0, f"num_envs {n} not divisible by team_size {self.team}"
        assert self.team == 1 or self.trace, "teams need a measured/generated transfer time (trace or synth)"
        self.team_last = torch.zeros(n, device=dev)
        self.xfer_now = torch.zeros(n, device=dev)
        self.rssi_now = torch.zeros(n, device=dev)
        # oracle rows: index = drop + 2 * in_zone
        cf, zf = p["congestion"]["bandwidth_factor"], self.radio.zone_factor
        self.q_grid, self.offload_better = oracle_table(self.link, p, [1.0, cf, zf, cf * zf])

        # per-drone patrol loops (N, K, 2); generated worlds give each drone its own
        wp = torch.tensor(p["patrol"]["waypoints"], device=dev, dtype=torch.float32)
        self.waypoints = wp[None].repeat(n, 1, 1)
        self._set_loops(slice(None))

        z = lambda: torch.zeros(n, device=dev)
        self.wp_idx = torch.zeros(n, dtype=torch.long, device=dev)
        self.direction = torch.ones(n, dtype=torch.long, device=dev)   # +1 or -1 around the loop
        self.speed = z()
        self.offset = torch.zeros(n, 2, device=dev)
        self.vel_cmd = torch.zeros(n, 3, device=dev)

        self.q_now = z()
        self.congested = torch.zeros(n, dtype=torch.bool, device=dev)
        self.in_zone = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ping_rtt, self.ewma_ping, self.ewma_loss = z(), z(), z()
        self.last_offload, self.ewma_offload, self.since_offload = z(), z(), z()
        self._reward = z()
        # per-tick record for evaluation scripts
        self.tick = {k: z() for k in ("hit", "correct", "offload", "q", "congested", "in_zone")}

    # ------------------------------------------------------------------ scene
    def _setup_scene(self):
        self.drone = Articulation(self.cfg.robot_cfg)
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        p = self.cfg.params
        wall_cfg = sim_utils.CuboidCfg(
            size=(1.0, 1.0, 3.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.55, 0.6)),
        )
        for i, (x0, x1, y0, y1) in enumerate(p["radio"]["walls"]):
            cfg = wall_cfg.replace(size=(x1 - x0, y1 - y0, 3.0))
            cfg.func(f"/World/envs/env_0/Wall{i}", cfg, translation=((x0 + x1) / 2, (y0 + y1) / 2, 1.5))
        bx, by = p["radio"]["base_xy"]
        base_cfg = sim_utils.CylinderCfg(
            radius=0.3, height=2.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.55, 0.15)),
        )
        base_cfg.func("/World/envs/env_0/BaseStation", base_cfg, translation=(bx, by, 1.0))
        self.scene.clone_environments(copy_from_source=False)
        self.scene.articulations["drone"] = self.drone
        light = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light.func("/World/Light", light)

    # ------------------------------------------------------------- helpers
    def _set_loops(self, env_ids):
        wp = self.waypoints[env_ids]
        seg = torch.roll(wp, -1, dims=1) - wp
        if not hasattr(self, "seg_len"):
            self.seg_len = torch.zeros(self.waypoints.shape[:2], device=self.device)
        self.seg_len[env_ids] = torch.linalg.norm(seg, dim=2).clamp(min=1e-3)

    def _norm(self, ms):
        return torch.clamp(torch.nan_to_num(ms / self.deadline, posinf=LAT_CAP), max=LAT_CAP)

    def _ewma(self, old, new):
        return (1 - self.alpha) * old + self.alpha * new

    def local_xy(self):
        return (self.drone.data.root_pos_w - self.scene.env_origins)[:, :2]

    def team_latency(self, off, xfer=None):
        e = self.p["edge"]
        return team_latency(off, self.xfer_now if xfer is None else xfer, self.team,
                            e["capture_encode_ms"], e["inference_ms"])

    def team_oracle(self):
        return team_oracle(self.xfer_now, self.team, self.p, self.deadline)

    def oracle_action(self):
        """Upper bound: reads the true q and drop state (see offload.baselines.Oracle).

        With recorded traces there is no q: it knows this tick's actual transfer
        time instead (hindsight), so it is a looser upper bound.
        """
        if self.trace and self.team > 1:
            return self.team_oracle()
        if self.trace:
            return (self.overhead + self.xfer_now <= self.deadline).long()
        i = torch.bucketize(self.q_now, self.q_grid).clamp(max=self.q_grid.numel() - 1)
        return self.offload_better[self.congested.long() + 2 * self.in_zone.long(), i].long()

    # ---------------------------------------------------------------- step
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Resolve this tick's decision against the link at the current position, then set flight."""
        a = actions.view(-1).long()
        off = a == OFFLOAD
        p = self.p
        n = self.num_envs

        bw = torch.where(self.congested, p["congestion"]["bandwidth_factor"], 1.0)
        bw = bw * torch.where(self.in_zone, self.radio.zone_factor, 1.0)
        if self.trace and self.team > 1:
            off_lat = self.team_latency(off)
            k = self.team
            cnt = off.float().view(-1, k).sum(1, keepdim=True).expand(-1, k).reshape(-1)
            self.team_last = (cnt - off.float()) / (k - 1)
        elif self.trace:
            off_lat = self.overhead + self.xfer_now
        else:
            off_lat = self.link.offload_latency(self.q_now, bw)
        on_lat = torch.clamp(
            torch.randn(n, device=self.device) * p["onboard"]["latency_std_ms"] + p["onboard"]["latency_mean_ms"],
            min=1.0,
        )
        latency = torch.where(off, off_lat, on_lat)
        acc = torch.where(off, p["edge"]["accuracy"], p["onboard"]["accuracy"])
        correct = torch.rand(n, device=self.device) < acc
        hit = latency <= self.deadline
        r = p["reward"]
        self._reward = torch.where(hit, torch.where(correct, r["hit_correct"], r["hit_wrong"]), r["miss"])

        # offload history only updates on offload ticks
        lat_n = self._norm(off_lat)
        self.last_offload = torch.where(off, lat_n, self.last_offload)
        self.ewma_offload = torch.where(off, self._ewma(self.ewma_offload, lat_n), self.ewma_offload)
        self.ewma_loss = torch.where(off, self._ewma(self.ewma_loss, torch.isinf(off_lat).float()), self.ewma_loss)
        self.since_offload = torch.where(off, 0.0, self.since_offload + 1)

        for k, v in (("hit", hit), ("correct", correct & hit), ("offload", off),
                     ("q", self.q_now), ("congested", self.congested), ("in_zone", self.in_zone)):
            self.tick[k] = v.float()

        self._update_flight()

    def _update_flight(self):
        """Velocity command toward the next patrol waypoint (plus this episode's offset)."""
        xy = self.local_xy()
        rows = torch.arange(self.num_envs, device=self.device)
        target = self.waypoints[rows, self.wp_idx] + self.offset
        to = target - xy
        dist = torch.linalg.norm(to, dim=1)
        arrived = dist < 0.5
        k = self.waypoints.shape[1]
        self.wp_idx = torch.where(arrived, (self.wp_idx + self.direction) % k, self.wp_idx)
        target = self.waypoints[rows, self.wp_idx] + self.offset
        to = target - xy
        dist = torch.linalg.norm(to, dim=1, keepdim=True).clamp(min=1e-6)
        v = to / dist * self.speed[:, None]
        z_err = self.p["altitude_m"] - (self.drone.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2])
        self.vel_cmd = torch.cat([v, z_err[:, None]], dim=1)

    def _apply_action(self) -> None:
        vel = torch.zeros(self.num_envs, 6, device=self.device)
        vel[:, :3] = self.vel_cmd
        self.drone.write_root_velocity_to_sim(vel)

    def _get_dones(self):
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        return torch.zeros_like(truncated), truncated

    def _get_rewards(self) -> torch.Tensor:
        return self._reward

    def _get_observations(self) -> dict:
        """Advance the hidden drop state, read q at the new position, send this tick's ping."""
        c = self.p["congestion"]
        flip = torch.rand(self.num_envs, device=self.device) < torch.where(self.congested, c["p_end"], c["p_start"])
        self.congested = self.congested ^ flip
        xy_now = self.local_xy()
        self.in_zone = self.radio.in_zone(xy_now)
        if self.trace:
            rtt, self.xfer_now, rssi = self.radio.step(xy_now)
            self.rssi_now = rssi
            self.q_now = torch.clamp((rssi + 90.0) / 60.0, 0.0, 1.0)   # RSSI as a stand-in for logging
        else:
            self.q_now = self.radio.quality(xy_now)
            extra = torch.where(self.congested, c["ping_extra_ms"], 0.0)
            rtt = self.link.ping(self.q_now, extra)
        self.ping_rtt = self._norm(rtt)
        self.ewma_ping = self._ewma(self.ewma_ping, self.ping_rtt)
        self.ewma_loss = self._ewma(self.ewma_loss, torch.isinf(rtt).float())

        slack = torch.clamp(1.0 - self.ewma_offload, -1.0, 1.0)
        stale = torch.clamp(self.since_offload / STALE_STEPS, max=1.0)
        feats = [self.ping_rtt, self.ewma_ping, self.ewma_loss, self.last_offload, stale, slack]
        xy = self.local_xy()
        if self.pos_relative:
            xy = xy - self.radio.base_xy(self.num_envs)
        full = full_features(feats, xy / self.p["arena_m"], self.vel_cmd[:, :2], self.rssi_now if self.trace else None,
                             self.team_last)
        return {"policy": full[:, FEATURES[self.p["obs_mode"]]]}

    # --------------------------------------------------------------- reset
    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.drone._ALL_INDICES
        super()._reset_idx(env_ids)
        m = len(env_ids)
        dev = self.device
        pat = self.p["patrol"]
        k = self.waypoints.shape[1]
        if self.trace:
            self.radio.reset(env_ids, self.num_envs)
        if hasattr(self.radio, "new_patrols"):          # generated worlds: a new loop per drone
            self.waypoints[env_ids] = self.radio.new_patrols(env_ids, k)
            self._set_loops(env_ids)

        # random start point on the loop
        ids = torch.as_tensor(env_ids, device=dev)
        seg_len = self.seg_len[ids]                                 # (m, K)
        cum = torch.cumsum(seg_len, 1)
        s = torch.rand(m, device=dev) * cum[:, -1]
        seg = torch.searchsorted(cum, s[:, None]).squeeze(1).clamp(max=k - 1)
        r = torch.arange(m, device=dev)
        frac = (s - (cum[r, seg] - seg_len[r, seg])) / seg_len[r, seg]
        wp = self.waypoints[ids]
        a, b = wp[r, seg], wp[r, (seg + 1) % k]
        offset = (torch.rand(m, 2, device=dev) * 2 - 1) * pat["lateral_jitter_m"]
        start = a + (b - a) * frac[:, None] + offset

        direction = torch.where(torch.rand(m, device=dev) < 0.5, 1, -1)
        self.direction[env_ids] = direction
        self.wp_idx[env_ids] = torch.where(direction > 0, (seg + 1) % k, seg)
        lo, hi = pat["speed_mps"]
        self.speed[env_ids] = lo + torch.rand(m, device=dev) * (hi - lo)
        self.offset[env_ids] = offset

        root = torch.zeros(m, 13, device=dev)
        root[:, :2] = start
        root[:, 2] = self.p["altitude_m"]
        root[:, :3] += self.scene.env_origins[env_ids]
        root[:, 3] = 1.0
        self.drone.write_root_state_to_sim(root, env_ids)

        # link-estimate state: optimistic nominal guess, as in Stage 1
        self.ewma_ping[env_ids] = self.link.rtt_ms(torch.ones(m, device=dev)) / self.deadline
        self.ewma_loss[env_ids] = 0.0
        self.last_offload[env_ids] = 0.5
        self.ewma_offload[env_ids] = 0.5
        self.since_offload[env_ids] = STALE_STEPS
        self.congested[env_ids] = False
        self.vel_cmd[env_ids] = 0.0
        self.team_last[env_ids] = 0.0


def make_env(num_envs, params):
    cfg = OffloadEnvCfg()
    cfg.params = params
    cfg.scene.num_envs = num_envs
    return OffloadEnv(cfg)
