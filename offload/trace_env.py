"""Onboard-vs-offload environment driven by real ESP32 WiFi traces.

Same decision, reward and link observations as Stage 1 (offload/env.py), but
the network comes from recordings instead of the synthetic link model:
offload latency = capture_encode + measured 12 KB transfer + inference.

Three modes:
    random  (world="random") random worlds from offload/synth_link.py: a link
            model fitted to the recordings, with random layouts and area kinds
            beyond the 13 recorded spots. Nothing is copied from the apartment.
    train   simulated flights through the apartment. The drone walks between
            random mapped spots (pausing at each); at every tick the link is the
            next tick of a real recording made at the nearest spot (block
            bootstrap, so bursts and slow spells keep their real timing).
    replay  one recorded flight loop, tick by tick (measured ping, transfer,
            RSSI, and the position estimated from the spot taps).

obs_mode:
    link         Stage 1's 6 values
    link_rssi    + RSSI (the drone's WiFi chip can report it)
    link_posenc  + x, y and Fourier features of the position (as Stage 2)
    link_rssi_posenc  both
Positions are relative to the base station (the desk in the recordings), so
they mean the same thing in every world.
"""

import math

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from offload.env import LAT_CAP, OFFLOAD, STALE_STEPS
from offload.synth_link import World
from offload.traces import map_pools, spots

ARENA_M = 12.0          # positions are divided by this (apartment is ~7 x 9 m)
POS_FREQS = (1, 2, 4, 8)
OBS_DIM = {"link": 6, "link_rssi": 7, "link_posenc": 8 + 4 * len(POS_FREQS),
           "link_rssi_posenc": 9 + 4 * len(POS_FREQS)}


class TraceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg, obs_mode="link", loops=None, pos_noise_m=0.0,
                 walk_speed=(0.25, 0.6), stop_s=(2.0, 8.0), world="map", arena_m=ARENA_M):
        """loops: list of flight loops for replay mode (episode i = loops[i % n]); None = train mode.
        world: "map" (train on the recorded spots) or "random" (generated worlds)."""
        super().__init__()
        self.cfg = cfg
        self.world = world
        self.arena = arena_m
        self.obs_mode = obs_mode
        self.loops = loops
        self.pos_noise_m = pos_noise_m
        self.walk_speed = walk_speed
        self.stop_s = stop_s
        self.deadline = cfg["episode"]["deadline_ms"]
        self.steps = cfg["episode"]["steps"]
        self.alpha = cfg["observation"]["ewma_alpha"]
        self.overhead = cfg["edge"]["capture_encode_ms"] + cfg["edge"]["inference_ms"]
        self.pools = map_pools()
        self.xy = spots()
        self.names = list(self.pools)
        self.spot_xy = np.array([self.xy[s] for s in self.names])
        self.episode_i = 0
        n = OBS_DIM[obs_mode]
        self.observation_space = spaces.Box(-3.0, 3.0, shape=(n,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)

    # ------------------------------------------------------------ helpers
    def _norm(self, ms):
        return LAT_CAP if math.isinf(ms) else min(ms / self.deadline, LAT_CAP)

    def _ewma(self, old, new):
        return (1 - self.alpha) * old + self.alpha * new

    def _make_train_episode(self, rng):
        """Walk between random spots; link = contiguous block from the nearest spot's recording."""
        n = self.steps
        pos = np.zeros((n, 2))
        cur = int(rng.integers(len(self.names)))
        t = 0
        while t < n:
            stop = int(rng.uniform(*self.stop_s) * 10)
            pos[t:t + stop] = self.spot_xy[cur]
            t += stop
            nxt = int(rng.integers(len(self.names) - 1))
            nxt += nxt >= cur
            d = np.linalg.norm(self.spot_xy[nxt] - self.spot_xy[cur])
            k = max(1, int(d / rng.uniform(*self.walk_speed) * 10))
            frac = (np.arange(1, k + 1) / k)[:, None]
            pos[t:t + k] = (self.spot_xy[cur] + frac * (self.spot_xy[nxt] - self.spot_xy[cur]))[:max(0, n - t)]
            t += k
            cur = nxt
        nearest = np.argmin(np.linalg.norm(pos[:, None, :] - self.spot_xy[None], axis=2), axis=1)
        ping, xfer, rssi = np.zeros(n), np.zeros(n), np.zeros(n)
        prev, idx = -1, 0
        for i, s in enumerate(nearest):
            pool = self.pools[self.names[s]]
            if s != prev:                          # entering a new spot's area: random start in its recording
                idx = int(rng.integers(len(pool["xfer"])))
                prev = s
            j = idx % len(pool["xfer"])
            ping[i], xfer[i], rssi[i] = pool["ping"][j], pool["xfer"][j], pool["rssi"][j]
            idx += 1
        return {"ping": ping, "xfer": xfer, "rssi": rssi, "pos": pos}

    def _obs(self):
        slack = float(np.clip(1.0 - self.ewma_offload, -1.0, 1.0))
        stale = min(self.since_offload / STALE_STEPS, 1.0)
        f = [self.ping_rtt, self.ewma_ping, self.ewma_loss, self.last_offload, stale, slack]
        if "rssi" in self.obs_mode:
            f.append((self.ep["rssi"][self.t] + 60.0) / 30.0)       # -90..-30 dBm -> -1..1
        if "posenc" in self.obs_mode:
            xy = (self.ep["pos"][self.t] + self.noise[self.t] - self.ep.get("base", 0.0)) / self.arena
            f += [xy[0], xy[1]]
            for fr in POS_FREQS:
                a = 2 * math.pi * fr * xy
                f += [math.sin(a[0]), math.cos(a[0]), math.sin(a[1]), math.cos(a[1])]
        return np.array(f, dtype=np.float32)

    def _ping(self):
        rtt = self.ep["ping"][self.t]
        self.ping_rtt = self._norm(rtt)
        self.ewma_ping = self._ewma(self.ewma_ping, self.ping_rtt)
        self.ewma_loss = self._ewma(self.ewma_loss, float(math.isinf(rtt)))

    # ------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        if self.loops is None and self.world == "random":
            w = World(rng)
            pos = w.patrol(self.steps, rng)
            ping, xfer, rssi = w.sample(pos)
            self.ep = {"ping": ping, "xfer": xfer, "rssi": rssi, "pos": pos, "base": w.base}
        elif self.loops is None:
            self.ep = self._make_train_episode(rng)
        else:
            self.ep = self.loops[self.episode_i % len(self.loops)]
            self.episode_i += 1
        n = len(self.ep["xfer"])
        self.n = n
        # Position error: a fixed offset per episode plus small per-tick jitter.
        if self.pos_noise_m > 0:
            self.noise = rng.normal(0, self.pos_noise_m, 2) + rng.normal(0, self.pos_noise_m / 3, (n, 2))
        else:
            self.noise = np.zeros((n, 2))
        self.t = 0
        self.ewma_ping = self._norm(4.0)       # optimistic start, as in Stage 1
        self.ewma_loss = 0.0
        self.last_offload = 0.5
        self.ewma_offload = 0.5
        self.since_offload = STALE_STEPS
        self._ping()
        return self._obs(), {}

    def offload_latency(self, t=None):
        return self.overhead + self.ep["xfer"][self.t if t is None else t]

    def step(self, action):
        rng = self.np_random
        if action == OFFLOAD:
            latency = self.offload_latency()
            correct = rng.random() < self.cfg["edge"]["accuracy"]
            self.last_offload = self._norm(latency)
            self.ewma_offload = self._ewma(self.ewma_offload, self.last_offload)
            self.ewma_loss = self._ewma(self.ewma_loss, float(math.isinf(latency)))
            self.since_offload = 0
        else:
            on = self.cfg["onboard"]
            latency = max(rng.normal(on["latency_mean_ms"], on["latency_std_ms"]), 1.0)
            correct = rng.random() < on["accuracy"]
            self.since_offload += 1
        hit = latency <= self.deadline
        r = self.cfg["reward"]
        reward = (r["hit_correct"] if correct else r["hit_wrong"]) if hit else r["miss"]
        info = {"t": self.t, "latency_ms": latency, "hit": hit, "correct": bool(correct),
                "offload": action == OFFLOAD, "xfer_ms": self.ep["xfer"][self.t]}
        self.t += 1
        truncated = self.t >= self.n
        if not truncated:
            self._ping()
        return (self._obs() if not truncated else np.zeros(self.observation_space.shape, np.float32),
                float(reward), False, truncated, info)
