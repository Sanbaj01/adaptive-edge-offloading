"""Gymnasium environment for the per-timestep onboard-vs-offload decision."""

import copy
import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from offload.link import LinkModel, make_congestion_trace, make_trace

ONBOARD, OFFLOAD = 0, 1

# Latencies in the observation are divided by the deadline and capped here;
# a lost packet or frame is reported as the cap.
LAT_CAP = 2.0
STALE_STEPS = 50


class OffloadEnv(gym.Env):
    """One step = one 100 ms control tick.

    Before each decision the drone has sent a heartbeat ping, so it knows the
    current ping RTT and running estimates of latency and loss. It only learns
    the true frame latency when it actually offloads.

    Observation (all roughly in [0, 2]):
        0 ping_rtt          latest ping RTT / deadline (cap if lost)
        1 ewma_ping_rtt     smoothed ping RTT / deadline
        2 ewma_loss         smoothed loss rate over pings and frames
        3 last_offload_lat  latency of the most recent offload / deadline (cap if lost)
        4 staleness         steps since last offload / 50, capped at 1
        5 slack             1 - smoothed offload latency / deadline, in [-1, 1]

    Actions: 0 = run onboard, 1 = offload to edge.
    """

    metadata = {"render_modes": []}

    def __init__(self, cfg, scenario="train_mix", q_level=None):
        super().__init__()
        self.base_cfg = cfg
        self.cfg = cfg  # per-episode config; differs from base_cfg when randomizing
        self.scenario = scenario
        self.q_level = q_level
        self.steps = cfg["episode"]["steps"]
        self.deadline = cfg["episode"]["deadline_ms"]
        self.alpha = cfg["observation"]["ewma_alpha"]
        self.base_link = LinkModel(cfg["link"], cfg["edge"])
        self.link = self.base_link
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0, -1], dtype=np.float32),
            high=np.array([LAT_CAP, LAT_CAP, 1, LAT_CAP, 1, 1], dtype=np.float32),
        )
        self.action_space = spaces.Discrete(2)

    def _norm(self, ms):
        return LAT_CAP if math.isinf(ms) else min(ms / self.deadline, LAT_CAP)

    def _ewma(self, old, new):
        return (1 - self.alpha) * old + self.alpha * new

    def _ping(self):
        extra = self.cfg["congestion"]["ping_extra_ms"] if self.congested[self.t] else 0.0
        rtt = self.link.ping(self.q_trace[self.t], self.np_random, extra)
        self.ping_rtt = self._norm(rtt)
        self.ewma_ping = self._ewma(self.ewma_ping, self.ping_rtt)
        self.ewma_loss = self._ewma(self.ewma_loss, float(math.isinf(rtt)))

    def _obs(self):
        slack = float(np.clip(1.0 - self.ewma_offload, -1.0, 1.0))
        stale = min(self.since_offload / STALE_STEPS, 1.0)
        return np.array(
            [self.ping_rtt, self.ewma_ping, self.ewma_loss, self.last_offload, stale, slack],
            dtype=np.float32,
        )

    def _randomized_cfg(self):
        """Copy of the base config with each 'randomize' key drawn uniformly from its range."""
        cfg = copy.deepcopy(self.base_cfg)
        for key, (lo, hi) in self.base_cfg["randomize"].items():
            *parents, leaf = key.split(".")
            node = cfg
            for k in parents:
                node = node[k]
            node[leaf] = float(self.np_random.uniform(lo, hi))
        return cfg

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if self.base_cfg.get("randomize"):
            self.cfg = self._randomized_cfg()
            self.link = LinkModel(self.cfg["link"], self.cfg["edge"])
        scenario = options.get("scenario", self.scenario)
        q_level = options.get("q_level", self.q_level)
        if scenario == "train_mix":
            scenario = str(self.np_random.choice(self.cfg["scenarios"]["train_mix"]))
        self.active_scenario = scenario
        self.q_trace = make_trace(scenario, self.steps, self.cfg["scenarios"], self.np_random, q_level)
        self.congested = make_congestion_trace(self.steps, self.cfg["congestion"], self.np_random)
        self.t = 0
        # Start from an optimistic, uninformed guess: the nominal link at q=1.
        # Uses the base config so a randomized episode's true settings don't leak in.
        nominal = self._norm(self.base_link.rtt_ms(1.0))
        self.ewma_ping = nominal
        self.ewma_loss = 0.0
        self.last_offload = 0.5
        self.ewma_offload = 0.5
        self.since_offload = STALE_STEPS
        self._ping()
        return self._obs(), {"scenario": scenario}

    def step(self, action):
        q = float(self.q_trace[self.t])
        congested = bool(self.congested[self.t])
        rng = self.np_random
        if action == OFFLOAD:
            bw = self.cfg["congestion"]["bandwidth_factor"] if congested else 1.0
            latency = self.link.offload_latency(q, rng, bw)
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

        self.t += 1
        truncated = self.t >= self.steps
        if not truncated:
            self._ping()
        info = {"q": q, "congested": congested, "latency_ms": latency, "hit": hit, "correct": bool(correct),
                "offload": action == OFFLOAD}
        return self._obs(), float(reward), False, truncated, info
