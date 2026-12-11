"""Baselines. Each maps an observation to an action."""

import numpy as np

from offload.env import OFFLOAD, ONBOARD, STALE_STEPS
from offload.link import LinkModel


def always_offload(obs):
    return OFFLOAD


def always_onboard(obs):
    return ONBOARD


class Oracle:
    """Upper bound: cheats by reading the true link quality q and congestion state from the env.

    It knows q but not the dice roll (jitter, which packets get lost), so it
    picks the action with the higher *expected* reward. No real policy, which
    only sees pings, can do better on average.
    """

    def __init__(self, cfg, grid_points=201, samples=4000, seed=0):
        self.env = None
        link = LinkModel(cfg["link"], cfg["edge"])
        rng = np.random.default_rng(seed)
        deadline = cfg["episode"]["deadline_ms"]
        r = cfg["reward"]
        on = cfg["onboard"]

        def expected(p_hit, acc):
            return p_hit * (acc * r["hit_correct"] + (1 - acc) * r["hit_wrong"]) + (1 - p_hit) * r["miss"]

        on_lat = np.maximum(rng.normal(on["latency_mean_ms"], on["latency_std_ms"], samples), 1.0)
        onboard_value = expected(np.mean(on_lat <= deadline), on["accuracy"])

        # Precompute, for each q on a grid and each congestion state, whether offloading is worth it.
        self.q_grid = np.linspace(0.0, 1.0, grid_points)
        self.offload_better = {}
        for congested, bw in [(False, 1.0), (True, cfg["congestion"]["bandwidth_factor"])]:
            p_hit = np.array([
                np.mean([link.offload_latency(q, rng, bw) <= deadline for _ in range(samples)])
                for q in self.q_grid
            ])
            self.offload_better[congested] = expected(p_hit, cfg["edge"]["accuracy"]) > onboard_value

    def bind(self, env):
        self.env = env

    def __call__(self, obs):
        q = self.env.q_trace[self.env.t]
        congested = bool(self.env.congested[self.env.t])
        i = int(np.argmin(np.abs(self.q_grid - q)))
        return OFFLOAD if self.offload_better[congested][i] else ONBOARD


class ThresholdRule:
    """Hand-written rule: offload if a ping feature is below a threshold.

    feature is an observation index (0 = latest ping RTT, 1 = smoothed ping RTT),
    in units of the deadline. The threshold is tuned on training scenarios.
    """

    def __init__(self, feature, threshold):
        self.feature = feature
        self.threshold = threshold

    def __call__(self, obs):
        return OFFLOAD if obs[self.feature] < self.threshold else ONBOARD


class ProbeRule:
    """Stronger hand-written rule that also watches the last real offload.

    Offload only if the ping looks good AND the last offload was fast enough.
    If the last offload was slow, stay onboard, but re-test with one offload
    after probe_after ticks, since the slowdown may have passed.
    """

    def __init__(self, ping_thr, offload_thr, probe_after):
        self.ping_thr = ping_thr
        self.offload_thr = offload_thr
        self.probe_after = probe_after

    def __call__(self, obs):
        if obs[0] >= self.ping_thr:
            return ONBOARD
        if obs[3] < self.offload_thr:
            return OFFLOAD
        return OFFLOAD if obs[4] * STALE_STEPS >= self.probe_after else ONBOARD
