"""WiFi link model: link-quality traces and latency/loss sampling."""

import math

import numpy as np


class LinkModel:
    """Maps link quality q in [0, 1] to latency and loss for pings and frames."""

    def __init__(self, link_cfg, edge_cfg):
        self.c = link_cfg
        self.edge = edge_cfg
        self.n_packets = math.ceil(link_cfg["frame_bytes"] / link_cfg["packet_bytes"])

    def bandwidth_bps(self, q):
        c = self.c
        mbps = max(c["bandwidth_max_mbps"] * q ** c["bandwidth_exponent"], c["bandwidth_min_mbps"])
        return mbps * 1e6

    def rtt_ms(self, q):
        return self.c["rtt_min_ms"] + self.c["rtt_extra_ms"] * (1.0 - q) ** 2

    def loss_prob(self, q):
        return self.c["loss_max"] * (1.0 - q) ** self.c["loss_exponent"]

    def _jitter(self, rng):
        return rng.lognormal(0.0, self.c["jitter_sigma"])

    def ping(self, q, rng, extra_ms=0.0):
        """One small heartbeat packet. Returns RTT in ms, or inf if lost."""
        if rng.random() < self.loss_prob(q):
            return math.inf
        return (self.rtt_ms(q) + extra_ms) * self._jitter(rng)

    def offload_latency(self, q, rng, bw_factor=1.0):
        """End-to-end time to get an edge result for one frame, or inf if the frame is lost.

        Packets are sent over UDP; lost packets are resent after a timeout, up to
        max_retries rounds. bw_factor scales bandwidth (below 1 during congestion).
        """
        c = self.c
        p = self.loss_prob(q)
        pkt_tx_ms = c["packet_bytes"] * 8 / (self.bandwidth_bps(q) * bw_factor) * 1000
        network = self.n_packets * pkt_tx_ms + self.rtt_ms(q)
        missing = rng.binomial(self.n_packets, p)
        for _ in range(c["max_retries"]):
            if missing == 0:
                break
            network += c["retx_timeout_ms"] + missing * pkt_tx_ms
            missing = rng.binomial(missing, p)
        if missing > 0:
            return math.inf
        return self.edge["capture_encode_ms"] + self.edge["inference_ms"] + network * self._jitter(rng)


def make_trace(scenario, steps, scen_cfg, rng, q_level=None):
    """Link quality per timestep for one episode."""
    s = scen_cfg[scenario]
    if scenario == "good":
        q = rng.normal(s["q_mean"], s["q_std"], steps)
    elif scenario == "degrading":
        q = np.linspace(s["q_start"], s["q_end"], steps) + rng.normal(0, s["noise"], steps)
    elif scenario == "intermittent":
        good = np.empty(steps, dtype=bool)
        state = True
        for t in range(steps):
            good[t] = state
            flip = s["p_good_to_bad"] if state else s["p_bad_to_good"]
            if rng.random() < flip:
                state = not state
        q = np.where(good, s["q_good"], s["q_bad"]) + rng.normal(0, s["noise"], steps)
    elif scenario == "random_walk":
        q = np.empty(steps)
        q[0] = rng.uniform(0.05, 1.0)
        for t in range(1, steps):
            q[t] = np.clip(q[t - 1] + rng.normal(0, s["step_std"]), 0.0, 1.0)
    elif scenario == "constant":
        if q_level is None:
            raise ValueError("constant scenario needs q_level")
        q = q_level + rng.normal(0, s["noise"], steps)
    else:
        raise ValueError(f"unknown scenario {scenario!r}")
    return np.clip(q, 0.0, 1.0)


def make_congestion_trace(steps, cong_cfg, rng):
    """True where bandwidth has dropped for reasons the link quality q doesn't show.

    Two-state Markov chain: a drop starts with p_start per tick and ends with
    p_end per tick (mean length 1 / p_end ticks).
    """
    congested = np.zeros(steps, dtype=bool)
    if cong_cfg["p_start"] <= 0:
        return congested
    state = False
    for t in range(steps):
        flip = cong_cfg["p_end"] if state else cong_cfg["p_start"]
        if rng.random() < flip:
            state = not state
        congested[t] = state
    return congested
