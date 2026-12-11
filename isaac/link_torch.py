"""Batched (torch) port of offload/link.py, plus the position-dependent radio map.

The latency/loss formulas match offload.link.LinkModel exactly; only the link
quality q now comes from the drone's position instead of a synthetic trace.
"""

import math

import torch


class TorchLinkModel:
    """Maps link quality q in [0, 1] to latency and loss, for a batch of drones."""

    def __init__(self, link_cfg, edge_cfg, device):
        self.c = link_cfg
        self.edge = edge_cfg
        self.device = device
        self.n_packets = math.ceil(link_cfg["frame_bytes"] / link_cfg["packet_bytes"])

    def bandwidth_bps(self, q):
        c = self.c
        mbps = torch.clamp(c["bandwidth_max_mbps"] * q ** c["bandwidth_exponent"], min=c["bandwidth_min_mbps"])
        return mbps * 1e6

    def rtt_ms(self, q):
        return self.c["rtt_min_ms"] + self.c["rtt_extra_ms"] * (1.0 - q) ** 2

    def loss_prob(self, q):
        return self.c["loss_max"] * (1.0 - q) ** self.c["loss_exponent"]

    def _jitter(self, n):
        return torch.exp(torch.randn(n, device=self.device) * self.c["jitter_sigma"])

    def ping(self, q, extra_ms):
        """One heartbeat packet per drone. Returns RTT in ms, inf where lost."""
        lost = torch.rand_like(q) < self.loss_prob(q)
        rtt = (self.rtt_ms(q) + extra_ms) * self._jitter(q.shape[0])
        return torch.where(lost, torch.full_like(rtt, math.inf), rtt)

    def offload_latency(self, q, bw_factor):
        """End-to-end edge result time per drone, inf where the frame is lost."""
        c = self.c
        p = self.loss_prob(q)
        pkt_tx_ms = c["packet_bytes"] * 8 / (self.bandwidth_bps(q) * bw_factor) * 1000
        network = self.n_packets * pkt_tx_ms + self.rtt_ms(q)
        missing = torch.distributions.Binomial(self.n_packets, probs=p).sample()
        for _ in range(c["max_retries"]):
            resend = missing > 0
            network = network + resend * (c["retx_timeout_ms"] + missing * pkt_tx_ms)
            missing = torch.distributions.Binomial(missing, probs=p).sample()
        latency = self.edge["capture_encode_ms"] + self.edge["inference_ms"] + network * self._jitter(q.shape[0])
        return torch.where(missing > 0, torch.full_like(latency, math.inf), latency)


class RadioMap:
    """Link quality from position: distance to the base station plus wall occlusion.

    q = (1 - (d / range)^exponent) * wall_factor^(walls crossed) + noise.
    Walls are axis-aligned rectangles in the xy-plane, taller than the flight
    altitude, so occlusion is a 2D segment-vs-rectangle test.
    """

    def __init__(self, cfg, device):
        self.base = torch.tensor(cfg["base_xy"], device=device, dtype=torch.float32)
        self.range = cfg["range_m"]
        self.exponent = cfg["exponent"]
        self.wall_factor = cfg["wall_factor"]
        self.noise = cfg["noise"]
        # (n_walls, 4): xmin, xmax, ymin, ymax
        self.walls = torch.tensor(cfg["walls"], device=device, dtype=torch.float32)
        # (n_zones, 3): x, y, radius
        self.zones = torch.tensor(cfg.get("interference_zones", []), device=device, dtype=torch.float32).view(-1, 3)
        self.zone_factor = cfg.get("zone_bandwidth_factor", 1.0)

    def walls_crossed(self, xy):
        """Number of walls the straight line from the base to each drone passes through."""
        p0 = self.base.expand_as(xy)
        d = xy - p0                                           # (N, 2)
        eps = 1e-9
        inv = 1.0 / torch.where(d.abs() < eps, torch.full_like(d, eps), d)
        # slab test, broadcast over walls: (N, W)
        tx1 = (self.walls[None, :, 0] - p0[:, None, 0]) * inv[:, None, 0]
        tx2 = (self.walls[None, :, 1] - p0[:, None, 0]) * inv[:, None, 0]
        ty1 = (self.walls[None, :, 2] - p0[:, None, 1]) * inv[:, None, 1]
        ty2 = (self.walls[None, :, 3] - p0[:, None, 1]) * inv[:, None, 1]
        t_enter = torch.maximum(torch.minimum(tx1, tx2), torch.minimum(ty1, ty2))
        t_exit = torch.minimum(torch.maximum(tx1, tx2), torch.maximum(ty1, ty2))
        hit = (t_enter <= t_exit) & (t_exit >= 0.0) & (t_enter <= 1.0)
        return hit.sum(dim=1)

    def base_xy(self, n):
        return self.base.expand(n, 2)

    def in_zone(self, xy):
        """True where the drone is inside an interference zone."""
        if self.zones.numel() == 0:
            return torch.zeros(xy.shape[0], dtype=torch.bool, device=xy.device)
        d = torch.linalg.norm(xy[:, None, :] - self.zones[None, :, :2], dim=2)
        return (d < self.zones[None, :, 2]).any(dim=1)

    def quality(self, xy, noisy=True):
        dist = torch.linalg.norm(xy - self.base, dim=1)
        q = torch.clamp(1.0 - (dist / self.range) ** self.exponent, min=0.0)
        q = q * self.wall_factor ** self.walls_crossed(xy).float()
        if noisy:
            q = q + torch.randn_like(q) * self.noise
        return torch.clamp(q, 0.0, 1.0)


class TraceRadio:
    """Link replayed from the ESP32 recordings (offload/traces.py), batched.

    Each drone gets the link of the nearest mapped spot: the next tick of that
    spot's recording, starting at a random point whenever it enters the spot's
    area (block bootstrap, so real bursts and slow spells keep their timing).
    in_zone() marks spots where the recording says offloading loses on
    average, i.e. the map a "map rule" may use. walls_crossed() is geometric,
    for statistics only.
    """

    def __init__(self, cfg, full_cfg, device):
        from offload.traces import map_pools, spots
        self.device = device
        pools, xy = map_pools(), spots()
        self.names = list(pools)
        off = torch.tensor(cfg["spot_offset"], dtype=torch.float32)
        self.spot_xy = (torch.tensor([xy[s] for s in self.names], dtype=torch.float32) + off).to(device)
        cat = lambda k: torch.tensor([v for s in self.names for v in pools[s][k]], dtype=torch.float32, device=device)
        self.ping, self.xfer, self.rssi = cat("ping"), cat("xfer"), cat("rssi")
        lens = torch.tensor([len(pools[s]["xfer"]) for s in self.names], device=device)
        self.length = lens
        self.start = torch.cumsum(lens, 0) - lens
        self.geom = RadioMap({**cfg, "range_m": 1.0, "exponent": 1.0, "wall_factor": 1.0, "noise": 0.0}, device)
        self.zone_factor = 1.0

        # which spots are "bad" for offloading, from the recordings and the deadline
        e, r, on = full_cfg["edge"], full_cfg["reward"], full_cfg["onboard"]
        d = full_cfg["episode"]["deadline_ms"]
        overhead = e["capture_encode_ms"] + e["inference_ms"]
        v = lambda p, acc: p * (acc * r["hit_correct"] + (1 - acc) * r["hit_wrong"]) + (1 - p) * r["miss"]
        on_lat = torch.clamp(torch.randn(20000) * on["latency_std_ms"] + on["latency_mean_ms"], min=1.0)
        v_on = v((on_lat <= d).float().mean(), on["accuracy"])
        self.bad = torch.tensor([bool(v(float((overhead + torch.tensor(pools[s]["xfer"]) <= d).float().mean()),
                                         e["accuracy"]) <= v_on) for s in self.names], device=device)
        self.cur = None
        self.ptr = None

    def nearest(self, xy):
        return torch.cdist(xy, self.spot_xy).argmin(dim=1)

    def base_xy(self, n):
        return self.geom.base.expand(n, 2)

    def reset(self, env_ids, n):
        if self.cur is None:
            self.cur = torch.full((n,), -1, dtype=torch.long, device=self.device)
            self.ptr = torch.zeros(n, dtype=torch.long, device=self.device)
        self.cur[env_ids] = -1

    def step(self, xy):
        """Advance every drone one tick. Returns ping_ms, xfer_ms, rssi (inf = lost / failed)."""
        if self.cur is None:
            self.reset(slice(None), xy.shape[0])
        s = self.nearest(xy)
        moved = s != self.cur
        rand = (torch.rand(xy.shape[0], device=self.device) * self.length[s]).long()
        local = torch.where(moved, rand, (self.ptr - self.start[s] + 1) % self.length[s])
        self.ptr = self.start[s] + local
        self.cur = s
        return self.ping[self.ptr], self.xfer[self.ptr], self.rssi[self.ptr]

    def in_zone(self, xy):
        return self.bad[self.nearest(xy)]

    def walls_crossed(self, xy):
        return self.geom.walls_crossed(xy)


class SynthRadio:
    """Generated worlds (batched torch port of offload/synth_link.World).

    Every drone gets its own random world at reset: size 8-25 m, base station,
    0-6 walls, smooth bumps and 1-4 special areas (slow, hidden, bursty, dead,
    good), plus network-wide slow spells in 40% of worlds. Each tick produces
    ping, 12 KB transfer time and RSSI with the statistics fitted to the ESP32
    recordings. Same formulas and parameter ranges as synth_link.py.

    in_zone() marks positions where, by the world's static map (ignoring spikes
    and slow spells), offloading loses on average: what a surveyed-map rule knows.
    """

    KINDS = ("slow", "hidden", "bursty", "dead", "good")
    MAX_WALLS, MAX_BUMPS, MAX_AREAS = 6, 6, 4

    def __init__(self, cfg, full_cfg, device):
        self.dev = device
        self.cfg = cfg
        self.zone_factor = 1.0
        e, r, on = full_cfg["edge"], full_cfg["reward"], full_cfg["onboard"]
        self.deadline = full_cfg["episode"]["deadline_ms"]
        self.overhead = e["capture_encode_ms"] + e["inference_ms"]
        self.acc = e["accuracy"]
        self.r = r
        on_lat = torch.clamp(torch.randn(20000) * on["latency_std_ms"] + on["latency_mean_ms"], min=1.0)
        self.v_on = float(self._value((on_lat <= self.deadline).float().mean(), on["accuracy"]))
        self.n = None
        # optional restrictions (isaac/synth_real.yaml): allowed area kinds, slow-spell share, world size
        self.kinds = torch.tensor([self.KINDS.index(k) for k in cfg.get("kinds", self.KINDS)], device=device)
        self.cong_prob = cfg.get("congestion_prob", 0.4)
        self.size_rng = cfg.get("size_m", [8.0, 25.0])

    def _value(self, p, acc):
        r = self.r
        return p * (acc * r["hit_correct"] + (1 - acc) * r["hit_wrong"]) + (1 - p) * r["miss"]

    def _u(self, m, lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(m, *shape, device=self.dev)

    def _alloc(self, n):
        z = lambda *s: torch.zeros(n, *s, device=self.dev)
        self.n = n
        self.size, self.base, self.c0, self.c1 = z(), z(2), z(), z()
        self.walls, self.wall_ok, self.wall_cost = z(self.MAX_WALLS, 4), z(self.MAX_WALLS), z()
        self.bumps = z(self.MAX_BUMPS, 4)
        self.area_xy, self.area_r, self.area_amt = z(self.MAX_AREAS, 2), z(self.MAX_AREAS) + 1.0, z(self.MAX_AREAS)
        self.area_kind = torch.full((n, self.MAX_AREAS), -1, dtype=torch.long, device=self.dev)
        for k in ("lsd", "slow0", "spike", "rssi_a", "rssi_b", "rssi_rho", "ping_lsd", "cong", "p_on", "p_off",
                  "cong_amt", "ar", "rn", "cong_on"):
            setattr(self, k, z())

    def reset(self, env_ids, n):
        """New random worlds for env_ids."""
        if self.n is None:
            self._alloc(n)
        ids = torch.as_tensor(env_ids if not isinstance(env_ids, slice) else torch.arange(n), device=self.dev)
        m = len(ids)
        u = lambda lo, hi, *s: self._u(m, lo, hi, *s)
        L = u(*self.size_rng)
        self.size[ids] = L
        self.base[ids] = u(0, 1, 2) * L[:, None]
        self.c0[ids] = u(2.05, 2.5)
        self.c1[ids] = u(0.05, 0.16) * 12 / L
        # walls: axis-aligned segments, random count 0-6
        nw = torch.randint(0, self.MAX_WALLS + 1, (m,), device=self.dev)
        a = u(0, 1, self.MAX_WALLS, 2) * L[:, None, None]
        horiz = torch.rand(m, self.MAX_WALLS, device=self.dev) < 0.5
        ln = 2 + torch.rand(m, self.MAX_WALLS, device=self.dev) * (0.6 * L[:, None] - 2)
        b = a.clone()
        b[..., 0] += torch.where(horiz, ln, 0.0)
        b[..., 1] += torch.where(horiz, 0.0, ln)
        self.walls[ids] = torch.cat([a, b], dim=2)
        self.wall_ok[ids] = (torch.arange(self.MAX_WALLS, device=self.dev)[None] < nw[:, None]).float()
        self.wall_cost[ids] = u(0.0, 0.35)
        # bumps: 2-6 smooth gaussian patches (unused ones get amplitude 0)
        nb = torch.randint(2, self.MAX_BUMPS + 1, (m,), device=self.dev)
        bx = torch.cat([u(0, 1, self.MAX_BUMPS, 2) * L[:, None, None], u(1, 4, self.MAX_BUMPS, 1),
                        torch.randn(m, self.MAX_BUMPS, 1, device=self.dev) * 0.35], dim=2)
        bx[..., 3] *= (torch.arange(self.MAX_BUMPS, device=self.dev)[None] < nb[:, None]).float()
        self.bumps[ids] = bx
        # special areas: 1-4, random kind
        na = torch.randint(1, self.MAX_AREAS + 1, (m,), device=self.dev)
        kind = self.kinds[torch.randint(0, len(self.kinds), (m, self.MAX_AREAS), device=self.dev)]
        kind = torch.where(torch.arange(self.MAX_AREAS, device=self.dev)[None] < na[:, None], kind, -1)
        self.area_kind[ids] = kind
        self.area_xy[ids] = u(0, 1, self.MAX_AREAS, 2) * L[:, None, None]
        self.area_r[ids] = u(1, 3.5, self.MAX_AREAS)
        amts = torch.stack([u(0.7, 1.6, self.MAX_AREAS), torch.log(u(2, 5, self.MAX_AREAS)),
                            u(0.03, 0.15, self.MAX_AREAS), u(0.05, 0.3, self.MAX_AREAS),
                            u(0.3, 0.8, self.MAX_AREAS)], dim=2)                    # (m, A, 5)
        self.area_amt[ids] = torch.gather(amts, 2, kind.clamp(min=0)[..., None]).squeeze(2)
        self.lsd[ids] = u(0.2, 0.5)
        self.slow0[ids] = u(0.0, 0.15)
        self.spike[ids] = u(0.0, 0.02)
        self.rssi_a[ids] = -10.3 + 5.0 * torch.randn(m, device=self.dev)
        self.rssi_b[ids] = -19.0 + 2.5 * torch.randn(m, device=self.dev)
        self.rssi_rho[ids] = u(0.0, 0.5)
        self.ping_lsd[ids] = u(0.3, 0.7)
        self.cong[ids] = (torch.rand(m, device=self.dev) < self.cong_prob).float()
        self.p_on[ids], self.p_off[ids], self.cong_amt[ids] = u(0.002, 0.02), u(0.03, 0.2), torch.log(u(1.5, 4))
        self.ar[ids] = 0.0
        self.rn[ids] = 0.0
        self.cong_on[ids] = 0.0

    def new_patrols(self, env_ids, k):
        """A closed loop through k random waypoints inside each drone's world."""
        ids = torch.as_tensor(env_ids, device=self.dev)
        return torch.rand(len(ids), k, 2, device=self.dev) * self.size[ids, None, None]

    def base_xy(self, n):
        return self.base

    # ------------------------------------------------------------ static map
    def walls_crossed(self, xy):
        p, rr = self.base, xy - self.base                                   # (N, 2)
        q, s = self.walls[..., :2], self.walls[..., 2:] - self.walls[..., :2]   # (N, W, 2)
        cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        rxs = cross(rr[:, None, :], s)
        qp = q - p[:, None, :]
        safe = torch.where(rxs.abs() > 1e-9, rxs, torch.ones_like(rxs))
        t = cross(qp, s) / safe
        u = cross(qp, rr[:, None, :]) / safe
        hit = (rxs.abs() > 1e-9) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
        return (hit.float() * self.wall_ok).sum(dim=1)

    def fields(self, xy):
        d = torch.linalg.norm(xy - self.base, dim=1)
        lm = self.c0 + self.c1 * d + self.wall_cost * self.walls_crossed(xy)
        bx = self.bumps
        lm = lm + (bx[..., 3] * torch.exp(-((xy[:, None] - bx[..., :2]) ** 2).sum(2) / (2 * bx[..., 2] ** 2))).sum(1)
        w = torch.clamp(1.5 - torch.linalg.norm(xy[:, None] - self.area_xy, dim=2) / self.area_r, 0, 1)   # (N, A)
        k, amt = self.area_kind, self.area_amt
        on = lambda i: (k == i).float() * w
        lm = lm + (on(0) * amt).sum(1) - (on(4) * amt).sum(1) + (on(3) * 1.5).sum(1)
        hidden = (on(1) * amt).sum(1)
        burst = (on(2) * amt).sum(1)
        fail = (on(3) * amt).sum(1)
        return lm, hidden, burst, fail

    def in_zone(self, xy):
        lm, hidden, _, fail = self.fields(xy)
        budget = torch.log(torch.tensor(max(self.deadline - self.overhead, 1e-3), device=self.dev))
        p_hit = 0.5 * (1 + torch.erf((budget - lm - hidden) / (self.lsd * math.sqrt(2)))) * (1 - fail.clamp(max=1))
        return self._value(p_hit, self.acc) <= self.v_on

    # ------------------------------------------------------------ per tick
    def step(self, xy):
        n, dev = xy.shape[0], self.dev
        lm, hidden, burst, fail = self.fields(xy)
        frac = torch.clamp(self.slow0 + 0.25 * (lm - 2.4), 0.0, 0.6)
        self.ar = 0.95 * self.ar + math.sqrt(1 - 0.95 ** 2) * torch.randn(n, device=dev)
        noise = self.lsd * (torch.sqrt(frac) * self.ar + torch.sqrt(1 - frac) * torch.randn(n, device=dev))
        flip_on = torch.rand(n, device=dev) < self.p_on
        stay_on = torch.rand(n, device=dev) > self.p_off
        self.cong_on = torch.where(self.cong_on > 0, stay_on.float(), flip_on.float()) * self.cong
        lx = lm + hidden + self.cong_amt * self.cong_on + noise
        lx = lx + (torch.rand(n, device=dev) < self.spike).float() * torch.log(2 + 4 * torch.rand(n, device=dev))
        lx = lx + (torch.rand(n, device=dev) < burst).float() * torch.log(3 + 12 * torch.rand(n, device=dev))
        xfer = torch.exp(lx)
        xfer = torch.where(torch.rand(n, device=dev) < fail, torch.full_like(xfer, math.inf), xfer)
        self.rn = 0.85 * self.rn + 2.3 * math.sqrt(1 - 0.85 ** 2) * torch.randn(n, device=dev)
        z = noise / self.lsd
        rn = torch.sqrt(1 - self.rssi_rho ** 2) * self.rn - self.rssi_rho * 2.3 * z
        rssi = torch.clamp(self.rssi_a + self.rssi_b * lm + rn, -95, -25).round()
        ping = torch.exp(math.log(2.9) + self.ping_lsd * torch.randn(n, device=dev))
        ping = ping * torch.where(torch.rand(n, device=dev) < 0.003, 3 + 7 * torch.rand(n, device=dev), 1.0)
        return ping, xfer, rssi


def oracle_table(link, cfg, bw_factors, grid_points=201, samples=4000):
    """For each q on a grid and each bandwidth factor, is offloading worth it in expectation?

    Same construction as offload.baselines.Oracle. Returns (q_grid, better) with
    better of shape (len(bw_factors), grid_points).
    """
    device = link.device
    deadline = cfg["episode"]["deadline_ms"]
    r, on = cfg["reward"], cfg["onboard"]

    def expected(p_hit, acc):
        return p_hit * (acc * r["hit_correct"] + (1 - acc) * r["hit_wrong"]) + (1 - p_hit) * r["miss"]

    on_lat = torch.clamp(torch.randn(samples, device=device) * on["latency_std_ms"] + on["latency_mean_ms"], min=1.0)
    onboard_value = expected((on_lat <= deadline).float().mean(), on["accuracy"])

    q_grid = torch.linspace(0.0, 1.0, grid_points, device=device)
    q_rep = q_grid.repeat_interleave(samples)
    better = []
    for bw in bw_factors:
        hits = (link.offload_latency(q_rep, bw) <= deadline).float().view(grid_points, samples)
        better.append(expected(hits.mean(dim=1), cfg["edge"]["accuracy"]) > onboard_value)
    return q_grid, torch.stack(better)
