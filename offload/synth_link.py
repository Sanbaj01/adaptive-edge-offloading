"""Random worlds with a WiFi link model fitted to the ESP32 recordings.

Each world has a random size, base station, walls, smooth spatial variation
and 1-4 special areas of different kinds. At every tick the drone gets a
ping, a 12 KB transfer time and an RSSI, generated with the statistics
measured in the recordings (fits from 13 spots, 2026-11-15):

    typical transfer   log m = c0 + c1 * distance + walls + bumps   (real: 2.22 + 0.148 d, R2 0.83)
    per-tick spread    log-sd 0.2-0.5 (real 0.21-0.50)
    slow spells        AR(1) part, larger where the link is worse (real lag-1 autocorr 0-0.43)
    spikes             rare transfers several times slower (real 0-2.3% above 3x typical)
    RSSI               -10.3 - 19.0 * log m  +/- slow noise sd ~2.3 dB (real corr with log m -0.82)
    ping               ~2.9 ms lognormal, unrelated to the link (real corr 0.04)

Area kinds (several are beyond the recordings and are marked so):
    slow          typical transfer much higher, visible in RSSI (like the patio)
    hidden        transfer 2-5x slower, RSSI and ping unchanged (not recorded)
    bursty        frequent large spikes (stronger than recorded)
    dead          very slow plus failed transfers (not recorded: no failures were seen)
    good          better than the distance suggests
Plus, in some worlds, network-wide slow spells invisible to RSSI and ping
(another device streaming; not recorded).
"""

import numpy as np

KINDS = ("slow", "hidden", "bursty", "dead", "good")


def _walls_crossed(base, pts, walls):
    """Number of wall segments crossed by the line base -> each point. walls: (W, 4) x0, y0, x1, y1."""
    if len(walls) == 0:
        return np.zeros(len(pts))
    p, r = base, pts - base                                  # (N, 2)
    q, s = walls[:, :2], walls[:, 2:] - walls[:, :2]         # (W, 2)
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    rxs = cross(r[:, None, :], s[None, :, :])                # (N, W)
    qp = q[None, :, :] - p
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cross(qp, s[None]) / rxs
        u = cross(qp, r[:, None, :]) / rxs
    hit = (np.abs(rxs) > 1e-9) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    return hit.sum(axis=1)


class World:
    """One random environment. sample(pos) generates a link trace along a path."""

    def __init__(self, rng):
        self.rng = rng
        self.size = rng.uniform(8, 25)
        L = self.size
        self.base = rng.uniform(0, L, 2)
        self.c0 = rng.uniform(2.05, 2.5)               # typical transfer at the base: 8-12 ms
        self.c1 = rng.uniform(0.05, 0.16) * 12 / L     # per metre (real 0.148 over a ~12 m apartment), scaled by world size
        n_walls = rng.integers(0, 7)
        a = rng.uniform(0, L, (n_walls, 2))
        horiz = rng.random(n_walls) < 0.5
        ln = rng.uniform(2, 0.6 * L, n_walls)
        b = a + np.where(horiz[:, None], np.c_[ln, np.zeros(n_walls)], np.c_[np.zeros(n_walls), ln])
        self.walls = np.c_[a, b]
        self.wall_cost = rng.uniform(0.0, 0.35)        # added log m per wall (real fit: 0.03)
        nb = rng.integers(2, 7)
        self.bumps = np.c_[rng.uniform(0, L, (nb, 2)), rng.uniform(1, 4, nb), rng.normal(0, 0.35, nb)]
        self.areas = []
        for _ in range(rng.integers(1, 5)):
            kind = KINDS[rng.integers(len(KINDS))]
            self.areas.append({"kind": kind, "xy": rng.uniform(0, L, 2), "r": rng.uniform(1, 3.5),
                               "amt": {"slow": rng.uniform(0.7, 1.6), "hidden": np.log(rng.uniform(2, 5)),
                                       "bursty": rng.uniform(0.03, 0.15), "dead": rng.uniform(0.05, 0.3),
                                       "good": rng.uniform(0.3, 0.8)}[kind]})
        self.lsd = rng.uniform(0.2, 0.5)               # per-tick log spread
        self.slow_frac0 = rng.uniform(0.0, 0.15)       # share of variance in slow spells near the base
        self.spike_rate = rng.uniform(0.0, 0.02)
        self.rssi_a = rng.normal(-10.3, 5.0)
        self.rssi_b = rng.normal(-19.0, 2.5)
        self.rssi_rho = rng.uniform(0.0, 0.5)          # tick-level link between RSSI dips and slow transfers (real corr 0.02-0.49)
        self.ping_lsd = rng.uniform(0.3, 0.7)          # real ping p95 5.5-12 ms
        self.congestion = rng.random() < 0.4
        self.cong = (rng.uniform(0.002, 0.02), rng.uniform(0.03, 0.2), np.log(rng.uniform(1.5, 4)))

    # ------------------------------------------------------------ static map
    def fields(self, pos):
        """Per position: visible log m (what RSSI reflects), hidden extra log m, base and bursty spike rates, fail rate."""
        d = np.linalg.norm(pos - self.base, axis=1)
        lm = self.c0 + self.c1 * d + self.wall_cost * _walls_crossed(self.base, pos, self.walls)
        bx = self.bumps
        lm = lm + (bx[None, :, 3] * np.exp(-np.sum((pos[:, None] - bx[None, :, :2]) ** 2, 2) / (2 * bx[None, :, 2] ** 2))).sum(1)
        hidden = np.zeros(len(pos))
        spike = np.zeros(len(pos))
        fail = np.zeros(len(pos))
        for a in self.areas:
            w = np.clip(1.5 - np.linalg.norm(pos - a["xy"], axis=1) / a["r"], 0, 1)   # soft edge
            if a["kind"] == "slow":
                lm = lm + w * a["amt"]
            elif a["kind"] == "good":
                lm = lm - w * a["amt"]
            elif a["kind"] == "hidden":
                hidden = hidden + w * a["amt"]
            elif a["kind"] == "bursty":
                spike = spike + w * a["amt"]
            elif a["kind"] == "dead":
                lm = lm + w * 1.5
                fail = fail + w * a["amt"]
        return lm, hidden, np.full(len(pos), self.spike_rate), spike, fail

    # ------------------------------------------------------------ traces
    def sample(self, pos):
        """Generate ping, xfer, rssi (per tick) along a path of positions (N, 2)."""
        rng, n = self.rng, len(pos)
        lm, hidden, base_spike, burst, fail = self.fields(pos)
        # slow spells: AR(1) with phi 0.95; their share grows with how bad the link is (real: ac1 0 -> 0.43)
        frac = np.clip(self.slow_frac0 + 0.25 * (lm - 2.4), 0.0, 0.6)
        ar = np.zeros(n)
        e = rng.normal(0, np.sqrt(1 - 0.95 ** 2), n)
        for i in range(1, n):
            ar[i] = 0.95 * ar[i - 1] + e[i]
        noise = self.lsd * (np.sqrt(frac) * ar + np.sqrt(1 - frac) * rng.normal(0, 1, n))
        cong = np.zeros(n)
        if self.congestion:
            p_on, p_off, amt = self.cong
            on = False
            for i in range(n):
                on = (rng.random() > p_off) if on else (rng.random() < p_on)
                cong[i] = amt * on
        lx = lm + hidden + cong + noise
        lx = lx + (rng.random(n) < base_spike) * np.log(rng.uniform(2, 6, n))    # real p99/median 1.9-4.9
        lx = lx + (rng.random(n) < burst) * np.log(rng.uniform(3, 15, n))        # bursty areas: beyond the recordings
        xfer = np.exp(lx)
        xfer[rng.random(n) < fail] = np.inf
        # RSSI follows the visible typical level only, with slow noise (real sd ~2.3 dB, lag-1 autocorr ~0.85)
        rn = np.zeros(n)
        en = rng.normal(0, 2.3 * np.sqrt(1 - 0.85 ** 2), n)
        for i in range(1, n):
            rn[i] = 0.85 * rn[i - 1] + en[i]
        z = noise / self.lsd                        # this tick's transfer noise, standardized
        rn = np.sqrt(1 - self.rssi_rho ** 2) * rn - self.rssi_rho * 2.3 * z
        rssi = np.clip(self.rssi_a + self.rssi_b * lm + rn, -95, -25).round()
        ping = np.exp(rng.normal(np.log(2.9), self.ping_lsd, n))
        ping[rng.random(n) < 0.003] *= rng.uniform(3, 10)
        return ping, xfer, rssi

    def patrol(self, n, rng):
        """A random patrol: straight legs between random waypoints, random speed, short stops."""
        pos = np.zeros((n, 2))
        cur = rng.uniform(0, self.size, 2)
        t = 0
        speed = rng.uniform(0.3, 1.5)
        while t < n:
            stop = int(rng.uniform(0, 4) * 10)
            pos[t:t + stop] = cur
            t += stop
            nxt = rng.uniform(0, self.size, 2)
            k = max(1, int(np.linalg.norm(nxt - cur) / speed * 10))
            seg = cur + (np.arange(1, k + 1) / k)[:, None] * (nxt - cur)
            pos[t:t + k] = seg[:max(0, n - t)]
            t += k
            cur = nxt
        return pos
