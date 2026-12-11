"""Labelled camera frames for the perception task, ray-cast on the GPU in plain torch.

Fallback for isaac/render_frames.py: on this machine Isaac Sim's RTX renderer
crashes at start-up (librtx.scenedb, driver 595.99), so the same scenes are
rendered here instead. Same camera and labels:

    camera   1 m high, looking forward, 87 deg horizontal FOV, 324 x 244 grey (AI deck HM01B0 size)
    scene    textured floor, sky, 3 background slabs at 5-9 m, 0-3 obstacles (box or cylinder,
             0.4 m wide, 0.6-2.2 m tall, random grey) at 0.5-4.5 m within +-60 deg
    shading  Lambert with a random sun (hard shadows) + ambient + random exposure
    label    nearest obstacle within 2 m that is (partly) in view: 0 none, 1 left, 2 center, 3 right
             (image third of its centre); from geometry, not from the image

Camera noise (gain, read noise, blur) is added later, at training time (perception/train.py).

    python perception/render.py --n 24000 --seed 0 --out runs/camera/train
"""

import argparse
import json
import math
import os

import numpy as np
import torch

W, H = 324, 244
HFOV = math.radians(87.0)
NEAR_M = 2.0
CAM_Z = 1.0
HALF = 0.2                    # obstacle half width / radius (normal scenes)
MAX_OBJ, N_BG = 3, 3
HARD = False                  # --hard: up to 6 obstacles incl. thin poles, low contrast, dim light, more clutter


def set_hard():
    global HARD, MAX_OBJ, N_BG
    HARD, MAX_OBJ, N_BG = True, 6, 6


def scenes(n, g, dev):
    """Random scene parameters for n frames."""
    u = lambda *s: torch.rand(*s, generator=g, device=dev)
    k = torch.randint(0, MAX_OBJ + 1, (n,), generator=g, device=dev)
    vis = torch.arange(MAX_OBJ, device=dev)[None] < k[:, None]
    dist = 0.5 + 4.0 * u(n, MAX_OBJ)
    bear = (u(n, MAX_OBJ) * 2 - 1) * math.radians(60)
    if HARD:
        half = 0.03 + 0.17 * u(n, MAX_OBJ)                 # thin poles to 0.4 m boxes
        floor_alb = 0.25 + 0.5 * u(n)
        alb = (floor_alb[:, None] + (u(n, MAX_OBJ) * 2 - 1) * 0.25).clamp(0.05, 0.95)   # close to the floor's grey
        exposure = 0.25 + 0.75 * u(n)
    else:
        half = torch.full((n, MAX_OBJ), HALF, device=dev)
        floor_alb = 0.25 + 0.5 * u(n)
        alb = 0.1 + 0.8 * u(n, MAX_OBJ)
        exposure = 0.7 + 0.6 * u(n)
    return {
        "half": half,
        "vis": vis,
        "x": dist * torch.cos(bear), "y": dist * torch.sin(bear), "dist": dist, "bear": bear,
        "h": 0.6 + 1.6 * u(n, MAX_OBJ),
        "cyl": u(n, MAX_OBJ) < 0.5,
        "alb": alb,
        "bg_x": 5.0 + 4.0 * u(n, N_BG), "bg_y": (u(n, N_BG) * 2 - 1) * 5.0, "bg_alb": 0.3 + 0.5 * u(n, N_BG),
        "floor_alb": floor_alb, "floor_tile": 0.3 + 0.9 * u(n), "floor_contrast": 0.05 + 0.25 * u(n),
        "sun_az": u(n) * 2 * math.pi, "sun_el": math.radians(25) + math.radians(55) * u(n),
        "ambient": 0.15 + 0.35 * u(n), "exposure": exposure,
        "sky": 0.6 + 0.4 * u(n),
    }


def labels(sc):
    u = torch.tan(sc["bear"]) / math.tan(HFOV / 2)
    ang_half = torch.atan2(sc["half"], sc["dist"])
    in_view = (sc["bear"].abs() - ang_half) < HFOV / 2
    cand = sc["vis"] & in_view & (sc["dist"] < NEAR_M)
    d = torch.where(cand, sc["dist"], torch.full_like(sc["dist"], math.inf))
    near_d, j = d.min(dim=1)
    third = torch.where(u > 1 / 3, 1, torch.where(u < -1 / 3, 3, 2))
    lab = torch.where(torch.isfinite(near_d), third.gather(1, j[:, None]).squeeze(1), 0)
    return lab, near_d


def _box_hit(o, d, lo, hi):
    """Ray (o, d: (..., 3)) vs axis-aligned boxes lo/hi (..., 3). Returns t (inf = miss) and the hit normal axis."""
    inv = 1.0 / torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    t1, t2 = (lo - o) * inv, (hi - o) * inv
    tmin, tmax = torch.minimum(t1, t2), torch.maximum(t1, t2)
    tn, axis = tmin.max(dim=-1)
    tf = tmax.min(dim=-1).values
    hit = (tn <= tf) & (tf > 1e-4) & (tn > 1e-4)
    return torch.where(hit, tn, torch.full_like(tn, math.inf)), axis


def _cyl_hit(o, d, cx, cy, r, h):
    """Ray vs vertical cylinder (centre cx, cy, radius r, z in [0, h]); side only. Returns t and normal."""
    ox, oy = o[..., 0] - cx, o[..., 1] - cy
    a = d[..., 0] ** 2 + d[..., 1] ** 2
    b = 2 * (ox * d[..., 0] + oy * d[..., 1])
    c = ox ** 2 + oy ** 2 - r ** 2
    disc = b * b - 4 * a * c
    sq = torch.sqrt(disc.clamp(min=0))
    t = (-b - sq) / (2 * a.clamp(min=1e-9))
    z = o[..., 2] + t * d[..., 2]
    ok = (disc > 0) & (t > 1e-4) & (z >= 0) & (z <= h)
    t = torch.where(ok, t, torch.full_like(t, math.inf))
    nx, ny = (ox + t * d[..., 0]) / r, (oy + t * d[..., 1]) / r
    return t, torch.stack([nx, ny, torch.zeros_like(nx)], -1)


def trace(o, d, sc, idx):
    """Closest hit among obstacles and background slabs for rays o, d (B, P, 3). Returns t, normal, albedo."""
    B, P = d.shape[:2]
    dev = d.device
    best_t = torch.full((B, P), math.inf, device=dev)
    best_n = torch.zeros(B, P, 3, device=dev)
    best_a = torch.zeros(B, P, device=dev)
    eye = torch.eye(3, device=dev)
    for j in range(MAX_OBJ):
        x, y, h = sc["x"][idx, j, None], sc["y"][idx, j, None], sc["h"][idx, j, None]
        vis = sc["vis"][idx, j, None]
        cyl = sc["cyl"][idx, j, None]
        hw = sc["half"][idx, j, None]
        lo = torch.stack([x - hw, y - hw, torch.zeros_like(x)], -1)
        hi = torch.stack([x + hw, y + hw, h], -1)
        tb, axis = _box_hit(o, d, lo, hi)
        nb = eye[axis] * -torch.sign((d * eye[axis]).sum(-1, keepdim=True))
        tc, nc = _cyl_hit(o, d, x, y, hw, h)
        t = torch.where(cyl, tc, tb)
        nrm = torch.where(cyl[..., None], nc, nb)
        t = torch.where(vis, t, torch.full_like(t, math.inf))
        better = t < best_t
        best_t = torch.where(better, t, best_t)
        best_n = torch.where(better[..., None], nrm, best_n)
        best_a = torch.where(better, sc["alb"][idx, j, None].expand(B, P), best_a)
    for j in range(N_BG):
        x, y = sc["bg_x"][idx, j, None], sc["bg_y"][idx, j, None]
        lo = torch.stack([x - 0.1, y - 2.0, torch.zeros_like(x)], -1)
        hi = torch.stack([x + 0.1, y + 2.0, torch.full_like(x, 3.0)], -1)
        t, axis = _box_hit(o, d, lo, hi)
        nrm = eye[axis] * -torch.sign((d * eye[axis]).sum(-1, keepdim=True))
        better = t < best_t
        best_t = torch.where(better, t, best_t)
        best_n = torch.where(better[..., None], nrm, best_n)
        best_a = torch.where(better, sc["bg_alb"][idx, j, None].expand(B, P), best_a)
    return best_t, best_n, best_a


def render(sc, idx, dev):
    B = len(idx)
    f = (W / 2) / math.tan(HFOV / 2)
    u = (torch.arange(W, device=dev) + 0.5 - W / 2)
    v = (torch.arange(H, device=dev) + 0.5 - H / 2)
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    d = torch.stack([torch.full_like(uu, f), -uu, -vv], -1).reshape(-1, 3)   # x forward, y left, z up
    d = d / d.norm(dim=-1, keepdim=True)
    d = d[None].expand(B, -1, 3)
    o = torch.tensor([0.0, 0.0, CAM_Z], device=dev).expand_as(d)
    P = d.shape[1]

    t_obj, n_obj, a_obj = trace(o, d, sc, idx)
    t_floor = torch.where(d[..., 2] < -1e-6, -CAM_Z / d[..., 2], torch.full_like(d[..., 2], math.inf))
    floor = t_floor < t_obj
    t = torch.minimum(t_obj, t_floor)
    p = o + t[..., None] * d
    # floor texture: tiles plus fine noise-like pattern
    tile = sc["floor_tile"][idx, None]
    checker = ((torch.floor(p[..., 0] / tile) + torch.floor(p[..., 1] / tile)) % 2) * 2 - 1
    grain = torch.sin(p[..., 0] * 17.3) * torch.sin(p[..., 1] * 23.1)
    a_floor = sc["floor_alb"][idx, None] * (1 + sc["floor_contrast"][idx, None] * checker + 0.05 * grain)
    alb = torch.where(floor, a_floor, a_obj)
    nrm = torch.where(floor[..., None], torch.tensor([0.0, 0.0, 1.0], device=dev).expand_as(n_obj), n_obj)

    az, el = sc["sun_az"][idx], sc["sun_el"][idx]
    sun = torch.stack([torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)], -1)[:, None]
    lam = (nrm * sun).sum(-1).clamp(min=0)
    # hard shadows: shadow ray toward the sun
    hit_any = torch.isfinite(t)
    ts, _, _ = trace(p + nrm * 1e-3, sun.expand(B, P, 3), sc, idx)
    lit = torch.where(torch.isfinite(ts), 0.0, 1.0)
    amb = sc["ambient"][idx, None]
    shade = alb * (amb + (1 - amb) * lam * lit)
    sky = sc["sky"][idx, None] * (0.8 + 0.2 * d[..., 2].clamp(min=0) * 3)
    img = torch.where(hit_any, shade, sky) * sc["exposure"][idx, None]
    return (img.clamp(0, 1) * 255).round().to(torch.uint8).view(B, H, W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default="runs/camera/smoke")
    ap.add_argument("--hard", action="store_true")
    args = ap.parse_args()
    if args.hard:
        set_hard()
    torch.set_grad_enabled(False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device=dev).manual_seed(args.seed)
    sc = scenes(args.n, g, dev)
    lab, near = labels(sc)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, args.out)
    os.makedirs(out, exist_ok=True)
    frames = np.lib.format.open_memmap(os.path.join(out, "frames.npy"), mode="w+", dtype=np.uint8, shape=(args.n, H, W))
    for a in range(0, args.n, args.batch):
        idx = torch.arange(a, min(a + args.batch, args.n), device=dev)
        frames[a:a + len(idx)] = render(sc, idx, dev).cpu().numpy()
    frames.flush()
    np.save(os.path.join(out, "labels.npy"), lab.cpu().numpy())
    np.save(os.path.join(out, "nearest_m.npy"), near.cpu().numpy())
    meta = {"n": args.n, "width": W, "height": H, "hfov_deg": math.degrees(HFOV), "near_m": NEAR_M,
            "classes": ["none", "left", "center", "right"], "seed": args.seed, "renderer": "torch ray-caster", "hard": args.hard,
            "class_counts": np.bincount(lab.cpu().numpy(), minlength=4).tolist()}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    try:
        from PIL import Image
        for i in range(min(12, args.n)):
            Image.fromarray(frames[i]).save(os.path.join(out, f"sample_{i:02d}_label{int(lab[i])}.png"))
    except ImportError:
        pass
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
