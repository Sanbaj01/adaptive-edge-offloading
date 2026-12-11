"""Render labelled camera frames in Isaac Sim for the perception task (Stage 2 camera step).

A forward-looking camera at 1 m height (87 deg horizontal FOV, 324 x 244
grayscale like the AI deck's HM01B0) sees 0-3 random obstacles (boxes and
cylinders, random size, grey level, distance and bearing) in front of a
random far background. Label = where the nearest obstacle within 2 m is:
0 none, 1 left, 2 center, 3 right (by image third). Labels come from the
object poses (geometry), not from the image.

    cd $ISAACLAB
    ./isaaclab.sh -p $MRS_PROJECT/isaac/render_frames.py --enable_cameras --n 20000 --out runs/camera/train
Writes <out>/frames.npy (uint8, N x 244 x 324), labels.npy, meta.json and a few PNG samples.
"""

import argparse
import json
import math
import os

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=2000)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="runs/camera/smoke")
args, _ = parser.parse_known_args()

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, enable_cameras=True).app

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H = 324, 244
FOCAL = 24.0
HFOV = math.radians(87.0)
APERTURE = 2 * FOCAL * math.tan(HFOV / 2)
NEAR_M = 2.0
N_OBJ = 6          # spawned per env; 0-3 are placed in view each frame, the rest parked far away
N_BG = 3           # background slabs at 5-9 m
GREYS = [0.15, 0.3, 0.45, 0.6, 0.75, 0.9]
CAM_Z = 1.0


def obstacle_cfg(i):
    grey = GREYS[i % len(GREYS)]
    mat = sim_utils.PreviewSurfaceCfg(diffuse_color=(grey, grey, grey), roughness=0.6)
    props = sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True)
    if i % 2 == 0:
        spawn = sim_utils.CuboidCfg(size=(0.4, 0.4, 1.6), visual_material=mat, rigid_props=props,
                                    collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False))
    else:
        spawn = sim_utils.CylinderCfg(radius=0.2, height=1.6, visual_material=mat, rigid_props=props,
                                      collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False))
    return RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Obj{i}", spawn=spawn,
                          init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -10.0)))


def background_cfg(i):
    grey = [0.35, 0.55, 0.8][i % 3]
    mat = sim_utils.PreviewSurfaceCfg(diffuse_color=(grey, grey * 0.95, grey * 0.9), roughness=0.9)
    props = sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True)
    spawn = sim_utils.CuboidCfg(size=(0.2, 4.0, 3.0), visual_material=mat, rigid_props=props,
                                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False))
    return RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Bg{i}", spawn=spawn,
                          init_state=RigidObjectCfg.InitialStateCfg(pos=(7.0, 0.0, 1.5)))


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2500.0, color=(0.8, 0.8, 0.8)))
    sun = AssetBaseCfg(prim_path="/World/Sun", spawn=sim_utils.DistantLightCfg(intensity=1500.0, angle=10.0))
    camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, CAM_Z), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=FOCAL, horizontal_aperture=APERTURE,
                                         clipping_range=(0.05, 40.0)),
        width=W, height=H,
    )




def main():
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 60, device="cuda:0"))
    scfg = SceneCfg(num_envs=args.num_envs, env_spacing=60.0)
    for i in range(N_OBJ):
        setattr(scfg, f"obj{i}", obstacle_cfg(i))
    for i in range(N_BG):
        setattr(scfg, f"bg{i}", background_cfg(i))
    scene = InteractiveScene(scfg)
    sim.reset()
    dev = sim.device
    E = args.num_envs
    origins = scene.env_origins
    objs = [scene[f"obj{i}"] for i in range(N_OBJ)]
    bgs = [scene[f"bg{i}"] for i in range(N_BG)]
    cam = scene["camera"]
    half = 0.2                                   # obstacle half-width (box half side / cylinder radius)

    out = os.path.join(PROJECT, args.out)
    os.makedirs(out, exist_ok=True)
    frames = np.lib.format.open_memmap(os.path.join(out, "frames.npy"), mode="w+", dtype=np.uint8, shape=(args.n, H, W))
    labels = np.zeros(args.n, dtype=np.int64)
    nearest = np.full(args.n, np.inf, dtype=np.float32)
    done = 0
    quat = torch.tensor([1.0, 0, 0, 0], device=dev)
    while done < args.n:
        # ---- random layout per env
        k_vis = torch.randint(0, 4, (E,), device=dev)
        near_d = torch.full((E,), float("inf"), device=dev)
        near_lab = torch.zeros(E, dtype=torch.long, device=dev)
        for i, o in enumerate(objs):
            vis = i < k_vis
            # distance 0.5-4.5 m, bearing within +-60 deg (some partly outside the view)
            dist = 0.5 + 4.0 * torch.rand(E, device=dev)
            bear = (torch.rand(E, device=dev) * 2 - 1) * math.radians(60)
            x, y = dist * torch.cos(bear), dist * torch.sin(bear)
            height = 0.6 + 1.6 * torch.rand(E, device=dev)
            pos = torch.stack([x, y, torch.where(vis, height / 2, torch.full_like(x, -10.0))], 1) + origins
            # scale isn't writable on kinematic bodies cheaply; vary apparent size through distance and height only
            pose = torch.cat([pos, quat.expand(E, 4)], 1)
            o.write_root_pose_to_sim(pose)
            # label from geometry: visible if any part is inside the FOV
            u = torch.tan(bear) / math.tan(HFOV / 2)                 # -1..1 across the image (+ = left)
            ang_half = torch.atan2(torch.full_like(dist, half), dist)
            in_view = (bear.abs() - ang_half) < HFOV / 2
            cand = vis & in_view & (dist < NEAR_M) & (dist < near_d)
            third = torch.where(u > 1 / 3, 1, torch.where(u < -1 / 3, 3, 2))
            near_lab = torch.where(cand, third, near_lab)
            near_d = torch.where(cand, dist, near_d)
        for j, b in enumerate(bgs):
            bx = 5.0 + 4.0 * torch.rand(E, device=dev)
            by = (torch.rand(E, device=dev) * 2 - 1) * 5.0
            pose = torch.cat([torch.stack([bx, by, torch.full_like(bx, 1.5)], 1) + origins, quat.expand(E, 4)], 1)
            b.write_root_pose_to_sim(pose)
        # ---- render (a few steps so the renderer picks up the new poses)
        for _ in range(3):
            scene.write_data_to_sim()
            sim.step(render=True)
            scene.update(sim.get_physics_dt())
        rgb = cam.data.output["rgb"][..., :3].float()
        grey = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).clamp(0, 255).to(torch.uint8)
        m = min(E, args.n - done)
        frames[done:done + m] = grey[:m].cpu().numpy()
        labels[done:done + m] = near_lab[:m].cpu().numpy()
        nearest[done:done + m] = near_d[:m].cpu().numpy()
        done += m
        if done % (E * 20) == 0 or done == args.n:
            print(f"{done}/{args.n}", flush=True)

    frames.flush()
    np.save(os.path.join(out, "labels.npy"), labels)
    np.save(os.path.join(out, "nearest_m.npy"), nearest)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump({"n": args.n, "width": W, "height": H, "hfov_deg": math.degrees(HFOV), "near_m": NEAR_M,
                   "classes": ["none", "left", "center", "right"], "seed": args.seed,
                   "class_counts": np.bincount(labels, minlength=4).tolist()}, f, indent=1)
    try:
        from PIL import Image
        for i in range(min(12, args.n)):
            Image.fromarray(frames[i]).save(os.path.join(out, f"sample_{i:02d}_label{labels[i]}.png"))
    except ImportError:
        pass
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
    app.close()
