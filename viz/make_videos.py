"""Presentation videos of the simulator (MP4, 1920x1080, 10 fps = real time).

    python viz/make_videos.py apartment   # needs runs/videos/data/apartment_d60.npz (isaac/record_episode.py)
    python viz/make_videos.py synth       # needs runs/videos/data/synth_d60.npz
    python viz/make_videos.py team        # needs runs/videos/data/team_d100.npz
    python viz/make_videos.py team5       # needs runs/videos/data/team5_d100.npz (record_episode.py --team 5)
    python viz/make_videos.py mobile      # needs runs/videos/data/mobile_{static,follow,ppo}.npz
    python viz/make_videos.py st2 st3     # several stations: runs/videos/data/st{2,3}_team5_d100.npz
    python viz/make_videos.py camera      # renders a short camera fly-through and runs the trained models

Videos land in runs/videos/ (a link to the external drive).
"""

import os
import sys

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "runs", "videos", "data")
OUT = os.path.join(ROOT, "runs", "videos")
FPS = 10
OFF_C, ON_C, MISS_C = "#1f77b4", "#9e9e9e", "#d62728"
METHOD_COLORS = ["#ff7f0e", "#7f7f7f", "#2ca02c", "#1f77b4", "#9467bd", "#8c564b", "#e377c2"]
KIND = {0: ("slow", "#ff9896"), 1: ("hidden", "#c5b0d5"), 2: ("bursty", "#ffbb78"), 3: ("dead", "#d62728"),
        4: ("good", "#98df8a")}

plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "figure.facecolor": "white"})


def writer(name):
    os.makedirs(OUT, exist_ok=True)
    return imageio.get_writer(os.path.join(OUT, name), fps=FPS, codec="libx264", quality=8,
                              macro_block_size=8)


def fig_to_array(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def method_index(d, startswith):
    for i, n in enumerate(d["names"]):
        if str(n).startswith(startswith):
            return i
    return None


def scoreboard(ax, d, t, highlight):
    """Running mean reward per method up to tick t."""
    ax.clear()
    names = list(d["names"])
    T = d["m0_rew"].shape[0]
    for i, n in enumerate(names):
        r = d[f"m{i}_rew"].mean(axis=1)
        cum = np.cumsum(r) / np.arange(1, T + 1)
        lw = 3.5 if i == highlight else 1.8
        ax.plot(np.arange(t + 1) / 10, cum[:t + 1], color=METHOD_COLORS[i % len(METHOD_COLORS)], lw=lw,
                label=f"{n}: {cum[t]:.3f}")
    ax.set_xlim(0, T / 10)
    ax.set_ylim(0.3, 1.0)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mean reward per tick")
    ax.set_title("Running score (all drones, same flights)")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)


def draw_drones(ax, d, mi, t, trail=25, sizes=140):
    xy = d[f"m{mi}_xy"]
    off, hit = d[f"m{mi}_off"][t], d[f"m{mi}_hit"][t]
    for k in range(xy.shape[1]):
        a = max(0, t - trail)
        ax.plot(xy[a:t + 1, k, 0], xy[a:t + 1, k, 1], color="#555", lw=1, alpha=0.5)
        c = OFF_C if off[k] else ON_C
        ax.scatter(xy[t, k, 0], xy[t, k, 1], s=sizes, color=c, edgecolor="black", zorder=5)
        if not hit[k]:
            ax.scatter(xy[t, k, 0], xy[t, k, 1], s=sizes * 2.2, marker="x", color=MISS_C, lw=3, zorder=6)


def legend_patches(ax):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=OFF_C, markeredgecolor="k", ms=11, label="offload to edge"),
         Line2D([], [], marker="o", ls="", color=ON_C, markeredgecolor="k", ms=11, label="run onboard"),
         Line2D([], [], marker="x", ls="", color=MISS_C, mew=3, ms=12, label="deadline missed")]
    ax.legend(handles=h, loc="upper right", fontsize=11, framealpha=0.9)


# ---------------------------------------------------------------- apartment
def apartment(fname="apartment_d60.npz", out="apartment_offloading.mp4", team=False):
    d = dict(np.load(os.path.join(DATA, fname), allow_pickle=True))
    names = list(d["names"])
    mi = method_index(d, "PPO") if method_index(d, "PPO") is not None else 0
    T = d["m0_rew"].shape[0]
    dl = int(d["deadline"])
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.25, 1], hspace=0.45, wspace=0.15)
    ax_map = fig.add_subplot(gs[:, 0])
    ax_x, ax_r, ax_s = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[2, 1])
    w = writer(out)
    xfer = d[f"m{mi}_lat"] if team else d[f"m{mi}_xfer"] + 20.0
    for t in range(T):
        ax_map.clear()
        for x0, x1, y0, y1 in d["walls"]:
            ax_map.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#444"))
        for (sx, sy), bad, nm in zip(d["spot_xy"], d["spot_bad"], d["spot_names"]):
            ax_map.add_patch(Circle((sx, sy), 0.7, color="#ff9896" if bad else "#c7e9c0", alpha=0.55, zorder=1))
            ax_map.text(sx, sy + 0.85, str(nm).replace("_", " "), ha="center", fontsize=9, color="#333")
        if "stations" in d:   # several stations: draw each, and a line from every drone to the one it uses
            sts = d["stations"]
            if f"m{mi}_assoc" in d:
                xy_t, asc = d[f"m{mi}_xy"][t], d[f"m{mi}_assoc"][t]
                for kk in range(xy_t.shape[0]):
                    sx, sy = sts[int(asc[kk])]
                    ax_map.plot([xy_t[kk, 0], sx], [xy_t[kk, 1], sy], color="#ff7f0e", lw=1, alpha=0.45, zorder=4)
            for i, (sx, sy) in enumerate(sts):
                ax_map.scatter(sx, sy, marker="s", s=380, color="#ff7f0e", edgecolor="k", zorder=6)
                ax_map.text(sx + 0.3, sy - 0.45, f"station {i + 1}", fontsize=11, color="#b35900")
        else:
            bx, by = d["base"]
            ax_map.scatter(bx, by, marker="s", s=380, color="#ff7f0e", edgecolor="k", zorder=6)
            ax_map.text(bx + 0.3, by - 0.45, "WiFi + edge server", fontsize=11, color="#b35900")
        draw_drones(ax_map, d, mi, t)
        ax_map.set_xlim(0, 12.5)
        ax_map.set_ylim(12.5, 0)
        ax_map.set_aspect("equal")
        ax_map.set_xticks([])
        ax_map.set_yticks([])
        title = f"{int(d['team'])} drones share one WiFi + edge server" if team else "Apartment with real ESP32 WiFi recordings"
        if "stations" in d:
            title = f"{int(d['team'])} drones, {len(d['stations'])} stations (each like our measured laptop)"
        fig.suptitle(f"{title}  —  policy: {names[mi]}  —  deadline {dl} ms  —  t = {t / 10:4.1f} s", fontsize=17)
        legend_patches(ax_map)
        ax_map.text(0.2, 12.2, "red areas: offloading loses on average (measured)   green: good link",
                    fontsize=11, color="#333")

        a = max(0, t - 100)
        ax_x.clear()
        lat = np.where(np.isfinite(xfer[a:t + 1, 0]), xfer[a:t + 1, 0], 400)
        ax_x.plot(np.arange(a, t + 1) / 10, lat, color="#333")
        offs = d[f"m{mi}_off"][a:t + 1, 0] == 1
        ax_x.scatter((np.arange(a, t + 1) / 10)[offs], lat[offs], color=OFF_C, s=18, zorder=3)
        ax_x.axhline(dl, color=MISS_C, ls="--")
        ax_x.text(a / 10, dl * 1.05, f"deadline {dl} ms", color=MISS_C, fontsize=10)
        ax_x.set_yscale("log")
        ax_x.set_ylim(15, 1000)
        ax_x.set_title("Drone 1: offload latency if it offloads now (ms)" + (" incl. sharing" if team else ""))
        ax_x.set_xlim(a / 10, max(10, t / 10))
        ax_x.grid(alpha=0.3)

        ax_r.clear()
        ax_r.plot(np.arange(a, t + 1) / 10, d[f"m{mi}_rssi"][a:t + 1, 0], color="#2ca02c")
        ax_r.set_ylim(-95, -25)
        ax_r.set_xlim(a / 10, max(10, t / 10))
        ax_r.set_title("Drone 1: WiFi signal strength RSSI (dBm)")
        ax_r.grid(alpha=0.3)
        scoreboard(ax_s, d, t, mi)
        w.append_data(fig_to_array(fig))
    w.close()
    plt.close(fig)
    print("wrote", os.path.join(OUT, out))


# ---------------------------------------------------------------- generated worlds
def synth(fname="synth_d60.npz", out="generated_worlds.mp4"):
    d = dict(np.load(os.path.join(DATA, fname), allow_pickle=True))
    names = list(d["names"])
    mi = method_index(d, "PPO")
    T = d["m0_rew"].shape[0]
    n = d["heat_logms"].shape[0]
    show = min(n, 6)
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.15], hspace=0.25, wspace=0.2)
    axes = [fig.add_subplot(gs[i // 3, i % 3]) for i in range(show)]
    ax_s = fig.add_subplot(gs[:, 3])
    w = writer(out)
    for t in range(T):
        for k, ax in enumerate(axes):
            ax.clear()
            L = d["size"][k]
            ax.imshow(np.exp(d["heat_logms"][k]), origin="lower", extent=(0, L, 0, L), cmap="RdYlGn_r",
                      vmin=8, vmax=80)
            for (x0, y0, x1, y1), ok in zip(d["walls"][k], d["wall_ok"][k]):
                if ok:
                    ax.plot([x0, x1], [y0, y1], color="black", lw=3)
            for (ax_, ay), r, kd in zip(d["area_xy"][k], d["area_r"][k], d["area_kind"][k]):
                if kd >= 0:
                    nm, c = KIND[int(kd)]
                    ax.add_patch(Circle((ax_, ay), r, fill=False, ls="--", lw=2.5, color=c))
                    ax.text(ax_, ay, nm, ha="center", va="center", fontsize=11, weight="bold", color="black")
            ax.scatter(*d["base"][k], marker="s", s=200, color="#ff7f0e", edgecolor="k", zorder=6)
            xy, off, hit = d[f"m{mi}_xy"][:, k], d[f"m{mi}_off"][t, k], d[f"m{mi}_hit"][t, k]
            a = max(0, t - 40)
            ax.plot(xy[a:t + 1, 0], xy[a:t + 1, 1], color="white", lw=1.5)
            ax.scatter(*xy[t], s=160, color=OFF_C if off else ON_C, edgecolor="k", zorder=7)
            if not hit:
                ax.scatter(*xy[t], s=330, marker="x", color=MISS_C, lw=3, zorder=8)
            ax.set_xlim(0, L)
            ax.set_ylim(0, L)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"world {k + 1}: {L:.0f} m", fontsize=12)
        fig.suptitle(f"Generated worlds (statistics fitted to the ESP32 recordings) — {names[mi]}, "
                     f"deadline {int(d['deadline'])} ms, t = {t / 10:4.1f} s\n"
                     "colour = typical 12 KB transfer time (green fast, red slow); dashed = special areas; "
                     "square = WiFi + edge server", fontsize=15)
        legend_patches(axes[0])
        scoreboard(ax_s, d, t, mi)
        w.append_data(fig_to_array(fig))
    w.close()
    plt.close(fig)
    print("wrote", os.path.join(OUT, out))


# ---------------------------------------------------------------- camera
def camera(out="camera_perception.mp4"):
    import torch
    sys.path.insert(0, os.path.join(ROOT, "perception"))
    import render as R
    import train as TR
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_grad_enabled(False)
    g = torch.Generator(device=dev).manual_seed(77)
    # 4 fly-throughs: a fixed scene, the camera moving forward 0.06 m per tick (0.6 m/s) with a slight sway
    n_scenes, steps = 4, 60
    base = R.scenes(n_scenes, g, dev)
    base["vis"][:] = True
    frames_sc = {k: v.repeat_interleave(steps, 0) for k, v in base.items()}
    tt = torch.arange(steps, device=dev).repeat(n_scenes).float()
    x0 = 1.0 + 4.5 * torch.rand(n_scenes, R.MAX_OBJ, generator=g, device=dev)
    y0 = (torch.rand(n_scenes, R.MAX_OBJ, generator=g, device=dev) * 2 - 1) * 1.5
    x = x0.repeat_interleave(steps, 0) - 0.06 * tt[:, None]
    y = y0.repeat_interleave(steps, 0) + 0.3 * torch.sin(tt[:, None] / 9)
    frames_sc.update({"x": x, "y": y, "dist": torch.sqrt(x ** 2 + y ** 2), "bear": torch.atan2(y, x)})
    frames_sc["vis"] = frames_sc["vis"] & (x > 0.25)
    lab, near = R.labels(frames_sc)
    imgs = torch.cat([R.render(frames_sc, torch.arange(a, min(a + 32, len(lab)), device=dev), dev)
                      for a in range(0, len(lab), 32)])
    models = {}
    for kind in ("onboard_budget", "edge"):
        m = TR.KINDS[kind][0]().to(dev)
        m.load_state_dict(torch.load(os.path.join(ROOT, "runs", "camera", f"{kind}.pt"), map_location=dev))
        m.eval()
        models[kind] = m
    gn = torch.Generator(device=dev).manual_seed(5)
    noisy = TR.camera_noise(imgs.float(), gn)
    jpg, _ = TR.jpeg_roundtrip(noisy.round().clamp(0, 255).to(torch.uint8).cpu().numpy(), 90)
    pred_on = models["onboard_budget"](TR.prep(noisy, "onboard_budget")).softmax(1).cpu().numpy()
    pred_ed = models["edge"](TR.prep(torch.as_tensor(jpg, device=dev).float(), "edge")).softmax(1).cpu().numpy()
    names = TR.CLASSES
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.7, 1], hspace=0.3)
    ax_im = fig.add_subplot(gs[:, 0])
    ax_on, ax_ed = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    w = writer(out)
    shown = noisy.cpu().numpy()
    for i in range(len(lab)):
        ax_im.clear()
        ax_im.imshow(shown[i], cmap="gray", vmin=0, vmax=255)
        for xline in (108, 216):
            ax_im.axvline(xline, color="#2ca02c", lw=1, alpha=0.6)
        truth = names[int(lab[i])] + (f" ({float(near[i]):.1f} m)" if int(lab[i]) else "")
        ax_im.set_title(f"Drone camera (324 x 244 grey, 87° FOV) — truth: nearest obstacle within 2 m: {truth}")
        ax_im.set_xticks([])
        ax_im.set_yticks([])
        for ax, p, title in ((ax_on, pred_on[i], "Onboard model (GAP8-sized, 23 MMAC, ~30 ms est.)"),
                             (ax_ed, pred_ed[i], "Edge model (1.4 GMAC, JPEG 12 KB over WiFi)")):
            ax.clear()
            cols = ["#2ca02c" if k == int(lab[i]) else "#9e9e9e" for k in range(4)]
            ax.bar(names, p, color=cols)
            ax.set_ylim(0, 1)
            ok = int(np.argmax(p)) == int(lab[i])
            ax.set_title(f"{title}\nprediction: {names[int(np.argmax(p))]}  {'✓' if ok else '✗'}",
                         color="black" if ok else MISS_C, fontsize=13)
        w.append_data(fig_to_array(fig))
    w.close()
    plt.close(fig)
    print("wrote", os.path.join(OUT, out))


# ---------------------------------------------------------------- mobile ground station
def mobile(files=(("mobile_static.npz", "Static station"), ("mobile_follow.npz", "Station follows the team (script)"),
                  ("mobile_ppo.npz", "Station driven by PPO")), out="mobile_station.mp4",
           title="5 drones share one mobile ground station  —  drones decide with PPO"):
    """Three arenas side by side, same drones and dice: static / following / PPO-driven ground station."""
    runs = []
    for fname, label in files:
        path = os.path.join(DATA, fname)
        if os.path.exists(path):
            d = dict(np.load(path, allow_pickle=True))
            mi = method_index(d, "PPO")
            runs.append((d, label, 0 if mi is None else mi))
    T = min(d["m0_rew"].shape[0] for d, _, _ in runs)
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    gs = fig.add_gridspec(2, len(runs), height_ratios=[2.1, 1], hspace=0.28, wspace=0.08)
    axes = [fig.add_subplot(gs[0, i]) for i in range(len(runs))]
    ax_s = fig.add_subplot(gs[1, :])
    w = writer(out)
    colors = ["#7f7f7f", "#1f77b4", "#2ca02c"]
    for t in range(T):
        for ax, (d, label, mi) in zip(axes, runs):
            ax.clear()
            apt = "spot_xy" in d
            if apt:   # apartment: walls + mapped spots (red = offloading loses on average there)
                for (sx, sy), bad in zip(d["spot_xy"], d["spot_bad"]):
                    ax.add_patch(Circle((sx, sy), 0.6, color="#ff9896" if bad else "#c7e9c0", alpha=0.5, zorder=1))
            else:
                wp = np.vstack([d["waypoints"], d["waypoints"][:1]])
                ax.plot(wp[:, 0], wp[:, 1], color="#e0c060", lw=1.5, zorder=1)
                for zx, zy, zr in d["zones"]:
                    ax.add_patch(Circle((zx, zy), zr, color="#ff9896", alpha=0.5, zorder=1))
            for x0, x1, y0, y1 in d["walls"]:
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#444", zorder=2))
            st = d[f"m{mi}_station"][:, 0]
            a = max(0, t - 150)
            ax.plot(st[a:t + 1, 0], st[a:t + 1, 1], color="#ff7f0e", lw=2, alpha=0.7, zorder=3)
            ax.scatter(st[t, 0], st[t, 1], marker="s", s=260, color="#ff7f0e", edgecolor="k", zorder=6)
            draw_drones(ax, d, mi, t, trail=15, sizes=90)
            r = d[f"m{mi}_rew"][:t + 1].mean()
            ax.set_title(f"{label}\nscore so far {r:.3f}", fontsize=14)
            if apt:
                ax.set_xlim(0, 12.5)
                ax.set_ylim(12.5, 0)
            else:
                ax.set_xlim(0, 30)
                ax.set_ylim(0, 30)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        legend_patches(axes[0])
        if not apt:
            axes[-1].text(0.5, 0.6, "orange square: ground robot (WiFi + edge server)   red: interference zones",
                          fontsize=10, color="#333")
        ax_s.clear()
        for i, (d, label, mi) in enumerate(runs):
            rr = d[f"m{mi}_rew"].mean(axis=1)
            cum = np.cumsum(rr) / np.arange(1, len(rr) + 1)
            ax_s.plot(np.arange(t + 1) / 10, cum[:t + 1], color=colors[i % 3], lw=3, label=f"{label}: {cum[t]:.3f}")
        ax_s.set_xlim(0, T / 10)
        ax_s.set_ylim(0.5, 1.0)
        ax_s.set_xlabel("time (s)")
        ax_s.set_ylabel("team mean reward per tick")
        ax_s.legend(loc="lower right", fontsize=12)
        ax_s.grid(alpha=0.3)
        fig.suptitle(f"{title}  —  t = {t / 10:4.1f} s", fontsize=17)
        w.append_data(fig_to_array(fig))
    w.close()
    plt.close(fig)
    print("wrote", os.path.join(OUT, out))


if __name__ == "__main__":
    what = sys.argv[1:] or ["apartment", "synth", "camera"]
    for wname in what:
        if wname == "apartment":
            apartment()
        elif wname == "synth":
            synth()
        elif wname == "team":
            apartment("team_d100.npz", "team_shared_edge.mp4", team=True)
        elif wname == "team5":
            apartment("team5_d100.npz", "team5_shared_edge.mp4", team=True)
        elif wname == "mobile":
            mobile()
        elif wname == "mobile_apt":   # apartment, ESP32-like station: static / fixed route / PPO-driven
            mobile((("mapt_static.npz", "Station stays at the desk"), ("mapt_route.npz", "Station on a fixed route"),
                    ("mapt_ppo.npz", "Station driven by PPO")), out="mobile_station_apartment.mp4",
                   title="5 drones, one mobile ground station in the apartment  —  drones decide with PPO")
        elif wname in ("st1", "st2", "st3"):   # several stations, team of 5, 100 ms
            apartment(f"{wname}_team5_d100.npz", f"stations{wname[2]}_team5.mp4", team=True)
        elif wname == "camera":
            camera()
