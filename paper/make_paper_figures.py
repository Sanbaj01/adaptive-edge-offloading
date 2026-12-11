"""Figures used only by the paper (the others are copied from report/figures/).

    conda activate mrs
    python paper/make_paper_figures.py      # writes paper/figures/walk_latency_cdf.pdf
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from offload.traces import flight_loops  # noqa: E402

FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)
BLUE, INK2, GRID = "#257de0", "#666666", "#e4e4e4"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})

cfg = yaml.safe_load(open(ROOT / "config" / "default.yaml"))
over = cfg["edge"]["capture_encode_ms"] + cfg["edge"]["inference_ms"]
lat = np.sort(np.concatenate([l["xfer"] for l in flight_loops()]) + over)
share = np.arange(1, len(lat) + 1) / len(lat)

fig, ax = plt.subplots(figsize=(3.4, 1.9))
ax.plot(lat, share, color=BLUE, lw=2)
for d in (60, 100):
    s = (lat <= d).mean()
    ax.axvline(d, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.text(160, 0.62 if d == 60 else 0.38, f"{d} ms deadline: {100 * s:.1f}% on time",
            color="#191919", fontsize=7)
ax.set_xscale("log")
ax.set_xlim(25, 1500)
ax.set_ylim(0, 1.01)
ax.set_xticks([30, 60, 100, 300, 1000])
ax.set_xticklabels(["30", "60", "100", "300", "1000"])
ax.minorticks_off()
ax.set_xlabel("Offload latency if offloaded at that tick (ms, log scale)")
ax.set_ylabel("Share of walk ticks")
ax.grid(axis="y", color=GRID, lw=0.6)
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "walk_latency_cdf.pdf", metadata={"CreationDate": None})
fig.savefig(FIG / "walk_latency_cdf.png", dpi=220)
print(f"{len(lat)} ticks, median {np.median(lat):.1f} ms")
