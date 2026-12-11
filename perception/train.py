"""Measure onboard vs edge perception accuracy on rendered frames (replaces the 75% / 95% placeholders).

Task: 4 classes from one grey frame: no obstacle within 2 m / nearest one left / center / right.

    onboard  tiny CNN (~15k params) on a 4x downsampled frame (61 x 81), sized for the
             AI deck's GAP8; latency is ESTIMATED from its multiply-accumulates
    edge     ResNet-style CNN (~1.2M params) on the full 324 x 244 frame after JPEG
             compression to <= 12 KB (the frame the link model sends); latency is
             MEASURED on this laptop's GPU (batch 1)

Camera noise is added on load (gain, gamma, read noise, occasional blur); the
test set's noise is fixed by seed. Results: runs/camera/results.json.

    python perception/train.py
"""

import io
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "runs", os.environ.get("CAMERA_SET", "camera"))
CLASSES = ["none", "left", "center", "right"]
GAP8_MACS_PER_S = 0.75e9   # ESTIMATE: PULP-DroNet-class int8 throughput on the GAP8 cluster


def camera_noise(x, g):
    """x: (B, H, W) float 0-255 -> noisy uint8-range float. g: torch.Generator."""
    B = x.shape[0]
    dev = x.device
    r = lambda: torch.rand(B, 1, 1, generator=g, device=dev)
    gain = 0.6 + 0.8 * r()
    gamma = 0.8 + 0.4 * r()
    y = 255 * (x.clamp(0, 255) / 255) ** gamma * gain
    blur = (r() < 0.3).float()
    yb = F.avg_pool2d(y[:, None], 3, 1, 1)[:, 0]
    y = blur * yb + (1 - blur) * y
    y = y + torch.randn(y.shape, generator=g, device=dev) * (2 + 6 * r())
    return y.clamp(0, 255)


def jpeg_roundtrip(frames_u8, quality):
    out, sizes = [], []
    for f in frames_u8:
        buf = io.BytesIO()
        Image.fromarray(f).save(buf, format="JPEG", quality=quality)
        sizes.append(buf.tell())
        buf.seek(0)
        out.append(np.asarray(Image.open(buf)))
    return np.stack(out), np.array(sizes)


class Onboard(nn.Module):
    def __init__(self, c=(1, 8, 16, 32, 32)):
        super().__init__()
        c = list(c)
        self.convs = nn.ModuleList([nn.Conv2d(c[i], c[i + 1], 3, 2, 1) for i in range(len(c) - 1)])
        self.bns = nn.ModuleList([nn.BatchNorm2d(c[i + 1]) for i in range(len(c) - 1)])
        self.fc = nn.Linear(c[-1], 4)

    def forward(self, x):
        for cv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(cv(x)))
        return self.fc(x.mean(dim=(2, 3)))


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = nn.Sequential() if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.sc(x))


class Edge(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 32, 5, 2, 2, bias=False), nn.BatchNorm2d(32), nn.ReLU())
        self.layers = nn.Sequential(Block(32, 32, 1), Block(32, 64, 2), Block(64, 128, 2), Block(128, 256, 2),
                                    Block(256, 256, 2))
        self.fc = nn.Linear(256, 4)

    def forward(self, x):
        return self.fc(self.layers(self.stem(x)).mean(dim=(2, 3)))


def count_macs(model, shape):
    macs = 0

    def hook(m, i, o):
        nonlocal macs
        if isinstance(m, nn.Conv2d):
            macs += o.numel() // o.shape[0] * m.in_channels * m.kernel_size[0] * m.kernel_size[1] // m.groups
        elif isinstance(m, nn.Linear):
            macs += m.in_features * m.out_features
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, *shape, device=next(model.parameters()).device))
    for h in hs:
        h.remove()
    return macs


KINDS = {
    # name: (model factory, input downsampling, input shape)
    "onboard_tiny": (lambda: Onboard((1, 8, 16, 32, 32)), 4, (1, 61, 81)),
    "onboard_budget": (lambda: Onboard((1, 16, 32, 64, 128, 128)), 2, (1, 122, 162)),
    "edge": (lambda: Edge(), 1, (1, 244, 324)),
}


def prep(x, kind):
    """x: (B, H, W) float 0-255 -> network input."""
    x = (x / 255.0 - 0.5) / 0.25
    x = x[:, None]
    k = KINDS[kind][1]
    return F.avg_pool2d(x, k) if k > 1 else x


def run(kind, data, dev, epochs, seed):
    torch.manual_seed(seed)
    model = KINDS[kind][0]().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3 if kind == "edge" else 2e-3, weight_decay=1e-4)
    Xtr, ytr = data["train"]
    n = len(ytr)
    bs = 128
    steps = epochs * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt.param_groups[0]["lr"], total_steps=steps)
    g = torch.Generator(device=dev).manual_seed(seed)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(n // bs):
            idx = perm[i * bs:(i + 1) * bs]
            x = camera_noise(Xtr[idx].to(dev, non_blocking=True).float(), g)
            flip = torch.rand(bs, device=dev) < 0.5           # mirror: left <-> right
            x = torch.where(flip[:, None, None], x.flip(-1), x)
            y = ytr[idx].to(dev)
            y = torch.where(flip & (y == 1), 3, torch.where(flip & (y == 3), 1, y))
            loss = F.cross_entropy(model(prep(x, kind)), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        acc = evaluate(model, *data["val"], kind, dev, 1)[0]
        print(f"{kind} epoch {ep + 1}/{epochs} val acc {acc:.4f}", flush=True)
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def evaluate(model, X, y, kind, dev, seed):
    model.eval()
    g = torch.Generator(device=dev).manual_seed(seed)
    pred = []
    for a in range(0, len(y), 256):
        x = camera_noise(X[a:a + 256].to(dev).float(), g)
        pred.append(model(prep(x, kind)).argmax(1).cpu())
    pred = torch.cat(pred)
    y = y.cpu()
    conf = torch.zeros(4, 4, dtype=torch.long)
    for t, p in zip(y.cpu(), pred.cpu()):
        conf[t, p] += 1
    return float((pred == y).float().mean()), conf


@torch.no_grad()
def latency_ms(model, shape, dev, reps=300):
    model.eval()
    x = torch.randn(1, *shape, device=dev)
    for _ in range(30):
        model(x)
    if dev == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        model(x)
    if dev == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    load = lambda s: (np.load(os.path.join(DATA, s, "frames.npy"), mmap_mode="r"), np.load(os.path.join(DATA, s, "labels.npy")))

    # JPEG quality: highest that keeps the mean frame <= 12 KB
    sample = np.asarray(load("val")[0][:300])
    quality = 95
    for q in (95, 90, 85, 80, 75, 70, 60, 50):
        _, sz = jpeg_roundtrip(sample, q)
        quality = q
        if sz.mean() <= 12 * 1024:
            break
    print(f"jpeg quality {quality}", flush=True)

    data_raw, data_jpg, sizes = {}, {}, None
    for s in ("train", "val", "test"):
        X, y = load(s)
        X = np.asarray(X)
        yt = torch.as_tensor(y)
        data_raw[s] = (torch.as_tensor(X).pin_memory(), yt)
        Xj, sz = jpeg_roundtrip(X, quality)
        data_jpg[s] = (torch.as_tensor(Xj).pin_memory(), yt)
        if s == "test":
            sizes = sz
        print(f"loaded {s}: {len(y)}", flush=True)

    res = {"jpeg_quality": quality, "jpeg_bytes_mean": float(sizes.mean()), "jpeg_bytes_p95": float(np.percentile(sizes, 95)),
           "majority_baseline": float((data_raw["test"][1] == 0).float().mean()), "classes": CLASSES}
    for kind, data, epochs in (("onboard_tiny", data_raw, 30), ("onboard_budget", data_raw, 20), ("edge", data_jpg, 15)):
        shape = KINDS[kind][2]
        accs = []
        for seed in (0, 1, 2):
            model = run(kind, data, dev, epochs, seed)
            acc, conf = evaluate(model, *data["test"], kind, dev, 1234)
            accs.append(acc)
            print(f"{kind} seed {seed} test acc {acc:.4f}", flush=True)
            if seed == 0:
                torch.save(model.state_dict(), os.path.join(DATA, f"{kind}.pt"))
                res[f"{kind}_confusion"] = conf.tolist()
        macs = count_macs(model, shape)
        res[kind] = {"test_acc_seeds": accs, "test_acc": float(np.mean(accs)), "params": sum(p.numel() for p in model.parameters()),
                     "macs": macs, "input": list(shape)}
        if kind != "edge":
            res[kind]["latency_ms_estimate_gap8"] = macs / GAP8_MACS_PER_S * 1000
            res[kind]["latency_ms_laptop_cpu"] = latency_ms(model.cpu(), shape, "cpu")
        else:
            res[kind]["latency_ms_measured_gpu"] = latency_ms(model.to(dev), shape, dev)
            res[kind]["latency_ms_laptop_cpu"] = latency_ms(model.cpu(), shape, "cpu", reps=50)
        print(json.dumps(res[kind]), flush=True)
    with open(os.path.join(DATA, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
