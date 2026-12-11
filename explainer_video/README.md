# Project explainer video (3b1b manim / manimgl)

A 35.8-minute animated explainer of the whole project for viewers with no background.
On-screen captions carry the narration; there is no audio.

| Ch. | Scene | Content |
|---|---|---|
| 0 | `C00_Intro` | Title, chapter list |
| 1 | `C01_Problem` | Tiny drone, onboard vs offload, deadline, latency parts |
| 2 | `C02_Score` | +1 / 0 / −1 reward, floor 0.75, ceiling 0.95 |
| 3 | `C03_Contestants` | Ping, RSSI; always-on/off, ping rule, probe rule, oracle, PPO |
| 4 | `C04_RL` | RL loop, neural network, PPO |
| 5 | `C05_FairTest` | Separate seeds, paired CIs, 3 seeds, sanity checks |
| 6 | `C06_Stage1` | Gymnasium sim, q dial, patterns, hidden drops, generalization |
| 7 | `C07_Isaac` | Isaac arena, rounds 1–4, Fourier features, caveats |
| 8 | `C08_ESP32` | ESP32 recorder, 13-spot map, recorded walk (real data), clue correlations |
| 9 | `C09_Replay` | Trace replay at 100/60 ms, generated worlds |
| 10 | `C10_IsaacApartment` | Isaac apartment, flight test, follow-ups |
| 11 | `C11_Teams` | Teams of 3 sharing WiFi; teammate-aware PPO |
| 12 | `C12_Perception` | Rendered frames, measured accuracies |
| 13 | `C13_Summary` | Scorecard, five take-aways, what's missing |

All numbers come from `memory/` notes and `runs/` result tables. `data/flight_trace.json` and
`data/spots.json` are exported from `runs/esp32/20261115_173032_flight1.csv` and `esp32/spots.json`.

## Render
```bash
./render.sh        # 1080p → out/hd/MRS_project_explained.mp4 (+ one mp4 per chapter)
./render.sh -l     # 480p preview → out/low/
# one chapter:
conda activate manim && manimgl part3_real_wifi.py C08_ESP32 -w --hd --video_dir out/hd
```

## Environment
Conda env `manim` (Python 3.11): `ffmpeg` and `manimpango` from conda-forge, `manimgl` 1.7.2 and
`setuptools<70` from pip. No LaTeX is installed, so the scenes use `Text` only (no `Tex`, `Brace`).

## Gotchas (manimgl 1.7.2)
- `Text(color=...)` and `Dot(color=...)` are ignored; `common.T` and `common.Dot` pass `fill_color`.
- Without `-w`, manimgl opens a live window and waits; always render with `-w`.
- `arrange_in_grid` takes `h_buff` / `v_buff`, not a tuple.
