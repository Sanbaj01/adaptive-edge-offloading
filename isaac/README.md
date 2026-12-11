# Stage 2 (Isaac Lab): position-dependent link

A Crazyflie flies a scripted patrol loop in a 30 m arena with three walls and a
base station. Link quality comes from where the drone is: distance to the base
station, times a penalty for every wall on the line of sight, plus noise and the
same hidden bandwidth drops as `runs/drops_medium`. The latency, accuracy and
reward numbers are Stage 1's (`config/default.yaml`); `isaac/config.yaml` adds the
arena, radio map and patrol.

Question: does knowing position and velocity let PPO anticipate link changes
that pings alone can't, and beat the tuned rules?

Uses the `isaaclab` conda env. Run from the Isaac Lab checkout:

```bash
conda activate isaaclab
cd $ISAACLAB
./isaaclab.sh -p $MRS_PROJECT/isaac/train.py --obs link_pos --seed 0   # ~1 min
./isaaclab.sh -p $MRS_PROJECT/isaac/train.py --obs link --seed 0
./isaaclab.sh -p $MRS_PROJECT/isaac/evaluate.py --ppo pos=runs/isaac/link_pos_s0 link=runs/isaac/link_s0
```

- `offload_env.py`: the DirectRLEnv (observation documented in the class docstring).
- `link_torch.py`: batched port of the Stage 1 latency model, the radio map, the oracle table.
- `models.py`: PPO networks (discrete action) and the evaluation loader.
- `evaluate.py`: tunes the threshold and probe rules on separate seeds, then runs every
  method on identical flights and dice; reports paired 95% CIs against the probe rule.

## Results so far (2026-10-28)

| Setting | Probe rule | Map rule | Best PPO | Oracle |
|---|---|---|---|---|
| Walls + hidden drops (`eval_v2`) | 0.768 | — | 0.768 greedy, 0.773 sampled | 0.809 |
| + interference zones (`eval_zones`) | 0.748 | 0.758 | 0.750 (never offloads) | 0.789 |
| Zones, drops off, raw x/y (`eval_zones_nodrop`) | 0.762 | 0.762 | 0.758 | 0.796 |
| Zones, drops off, Fourier position (`eval_zones_nodrop_enc`) | 0.762 | 0.762 | **0.792** (3/3 seeds) | 0.796 |

Mean reward per tick, 1024 drones x 3 episodes. Drops off = `--set '{"congestion": {"p_start": 0.0}}'`.
`bandit.py` (reward-model diagnostic, no RL) checks whether a signal exists before blaming PPO.

Not yet: camera frames and real perception accuracy, multiple drones, measured radio map.
The wall factor and range are PLACEHOLDERS.
