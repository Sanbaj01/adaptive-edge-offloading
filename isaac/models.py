"""PPO networks for the discrete onboard/offload decision, and a loader for evaluation."""

import glob
import json
import os

import torch
import torch.nn as nn
from skrl.models.torch import CategoricalMixin, DeterministicMixin, Model
from skrl.resources.preprocessors.torch import RunningStandardScaler


def mlp(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(), nn.Linear(64, n_out))


class PolicyNet(CategoricalMixin, Model):
    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        CategoricalMixin.__init__(self, unnormalized_log_prob=True)
        self.net = mlp(observation_space.shape[0], action_space.n)

    def compute(self, inputs, role):
        return self.net(inputs["observations"]), {}


class ValueNet(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        DeterministicMixin.__init__(self, clip_actions=False)
        self.net = mlp(observation_space.shape[0], 1)

    def compute(self, inputs, role):
        return self.net(inputs["observations"]), {}


def load_policy(run_dir, device, sample=False):
    """Policy from a training run: obs (N, 10) -> action (N,). Greedy, or sampled when sample=True.

    Uses the first n_obs features, so a policy trained on obs_mode "link" (6)
    runs in an env that also provides position.
    """
    with open(os.path.join(run_dir, "run.json")) as f:
        meta = json.load(f)
    n_obs = meta["n_obs"]
    if meta.get("kind") == "bandit":
        return _load_bandit(run_dir, n_obs, device)
    from features import FEATURES
    mode = meta.get("obs_mode") or meta.get("args", {}).get("obs")
    idx = torch.tensor(FEATURES[mode] if mode in FEATURES else list(range(n_obs)), device=device)
    assert len(idx) == n_obs, (mode, n_obs)
    ckpt = sorted(glob.glob(os.path.join(run_dir, "**", "checkpoints", "agent_*.pt"), recursive=True),
                  key=lambda p: int(os.path.basename(p)[6:-3]))[-1]
    state = torch.load(ckpt, map_location=device)
    net = mlp(n_obs, 2).to(device)
    net.load_state_dict({k[4:]: v for k, v in state["policy"].items() if k.startswith("net.")})
    sp = state["state_preprocessor"]
    mean, var = sp["running_mean"].float().to(device), sp["running_variance"].float().to(device)

    # own generator, so sampling doesn't shift the env's random draws (keeps methods paired)
    gen = torch.Generator(device=device).manual_seed(0)

    def act(obs, env):
        x = torch.clamp((obs[:, idx] - mean) / torch.sqrt(var + 1e-8), -5.0, 5.0)
        logits = net(x)
        if sample:
            return torch.multinomial(torch.softmax(logits, dim=1), 1, generator=gen).view(-1)
        return logits.argmax(dim=1)

    print(f"loaded {ckpt}")
    return act


def _load_bandit(run_dir, n_obs, device):
    """Greedy policy from bandit.py: argmax of predicted immediate reward."""
    state = torch.load(os.path.join(run_dir, "bandit.pt"), map_location=device)
    net = mlp(n_obs, 2).to(device)
    net.load_state_dict(state["net"])
    mean, std = state["mean"], state["std"]

    def act(obs, env):
        return net((obs[:, :n_obs] - mean) / std).argmax(dim=1)

    return act
