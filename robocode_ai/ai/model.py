"""Actor-critic network with one categorical head per action group (MultiDiscrete actions)."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn


class ActorCritic(nn.Module):
    """Two tanh hidden layers shared by the policy heads and the value head.

    obs_dim: length of the observation vector
    heads:   number of options in each action group, e.g. (6, 4, 4, 4, 6)
    """

    def __init__(self, obs_dim: int, heads: Sequence[int], hidden: int = 128):
        super().__init__()
        self.obs_dim = obs_dim
        self.heads = tuple(int(h) for h in heads)
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, sum(self.heads))
        self.v = nn.Linear(hidden, 1)

    def forward(self, obs):
        h = self.body(obs)
        return torch.split(self.pi(h), self.heads, dim=-1), self.v(h).squeeze(-1)

    def dists(self, obs):
        logits, value = self(obs)
        return [torch.distributions.Categorical(logits=l) for l in logits], value

    @torch.no_grad()
    def act(self, obs: np.ndarray, greedy: bool = False):
        """Returns (action index per head, summed log prob, value estimate) for one observation."""
        dists, value = self.dists(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        acts = [d.probs.argmax(-1) if greedy else d.sample() for d in dists]
        logp = sum(d.log_prob(a) for d, a in zip(dists, acts))
        return np.array([int(a) for a in acts]), float(logp), float(value)
