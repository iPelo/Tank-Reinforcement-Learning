"""Actor-critic network with one categorical head per action table."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..bot.actions import HEADS
from ..bot.observation import OBS_DIM


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 256, heads=HEADS):
        super().__init__()
        self.heads = tuple(heads)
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
        """Returns (action indices, log prob, value estimate) for one observation."""
        dists, value = self.dists(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        acts = [d.probs.argmax(-1) if greedy else d.sample() for d in dists]
        logp = sum(d.log_prob(a) for d, a in zip(dists, acts))
        return np.array([int(a) for a in acts]), float(logp), float(value)
