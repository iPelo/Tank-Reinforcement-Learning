"""Rollout buffer, GAE and the clipped PPO update (CleanRL style, multi-head categorical actions)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 6
    minibatch: int = 256
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5


class RolloutBuffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.obs, self.act, self.logp, self.val, self.rew, self.done = [], [], [], [], [], []

    def __len__(self):
        return len(self.obs)

    def add(self, obs, act, logp, val):
        self.obs.append(obs); self.act.append(act); self.logp.append(logp); self.val.append(val)
        self.rew.append(0.0); self.done.append(False)

    def add_reward(self, r: float):
        """Rewards arrive after the decision they belong to, so they go on the last step."""
        if self.rew:
            self.rew[-1] += r

    def end_episode(self):
        if self.done:
            self.done[-1] = True


def compute_gae(rew, val, done, gamma, lam):
    n = len(rew)
    adv = np.zeros(n, np.float32)
    last = 0.0
    for t in reversed(range(n)):
        terminal = done[t] or t == n - 1
        next_v = 0.0 if terminal else val[t + 1]
        delta = rew[t] + gamma * next_v - val[t]
        last = delta + gamma * lam * (0.0 if terminal else 1.0) * last
        adv[t] = last
    return adv, adv + np.asarray(val, np.float32)


def ppo_update(model, opt, buf: RolloutBuffer, cfg: PPOConfig) -> dict:
    adv, ret = compute_gae(np.array(buf.rew, np.float32), np.array(buf.val, np.float32),
                           np.array(buf.done), cfg.gamma, cfg.gae_lambda)
    obs = torch.as_tensor(np.array(buf.obs), dtype=torch.float32)
    act = torch.as_tensor(np.array(buf.act), dtype=torch.long)
    old_logp = torch.as_tensor(np.array(buf.logp), dtype=torch.float32)
    adv_t = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8))
    ret_t = torch.as_tensor(ret)
    stats = {}
    for _ in range(cfg.epochs):
        for idx in torch.randperm(len(buf)).split(cfg.minibatch):
            dists, v = model.dists(obs[idx])
            logp = sum(d.log_prob(act[idx, i]) for i, d in enumerate(dists))
            entropy = sum(d.entropy() for d in dists).mean()
            ratio = torch.exp(logp - old_logp[idx])
            clipped = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip)
            policy_loss = -torch.min(ratio * adv_t[idx], clipped * adv_t[idx]).mean()
            value_loss = ((v - ret_t[idx]) ** 2).mean()
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            stats = {"policy_loss": policy_loss.item(), "value_loss": value_loss.item(), "entropy": entropy.item()}
    return stats
