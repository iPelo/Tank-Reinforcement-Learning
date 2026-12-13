import numpy as np
import torch

from tankrl.agent.model import ActorCritic
from tankrl.agent.ppo import RolloutBuffer, compute_gae, ppo_update
from tankrl.bot.actions import HEADS, decode
from tankrl.bot.observation import OBS_DIM
from tankrl.config import TrainConfig


def test_act_returns_valid_action():
    action, logp, value = ActorCritic().act(np.zeros(OBS_DIM, np.float32))
    assert len(action) == len(HEADS)
    assert all(0 <= a < n for a, n in zip(action, HEADS))
    assert set(decode(action)) == {"speed", "turn", "aim_offset", "fire"}


def test_gae_stops_at_episode_end():
    adv, ret = compute_gae([0, 1, 0, 5], [0, 0, 0, 0], [False, True, False, True], 0.99, 0.95)
    assert adv[1] == 1 and adv[3] == 5
    assert np.isclose(adv[0], 0.99 * 0.95 * 1)  # the reward after step 1 does not leak into the first episode


def test_update_runs_and_rewarded_action_gets_likelier():
    torch.manual_seed(0)
    model = ActorCritic()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    obs = np.zeros(OBS_DIM, np.float32)
    for _ in range(5):
        buf = RolloutBuffer()
        for _ in range(256):
            a, logp, v = model.act(obs)
            buf.add(obs, a, logp, v)
            buf.add_reward(1.0 if a[3] == 4 else 0.0)  # reward firing at full power
            buf.end_episode()
        ppo_update(model, opt, buf, TrainConfig(epochs=4))
    with torch.no_grad():
        dists, _ = model.dists(torch.zeros(1, OBS_DIM))
    assert dists[3].probs[0, 4] > 0.3
