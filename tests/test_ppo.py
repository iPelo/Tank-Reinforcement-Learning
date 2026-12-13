import numpy as np
import torch

from robocode_ai.ai.model import ActorCritic
from robocode_ai.training import checkpoint
from robocode_ai.training.ppo import PPOConfig, RolloutBuffer, compute_gae, ppo_update

OBS_DIM = 12
HEADS = (6, 4, 4, 4, 6)


def test_act_returns_one_valid_index_per_head():
    action, logp, value = ActorCritic(OBS_DIM, HEADS).act(np.zeros(OBS_DIM, np.float32))
    assert len(action) == len(HEADS)
    assert all(0 <= a < n for a, n in zip(action, HEADS))
    assert logp <= 0


def test_gae_stops_at_episode_end():
    adv, ret = compute_gae([0, 1, 0, 5], [0, 0, 0, 0], [False, True, False, True], 0.99, 0.95)
    assert adv[1] == 1 and adv[3] == 5
    assert np.isclose(adv[0], 0.99 * 0.95 * 1)  # the reward after step 1 does not leak into the first episode


def test_update_runs_and_rewarded_action_gets_likelier():
    torch.manual_seed(0)
    model = ActorCritic(OBS_DIM, HEADS)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    obs = np.zeros(OBS_DIM, np.float32)
    for _ in range(5):
        buf = RolloutBuffer()
        for _ in range(256):
            a, logp, v = model.act(obs)
            buf.add(obs, a, logp, v)
            buf.add_reward(1.0 if a[4] == 5 else 0.0)  # reward the strongest option of the last head
            buf.end_episode()
        ppo_update(model, opt, buf, PPOConfig(epochs=4))
    with torch.no_grad():
        dists, _ = model.dists(torch.zeros(1, OBS_DIM))
    assert dists[4].probs[0, 5] > 0.3


def test_checkpoint_round_trip(tmp_path):
    model = ActorCritic(OBS_DIM, HEADS)
    checkpoint.save(tmp_path / "m.pt", model, update=7)
    other = ActorCritic(OBS_DIM, HEADS)
    info = checkpoint.load(tmp_path / "m.pt", other)
    assert info["update"] == 7
    for a, b in zip(model.parameters(), other.parameters()):
        assert torch.equal(a, b)
