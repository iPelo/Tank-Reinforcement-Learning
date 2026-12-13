# Tank RL

A tank for **Robocode Tank Royale** that learns to win with reinforcement learning (PPO).
It plays real Robocode battles against other bots, over and over, until it beats them consistently.

## How it works

```
 python -m tankrl train
        │
        ├── starts the Tank Royale server (Java) in the background, at max speed
        ├── starts the opponent bots (the official Python sample bots)
        ├── connects TankRL (our learning bot) to the server
        └── loop: battle → collect experience → PPO update → save model
```

Every few turns the policy picks:

| Head | Options |
|---|---|
| speed | -8, -4, 0, 4, 8 |
| body turn | -10, -5, 0, 5, 10 deg/turn |
| aim offset | -24 … +24 deg from the enemy (so it can learn to lead shots) |
| fire power | hold, 0.5, 1, 2, 3 |

The radar is a small script that keeps the enemy locked, so the policy always knows where the enemy is.

Rewards: + damage dealt, - damage taken, +2 for winning a round, -2 for dying, a small penalty for hitting walls
(all in `tankrl/bot/rewards.py`).

The trainer faces the bots it loses to more often.

## Project structure

```
tankrl/
├── config.py            paths and training defaults
├── __main__.py          python -m tankrl <command>
├── arena/               everything around a battle
│   ├── tools.py         downloads Tank Royale server, GUI, sample bots into tools/
│   ├── server.py        starts the server and opponent bots, stops them on exit
│   └── controller.py    starts battles over websocket and returns results
├── bot/                 the tank itself
│   ├── observation.py   what the tank sees (26 numbers)
│   ├── actions.py       what the tank can do
│   ├── rewards.py       reward values
│   └── tank.py          the Tank Royale bot (TankRL)
├── agent/               the learning part
│   ├── model.py         actor-critic network
│   ├── ppo.py           rollout buffer and PPO update
│   └── checkpoint.py    save/load models
└── commands/            setup, train, evaluate, play
tests/                   pytest tests
tools/   (not in git)    Tank Royale server, GUI, sample bots
models/  (not in git)    latest.pt, best.pt
logs/    (not in git)    training.csv, server and bot logs
```

## Setup

Needs Python 3.10+ and Java 11+ (check with `java -version`; on a Mac: `brew install openjdk`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m tankrl setup
```

## Usage

```bash
python -m tankrl train                          # vs all sample bots until Ctrl+C
python -m tankrl train --hours 8                # overnight
python -m tankrl train --opponents SpinBot Walls
python -m tankrl train --fresh                  # start from scratch

python -m tankrl evaluate --rounds 20           # win table vs every sample bot
pytest                                          # run the tests
```

Training continues from `models/latest.pt`. The best model so far is saved as `models/best.pt`.
Progress over time is in `logs/training.csv`.

### Watch it fight

1. `java -jar tools/robocode-tankroyale-gui-1.6.0.jar`
2. In the GUI, start a server and set the bot directory to `tools/sample-bots`.
3. In another terminal: `python -m tankrl play`
4. Add TankRL and a sample bot to the battle and start it.

## Roadmap

- [x] Train inside real Robocode Tank Royale against the sample bots
- [ ] Beat every sample bot consistently
- [ ] Train against classic Java Robocode robots
