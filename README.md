<h1 align="center">
  <a href="https://github.com/iPelo/Tank-Reinforcement-Learning">
    TANK-REINFORCEMENT-LEARNING
  </a>
</h1>

<p align="center">
  A small tank self-play RL project I built for fun as a university student.
</p>

<p align="center">
  <img src="https://img.shields.io/github/last-commit/iPelo/Tank-Reinforcement-Learning?style=for-the-badge" alt="Last Commit">
  <img src="https://img.shields.io/github/stars/iPelo/Tank-Reinforcement-Learning?style=for-the-badge" alt="Stars">
  <img src="https://img.shields.io/github/forks/iPelo/Tank-Reinforcement-Learning?style=for-the-badge" alt="Forks">
  <img src="https://img.shields.io/github/issues/iPelo/Tank-Reinforcement-Learning?style=for-the-badge" alt="Issues">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white&style=for-the-badge" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-PPO-EE4C2C?logo=pytorch&logoColor=white&style=for-the-badge" alt="PyTorch PPO">
  <img src="https://img.shields.io/badge/Env-Hidden%20Info-0E7490?style=for-the-badge" alt="Hidden Info">
  <img src="https://img.shields.io/badge/Training-Self%20Play-15803D?style=for-the-badge" alt="Self Play">
  <img src="https://img.shields.io/badge/Render-Pygame-7C3AED?style=for-the-badge" alt="Pygame">
</p>

<p align="center">
  <img src="https://github-readme-stats.vercel.app/api/pin/?username=iPelo&repo=Tank-Reinforcement-Learning&theme=transparent&hide_border=true" alt="Repository Widget">
</p>

---

## Table of Contents
- [About](#about)
- [What It Does Now](#what-it-does-now)
- [Current Environment](#current-environment)
- [Project Structure](#project-structure)
- [Local Setup](#local-setup)
- [Training](#training)
- [Evaluation](#evaluation)
- [Checkpoints](#checkpoints)
- [Notes](#notes)

---

## About

This repo started as a simple tank RL experiment and slowly turned into a bigger self-play project.

It is still a fun side project, not a polished research framework. I mainly use it to experiment with:

- PPO self-play
- hidden-information tank combat
- recurrent policies
- checkpoint evaluation
- making the agents look a little less stupid over time

Right now the main focus is `1v1` hidden-information training. Multi-agent layouts exist in the codebase, but `1v1` is still the cleanest and most useful setup to train and watch.

---

## What It Does Now

- Symmetric `AI vs AI` tank combat
- Random wall maps with reachable spawns
- Hidden-information observations
- Recurrent or feedforward actor-critic policies
- Self-play training with PPO
- Optional opponent-pool snapshots and frozen-opponent matches
- Checkpoint match evaluation
- League report and baseline validation tools
- Animated Pygame rendering for watching matches as tactical replays

---

## Current Environment

### Action Space

The agents use a discrete action space with `6` actions:

- `NOOP`
- `LEFT`
- `RIGHT`
- `FWD`
- `BWD`
- `SHOOT`

### Main Rules

- Tanks move simultaneously
- Shots are ray-based
- Walls block movement and shots
- Shooting has cooldown
- Episodes end on a kill or max step limit

### Hidden-Information Setup

The agents do not always know where the enemy is.

The observation includes things like:

- wall-distance features
- enemy directional rays only when the enemy is actually visible
- own position, direction, cooldown, and step progress
- recent combat event cues
- last-seen enemy direction cues
- exploration progress

### Arena Defaults

Current default arena sizes are layout-based:

- `1v1`: `21 x 21`
- `1v2`: `17 x 17`
- `2v2`: `19 x 19`

For now, the best place to train is still:

- `phase 2`
- `layout 1v1`
- recurrent self-play

---

## Project Structure

```bash
src/
├── agents/
│   ├── __init__.py
│   ├── policy.py
│   └── scripted_baselines.py
├── evaluation/
│   ├── __init__.py
│   ├── baseline_validation.py
│   ├── checkpoint_match.py
│   ├── eval_match.py
│   └── league_report.py
├── scripts/
│   ├── __init__.py
│   ├── eval.py
│   ├── league_report.py
│   ├── match_eval.py
│   ├── train.py
│   ├── validate_baseline.py
│   └── models/
├── training/
│   ├── __init__.py
│   ├── buffer.py
│   ├── ppo.py
│   └── self_play.py
└── __init__.py
```

Important files:

- `src/agents/policy.py`
  Feedforward and recurrent actor-critic models.

- `src/training/self_play.py`
  Main training loop, checkpoint handling, opponent-pool logic, and progression rules.

- `src/training/ppo.py`
  PPO update logic for both standard and recurrent training.

- `src/evaluation/eval_match.py`
  Random eval, trained-model eval, render mode, and visible combat diagnostics.

- `src/evaluation/checkpoint_match.py`
  Checkpoint-vs-checkpoint evaluation.

- `src/evaluation/league_report.py`
  Compact comparison against meaningful saved opponents.

---

## Local Setup

You do not need Docker for this project.

If someone pulls the repo from GitHub, they should be able to run it locally with Python and a normal virtual environment.

### Requirements

- Python `3.12`
- `pip`

### Install

```bash
git clone https://github.com/iPelo/Tank-Reinforcement-Learning.git
cd Tank-Reinforcement-Learning

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies currently used:

- `numpy`
- `torch`
- `pygame`

---

## Training

The recommended training path right now is `1v1` only.

### Main Training Run

```bash
python -m src.scripts.train --phase 2 --single-phase --layout 1v1
```

This is the current best default path because:

- it uses recurrent policy defaults
- it keeps the setup focused on `1v1`
- it avoids noisy pool-opponent mixing by default for `1v1`

### Other Useful Variants

Train with explicit pure self-play:

```bash
python -m src.scripts.train \
  --phase 2 \
  --single-phase \
  --layout 1v1 \
  --pool-opponent-prob 0 \
  --self-play-prob 1
```

Train against a fixed checkpoint:

```bash
python -m src.scripts.train \
  --phase 2 \
  --single-phase \
  --layout 1v1 \
  --opponent-checkpoint src/scripts/models/ppo_phase2_best.pt
```

### Training Logs

Training prints:

- update number
- environment steps
- recent returns
- learner/opponent win rates
- draw rate
- self-play vs frozen-opponent mix
- PPO losses, entropy, and KL

For a first run, I usually treat these checkpoints as useful places to stop and inspect:

- around `100` updates
- around `300` updates
- around `600` updates

---

## Evaluation

### Watch The Latest Trained Model

```bash
python -m src.scripts.eval \
  --phase 2 \
  --layout 1v1 \
  --episodes 10 \
  --render \
  --cell-size 34 \
  --render-fps 60 \
  --animation-frames 3 \
  --model src/scripts/models/ppo_phase2_last.pt
```

The renderer now draws interpolated tank motion, glowing shots, hit sparks, sight lines, exploration trails, wall detail, and a compact match HUD. Lower `--animation-frames` for faster playback, or raise `--cell-size` for a larger arena window.

### Quick Eval Of The Latest Model

```bash
python -m src.scripts.eval \
  --phase 2 \
  --layout 1v1 \
  --episodes 3 \
  --model src/scripts/models/ppo_phase2_last.pt
```

### Checkpoint Match

```bash
python -m src.scripts.match_eval \
  --player-model src/scripts/models/ppo_phase2_last.pt \
  --enemy-model src/scripts/models/ppo_phase2_best.pt \
  --phase 2
```

### League Report

```bash
python -m src.scripts.league_report \
  --current-model src/scripts/models/ppo_phase2_last.pt \
  --phase 2 \
  --episodes 12
```

### Baseline Validation

```bash
python -m src.scripts.validate_baseline \
  --candidate-model src/scripts/models/ppo_phase2_last.pt \
  --baseline-model src/scripts/models/ppo_phase2_best.pt \
  --phase 2 \
  --episodes 12
```

### What Eval Prints Now

The main eval output now includes more visible diagnostics, not just returns:

- contact step
- shots fired
- hits landed
- per-episode result
- summary stats at the end

That makes it much easier to see whether the policy is:

- actually finding the enemy
- actually shooting with purpose
- still mostly timing out

---

## Checkpoints

Checkpoints are saved under:

- `src/scripts/models/`

Typical files:

- `ppo_phase2_last.pt`
- `ppo_phase2_best.pt`

Opponent-pool snapshots are saved under:

```bash
src/scripts/models/opponent_pool/
└── phase_2/
    ├── ppo_phase2_upd000020.pt
    ├── ppo_phase2_upd000040.pt
    └── ...
```

The VS Code Run and Debug entries are set up to use:

- `src/scripts/models/ppo_phase2_last.pt`

So if a newer training run overwrites `last`, the debug render/eval entries automatically use the newest saved model.

---

## Notes

- This project is not using Docker right now.
- The current codebase is much better for discrete-grid tank combat than for smooth continuous movement.
- If I ever do true smooth movement and tank physics, that will probably become a separate repo instead of being forced into this one.

---

## Author

Built by [iPelo](https://github.com/iPelo)
