"""Reward values in one place, so they are easy to tune."""

DAMAGE_SCALE = 16.0   # reward = damage / DAMAGE_SCALE for hits, minus the same for being hit
WALL_HIT = -0.05
ROUND_WIN = 2.0
ROUND_DEATH = -2.0
