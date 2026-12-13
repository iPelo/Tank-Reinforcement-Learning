"""Builds the feature vector the policy sees. Pure math so it can be tested without a server.

Tank Royale angles are in degrees, 0 = east, counter-clockwise, y axis up."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

OBS_DIM = 26


@dataclass
class SelfState:
    x: float
    y: float
    direction: float
    gun_direction: float
    speed: float
    energy: float
    gun_heat: float
    turn: int
    arena_w: float
    arena_h: float


@dataclass
class EnemyState:
    x: float
    y: float
    direction: float
    speed: float
    energy: float
    turn: int          # turn when last scanned


def normalize_relative(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def direction_to(sx, sy, x, y) -> float:
    return math.degrees(math.atan2(y - sy, x - sx)) % 360.0


def _sc(deg: float):
    r = math.radians(deg)
    return math.sin(r), math.cos(r)


def wall_distance(x, y, w, h) -> float:
    return min(x, w - x, y, h - y)


def build(me: SelfState, enemy: EnemyState | None, prev_enemy: EnemyState | None = None) -> np.ndarray:
    W, H = me.arena_w, me.arena_h
    o = [me.x / W, me.y / H, *_sc(me.direction), me.speed / 8.0, me.energy / 100.0, me.gun_heat / 3.0,
         wall_distance(me.x, me.y, W, H) / 200.0]
    if enemy is None:
        o += [0.0] * (OBS_DIM - len(o))
    else:
        to_enemy = direction_to(me.x, me.y, enemy.x, enemy.y)
        body_b = normalize_relative(to_enemy - me.direction)
        gun_b = normalize_relative(to_enemy - me.gun_direction)
        dist = math.hypot(enemy.x - me.x, enemy.y - me.y)
        rel_head = normalize_relative(enemy.direction - to_enemy)
        lateral = enemy.speed * math.sin(math.radians(rel_head)) / 8.0
        approach = -enemy.speed * math.cos(math.radians(rel_head)) / 8.0
        # an energy drop of 0.1..3 without us hitting usually means the enemy just fired
        fired = 0.0
        if prev_enemy is not None:
            fired = max(0.0, min(3.0, prev_enemy.energy - enemy.energy)) / 3.0
        o += [1.0, min(me.turn - enemy.turn, 30) / 30.0, *_sc(body_b), *_sc(gun_b), dist / 1000.0,
              enemy.energy / 100.0, enemy.speed / 8.0, *_sc(rel_head), lateral, approach, fired,
              (enemy.x - me.x) / W, (enemy.y - me.y) / H, wall_distance(enemy.x, enemy.y, W, H) / 200.0,
              (me.energy - enemy.energy) / 100.0]
    assert len(o) == OBS_DIM, len(o)
    return np.asarray(o, np.float32)
