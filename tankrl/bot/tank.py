"""TankRL, the bot that plays in Tank Royale.

The policy controls speed, body turn, gun aim offset and fire power.
The radar is a simple scripted lock so the policy always gets fresh enemy info."""
from __future__ import annotations

import threading
from dataclasses import dataclass

from robocode_tank_royale.bot_api.bot import Bot
from robocode_tank_royale.bot_api.bot_info import BotInfo
from robocode_tank_royale.bot_api.color import Color

from ..config import BOT_NAME
from . import rewards
from .actions import ACTION_REPEAT, FIRE_TOLERANCE, decode
from .observation import EnemyState, SelfState, build

ENEMY_STALE_TURNS = 8


@dataclass
class RoundResult:
    won: bool
    damage_dealt: float
    damage_taken: float
    turns: int


class TankRL(Bot):
    def __init__(self, model, buffer=None, greedy=False, server_url=None):
        super().__init__(BotInfo(name=BOT_NAME, version="0.2", authors=["Ilay"],
                                 game_types={"1v1", "classic", "melee"}), server_url=server_url)
        self.model = model        # agent.model.ActorCritic
        self.buffer = buffer      # agent.ppo.RolloutBuffer, or None when only playing
        self.greedy = greedy
        self.lock = threading.Lock()
        self.results: list[RoundResult] = []
        self._first_places = 0
        self._reset_round()

    # ---------- round loop ----------
    def _reset_round(self):
        self.enemy: EnemyState | None = None
        self.prev_enemy: EnemyState | None = None
        self.pending_reward = 0.0
        self.dealt = self.taken = 0.0
        self.won = self.finished = False
        self.cmd = {"speed": 0.0, "turn": 0.0, "aim_offset": 0.0, "fire": 0.0}

    def run(self):
        self._reset_round()
        green = Color.from_rgb(0x22, 0xAA, 0x55)
        self.body_color = self.turret_color = self.radar_color = green
        self.adjust_gun_for_body_turn = True
        self.adjust_radar_for_gun_turn = True
        self.adjust_radar_for_body_turn = True
        turn = 0
        while self.running:
            if turn % ACTION_REPEAT == 0:
                self._decide()
            self._apply()
            self.go()
            turn += 1

    def _snapshot(self) -> SelfState:
        return SelfState(self.x, self.y, self.direction, self.gun_direction, self.speed, self.energy,
                         self.gun_heat, self.turn_number, float(self.arena_width), float(self.arena_height))

    def _decide(self):
        obs = build(self._snapshot(), self.enemy, self.prev_enemy)
        action, logp, value = self.model.act(obs, greedy=self.greedy)
        if self.buffer is not None:
            with self.lock:
                self.buffer.add_reward(self.pending_reward)
                self.buffer.add(obs, action, logp, value)
            self.pending_reward = 0.0
        self.cmd = decode(action)
        self.target_speed = self.cmd["speed"]
        self.turn_rate = self.cmd["turn"]

    def _apply(self):
        e = self.enemy
        if e is None or self.turn_number - e.turn >= ENEMY_STALE_TURNS:
            self.radar_turn_rate = 45.0     # lost the enemy: spin radar to find it
            self.gun_turn_rate = 0.0
            return
        gun_error = self.gun_bearing_to(e.x, e.y) + self.cmd["aim_offset"]
        self.gun_turn_rate = max(-20.0, min(20.0, gun_error))
        radar_b = self.radar_bearing_to(e.x, e.y)
        self.radar_turn_rate = max(-45.0, min(45.0, radar_b * 2.0 if radar_b else 45.0))
        power = self.cmd["fire"]
        if power > 0 and self.gun_heat == 0 and abs(gun_error) < FIRE_TOLERANCE and self.energy > power:
            self.set_fire(power)

    # ---------- events ----------
    def on_scanned_bot(self, ev):
        self.prev_enemy = self.enemy
        self.enemy = EnemyState(ev.x, ev.y, ev.direction, ev.speed, ev.energy, self.turn_number)

    def on_bullet_hit(self, ev):
        self.dealt += ev.damage
        self.pending_reward += ev.damage / rewards.DAMAGE_SCALE

    def on_hit_by_bullet(self, ev):
        self.taken += ev.damage
        self.pending_reward -= ev.damage / rewards.DAMAGE_SCALE

    def on_hit_wall(self, ev):
        self.pending_reward += rewards.WALL_HIT

    def on_won_round(self, ev):
        self.won = True
        self._finish(rewards.ROUND_WIN)

    def on_death(self, ev):
        self._finish(rewards.ROUND_DEATH)

    def on_game_started(self, ev):
        self._first_places = 0

    def on_round_ended(self, ev):
        # results are totals for the whole battle: a new first place means we won this round
        firsts = getattr(ev.results, "first_places", self._first_places)
        if firsts > self._first_places:
            self.won = True
        self._first_places = firsts
        self._finish(rewards.ROUND_WIN if self.won else 0.0)

    def _finish(self, bonus):
        if self.finished:
            return
        self.finished = True
        self.results.append(RoundResult(self.won, self.dealt, self.taken, self.turn_number))
        if self.buffer is not None:
            with self.lock:
                self.buffer.add_reward(self.pending_reward + bonus)
                self.buffer.end_episode()
        self.pending_reward = 0.0
