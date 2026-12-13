from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import pygame

from .entities import Direction, dir_to_vec


Color = tuple[int, int, int]
ShotData = tuple[int, int, int, int, bool]


@dataclass(frozen=True)
class TankPose:
    x: float
    y: float
    direction: Direction
    alive: bool
    cooldown: int


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    ttl: int
    max_ttl: int
    color: Color


class PygameRenderer:
    HUD_WIDTH = 260
    BG = (9, 12, 16)
    BOARD_BG = (22, 27, 31)
    FLOOR_A = (27, 34, 38)
    FLOOR_B = (24, 30, 34)
    GRID = (42, 50, 55)
    WALL = (75, 83, 88)
    WALL_DARK = (38, 43, 47)
    WALL_LIGHT = (116, 126, 130)
    TEXT = (233, 239, 241)
    MUTED = (151, 163, 169)
    PANEL = (15, 20, 26)

    TEAM_THEMES: dict[str, dict[str, Color]] = {
        "blue": {
            "body": (57, 145, 232),
            "accent": (137, 222, 255),
            "dark": (18, 65, 116),
            "glow": (58, 181, 255),
        },
        "red": {
            "body": (228, 86, 72),
            "accent": (255, 179, 93),
            "dark": (112, 31, 29),
            "glow": (255, 115, 84),
        },
        "neutral": {
            "body": (176, 183, 187),
            "accent": (226, 231, 233),
            "dark": (74, 80, 84),
            "glow": (214, 222, 226),
        },
    }

    def __init__(
        self,
        cell_size: int = 34,
        fps: int = 60,
        animation_frames: int = 3,
        show_hud: bool = True,
    ) -> None:
        self.cell_size = max(18, int(cell_size))
        self.fps = max(1, int(fps))
        self.animation_frames = max(1, int(animation_frames))
        self.show_hud = bool(show_hud)
        self._screen: Optional[pygame.Surface] = None
        self._clock: Optional[pygame.time.Clock] = None
        self._font: pygame.font.Font | None = None
        self._small_font: pygame.font.Font | None = None
        self._tiny_font: pygame.font.Font | None = None
        self._screen_shape: tuple[int, int] | None = None
        self._last_step: int | None = None
        self._last_pose: dict[str, TankPose] = {}
        self._particles: list[Particle] = []
        self._last_shot_signature: tuple[tuple[str, ShotData], ...] | None = None
        self._last_shot_step: int | None = None
        self._frame_index = 0

    def init(self, w: int, h: int, title: str = "Tank RL Tactical Replay") -> None:
        pygame.init()
        pygame.font.init()

        board_w = w * self.cell_size
        board_h = h * self.cell_size
        hud_w = self.HUD_WIDTH if self.show_hud else 0
        self._screen_shape = (w, h)
        self._screen = pygame.display.set_mode((board_w + hud_w, board_h))
        pygame.display.set_caption(title)
        self._clock = pygame.time.Clock()
        self._font = pygame.font.Font(None, max(22, self.cell_size // 2 + 8))
        self._small_font = pygame.font.Font(None, max(18, self.cell_size // 2 + 2))
        self._tiny_font = pygame.font.Font(None, max(15, self.cell_size // 2 - 2))

    def close(self) -> None:
        pygame.quit()
        self._screen = None
        self._clock = None
        self._font = None
        self._small_font = None
        self._tiny_font = None
        self._screen_shape = None
        self._last_step = None
        self._last_pose = {}
        self._particles = []

    def render(self, env, text: str = "") -> None:
        if env.state is None:
            return

        if self._screen is None or self._screen_shape != (env.w, env.h):
            self.init(env.w, env.h)

        assert self._screen is not None
        assert self._clock is not None

        current_pose = self._capture_pose(env)
        snap_all = self._last_step is None or env.state.steps <= self._last_step
        if snap_all:
            previous_pose = current_pose
        else:
            previous_pose = self._last_pose

        self._spawn_shot_particles(env)

        for frame in range(self.animation_frames):
            self._handle_events()
            self._advance_particles()

            progress = 1.0
            if not snap_all:
                progress = self._ease((frame + 1) / self.animation_frames)

            self._draw_frame(env, text, previous_pose, current_pose, progress)
            pygame.display.flip()
            self._clock.tick(self.fps)
            self._frame_index += 1

        self._last_pose = current_pose
        self._last_step = int(env.state.steps)

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise SystemExit

    def _capture_pose(self, env) -> dict[str, TankPose]:
        assert env.state is not None
        return {
            agent_id: TankPose(
                x=float(tank.x),
                y=float(tank.y),
                direction=tank.dir,
                alive=bool(tank.alive),
                cooldown=int(tank.cooldown),
            )
            for agent_id, tank in env.state.tanks.items()
        }

    @staticmethod
    def _ease(value: float) -> float:
        value = max(0.0, min(1.0, value))
        return value * value * (3.0 - 2.0 * value)

    @staticmethod
    def _dir_angle(direction: Direction) -> float:
        if direction == Direction.N:
            return -math.pi / 2.0
        if direction == Direction.E:
            return 0.0
        if direction == Direction.S:
            return math.pi / 2.0
        return math.pi

    @staticmethod
    def _shortest_angle(start: float, end: float) -> float:
        return (end - start + math.pi) % (2.0 * math.pi) - math.pi

    @staticmethod
    def _theme(team_id: str) -> dict[str, Color]:
        return PygameRenderer.TEAM_THEMES.get(team_id, PygameRenderer.TEAM_THEMES["neutral"])

    def _center(self, x: float, y: float) -> tuple[float, float]:
        cs = self.cell_size
        return x * cs + cs / 2.0, y * cs + cs / 2.0

    def _draw_frame(
        self,
        env,
        text: str,
        previous_pose: dict[str, TankPose],
        current_pose: dict[str, TankPose],
        progress: float,
    ) -> None:
        assert self._screen is not None
        self._screen.fill(self.BG)
        self._draw_board(env)
        self._draw_exploration_trails(env)
        self._draw_sight_lines(env, current_pose, previous_pose, progress)
        self._draw_walls(env)
        self._draw_shots(env)
        self._draw_particles()
        self._draw_tanks(env, previous_pose, current_pose, progress)
        self._draw_hud(env, text)

    def _draw_board(self, env) -> None:
        assert self._screen is not None
        cs = self.cell_size
        board_rect = pygame.Rect(0, 0, env.w * cs, env.h * cs)
        pygame.draw.rect(self._screen, self.BOARD_BG, board_rect)

        pulse = int(4.0 * (math.sin(self._frame_index * 0.08) + 1.0))
        for y in range(env.h):
            for x in range(env.w):
                base = self.FLOOR_A if (x + y) % 2 == 0 else self.FLOOR_B
                color = (base[0] + pulse, base[1] + pulse, base[2] + pulse)
                pygame.draw.rect(self._screen, color, pygame.Rect(x * cs, y * cs, cs, cs))

        for x in range(env.w + 1):
            px = x * cs
            pygame.draw.line(self._screen, self.GRID, (px, 0), (px, env.h * cs), 1)
        for y in range(env.h + 1):
            py = y * cs
            pygame.draw.line(self._screen, self.GRID, (0, py), (env.w * cs, py), 1)

    def _draw_exploration_trails(self, env) -> None:
        if not hasattr(env, "visited_cells"):
            return
        assert self._screen is not None
        overlay = pygame.Surface((env.w * self.cell_size, env.h * self.cell_size), pygame.SRCALPHA)
        radius = max(2, self.cell_size // 10)
        for agent_id, cells in env.visited_cells.items():
            tank = env.state.tanks.get(agent_id)
            team_id = getattr(tank, "team_id", env.team_of(agent_id) if hasattr(env, "team_of") else "neutral")
            color = self._theme(team_id)["glow"]
            for x, y in cells:
                cx, cy = self._center(float(x), float(y))
                pygame.draw.circle(overlay, (*color, 24), (int(cx), int(cy)), radius)
        self._screen.blit(overlay, (0, 0))

    def _draw_sight_lines(
        self,
        env,
        current_pose: dict[str, TankPose],
        previous_pose: dict[str, TankPose],
        progress: float,
    ) -> None:
        assert self._screen is not None
        overlay = pygame.Surface((env.w * self.cell_size, env.h * self.cell_size), pygame.SRCALPHA)
        for agent_id, pose in current_pose.items():
            tank = env.state.tanks[agent_id]
            if not pose.alive:
                continue
            x, y, angle = self._interpolated_transform(agent_id, previous_pose, current_pose, progress)
            start = self._center(x, y)
            end_cell = self._trace_forward_endpoint(env, tank)
            end = self._center(float(end_cell[0]), float(end_cell[1]))
            color = self._theme(getattr(tank, "team_id", "neutral"))["glow"]
            pygame.draw.line(overlay, (*color, 38), (int(start[0]), int(start[1])), (int(end[0]), int(end[1])), 2)

            forward = (math.cos(angle), math.sin(angle))
            right = (-forward[1], forward[0])
            nose = (start[0] + forward[0] * self.cell_size * 0.5, start[1] + forward[1] * self.cell_size * 0.5)
            left = (start[0] + right[0] * self.cell_size * 0.35, start[1] + right[1] * self.cell_size * 0.35)
            right_pt = (start[0] - right[0] * self.cell_size * 0.35, start[1] - right[1] * self.cell_size * 0.35)
            pygame.draw.polygon(
                overlay,
                (*color, 13),
                [(int(nose[0]), int(nose[1])), (int(left[0]), int(left[1])), (int(right_pt[0]), int(right_pt[1]))],
            )
        self._screen.blit(overlay, (0, 0))

    def _trace_forward_endpoint(self, env, tank) -> tuple[int, int]:
        dx, dy = dir_to_vec(tank.dir)
        x, y = int(tank.x), int(tank.y)
        last_open = (x, y)
        limit = int(getattr(env, "ray_limit", max(env.w, env.h)))
        for _ in range(limit):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < env.w and 0 <= ny < env.h):
                break
            if (nx, ny) in env.state.walls:
                break
            last_open = (nx, ny)
            x, y = nx, ny
        return last_open

    def _draw_walls(self, env) -> None:
        assert self._screen is not None
        cs = self.cell_size
        for wx, wy in env.state.walls:
            rect = pygame.Rect(wx * cs + 2, wy * cs + 2, cs - 4, cs - 4)
            shadow = rect.move(2, 2)
            pygame.draw.rect(self._screen, (8, 10, 12), shadow, border_radius=max(2, cs // 8))
            pygame.draw.rect(self._screen, self.WALL, rect, border_radius=max(2, cs // 8))
            pygame.draw.line(self._screen, self.WALL_LIGHT, rect.topleft, rect.topright, 2)
            pygame.draw.line(self._screen, self.WALL_DARK, rect.bottomleft, rect.bottomright, 2)
            crack_seed = (wx * 37 + wy * 53) % max(1, cs)
            x0 = rect.left + 4 + crack_seed % max(1, cs // 3)
            y0 = rect.top + 5 + (crack_seed * 2) % max(1, cs // 2)
            pygame.draw.line(
                self._screen,
                (53, 59, 63),
                (x0, y0),
                (min(rect.right - 4, x0 + cs // 4), min(rect.bottom - 4, y0 + cs // 5)),
                1,
            )

    def _draw_shots(self, env) -> None:
        shot = getattr(env, "last_shot", None)
        ttl = int(getattr(env, "last_shot_ttl", 0))
        if not shot or ttl <= 0:
            return

        assert self._screen is not None
        overlay = pygame.Surface((env.w * self.cell_size, env.h * self.cell_size), pygame.SRCALPHA)
        fade = max(0.12, min(1.0, ttl / 6.0))

        for who, shot_data in shot.items():
            x0, y0, x1, y1, hit = shot_data
            shooter = env.state.tanks.get(who)
            shooter_team = getattr(shooter, "team_id", "neutral") if shooter is not None else "neutral"
            theme = self._theme(shooter_team)
            color = theme["accent"] if hit else theme["glow"]
            p0 = self._center(float(x0), float(y0))
            p1 = self._center(float(x1), float(y1))

            for width, alpha in ((16, 42), (9, 92), (4, 225)):
                pygame.draw.line(
                    overlay,
                    (*color, int(alpha * fade)),
                    (int(p0[0]), int(p0[1])),
                    (int(p1[0]), int(p1[1])),
                    max(1, width),
                )
            pygame.draw.circle(overlay, (*color, int(170 * fade)), (int(p0[0]), int(p0[1])), max(4, self.cell_size // 5))
            if hit:
                for radius, alpha in ((self.cell_size * 0.55, 80), (self.cell_size * 0.32, 155), (self.cell_size * 0.16, 230)):
                    pygame.draw.circle(overlay, (*color, int(alpha * fade)), (int(p1[0]), int(p1[1])), int(radius), 2)

        self._screen.blit(overlay, (0, 0))

    def _spawn_shot_particles(self, env) -> None:
        shot = getattr(env, "last_shot", None)
        ttl = int(getattr(env, "last_shot_ttl", 0))
        if not shot or ttl <= 0:
            return

        signature = tuple(sorted((str(who), data) for who, data in shot.items()))
        if signature == self._last_shot_signature and not (ttl >= 6 and self._last_shot_step != env.state.steps):
            return

        self._last_shot_signature = signature
        self._last_shot_step = int(env.state.steps)

        for who, shot_data in shot.items():
            x0, y0, x1, y1, hit = shot_data
            shooter = env.state.tanks.get(who)
            team_id = getattr(shooter, "team_id", "neutral") if shooter is not None else "neutral"
            color = self._theme(team_id)["accent" if hit else "glow"]
            muzzle = self._center(float(x0), float(y0))
            impact = self._center(float(x1), float(y1))
            angle = self._dir_angle(shooter.dir) if shooter is not None else 0.0
            for i in range(5):
                spread = (i - 2) * 0.22
                speed = self.cell_size * (0.035 + i * 0.004)
                self._particles.append(
                    Particle(
                        x=muzzle[0],
                        y=muzzle[1],
                        vx=math.cos(angle + spread) * speed,
                        vy=math.sin(angle + spread) * speed,
                        radius=max(2.0, self.cell_size * 0.06),
                        ttl=12,
                        max_ttl=12,
                        color=color,
                    )
                )
            if hit:
                for i in range(18):
                    spark_angle = (math.tau / 18.0) * i + ((x1 * 13 + y1 * 7) % 11) * 0.03
                    speed = self.cell_size * (0.025 + (i % 5) * 0.007)
                    self._particles.append(
                        Particle(
                            x=impact[0],
                            y=impact[1],
                            vx=math.cos(spark_angle) * speed,
                            vy=math.sin(spark_angle) * speed,
                            radius=max(2.0, self.cell_size * 0.055),
                            ttl=18,
                            max_ttl=18,
                            color=color,
                        )
                    )

        if len(self._particles) > 220:
            self._particles = self._particles[-220:]

    def _advance_particles(self) -> None:
        alive: list[Particle] = []
        for particle in self._particles:
            particle.x += particle.vx
            particle.y += particle.vy
            particle.vx *= 0.94
            particle.vy *= 0.94
            particle.ttl -= 1
            if particle.ttl > 0:
                alive.append(particle)
        self._particles = alive

    def _draw_particles(self) -> None:
        if not self._particles:
            return
        assert self._screen is not None
        overlay = pygame.Surface(self._screen.get_size(), pygame.SRCALPHA)
        for particle in self._particles:
            alpha = int(210 * particle.ttl / max(1, particle.max_ttl))
            radius = max(1, int(particle.radius * (0.65 + particle.ttl / max(1, particle.max_ttl))))
            pygame.draw.circle(overlay, (*particle.color, alpha), (int(particle.x), int(particle.y)), radius)
        self._screen.blit(overlay, (0, 0))

    def _draw_tanks(
        self,
        env,
        previous_pose: dict[str, TankPose],
        current_pose: dict[str, TankPose],
        progress: float,
    ) -> None:
        for agent_id, pose in current_pose.items():
            tank = env.state.tanks[agent_id]
            x, y, angle = self._interpolated_transform(agent_id, previous_pose, current_pose, progress)
            if pose.alive:
                self._draw_tank(env, agent_id, tank, x, y, angle)
            else:
                self._draw_wreck(agent_id, tank, x, y, angle)

    def _interpolated_transform(
        self,
        agent_id: str,
        previous_pose: dict[str, TankPose],
        current_pose: dict[str, TankPose],
        progress: float,
    ) -> tuple[float, float, float]:
        current = current_pose[agent_id]
        previous = previous_pose.get(agent_id, current)
        if abs(previous.x - current.x) > 2.0 or abs(previous.y - current.y) > 2.0:
            previous = current

        x = previous.x + (current.x - previous.x) * progress
        y = previous.y + (current.y - previous.y) * progress
        start_angle = self._dir_angle(previous.direction)
        end_angle = self._dir_angle(current.direction)
        angle = start_angle + self._shortest_angle(start_angle, end_angle) * progress
        return x, y, angle

    def _draw_tank(self, env, agent_id: str, tank, x: float, y: float, angle: float) -> None:
        assert self._screen is not None
        cs = self.cell_size
        cx, cy = self._center(x, y)
        team_id = getattr(tank, "team_id", "neutral")
        theme = self._theme(team_id)
        forward = (math.cos(angle), math.sin(angle))
        right = (-forward[1], forward[0])

        shadow = pygame.Rect(0, 0, int(cs * 0.75), int(cs * 0.34))
        shadow.center = (int(cx + cs * 0.06), int(cy + cs * 0.10))
        pygame.draw.ellipse(self._screen, (3, 5, 7), shadow)

        glow_radius = int(cs * 0.58)
        glow = pygame.Surface((glow_radius * 2, glow_radius * 2), pygame.SRCALPHA)
        pygame.draw.circle(glow, (*theme["glow"], 38), (glow_radius, glow_radius), glow_radius)
        self._screen.blit(glow, (int(cx - glow_radius), int(cy - glow_radius)))

        for side in (-1.0, 1.0):
            track_center = (cx + right[0] * side * cs * 0.24, cy + right[1] * side * cs * 0.24)
            track = self._oriented_box(track_center, forward, right, cs * 0.35, cs * 0.075)
            pygame.draw.polygon(self._screen, theme["dark"], track)

        body = self._oriented_box((cx, cy), forward, right, cs * 0.34, cs * 0.23)
        pygame.draw.polygon(self._screen, theme["body"], body)
        pygame.draw.polygon(self._screen, (9, 12, 15), body, 2)

        nose = (
            cx + forward[0] * cs * 0.39,
            cy + forward[1] * cs * 0.39,
        )
        left = (
            cx + right[0] * cs * 0.17 - forward[0] * cs * 0.06,
            cy + right[1] * cs * 0.17 - forward[1] * cs * 0.06,
        )
        right_pt = (
            cx - right[0] * cs * 0.17 - forward[0] * cs * 0.06,
            cy - right[1] * cs * 0.17 - forward[1] * cs * 0.06,
        )
        pygame.draw.polygon(self._screen, theme["accent"], [(int(nose[0]), int(nose[1])), left, right_pt])

        barrel_start = (cx + forward[0] * cs * 0.05, cy + forward[1] * cs * 0.05)
        barrel_end = (cx + forward[0] * cs * 0.54, cy + forward[1] * cs * 0.54)
        pygame.draw.line(
            self._screen,
            (232, 239, 241),
            (int(barrel_start[0]), int(barrel_start[1])),
            (int(barrel_end[0]), int(barrel_end[1])),
            max(3, cs // 8),
        )
        pygame.draw.circle(self._screen, theme["dark"], (int(cx), int(cy)), max(4, cs // 6))
        pygame.draw.circle(self._screen, theme["accent"], (int(cx), int(cy)), max(3, cs // 8))

        if tank.cooldown > 0 and getattr(env, "cooldown_steps", 0) > 0:
            ratio = max(0.0, min(1.0, tank.cooldown / float(env.cooldown_steps)))
            rect = pygame.Rect(0, 0, int(cs * 0.9), int(cs * 0.9))
            rect.center = (int(cx), int(cy))
            pygame.draw.arc(self._screen, (255, 214, 105), rect, -math.pi / 2.0, -math.pi / 2.0 + math.tau * ratio, 3)

        self._draw_agent_badge(agent_id, cx, cy - cs * 0.55, theme["accent"])

    def _draw_wreck(self, agent_id: str, tank, x: float, y: float, angle: float) -> None:
        assert self._screen is not None
        cs = self.cell_size
        cx, cy = self._center(x, y)
        forward = (math.cos(angle), math.sin(angle))
        right = (-forward[1], forward[0])
        body = self._oriented_box((cx, cy), forward, right, cs * 0.31, cs * 0.22)
        pygame.draw.polygon(self._screen, (47, 39, 36), body)
        pygame.draw.polygon(self._screen, (9, 9, 9), body, 2)
        pygame.draw.line(self._screen, (230, 121, 72), (cx - cs * 0.24, cy - cs * 0.24), (cx + cs * 0.24, cy + cs * 0.24), 3)
        pygame.draw.line(self._screen, (230, 121, 72), (cx + cs * 0.24, cy - cs * 0.24), (cx - cs * 0.24, cy + cs * 0.24), 3)
        team_id = getattr(tank, "team_id", "neutral")
        self._draw_agent_badge(agent_id, cx, cy - cs * 0.52, self._theme(team_id)["dark"])

    @staticmethod
    def _oriented_box(
        center: tuple[float, float],
        forward: tuple[float, float],
        right: tuple[float, float],
        half_length: float,
        half_width: float,
    ) -> list[tuple[int, int]]:
        cx, cy = center
        points = []
        for lf, wr in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            px = cx + forward[0] * half_length * lf + right[0] * half_width * wr
            py = cy + forward[1] * half_length * lf + right[1] * half_width * wr
            points.append((int(px), int(py)))
        return points

    def _draw_agent_badge(self, agent_id: str, cx: float, cy: float, color: Color) -> None:
        if self._tiny_font is None:
            return
        badge = self._agent_label(agent_id)
        surf = self._tiny_font.render(badge, True, (8, 11, 14))
        pad_x = 5
        rect = pygame.Rect(0, 0, surf.get_width() + pad_x * 2, surf.get_height() + 3)
        rect.center = (int(cx), int(cy))
        pygame.draw.rect(self._screen, color, rect, border_radius=rect.height // 2)
        self._screen.blit(surf, (rect.x + pad_x, rect.y + 2))

    @staticmethod
    def _agent_label(agent_id: str) -> str:
        if agent_id == "player":
            return "P"
        if agent_id == "ally":
            return "A"
        if agent_id.startswith("enemy_"):
            return "E" + agent_id.rsplit("_", 1)[-1]
        if agent_id == "enemy":
            return "E"
        return agent_id[:2].upper()

    def _draw_hud(self, env, text: str) -> None:
        if not self.show_hud:
            if text:
                self._draw_corner_text(text)
            return

        assert self._screen is not None
        assert self._font is not None
        assert self._small_font is not None
        assert self._tiny_font is not None

        board_w = env.w * self.cell_size
        board_h = env.h * self.cell_size
        panel = pygame.Rect(board_w, 0, self.HUD_WIDTH, board_h)
        pygame.draw.rect(self._screen, self.PANEL, panel)
        pygame.draw.line(self._screen, (44, 53, 60), (board_w, 0), (board_w, board_h), 2)

        x = board_w + 18
        y = 18
        title = self._font.render("Tank RL", True, self.TEXT)
        self._screen.blit(title, (x, y))
        y += title.get_height() + 4
        subtitle = self._tiny_font.render("tactical replay", True, self.MUTED)
        self._screen.blit(subtitle, (x, y))
        y += 28

        y = self._draw_stat_row("layout", str(env.layout_name), x, y)
        y = self._draw_stat_row("phase", str(env.state.phase), x, y)
        y = self._draw_stat_row("step", f"{env.state.steps}/{env.max_steps}", x, y)
        y += 8

        progress = env.state.steps / max(1, env.max_steps)
        self._draw_bar(x, y, self.HUD_WIDTH - 36, 8, progress, (103, 226, 166))
        y += 26

        for team_id in env.team_ids():
            theme = self._theme(team_id)
            total = sum(1 for tank in env.state.tanks.values() if getattr(tank, "team_id", "neutral") == team_id)
            alive = sum(1 for tank in env.state.tanks.values() if getattr(tank, "team_id", "neutral") == team_id and tank.alive)
            pygame.draw.circle(self._screen, theme["body"], (x + 6, y + 8), 6)
            row = self._small_font.render(f"{team_id.upper()} {alive}/{total}", True, self.TEXT)
            self._screen.blit(row, (x + 18, y))
            y += 22

            for agent_id, tank in env.state.tanks.items():
                if getattr(tank, "team_id", "neutral") != team_id:
                    continue
                status = "ready" if tank.cooldown == 0 else f"cd {tank.cooldown}"
                alive_text = "alive" if tank.alive else "out"
                line = self._tiny_font.render(f"{self._agent_label(agent_id):>2}  {alive_text:<5}  {status}", True, self.MUTED)
                self._screen.blit(line, (x + 20, y))
                y += 17
            y += 10

        if text:
            y += 4
            pygame.draw.line(self._screen, (44, 53, 60), (x, y), (board_w + self.HUD_WIDTH - 18, y), 1)
            y += 12
            for line in self._wrap_text(text, self._tiny_font, self.HUD_WIDTH - 36):
                surf = self._tiny_font.render(line, True, self.TEXT)
                self._screen.blit(surf, (x, y))
                y += surf.get_height() + 3

    def _draw_corner_text(self, text: str) -> None:
        assert self._screen is not None
        if self._small_font is None:
            return
        surf = self._small_font.render(text, True, self.TEXT)
        bg = pygame.Rect(8, 8, surf.get_width() + 16, surf.get_height() + 10)
        pygame.draw.rect(self._screen, (5, 8, 11), bg, border_radius=6)
        self._screen.blit(surf, (bg.x + 8, bg.y + 5))

    def _draw_stat_row(self, label: str, value: str, x: int, y: int) -> int:
        assert self._small_font is not None
        assert self._tiny_font is not None
        label_surf = self._tiny_font.render(label.upper(), True, self.MUTED)
        value_surf = self._small_font.render(value, True, self.TEXT)
        self._screen.blit(label_surf, (x, y))
        self._screen.blit(value_surf, (x, y + 11))
        return y + 36

    def _draw_bar(self, x: int, y: int, w: int, h: int, value: float, color: Color) -> None:
        assert self._screen is not None
        value = max(0.0, min(1.0, value))
        rect = pygame.Rect(x, y, w, h)
        pygame.draw.rect(self._screen, (34, 41, 47), rect, border_radius=h // 2)
        fill = pygame.Rect(x, y, max(1, int(w * value)), h)
        pygame.draw.rect(self._screen, color, fill, border_radius=h // 2)

    @staticmethod
    def _wrap_text(text: str, font: pygame.font.Font, max_width: int) -> list[str]:
        words = text.split()
        if not words:
            return []
        lines: list[str] = []
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if font.size(candidate)[0] <= max_width:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
        return lines
