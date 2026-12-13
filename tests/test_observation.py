import math

from tankrl.bot.observation import OBS_DIM, EnemyState, SelfState, build, direction_to, normalize_relative


def me(**kw):
    base = dict(x=100, y=100, direction=0, gun_direction=0, speed=0, energy=100, gun_heat=0, turn=10,
                arena_w=800, arena_h=600)
    base.update(kw)
    return SelfState(**base)


def test_angles():
    assert direction_to(0, 0, 1, 0) == 0
    assert math.isclose(direction_to(0, 0, 0, 1), 90)
    assert normalize_relative(190) == -170
    assert normalize_relative(-190) == 170


def test_shape_without_enemy():
    obs = build(me(), None)
    assert obs.shape == (OBS_DIM,)
    assert obs[8:].sum() == 0


def test_enemy_straight_ahead():
    enemy = EnemyState(x=300, y=100, direction=90, speed=8, energy=50, turn=10)
    obs = build(me(), enemy)
    assert obs[8] == 1.0                       # enemy known
    assert math.isclose(obs[10], 0, abs_tol=1e-6)  # sin(body bearing) = 0: straight ahead
    assert math.isclose(obs[11], 1, abs_tol=1e-6)
    assert math.isclose(obs[14], 0.2, abs_tol=1e-6)  # 200 units away / 1000
