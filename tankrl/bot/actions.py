"""Discrete action choices. The policy picks one option from each table every few turns."""

MOVE = (-8.0, -4.0, 0.0, 4.0, 8.0)                            # target speed (units/turn)
TURN = (-10.0, -5.0, 0.0, 5.0, 10.0)                          # body turn rate (deg/turn, + = left)
AIM = (-24.0, -14.0, -7.0, -3.0, 0.0, 3.0, 7.0, 14.0, 24.0)  # gun offset from enemy bearing (deg)
FIRE = (0.0, 0.5, 1.0, 2.0, 3.0)                             # bullet power (0 = hold fire)

HEADS = (len(MOVE), len(TURN), len(AIM), len(FIRE))
ACTION_REPEAT = 3        # the policy decides every N turns, the bot repeats the last choice in between
FIRE_TOLERANCE = 4.0     # only fire when the gun is within this many degrees of the aim point


def decode(action):
    """Turn the policy's index per head into concrete commands."""
    m, t, a, f = (int(i) for i in action)
    return {"speed": MOVE[m], "turn": TURN[t], "aim_offset": AIM[a], "fire": FIRE[f]}
