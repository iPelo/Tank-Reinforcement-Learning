# AIBot, the AI robot

`rcai.AIBot` is the robot the network will drive. Milestone 2 built its body: sensors, the observation vector,
telemetry and the movement, gun, radar and energy modules from ObiWanCleanobi. A fixed rule (`RuleBrain`) makes the
decisions until the network exists (Milestone 3), and it makes the choices ObiWanCleanobi makes, so AIBot with the
rule plays like ObiWanCleanobi ([benchmark](benchmarks/milestone-2.md)).

Code: `robot/src/main/java/rcai/`, Java 11 bytecode, only the Robocode API. Tests: `robot/src/test/java/rcai/`
(`./gradlew :robot:test`).

## One turn

```
every turn                         every 4 turns (a decision)
-------------------------------    ------------------------------------------------------------
events -> sensors                  features -> observation (59 numbers, spec aibot-v1)
target choice                      brain -> 5 choices: movement, risk, target, gun, power
radar, movement, gun, energy       one telemetry line: observation, choices, log-prob, value
```

The modules act every turn on the last decision. The brain decides every `AIBot.INTERVAL` = 4 turns (k in the design):
at turns 0, 4, 8, ... of each round. A skipped turn delays a decision by one turn.

## Packages

| Package | What |
|---|---|
| `rcai.AIBot` | the robot: copies its state into the sensors, runs the modules, asks the brain, prints telemetry |
| `sensors` | `Sensors`: our state (`Self`), every enemy (`Enemy`), enemy shots seen as energy drops (`EnemyWave`), hit and shot history |
| `brain` | `Features` (the observation), `Action` (the choices), `Brain` (the interface the network will implement), `RuleBrain` |
| `movement` | `Movement` (the six modes), `MinRisk`, `WaveSurfer` |
| `targeting` | `Targeting` (four guns and GuessFactor learning), `TargetChooser`, `GunStats` |
| `radar` | `Radar`: spin in a melee, lock on in a duel |
| `energy` | `EnergyManager`: bullet power and when to fire |
| `telemetry` | `Telemetry`: the RCAI1 lines ([format](protocol-v1.md#telemetry-format-rcai1)) |

The modules read our state from `Sensors.self` instead of calling the robot, so each one can be tested without a
battle. What a gun or the wave surfer learned about an enemy is kept in static maps by enemy name, so it carries over
from round to round within a battle (Robocode loads the robot's classes again for every battle).

## What the brain chooses

| Head | Options (index order) | Carried out by |
|---|---|---|
| movement | min risk, hold a corner, orbit the target, wave surf, approach (ram), retreat from the crowd | `Movement` |
| risk | cautious, normal, aggressive: enemy weights in minimum risk, and the orbit distance (450 to 650, 350 to 550, 150 to 300 px) | `Movement`, `MinRisk` |
| target | keep the current one, nearest, weakest, most dangerous | `TargetChooser` |
| gun | head-on, linear, circular, GuessFactor | `Targeting` |
| power | hold, 0.1, by distance, 0.5, 1, 1.5, 2, 3 | `EnergyManager` |

`config/features/aibot-v1.json` lists the same options for Python. "By distance" is ObiWanCleanobi's rule: 450 /
distance, or 700 / distance with more than 3 enemies, at most 3, at most 1 below 15 energy, worked out every turn.
Whatever the choice, the energy manager never fires more than it takes to kill the target (its energy / 4 + 0.1),
and fires only when the gun is cool, aimed within 5 degrees, the target was seen in the last 10 turns and we keep at
least the power + 0.1 energy.

The power head has 8 options instead of the 6 in the design (hold, 0.5, 1, 1.5, 2, 3): with those 6 the rule could
not play like ObiWanCleanobi in duels. Rounding its distance-based power and firing 0.5 where it fires 0.1 cost a lot:
in 240 duel rounds each, AIBot won 29 % against Chaos (ObiWanCleanobi 54 %) and 26 % against ObiWanCleanobi itself.
With "0.1" and "by distance" it won 60 % and 55 %.

## The fixed rule

`RuleBrain` chooses what ObiWanCleanobi does:

- movement: minimum risk while 2 or more enemies are left, wave surfing in a duel; risk: normal; target: keep
- gun: circular, or GuessFactor once its virtual bullets hit this enemy more often (with 4 or fewer enemies left)
- power: by distance, or 0.1 once we keep missing this enemy (under 15 % hits after 8 shots, 4 or fewer enemies left)

## The modules (from ObiWanCleanobi)

- **Minimum risk**: keep a destination; every turn try 30 random points 100 to 200 px away and go to the least risky.
  A point is risky near strong enemies, on the line between us and an enemy, and four times as risky where we would
  be an enemy's nearest robot. "Hold a corner" is the same around the safest corner.
- **Orbit**: move at right angles to the target, turned away when closer than the band, towards it when farther.
- **Wave surfing**: for the enemy wave that reaches us first, simulate orbiting both ways until it passes and take the
  way that ends where this enemy has hit us less. Hits are counted per enemy in 31 GuessFactor bins.
- **Retreat** (new): anti-gravity away from every enemy and from the walls. **Approach** (new): drive at the target.
- Every mode but approach steers along the walls. The orbit direction flips at random (4 % per turn) in a melee, at
  each enemy shot in a duel, and when we ram a robot.
- **Guns**: head-on and linear (new), circular (keeps the enemy's turn rate), GuessFactor (31 bins; every turn the
  target is scanned a virtual wave records where each gun would have aimed, so each gun gets virtual hits).
- **Target choice**: "keep" is ObiWanCleanobi's rule: switch at a scan when the target was not seen for 16 turns or
  the scanned enemy is 100 px closer. The other three pick the best enemy seen in the last 16 turns, every turn.
- **Radar**: spin while 2 or more enemies are left; in a duel turn twice the angle to the enemy at each scan.

What differs from ObiWanCleanobi on purpose: enemy waves are detected for every enemy (ObiWanCleanobi only in a duel),
an enemy's energy is corrected when its bullet hits us (it gains 3 x power, which would hide its next shot), and the
GuessFactor gun aims with the target's last known state in turns without a scan.

## Observation: aibot-v1

59 numbers, built only from what the robot knows (never the runner's privileged data). The full list with each
value's meaning and scale is `config/features/aibot-v1.json`; a Java test checks that `Features.NAMES` has the same
names in the same order.

| Group | Values |
|---|---|
| own (13) | x, y, heading (sin, cos), velocity, energy, gun heat, distance to each wall (up to 200 px), to the nearest corner, orbit direction |
| 3 enemies (10 each) | present, distance, bearing relative to our heading (sin, cos), lateral and advancing speed, energy, energy drop (it probably fired), turns since the last scan, is our target |
| crowd (8) | enemies left, distance to the nearest, enemies within 200 px, enemies in each 90 degree sector around our heading, distance to the centre |
| history (4) | our hit rate (last 20 bullets), hits taken, damage taken and shots fired in the last 50 turns |
| battle (2) | round, turn in the round |
| danger (2) | enemy waves coming at us, turns until the nearest one arrives |

The enemy slots hold the three most threatening enemies: (energy + 10) / max(distance, 50), doubled if we are the
robot nearest to it. Empty slots are all 0.

## Telemetry

At the start of each round:

```
RCAI1|I|0|0|robot=AIBot;spec=aibot-v1;obs=59;heads=6,3,4,4,8;interval=4;brain=rule;others=15
```

One D line per decision (observation, the five choices, log-prob and value; `-` while the brain is the rule), and
one S line per round with the time the robot spent per turn, all events included:

```
RCAI1|S|2|1104|event=death;decisions=276;turns=1104;skipped=0;max_us=212;mean_us=14.1;p99_us=150
```

`python -m robocode_ai battle rcai.AIBot sample.Walls sample.SpinBot` runs a battle and counts the lines.
