# Milestone 2 benchmark results (Mac)

Measured on 2026-12-13 with commit a26a142, `python -m robocode_ai benchmark skeleton`. Raw JSON stays in
data/benchmarks/ (not in git). How the robot works: [aibot.md](../aibot.md).

Machine: Apple M4 Pro (10 performance + 4 efficiency cores), macOS-27.2.1-arm64-arm-64bit
Robocode 1.13.0 on Java 27.0.1.1, CPU constant 1376694 ns, 10 workers

## In short

- AIBot with the fixed rule plays as well as ObiWanCleanobi: in the class melees of the Milestone 1 baseline (same
  seeds, AIBot in ObiWanCleanobi's seat) it places 7.0 on average against 6.6 for ObiWanCleanobi, with the same score
  share (7.8 % against 8.2 %); against each other 1v1 AIBot wins 48 % of the rounds. discoBot is still the robot to
  beat (mean place 2.8, first in 47 % of the rounds).
- It played 660 rounds against the sample robots without an error, a missing telemetry line or a console line other
  than telemetry. It needs 12 µs per turn on average and 99 % of a round's turns stay under 250 µs; Robocode allows
  1,377 µs.
- Skipped turns: 4 in those 660 rounds (0 in the run before). They come from pauses outside the robot (one turn took
  8.5 ms while 99 % took under 250 µs), and ObiWanCleanobi skips turns as often in the same battles: over three runs,
  1 per 255 rounds for AIBot and 1 per 297 rounds for ObiWanCleanobi.
- AIBot loads and plays on Java 11, 21 and 27 (Java 11 bytecode; on 11 and 21 under Robocode's security manager).
- The power head has 8 options instead of 6 (below): with the 6 in the design, the rule lost far more duels.

## Check: AIBot against every sample robot

10 battles of 6 rounds against each sample robot and 10 melees with all of them, on 5 workers.

- 110 battles (660 rounds): 0 failed, 0 console lines other than telemetry, 4 skipped turns of AIBot (2 rounds)
- Telemetry: 95596 lines from 660 rounds, a decision every 4 turns. All 660 rounds have every decision until AIBot
  died or the round was decided, and every line parses
- Time per turn, measured inside the robot: 12.0 µs on average, 99 % of a round's turns under 250 µs in the worst
  round, 8538 µs at most (the turn of a skipped-turn pause)

| Opponent | Rounds | Rounds won | Skipped turns |
|---|---|---|---|
| Walls | 60 | 1 | 0 |
| SpinBot | 60 | 1 | 2 |
| Crazy | 60 | 1 | 2 |
| Tracker | 60 | 1 | 0 |
| RamFire | 60 | 1 | 0 |
| Fire | 60 | 1 | 0 |
| Corners | 60 | 1 | 0 |
| TrackFire | 60 | 0.733 | 0 |
| VelociRobot | 60 | 1 | 0 |
| SittingDuck | 60 | 1 | 0 |

In the 10 melees with all ten sample robots (60 rounds) AIBot placed first in 95 % of the rounds.

Skipped turns in every battle of the three benchmark runs (most on 10 busy workers): AIBot 31 in 7920 rounds,
ObiWanCleanobi 20 in 5940, discoBot 23 in 1440, RoboDuel 1281 in 1440 (RoboDuel is slow by itself).

## AIBot in ObiWanCleanobi's seat

The Milestone 1 baseline's battles with the same seeds, once with AIBot and once with ObiWanCleanobi (640 battles,
0 failed, 60 s). Some opponents (discoBot) do not repeat a battle exactly, so the two runs differ a little anyway.

| Lineup | Robot | Rounds | Mean place | 1st place rate | 95% CI | Battle wins | Score share | Skipped turns |
|---|---|---|---|---|---|---|---|---|
| Class melee | AIBot | 180 | 7.03 | 0.061 | 0.034 to 0.106 | 0 | 0.078 | 1 |
| Class melee | ObiWanCleanobi | 180 | 6.63 | 0.089 | 0.055 to 0.14 | 0 | 0.082 | 0 |
| Sample melee | AIBot | 180 | 1.39 | 0.917 | 0.867 to 0.949 | 1 | 0.234 | 0 |
| Sample melee | ObiWanCleanobi | 180 | 1.41 | 0.939 | 0.894 to 0.966 | 1 | 0.234 | 0 |

The run before (commit 1bcedb6, the same robot without a small clean-up) gave 7.11 and 7.02 in the class melee, and
the Milestone 1 baseline had ObiWanCleanobi at 7.19: the differences are within the noise of 180 rounds.

### Class melee with AIBot

| Robot | Rounds | Mean place | 1st place rate | 95% CI | Battle wins | Score share | Skipped turns |
|---|---|---|---|---|---|---|---|
| discoBot | 180 | 2.77 | 0.472 | 0.401 to 0.545 | 0.733 | 0.126 | 2 |
| Janus | 180 | 4.54 | 0.144 | 0.101 to 0.203 | 0.067 | 0.097 | 1 |
| Chaos | 180 | 5.08 | 0.2 | 0.148 to 0.264 | 0.2 | 0.101 | 0 |
| RoboDuel | 180 | 5.67 | 0.089 | 0.055 to 0.14 | 0 | 0.088 | 30 |
| SiLu_King | 180 | 6.78 | 0.028 | 0.012 to 0.063 | 0 | 0.077 | 0 |
| MikeTyson | 180 | 6.86 | 0.006 | 0.001 to 0.031 | 0 | 0.074 | 1 |
| AIBot | 180 | 7.03 | 0.061 | 0.034 to 0.106 | 0 | 0.078 | 1 |
| CorporationCEO | 180 | 9.27 | 0 | 0 to 0.021 | 0 | 0.057 | 0 |
| GarbageCollector | 180 | 9.93 | 0 | 0 to 0.021 | 0 | 0.042 | 0 |
| BullyBot | 180 | 10.1 | 0 | 0 to 0.021 | 0 | 0.046 | 0 |
| INFBot1 | 180 | 10.8 | 0 | 0 to 0.021 | 0 | 0.036 | 0 |
| Glühwein | 180 | 10.8 | 0 | 0 to 0.021 | 0 | 0.035 | 0 |
| SampleRobot | 180 | 11.2 | 0 | 0 to 0.021 | 0 | 0.032 | 0 |
| INFBot2 | 180 | 11.6 | 0 | 0 to 0.021 | 0 | 0.044 | 0 |
| TeaBot | 180 | 11.7 | 0 | 0 to 0.021 | 0 | 0.031 | 0 |
| DevTe | 180 | 11.7 | 0 | 0 to 0.021 | 0 | 0.037 | 0 |

### 1v1 against each opponent

Share of rounds won, its 95% CI, and score share.

| Opponent | Rounds | AIBot won | 95% CI | ObiWanCleanobi won | 95% CI | AIBot score | ObiWanCleanobi score |
|---|---|---|---|---|---|---|---|
| discoBot | 60 | 0.2 | 0.118 to 0.318 | 0.117 | 0.058 to 0.222 | 0.187 | 0.171 |
| RoboDuel | 60 | 0.2 | 0.118 to 0.318 | 0.15 | 0.081 to 0.261 | 0.16 | 0.139 |
| Chaos | 60 | 0.567 | 0.441 to 0.684 | 0.633 | 0.507 to 0.744 | 0.311 | 0.344 |
| TrackFire | 60 | 0.817 | 0.701 to 0.894 | 0.8 | 0.682 to 0.882 | 0.761 | 0.743 |
| Janus | 60 | 0.883 | 0.778 to 0.942 | 0.933 | 0.841 to 0.974 | 0.795 | 0.797 |
| Glühwein | 60 | 0.933 | 0.841 to 0.974 | 0.95 | 0.863 to 0.983 | 0.931 | 0.944 |
| Fire | 60 | 0.95 | 0.863 to 0.983 | 0.983 | 0.911 to 0.997 | 0.903 | 0.921 |
| MikeTyson | 60 | 0.967 | 0.886 to 0.991 | 0.933 | 0.841 to 0.974 | 0.768 | 0.745 |
| INFBot1 | 60 | 0.983 | 0.911 to 0.997 | 0.95 | 0.863 to 0.983 | 0.962 | 0.947 |
| SiLu_King | 60 | 0.983 | 0.911 to 0.997 | 0.983 | 0.911 to 0.997 | 0.818 | 0.828 |
| SampleRobot | 60 | 0.983 | 0.911 to 0.997 | 0.983 | 0.911 to 0.997 | 0.955 | 0.952 |
| CorporationCEO | 60 | 0.983 | 0.911 to 0.997 | 1 | 0.94 to 1 | 0.816 | 0.834 |
| BullyBot | 60 | 1 | 0.94 to 1 | 1 | 0.94 to 1 | 0.952 | 0.95 |
| DevTe | 60 | 1 | 0.94 to 1 | 1 | 0.94 to 1 | 0.827 | 0.822 |
| GarbageCollector | 60 | 1 | 0.94 to 1 | 1 | 0.94 to 1 | 0.981 | 0.979 |
| INFBot2 | 60 | 1 | 0.94 to 1 | 1 | 0.94 to 1 | 0.88 | 0.882 |
| TeaBot | 60 | 1 | 0.94 to 1 | 1 | 0.94 to 1 | 0.903 | 0.922 |
| Walls | 60 | 1 | 0.94 to 1 | 1 | 0.94 to 1 | 0.99 | 0.993 |
| SpinBot | 60 | 1 | 0.94 to 1 | 1 | 0.94 to 1 | 0.934 | 0.935 |
| Crazy | 60 | 1 | 0.94 to 1 | 1 | 0.94 to 1 | 0.99 | 0.991 |
| Tracker | 60 | 1 | 0.94 to 1 | 1 | 0.94 to 1 | 0.987 | 0.987 |
| RamFire | 60 | 1 | 0.94 to 1 | 1 | 0.94 to 1 | 0.991 | 0.991 |
| Corners | 60 | 1 | 0.94 to 1 | 1 | 0.94 to 1 | 0.982 | 0.985 |
| VelociRobot | 60 | 1 | 0.94 to 1 | 1 | 0.94 to 1 | 0.926 | 0.926 |
| SittingDuck | 60 | 1 | 0.94 to 1 | 1 | 0.94 to 1 | 1 | 1 |

AIBot against ObiWanCleanobi 1v1: 120 rounds, AIBot won 0.475 of them (95% CI 0.388 to 0.564), score share 0.493.

## Why the power head has 8 options

The first version had the design's 6 power options (hold, 0.5, 1, 1.5, 2, 3). The rule rounded ObiWanCleanobi's
power (450 / distance in a duel) to the nearest option and fired 0.5 where ObiWanCleanobi fires 0.1 (when it keeps
missing). In melees that made no difference, but in duels it lost clearly. Adding the options "0.1" and "by
distance" (ObiWanCleanobi's formula, worked out every turn) fixed it:

| Power options (1v1, 240 rounds each, same seeds) | won vs Chaos | won vs ObiWanCleanobi |
|---|---|---|
| hold, 0.5, 1, 1.5, 2, 3 (design) | 0.287 | 0.263 |
| the same plus 0.1 | 0.521 | 0.283 |
| plus 0.1 and by distance (now) | 0.604 | 0.550 |
| ObiWanCleanobi itself (120 rounds) | 0.542 | |

Firing ObiWanCleanobi's exact power only at decisions (every 4 turns) instead of every turn gave 0.533 and 0.467,
so deciding every 4 turns costs little; rounding the power was what hurt.

## Reproduce

```bash
python -m robocode_ai setup                    # builds and installs rcai.AIBot
python -m robocode_ai benchmark skeleton       # about 2 minutes on 10 workers
./gradlew :robot:test                          # the robot's unit tests
```
