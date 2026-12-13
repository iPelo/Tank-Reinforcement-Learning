# Milestone 1 benchmark results (Mac)

Measured on 2026-12-13 with commit 0c09a4b, `python -m robocode_ai benchmark all`. Raw JSON stays in data/benchmarks/ (not in git).

Machine: Apple M4 Pro (10 performance + 4 efficiency cores), macOS-27.2.1-arm64-arm-64bit
Robocode 1.13.0 on Java 27.0.1.1, CPU constant 1376694 ns, 10 workers

## Checks

- Unattended: 1002 rounds in 167 battles, 0 failed, 0 runner restarts: passed
- Telemetry: 982861 lines from 1002 rounds of rcai.Probe. 1001 rounds have a decision for every turn until the robot died or the round was decided, 1 miss only turns Robocode skipped (10 skipped turns), 0 have other gaps, 0 lines did not parse: passed
- Decision time of the probe, measured inside the robot: 4.2 µs on average, 4962 µs at most (Robocode allows 1376694 ns per turn)
- Determinism (probe and sample robots, same seed twice, one worker): 5 of 5 identical: passed
- Same seed twice, 1v1 against the probe (identical? skipped turns): BullyBot yes, Chaos yes, Janus yes, DevTe yes, discoBot no, GarbageCollector yes, INFBot1 yes, INFBot2 yes, SiLu_King yes, Glühwein yes, TeaBot yes, SampleRobot yes, MikeTyson yes, CorporationCEO yes, ObiWanCleanobi yes, RoboDuel yes, Corners yes, Crazy yes, Fire yes, RamFire yes, SittingDuck yes, SpinBot yes, TrackFire yes, Tracker yes, VelociRobot yes, Walls yes

## Baseline

310 battles, 1860 rounds in 30.5 s, 0 failed.

### Class melee (16 robots, 6 rounds per battle)

| Robot | Rounds | Mean place | 1st place rate | 95% CI | Battle wins | Score share | Skipped turns |
|---|---|---|---|---|---|---|---|
| discoBot | 180 | 3.09 | 0.372 | 0.305 to 0.445 | 0.6 | 0.12 | 4 |
| Janus | 180 | 4.03 | 0.217 | 0.163 to 0.282 | 0.133 | 0.104 | 0 |
| Chaos | 180 | 4.34 | 0.239 | 0.182 to 0.306 | 0.2 | 0.107 | 1 |
| RoboDuel | 180 | 6.02 | 0.083 | 0.051 to 0.133 | 0.067 | 0.085 | 11 |
| SiLu_King | 180 | 6.78 | 0.006 | 0.001 to 0.031 | 0 | 0.077 | 0 |
| MikeTyson | 180 | 7.13 | 0 | 0 to 0.021 | 0 | 0.071 | 1 |
| ObiWanCleanobi | 180 | 7.19 | 0.078 | 0.047 to 0.126 | 0 | 0.077 | 3 |
| CorporationCEO | 180 | 9.05 | 0.006 | 0.001 to 0.031 | 0 | 0.059 | 0 |
| GarbageCollector | 180 | 10.1 | 0 | 0 to 0.021 | 0 | 0.041 | 0 |
| BullyBot | 180 | 10.3 | 0 | 0 to 0.021 | 0 | 0.044 | 0 |
| INFBot1 | 180 | 10.8 | 0 | 0 to 0.021 | 0 | 0.035 | 0 |
| Glühwein | 180 | 10.9 | 0 | 0 to 0.021 | 0 | 0.034 | 0 |
| SampleRobot | 180 | 11.2 | 0 | 0 to 0.021 | 0 | 0.032 | 0 |
| INFBot2 | 180 | 11.5 | 0 | 0 to 0.021 | 0 | 0.045 | 0 |
| TeaBot | 180 | 11.6 | 0 | 0 to 0.021 | 0 | 0.031 | 0 |
| DevTe | 180 | 11.8 | 0 | 0 to 0.021 | 0 | 0.037 | 3 |

### Melee with the sample robots

| Robot | Rounds | Mean place | 1st place rate | 95% CI | Battle wins | Score share | Skipped turns |
|---|---|---|---|---|---|---|---|
| ObiWanCleanobi | 180 | 1.41 | 0.939 | 0.894 to 0.966 | 1 | 0.234 | 0 |
| Walls | 180 | 4.13 | 0.039 | 0.019 to 0.078 | 0 | 0.115 | 0 |
| SpinBot | 180 | 5.02 | 0.011 | 0.003 to 0.04 | 0 | 0.106 | 0 |
| Crazy | 180 | 5.62 | 0 | 0 to 0.021 | 0 | 0.074 | 0 |
| Tracker | 180 | 5.84 | 0 | 0 to 0.021 | 0 | 0.089 | 0 |
| Fire | 180 | 6.34 | 0 | 0 to 0.021 | 0 | 0.071 | 0 |
| VelociRobot | 180 | 7.06 | 0.006 | 0.001 to 0.031 | 0 | 0.067 | 0 |
| TrackFire | 180 | 7.08 | 0.006 | 0.001 to 0.031 | 0 | 0.078 | 0 |
| Corners | 180 | 7.1 | 0 | 0 to 0.021 | 0 | 0.066 | 0 |
| RamFire | 180 | 7.8 | 0 | 0 to 0.021 | 0 | 0.07 | 0 |
| SittingDuck | 180 | 8.53 | 0 | 0 to 0.021 | 0 | 0.029 | 0 |

### 1v1: ObiWanCleanobi against each opponent

| Opponent | Rounds | Rounds won | 95% CI | Battles won | Score share |
|---|---|---|---|---|---|
| discoBot | 60 | 0.067 | 0.026 to 0.159 | 0 | 0.111 |
| RoboDuel | 60 | 0.117 | 0.058 to 0.222 | 0 | 0.126 |
| Chaos | 60 | 0.633 | 0.507 to 0.744 | 0.2 | 0.345 |
| TrackFire | 60 | 0.8 | 0.682 to 0.882 | 0.8 | 0.738 |
| Janus | 60 | 0.933 | 0.841 to 0.974 | 1 | 0.797 |
| INFBot1 | 60 | 0.95 | 0.863 to 0.983 | 1 | 0.947 |
| Glühwein | 60 | 0.95 | 0.863 to 0.983 | 1 | 0.944 |
| MikeTyson | 60 | 0.95 | 0.863 to 0.983 | 1 | 0.757 |
| SiLu_King | 60 | 0.983 | 0.911 to 0.997 | 1 | 0.828 |
| SampleRobot | 60 | 0.983 | 0.911 to 0.997 | 1 | 0.952 |
| Fire | 60 | 0.983 | 0.911 to 0.997 | 1 | 0.921 |
| BullyBot | 60 | 1 | 0.94 to 1 | 1 | 0.95 |
| DevTe | 60 | 1 | 0.94 to 1 | 1 | 0.822 |
| GarbageCollector | 60 | 1 | 0.94 to 1 | 1 | 0.979 |
| INFBot2 | 60 | 1 | 0.94 to 1 | 1 | 0.882 |
| TeaBot | 60 | 1 | 0.94 to 1 | 1 | 0.922 |
| CorporationCEO | 60 | 1 | 0.94 to 1 | 1 | 0.834 |
| Walls | 60 | 1 | 0.94 to 1 | 1 | 0.993 |
| SpinBot | 60 | 1 | 0.94 to 1 | 1 | 0.935 |
| Crazy | 60 | 1 | 0.94 to 1 | 1 | 0.991 |
| Tracker | 60 | 1 | 0.94 to 1 | 1 | 0.987 |
| RamFire | 60 | 1 | 0.94 to 1 | 1 | 0.991 |
| Corners | 60 | 1 | 0.94 to 1 | 1 | 0.985 |
| VelociRobot | 60 | 1 | 0.94 to 1 | 1 | 0.926 |
| SittingDuck | 60 | 1 | 0.94 to 1 | 1 | 1 |

## Speed

Rounds per second with the probe robot and telemetry parsed in Python.

| Workload | Workers | Rounds | Seconds | Rounds/s | Turns/s | Skipped turns | Failed |
|---|---|---|---|---|---|---|---|
| duel | 1 | 288 | 12.4 | 23.3 | 35068 | 0 | 0 |
| duel | 2 | 288 | 8.62 | 33.4 | 50306 | 0 | 0 |
| duel | 4 | 288 | 6.64 | 43.4 | 65409 | 0 | 0 |
| duel | 6 | 288 | 5.39 | 53.4 | 80805 | 1 | 0 |
| duel | 8 | 288 | 4.96 | 58 | 87293 | 11 | 0 |
| duel | 10 | 288 | 4.9 | 58.8 | 89167 | 4 | 0 |
| duel | 12 | 288 | 5.06 | 56.9 | 86135 | 179 | 0 |
| duel | 14 | 288 | 5.08 | 56.7 | 85416 | 46 | 0 |
| class_melee | 1 | 96 | 15.9 | 6.03 | 8309 | 0 | 0 |
| class_melee | 2 | 96 | 10.6 | 9.05 | 12725 | 0 | 0 |
| class_melee | 4 | 96 | 7.68 | 12.5 | 17439 | 0 | 0 |
| class_melee | 6 | 108 | 7.51 | 14.4 | 20568 | 0 | 0 |
| class_melee | 8 | 144 | 9.21 | 15.6 | 21922 | 25 | 0 |
| class_melee | 10 | 180 | 11 | 16.4 | 22385 | 56 | 0 |
| class_melee | 12 | 216 | 12.9 | 16.7 | 23444 | 79 | 0 |
| class_melee | 14 | 252 | 15.5 | 16.3 | 22637 | 150 | 0 |
