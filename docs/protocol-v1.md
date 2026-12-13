# Battle runner protocol v1 and telemetry format RCAI1

Python never talks to Robocode directly. It starts a **battle runner**, a small Java program that hosts one
Robocode engine through Robocode's Control API, and the two talk in **JSON lines**: one JSON object per line,
commands on the runner's stdin, events on its stdout. Robocode's own log and anything robots write with
`System.out` go to stderr, so stdout carries only protocol lines.

The robot sends what it saw and decided as text lines on its console (**telemetry**, format RCAI1). The runner
forwards those lines inside its events. This works inside Robocode's sandbox, which does not let robots open
sockets, and the same robot code runs unchanged in the tournament, where nobody reads the lines.

```
Python (trainer)  --stdin: commands-->   battle runner (Java, Control API)  --> Robocode engine --> robots
                  <--stdout: events---                                        <-- console lines (RCAI1)
```

Code: `runner/src/main/java/robocodeai/runner/` (Java), `robocode_ai/sim/` (Python client),
`robot/src/main/java/rcai/telemetry/Telemetry.java` and `robocode_ai/telemetry/schema.py` (telemetry).

## Starting a runner

```
java <options> -cp "<robocode home>/libs/*:runner/build/libs/runner.jar" robocodeai.runner.Main --home <robocode home> [--verbose]
```

The options are the ones `robocode.sh` uses (`--add-opens ...`, `-Djava.awt.headless=true`), plus
`-Dfile.encoding=UTF-8` for robot names like `Siggi.Glühwein`, plus `-Djava.security.manager=allow` on
Java 12 to 23 only (Java 24 and later have no security manager; Robocode checks robot classes when it loads
them instead). `robocode_ai.sim.java.jvm_options` builds this list. The working directory should be the
Robocode home. Each runner needs its own Robocode home (`python -m robocode_ai setup` makes one copy per worker).

The runner answers with `ready` once the engine has started, or `fatal` and exit code 2 if it cannot start.
When stdin closes, the runner exits.

## Commands (stdin)

| Command | Answer |
|---|---|
| `{"cmd":"ping"}` | `{"type":"pong"}` |
| `{"cmd":"list"}` | `robots`: every robot the engine can load |
| `{"cmd":"battle", ...}` | a stream of battle events, always ending with exactly one `battle_finished` |
| `{"cmd":"abort"}` | `abort_requested`; the running battle stops and still ends with `battle_finished` |
| `{"cmd":"quit"}` | `bye`, then the runner exits |

One battle runs at a time. `abort` is read while a battle is running; every other command waits until it ends.
An unknown command, or a line that is not JSON, gets `{"type":"error","text":...}`.

### battle

```json
{"cmd": "battle", "id": "b17", "robots": ["rcai.Probe", "sample.Walls", "hansolo.ObiWanCleanobi"],
 "rounds": 6, "field": [600, 600], "seed": 5001}
```

| Key | Default | Meaning |
|---|---|---|
| `id` | `"battle"` | copied into every event of this battle |
| `robots` | required | at least 2 names as Robocode shows them (`package.Name`, with or without `*` or a version) |
| `rounds` | 6 | rounds in the battle |
| `field` | `[600, 600]` | battlefield width and height |
| `seed` | none | sets Robocode's `RANDOMSEED` before the battle: start positions and `Math.random()` repeat |
| `gun_cooling` | 0.1 | Robocode default |
| `inactivity` | 450 | turns without damage before inactivity damage starts (Robocode default) |
| `sentry_border` | 100 | Robocode default |
| `hide_names` | false | hide enemy names from robots |
| `telemetry_prefix` | `"RCAI"` | robot console lines starting with this are forwarded as telemetry; `null` for none |
| `scores` | false | add every robot's score so far to each `turn` event that is sent |
| `snapshot_every` | 0 | every n turns, add every robot's state to the `turn` event (0: never) |
| `robot_output` | 0 | forward at most this many other robot console lines per battle |
| `turn_delay_ms` | 0 | wait after each turn, for watching |
| `files` | none | `[{"path": "rcai/Brain.data/weights.bin", "base64": "..."}]`, written under `robots/` before the battle (atomically; paths may not leave `robots/`) |
| `fresh_data` | false | delete the data folders of the robots in this battle first, as on a fresh install |

Unknown keys are an error, so a typo does not silently fall back to a default. A battle that cannot start (bad
option, unknown robot) ends at once with `battle_finished` carrying `error`.

The default settings are the course settings: Robocode's defaults, 600x600, 6 rounds, free-for-all.

**Privileged data.** `scores` and `snapshot_every` give the trainer information no robot can see (every robot's
exact position and energy). They are for rewards, statistics and the dashboard only, never for the network's
input. What the robot knows comes only from its own telemetry.

## Events (stdout)

Every event has `type`; battle events also have `id`.

| Event | When | Main fields |
|---|---|---|
| `ready` | once, at start | `protocol` (1), `runner`, `robocode`, `java`, `java_home`, `os`, `arch`, `cpus`, `pid`, `home`, `security_manager`, `cpu_constant_ns`, `robots`, `engine_ms` |
| `robots` | answer to `list` | `robots`: `[{name, class, version, jar, team}]` |
| `battle_started` | battle begins | `robots` (names as Robocode resolved them, in robot index order), `seed`, `rounds`, `field`, `bot_fields` |
| `round_started` | each round | `round`, `robots`: `[{index, name, short_name}]` |
| `turn` | a turn with telemetry, or a snapshot turn | `round`, `turn`, `tel`: `[[robot index, line], ...]`, optional `scores`, optional `bots` (one array per robot, fields as in `bot_fields`) |
| `death` | a robot died | `round`, `turn`, `robot` (index) |
| `system` | a `SYSTEM:` line from Robocode about a robot | `round`, `turn`, `robot`, `text` (skipped-turn lines are counted instead) |
| `robot_output` | other console lines, if asked for | `round`, `turn`, `robot`, `text` |
| `round_ended` | each round | `round`, `turns`, `ms`, `robots`: per robot `index, name, place, death_turn, energy, score, survival, last_survivor_bonus, bullet_damage, bullet_kill_bonus, ram_damage, ram_kill_bonus, skipped_turns, telemetry_lines` |
| `battle_error`, `battle_message` | Robocode reports a problem or a message | `text` |
| `battle_finished` | always, last | `aborted`, `rounds`, `turns`, `ms`, `rounds_per_s`, `turns_per_s`, `digest`, `error`, `results` (Robocode's battle results, sorted by rank) |

`place` is 1 + the number of robots that outlived this one, so robots that die in the same turn share a place.
`death_turn` is `null` for robots alive at the end. Round scores are this round's; `results` are the battle
totals exactly as Robocode's results dialog shows them.

`digest` is a hash over every robot's position, energy and headings in every turn. Two battles with the same
digest played out identically.

Turn events with telemetry are buffered and written at least every 50 ms; all other events are written at once.

## Robocode's turn order (why "one decision per turn" needs care)

Robocode runs each turn in this order: move bullets and robots and remove the dead, check whether the round is
decided, and only then wake the robots, which decide what to do next with `getTime()` equal to the turn just
played. So:

- A decision made at time *t* acts in turn *t* + 1.
- A robot that dies in turn *n* made its last useful decision at time *n* - 1. Robocode wakes it once more to
  handle its death, and the robot prints one more (useless) decision line, usually at time *n*, sometimes *n* + 1.
- When only one robot is left, the round is decided. Robocode sends `RoundEndedEvent` to the robots at once,
  before `WinEvent` and `DeathEvent`. The winner keeps running for 120 more turns, is then halted, and the round
  ends 150 turns after it was decided.
- A robot that is too slow loses the turn ("skipped turn"); its next decision then has a time 2 higher.

The telemetry check in `robocode_ai/benchmark.py` therefore asks for one decision for every time from 0 to the
turn the robot died or the round was decided (minus 1), with gaps allowed only where Robocode reported skipped
turns. Training uses the same window.

## Telemetry format RCAI1

The robot prints one line per decision, plus a line at the start of each round and a summary line:

```
RCAI1|D|round|time|seq|skipped|spec|obs|actions|logp|value|info     one decision
RCAI1|I|round|time|info                                             robot info, at the start of a round
RCAI1|S|round|time|info                                             summary, once, when the robot dies or the round is decided
```

| Field | Meaning |
|---|---|
| `round`, `time` | `getRoundNum()` and `getTime()` |
| `seq` | decision number in this round: 0, 1, 2, ... without gaps |
| `skipped` | turns this robot has skipped so far in the round (`SkippedTurnEvent`) |
| `spec` | name of the observation layout, e.g. `probe-v1`; `robocode_ai/telemetry/schema.py` lists the feature names |
| `obs` | the observation vector as little-endian float32, base64, so Python gets exactly the numbers the network saw |
| `actions` | chosen action indices, comma separated, one per action head |
| `logp`, `value` | log-probability of the chosen actions and the value estimate (for PPO), `-` if none |
| `info` | `key=value` pairs separated by `;` (optional) |

`-` means empty. No field may contain `|` or a line break. The S line's `event=` says which Robocode event printed
it (`death`, `round_end` or `win`), not who won: placings come from the runner's `round_ended`.

A robot that does not decide every turn says so in its I line: `interval=4` (rcai.AIBot) means a decision at turns
0, 4, 8, ...; the telemetry check then expects one every 4 turns. Its S line reports the time it spent per turn
(`turns=`, `mean_us`, `max_us`, and `p99_us`, the time 99 % of the round's turns stayed under); without `turns=`
(rcai.Probe) the times are per decision. Observation specs other than probe-v1 are described in
`config/features/<spec>.json`, which Python loads; [aibot.md](aibot.md) describes aibot-v1.

Example from a real battle (rcai.Probe against two sample robots, observation shortened):

```
RCAI1|I|0|0|robot=Probe;spec=probe-v1;obs=32;others=2
RCAI1|D|0|0|0|0|probe-v1|dw00Px/T+j2klNE+...AAAAAAAAA=|0,3,0|-|-|
RCAI1|D|0|1|1|0|probe-v1|IdAzPxcA+D3hwQ8/...AAAAAAAAA=|0,0,0|-|-|
...
RCAI1|D|0|1886|1886|0|probe-v1|7FF4P8sfmj76uVg/...AAAAAAAAA=|0,0,0|-|-|
RCAI1|S|0|1887|event=round_end;decisions=1887;skipped=0;max_us=1443;mean_us=13
RCAI1|D|0|1887|1887|0|probe-v1|7FF4P8sfmj76uVg/...AAAAAAAAA=|0,0,0|-|-|
```

The Probe has no network yet, so `logp` and `value` are `-`. Its three actions are movement mode, target slot
(3 = no target yet) and bullet power. Here the Probe died in turn 1887, which left one robot and decided the
round, so the last line is one of the useless decisions described above.

## Versioning

`protocol` in `ready` and the `RCAI1` prefix change when a change would break the other side. The Python client
refuses a runner that speaks another protocol version.
