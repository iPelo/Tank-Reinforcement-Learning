# RobocodeAI

A robot for **classic Robocode** (1.13) that learns to win free-for-all melee battles with reinforcement
learning. It plays real Robocode battles over and over and gets better between them.

The design in one paragraph: the neural network runs inside a normal Java robot, so the robot follows the
standard Robocode rules and the exact same robot is used in training and in the tournament. Python runs the
battles, collects what the robot saw and decided every turn, and trains the network (PPO) between battles.
The network picks the strategy (how to move, which enemy to target, which gun, how hard to shoot); classic
hand-written modules carry it out.

## Status

Milestones 1 and 2 of 12 are in place. Python runs real Robocode battles in parallel, every decision of the robot
reaches Python, and benchmarks measure speed and how the known robots do against each other. The AI robot,
`rcai.AIBot`, has its sensors, observation, telemetry and ObiWanCleanobi's movement and gun modules; a fixed rule
picks its strategy for now, and with it AIBot plays as well as ObiWanCleanobi ([robot](docs/aibot.md),
[results](docs/benchmarks/)). The network in Java comes next.

| # | Milestone | # | Milestone | # | Milestone |
|---|---|---|---|---|---|
| 1 | Battle runner | 5 | First PPO loop | 9 | Analytics |
| 2 | Robot skeleton | 6 | Speed tuning | 10 | Curriculum |
| 3 | Network in Java | 7 | Live dashboard | 11 | Self-play loop |
| 4 | Evaluation | 8 | Neural Brain view | 12 | Competition build |

## Setup (macOS)

You need Homebrew, Python 3.11 or newer, and the Robocode 1.13.0 installer from the course
(`robocode-1.13.0-setup.jar`; without it, setup downloads the same file and checks its SHA-256).

```bash
brew install openjdk                 # Java 27, no admin password needed
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp config/local.example.toml config/local.toml   # then fix the paths in it
python -m robocode_ai setup          # build, install Robocode for training, copy the robots
python -m pytest                     # Python tests (the Java tests: ./gradlew test)
```

`setup` makes its own Robocode install in `.robocode/` (your course install is not touched), copies our robot
and every robot folder listed under `[opponents] sources`, and makes one Robocode copy per worker in
`.robocode-workers/`. Run it again after you add robots. Robot files from other people are never committed.

Why Java 27: the newest class robot (SiLu_King) is compiled for Java 27, and an older Java cannot load it.
Our own robot is compiled for Java 11, so it also runs on the school PCs (JDK 21) and the Horizon clients
(Java 17).

## Commands

```bash
python -m robocode_ai robots                                   # robots the training install can load
python -m robocode_ai battle rcai.Probe sample.Walls hansolo.ObiWanCleanobi --seed 5
python -m robocode_ai benchmark all                            # checks, baseline and speed
python -m robocode_ai benchmark checks                         # or one part: checks, baseline, speed
python -m robocode_ai benchmark skeleton                       # Milestone 2: AIBot checked and compared
```

Benchmark results go to `data/benchmarks/<date-time>/` (JSON, plus `summary.md`).

## IntelliJ IDEA

1. Open the folder (File > Open). IntelliJ finds the Gradle build and loads the `runner` and `robot` modules.
2. Settings > Build, Execution, Deployment > Build Tools > Gradle > Gradle JVM: choose the Homebrew JDK
   (`/opt/homebrew/opt/openjdk/libexec/openjdk.jdk/Contents/Home`).
3. Add `.venv` as the project's Python SDK (Project Structure > SDKs > Add Python SDK > Existing environment).
4. Run configurations: a Python configuration with module `robocode_ai` and parameters such as
   `battle rcai.Probe sample.Walls`, and pytest for `tests/`.

## Layout

| Folder | What |
|---|---|
| `robot/` | the Robocode robots, package `rcai` (Java 11, only the Robocode API): `rcai.AIBot`, the AI robot ([how it works](docs/aibot.md)), and `rcai.Probe`, the Milestone 1 test robot |
| `runner/` | the battle runner: runs battles for Python through Robocode's Control API ([protocol](docs/protocol-v1.md)) |
| `robocode_ai/sim/` | Python side of the runner: finding Java, the training install, runners and worker pools |
| `robocode_ai/telemetry/` | the RCAI1 telemetry lines the robot prints |
| `robocode_ai/ai/`, `robocode_ai/training/` | the network and PPO |
| `robocode_ai/benchmark.py` | benchmarks (Milestones 1 and 2) |
| `config/` | `default.toml` (course settings), your `local.toml` (paths, not in git), and `features/`: the observation specs shared by the robot and Python |
| `docs/` | protocol, the robot, and benchmark results |

Not in git: `.robocode/`, `.robocode-workers/`, `data/`, `models/`, `logs/`, `config/local.toml`.

## Rules the robot keeps to

- Course battles: 600x600, 6 rounds, free-for-all, Robocode's default rules.
- The robot only uses what the Robocode API tells it during a battle. No internet, no other programs.
- The robot's package must not start with `robocode`: Robocode loads such classes from its own libraries, so
  the robot would never be found. That is why it is `rcai`.
