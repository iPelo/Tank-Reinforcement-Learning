# RobocodeAI

A robot for **classic Robocode** (1.13) that learns to win free-for-all melee battles with reinforcement
learning. It plays real Robocode battles over and over and gets better between them.

The design in one paragraph: the neural network runs inside a normal Java robot, so the robot follows the
standard Robocode rules and the exact same robot is used in training and in the tournament. Python runs the
battles, collects what the robot saw and decided every turn, and trains the network (PPO) between battles.
The network picks the strategy (how to move, which enemy to target, which gun, how hard to shoot); classic
hand-written modules carry it out.

Status: work in progress. The architecture proposal is in `docs/`; the code is being rebuilt milestone by
milestone.
