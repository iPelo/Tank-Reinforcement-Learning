"""Train TankRL battle after battle against the sample bots."""
from __future__ import annotations

import csv
import random
import threading
import time
from collections import deque

import torch

from ..agent import checkpoint
from ..agent.ppo import RolloutBuffer, ppo_update
from ..arena.controller import play_battle
from ..arena.server import start_arena
from ..bot.tank import TankRL
from ..config import BOT_NAME, LOGS_DIR, SAMPLE_BOTS, TrainConfig


def add_args(p):
    p.add_argument("--opponents", nargs="+", default=list(SAMPLE_BOTS))
    p.add_argument("--hours", type=float, default=0, help="stop after this many hours (0 = until Ctrl+C)")
    p.add_argument("--rounds", type=int, default=TrainConfig.rounds_per_battle, help="rounds per battle")
    p.add_argument("--steps", type=int, default=TrainConfig.steps_per_update, help="decisions per PPO update")
    p.add_argument("--lr", type=float, default=TrainConfig.lr)
    p.add_argument("--fresh", action="store_true", help="start from scratch instead of models/latest.pt")
    p.add_argument("--port", type=int, default=7654)


def win_rate(results) -> float:
    return sum(results) / len(results) if results else 0.0


def run(args):
    cfg = TrainConfig(rounds_per_battle=args.rounds, steps_per_update=args.steps, lr=args.lr)
    model, info = (checkpoint.load(checkpoint.LATEST) if not args.fresh else (checkpoint.ActorCritic(), {}))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    if "opt" in info:
        opt.load_state_dict(info["opt"])
    updates, rounds_total, best = info.get("updates", 0), info.get("rounds", 0), info.get("best", 0.0)
    url = f"ws://localhost:{args.port}"

    start_arena(args.opponents, args.port)
    buf = RolloutBuffer()
    bot = TankRL(model, buf, server_url=url)
    threading.Thread(target=bot.start, daemon=True).start()

    recent = {o: deque(maxlen=cfg.recent_window) for o in args.opponents}
    LOGS_DIR.mkdir(exist_ok=True)
    log_path = LOGS_DIR / "training.csv"
    new_log = args.fresh or not log_path.exists()
    logf = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["time", "update", "rounds", "avg_win_rate", *args.opponents, "entropy"])

    deadline = time.time() + args.hours * 3600 if args.hours else float("inf")
    print(f"Training {BOT_NAME} vs {', '.join(args.opponents)}. Ctrl+C to stop, progress is saved.")
    try:
        while time.time() < deadline:
            # face the bots we lose to more often
            weights = [1.1 - win_rate(recent[o]) for o in args.opponents]
            opp = random.choices(args.opponents, weights)[0]
            n0, t0 = len(bot.results), time.time()
            try:
                play_battle([BOT_NAME, opp], cfg.rounds_per_battle, url, timeout=60 * cfg.rounds_per_battle)
            except (TimeoutError, OSError) as err:
                print(f"battle vs {opp} failed ({err!r}), retrying")
                time.sleep(2)
                continue
            time.sleep(0.2)
            new = bot.results[n0:]
            for r in new:
                recent[opp].append(1.0 if r.won else 0.0)
            rounds_total += len(new)
            print(f"vs {opp:<10} won {sum(r.won for r in new)}/{len(new)}  "
                  f"recent {win_rate(recent[opp]):.0%}  ({time.time() - t0:.0f}s)")

            if len(buf) < cfg.steps_per_update:
                continue
            with bot.lock:
                stats = ppo_update(model, opt, buf, cfg)
                buf.clear()
            updates += 1
            rates = {o: win_rate(r) for o, r in recent.items()}
            avg = sum(rates.values()) / len(rates)
            log.writerow([int(time.time()), updates, rounds_total, f"{avg:.3f}",
                          *(f"{rates[o]:.3f}" for o in args.opponents), f"{stats['entropy']:.3f}"])
            logf.flush()
            meta = dict(updates=updates, rounds=rounds_total, best=best, win_rates=rates)
            checkpoint.save(checkpoint.LATEST, model, opt, **meta)
            if all(len(r) >= cfg.recent_window // 2 for r in recent.values()) and avg > best:
                best = meta["best"] = avg
                checkpoint.save(checkpoint.BEST, model, opt, **meta)
            print(f"== update {updates}: avg win rate {avg:.0%} (best {best:.0%})  "
                  + "  ".join(f"{o} {rates[o]:.0%}" for o in args.opponents))
    except KeyboardInterrupt:
        print("stopped, latest model is in models/latest.pt")
