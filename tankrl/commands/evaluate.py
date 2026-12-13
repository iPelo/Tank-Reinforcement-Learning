"""Play the trained model (no learning) against each sample bot and print a results table."""
from __future__ import annotations

import threading
import time

from ..agent import checkpoint
from ..arena.controller import play_battle
from ..arena.server import start_arena
from ..bot.tank import TankRL
from ..config import BOT_NAME, SAMPLE_BOTS


def add_args(p):
    p.add_argument("--model", default=None, help="checkpoint path (default: models/best.pt, else latest.pt)")
    p.add_argument("--opponents", nargs="+", default=list(SAMPLE_BOTS))
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--greedy", action="store_true", help="always pick the most likely action")
    p.add_argument("--port", type=int, default=7654)


def run(args):
    model, info = checkpoint.load(args.model)
    print(f"model: {info.get('path', 'untrained')} (update {info.get('updates', 0)})")
    url = f"ws://localhost:{args.port}"
    start_arena(args.opponents, args.port)
    bot = TankRL(model, greedy=args.greedy, server_url=url)
    threading.Thread(target=bot.start, daemon=True).start()
    wins = rounds = beaten = 0
    for opp in args.opponents:
        n0 = len(bot.results)
        res = play_battle([BOT_NAME, opp], args.rounds, url)
        time.sleep(0.2)
        new = bot.results[n0:]
        w = sum(r.won for r in new)
        score = {r["name"]: r["totalScore"] for r in res.get("results", [])}
        ours, theirs = score.get(BOT_NAME, 0), score.get(opp, 0)
        wins, rounds, beaten = wins + w, rounds + len(new), beaten + (ours > theirs)
        print(f"{opp:<10} won {w:>2}/{len(new)} rounds   score {ours} vs {theirs}")
    print(f"TOTAL      won {wins}/{rounds} rounds ({wins / max(1, rounds):.0%}), "
          f"beats {beaten}/{len(args.opponents)} bots on score")
