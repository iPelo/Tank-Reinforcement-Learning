"""Connect the trained TankRL to a running server (e.g. the Tank Royale GUI) to watch it fight."""
from ..agent import checkpoint
from ..bot.tank import TankRL


def add_args(p):
    p.add_argument("--model", default=None)
    p.add_argument("--server", default="ws://localhost:7654")
    p.add_argument("--greedy", action="store_true")


def run(args):
    model, info = checkpoint.load(args.model)
    print(f"TankRL using {info.get('path', 'untrained model')}, connecting to {args.server}")
    TankRL(model, greedy=args.greedy, server_url=args.server).start()
