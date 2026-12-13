"""python -m tankrl <command>

Commands:
  setup     download Tank Royale server, GUI and sample bots
  train     train against the sample bots
  evaluate  test the trained model against every sample bot
  play      connect the trained bot to a running server/GUI to watch it
"""
import argparse
import os

from .commands import evaluate, play, setup, train

COMMANDS = {"setup": setup, "train": train, "evaluate": evaluate, "play": play}


def main():
    parser = argparse.ArgumentParser(prog="python -m tankrl", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, mod in COMMANDS.items():
        mod.add_args(sub.add_parser(name, help=mod.__doc__.strip().splitlines()[0]))
    args = parser.parse_args()
    try:
        COMMANDS[args.command].run(args)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        # the bot API keeps background threads alive, so stop the arena and exit hard
        from .arena.server import stop_all
        stop_all()
        os._exit(0)


if __name__ == "__main__":
    main()
