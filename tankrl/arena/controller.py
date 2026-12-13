"""Headless battle controller: talks to the Tank Royale server over websocket,
starts a 1v1 battle at max speed and returns the final results."""
import asyncio
import json
import time

import websockets

from ..config import DEFAULT_PORT

URL = f"ws://localhost:{DEFAULT_PORT}"

def game_setup(rounds, w=800, h=600):
    return {"gameType": "1v1", "arenaWidth": w, "isArenaWidthLocked": True,
            "arenaHeight": h, "isArenaHeightLocked": True,
            "minNumberOfParticipants": 2, "isMinNumberOfParticipantsLocked": True,
            "maxNumberOfParticipants": 2, "isMaxNumberOfParticipantsLocked": True,
            "numberOfRounds": rounds, "isNumberOfRoundsLocked": True,
            "gunCoolingRate": 0.1, "isGunCoolingRateLocked": True,
            "maxInactivityTurns": 450, "isMaxInactivityTurnsLocked": True,
            "turnTimeout": 30000, "isTurnTimeoutLocked": True,
            "readyTimeout": 1000000, "isReadyTimeoutLocked": True,
            "defaultTurnsPerSecond": 30}

async def run_battle(bot_names, rounds=10, url=URL, wait_bots=60):
    async with websockets.connect(url, max_size=None) as ws:
        hs = json.loads(await ws.recv())
        await ws.send(json.dumps({"type": "ControllerHandshake", "sessionId": hs["sessionId"],
                                  "name": "TankRL controller", "version": "1.0"}))
        addresses, t0 = None, time.time()
        while addresses is None:
            msg = json.loads(await asyncio.wait_for(ws.recv(), wait_bots))
            if msg["type"] == "BotListUpdate":
                found = {}
                for b in msg["bots"]:
                    if b["name"] in bot_names and b["name"] not in found:
                        found[b["name"]] = {"host": b["host"], "port": b["port"]}
                if len(found) == len(bot_names):
                    addresses = [found[n] for n in bot_names]
            if time.time() - t0 > wait_bots:
                raise TimeoutError("bots did not connect")
        await ws.send(json.dumps({"type": "StartGame", "gameSetup": game_setup(rounds), "botAddresses": addresses}))
        await ws.send(json.dumps({"type": "ChangeTps", "tps": -1}))
        while True:
            msg = json.loads(await ws.recv())
            if msg["type"] == "GameStartedEventForObserver":
                await ws.send(json.dumps({"type": "ChangeTps", "tps": -1}))
            if msg["type"] in ("GameEndedEventForObserver", "GameAbortedEvent"):
                return msg


def play_battle(bot_names, rounds=10, url=URL, timeout=None):
    """Blocking helper: run one battle, return the GameEnded message."""
    coro = run_battle(list(bot_names), rounds, url)
    if timeout:
        coro = asyncio.wait_for(coro, timeout)
    return asyncio.run(coro)
