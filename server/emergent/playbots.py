"""Card-play bots from models/play_models.json, and the game -> (Contracts, PlayBatch)
conversion every card-play net reads. The conversion goes through the exact training code
(`training/play`, `training/bridge/play.py`)."""
import functools
import json
import os

import numpy as np
import torch

from training.bridge.calls import DOUBLE, PASS, REDOUBLE
from training.bridge.play import PlayBatch
from training.play.data import N_CALLS, Contracts
from training.play.model import PLAY_FEATURES, PlayNet
from emergent import engine
from emergent.deck import TRUMP_TO_BID_STRAIN

MODELS_DIR = engine.MODELS_DIR
MODELS = engine.PLAY_MODELS    # id -> PlayBot


class PlayBot:
    """One card-play checkpoint, read through the classes it was trained with."""

    def __init__(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.net = PlayNet(**state["config"])
        self.net.load_state_dict(state["net"])
        self.net.eval()
        self.step = state.get("step")
        cfg = state["config"]
        self.info = (f"PlayNet {cfg['width']}x{cfg['depth']} · {PLAY_FEATURES} inputs · "
                     f"policy over 52 cards + belief head")


def load_models(models_dir=MODELS_DIR):
    path = os.path.join(models_dir, "play_models.json")
    if not os.path.exists(path):
        return
    with open(path) as fh:
        manifest = json.load(fh)
    for m in manifest:
        file = os.path.join(models_dir, m["file"])
        if not os.path.exists(file):
            continue
        MODELS.register(m, functools.partial(load_bot, m, file))


def load_bot(m, file):
    """The bot for play_models.json entry `m`, on the model's first use."""
    bot = PlayBot(file)
    bot.id, bot.label, bot.file = m["id"], m["label"], m["file"]
    bot.note = m.get("note", "")
    return bot


def contract_from_calls(calls, dealer):
    """(trump, declarer, level, doubled) for an auction, or None if it was passed out.

    Mirrors `load_contracts` in training/play/data.py, which is what the net was
    trained on; keep the two in step.
    """
    bids = [(i, c) for i, c in enumerate(calls) if 0 <= c < PASS]
    if not bids:
        return None
    last_i, last = bids[-1]
    bid_strain = last % 5
    side = (dealer + last_i) % 4 % 2
    first = next(i for i, c in bids if c % 5 == bid_strain and (dealer + i) % 4 % 2 == side)
    tail = calls[last_i + 1:]
    return {
        "trump": TRUMP_TO_BID_STRAIN[bid_strain],     # its own inverse
        "declarer": (dealer + first) % 4,
        "level": last // 5 + 1,
        "doubled": 2 if REDOUBLE in tail else (1 if DOUBLE in tail else 0),
    }


def contracts_of(game):
    calls = game["calls"] or [PASS]
    seqs = np.full((1, len(calls)), N_CALLS, dtype=np.int64)
    seqs[0, :len(calls)] = calls
    bag = np.zeros((1, 4, N_CALLS), dtype=np.float32)
    for i, c in enumerate(calls):
        bag[0, (game["dealer"] + i) % 4, c] = 1.0
    return Contracts(
        owner=torch.from_numpy(game["owners"])[None],
        trump=torch.tensor([game["trump"]]),
        declarer=torch.tensor([game["declarer"]]),
        level=torch.tensor([game["level"]]),
        doubled=torch.tensor([game["doubled"]]),
        vul_ns=torch.tensor([game["vul_ns"]]),
        vul_ew=torch.tensor([game["vul_ew"]]),
        call_bag=torch.from_numpy(bag),
        calls=torch.from_numpy(seqs),
        n_calls=torch.tensor([len(calls)]),
        dealer=torch.tensor([game["dealer"]]),
        dd_tricks=torch.tensor([game["bench_dd"] if game["bench_dd"] is not None else -1]),
    )


def batch_of(game, contracts=None):
    c = contracts if contracts is not None else contracts_of(game)
    batch = PlayBatch(c.owner.clone(), c.trump, c.declarer)
    for card in game["played"]:
        batch.play(torch.tensor([card]))
    return batch
