"""The bidding bots: four-seat training nets and the external brl net, loaded from
models/models.json. Each bot's `decide` is its one forward pass (engine.choose_call)."""
import functools
import json
import os

import torch

from training.bridge.calls import PASS
from training.contract.environment import AUCTION_FEATURES
from training.fourseat.model import (competitive_log_probs, load_fourseat_checkpoint,
                                       policy_log_probs)
from emergent import engine
from emergent.deck import N_CALLS

MODELS_DIR = engine.MODELS_DIR
MODELS = engine.BID_MODELS   # id -> bot
CORPUS = {}                  # model id -> {prefix: {"n": int, "calls": {name: stats}}} or None


class FourSeatBot:
    """training four-seat net: greedy over its policy (X via the gate on gated nets)."""

    family = "fourseat"

    def __init__(self, path):
        self.net, ck = load_fourseat_checkpoint(path, "cpu")
        self.net.eval()
        self.step = ck.get("step")
        self.doubles = self.net.n_actions > PASS + 1
        self.competitive = self.net.stage == "D5OWN4XC"
        self.redouble = self.competitive and self.net.redouble
        # X/XX only where Pass would end it, unless the run made them legal everywhere (E46)
        self.final_only = self.competitive and not ck.get("any_seat_double", False)
        self.width = AUCTION_FEATURES + self.net.extra_features
        heads = ["policy", "Q", "tricks"]
        if getattr(self.net, "double_value", False):
            heads.append("double value")
        if getattr(self.net, "gated_double", False):
            heads.append("X gate")
        if self.redouble:
            heads.append("XX gate/value")
        if self.competitive and self.net.sacrifice:
            heads.append("sacrifice gate/value")
        self.info = (f"{ck['stage']} {type(self.net).__name__} · {self.width} input bits · "
                     f"{self.net.n_actions} calls · heads: {', '.join(heads)}")

    def log_probs(self, out, mask):
        return (competitive_log_probs(out, mask) if self.competitive
                else policy_log_probs(out, mask))

    @torch.no_grad()
    def decide(self, hand, calls, dealer, vul, legal):
        hist = torch.tensor([calls], dtype=torch.long) if calls else torch.zeros(1, 0, dtype=torch.long)
        seat = (dealer + len(calls)) % 4
        feats = engine.fourseat_features(self, hist, torch.tensor([dealer]),
                                         torch.tensor([float(vul[0])]), torch.tensor([float(vul[1])]),
                                         torch.tensor([seat]))
        out = self.net(hand, feats)
        n = self.net.n_actions
        probs = self.log_probs(out, torch.tensor([legal[:n]]))[0].exp()
        pad = [0.0] * (N_CALLS - n)
        return {"policy": probs.tolist() + pad, "q": out["contract_q"][0].tolist() + pad,
                "pick": int(probs.argmax()), "out": out, "feats": feats}

    @torch.no_grad()
    def batch_log_probs(self, hands, history, dealer, vul_ns, vul_ew, seat, legal):
        """(B, 38) log policy for B positions at once (-inf when illegal): `decide`'s
        numbers, for the bidding search's rollouts. `history` (B, T), -1 padded."""
        feats = engine.fourseat_features(self, history, dealer, vul_ns.float(), vul_ew.float(), seat)
        n = self.net.n_actions
        lp = self.log_probs(self.net(hands, feats), legal[:, :n])
        return torch.cat((lp, torch.full((len(lp), N_CALLS - n), -torch.inf)), 1)


class BrlBot:
    """harukaki/brl bidding net (Kita et al., IEEE CoG 2024; Apache 2.0, models/brl_LICENSE):
    PyTorch port verified bit-exact against pgx 1.4.0 + JAX. Greedy over its legal calls, like
    brl's own WBridge5 client."""

    family = "brl"
    doubles = redouble = True
    final_only = False                                   # X/XX wherever legal

    def __init__(self, path):
        from emergent.brl_player import BrlNet
        self.net = BrlNet(path).eval()
        self.step = "FSP"
        self.info = ("external model: harukaki/brl FSP (Kita et al. 2024, +1.24 IMPs/board vs "
                     "WBridge5) · policy only, no Q or trick head · 480-d pgx input")

    @torch.no_grad()
    def decide(self, hand, calls, dealer, vul, legal):
        from emergent.brl_player import encode, _PGX_TO_OURS
        seat = (dealer + len(calls)) % 4
        hist = torch.tensor([calls], dtype=torch.long) if calls else torch.zeros(1, 0, dtype=torch.long)
        x = encode(hand, hist, torch.tensor([dealer]), torch.tensor([bool(vul[0])]),
                   torch.tensor([bool(vul[1])]), torch.tensor([seat]))
        logits_pgx = self.net(x)[0]
        logits = torch.empty(N_CALLS)
        logits[_PGX_TO_OURS] = logits_pgx                  # our call order: bids, P, X, XX
        mask = torch.tensor(legal[:N_CALLS])
        probs = torch.softmax(logits.masked_fill(~mask, -torch.inf), -1)
        return {"policy": probs.tolist(), "q": logits.tolist(), "pick": int(probs.argmax()), "x": x}

    @torch.no_grad()
    def batch_log_probs(self, hands, history, dealer, vul_ns, vul_ew, seat, legal):
        """(B, 38) log policy for B positions at once (-inf when illegal); see FourSeatBot."""
        from emergent.brl_player import encode, _PGX_TO_OURS
        x = encode(hands, history, dealer, vul_ns.bool(), vul_ew.bool(), seat)
        logits = torch.empty(len(x), N_CALLS)
        logits[:, _PGX_TO_OURS] = self.net(x)
        return torch.log_softmax(logits.masked_fill(~legal[:, :N_CALLS], -torch.inf), -1)


def load_models(models_dir=MODELS_DIR):
    with open(os.path.join(models_dir, "models.json")) as fh:
        manifest = json.load(fh)
    for m in manifest:
        path = os.path.join(models_dir, m["file"])
        if not os.path.exists(path):  # the public download has only the team models
            continue
        MODELS.register(m, functools.partial(load_bot, m, path))


def load_bot(m, path):
    """The bot for models.json entry `m`; the registry calls this on the model's first use."""
    bot = BrlBot(path) if m.get("family") == "brl" else FourSeatBot(path)
    bot.id, bot.label, bot.file = m["id"], m["label"], m["file"]
    return bot


def corpus(model_id, models_dir=MODELS_DIR):
    """models/corpus_<model id>.json, what each call meant in offline self-play, read on the
    model's first lookup; None for a model without one."""
    if model_id not in CORPUS and model_id in MODELS:
        path = os.path.join(models_dir, f"corpus_{model_id}.json")
        if os.path.exists(path):
            with open(path) as fh:
                CORPUS[model_id] = json.load(fh)
        else:
            CORPUS[model_id] = None
    return CORPUS.get(model_id)
