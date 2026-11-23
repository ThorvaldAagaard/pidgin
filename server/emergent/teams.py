"""Teams: a bidding net, bidding search on or off, and a card player, served under one model id.

`models/teams.json` lists them; the Brill API's `model=<id>` (or `model_id=<id>`) picks one for
/bid, /lead and /play alike. A team loads on the first request that names it, so a team nobody
asks for costs no memory, and the nets it shares with the desks are loaded once.

Every team answer is deterministic, as the Brill API's other answers are: the bidding search draws
its deals from a seed of the position and scores all of them (no clock), and the card search is
seeded by the position as the seat on turn sees it.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass

import numpy as np
import torch

from training.bridge.auction import AuctionState
from emergent import engine
from emergent.deck import N_CALLS

MANIFEST: dict[str, dict] = {}   # id -> its teams.json entry, read at start
TEAMS: dict[str, "Team"] = {}     # id -> Team, filled on first use
_LOCK = threading.Lock()


@dataclass
class Team:
    id: str
    label: str
    bid: object            # a bidserver bidding bot
    bid_search: bool
    play: object           # playdesk.PlayBot, playdmc.DMCPlayBot, playq.QPlayBot or playpimc.PimcPlayBot
    system: int | None = None   # the bidding system card play V4 assumes the team plays (a belief-net slot)
    systems: bool = False       # the team bids any system the table picks (Creole; creole.FAMILIES)


# teams.json "system": the name of the belief-net slot (playpimc) closest to the team's bidding.
# None (no "system") means VieNNa, Pidgin's own.
SYSTEM_SLOTS = {"VieNNa": 0, "SAYC": 1, "2/1": 2, "WBridge5": 3}


def served_ids(env=os.environ):
    """The team ids PIDGIN_TEAMS names (comma-separated), or None to serve every teams.json team.
    A loaded team never unloads, so a small host serves only the teams it lists here."""
    raw = env.get("PIDGIN_TEAMS", "").strip()
    return [t.strip() for t in raw.split(",") if t.strip()] or None


def load_manifest(models_dir=engine.MODELS_DIR):
    """Read teams.json, keeping only the PIDGIN_TEAMS teams when it is set; no net loads here."""
    with open(os.path.join(models_dir, "teams.json")) as fh:
        entries = json.load(fh)
    keep = served_ids()
    if keep is not None:
        unknown = set(keep) - {m["id"] for m in entries}
        if unknown:
            raise ValueError(f"PIDGIN_TEAMS names unknown teams: {', '.join(sorted(unknown))}")
        entries = [m for m in entries if m["id"] in keep]
    MANIFEST.clear()
    MANIFEST.update((m["id"], m) for m in entries)


def get(team_id, models_dir=engine.MODELS_DIR):
    """The team `team_id`, loading it on first use (reusing any net already loaded from the same
    file); None if teams.json has no such id."""
    if team_id not in MANIFEST:
        return None
    with _LOCK:
        if team_id not in TEAMS:
            TEAMS[team_id] = _load(MANIFEST[team_id], models_dir)
        return TEAMS[team_id]


def available(models_dir=engine.MODELS_DIR):
    """The team ids whose weight files are all on disk, in teams.json order."""
    def present(m):
        files = [m["bid"], m["play"]] + [m[k] for k in ("sampler", "hints", "tie") if k in m]
        return all(os.path.exists(os.path.join(models_dir, f)) for f in files)
    return [tid for tid, m in MANIFEST.items() if present(m)]


def _loaded_files():
    """{file: bot} of the team nets built so far, by bid and by play."""
    bids, plays = {}, {}
    for t in TEAMS.values():
        bids.setdefault(t.bid.file, t.bid)
        plays.setdefault(t.play.file, t.play)
    return bids, plays


def _load(m, models_dir):
    from emergent import bidserver, playdesk, playdmc, playq
    bids, plays = _loaded_files()

    def bid_bot(file, family):
        if file not in bids:
            known = engine.BID_MODELS.id_of(file)      # a desk model: share its bot
            if known is not None:
                bids[file] = engine.BID_MODELS[known]
            else:
                path = os.path.join(models_dir, file)
                if family == "creole":
                    from emergent import creole
                    bot = creole.CreoleBidBot(path)
                elif family == "brl":
                    bot = bidserver.BrlBot(path)
                else:
                    bot = bidserver.FourSeatBot(path)
                bot.id, bot.file = os.path.splitext(file)[0], file
                bids[file] = bot
        return bids[file]

    def play_bot(file):
        if file not in plays:
            known = engine.PLAY_MODELS.id_of(file)
            if known is not None:
                plays[file] = engine.PLAY_MODELS[known]
            else:
                plays[file] = playdesk.PlayBot(os.path.join(models_dir, file))
                plays[file].file = file
        return plays[file]

    def dmc_bot(file):
        if file not in plays:
            plays[file] = playdmc.DMCPlayBot(os.path.join(models_dir, file))
            plays[file].file = file
        return plays[file]

    if m.get("play_family") == "dmc":
        play = dmc_bot(m["play"])
        play.hint_file = m.get("hints")
    elif m.get("play_family") == "pimc":
        from emergent import playpimc
        if m["play"] not in plays:
            plays[m["play"]] = playpimc.PimcPlayBot(os.path.join(models_dir, m["play"]), dmc_bot(m["tie"]))
            plays[m["play"]].file = m["play"]
        play = plays[m["play"]]
        play.hint_file = m.get("hints")
    elif m.get("play_family") == "creole":
        from emergent import creole
        if m["play"] not in plays:
            plays[m["play"]] = creole.CreolePlayBot(os.path.join(models_dir, m["play"]),
                                                    bid_bot(m["bid"], m.get("bid_family")))
            plays[m["play"]].file = m["play"]
        play = plays[m["play"]]
        play.hint_file = m.get("hints")
    elif m.get("play_family") == "playq":
        key = f"{m['play']}+{m['sampler']}"
        if key not in plays:
            plays[key] = playq.QPlayBot(os.path.join(models_dir, m["play"]), play_bot(m["sampler"]).net)
            plays[key].file = key
            plays[key].sampler_bot = play_bot(m["sampler"])    # the table's play hints read its policy
        play = plays[key]
    else:
        play = play_bot(m["play"])
    return Team(m["id"], m.get("label", ""), bid_bot(m["bid"], m.get("bid_family")),
                bool(m.get("bid_search")), play, SYSTEM_SLOTS[m["system"]] if "system" in m else None,
                m.get("bid_family") == "creole")


def hint_bot(play):
    """The policy net the table's play hints quote for card player `play`. A value net has no
    policy: it quotes its PIMC sampler, or its teams.json "hints" net (a play_models.json model,
    loaded on the first hint); None if it names neither. A policy net quotes itself."""
    if hasattr(play, "sampler_bot"):
        return play.sampler_bot
    if not hasattr(play, "choose_card"):
        return play
    file = getattr(play, "hint_file", None)
    known = engine.PLAY_MODELS.id_of(file) if file else None
    return engine.PLAY_MODELS[known] if known is not None else None


DEFAULT_TEAM = "PidginV4"   # answers an API request that names no model; BRILL_DEFAULT_MODEL overrides


def default_team():
    want = os.environ.get("BRILL_DEFAULT_MODEL") or DEFAULT_TEAM
    if want in MANIFEST:
        return want
    return next(iter(MANIFEST), None) if served_ids() else None   # PIDGIN_TEAMS: its first team


@torch.no_grad()
def team_call(team, hand, calls, dealer, vul, systems=None):
    """(call, top) as `engine.choose_call`, through the bidding search when the team uses it.
    `systems` (our, their system ids) is told to a team that bids any system (Creole)."""
    from emergent import playpimc
    with playpimc.systems(systems if team.systems else None):
        return _team_call(team, hand, calls, dealer, vul)


def _team_call(team, hand, calls, dealer, vul):
    call, top = engine.choose_call(team.bid, hand, calls, dealer, vul)
    if not team.bid_search:
        return call, top
    searcher = engine.bid_searcher()
    if searcher is None:
        raise RuntimeError("this team bids with search, but the belief net is missing")
    st = AuctionState.from_calls(list(calls), dealer=dealer)
    legal = engine.legal_calls(team.bid, st)
    d = team.bid.decide(torch.as_tensor(np.asarray(hand), dtype=torch.float32)[None],
                        list(calls), dealer, vul, legal)
    call, _ = searcher.choose(team.bid, np.asarray(hand), list(calls), dealer, vul,
                              d["policy"], legal, budget_ms=None)
    assert 0 <= call < N_CALLS and legal[call]
    return int(call), top
