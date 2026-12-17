"""The engine's search defaults reach the Brill API.

    python3 -m pytest -q tests/test_engine.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from emergent import apis, engine, server  # noqa: E402
from emergent.deck import RANKS  # noqa: E402

SEATS = "NESW"


@pytest.fixture(scope="module")
def client():
    if not engine.BID_MODELS:
        server.create_app()
    return server.app.test_client()


def hand_text(owners, seat):
    return ".".join("".join(RANKS[c % 13] for c in range(s * 13, s * 13 + 13) if owners[c] == seat)
                    for s in range(4))


def test_search_is_on_by_default_on_the_api(client):
    """CONFIG.search is the APIs' default: declarer asked for dummy's card reaches the searcher."""
    assert engine.CONFIG.search and engine.CONFIG.samples == 20
    assert engine.CONFIG.budget_ms == 900 and engine.CONFIG.defence == "all"
    assert engine.CONFIG.defence_from == 2
    owners = np.random.default_rng(22).permutation(np.repeat(np.arange(4), 13))
    calls = [apis.parse_call(t) for t in ("1S", "--", "2S", "--", "4S", "--", "--", "--")]
    contract = apis.playbots.contract_from_calls(calls, 0)
    declarer, dummy = contract["declarer"], (contract["declarer"] + 2) % 4
    leader = (declarer + 1) % 4
    _, bot = apis.play_model(None)
    player = engine.searcher(bot)
    hands = [[c for c in range(52) if owners[c] == seat] for seat in range(4)]
    lead = min(hands[leader])
    before = player.solves
    r = client.get("/apis/brill/play", query_string={
        "seat": SEATS[declarer], "dealer": "N", "vul": "None", "ctx": "1S--2S--4S------",
        "play_model": engine.default_play_model(),
        "hand": hand_text(owners, declarer), "dummy": hand_text(owners, dummy),
        "played": apis.card_name(lead)})
    assert r.status_code == 200, r.json
    assert player.solves > before and apis.parse_card(r.json["card"]) in hands[dummy]
