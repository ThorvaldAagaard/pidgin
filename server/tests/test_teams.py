"""The Brill API's teams (models/teams.json): PidginV1, BRL, PidginV2, PidginV3.1, PidginV3.2 by `model=<id>`.

    python3 -m pytest -q tests/test_teams.py
"""

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from emergent import bidserver, engine, teams  # noqa: E402
from tests.test_apis import deal, hand_text, play_board  # noqa: E402

IDS = ["PidginV1", "BRL", "PidginV2", "PidginV3.1", "PidginV3.2", "PidginV4", "BrilliaNN", "Creole"]


class WithModel:
    """A test client that adds `model=<id>` to every Brill request."""

    def __init__(self, client, model):
        self.client, self.model = client, model

    def get(self, path, query_string):
        return self.client.get(path, query_string={**query_string, "model": self.model})


@pytest.fixture(scope="module")
def client():
    bidserver.create_app()
    return bidserver.app.test_client()


def test_teams_load_on_first_use(client):
    q = {"seat": "N", "dealer": "N", "vul": "None", "ctx": "", "hand": hand_text(deal(3)[0])}
    teams.TEAMS.clear()
    assert client.get("/apis/brill/bid", query_string={**q, "model": "BRL"}).json["model"] == "BRL"
    assert list(teams.TEAMS) == ["BRL"]
    assert client.get("/apis/brill/bid", query_string=q).json["model"] == teams.DEFAULT_TEAM   # no model: default
    assert list(teams.TEAMS) == ["BRL", teams.DEFAULT_TEAM]



def test_desk_models_load_on_first_use(client):
    """A fresh worker loads no net; the default team's first answer loads only its own."""
    bidserver.create_app()
    teams.TEAMS.clear()
    assert not engine.BID_MODELS.loaded() and not engine.PLAY_MODELS.loaded()
    assert "D_cw_s75k" in engine.BID_MODELS                  # listed all the same
    q = {"seat": "N", "dealer": "N", "vul": "None", "ctx": "", "hand": hand_text(deal(3)[0])}
    assert client.get("/apis/brill/bid", query_string=q).json["model"] == teams.DEFAULT_TEAM
    assert list(engine.BID_MODELS.loaded()) == ["pidginv3_1_bid_s20000"]   # shared with the team
    assert not engine.PLAY_MODELS.loaded()      # the team plays the DMC net, not a desk model

def test_bbo_uses_the_default_team(client):
    """robot.php names no model: the default team bids and plays, card search and all."""
    h = deal(3)
    q = {"pov": "N", "d": "n", "v": "-", "n": hand_text(h[0]), "h": ""}
    r = client.get("/apis/bbo.php", query_string=q).data.decode()
    assert f'model="{teams.DEFAULT_TEAM}"' in r and '<r type="bid"' in r
    q = {**q, "h": "1c-p-p-p", "pov": "E", "e": hand_text(h[1])}   # North declares 1C; East leads
    r = client.get("/apis/bbo.php", query_string=q).data.decode()
    assert f'model="{teams.DEFAULT_TEAM}"' in r and '<r type="play"' in r


def test_root_lists_the_teams(client):
    assert client.get("/apis/brill/").json["models"] == IDS


@pytest.mark.parametrize("model", IDS)
def test_full_board(client, model):
    t0 = time.time()
    ctx, played = play_board(WithModel(client, model), deal(7), 0, "None")
    print(f"{model}: {ctx} {time.time() - t0:.1f}s")
    assert played is None or len(played) == 52


def test_model_id_works_too(client):
    q = {"seat": "N", "dealer": "N", "vul": "None", "ctx": "", "hand": hand_text(deal(3)[0])}
    for m in IDS:
        assert client.get("/apis/brill/bid", query_string={**q, "model_id": m}).json["model"] == m
    assert client.get("/apis/brill/bid", query_string={**q, "model_id": "nope"}).status_code == 400


def test_team_bid_search_is_deterministic(client):
    q = {"seat": "N", "dealer": "N", "vul": "None", "ctx": "", "hand": hand_text(deal(11)[0]), "model": "PidginV2"}
    assert teams.TEAMS["PidginV2"].bid_search
    assert client.get("/apis/brill/bid", query_string=q).json == client.get("/apis/brill/bid", query_string=q).json


def test_brilliann_cards_read_its_auctions_as_2_over_1(client, monkeypatch):
    """teams.json "system": card play V4 reads the BrilliaNN pair as 2/1, the belief-net slot that
    best fits BrilliaNN's auctions; ourSystem=PIDGIN:VIENNA still says VieNNa."""
    from emergent import playpimc
    team = teams.get("BrilliaNN")
    assert team.system == playpimc.TWO_OVER_ONE and teams.get("PidginV4").system is None
    seen = []
    real = type(team.play).choose_card

    def spy(self, *a, **k):
        seen.append(playpimc.SYSTEMS.get())
        return real(self, *a, **k)
    monkeypatch.setattr(type(team.play), "choose_card", spy)
    h = deal(3)
    q = {"seat": "E", "dealer": "N", "vul": "None", "ctx": "1C------", "hand": hand_text(h[1]),
         "model": "BrilliaNN"}
    assert client.get("/apis/brill/lead", query_string=q).status_code == 200
    assert client.get("/apis/brill/lead", query_string={**q, "ourSystem": "PIDGIN:VIENNA"}).status_code == 200
    assert client.get("/apis/brill/lead", query_string={**q, "model": "PidginV4"}).status_code == 200
    T = playpimc.TWO_OVER_ONE
    assert seen == [(T, T), (playpimc.VIENNA, T), (playpimc.VIENNA, T)]


def test_v4_api_cards_never_stop_on_the_clock(client, monkeypatch):
    """Card play V4 over the API solves every layout, so the card does not depend on the
    server's speed: a zero time budget changes nothing."""
    from emergent import playpimc
    budgets = []
    solve = playpimc.solve_many
    monkeypatch.setattr(playpimc, "BUDGET_S", 0.0)
    monkeypatch.setattr(playpimc, "solve_many", lambda jobs, b, m: budgets.append(b) or solve(jobs, b, m))
    hands = deal(11)
    q = {"seat": "E", "dealer": "N", "vul": "None", "ctx": "1S--2S--4S------", "hand": hand_text(hands[1]),
         "model": "PidginV4"}
    lead = client.get("/apis/brill/lead", query_string=q).json["card"]
    client.get("/apis/brill/play", query_string={**q, "seat": "N", "hand": hand_text(hands[0]),
                                                 "dummy": hand_text(hands[2]), "played": lead})
    assert budgets and all(b == float("inf") for b in budgets)


def test_pidgin_teams_serves_only_the_listed_teams(monkeypatch):
    """PIDGIN_TEAMS=Creole (the small live host): only Creole is listed, it answers a request that
    names no model, and the other teams are unknown ids."""
    monkeypatch.setenv("PIDGIN_TEAMS", "Creole")
    monkeypatch.delenv("BRILL_DEFAULT_MODEL", raising=False)
    try:
        teams.load_manifest()
        assert list(teams.MANIFEST) == ["Creole"]
        assert teams.default_team() == "Creole"
        assert teams.get("PidginV4") is None
        monkeypatch.setenv("PIDGIN_TEAMS", "Creole,NoSuchTeam")
        with pytest.raises(ValueError):
            teams.load_manifest()
    finally:
        monkeypatch.delenv("PIDGIN_TEAMS")
        teams.load_manifest()
    assert list(teams.MANIFEST) == IDS and teams.default_team() == "PidginV4"
