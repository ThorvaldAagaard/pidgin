# Creole

Creole is one bidding net that bids 33 bidding systems. You pick the system at the table; the
net is told which system each side plays. It is served on the site as the **Creole** team and
through the Brill API as `model=Creole`.

| Part | What | File in `server/models/` |
|---|---|---|
| Bidding | Creole joint net: a causal transformer (29M parameters) over the board's events, with an embedding for our side's and the opponents' system | `creole_bid_rl2_s4500.pt` |
| Card play | m2 belief net (card play V4's belief net, retrained on all 33 systems) + PIMC, as [Pidgin V4](pidgin_v4.md) | `creole_belief_m2_s61962.pt` |
| Tie-break | The joint net's card head picks among cards PIMC scores within 0.05 tricks of the best | (the bidding file) |
| Play hints | Pidgin V1 card-play model | `play_E48_wideleagueH.pt` |

Code: `server/emergent/creole.py`. PIMC is shared with card play V4 (`server/emergent/playpimc.py`).

## Systems

The table offers eight families. A family plays its first dialect unless you pick another.
Every chair plays the chosen system: your partner and both opponents. The nets are told
(chosen system, chosen system).

| Family | Dialects (registry name) — the first is the default |
|---|---|
| 2/1 GF | **GIB / BBO** (`gib_bbo`), BEN 2/1 (`2/1`), EPBot cards: `ep_21gf`, `ep_gib`, `ep_gib-21gf`, `ep_ben-21gf`, `ep_lia-21gf`, `ep_qplus-21gf`, `ep_wbridge5-21gf`, `ep_brill` |
| SAYC | **SAYC** (`SAYC`), EPBot cards: `ep_sayc`, `ep_ben`, `ep_wb5`, `ep_robo-sayc`, `ep_shark-sayc`, `ep_bluechip-sayc`, `ep_meadowlark` |
| VieNNa | `VieNNa` (Pidgin's own system; [convention card](../server/emergent/bidserver_static/card.html)) |
| Acol | `ep_acol` |
| Polish Club | `ep_wj` |
| Precision | `ep_prec` |
| UCBC | `ep_ben-ucbc` |
| WBridge5 | `wb5` |

A new tab plays 2/1 GF, GIB / BBO dialect: the system most online players know.
SAYC defaults to the `SAYC` token, the SAYC data of the first multi-system nets.
Registry names starting `ep_` are bidding systems taken from EPBot convention cards.
The net also has rows for nine research bidders (`brl_fsp`, `brl_sl`, `D75`, `e2b`, `E46`,
`E49B`, `E28`, `hi3_lo`, `hi52k`); the table does not offer them. Families and defaults are
`creole.FAMILIES`.

On the Brill API (`model_id=Creole`), `ourSystem` / `theirSystem` take any registry name
above, in any case (`ep_acol`, `GIB_BBO`), and the Brill names of the other teams
([serving](serving.md#bidding-systems-on-the-brill-api)): `PIDGIN:OWN` and `PIDGIN:VIENNA` are
VieNNa, `21GF-GIB` and `21GF` are `2/1`. Unnamed, Creole bids VieNNa and reads the opponents as
2/1. `GET /apis/brill/` lists the names under `creoleSystems`.

## How it was trained

1. Supervised start (`bid1`): the joint net, told every registry system (33 systems plus
   "unknown"), trained on full boards: Pidgin's VieNNa, SAYC and 2/1 self-play, and auctions of
   systems 4–32 (the GIB/BBO data, the research bidders and the EPBot cards) with cards played
   by Pidgin's card-play nets. VieNNa calls and its own cards learn from a Pidgin teacher net;
   the other systems' calls learn their labels.
2. RL (`rl2`): from `bid1`, self-play against a league of its own snapshots, over all 33 systems.
   The served file is step 4,500.
3. The m2 belief net started from card play V4's belief net and trained on deals bid and played
   in all 33 systems, told both systems and each side's card-play style. Creole tells it card
   play V3.2 for the side on turn and "unknown" for the other side.

The trainers are in the lab repository (`runs/sysgen/`). Write the serving files from their
checkpoints:

```bash
LAB=~/code/bridge/lab/runs/sysgen
python scripts/export_creole.py --bid $LAB/tourn/rl2_s4500.pt --init $LAB/bid1/last.pt \
    --belief $LAB/m2/net_061962.pt --bid-name rl2_s4500 --out server/models
```

`--init` gives the architecture when the bidding checkpoint has none. The script keeps only the
weights the server reads and prints the file names. To serve a newer bidding checkpoint, export
it and change `"bid"` of the `Creole` entry in `server/models/teams.json`.

## Speed

On one CPU thread a card takes 0.20 s on average (0.54 s at the 90th percentile; 72 cards,
first 12 cards of 6 boards), the same as card play V4; PIMC's solving stops after 0.6 s a
card (`PIMC_BUDGET_S`). A call takes about 15 ms. Loading Creole adds about 0.5 GB of memory;
it loads on the first request that names it.
