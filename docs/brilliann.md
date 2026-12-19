# BrilliaNN

BrilliaNN is a bidding net trained by Thorvald Aagaard, the author of the
rule-based Brill bridge bot. It is served on the site as the **BrilliaNN** team
(the Bots line on the table) and through the Brill API as `model=BrilliaNN`.

## What it is

- Checkpoint: `server/models/brilliann_bid_s20000.pt` (17.4 MB, SHA-256
  `dd268e63c0718fa16b57e52743e41551dca8511c4d1a267f6daa2b31539458f7`).
- The same format as the [Pidgin V3.1](pidgin_v3_1.md) bidding model: stage `D5OWN4XC`,
  `FourSeatCompetitiveNet`, 38 calls, redouble on, sacrifice off, doubles from any seat.
  The server's `FourSeatBot` (`server/emergent/bidbots.py`) reads these options from the
  checkpoint.
- It bids only. The BrilliaNN team plays its cards with Pidgin V4 card play.
- Card play V4's belief net has no Brill system slot. The team's `"system": "2/1"` in
  `teams.json` tells it to read BrilliaNN's auctions as 2/1, on the site's tables (both pairs)
  and on the Brill API (`ourSystem` unset or `PIDGIN:OWN`; `PIDGIN:VIENNA` still means VieNNa).

## How it was trained

Thorvald trained it as Brill's partner. It started from a clone of Brill's own calls,
then trained for 20,000 steps of table-score self-play (double-dummy scores) as
Brill's partner against Brill-Brill pairs. Its purpose is to find holes in Brill's
bidding: calls where Brill has no rule, or where a rule does not fire.

On the site its partner is a human or another BrilliaNN, not Brill, so it plays
opposite a system it was not trained with.

## Serve it

Put the checkpoint in `server/models/`. `server/models/models.json` lists it as
`brilliann_bid_s20000` (`model=brilliann_bid_s20000` on the APIs) and `server/models/teams.json` as the
`BrilliaNN` team.
