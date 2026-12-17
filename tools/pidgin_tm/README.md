# pidgin_tm: play BBA against Pidgin on your own PC

`pidgin_tm.exe` is a small table manager. It uses the Blue Chip Bridge protocol.
Two seats at the table are your bots (for example BBA). They connect to `pidgin_tm.exe`
the same way they connect to any Blue Chip table manager.
The other two seats are Pidgin. `pidgin_tm.exe` asks the Pidgin server on the
internet (https://bridge.localgeek.jp) for each Pidgin call and card.

You install nothing. You need Windows and an internet connection.

## Play one table

1. Put `pidgin_tm.exe` in a folder, for example `C:\pidgin_tm`.
2. Double-click `pidgin_tm.exe`.
   Pidgin plays North-South. A window says: `Waiting on port 2000 for East and West ...`
3. Start BBA two times, once for East and once for West
   (`--TM_MEMBER`: 0 = North, 1 = East, 2 = South, 3 = West):

   ```
   BBA.exe --SERVER 127.0.0.1 --PORT 2000 --TM_MEMBER 1 --TEAM1 0 --TEAM2 0 --CC1 C:\BBA\Pidgin.bbsa --CC2 C:\BBA\BBA-21GF.bbsa --HAND C:\BBA\dummy.pbn
   BBA.exe --SERVER 127.0.0.1 --PORT 2000 --TM_MEMBER 3 --TEAM1 0 --TEAM2 0 --CC1 C:\BBA\Pidgin.bbsa --CC2 C:\BBA\BBA-21GF.bbsa --HAND C:\BBA\dummy.pbn
   ```

   `--CC1` is the North-South card (here Pidgin's card). `--CC2` is the East-West card.
   `--HAND` must name a file, but the deals come from `pidgin_tm.exe`.
   Add `--INVISIBLE` if you do not want to see the BBA windows.

The table plays the 200 Pidgin bench deals. Each board writes one line in the window.
The results go into the same folder:

- `table_pidgin_NS.jsonl`: one line per board (auction, contract, tricks, score, cards).
- `table_pidgin_NS.pbn`: the same boards as PBN, with the auction and the play.
- `table_pidgin_NS.jsonl.protocol.log`: every message on the table, for problems.

If a table stops, start the same command again. It skips the boards that are done.

## Play a duplicate match (two tables)

Open a Command Prompt (Windows key, type `cmd`, Enter) in the folder.

Table A, Pidgin North-South, BBA East-West, port 2000:

```
pidgin_tm.exe --pidgin-seats NS --port 2000 --out A.jsonl
```

Start BBA with `--PORT 2000` and `--TM_MEMBER 1`, and again with `--TM_MEMBER 3`.
Use `--CC1 Pidgin.bbsa --CC2 BBA-21GF.bbsa` (Pidgin is North-South here).

Table B, Pidgin East-West, BBA North-South, port 2001, in a second Command Prompt:

```
pidgin_tm.exe --pidgin-seats EW --port 2001 --out B.jsonl
```

Start BBA with `--PORT 2001` and `--TM_MEMBER 0`, and again with `--TM_MEMBER 2`.
Use `--CC1 BBA-21GF.bbsa --CC2 Pidgin.bbsa` (Pidgin is East-West here).

The two tables can run at the same time. When both are done, get the IMP score:

```
pidgin_tm.exe --pair A.jsonl,B.jsonl
```

This prints Pidgin's IMPs per board (with a 95% error bar), the total, and won/lost/tied boards.

## Options

| Option | Default | What it does |
|---|---|---|
| `--pidgin-seats` | `NS` | Seats for Pidgin: `NS` or `EW`. Your bots take the other two. |
| `--port` | `2000` | Port for the Blue Chip connections. |
| `--model` | `PidginV4` | Pidgin model on the server. |
| `--out` | `table_pidgin_NS.jsonl` | Results file. The PBN file gets the same name with `.pbn`. |
| `--pbn` | (built in) | A PBN file with your own deals. Without it: the 200 Pidgin bench deals (`bench200.pbn`). |
| `--random N --seed S` | | Play N random deals. The same seed gives the same deals. |
| `--first` | `1` | Start at this deal of the file. |
| `--boards` | all | Number of deals to play. |
| `--host` | `127.0.0.1` | Use `0.0.0.0` if BBA runs on a different computer. |
| `--api` | `https://bridge.localgeek.jp/apis/brill` | Pidgin server. |
| `--pair A,B` | | Score two finished tables and stop. |

Each Pidgin call or card is one internet request. The program tries a request 3 times
before it stops.

## For developers

`main.go` uses only the Go standard library. Build:

```
cd tools/pidgin_tm
GOOS=windows GOARCH=amd64 go build -o pidgin_tm.exe .
go build -o pidgin_tm .
go test ./...
```

`bench200.pbn` holds the deals of `emergent.bench.board_json(i)` for i = 0..199
(from `server/emergent/bench.py`). It is built into the exe.
To make it again, run from the repository root:

```
cd server && PYTHONPATH=. python -c "
from emergent import bench
out = ['% Pidgin bench: 200 deals from emergent.bench.board_json(i), i = 0..199', '']
for i in range(200):
    b = bench.board_json(i); h = b['hands']
    out += ['[Event \"Pidgin bench\"]', '[Board \"%d\"]' % b['board'], '[Dealer \"%s\"]' % b['dealer'],
            '[Vulnerable \"%s\"]' % b['vul'], '[Deal \"N:%s %s %s %s\"]' % (h['N'], h['E'], h['S'], h['W']), '']
open('../tools/pidgin_tm/bench200.pbn', 'w', newline='\r\n').write('\n'.join(out))
"
```

The Pidgin requests are the Brill seat API (`/bid`, `/lead`, `/play`), answered by
`server/emergent/apis.py`. The `jsonl` rows have the same fields as the rows of the
Python table manager used for our own BBA tests.
