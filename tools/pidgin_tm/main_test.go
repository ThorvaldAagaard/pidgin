package main

import (
	"bufio"
	"encoding/json"
	"os"
	"strings"
	"testing"
)

func TestScores(t *testing.T) {
	cases := []struct {
		l, s, tr, x int
		v           bool
		want        int
	}{
		{3, 4, 9, 0, false, 400}, {4, 1, 8, 1, true, -500}, {1, 0, 13, 2, true, 2630},
		{4, 2, 10, 0, true, 620}, {2, 3, 8, 1, false, 470}, {7, 4, 13, 0, false, 1520},
		{6, 2, 12, 0, true, 1430}, {3, 4, 5, 1, false, -800}, {3, 4, 5, 2, true, -2200},
	}
	for _, c := range cases {
		if got := contractScore(c.l, c.s, c.tr, c.x, c.v); got != c.want {
			t.Errorf("%+v: got %d", c, got)
		}
	}
}

func TestBench(t *testing.T) {
	d, err := parsePBN(benchPBN)
	if err != nil || len(d) != 200 {
		t.Fatalf("%v %d", err, len(d))
	}
	if d[0].Hands[1] != ".T94.987653.K973" || d[0].Dealer != 2 || d[0].Vul != "All" {
		t.Fatalf("%+v", d[0])
	}
}

// Replays rows the Python table manager wrote: legality, contract, card order and score.
func TestReplayPython(t *testing.T) {
	for _, p := range []string{"A.jsonl", "B.jsonl"} {
		f, err := os.Open(os.Getenv("HOME") + "/code/bridge/lab/runs/bba8744_v4_dup200_2026-11-16/" + p)
		if err != nil {
			t.Skip(err)
		}
		deals, _ := parsePBN(benchPBN)
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<20)
		n := 0
		for sc.Scan() {
			var r Row
			json.Unmarshal(sc.Bytes(), &r)
			b := &Board{deal: deals[r.Board-1]}
			for _, tok := range strings.Fields(r.Auction) {
				c, err := parseCall(tok)
				if err != nil || !legalCall(b.calls, c) {
					t.Fatalf("board %d: %s", r.Board, tok)
				}
				b.calls = append(b.calls, c)
			}
			if !auctionOver(b.calls) {
				t.Fatalf("board %d: auction not over", r.Board)
			}
			b.con = contractFrom(b.calls, b.deal.Dealer)
			tab := &Table{tcp: map[int]*Seat{}}
			for _, cn := range r.Play {
				c, _ := parseCard(cn)
				if err := tab.recordCard(b, c); err != nil {
					t.Fatalf("board %d: %v", r.Board, err)
				}
			}
			if b.con != nil {
				b.done = len(b.played) == 52
			}
			g := scoreBoard(b, &Config{})
			if g.NsScore != r.NsScore || g.Contract != r.Contract {
				t.Fatalf("board %d: %s %d vs %s %d", r.Board, g.Contract, g.NsScore, r.Contract, r.NsScore)
			}
			n++
		}
		if n != 200 {
			t.Fatalf("%s: %d rows", p, n)
		}
	}
}
