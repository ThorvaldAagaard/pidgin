// pidgin_tm: a Blue Chip Bridge table manager for one table. Two seats are Blue Chip TCP
// clients (for example BBA/EPBot); the other two are Pidgin, played through the public
// Brill seat API (https://bridge.localgeek.jp/apis/brill/{bid,lead,play}).
//
//	pidgin_tm --pidgin-seats NS --out tableA.jsonl
//	pidgin_tm --pair tableA.jsonl,tableB.jsonl
//
// Go standard library only. See README.md.
package main

import (
	"bufio"
	_ "embed"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

//go:embed bench200.pbn
var benchPBN string

const (
	PASS = 35
	DBL  = 36
	RDBL = 37
)

var (
	SEATS   = "NESW"
	NAMES   = []string{"North", "East", "South", "West"}
	SUITS   = "SHDC"          // card = suit*13 + rank
	RANKS   = "AKQJT98765432" // rank 0 = ace
	STRAINS = "CDHSN"         // bid = (level-1)*5 + strain
	VUL_BC  = map[string]string{"None": "Neither", "NS": "N/S", "EW": "E/W", "All": "Both"}
)

// ------------------------------------------------------------------ deals

type Deal struct {
	Num    int
	Dealer int
	Vul    string    // None NS EW All
	Hands  [4]string // S.H.D.C, by seat N E S W
}

func normVul(v string) (string, error) {
	switch strings.ToUpper(strings.TrimSpace(v)) {
	case "NONE", "LOVE", "-", "O", "":
		return "None", nil
	case "NS", "N/S", "N-S":
		return "NS", nil
	case "EW", "E/W", "E-W":
		return "EW", nil
	case "ALL", "BOTH", "B":
		return "All", nil
	}
	return "", fmt.Errorf("bad vulnerability %q", v)
}

// Standard dealer and vulnerability for a board number.
func boardDealer(n int) int { return (n - 1) % 4 }
func boardVul(n int) string {
	return []string{"None", "NS", "EW", "All", "NS", "EW", "All", "None",
		"EW", "All", "None", "NS", "All", "None", "NS", "EW"}[(n-1)%16]
}

var tagRe = regexp.MustCompile(`^\[(\w+)\s+"([^"]*)"\]`)

func parsePBN(text string) ([]Deal, error) {
	var deals []Deal
	cur := map[string]string{}
	flush := func() error {
		if cur["Deal"] == "" {
			cur = map[string]string{}
			return nil
		}
		d := Deal{}
		n, err := strconv.Atoi(strings.TrimSpace(cur["Board"]))
		if err != nil {
			n = len(deals) + 1
		}
		d.Num = n
		d.Dealer = boardDealer(n)
		if s := strings.TrimSpace(cur["Dealer"]); s != "" {
			i := strings.Index(SEATS, strings.ToUpper(s[:1]))
			if i < 0 {
				return fmt.Errorf("board %d: bad dealer %q", n, s)
			}
			d.Dealer = i
		}
		d.Vul = boardVul(n)
		if v, ok := cur["Vulnerable"]; ok {
			if d.Vul, err = normVul(v); err != nil {
				return fmt.Errorf("board %d: %v", n, err)
			}
		}
		deal := strings.TrimSpace(cur["Deal"])
		first := strings.Index(SEATS, strings.ToUpper(deal[:1]))
		if first < 0 || len(deal) < 3 || deal[1] != ':' {
			return fmt.Errorf("board %d: bad deal %q", n, deal)
		}
		hands := strings.Fields(deal[2:])
		if len(hands) != 4 {
			return fmt.Errorf("board %d: deal needs 4 hands: %q", n, deal)
		}
		seen := map[int]bool{}
		for i, h := range hands {
			cards, err := parseHand(h)
			if err != nil {
				return fmt.Errorf("board %d: %v", n, err)
			}
			for _, c := range cards {
				seen[c] = true
			}
			d.Hands[(first+i)%4] = strings.ToUpper(h)
		}
		if len(seen) != 52 {
			return fmt.Errorf("board %d: deal does not hold 52 different cards", n)
		}
		deals = append(deals, d)
		cur = map[string]string{}
		return nil
	}
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		m := tagRe.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		if _, dup := cur[m[1]]; dup && (m[1] == "Board" || m[1] == "Deal") {
			if err := flush(); err != nil {
				return nil, err
			}
		}
		cur[m[1]] = m[2]
	}
	if err := flush(); err != nil {
		return nil, err
	}
	return deals, nil
}

func randomDeals(n int, seed uint64) []Deal {
	r := rand.New(rand.NewPCG(seed, 0x9e3779b97f4a7c15))
	out := make([]Deal, n)
	for b := range out {
		perm := r.Perm(52)
		var hand [4][]int
		for i, c := range perm {
			hand[i/13] = append(hand[i/13], c)
		}
		d := Deal{Num: b + 1, Dealer: boardDealer(b + 1), Vul: boardVul(b + 1)}
		for s := 0; s < 4; s++ {
			d.Hands[s] = handString(hand[s])
		}
		out[b] = d
	}
	return out
}

func handString(cards []int) string {
	parts := make([]string, 4)
	for c := 0; c < 52; c++ {
		for _, x := range cards {
			if x == c {
				parts[c/13] += string(RANKS[c%13])
			}
		}
	}
	return strings.Join(parts, ".")
}

func parseHand(h string) ([]int, error) {
	parts := strings.Split(strings.ToUpper(strings.ReplaceAll(h, "10", "T")), ".")
	if len(parts) != 4 {
		return nil, fmt.Errorf("hand %q: want S.H.D.C", h)
	}
	var cards []int
	for s, p := range parts {
		if p == "-" {
			continue
		}
		for _, ch := range p {
			r := strings.IndexRune(RANKS, ch)
			if r < 0 {
				return nil, fmt.Errorf("hand %q: bad rank %q", h, ch)
			}
			cards = append(cards, s*13+r)
		}
	}
	if len(cards) != 13 {
		return nil, fmt.Errorf("hand %q: %d cards, want 13", h, len(cards))
	}
	return cards, nil
}

// ------------------------------------------------------------------ rules

func cardName(c int) string { return string(SUITS[c/13]) + string(RANKS[c%13]) } // "SA"

func parseCard(t string) (int, error) {
	t = strings.ToUpper(strings.TrimSpace(t))
	if len(t) != 2 || !strings.ContainsRune(SUITS, rune(t[0])) || !strings.ContainsRune(RANKS, rune(t[1])) {
		return 0, fmt.Errorf("bad card %q", t)
	}
	return strings.IndexByte(SUITS, t[0])*13 + strings.IndexByte(RANKS, t[1]), nil
}

func parseCall(t string) (int, error) {
	t = strings.ToUpper(strings.TrimSpace(t))
	switch t {
	case "--", "P", "PASS":
		return PASS, nil
	case "DB", "X", "D", "DBL", "DOUBLE":
		return DBL, nil
	case "RD", "XX", "R", "RDBL", "REDOUBLE":
		return RDBL, nil
	}
	t = strings.TrimSuffix(t, "T") // NT -> N
	if len(t) == 2 && t[0] >= '1' && t[0] <= '7' && strings.ContainsRune(STRAINS, rune(t[1])) {
		return int(t[0]-'1')*5 + strings.IndexByte(STRAINS, t[1]), nil
	}
	return 0, fmt.Errorf("bad call %q", t)
}

// callToken: dialect "brill" (1N -- Db Rd), "plain" (1N P X XX) or "pbn" (1NT Pass X XX).
func callToken(c int, dialect string) string {
	switch c {
	case PASS:
		return map[string]string{"brill": "--", "plain": "P", "pbn": "Pass"}[dialect]
	case DBL:
		return map[string]string{"brill": "Db", "plain": "X", "pbn": "X"}[dialect]
	case RDBL:
		return map[string]string{"brill": "Rd", "plain": "XX", "pbn": "XX"}[dialect]
	}
	s := fmt.Sprintf("%d%c", c/5+1, STRAINS[c%5])
	if dialect == "pbn" && c%5 == 4 {
		s += "T"
	}
	return s
}

func auctionOver(calls []int) bool {
	n := len(calls)
	return n >= 4 && calls[n-1] == PASS && calls[n-2] == PASS && calls[n-3] == PASS
}

func legalCall(calls []int, c int) bool {
	if auctionOver(calls) || c < 0 || c > RDBL {
		return false
	}
	last, lastI := -1, -1 // last non-pass call
	lastBid := -1
	for i, x := range calls {
		if x != PASS {
			last, lastI = x, i
		}
		if x < PASS {
			lastBid = x
		}
	}
	byOpp := lastI >= 0 && (len(calls)-lastI)%2 == 1
	switch {
	case c == PASS:
		return true
	case c == DBL:
		return last >= 0 && last < PASS && byOpp
	case c == RDBL:
		return last == DBL && byOpp
	}
	return c > lastBid
}

type Contract struct {
	Level, Strain, Trump, Doubled, Declarer int // Trump: suit index S H D C, 4 = NT
}

func contractFrom(calls []int, dealer int) *Contract {
	lastI := -1
	for i, x := range calls {
		if x < PASS {
			lastI = i
		}
	}
	if lastI < 0 {
		return nil
	}
	bid := calls[lastI]
	k := &Contract{Level: bid/5 + 1, Strain: bid % 5}
	k.Trump = map[int]int{0: 3, 1: 2, 2: 1, 3: 0, 4: 4}[k.Strain]
	side := (dealer + lastI) % 2
	for i, x := range calls {
		if x < PASS && x%5 == k.Strain && (dealer+i)%2 == side {
			k.Declarer = (dealer + i) % 4
			break
		}
	}
	for _, x := range calls[lastI+1:] {
		if x == DBL {
			k.Doubled = 1
		} else if x == RDBL {
			k.Doubled = 2
		}
	}
	return k
}

func (k *Contract) String() string {
	return fmt.Sprintf("%d%c%s %c", k.Level, STRAINS[k.Strain], strings.Repeat("X", k.Doubled), SEATS[k.Declarer])
}

func trickWinner(trick []int, leader, trump int) int {
	best := 0
	for i := 1; i < len(trick); i++ {
		c, b := trick[i], trick[best]
		if c/13 == b/13 {
			if c%13 < b%13 {
				best = i
			}
		} else if c/13 == trump {
			best = i
		}
	}
	return (leader + best) % 4
}

// seatAfter: who plays card number len(played) (the seat itself, dummy included).
func seatAfter(played []int, k *Contract) int {
	leader := (k.Declarer + 1) % 4
	full := len(played) / 4 * 4
	for i := 0; i < full; i += 4 {
		leader = trickWinner(played[i:i+4], leader, k.Trump)
	}
	return (leader + len(played) - full) % 4
}

func contractScore(level, strain, tricks, doubled int, vul bool) int {
	need := level + 6
	mult := []int{1, 2, 4}[doubled]
	if tricks >= need {
		per := 30
		if strain < 2 {
			per = 20
		}
		base := per * level
		if strain == 4 {
			base += 10
		}
		base *= mult
		s := base
		if base >= 100 {
			s += map[bool]int{false: 300, true: 500}[vul]
		} else {
			s += 50
		}
		if level == 6 {
			s += map[bool]int{false: 500, true: 750}[vul]
		} else if level == 7 {
			s += map[bool]int{false: 1000, true: 1500}[vul]
		}
		s += []int{0, 50, 100}[doubled]
		over := tricks - need
		if doubled == 0 {
			s += over * per
		} else {
			s += over * map[bool]int{false: 50, true: 100}[vul] * mult
		}
		return s
	}
	down := need - tricks
	if doubled == 0 {
		return -down * map[bool]int{false: 50, true: 100}[vul]
	}
	pen := 0
	for i := 1; i <= down; i++ {
		switch {
		case vul && i == 1:
			pen += 200
		case vul:
			pen += 300
		case i == 1:
			pen += 100
		case i <= 3:
			pen += 200
		default:
			pen += 300
		}
	}
	return -pen * mult / 2
}

func imps(d int) int {
	a := d
	if a < 0 {
		a = -a
	}
	n := 0
	for _, t := range []int{20, 50, 90, 130, 170, 220, 270, 320, 370, 430, 500, 600, 750, 900,
		1100, 1300, 1500, 1750, 2000, 2250, 2500, 3000, 3500, 4000} {
		if a >= t {
			n++
		}
	}
	if d < 0 {
		return -n
	}
	return n
}

// ------------------------------------------------------------------ Brill API

type API struct {
	base, model string
	client      *http.Client
}

// ask GETs base/path?q and returns field key of the JSON answer. 3 tries, backoff 2 s, 4 s.
func (a *API) ask(path string, q url.Values, key string) (string, error) {
	q.Set("model", a.model)
	u := strings.TrimRight(a.base, "/") + "/" + path + "?" + q.Encode()
	var last error
	for try := 0; try < 3; try++ {
		if try > 0 {
			time.Sleep(time.Duration(2<<(try-1)) * time.Second)
		}
		resp, err := a.client.Get(u)
		if err != nil {
			last = err
			continue
		}
		body, err := io.ReadAll(resp.Body)
		resp.Body.Close()
		if err != nil {
			last = err
			continue
		}
		var js map[string]any
		if err := json.Unmarshal(body, &js); err != nil || resp.StatusCode != 200 {
			last = fmt.Errorf("HTTP %d: %.300s", resp.StatusCode, body)
			continue
		}
		if s, ok := js[key].(string); ok {
			return s, nil
		}
		last = fmt.Errorf("no %q in answer: %.300s", key, body)
	}
	return "", fmt.Errorf("%s failed 3 times: %v (%s)", path, last, u)
}

// ------------------------------------------------------------------ table

type Board struct {
	deal   Deal
	calls  []int
	played []int
	con    *Contract
	done   bool
}

func (b *Board) nextBidder() int { return (b.deal.Dealer + len(b.calls)) % 4 }
func (b *Board) nextPlayer() int { return seatAfter(b.played, b.con) }
func (b *Board) dummy() int      { return (b.con.Declarer + 2) % 4 }

type Seat struct {
	t              *Table
	seat           int
	conn           net.Conn
	rd             *bufio.Reader
	wmu            sync.Mutex
	ncalls, ncards int
	boardSeen      int
	waitingStart   bool
	pending        string // "X to lead", held until this client has seen every call and card
	name           string
}

type Table struct {
	mu       sync.Mutex
	cv       *sync.Cond
	board    *Board
	ended    bool
	err      string
	tcp      map[int]*Seat
	tcpSeats []int
	pidgin   [4]bool
	teamNS   string
	teamEW   string
	api      *API
	logf     *os.File
	logmu    sync.Mutex
}

func (t *Table) log(format string, args ...any) {
	t.logmu.Lock()
	defer t.logmu.Unlock()
	fmt.Fprintf(t.logf, "%s %s\n", time.Now().Format("15:04:05"), fmt.Sprintf(format, args...))
}

func (t *Table) fail(msg string) {
	t.mu.Lock()
	if !t.ended && t.err == "" {
		t.err = msg
	}
	t.cv.Broadcast()
	t.mu.Unlock()
}

// waitFor: caller holds t.mu. Returns false if the table failed or ended first.
func (t *Table) waitFor(pred func() bool) bool {
	for !pred() {
		if t.err != "" {
			return false
		}
		t.cv.Wait()
	}
	return t.err == ""
}

func (s *Seat) send(msg string) {
	s.wmu.Lock()
	_, err := s.conn.Write([]byte(msg + "\r\n"))
	s.wmu.Unlock()
	s.t.log(">%c %s", SEATS[s.seat], msg)
	if err != nil {
		s.t.fail(fmt.Sprintf("%s: write: %v", NAMES[s.seat], err))
	}
}

func (s *Seat) upToDate() bool {
	b := s.t.board
	return s.ncalls == len(b.calls) && s.ncards == len(b.played)
}

func (s *Seat) flushPrompt() {
	t := s.t
	t.mu.Lock()
	msg := ""
	if s.pending != "" && s.upToDate() {
		msg, s.pending = s.pending, ""
	}
	t.cv.Broadcast() // this client may now be up to date: wake playBoard
	t.mu.Unlock()
	if msg != "" {
		s.send(msg)
	}
}

func (s *Seat) run(first string) {
	line := first
	for {
		line = strings.TrimSpace(line)
		if line != "" {
			s.t.log("<%c %s", SEATS[s.seat], line)
			if err := s.handle(line); err != nil {
				s.t.fail(fmt.Sprintf("%s: %v", NAMES[s.seat], err))
				return
			}
		}
		var err error
		line, err = s.rd.ReadString('\n')
		if err != nil && line == "" {
			s.t.fail(fmt.Sprintf("%s disconnected (%v)", NAMES[s.seat], err))
			return
		}
	}
}

var (
	reBidReady  = regexp.MustCompile(`ready for\s+\w+'s bid`)
	reCardReady = regexp.MustCompile(`ready for\s+\w+'s card to trick`)
	reCall      = regexp.MustCompile(`^\w+ (bids|passes|doubles|redoubles)`)
	rePlays     = regexp.MustCompile(`^\w+ plays `)
	reQuoted    = regexp.MustCompile(`"([^"]*)"`)
	errEnded    = errors.New("table stopped")
)

func bcHand(h string) string { // "AK2.54..987" -> "S A K 2. H 5 4. D -. C 9 8 7."
	parts := strings.Split(h, ".")
	out := make([]string, 4)
	for i, p := range parts {
		r := "-"
		if p != "" {
			r = strings.Join(strings.Split(p, ""), " ")
		}
		out[i] = fmt.Sprintf("%c %s.", SUITS[i], r)
	}
	return strings.Join(out, " ")
}

func bcCall(seat, c int) string {
	name := NAMES[seat]
	switch c {
	case PASS:
		return name + " passes"
	case DBL:
		return name + " doubles"
	case RDBL:
		return name + " redoubles"
	}
	return name + " bids " + strings.Replace(callToken(c, "plain"), "N", "NT", 1)
}

func seatByName(w string) int {
	for i, n := range NAMES {
		if strings.EqualFold(n, w) {
			return i
		}
	}
	return -1
}

func (s *Seat) handle(line string) error {
	t, me := s.t, NAMES[s.seat]
	low := strings.ToLower(strings.Join(strings.Fields(line), " "))
	switch {
	case strings.HasPrefix(low, "connecting"):
		if m := reQuoted.FindStringSubmatch(line); m != nil {
			s.name = m[1]
		}
		s.send(fmt.Sprintf(`%s ("%s") seated`, me, s.name))
	case strings.Contains(low, "ready for teams"):
		s.send(fmt.Sprintf(`Teams : N/S : "%s" E/W : "%s"`, t.teamNS, t.teamEW))
	case strings.Contains(low, "ready to start"):
		t.mu.Lock()
		s.waitingStart = true
		t.cv.Broadcast()
		ok := t.waitFor(func() bool { return t.ended || (t.board != nil && t.board.deal.Num != s.boardSeen) })
		s.waitingStart = false
		if !ok {
			t.mu.Unlock()
			return errEnded
		}
		if t.ended {
			t.mu.Unlock()
			s.send("End of session")
			return errEnded
		}
		s.boardSeen = t.board.deal.Num
		s.ncalls, s.ncards, s.pending = 0, 0, ""
		t.mu.Unlock()
		s.send("Start of board")
	case strings.Contains(low, "ready for deal"):
		t.mu.Lock()
		d := t.board.deal
		t.mu.Unlock()
		s.send(fmt.Sprintf("Board number %d. Dealer %s. %s vulnerable.", d.Num, NAMES[d.Dealer], VUL_BC[d.Vul]))
	case strings.Contains(low, "ready for cards"):
		t.mu.Lock()
		h := t.board.deal.Hands[s.seat]
		t.mu.Unlock()
		s.send(fmt.Sprintf("%s's cards : %s", me, bcHand(h)))
	case strings.Contains(low, "ready for dummy") && !strings.Contains(low, "card"):
		t.mu.Lock()
		if !t.waitFor(func() bool { return len(t.board.played) > 0 }) {
			t.mu.Unlock()
			return errEnded
		}
		h := t.board.deal.Hands[t.board.dummy()]
		t.mu.Unlock()
		s.send("Dummy's cards : " + bcHand(h))
	case reBidReady.MatchString(low):
		idx := s.ncalls
		t.mu.Lock()
		if !t.waitFor(func() bool { return len(t.board.calls) > idx }) {
			t.mu.Unlock()
			return errEnded
		}
		b := t.board
		msg := bcCall((b.deal.Dealer+idx)%4, b.calls[idx])
		s.ncalls++
		t.mu.Unlock()
		s.send(msg)
		s.flushPrompt()
	case reCardReady.MatchString(low):
		idx := s.ncards
		t.mu.Lock()
		if !t.waitFor(func() bool { return len(t.board.played) > idx }) {
			t.mu.Unlock()
			return errEnded
		}
		b := t.board
		owner := seatAfter(b.played[:idx], b.con)
		c := b.played[idx]
		s.ncards++
		t.mu.Unlock()
		s.send(fmt.Sprintf("%s plays %c%c", NAMES[owner], RANKS[c%13], SUITS[c/13]))
		s.flushPrompt()
	case reCall.MatchString(low):
		words := strings.Fields(strings.ReplaceAll(line, ".", " "))
		verb := strings.ToLower(words[1])
		tok := map[string]string{"passes": "P", "doubles": "X", "redoubles": "XX"}[verb]
		if tok == "" {
			if len(words) < 3 {
				return fmt.Errorf("bad call %q", line)
			}
			tok = words[2]
		}
		c, err := parseCall(tok)
		if err != nil {
			return err
		}
		t.mu.Lock()
		b := t.board
		who := seatByName(words[0])
		if who != s.seat || b == nil || auctionOver(b.calls) || who != b.nextBidder() {
			t.mu.Unlock()
			return fmt.Errorf("call out of turn: %q", line)
		}
		if !legalCall(b.calls, c) {
			t.mu.Unlock()
			return fmt.Errorf("illegal call: %q", line)
		}
		b.calls = append(b.calls, c)
		s.ncalls++
		t.afterCall()
		t.cv.Broadcast()
		t.mu.Unlock()
		s.flushPrompt()
	case rePlays.MatchString(low):
		words := strings.Fields(strings.ReplaceAll(line, ".", " "))
		if len(words) < 3 {
			return fmt.Errorf("bad card %q", line)
		}
		who := seatByName(words[0])
		raw := strings.ToUpper(strings.ReplaceAll(words[2], "10", "T")) // "8S" (rank, suit)
		if len(raw) != 2 {
			return fmt.Errorf("bad card %q", line)
		}
		c, err := parseCard(raw[1:] + raw[:1])
		if err != nil {
			return err
		}
		t.mu.Lock()
		b := t.board
		if b == nil || b.con == nil || b.done {
			t.mu.Unlock()
			return fmt.Errorf("card when no play is on: %q", line)
		}
		turn := b.nextPlayer()
		asked := turn
		if turn == b.dummy() {
			asked = b.con.Declarer
		}
		if who != turn || asked != s.seat {
			t.mu.Unlock()
			return fmt.Errorf("card out of turn: %q (expected %s)", line, NAMES[turn])
		}
		s.ncards++
		if err := t.recordCard(b, c); err != nil {
			t.mu.Unlock()
			return err
		}
		t.cv.Broadcast()
		t.mu.Unlock()
		s.flushPrompt()
	default:
		t.log("?? unhandled from %s: %s", me, line)
	}
	return nil
}

// afterCall: caller holds t.mu.
func (t *Table) afterCall() {
	b := t.board
	if auctionOver(b.calls) {
		b.con = contractFrom(b.calls, b.deal.Dealer)
		if b.con == nil {
			b.done = true
		} else {
			t.promptLead(b)
		}
	}
}

// recordCard: caller holds t.mu.
func (t *Table) recordCard(b *Board, c int) error {
	turn := b.nextPlayer()
	hand, _ := parseHand(b.deal.Hands[turn])
	used := map[int]bool{}
	for _, x := range b.played {
		used[x] = true
	}
	held := false
	var left []int
	for _, x := range hand {
		if !used[x] {
			left = append(left, x)
			if x == c {
				held = true
			}
		}
	}
	if !held {
		return fmt.Errorf("%s does not hold %s", NAMES[turn], cardName(c))
	}
	if pos := len(b.played) % 4; pos > 0 {
		led := b.played[len(b.played)-pos] / 13
		if c/13 != led {
			for _, x := range left {
				if x/13 == led {
					return fmt.Errorf("revoke: %s played %s", NAMES[turn], cardName(c))
				}
			}
		}
	}
	b.played = append(b.played, c)
	if len(b.played) == 52 {
		b.done = true
	} else if len(b.played)%4 == 0 {
		t.promptLead(b)
	}
	return nil
}

// promptLead: Blue Chip tells the player to lead (declarer when dummy leads) before every trick.
func (t *Table) promptLead(b *Board) {
	leader := b.nextPlayer()
	asked := leader
	if leader == b.dummy() {
		asked = b.con.Declarer
	}
	if c, ok := t.tcp[asked]; ok {
		if leader == b.dummy() {
			c.pending = "Dummy to lead"
		} else {
			c.pending = NAMES[leader] + " to lead"
		}
		t.cv.Broadcast()
	}
}

// apiQuery: caller holds t.mu. Returns the request Pidgin must answer now, or "" if none.
func (t *Table) apiQuery(b *Board) (path string, q url.Values) {
	q = url.Values{}
	var ctx strings.Builder
	for _, c := range b.calls {
		ctx.WriteString(callToken(c, "brill"))
	}
	q.Set("dealer", string(SEATS[b.deal.Dealer]))
	q.Set("vul", b.deal.Vul)
	q.Set("ctx", ctx.String())
	q.Set("board", strconv.Itoa(b.deal.Num))
	if !auctionOver(b.calls) {
		s := b.nextBidder()
		if !t.pidgin[s] {
			return "", nil
		}
		q.Set("seat", string(SEATS[s]))
		q.Set("hand", b.deal.Hands[s])
		return "bid", q
	}
	if b.done {
		return "", nil
	}
	s := b.nextPlayer()
	asked := s
	if s == b.dummy() {
		asked = b.con.Declarer
	}
	if !t.pidgin[asked] {
		return "", nil
	}
	q.Set("seat", string(SEATS[asked]))
	q.Set("hand", b.deal.Hands[asked])
	if len(b.played) == 0 {
		return "lead", q
	}
	var pl strings.Builder
	for _, c := range b.played {
		pl.WriteString(cardName(c))
	}
	q.Set("dummy", b.deal.Hands[b.dummy()])
	q.Set("played", pl.String())
	return "play", q
}

func (t *Table) idle(c *Seat) bool {
	return c.waitingStart || (t.board != nil && t.board.done && c.upToDate())
}

func (t *Table) allIdle() bool {
	for _, c := range t.tcp {
		if !t.idle(c) {
			return false
		}
	}
	return true
}

func (t *Table) playBoard(d Deal) (*Board, error) {
	t.mu.Lock()
	start := time.Now()
	for !t.allIdle() && t.err == "" {
		t.cv.Wait()
		if time.Since(start) > 30*time.Second {
			start = time.Now()
			var parts []string
			for _, c := range t.tcp {
				parts = append(parts, fmt.Sprintf("%c calls=%d cards=%d waiting=%v pending=%q",
					SEATS[c.seat], c.ncalls, c.ncards, c.waitingStart, c.pending))
			}
			t.log("STALL before board %d: %s", d.Num, strings.Join(parts, "; "))
		}
	}
	if t.err != "" {
		defer t.mu.Unlock()
		return nil, errors.New(t.err)
	}
	b := &Board{deal: d}
	t.board = b
	// Some clients (WBridge5) do not ask for the next board: push "Start of board" to them.
	for _, c := range t.tcp {
		if !c.waitingStart {
			c.boardSeen, c.ncalls, c.ncards, c.pending = d.Num, 0, 0, ""
			c.send("Start of board")
		}
	}
	t.cv.Broadcast()
	for {
		var path string
		var q url.Values
		if !t.waitFor(func() bool {
			if b.done {
				return true
			}
			path, q = t.apiQuery(b)
			return path != ""
		}) {
			defer t.mu.Unlock()
			return nil, errors.New(t.err)
		}
		if b.done {
			break
		}
		t.mu.Unlock()
		key := "card"
		if path == "bid" {
			key = "bid"
		}
		ans, err := t.api.ask(path, q, key)
		t.mu.Lock()
		if err == nil {
			if path == "bid" {
				var c int
				if c, err = parseCall(ans); err == nil {
					if !legalCall(b.calls, c) {
						err = fmt.Errorf("Pidgin made an illegal call %q", ans)
					} else {
						b.calls = append(b.calls, c)
						t.afterCall()
					}
				}
			} else {
				var c int
				if c, err = parseCard(ans); err == nil {
					err = t.recordCard(b, c)
				}
			}
		}
		if err != nil {
			if t.err == "" {
				t.err = err.Error()
			}
			t.cv.Broadcast()
			t.mu.Unlock()
			return nil, err
		}
		t.cv.Broadcast()
	}
	t.mu.Unlock()
	return b, nil
}

// ------------------------------------------------------------------ results

type Row struct {
	Board       int      `json:"board"`
	Dealer      string   `json:"dealer"`
	Vul         string   `json:"vul"`
	Auction     string   `json:"auction"`
	TcpSeats    string   `json:"tcp_seats"`
	PidginSeats string   `json:"pidgin_seats"`
	Bot         string   `json:"bot"`
	PassedOut   bool     `json:"passed_out,omitempty"`
	Contract    string   `json:"contract,omitempty"`
	Tricks      *int     `json:"tricks,omitempty"`
	NsScore     int      `json:"ns_score"`
	Play        []string `json:"play,omitempty"`
	Secs        float64  `json:"secs"`
}

func scoreBoard(b *Board, cfg *Config) Row {
	var auc []string
	for _, c := range b.calls {
		auc = append(auc, callToken(c, "plain"))
	}
	r := Row{Board: b.deal.Num, Dealer: string(SEATS[b.deal.Dealer]), Vul: b.deal.Vul,
		Auction: strings.Join(auc, " "), TcpSeats: cfg.tcpSeats, PidginSeats: cfg.pidginSeats, Bot: cfg.model}
	if b.con == nil {
		r.PassedOut = true
		return r
	}
	k := b.con
	tricks, leader := 0, (k.Declarer+1)%4
	for i := 0; i < 52; i += 4 {
		w := trickWinner(b.played[i:i+4], leader, k.Trump)
		if w%2 == k.Declarer%2 {
			tricks++
		}
		leader = w
	}
	vul := b.deal.Vul == "All" || b.deal.Vul == map[bool]string{true: "NS", false: "EW"}[k.Declarer%2 == 0]
	s := contractScore(k.Level, k.Strain, tricks, k.Doubled, vul)
	if k.Declarer%2 == 1 {
		s = -s
	}
	r.Contract, r.Tricks, r.NsScore = k.String(), &tricks, s
	for _, c := range b.played {
		r.Play = append(r.Play, cardName(c))
	}
	return r
}

func pbnRecord(b *Board, r Row, cfg *Config) string {
	var w strings.Builder
	tag := func(k, v string) { fmt.Fprintf(&w, "[%s \"%s\"]\n", k, v) }
	tag("Event", "Pidgin vs Blue Chip clients")
	tag("Date", time.Now().Format("2006.01.02"))
	tag("Board", strconv.Itoa(b.deal.Num))
	names := [4]string{}
	for s := 0; s < 4; s++ {
		if cfg.pidgin[s] {
			names[s] = cfg.model
		} else {
			names[s] = "Blue Chip client"
		}
	}
	tag("West", names[3])
	tag("North", names[0])
	tag("East", names[1])
	tag("South", names[2])
	tag("Dealer", string(SEATS[b.deal.Dealer]))
	tag("Vulnerable", b.deal.Vul)
	h := b.deal.Hands
	tag("Deal", "N:"+strings.Join(h[:], " "))
	tag("Scoring", "IMP")
	if b.con == nil {
		tag("Declarer", "")
		tag("Contract", "Pass")
		tag("Result", "")
	} else {
		k := b.con
		tag("Declarer", string(SEATS[k.Declarer]))
		con := fmt.Sprintf("%d%s%s", k.Level, strings.Replace(string(STRAINS[k.Strain]), "N", "NT", 1), strings.Repeat("X", k.Doubled))
		tag("Contract", con)
		tag("Result", strconv.Itoa(*r.Tricks))
	}
	tag("Score", fmt.Sprintf("NS %d", r.NsScore))
	tag("Auction", string(SEATS[b.deal.Dealer]))
	for i, c := range b.calls {
		w.WriteString(callToken(c, "pbn"))
		if i%4 == 3 || i == len(b.calls)-1 {
			w.WriteString("\n")
		} else {
			w.WriteString(" ")
		}
	}
	if b.con != nil {
		first := (b.con.Declarer + 1) % 4
		tag("Play", string(SEATS[first]))
		leader := first
		for i := 0; i < 52; i += 4 {
			var cols [4]string
			for j := 0; j < 4; j++ {
				cols[(leader+j-first+4)%4] = cardName(b.played[i+j])
			}
			w.WriteString(strings.Join(cols[:], " ") + "\n")
			leader = trickWinner(b.played[i:i+4], leader, b.con.Trump)
		}
		w.WriteString("*\n")
	}
	w.WriteString("\n")
	return w.String()
}

// ------------------------------------------------------------------ pair two tables

func pairTables(a, b string) error {
	load := func(p string) (map[int]Row, error) {
		f, err := os.Open(p)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		m := map[int]Row{}
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<20)
		for sc.Scan() {
			var r Row
			if json.Unmarshal(sc.Bytes(), &r) == nil && r.Board > 0 {
				if r.PidginSeats == "" { // rows from the Python table manager
					r.PidginSeats = map[string]string{"EW": "NS", "NS": "EW"}[r.TcpSeats]
				}
				m[r.Board] = r
			}
		}
		return m, sc.Err()
	}
	ra, err := load(a)
	if err != nil {
		return err
	}
	rb, err := load(b)
	if err != nil {
		return err
	}
	var xs []float64
	w, l, tie, same := 0, 0, 0, 0
	for n, x := range ra {
		y, ok := rb[n]
		if !ok || x.PidginSeats == y.PidginSeats {
			continue
		}
		d := imps(x.NsScore - y.NsScore)
		if x.PidginSeats == "EW" {
			d = -d
		}
		xs = append(xs, float64(d))
		switch {
		case d > 0:
			w++
		case d < 0:
			l++
		default:
			tie++
		}
		if x.Contract == y.Contract {
			same++
		}
	}
	if len(xs) == 0 {
		return fmt.Errorf("no board is in both files with Pidgin on different sides")
	}
	mean, sd := 0.0, 0.0
	for _, v := range xs {
		mean += v
	}
	mean /= float64(len(xs))
	for _, v := range xs {
		sd += (v - mean) * (v - mean)
	}
	ci := 0.0
	if len(xs) > 1 {
		ci = 1.96 * math.Sqrt(sd/float64(len(xs)-1)) / math.Sqrt(float64(len(xs)))
	}
	fmt.Printf("%d boards: Pidgin %+.2f +/- %.2f IMPs/board (95%%), total %+.0f IMPs, won/lost/tied %d/%d/%d, same contract %d\n",
		len(xs), mean, ci, mean*float64(len(xs)), w, l, tie, same)
	return nil
}

// ------------------------------------------------------------------ main

type Config struct {
	port                  int
	host, model, api, out string
	pidginSeats, tcpSeats string
	pidgin                [4]bool
}

func main() {
	cfg := &Config{}
	flag.IntVar(&cfg.port, "port", 2000, "TCP port the Blue Chip clients connect to")
	flag.StringVar(&cfg.host, "host", "127.0.0.1", "address to listen on (0.0.0.0 for other computers)")
	flag.StringVar(&cfg.pidginSeats, "pidgin-seats", "NS", "seats Pidgin plays: NS or EW; the other two are Blue Chip clients")
	flag.StringVar(&cfg.model, "model", "PidginV4", "Pidgin model (team) on the server")
	flag.StringVar(&cfg.api, "api", "https://bridge.localgeek.jp/apis/brill", "Brill API base URL")
	pbn := flag.String("pbn", "", "PBN file with the deals (default: the built-in 200 bench deals)")
	nrand := flag.Int("random", 0, "play N random deals instead (with --seed)")
	seed := flag.Uint64("seed", 1, "seed for --random")
	first := flag.Int("first", 1, "start at the Nth deal of the file (1 = the first)")
	nboards := flag.Int("boards", 0, "number of deals to play (0 = all to the end)")
	flag.StringVar(&cfg.out, "out", "", "results file (JSON lines); also writes <out>.pbn and <out>.protocol.log (default: table_<seats>.jsonl)")
	pair := flag.String("pair", "", "A.jsonl,B.jsonl: score a finished duplicate match (Pidgin NS at one table, EW at the other) and exit")
	timeout := flag.Int("timeout", 180, "seconds to wait for one API answer")
	flag.Parse()

	if *pair != "" {
		f := strings.Split(*pair, ",")
		if len(f) != 2 {
			die("--pair wants two files: A.jsonl,B.jsonl")
		}
		if err := pairTables(f[0], f[1]); err != nil {
			die(err.Error())
		}
		return
	}

	cfg.pidginSeats = strings.ToUpper(cfg.pidginSeats)
	switch cfg.pidginSeats {
	case "NS":
		cfg.tcpSeats = "EW"
	case "EW":
		cfg.tcpSeats = "NS"
	default:
		die("--pidgin-seats must be NS or EW")
	}
	for _, ch := range cfg.pidginSeats {
		cfg.pidgin[strings.IndexRune(SEATS, ch)] = true
	}
	if cfg.out == "" {
		cfg.out = "table_pidgin_" + cfg.pidginSeats + ".jsonl"
	}

	var deals []Deal
	var err error
	switch {
	case *nrand > 0:
		deals = randomDeals(*nrand, *seed)
	case *pbn != "":
		data, err := os.ReadFile(*pbn)
		if err != nil {
			die(err.Error())
		}
		deals, err = parsePBN(string(data))
		if err != nil {
			die(err.Error())
		}
	default:
		deals, err = parsePBN(benchPBN)
		if err != nil {
			die(err.Error())
		}
	}
	if *first < 1 || *first > len(deals) {
		die(fmt.Sprintf("--first must be 1..%d", len(deals)))
	}
	deals = deals[*first-1:]
	if *nboards > 0 && *nboards < len(deals) {
		deals = deals[:*nboards]
	}

	done := map[int]bool{}
	if data, err := os.ReadFile(cfg.out); err == nil {
		for _, line := range strings.Split(string(data), "\n") {
			var r Row
			if json.Unmarshal([]byte(line), &r) == nil && r.Board > 0 {
				done[r.Board] = true
			}
		}
	}
	todo := deals[:0:0]
	for _, d := range deals {
		if !done[d.Num] {
			todo = append(todo, d)
		}
	}
	if len(todo) < len(deals) {
		fmt.Printf("%s already has %d of these boards; playing the other %d\n", cfg.out, len(deals)-len(todo), len(todo))
	}
	if len(todo) == 0 {
		fmt.Println("nothing to play")
		return
	}

	logf, err := os.OpenFile(cfg.out+".protocol.log", os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		die(err.Error())
	}
	t := &Table{tcp: map[int]*Seat{}, pidgin: cfg.pidgin, logf: logf,
		api: &API{base: cfg.api, model: cfg.model, client: &http.Client{Timeout: time.Duration(*timeout) * time.Second}}}
	t.cv = sync.NewCond(&t.mu)
	t.teamNS, t.teamEW = cfg.model, "BBA"
	if cfg.pidginSeats == "EW" {
		t.teamNS, t.teamEW = "BBA", cfg.model
	}
	for _, ch := range cfg.tcpSeats {
		t.tcpSeats = append(t.tcpSeats, strings.IndexRune(SEATS, ch))
	}
	go func() { // wake waiters now and then so stalls get logged
		for range time.Tick(10 * time.Second) {
			t.mu.Lock()
			t.cv.Broadcast()
			t.mu.Unlock()
		}
	}()

	// Check the API before anyone sits down.
	if _, err := t.api.ask("bid", url.Values{"dealer": {"N"}, "vul": {"None"}, "ctx": {""}, "seat": {"N"},
		"hand": {"AKQ2.KJ3.Q42.A72"}}, "bid"); err != nil {
		die("cannot reach the Pidgin API: " + err.Error())
	}

	accept(t, cfg)

	f, err := os.OpenFile(cfg.out, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		die(err.Error())
	}
	pf, err := os.OpenFile(strings.TrimSuffix(cfg.out, ".jsonl")+".pbn", os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		die(err.Error())
	}
	for _, d := range todo {
		t0 := time.Now()
		b, err := t.playBoard(d)
		if err != nil {
			die(fmt.Sprintf("board %d: %v\nThe finished boards are saved in %s. Run the same command again to continue.", d.Num, err, cfg.out))
		}
		r := scoreBoard(b, cfg)
		r.Secs = math.Round(time.Since(t0).Seconds()*10) / 10
		js, _ := json.Marshal(r)
		f.Write(append(js, '\n'))
		pf.WriteString(pbnRecord(b, r, cfg))
		con, tr := "passed out", ""
		if r.Contract != "" {
			con, tr = r.Contract, strconv.Itoa(*r.Tricks)
		}
		fmt.Printf("board %d: %s %s  NS %+d  %s  %.1fs\n", r.Board, con, tr, r.NsScore, r.Auction, r.Secs)
	}
	f.Close()
	pf.Close()

	t.mu.Lock()
	deadline := time.Now().Add(60 * time.Second)
	for !t.allIdle() && t.err == "" && time.Now().Before(deadline) {
		t.cv.Wait()
	}
	t.ended = true
	for _, c := range t.tcp {
		if !c.waitingStart {
			c.send("End of session")
		}
	}
	t.cv.Broadcast()
	t.mu.Unlock()
	time.Sleep(time.Second)
	fmt.Println("DONE. Results:", cfg.out, "and", strings.TrimSuffix(cfg.out, ".jsonl")+".pbn")
	pause()
}

// accept seats the Blue Chip clients by the seat each one asks for ("Connecting ... as East");
// a client that asks for any seat gets the first free one.
func accept(t *Table, cfg *Config) {
	ln, err := net.Listen("tcp", fmt.Sprintf("%s:%d", cfg.host, cfg.port))
	if err != nil {
		die(fmt.Sprintf("cannot listen on port %d: %v", cfg.port, err))
	}
	want := []string{}
	for _, s := range t.tcpSeats {
		want = append(want, NAMES[s])
	}
	fmt.Printf("Pidgin (%s) plays %s. Waiting on port %d for %s ...\n", cfg.model, cfg.pidginSeats, cfg.port, strings.Join(want, " and "))
	for len(t.tcp) < len(t.tcpSeats) {
		conn, err := ln.Accept()
		if err != nil {
			die(err.Error())
		}
		if tc, ok := conn.(*net.TCPConn); ok {
			tc.SetNoDelay(true)
		}
		rd := bufio.NewReader(conn)
		conn.SetReadDeadline(time.Now().Add(30 * time.Second))
		first, err := rd.ReadString('\n')
		conn.SetReadDeadline(time.Time{})
		if err != nil {
			fmt.Println("a client connected but sent nothing; closed it")
			conn.Close()
			continue
		}
		seat := -1
		fl := strings.Fields(first)
		for i, w := range fl {
			if strings.EqualFold(w, "as") && i+1 < len(fl) {
				seat = seatByName(fl[i+1])
			}
		}
		free := func(s int) bool {
			_, taken := t.tcp[s]
			return !taken && !cfg.pidgin[s]
		}
		if seat < 0 {
			for _, s := range t.tcpSeats {
				if free(s) {
					seat = s
					break
				}
			}
		}
		if seat < 0 || !free(seat) {
			fmt.Printf("refused a client: %s(Pidgin plays %s; seats for clients: %s)\n",
				strings.TrimSpace(first)+" ", cfg.pidginSeats, strings.Join(want, ", "))
			conn.Close()
			continue
		}
		s := &Seat{t: t, seat: seat, conn: conn, rd: rd, name: "?"}
		t.mu.Lock()
		t.tcp[seat] = s
		t.mu.Unlock()
		go s.run(first)
		fmt.Printf("%s connected\n", NAMES[seat])
	}
	ln.Close()
}

// doubleClicked: started from Explorer with no arguments; keep the window open at the end.
var doubleClicked = runtime.GOOS == "windows" && len(os.Args) == 1

func pause() {
	if doubleClicked {
		fmt.Print("Press Enter to close this window.")
		bufio.NewReader(os.Stdin).ReadString('\n')
	}
}

func die(msg string) {
	fmt.Fprintln(os.Stderr, "ERROR:", msg)
	pause()
	os.Exit(1)
}
