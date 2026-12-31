package benchmark

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"
)

func graphReq(msgs ...RouterReplayMessage) RouterReplayRequest {
	return RouterReplayRequest{
		SystemBlocks: []RouterReplaySystemBlock{{Type: "text", Hash: "billing", Bytes: 90}, {Type: "text", Hash: "sys", Bytes: 5000}},
		Tools:        &RouterReplayToolsSpec{Count: 3, Bytes: 6000, Hash: "tools"},
		Messages:     msgs, OutputTokens: 200,
	}
}

var graphSz = replaySizing{Scale: 0.6}

// flat renders a prompt's messages with their roles, for prefix comparisons.
func flat(p *graphPrompt) string {
	var b strings.Builder
	for _, m := range append(append([]graphText(nil), p.system...), p.msgs...) {
		b.WriteString("<" + m.role + ">" + m.text)
	}
	return b.String()
}

// Each request must be the previous prompt, plus the answer recorded for it,
// plus new input: anything else and the server's state at the end of a turn
// is never the start of the next.
func TestGraphRequestContinuesPreviousOutput(t *testing.T) {
	g := newGraphSession()
	msgs := []RouterReplayMessage{userText("u0", 20000)}
	prev := ""
	for turn := 1; turn <= 5; turn++ {
		p := g.prompt(graphReq(msgs...), "s", graphSz, 200)
		got := flat(p)
		if !strings.HasPrefix(got, prev) {
			t.Fatalf("turn %d does not extend the previous prompt and its output", turn)
		}
		// Whatever was recorded is what the next request continues.
		out := p.answerText[:150+turn]
		if turn == 3 {
			out = "something else entirely"
		}
		g.record(p.key, graphTurn{query: p.query, content: out})
		prev = got + "<assistant>" + out
		msgs = append(msgs, assistantText(fmt.Sprintf("a%d", turn), 700), userText(fmt.Sprintf("u%d", turn), 90*turn))
	}
}

// The history holds the correct answer: the server's own text where the reply is
// that, the rest added where the budget cut it, and in place of a wrong reply.
func TestGraphRepliesAreCorrectedInHistory(t *testing.T) {
	p := newGraphSession().prompt(graphReq(userText("u0", 9000)), "s", graphSz, 400)
	right := p.answerText
	short := right[:len(right)-20]
	for name, c := range map[string]struct {
		content, reasoning string
		cut, forced        bool
		wrong              bool
		want               string // "" = content
	}{
		"right":                     {content: right},
		"right, spaces around":      {content: "\n" + right + "\n"},
		"right, after reasoning":    {content: right, reasoning: "hmm"},
		"right, in reasoning":       {reasoning: right},
		"forced past the end":       {content: right + "\nmore", cut: true, forced: true},
		"cut off":                   {content: short, cut: true, want: right},
		"cut off, after reasoning":  {content: short, reasoning: "hmm", cut: true, want: right},
		"stopped early":             {content: short, wrong: true},
		"text added":                {content: right + "\nmore", wrong: true},
		"wrong and cut off":         {content: "x" + short, cut: true, wrong: true},
		"another separator":         {content: strings.Replace(right, " > ", " = ", 1), wrong: true},
		"something else, reasoning": {content: "no", reasoning: "hmm", wrong: true},
	} {
		got, wrong := p.answered(&RequestMetrics{ContentOnly: c.content, ReasoningOnly: c.reasoning}, c.cut, c.forced)
		want := graphTurn{query: p.query, content: c.content, reasoning: c.reasoning, overrun: p.overrun}
		if c.want != "" {
			want.content = c.want
		}
		if c.wrong {
			want.content, want.reasoning = right, ""
		}
		if got != want || wrong != c.wrong {
			t.Errorf("%s: wrong=%v, history %+v", name, wrong, got)
		}
	}
}

// A side question and the user's real next turn both continue the same
// answer, whatever order they are sent in.
func TestGraphForksShareTheLiveAnswer(t *testing.T) {
	g := newGraphSession()
	base := []RouterReplayMessage{userText("u0", 9000)}
	p := g.prompt(graphReq(base...), "s", graphSz, 200)
	g.record(p.key, graphTurn{query: p.query, content: "LIVE"})
	want := flat(p) + "<assistant>LIVE<user>"
	for _, next := range []string{"side", "real"} {
		q := g.prompt(graphReq(append(slices.Clone(base), assistantText("a0", 300), userText(next, 400))...), "s", graphSz, 50)
		if !strings.HasPrefix(flat(q), want) {
			t.Errorf("fork %q does not continue the live answer", next)
		}
		g.record(q.key, graphTurn{query: q.query, content: "x"})
	}
}

// Two sessions share content exactly as far as their captures do, and a
// different stamp shares nothing.
func TestGraphSharingFollowsTheCapture(t *testing.T) {
	a := newGraphSession().prompt(graphReq(userText("same", 3000), userText("mine", 3000)), "s", graphSz, 200)
	b := newGraphSession().prompt(graphReq(userText("same", 3000), userText("yours", 3000)), "s", graphSz, 200)
	if !slices.Equal(a.tools, b.tools) || a.msgs[2].text != b.msgs[2].text {
		t.Error("a shared captured prefix must be sent as identical content")
	}
	if a.msgs[3].text == b.msgs[3].text {
		t.Error("different captured blocks were sent as the same content")
	}
	c := newGraphSession().prompt(graphReq(userText("same", 3000), userText("mine", 3000)), "s", graphSz, 200)
	if flat(a) != flat(c) {
		t.Error("the same request under the same stamp is not reproducible")
	}
	other := newGraphSession().prompt(graphReq(userText("same", 3000), userText("mine", 3000)), "s2", graphSz, 200)
	for _, id := range other.ids() {
		if slices.Contains(a.ids(), id) {
			t.Fatalf("id %s appears under two stamps", id)
		}
	}
}

// A turn nothing was generated for still reads as an answered query.
func TestGraphHistoryWithoutLiveOutputIsAnswered(t *testing.T) {
	p := newGraphSession().prompt(graphReq(userText("u0", 9000), assistantText("a0", 900), userText("u1", 900)), "s", graphSz, 200)
	if len(p.msgs) != 5 || p.msgs[3].role != "assistant" || !strings.Contains(p.msgs[3].text, " = ") ||
		!strings.HasSuffix(p.msgs[3].text, p.ids()[0]) { // whole: it ends at the root
		t.Fatalf("history = %+v", p.msgs)
	}
	if !strings.Contains(p.msgs[2].text, "\n\npaths: ") {
		t.Error("the stand-in answer has no query before it")
	}
}

func TestGraphPromptSizeFollowsTheCapture(t *testing.T) {
	msgs := []RouterReplayMessage{userText("u", 50000)}
	for i := 0; i < 100; i++ { // small turns, where the query outweighs the content
		msgs = append(msgs, assistantText(fmt.Sprint("a", i), 600), userText(fmt.Sprint("t", i), 400))
	}
	req := graphReq(msgs...)
	got := len(newGraphSession().prompt(req, "s", graphSz, 200).canonical())
	want := int(0.6 * float64(req.capturedInputBytes()))
	if r := float64(got) / float64(want); r < 0.95 || r > 1.05 {
		t.Errorf("prompt is %d bytes, %.2fx the scaled capture (%d)", got, r, want)
	}
}

// The answer must follow from the prompt as sent, and fill the budget.
func TestGraphAnswerMatchesThePrompt(t *testing.T) {
	const maxTokens = 3000
	p := newGraphSession().prompt(graphReq(userText("u0", 60000), assistantText("a0", 600), userText("u1", 5000)), "s", graphSz, maxTokens)
	parent, newest := map[string]string{}, ""
	texts := slices.Clone(p.tools)
	for _, m := range append(append([]graphText(nil), p.system...), p.msgs...) {
		if m.role != "assistant" {
			texts = append(texts, m.text)
		}
	}
	for _, text := range texts {
		for _, l := range strings.Split(text, "\n") {
			if ids := uuidRe.FindAllString(l, -1); strings.HasPrefix(l, "node: ") {
				parent[ids[0]], newest = strings.Join(ids[1:], ""), ids[0]
			}
		}
	}
	var want []string
	ids := 0
	targets := uuidRe.FindAllString(p.query, -1)
	for _, q := range targets {
		var path []string
		for id := parent[q]; id != ""; id = parent[id] {
			path = append(path, id)
		}
		ids += 1 + len(path)
		want = append(want, q+" = "+strings.Join(path, " > "))
	}
	if p.answerText != strings.Join(want, "\n") {
		t.Errorf("answer does not follow from the prompt:\n%.300s\nwant\n%.300s", p.answerText, strings.Join(want, "\n"))
	}
	if want := graphAnswerIDs(maxTokens, 0); ids != want {
		t.Errorf("answer has %d ids, want %d for %d tokens", ids, want, maxTokens)
	}
	if ids := p.ids(); !slices.Contains(ids[len(ids)-3:], targets[0]) {
		t.Errorf("first path starts at %s, not at one of the newest nodes (last %s)", targets[0], newest)
	}
}

// Answers come out at the size asked for, small ones included, and always end
// at the root.
func TestGraphAnswerSize(t *testing.T) {
	for _, maxTokens := range []int{1, 60, 90, 110, 160, 250, 400, 1000, 5000, 20000} {
		for i := range 5 {
			p := newGraphSession().prompt(graphReq(userText(fmt.Sprint("u", i), 400_000)), "s", graphSz, maxTokens)
			ids, seen := 0, map[string]bool{}
			for _, path := range p.answer {
				ids += len(path)
				if seen[path[0]] || path[len(path)-1] != p.answer[0][len(p.answer[0])-1] {
					t.Fatalf("%d tokens: path %v is a repeat or not to the root", maxTokens, path)
				}
				seen[path[0]] = true
			}
			if want := max(graphMinPath, graphAnswerIDs(maxTokens, 0)); ids != want {
				t.Errorf("%d tokens: %d ids, want %d", maxTokens, ids, want)
			}
		}
	}
	for _, c := range []struct{ tokens, ids int }{{0, 1}, {26, 2}, {100, 5}, {1000, 43}} {
		if got := graphAnswerIDs(c.tokens, 24.7); got != c.ids {
			t.Errorf("%d tokens are used up by %d ids, want %d", c.tokens, got, c.ids)
		}
	}
	if q, a := (&graphWalk{}).rootOnly().ask(100); len(a) != 1 || q == "" {
		t.Errorf("a lone root is asked as %q", q)
	}
}

func (w *graphWalk) rootOnly() *graphWalk { w.define(1); return w }

func TestGraphScore(t *testing.T) {
	x := func(i byte) string { return newNodeID(1, int(i)).String() }
	p := &graphPrompt{answer: []graphPath{{x(1), x(2), x(3), x(4)}, {x(5), x(4)}}}
	p.answerText = answerText(p.answer)
	line1, line2 := p.answer[0].String(), p.answer[1].String()
	for _, c := range []struct {
		name, resp     string
		cut            bool
		found          string // one digit per ancestor due: 1 right, 0 wrong or missing
		missing        int
		invalid, lines int
	}{
		{"whole answer", p.answerText, false, "1111", 0, 0, 2},
		{"whole answer at the limit", p.answerText, true, "1111", 0, 0, 2},
		{"cut inside the second ancestor", x(1) + " = " + x(2) + " > " + x(3)[:9], true, "1", 0, 0, 1},
		{"ended inside the second ancestor", x(1) + " = " + x(2) + " > " + x(3)[:9], false, "1000", 2, 1, 1},
		{"cut before the first ancestor", x(1) + " =", true, "", 0, 0, 1},
		{"cut inside the first id", x(1)[:7], true, "", 0, 0, 1},
		{"cut inside a line's first id", line1 + "\n" + x(5)[:7], true, "111", 0, 0, 2},
		{"ended after a line", line1, false, "1110", 1, 0, 1},
		{"cut after a line", line1, true, "111", 0, 0, 1},
		{"wrong hop spoils itself only", x(1) + " = " + x(2) + " > " + x(9) + " > " + x(4) + "\n" + line2, false, "1011", 0, 1, 2},
		{"path ends early", x(1) + " = " + x(2) + "\n" + line2, false, "1001", 2, 1, 2},
		{"front of an id lost", x(1) + " = " + x(2)[9:] + " > " + x(3), true, "01", 0, 1, 1},
		{"line for another node", x(9) + " = " + x(2) + " > " + x(3) + " > " + x(4) + "\n" + line2, false, "0001", 3, 1, 2},
		{"wrong separator", strings.Replace(p.answerText, " > ", "= ", 1), false, "1111", 0, 0, 2},
		{"an id too many", line1 + " > " + x(4) + "\n" + line2, false, "1111", 0, 1, 2},
		{"the same line twice", line1 + "\n" + line1 + "\n" + line2, false, "1111", 0, 1, 3},
		{"text before the answer", "Let me look.\n\n" + p.answerText, false, "1111", 0, 1, 3},
		{"text after the answer", p.answerText + "\nDone.", false, "1111", 0, 1, 3},
		{"text forced after the answer", p.answerText + " > and on\nand on", true, "1111", 0, 0, 2},
		{"text that used the budget up", strings.Repeat("Let me look. ", 30), true, "0000", 4, 1, 1},
		{"a refusal", "I cannot help.", false, "0000", 4, 1, 1},
	} {
		s := p.score(c.resp, c.cut)
		got := ""
		for _, ok := range s.Found {
			got += map[bool]string{true: "1", false: "0"}[ok]
		}
		if got != c.found || s.Missing != c.missing || s.Invalid != c.invalid || s.Lines != c.lines || len(s.Expected) != len(s.Found) {
			t.Errorf("%s: found=%q missing=%d invalid=%d/%d, want %q %d %d/%d", c.name, got, s.Missing, s.Invalid, s.Lines, c.found, c.missing, c.invalid, c.lines)
		}
	}
}

// Wherever the budget cuts a correct answer, nothing in it counts as wrong; the
// same text from a model that ended by itself is missing the rest.
func TestGraphScoreOfEveryCut(t *testing.T) {
	p := newGraphSession().prompt(graphReq(userText("u0", 6000)), "s", graphSz, 300)
	whole := len(p.score(p.answerText, false).Expected)
	for n := 1; n <= len(p.answerText); n++ {
		if s := p.score(p.answerText[:n], true); !s.exact() {
			t.Fatalf("cut at %d of %d: %+v", n, len(p.answerText), s)
		}
		if s := p.score(p.answerText[:n], false); len(s.Expected) != whole || n < len(p.answerText)-1 && s.exact() {
			t.Fatalf("ended at %d of %d: %d ids due of %d, exact %v", n, len(p.answerText), len(s.Expected), whole, s.exact())
		}
	}
}

// The first request already has an answered query, over nodes every session with
// the same tools and system prompt has, so they share it.
func TestGraphOpensWithExample(t *testing.T) {
	a := newGraphSession().prompt(graphReq(userText("u0", 3000)), "s", graphSz, 100)
	b := newGraphSession().prompt(graphReq(userText("other", 9000)), "s", graphSz, 500)
	if len(a.msgs) != 3 || a.msgs[1].role != "assistant" || !strings.HasPrefix(a.msgs[0].text, "paths: ") {
		t.Fatalf("messages = %+v", a.msgs)
	}
	if a.msgs[0].text != b.msgs[0].text || a.msgs[1].text != b.msgs[1].text {
		t.Error("sessions that differ in the first message only have different examples")
	}
	bare := graphReq(userText("u0", 3000))
	bare.SystemBlocks, bare.Tools = nil, nil
	if p := newGraphSession().prompt(bare, "s", graphSz, 100); len(p.msgs) != 1 {
		t.Error("an example over a tree that is only its root")
	}
}

// Sessions that share tools but not the system prompt, or the reverse, share
// that part's text, whichever of the two a template renders first.
func TestGraphToolsAndSystemAreIndependent(t *testing.T) {
	build := func(system, tools string) *graphPrompt {
		req := graphReq(userText("u0", 6000))
		req.SystemBlocks = []RouterReplaySystemBlock{{Hash: system, Bytes: 3000 + 70*len(system)}}
		req.Tools = &RouterReplayToolsSpec{Hash: tools, Count: 3, Bytes: 9000 + 70*len(tools)}
		return newGraphSession().prompt(req, "s", graphSz, 300)
	}
	a, otherSystem, otherTools := build("sys", "tools"), build("other-system", "tools"), build("sys", "other-tools")
	if !slices.Equal(a.tools, otherSystem.tools) {
		t.Error("the tools changed with the system prompt")
	}
	if a.system[1].text == otherSystem.system[1].text || a.msgs[0].text == otherSystem.msgs[0].text {
		t.Error("another system prompt gave the same system or message text")
	}
	if !slices.Equal(a.system, otherTools.system) {
		t.Error("the system prompt changed with the tools")
	}
	if slices.Equal(a.tools, otherTools.tools) || a.msgs[2].text == otherTools.msgs[2].text {
		t.Error("other tools gave the same tool or message text")
	}
}

func TestGraphByContext(t *testing.T) {
	var g graphByContext
	for _, prompt := range []int{10, 50_000, 250_000, 900_000} {
		m := RequestMetrics{ExpectedUUIDs: []string{"a", "b"}, UUIDFound: []bool{true, false}}
		m.UsageData.InputTokens.Count, m.UsageData.CachedTokens.Count = 10, prompt-10
		g.observe(&m)
	}
	g.observe(&RequestMetrics{}) // nothing was due: not in any range
	got := g.lines()
	want := []string{"up to 50k             : 2/4", "up to 300k            : 1/2", "over 300k             : 1/2"}
	if len(got) != 5+len(want) || !strings.Contains(got[5], want[0]) || !strings.Contains(got[6], want[1]) || !strings.Contains(got[7], want[2]) {
		t.Errorf("rows = %q", got)
	}
}

func TestGraphLeaks(t *testing.T) {
	g := newGraphSession()
	base := []RouterReplayMessage{userText("u0", 3000)}
	p := g.prompt(graphReq(base...), "s", graphSz, 200)
	foreign := newGraphSession().prompt(graphReq(userText("other", 3000)), "another run", graphSz, 200).ids()[5]
	invented := "123e4567-e89b-42d3-a456-426614174000"
	resp := p.answerText + "\n" + foreign + "\n" + invented + "\n" + foreign
	if got := p.graphLeaks(resp); !slices.Equal(got, []string{foreign}) {
		t.Errorf("leaks = %v, want only %s, once", got, foreign)
	}
	// Repeated from history on the next turn, it is that prompt's own.
	g.record(p.key, graphTurn{query: p.query, content: resp})
	next := g.prompt(graphReq(append(base, assistantText("a0", 300), userText("u1", 300))...), "s", graphSz, 200)
	if got := next.graphLeaks(foreign); len(got) != 0 {
		t.Errorf("an id the prompt carries was reported as leaked: %v", got)
	}
}

func TestNodeID(t *testing.T) {
	seen := map[string]bool{}
	for _, block := range []uint64{0, 1, 12345, 1<<graphBlockBits - 1} {
		for _, i := range []int{0, 1, 77, graphBlockNodes - 1} {
			u := newNodeID(block, i).String()
			id, ok := parseNodeID(u)
			if b, n := id.origin(); !ok || b != block || n != i {
				t.Errorf("(%d,%d) -> %s -> (%d,%d) ok=%v", block, i, u, b, n, ok)
			}
			if _, ok := parseNodeID(strings.ToUpper(u)); !ok || !uuidRe.MatchString(u) || seen[u] {
				t.Errorf("%s: not a usable id", u)
			}
			seen[u] = true
			for at := range u { // any one wrong digit
				digit := "0"
				if u[at] == '0' {
					digit = "1"
				}
				if _, ok := parseNodeID(u[:at] + digit + u[at+1:]); ok {
					t.Errorf("%s still passes with character %d changed", u, at)
				}
			}
		}
	}
}

// A block larger than one tag numbers still gives every node its own id.
func TestGraphLargeBlock(t *testing.T) {
	ids := newGraphSession().prompt(graphReq(userText("big", 5_000_000)), "s", graphSz, 100).ids()
	if n := len(ids); n < 2*graphBlockNodes {
		t.Fatalf("only %d nodes", n)
	}
	slices.Sort(ids)
	if len(slices.Compact(ids)) != len(ids) {
		t.Error("two nodes have one id")
	}
}

func TestGraphLeakOrigin(t *testing.T) {
	owners := newGraphOwners()
	start := func(series int, msgs ...string) (*graphSession, *graphPrompt) {
		g := newGraphSession()
		owners.add(g, uuidHolder{Series: series, FileIdx: 10 * series})
		var ms []RouterReplayMessage
		for _, m := range msgs {
			ms = append(ms, userText(m, 900))
		}
		p := g.prompt(graphReq(ms...), "s", graphSz, 100)
		owners.claim(g, p.blocks)
		return g, p
	}
	last := func(p *graphPrompt) string { ids := p.ids(); return ids[len(ids)-1] }
	mine, a := start(1, "one", "mine")
	theirs, b := start(2, "one", "theirs")
	_, c := start(3, "one")

	if got := owners.origin(last(b), mine); got.Same || got.Sessions != 1 || got.First.FileIdx != 20 || got.First.finished {
		t.Errorf("another session's id: %+v", got)
	}
	owners.finish(theirs)
	if got := owners.origin(last(b), mine); got.First.FileIdx != 20 || !strings.Contains(got.String(), "(finished)") {
		t.Errorf("a finished session's id: %s", got)
	}
	if got := owners.origin(last(a), mine); !got.Same || !strings.Contains(got.String(), "this same session") {
		t.Errorf("the session's own id: %s", got)
	}
	stranger, _ := start(4, "else")
	if got := owners.origin(last(c), stranger); got.Sessions != 3 || !strings.Contains(got.String(), "2 more") {
		t.Errorf("an id three sessions share: %s", got)
	}
	elsewhere := newGraphSession().prompt(graphReq(userText("one", 900)), "another run", graphSz, 100)
	if got := owners.origin(last(elsewhere), mine); got.Same || got.Sessions != 0 {
		t.Errorf("another run's id: %+v", got)
	}
}

// A resend is held to the answer like the run was: right as far as it goes is
// clean, wherever the budget cut it.
func TestReproScoresGraphAnswers(t *testing.T) {
	p := newGraphSession().prompt(graphReq(userText("u0", 6000)), "s", graphSz, 300)
	cut := p.answerText[:len(p.answerText)-20]
	ref := reproRef{Expected: p.score(p.answerText, false).Expected, Answer: p.answerText, MaxTokens: 300}
	if sig, _ := classifyReproResponse(cut, cut, "", 300, ref); sig.Kind != reproKindClean {
		t.Errorf("a correct answer cut short is %s, missing %v", sig.Kind, sig.Missing)
	}
	wrong := strings.Replace(cut, p.answer[0][1], p.answer[0][0], 1)
	if sig, _ := classifyReproResponse(wrong, wrong, "", 300, ref); sig.Kind != reproKindMiss {
		t.Errorf("a wrong hop is %s", sig.Kind)
	}
}

// The body encoder must give what encoding/json gives, down to the escaping of
// whatever a model may have answered.
func TestGraphBodyIsStandardJSON(t *testing.T) {
	g := newGraphSession()
	base := []RouterReplayMessage{userText("u0", 4000)}
	p := g.prompt(graphReq(base...), "s", graphSz, 100)
	g.record(p.key, graphTurn{query: p.query, content: "a > b \"q\" \\ \t\x00 <x> & \u2028 é \xff\n", reasoning: "r\n<", reasoningKey: "reasoning"})
	req := graphReq(append(base, assistantText("a0", 300), userText("u1", 300))...)
	next := g.prompt(req, "s", graphSz, 100)
	for _, api := range []string{"openai_vllm", "anthropic"} {
		got, err := buildGraphBody(next, req, api, "m", "s", 100, false, "none", "")
		if err != nil {
			t.Fatal(err)
		}
		var v map[string]interface{}
		if err := json.Unmarshal(got, &v); err != nil {
			t.Fatalf("%s: %v", api, err)
		}
		want, _ := json.Marshal(v)
		// The model's invalid byte is U+FFFD after one trip either way, which
		// Marshal writes raw where it writes the byte itself as an escape.
		if string(got) != strings.Replace(string(want), "\uFFFD", `\ufffd`, 1) {
			t.Errorf("%s: body differs from json.Marshal's", api)
		}
	}
}

// Tools stay in the prompt only if the request leaves their use open.
func TestGraphToolChoice(t *testing.T) {
	p := newGraphSession().prompt(graphReq(userText("u0", 4000)), "s", graphSz, 100)
	for api, want := range map[string]string{
		"openai_vllm":   `"auto"`,
		"openai_sglang": `"auto"`,
		"anthropic":     `{"type":"auto"}`,
	} {
		b, err := buildGraphBody(p, graphReq(userText("u0", 4000)), api, "m", "s", 100, false, "none", "")
		if err != nil {
			t.Fatal(err)
		}
		var body struct {
			Tools      []json.RawMessage `json:"tools"`
			ToolChoice json.RawMessage   `json:"tool_choice"`
		}
		if err := json.Unmarshal(b, &body); err != nil {
			t.Fatal(err)
		}
		if len(body.Tools) == 0 || string(body.ToolChoice) != want {
			t.Errorf("%s: %d tools, tool_choice %s, want %s", api, len(body.Tools), body.ToolChoice, want)
		}
	}
}

// The wire, end to end: a correct answer the server streamed is in the next
// request as it was sent, a wrong one is replaced by the correct one, and
// --verify changes scoring, never bytes.
func TestGraphOnTheWire(t *testing.T) {
	run := func(apiType string, right, verify, force bool) (bodies []string, answer string, last RequestMetrics) {
		var output string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			b, _ := io.ReadAll(r.Body)
			bodies = append(bodies, string(b))
			text, _ := json.Marshal(output)
			if apiType == "anthropic" {
				fmt.Fprintf(w, "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"hm\"}}\n\n"+
					"data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":%s}}\n\n", text)
				return
			}
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"reasoning\":\"hm\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":%s}}]}\n\n", text)
		}))
		defer srv.Close()
		p := &replayPoster{apiType: apiType, model: "m", epPrimary: srv.URL, epFallback: srv.URL, client: srv.Client(),
			runID: "run", uuidEnabled: verify, replayTokenScale: 0.6, graphs: newGraphOwners(), forceVolume: force}
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		g := newGraphSession()
		msgs := []RouterReplayMessage{userText("u0", 4000)}
		for turn := 1; turn <= 2; turn++ {
			req := graphReq(msgs...)
			req.Stream, req.graph = true, g
			due := g.prompt(req, stampFor(p, req), p.sizing(req), pickMaxTokens(req, p.outputRatio, p.minOutputTokens)).answerText
			if output = "path: not the answer\u00e9 \n"; right {
				output = due + " \n"
			}
			if turn == 1 {
				answer = due
			}
			if last = p.do(ctx, req, turn, "sess", "inst", 1, &autoState{}); last.Error != nil {
				t.Fatal(last.Error)
			}
			msgs = append(msgs, assistantText("a", 300), userText("u1", 500))
		}
		return bodies, answer, last
	}
	check := func(apiType string, right bool) {
		plain, answer, _ := run(apiType, right, false, true)
		if forced, _, _ := run(apiType, right, true, true); !slices.Equal(plain, forced) {
			t.Errorf("%s: scoring changed the request", apiType)
		}
		verified, _, m := run(apiType, right, true, false)
		for i := range plain {
			const eos = `"ignore_eos":true,`
			if strings.Contains(plain[i], eos) != (apiType != "anthropic") {
				t.Errorf("%s: ignore_eos sent=%v", apiType, strings.Contains(plain[i], eos))
			}
			if strings.Replace(plain[i], eos, "", 1) != verified[i] {
				t.Errorf("%s: --verify changed more than ignore_eos", apiType)
			}
		}
		if m.ExactMatch != right || m.ReplyCorrected == right || len(m.ExpectedUUIDs) == 0 || slices.Contains(m.UUIDFound, !right) {
			t.Errorf("%s: an answer that is right=%v scored exact=%v corrected=%v found=%v", apiType, right, m.ExactMatch, m.ReplyCorrected, m.UUIDFound)
		}
		var first, second struct {
			Messages []json.RawMessage `json:"messages"`
		}
		_ = json.Unmarshal([]byte(plain[0]), &first)
		_ = json.Unmarshal([]byte(plain[1]), &second)
		n := len(first.Messages)
		for i, b := range first.Messages {
			if string(second.Messages[i]) != string(b) {
				t.Errorf("%s: message %d changed between turns", apiType, i)
			}
		}
		message := map[string]any{"role": "assistant", "content": answer}
		if right {
			message["content"], message["reasoning"] = answer+" \n", "hm"
		}
		if apiType == "anthropic" { // which does not take the reasoning back
			delete(message, "reasoning")
			message["content"] = []any{map[string]any{"type": "text", "text": message["content"]}}
		}
		want, _ := json.Marshal(message)
		if got := string(second.Messages[n]); got != string(want) {
			t.Errorf("%s: a reply that is right=%v came back as %s, want %s", apiType, right, got, want)
		}
	}
	for _, apiType := range []string{"openai_vllm", "anthropic"} {
		check(apiType, true)
		check(apiType, false)
	}
}

func TestToolSharesCountTheSkeletons(t *testing.T) {
	spec := &RouterReplayToolsSpec{Count: 1003, Bytes: 500_000, Hash: "tools"}
	array := make([]map[string]interface{}, spec.Count)
	for i := range array {
		array[i] = toolSkeleton(spec, i)
	}
	b, _ := json.Marshal(array)
	total := len(b)
	for _, n := range toolShares(spec, replaySizing{Scale: 1}) {
		total += n
	}
	if total != spec.Bytes {
		t.Errorf("skeletons and shares come to %d bytes, want %d", total, spec.Bytes)
	}
}

// The probe for an id's tokens must end its paths at the root the run sends.
func TestGraphRootKey(t *testing.T) {
	p := newGraphSession().prompt(graphReq(userText("u0", 3000)), "stamp", graphSz, 100)
	if got := newNodeID(graphRootKey("stamp").block(0), 0).String(); got != p.ids()[0] {
		t.Errorf("root = %s, the prompt's is %s", got, p.ids()[0])
	}
}
