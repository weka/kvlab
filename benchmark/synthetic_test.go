package benchmark

import (
	"bufio"
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func testShape(t *testing.T, cfg AutoBenchmarkConfig) synthShape {
	t.Helper()
	s, err := cfg.synthShape()
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// answeredPrompts builds every prompt of a session in order, each reply being
// the correct one, as a run does.
func answeredPrompts(sess RouterReplaySession, stamp string) []*graphPrompt {
	g := newGraphSession()
	var out []*graphPrompt
	for _, req := range sess.Instances[0].Requests {
		p := g.prompt(req, stamp, replaySizing{}, req.MaxTokens)
		g.record(p.key, graphTurn{query: p.query, content: p.answerText, overrun: p.overrun})
		out = append(out, p)
	}
	return out
}

func TestSynthShape(t *testing.T) {
	for _, tc := range []struct {
		name string
		cfg  AutoBenchmarkConfig
		want synthShape
		err  string
	}{
		{"growth", AutoBenchmarkConfig{Tokens: 100_000, Step: 3000, ExhaustSessions: true},
			synthShape{start: 3000, step: 3000, max: 100_000, output: 500, share: 1}, ""},
		{"one prompt", AutoBenchmarkConfig{Tokens: 50_000},
			synthShape{start: 50_000, max: 50_000, output: 500, share: 1, repeat: true}, ""},
		{"all set", AutoBenchmarkConfig{Tokens: 90_000, Step: 5000, StepStartingTokens: 40_000, MaxOutputTokens: 2000, SharedPrefixPerSeries: 4},
			synthShape{start: 40_000, step: 5000, max: 90_000, output: 2000, share: 4, repeat: true}, ""},
		{"nothing to exhaust", AutoBenchmarkConfig{Tokens: 50_000, ExhaustSessions: true}, synthShape{}, "--exhaust-sessions requires --step"},
		{"reply outgrows the step", AutoBenchmarkConfig{Tokens: 50_000, Step: 3000, MaxOutputTokens: 32_000}, synthShape{}, "--step=3000 is too small"},
		{"tiny", AutoBenchmarkConfig{Tokens: 200}, synthShape{}, "too small"},
		{"starts past the end", AutoBenchmarkConfig{Tokens: 5000, Step: 3000, StepStartingTokens: 9000}, synthShape{}, "larger than --tokens"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tc.cfg.synthShape()
			if tc.err != "" {
				if err == nil || !strings.Contains(err.Error(), tc.err) {
					t.Fatalf("error %v, want one saying %q", err, tc.err)
				}
				return
			}
			if err != nil || got != tc.want {
				t.Fatalf("got %+v, %v; want %+v", got, err, tc.want)
			}
		})
	}
}

// A session is a conversation: every prompt continues the one before it, grows
// by --step, and stays within --tokens.
func TestSynthSessionGrows(t *testing.T) {
	shape := testShape(t, AutoBenchmarkConfig{Tokens: 20_000, Step: 3000, ExhaustSessions: true})
	sess := shape.session(0)
	reqs := sess.Instances[0].Requests
	if len(reqs) != 6 || reqs[5].InputTokens != 18_000 {
		t.Fatalf("%d turns, the last of %d tokens", len(reqs), reqs[len(reqs)-1].InputTokens)
	}
	prev := ""
	for i, p := range answeredPrompts(sess, "run") {
		text := p.canonical()
		if !strings.HasPrefix(text, prev) {
			t.Fatalf("turn %d does not continue the previous prompt", i+1)
		}
		prev = text
		want := float64(reqs[i].InputTokens) * synthBytesPerToken
		if off := math.Abs(float64(len(text))-want) / want; i > 0 && off > 0.1 {
			t.Errorf("turn %d is %d bytes, want about %.0f", i+1, len(text), want)
		}
	}
}

// Sessions share a system prompt within their group and nothing past the
// instruction outside it.
func TestSynthSharedSystemPrompt(t *testing.T) {
	shape := testShape(t, AutoBenchmarkConfig{Tokens: 8000, Step: 3000, StepStartingTokens: 6000, SharedPrefixPerSeries: 2})
	first := func(n int) *graphPrompt { return answeredPrompts(shape.session(n), "run")[0] }
	common := func(a, b string) int {
		n := 0
		for n < min(len(a), len(b)) && a[n] == b[n] {
			n++
		}
		return n
	}
	a, b, c := first(0), first(1), first(2)
	system := len(a.system[0].text) + len(a.system[1].text)
	if system < a.textBytes()/2 {
		t.Errorf("the system prompt is %d of %d bytes", system, a.textBytes())
	}
	if n := common(a.canonical(), b.canonical()); n < system || a.canonical() == b.canonical() {
		t.Errorf("one group shares %d bytes, its system prompt is %d", n, system)
	}
	if n := common(a.canonical(), c.canonical()); n > len(a.system[0].text)+len("node: ") {
		t.Errorf("two groups share %d bytes", n)
	}
}

func TestSynthStreamEnds(t *testing.T) {
	shape := testShape(t, AutoBenchmarkConfig{Tokens: 3000, Step: 3000})
	s := newSynthStream(shape, routerReplayStreamOpts{SessionLimit: 2})
	defer s.Close()
	seen := map[string]bool{}
	for {
		sess, _, ok := s.Pull(context.Background())
		if !ok {
			break
		}
		seen[sess.SessionID] = true
	}
	if len(seen) != 2 || s.Remaining() != 0 {
		t.Fatalf("%d sessions, %d remaining", len(seen), s.Remaining())
	}

	endless := newSynthStream(shape, routerReplayStreamOpts{})
	for range 50 {
		if _, _, ok := endless.Pull(context.Background()); !ok {
			t.Fatal("ran out of sessions")
		}
	}
	if endless.Remaining() == 0 {
		t.Error("a stream without end says it is drained")
	}
	if err := endless.Close(); err != nil {
		t.Error(err)
	}
}

// synthDryRun is a whole run without a server; it returns turn numbers and
// session ids in the order the requests finished.
func synthDryRun(t *testing.T, cfg AutoBenchmarkConfig) (turns []int, sessions map[string]bool) {
	t.Helper()
	dir := t.TempDir()
	cfg.Model = "dynamic/http://127.0.0.1:1,type=openai,model=m"
	cfg.DryRun, cfg.DryRunColdTPS, cfg.DryRunWarmTPS, cfg.DryRunOutputTPS = true, 1e9, 1e9, 1e9
	cfg.SaveRequestDataDir, cfg.Timeout = dir, 20*time.Second
	cfg.Concurrency, cfg.StartSeries, cfg.MaxSeries = 1, 1, 1
	captureStderr(t, func() {
		captureStdout(t, func() {
			if err := RunAutoBenchmark(context.Background(), cfg); err != nil {
				t.Errorf("run: %v", err)
			}
		})
	})
	files, _ := filepath.Glob(filepath.Join(dir, "*", "*.jsonl"))
	if len(files) != 1 {
		t.Fatalf("request data files: %v", files)
	}
	f, err := os.Open(files[0])
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	sessions = map[string]bool{}
	sc := bufio.NewScanner(f)
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		var r requestDataRecord
		if json.Unmarshal(sc.Bytes(), &r) == nil && r.Turn > 0 {
			turns = append(turns, r.Turn)
			sessions[r.SeriesGUID] = true
		}
	}
	return turns, sessions
}

// Three turns fill a session here. Then it is replaced, or resends its last
// prompt for the rest of the run.
func TestSynthRunExhaustsOrRepeats(t *testing.T) {
	cfg := AutoBenchmarkConfig{Tokens: 9000, Step: 3000, Total: 7}
	if turns, sessions := synthDryRun(t, cfg); len(turns) < 7 || len(sessions) != 1 || turns[6] != 7 {
		t.Errorf("repeating: turns %v in %d session(s)", turns, len(sessions))
	}
	cfg.ExhaustSessions = true
	if turns, sessions := synthDryRun(t, cfg); len(turns) < 7 || len(sessions) != 3 || turns[3] != 1 {
		t.Errorf("exhausting: turns %v in %d session(s)", turns, len(sessions))
	}
}
