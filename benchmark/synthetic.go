package benchmark

import (
	"context"
	"fmt"
)

// Synthetic sessions: load generated from a shape instead of read from a
// capture. A session is described the way a replay file describes one, by the
// sizes of what each request holds, and runs through the router replay from
// there on. So its prompts, history, calibration, verification and accounting
// are a replay's (see replay_graph.go).

const (
	// synthOutputTokens is the reply size without --max-output-tokens.
	synthOutputTokens = 500
	// synthMinInputTokens is the least a prompt holds: the instruction, an
	// answered example, a few nodes and the query.
	synthMinInputTokens = 1000
	// synthMinTurnInput is the least new input of a turn. Its query comes out
	// of it.
	synthMinTurnInput = 200
	// synthBytesPerToken is about what node lines take, so that calibration
	// starts near its answer.
	synthBytesPerToken = 1.6
)

// synthShape is what every generated session looks like, in tokens.
type synthShape struct {
	start  int // prompt of the first turn
	step   int // what a turn adds: the previous reply and new input; 0 = one turn
	max    int // no prompt is larger
	output int // reply
	share  int // sessions per system prompt
	repeat bool
}

// synthetic reports whether the run generates its own sessions.
func (cfg *AutoBenchmarkConfig) synthetic() bool {
	return cfg.RouterReplayFile == "" && cfg.FromDataset == ""
}

// synthShape resolves the shape options, or says which of them cannot be met.
func (cfg *AutoBenchmarkConfig) synthShape() (synthShape, error) {
	s := synthShape{
		start: cfg.StepStartingTokens, step: cfg.Step, max: cfg.Tokens,
		output: cfg.MaxOutputTokens, share: max(1, cfg.SharedPrefixPerSeries), repeat: !cfg.ExhaustSessions,
	}
	if s.output <= 0 {
		s.output = synthOutputTokens
	}
	switch {
	case s.step <= 0:
		s.start = s.max
	case s.start <= 0:
		s.start = max(s.step, synthMinInputTokens)
	}
	switch {
	case s.step <= 0 && !s.repeat:
		return s, fmt.Errorf("--exhaust-sessions requires --step: without growth a session is never full")
	case s.step > 0 && s.step < s.output+synthMinTurnInput:
		return s, fmt.Errorf("--step=%d is too small: a turn adds the previous reply (%d tokens, --max-output-tokens) "+
			"and at least %d tokens of new input", s.step, s.output, synthMinTurnInput)
	case s.start < synthMinInputTokens:
		return s, fmt.Errorf("prompts of %d tokens are too small: the least is %d", s.start, synthMinInputTokens)
	case s.start > s.max:
		return s, fmt.Errorf("the first prompt (%d tokens) is larger than --tokens=%d", s.start, s.max)
	}
	return s, nil
}

// session is the n-th session of a run. Hashes only have to tell its parts
// from every other session's: the run's stamp is what separates runs.
func (s synthShape) session(n int) RouterReplaySession {
	id := fmt.Sprintf("synthetic-%d", n)
	size := func(tokens int) (bytes, toks int) { return int(float64(tokens) * synthBytesPerToken), tokens }
	message := func(role string, i, tokens int) RouterReplayMessage {
		m := RouterReplayMessage{Role: role, Hash: fmt.Sprintf("%s %s %d", id, role, i), BlockTypes: []string{"text"}}
		m.Bytes, m.Tokens = size(tokens)
		return m
	}
	turns, first := 1, s.start/4
	if s.step > 0 {
		turns += (s.max - s.start) / s.step
		first = min(first, s.step-s.output)
	}
	system := RouterReplaySystemBlock{Type: "text", Hash: fmt.Sprintf("synthetic system %d", n/s.share), CacheControl: "ephemeral"}
	system.Bytes, system.Tokens = size(s.start - first)

	// A turn's messages are a prefix of the last turn's, so all of them share
	// one array.
	msgs := []RouterReplayMessage{message("user", 0, first)}
	for i := 1; i < turns; i++ {
		msgs = append(msgs, message("assistant", i, s.output), message("user", i, s.step-s.output))
	}
	reqs := make([]RouterReplayRequest, turns)
	for i := range reqs {
		held := 2*i + 1
		reqs[i] = RouterReplayRequest{
			RequestID: uint64(i + 1), Stream: true, MaxTokens: s.output,
			InputTokens: s.start + i*s.step, OutputTokens: s.output,
			SystemBlocks: []RouterReplaySystemBlock{system}, Messages: msgs[:held:held], cacheTail: true,
		}
	}
	return RouterReplaySession{SessionID: id, fileIdx: n, Instances: []RouterReplayInstance{
		{InstanceID: "main", Role: "main", Requests: reqs, repeatLast: s.repeat},
	}}
}

// newSynthStream serves generated sessions, without end unless
// opts.SessionLimit is set.
func newSynthStream(shape synthShape, opts routerReplayStreamOpts) *routerReplayStream {
	ctx, cancel := context.WithCancel(context.Background())
	s := &routerReplayStream{
		ch:     make(chan RouterReplaySession, max(1, opts.ChanCap)),
		total:  opts.SessionLimit,
		limit:  opts.SessionLimit,
		reuse:  opts.SessionLimit <= 0,
		done:   make(chan struct{}),
		ctx:    ctx,
		cancel: cancel,
	}
	go func() {
		defer close(s.done)
		defer close(s.ch)
		for n := 0; s.limit <= 0 || n < s.limit; n++ {
			select {
			case <-ctx.Done():
				return
			case s.ch <- shape.session(n):
				s.produced.Add(1)
			}
		}
	}()
	return s
}

// openSessions is the run's source of sessions: its replay file, or generated.
func openSessions(cfg AutoBenchmarkConfig, chanCap int) (*routerReplayStream, error) {
	opts := routerReplayStreamOpts{
		ChanCap:               chanCap,
		SessionLimit:          cfg.ReplaySeries,
		AllowedIndices:        cfg.RouterReplaySeriesIndices,
		Reuse:                 cfg.ReplayReuseSessions,
		MaxRequestsPerSession: cfg.ReplayMaxRequestsPerSession,
		Strategy:              cfg.ReplayStrategy,
		From:                  cfg.ReplayFrom,
	}
	if !cfg.synthetic() {
		return openRouterReplayStream(cfg.RouterReplayFile, opts)
	}
	shape, err := cfg.synthShape()
	if err != nil {
		return nil, err
	}
	return newSynthStream(shape, opts), nil
}

func (s synthShape) String() string {
	size := fmt.Sprintf("prompts of %d tokens", s.start)
	if s.step > 0 {
		size = fmt.Sprintf("prompts from %d to %d tokens, +%d per turn", s.start, s.max, s.step)
	}
	end := "a full session is replaced by a new one"
	if s.repeat {
		end = "a full session keeps resending its last prompt"
	}
	shared := "its own system prompt"
	if s.share > 1 {
		shared = fmt.Sprintf("one system prompt per %d sessions", s.share)
	}
	return fmt.Sprintf("Synthetic sessions: %s, %d-token replies, %s; %s", size, s.output, shared, end)
}
