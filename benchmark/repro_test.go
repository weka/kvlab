package benchmark

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// reproServer is an OpenAI-compatible streaming server whose answer is
// either corrupt at character 0 (a lone U+FFFD as the first delta, the
// GLM-5.3-Flash signature) or the right answer. backend, when set, is reported as the
// upstream that served the request, the way the kvlab router reports it.
type reproServer struct {
	ts      *httptest.Server
	garbage atomic.Bool
	backend string
	cached  int
	mu      sync.Mutex
	bodies  [][]byte
}

var (
	nodeLineRe = regexp.MustCompile(`node: ([0-9a-f-]{36}), (?:root|parent: ([0-9a-f-]{36}))`)
	queryRe    = regexp.MustCompile(`paths: ([0-9a-f-]{36}(?:, [0-9a-f-]{36})*)`)
)

// answerPaths answers the last query in a request body from the nodes in it.
func answerPaths(body []byte) string {
	parents := map[string]string{}
	for _, m := range nodeLineRe.FindAllSubmatch(body, -1) {
		parents[string(m[1])] = string(m[2])
	}
	queries := queryRe.FindAllSubmatch(body, -1)
	if len(queries) == 0 {
		return ""
	}
	var lines []string
	for _, id := range strings.Split(string(queries[len(queries)-1][1]), ", ") {
		var path []string
		for at := parents[id]; at != ""; at = parents[at] {
			path = append(path, at)
		}
		lines = append(lines, id+" = "+strings.Join(path, " > "))
	}
	return strings.Join(lines, "\n")
}

func newReproServer(t *testing.T, garbage bool) *reproServer {
	s := &reproServer{cached: 1200}
	s.garbage.Store(garbage)
	s.ts = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		s.mu.Lock()
		s.bodies = append(s.bodies, body)
		s.mu.Unlock()
		if s.backend != "" {
			w.Header().Set(reproBackendHeader, s.backend)
		}
		first, rest := "\ufffd", "The answer is forty-two, and that is the whole of it."
		if !s.garbage.Load() {
			first, rest = "", answerPaths(body)
		}
		promptTokens := 1500 + len(body)/3
		if !bytes.Contains(body, []byte(`"stream":true`)) {
			w.Header().Set("Content-Type", "application/json")
			b, _ := json.Marshal(first + rest)
			fmt.Fprintf(w, `{"choices":[{"index":0,"message":{"role":"assistant","content":%s},"finish_reason":"stop"}],"usage":{"prompt_tokens":%d,"completion_tokens":12,"prompt_tokens_details":{"cached_tokens":%d}}}`, b, promptTokens, s.cached)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		lp := ""
		if bytes.Contains(body, []byte(`"return_tokens_as_token_ids":true`)) {
			lp = `,"logprobs":{"content":[{"token":"token_id:151","bytes":[239,191,189]}]}`
		}
		chunk := func(text, extra string) {
			b, _ := json.Marshal(text)
			fmt.Fprintf(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":%s}%s}]}\n\n", b, extra)
		}
		chunk(first, lp)
		chunk(rest, "")
		fmt.Fprintf(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":12,\"prompt_tokens_details\":{\"cached_tokens\":%d}}}\n\n", promptTokens, s.cached)
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(s.ts.Close)
	return s
}

func (s *reproServer) received() [][]byte {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([][]byte(nil), s.bodies...)
}

// reproRig is a verify-enabled poster with a garbage dump in a temp dir and
// a dead-series capture on its autoState.
type reproRig struct {
	p   *replayPoster
	st  *autoState
	dir string
}

func newReproRig(t *testing.T, url string, dump bool, mode string) *reproRig {
	t.Helper()
	p := newContamTestPoster(t, url, newGraphOwners(), true)
	st := &autoState{stream: newCompletionStream(200)}
	dir := t.TempDir()
	if dump {
		d, err := newRequestDumper(dumpGarbage, dir, 0)
		if err != nil {
			t.Fatal(err)
		}
		p.dumper = d
		st.repro = newReproCapture(d, "m", 0, mode)
	}
	return &reproRig{p: p, st: st, dir: dir}
}

// turn sends one request and folds it into the capture as recordReplayRequest
// does.
func (r *reproRig) turn(t *testing.T, turn int) RequestMetrics {
	t.Helper()
	req := RouterReplayRequest{Stream: true, OutputTokens: 64, Messages: []RouterReplayMessage{userText(fmt.Sprintf("u%d", turn), 400)}}
	var m RequestMetrics
	captureStderr(t, func() {
		m = r.p.do(context.Background(), req, turn, "sess", "inst", 4, r.st)
	})
	if m.Error != nil {
		t.Fatalf("turn %d: %v", turn, m.Error)
	}
	found := 0
	for _, f := range m.UUIDFound {
		if f {
			found++
		}
	}
	r.st.repro.observe(&m, len(m.ExpectedUUIDs) > 0, found < len(m.ExpectedUUIDs))
	return m
}

func reproEntries(t *testing.T, dir string) []string {
	t.Helper()
	entries, _ := os.ReadDir(filepath.Join(dir, "repro"))
	var out []string
	for _, e := range entries {
		if e.IsDir() {
			out = append(out, e.Name())
		}
	}
	return out
}

func readReproMeta(t *testing.T, dir string) reproMeta {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(dir, "meta.json"))
	if err != nil {
		t.Fatal(err)
	}
	var m reproMeta
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	return m
}

// In dead mode, two corrupt responses in a row make the instance dead: both
// are kept, with
// the exact bytes sent, the router-reported backend, the bad stream, and the
// first delta's raw bytes.
func TestReproCaptureKeepsBackToBackGarbage(t *testing.T) {
	srv := newReproServer(t, true)
	srv.backend = "http://10.0.0.7:8000/v1/chat/completions"
	rig := newReproRig(t, srv.ts.URL, true, "dead")
	rig.turn(t, 1)
	if got := reproEntries(t, rig.dir); len(got) != 0 {
		t.Fatalf("one garbage response is not a dead series yet; kept %v", got)
	}
	rig.turn(t, 2)
	entries := rig.st.repro.finalize()
	if len(entries) != 2 {
		t.Fatalf("kept %d entries, want both garbage turns", len(entries))
	}
	sent := srv.received()
	for i, e := range entries {
		m := readReproMeta(t, e.Dir)
		if m.Reason != "garbage_run" || m.Signature.Kind != reproKindGarbage || m.Signature.FirstBadRune != 0 {
			t.Errorf("entry %d: reason %q signature %+v", i, m.Reason, m.Signature)
		}
		if m.Backend != srv.backend || reproTarget(m) != srv.backend {
			t.Errorf("entry %d: backend %q target %q, want %q", i, m.Backend, reproTarget(m), srv.backend)
		}
		if m.Turn != i+1 || m.Series != 4 || m.Instance != "inst" || m.Usage.CachedTokens != 1200 {
			t.Errorf("entry %d: meta %+v", i, m)
		}
		if _, ok := m.Headers["Authorization"]; ok {
			t.Errorf("entry %d: credential recorded", i)
		}
		if len(m.FirstDeltas) == 0 || m.FirstDeltas[0].TextHex != "efbfbd" {
			t.Errorf("entry %d: first delta %+v, want the lone U+FFFD bytes", i, m.FirstDeltas)
		}
		body, _ := os.ReadFile(filepath.Join(e.Dir, "request.json"))
		if !bytes.Equal(body, sent[i]) {
			t.Errorf("entry %d: request.json is not the body sent", i)
		}
		raw, _ := os.ReadFile(filepath.Join(e.Dir, "response.raw"))
		if !bytes.Contains(raw, []byte("data: [DONE]")) {
			t.Errorf("entry %d: response.raw is not the raw stream", i)
		}
	}
	if _, err := os.Stat(rig.st.repro.spoolDir); !os.IsNotExist(err) {
		t.Errorf("spool %s left behind", rig.st.repro.spoolDir)
	}
}

// In dead mode, garbage that a clean response follows is not a dead series:
// nothing is kept, and the spool is gone.
func TestReproCaptureReleasesRecoveredGarbage(t *testing.T) {
	srv := newReproServer(t, true)
	rig := newReproRig(t, srv.ts.URL, true, "dead")
	for turn, bad := range []bool{true, false, true, false} {
		srv.garbage.Store(bad)
		rig.turn(t, turn+1)
	}
	spool := rig.st.repro.spoolDir
	if got := rig.st.repro.finalize(); len(got) != 0 {
		t.Fatalf("kept %d entries from an instance that recovered each time", len(got))
	}
	if _, err := os.Stat(filepath.Join(rig.dir, "repro")); !os.IsNotExist(err) {
		t.Error("repro/ created for a run with nothing to keep")
	}
	if _, err := os.Stat(spool); spool != "" && !os.IsNotExist(err) {
		t.Errorf("spool %s left behind", spool)
	}
}

// Without a dump there is no capture: nothing is built, kept or written.
func TestReproCaptureOffWithoutDump(t *testing.T) {
	if c := newReproCapture(nil, "m", 0, ""); c != nil {
		t.Fatal("capture built without a dump")
	}
	srv := newReproServer(t, true)
	rig := newReproRig(t, srv.ts.URL, false, "")
	for turn := 1; turn <= 3; turn++ {
		if m := rig.turn(t, turn); m.repro != nil {
			t.Fatal("exchange assembled with the capture off")
		}
	}
	if rig.st.repro.finalize() != nil {
		t.Fatal("entries from a nil capture")
	}
	if left, _ := os.ReadDir(rig.dir); len(left) != 0 {
		t.Fatalf("files written with the dump off: %v", left)
	}
}

// synthetic builds a completed request for observe: classified, with its
// recite verdict and leaks.
func synthetic(turn int, garbage, missed bool, leaked ...string) (*RequestMetrics, bool, bool) {
	m := &RequestMetrics{SeriesNum: 9, SeriesGUID: "s:i", CycleNum: turn, GarbageChecked: true,
		ResponseGarbage: garbage, LeakedUUIDs: leaked}
	m.repro = &reproExchange{
		meta:    reproMeta{Series: 9, Session: "s", Instance: "i", Turn: turn, URL: "http://x/v1/chat/completions"},
		request: []byte(fmt.Sprintf(`{"turn":%d}`, turn)), response: []byte("raw"), merged: []byte("merged"),
	}
	return m, true, missed
}

// A miss never recovered from to the end of the session keeps the tail's
// first and last responses; a miss a correct recite follows keeps nothing.
func TestReproCaptureNeverRecovered(t *testing.T) {
	dir := t.TempDir()
	d, _ := newRequestDumper(dumpGarbage, dir, 0)
	c := newReproCapture(d, "m", 0, "")
	for turn := 1; turn <= 4; turn++ {
		c.observe(synthetic(turn, false, true))
	}
	entries := c.finalize()
	if len(entries) != 2 || entries[0].Meta.Turn != 1 || entries[1].Meta.Turn != 4 {
		t.Fatalf("kept %+v, want the tail's turns 1 and 4", entries)
	}
	for _, e := range entries {
		if e.Meta.Reason != "never_recovered" {
			t.Errorf("reason %q", e.Meta.Reason)
		}
	}

	c = newReproCapture(d, "m2", 0, "")
	c.observe(synthetic(1, false, true))
	c.observe(synthetic(2, false, false))
	c.observe(synthetic(3, false, true))
	if got := c.finalize(); len(got) != 0 {
		t.Fatalf("kept %d from an instance that recovered (and whose last miss is a lone one)", len(got))
	}
}

// Every CROSS_CONTAMINATION hit is kept at once, before the run ends, beyond
// the per-instance cap.
func TestReproCaptureContaminationAlwaysKept(t *testing.T) {
	dir := t.TempDir()
	d, _ := newRequestDumper(dumpGarbage, dir, 0)
	c := newReproCapture(d, "m", 0, "")
	for turn := 1; turn <= reproMaxPerInstance+2; turn++ {
		c.observe(synthetic(turn, false, false, "0b7c2c4e-aaaa-bbbb-cccc-000000000001(series=2)"))
	}
	if got := len(reproEntries(t, dir)); got != reproMaxPerInstance+2 {
		t.Fatalf("kept %d contamination hits before finalize, want every one (%d)", got, reproMaxPerInstance+2)
	}
	if c.contamination != reproMaxPerInstance+2 {
		t.Errorf("contamination count %d", c.contamination)
	}
	if e := c.finalize(); e[0].Meta.Reason != "cross_contamination" {
		t.Errorf("reason %q", e[0].Meta.Reason)
	}
}

// The auto-repro resends every kept request K times to the backend that
// served it, classifies each repeat with the benchmark's classifier, records
// the cached tokens and the first delta's bytes (with token ids when the
// server returns them), and writes summary.json.
func TestAutoReproAgainstFakeServer(t *testing.T) {
	backend := newReproServer(t, true)
	router := newReproServer(t, true)
	router.backend = backend.ts.URL + "/v1/chat/completions"
	rig := newReproRig(t, router.ts.URL, true, "")
	rig.turn(t, 1)
	rig.turn(t, 2)
	entries := rig.st.repro.finalize()

	const k = 3
	var s *reproSummary
	captureStderr(t, func() {
		s = runAutoRepro(context.Background(), rig.st.repro, entries, k, 10*time.Second, true)
	})
	if s.Captured != 2 || s.Reproducible != 2 || s.CleanAll != 0 {
		t.Fatalf("summary %+v, want 2 captured, 2 reproducible", s)
	}
	got := backend.received()
	if len(got) != 2*k {
		t.Fatalf("backend received %d resends, want %d (router: %d)", len(got), 2*k, len(router.received())-2)
	}
	if len(router.received()) != 2 {
		t.Errorf("resends went to the router, not the backend that served the request")
	}
	for _, b := range got {
		if !bytes.Contains(b, []byte(`"return_tokens_as_token_ids":true`)) {
			t.Fatal("resend did not ask for token ids")
		}
	}
	for _, e := range s.Entries {
		if e.Reproduces != k {
			t.Errorf("%s: %d/%d reproduce", e.Dir, e.Reproduces, k)
		}
		for _, a := range e.Attempts {
			if a.Usage.CachedTokens != 1200 || len(a.FirstDeltas) == 0 ||
				a.FirstDeltas[0].TextHex != "efbfbd" || len(a.FirstDeltas[0].Tokens) != 1 ||
				a.FirstDeltas[0].Tokens[0] != "token_id:151" || a.FirstDeltas[0].TokenBytesHex[0] != "efbfbd" {
				t.Errorf("attempt %+v", a)
			}
		}
		if _, err := os.Stat(filepath.Join(e.Dir, "repro-1.response.raw")); err != nil {
			t.Error(err)
		}
	}
	if _, err := os.Stat(filepath.Join(rig.dir, "repro", "summary.json")); err != nil {
		t.Fatal(err)
	}

	backend.garbage.Store(false)
	captureStderr(t, func() {
		s = runAutoRepro(context.Background(), rig.st.repro, entries, k, 10*time.Second, true)
	})
	if s.Reproducible != 0 || s.CleanAll != 2 {
		t.Fatalf("clean backend: summary %+v, want clean on all", s)
	}
}

// debug resend sends the recorded bytes as they are (sampling params and
// all); --salt makes every attempt's prompt unique from its first token.
func TestDebugResendWithAndWithoutSalt(t *testing.T) {
	srv := newReproServer(t, true)
	rig := newReproRig(t, srv.ts.URL, true, "")
	rig.turn(t, 1)
	rig.turn(t, 2)
	entries := rig.st.repro.finalize()
	recorded, _ := os.ReadFile(filepath.Join(entries[0].Dir, "request.json"))

	run := func(salt bool) (string, [][]byte) {
		target := newReproServer(t, true)
		var out bytes.Buffer
		err := RunResend(context.Background(), ResendConfig{
			URL: target.ts.URL, Repeat: 2, Salt: salt, OutDir: t.TempDir(), APIKey: "k",
			Timeout: 10 * time.Second, Inputs: []string{entries[0].Dir}, Out: &out,
		})
		if err != nil {
			t.Fatal(err)
		}
		return out.String(), target.received()
	}

	out, got := run(false)
	if len(got) != 2 || !bytes.Equal(got[0], recorded) || !bytes.Equal(got[1], recorded) {
		t.Fatalf("unsalted resend changed the body")
	}
	if !strings.Contains(out, "reproduces") || !strings.Contains(out, "same=2") {
		t.Errorf("table:\n%s", out)
	}

	out, got = run(true)
	if len(got) != 2 || bytes.Equal(got[0], got[1]) {
		t.Fatal("salted attempts must differ from each other")
	}
	for _, b := range got {
		var body struct {
			Messages []struct {
				Content json.RawMessage `json:"content"`
			} `json:"messages"`
			MaxTokens any `json:"max_tokens"`
		}
		if err := json.Unmarshal(b, &body); err != nil {
			t.Fatal(err)
		}
		var first string
		if json.Unmarshal(body.Messages[0].Content, &first) != nil {
			var blocks []struct {
				Text string `json:"text"`
			}
			_ = json.Unmarshal(body.Messages[0].Content, &blocks)
			if len(blocks) > 0 {
				first = blocks[0].Text
			}
		}
		if !strings.HasPrefix(first, "kvlab-resend-salt ") {
			t.Errorf("first message not salted: %.120s", body.Messages[0].Content)
		}
		var orig map[string]any
		_ = json.Unmarshal(recorded, &orig)
		if fmt.Sprint(orig["max_tokens"]) != fmt.Sprint(body.MaxTokens) {
			t.Errorf("sampling params changed: max_tokens %v -> %v", orig["max_tokens"], body.MaxTokens)
		}
	}
	if !strings.Contains(out, "yes") {
		t.Errorf("table does not mark the salted attempts:\n%s", out)
	}
}

func TestSaltBody(t *testing.T) {
	cases := []struct {
		name, api, body, want string
	}{
		{"openai string", "openai", `{"messages":[{"role":"system","content":"sys"},{"role":"user","content":"hi"}]}`, `"content":"N\nsys"`},
		{"openai blocks", "openai", `{"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}`, `"text":"N\nhi"`},
		{"anthropic system", "anthropic", `{"system":[{"type":"text","text":"sys"}],"messages":[{"role":"user","content":"hi"}]}`, `"text":"N\nsys"`},
		{"anthropic no system", "anthropic", `{"messages":[{"role":"user","content":[{"type":"tool_result","content":"x"}]}]}`, `[{"text":"N\n","type":"text"},{"content":"x"`},
	}
	for _, c := range cases {
		got, err := saltBody([]byte(c.body), c.api, "N")
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if !strings.Contains(string(got), c.want) {
			t.Errorf("%s: %s lacks %s", c.name, got, c.want)
		}
	}
}

func TestWithTokenIDs(t *testing.T) {
	got, ok := withTokenIDs([]byte(`{"model":"m"}`))
	if !ok || string(got) != `{"logprobs":true,"return_tokens_as_token_ids":true,"model":"m"}` {
		t.Fatalf("%s", got)
	}
	if _, ok := withTokenIDs([]byte(`{"logprobs":false}`)); ok {
		t.Fatal("overrode a recorded logprobs")
	}
	var v map[string]any
	if got, _ := withTokenIDs([]byte(`{}`)); json.Unmarshal(got, &v) != nil {
		t.Fatalf("invalid JSON from an empty object: %s", got)
	}
}

func TestFirstContentDeltasAnthropicAndPlain(t *testing.T) {
	sse := "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"�\"}}\n\n" +
		"data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n"
	d := firstContentDeltas([]byte(sse), 3)
	if len(d) != 2 || d[0].Channel != "reasoning" || d[0].TextHex != "efbfbd" || d[1].Text != "ok" {
		t.Fatalf("%+v", d)
	}
	plain := `{"choices":[{"message":{"content":"` + "�" + `hello"}}]}`
	d = firstContentDeltas([]byte(plain), 3)
	if len(d) != 1 || !strings.HasPrefix(d[0].TextHex, "efbfbd") {
		t.Fatalf("%+v", d)
	}
}

// A whole run: a fleet that corrupts every response makes the session dead,
// its requests are kept under the garbage dump's repro/, resent after the
// load (outside --timeout), and the summary carries the block.
func TestRunAutoBenchmarkDeadSeriesRepro(t *testing.T) {
	srv := newReproServer(t, true)
	dir := t.TempDir()
	cfg := AutoBenchmarkConfig{
		Model:            fmt.Sprintf("dynamic/%s,type=openai,model=m", srv.ts.URL),
		RouterReplayFile: writeCalibrationReplay(t, calibrationSession()),
		DocsContent:      calibrationDocs,
		ReplayTokenScale: 1,
		Verify:           true,
		DumpGarbage:      true,
		DumpGarbageDir:   dir,
		ReproRepeat:      2,
		Timeout:          30 * time.Second,
		RequestTimeout:   10 * time.Second,
		Concurrency:      1, StartSeries: 1, MaxSeries: 1,
	}
	var out string
	captureStderr(t, func() {
		out = captureStdout(t, func() {
			if err := RunAutoBenchmark(context.Background(), cfg); err != nil {
				t.Errorf("run: %v", err)
			}
		})
	})
	b, err := os.ReadFile(filepath.Join(dir, "repro", "summary.json"))
	if err != nil {
		t.Fatalf("no summary.json: %v\n%s", err, out)
	}
	var s reproSummary
	if err := json.Unmarshal(b, &s); err != nil {
		t.Fatal(err)
	}
	if s.Captured == 0 || s.Reproducible != s.Captured || s.Repeat != 2 {
		t.Fatalf("summary %+v", s)
	}
	if !strings.Contains(out, "Dead-series repro") || !strings.Contains(out, "reproducible (same signature >=1/2)") {
		t.Errorf("summary block missing:\n%s", out)
	}
	if i := strings.Index(out, " Dead-series repro"); i >= 0 {
		t.Logf("report block:\n%s", out[i:])
	}
}

// captureStdout runs fn with os.Stdout redirected, for the summary.
func captureStdout(t *testing.T, fn func()) string {
	t.Helper()
	old := os.Stdout
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = w
	done := make(chan string)
	go func() {
		b, _ := io.ReadAll(r)
		done <- string(b)
	}()
	fn()
	w.Close()
	os.Stdout = old
	return <-done
}

// In garbage mode (the default) a single corrupt response that the next turn
// recovers from is kept, and its meta says it recovered; dead mode releases
// the same sequence. This is the GLM-5.3-Flash shape: one lone U+FFFD at
// the first token, the session fine afterwards.
func TestReproCaptureGarbageModeKeepsRecoveredGarbage(t *testing.T) {
	for _, mode := range []string{"", reproCaptureDead} {
		srv := newReproServer(t, true)
		rig := newReproRig(t, srv.ts.URL, true, mode)
		rig.turn(t, 1)
		srv.garbage.Store(false)
		rig.turn(t, 2)
		rig.turn(t, 3)
		entries := rig.st.repro.finalize()
		if mode == reproCaptureDead {
			if len(entries) != 0 || len(reproEntries(t, rig.dir)) != 0 {
				t.Fatalf("dead mode kept %d entries from a recovered instance", len(entries))
			}
			continue
		}
		if len(entries) != 1 {
			t.Fatalf("garbage mode kept %d entries, want the one garbage turn", len(entries))
		}
		m := readReproMeta(t, entries[0].Dir)
		if m.Reason != "garbage" || m.Turn != 1 || m.Recovered == nil || !*m.Recovered || m.LaterTurns != 1 {
			t.Fatalf("meta reason=%q turn=%d recovered=%v later=%d, want garbage/1/true/1",
				m.Reason, m.Turn, m.Recovered, m.LaterTurns)
		}
	}

	// A garbage response with nothing clean after it is recorded as not
	// recovered.
	srv := newReproServer(t, true)
	rig := newReproRig(t, srv.ts.URL, true, "")
	rig.turn(t, 1)
	rig.turn(t, 2)
	for _, e := range rig.st.repro.finalize() {
		if m := readReproMeta(t, e.Dir); m.Recovered == nil || *m.Recovered {
			t.Errorf("%s: recovered=%v, want false", e.Dir, m.Recovered)
		}
	}
}

// A lone U+FFFD is garbage by the run's classifier: classifyGarbage counts
// U+FFFD runes into Replacement, and garbageReport.bad() is
// Replacement+Nul+Control > 0, so one replacement rune anywhere flags the
// response, at character 0 as anywhere else.
func TestLoneReplacementIsGarbage(t *testing.T) {
	for _, resp := range []string{"\ufffd", "\ufffdThe answer is forty-two, and that is the whole of it.", "ok \ufffd ok"} {
		g := classifyGarbage(resp)
		if !g.bad() || g.Replacement != 1 {
			t.Errorf("%q: bad=%v replacement=%d", resp, g.bad(), g.Replacement)
		}
		sig, _ := classifyReproResponse(resp, "", "", 0, reproRef{})
		if sig.Kind != reproKindGarbage {
			t.Errorf("%q: repro kind %q", resp, sig.Kind)
		}
	}
	if g := classifyGarbage("\ufffdThe answer is forty-two, and that is the whole of it."); g.FirstOffset != 0 {
		t.Errorf("first bad rune at %d, want 0", g.FirstOffset)
	}
}
