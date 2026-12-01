package benchmark

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestRejcapCached(t *testing.T) {
	for _, c := range []struct {
		prev, prompt int64
		first        bool
		want         int64
	}{
		{0, 5000, true, 0},         // first turn: cold
		{3000, 5000, false, 2048},  // aligned down to the chunk
		{4096, 5000, false, 4096},  // already aligned
		{1023, 5000, false, 0},     // less than one chunk: nothing stored
		{6000, 5000, false, 0},     // prompt shrank: the stored prefix no longer matches
		{5000, 5000, false, 4096},  // resend of the same prompt
		{40000, 40000, true, 0},    // first is cold whatever prev says
		{2048, 2048, false, 2048},  // equal, aligned: zero tail
		{2048, 70000, false, 2048}, // big growth: the tail is everything past it
	} {
		if got := RejcapCached(c.prev, c.prompt, 1024, c.first); got != c.want {
			t.Errorf("RejcapCached(%d, %d, first=%v) = %d, want %d", c.prev, c.prompt, c.first, got, c.want)
		}
	}
}

func TestRejcapReplayTurns(t *testing.T) {
	s := &RouterReplaySession{Instances: []RouterReplayInstance{
		{Requests: []RouterReplayRequest{
			{Ts: "2026-01-01T00:00:00Z", InputTokens: 3000, OutputTokens: 10},
			{Ts: "2026-01-01T00:01:00Z", InputTokens: 5000, OutputTokens: 0, MaxTokens: 4096}, // no usage: not sent
			{Ts: "2026-01-01T00:02:00Z", InputTokens: 40000, OutputTokens: 10},
		}},
		{Requests: []RouterReplayRequest{
			{Ts: "2026-01-01T00:00:30Z", InputTokens: 20000, OutputTokens: 10},
		}},
	}}
	got := RejcapReplayTurns(s, 1, 1024, RejcapGPUHit{}, false, 64)
	if got[0][1].Prompt != 0 {
		t.Errorf("no-usage turn kept: %+v", got[0][1])
	}
	// Turn 3 follows turn 1 (the skipped one stored nothing): 40000 - 2048.
	want := []RejcapTurn{
		{Prompt: 3000, Tail: 3000, Cold: true},
		{Prompt: 40000, Tail: 40000 - 2048},
		{Prompt: 20000, Tail: 20000, Cold: true},
	}
	for i, g := range []RejcapTurn{got[0][0], got[0][2], got[1][0]} {
		g.AtMs = 0
		if g != want[i] {
			t.Errorf("turn %d = %+v, want %+v", i, g, want[i])
		}
	}
	if at := got[0][2].AtMs - got[0][0].AtMs; at != 120000 {
		t.Errorf("captured offset %d ms, want 120000", at)
	}
	// Token scale applies before alignment; the GPU-hit fraction to the tail.
	got = RejcapReplayTurns(s, 2, 1024, RejcapGPUHit{Frac: 0.5}, true, 0)
	if g := got[0][1]; g.Prompt != 10000 || g.Tail != (10000-5120)/2 {
		t.Errorf("scaled turn = %+v, want prompt 10000 tail %d", g, (10000-5120)/2)
	}
}

func TestAnalyzeRejcap(t *testing.T) {
	turns := []RejcapTurn{
		{AtMs: 0, Prompt: 1000, Tail: 1000, Cold: true},
		{AtMs: 1000, Prompt: 50000, Tail: 49000},
		{AtMs: 61000, Prompt: 20000, Tail: 20000, Cold: true},
		{AtMs: 62000, Prompt: 21000, Tail: 520},
		{AtMs: 200000, Prompt: 9, Tail: 9}, // past --max-elapsed
	}
	all, buckets, hist := AnalyzeRejcap(turns, []int64{16384, 32768}, time.Minute, 2*time.Minute)
	if all.Requests != 4 || all.Cold != 2 || all.Tail != 70520 || all.ColdPct != 50 {
		t.Fatalf("overall = %+v", all)
	}
	c16, c32 := all.Caps[0], all.Caps[1]
	if c16.Rejected != 2 || c16.RejectedTail != 69000 || c16.RejectedPct != 50 {
		t.Errorf("16k = %+v", c16)
	}
	if c32.Rejected != 1 || c32.RejectedTail != 49000 || c32.RejectedTailPct != 100*49000.0/70520 {
		t.Errorf("32k = %+v", c32)
	}
	if len(buckets) != 2 || buckets[0].Requests != 2 || buckets[1].StartS != 60 || buckets[1].Caps[0].Rejected != 1 {
		t.Errorf("buckets = %+v", buckets)
	}
	// log2 bins: 520 in [512,1024), 1000 too, 20000 in [16k,32k), 49000 in [32k,64k).
	wantBins := map[int64]int{512: 2, 16384: 1, 32768: 1}
	if len(hist) != len(wantBins) {
		t.Fatalf("hist = %+v", hist)
	}
	for _, h := range hist {
		if wantBins[h.Lo] != h.Requests || h.Hi != 2*h.Lo {
			t.Errorf("bin %+v", h)
		}
	}
}

// A request-data file: series ordered by start_time, the prompt read as
// input_tokens + cached_tokens, errored requests left out.
func TestRejcapRequestDataTurns(t *testing.T) {
	dir := t.TempDir()
	rows := `{"record_type":"run_params","params_version":1}
{"start_time":"2026-01-01T00:00:05Z","series_guid":"a","turn":2,"input_tokens":1500,"cached_tokens":2048}
{"start_time":"2026-01-01T00:00:00Z","series_guid":"a","turn":1,"input_tokens":3000,"cached_tokens":0}
{"start_time":"2026-01-01T00:00:03Z","series_guid":"b","turn":1,"input_tokens":0,"cached_tokens":0,"is_error":true}
{"start_time":"2026-01-01T00:00:04Z","series_guid":"b","turn":2,"input_tokens":100,"cached_tokens":900}
`
	sub := filepath.Join(dir, "2026-01-01T00-00-00Z")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sub, "m.jsonl"), []byte(rows), 0o644); err != nil {
		t.Fatal(err)
	}
	files, err := FindRequestDataFiles(dir)
	if err != nil || len(files) != 1 {
		t.Fatalf("files %v err %v", files, err)
	}
	got, err := RejcapRequestDataTurns(files[0], RejcapPromptServer, 1024, RejcapGPUHit{})
	if err != nil {
		t.Fatal(err)
	}
	want := []RejcapTurn{
		{AtMs: 0, Prompt: 3000, Tail: 3000, Cold: true},
		{AtMs: 4000, Prompt: 1000, Tail: 1000, Cold: true},
		{AtMs: 5000, Prompt: 3548, Tail: 3548 - 2048},
	}
	if len(got) != len(want) {
		t.Fatalf("turns = %+v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("turn %d = %+v, want %+v", i, got[i], want[i])
		}
	}
	got, _ = RejcapRequestDataTurns(files[0], RejcapPromptUncached, 1024, RejcapGPUHit{})
	if got[2].Prompt != 1500 || got[2].Tail != 1500 { // shorter than turn 1: nothing cached
		t.Errorf("uncached reading = %+v", got[2])
	}
}

func TestParseRejcapTokens(t *testing.T) {
	for in, want := range map[string]int64{"16k": 16384, "1024": 1024, "128K": 131072, "1m": 1 << 20} {
		if got, err := ParseRejcapTokens(in); err != nil || got != want {
			t.Errorf("%q = %d, %v; want %d", in, got, err, want)
		}
	}
	for _, in := range []string{"", "0", "-1k", "x"} {
		if _, err := ParseRejcapTokens(in); err == nil {
			t.Errorf("%q parsed", in)
		}
	}
	if g, err := ParseRejcapGPUHit("frac=0.25"); err != nil || g.Frac != 0.25 {
		t.Errorf("frac=0.25: %+v %v", g, err)
	}
	if _, err := ParseRejcapGPUHit("frac=1"); err == nil {
		t.Error("frac=1 parsed")
	}
}
