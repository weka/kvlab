package benchmark

import (
	"fmt"
	"math"
	"math/bits"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

// Offline model of a decode-first reject cap in P/D serving (`kvlab replay
// analyze`). A decode node serves a request itself only when the prompt tail
// it would have to compute is at most the cap; a larger request is rejected
// and the router sends it to a prefill node.
//
// The cached prefix of a conversation turn is the previous turn's prompt,
// aligned down to the KV chunk the store writes whole: only the prompt is
// stored, never the output. A conversation's first turn is cold (nothing
// cached), and so is a turn whose prompt is shorter than the one before it
// (the history was rewritten, so the stored prefix no longer matches).

// RejcapTurn is one request on the analysed timeline.
type RejcapTurn struct {
	AtMs   int64 // elapsed from the start of the timeline
	Prompt int64
	// Tail is the uncached part of Prompt: what the serving node computes.
	Tail int64
	// Cold marks a conversation's first turn.
	Cold bool
}

// RejcapCached is the cached prefix of a turn with prompt tokens, given the
// conversation's previous prompt (first: there was none).
func RejcapCached(prev, prompt, chunk int64, first bool) int64 {
	if first || prev > prompt || chunk <= 0 {
		return 0
	}
	return prev / chunk * chunk
}

// RejcapGPUHit is the optional GPU-hit model: Frac of every uncached tail is
// assumed found in the decode node's own GPU prefix cache anyway (prefixes the
// conversation model cannot see: system prompts and tools shared across
// conversations, sibling sub-agents). The node computes only the rest, and the
// cap applies to that. Zero is no GPU hits, the plain conversation model.
type RejcapGPUHit struct {
	Frac float64
}

func (g RejcapGPUHit) apply(tail int64) int64 {
	if g.Frac <= 0 {
		return tail
	}
	return tail - int64(math.Floor(g.Frac*float64(tail)))
}

func (g RejcapGPUHit) String() string {
	if g.Frac <= 0 {
		return "none"
	}
	return "frac=" + strconv.FormatFloat(g.Frac, 'g', -1, 64)
}

// ParseRejcapGPUHit parses --gpu-hit-model: "none" or "frac=F", 0 <= F < 1.
func ParseRejcapGPUHit(s string) (RejcapGPUHit, error) {
	s = strings.TrimSpace(s)
	if s == "" || s == "none" {
		return RejcapGPUHit{}, nil
	}
	if v, ok := strings.CutPrefix(s, "frac="); ok {
		f, err := strconv.ParseFloat(v, 64)
		if err == nil && f >= 0 && f < 1 {
			return RejcapGPUHit{Frac: f}, nil
		}
	}
	return RejcapGPUHit{}, fmt.Errorf("--gpu-hit-model %q: want none or frac=F with 0 <= F < 1", s)
}

// ParseRejcapTokens parses a token count with an optional k (x1024) or m
// (x1024^2) suffix: caps and chunks are KV sizes, so binary units.
func ParseRejcapTokens(s string) (int64, error) {
	t := strings.ToLower(strings.TrimSpace(s))
	mult := int64(1)
	if v, ok := strings.CutSuffix(t, "k"); ok {
		t, mult = v, 1<<10
	} else if v, ok := strings.CutSuffix(t, "m"); ok {
		t, mult = v, 1<<20
	}
	n, err := strconv.ParseInt(t, 10, 64)
	if err != nil || n <= 0 {
		return 0, fmt.Errorf("token count %q: want a positive integer, optional k or m suffix", s)
	}
	return n * mult, nil
}

// RejcapCapStat is the load one cap rejects.
type RejcapCapStat struct {
	Cap      int64 `json:"cap"`
	Rejected int   `json:"rejected"`
	// RejectedPct is the share of requests rejected (tail > cap).
	RejectedPct float64 `json:"rejected_pct"`
	// RejectedTail is the uncached tokens those requests carry to prefill,
	// and RejectedTailPct their share of all uncached tokens.
	RejectedTail    int64   `json:"rejected_tail_tokens"`
	RejectedTailPct float64 `json:"rejected_tail_pct"`
}

// RejcapRow aggregates the requests of one time bucket (or all of them).
type RejcapRow struct {
	// StartS is the bucket's start in seconds from the timeline start; -1
	// on the overall row.
	StartS     float64         `json:"start_s"`
	Requests   int             `json:"requests"`
	Cold       int             `json:"cold"`
	ColdPct    float64         `json:"cold_pct"`
	Prompt     int64           `json:"prompt_tokens"`
	Tail       int64           `json:"tail_tokens"`
	Caps       []RejcapCapStat `json:"caps"`
	rejected   []int
	rejectTail []int64
}

// RejcapHistBin is one log2 bin of the tail-length histogram: tails in
// [Lo, Hi), or exactly 0 for the first bin.
type RejcapHistBin struct {
	Lo          int64   `json:"lo"`
	Hi          int64   `json:"hi"`
	Requests    int     `json:"requests"`
	RequestsPct float64 `json:"requests_pct"`
	Tail        int64   `json:"tail_tokens"`
	TailPct     float64 `json:"tail_pct"`
}

// RejcapReport is the analysis of one input.
type RejcapReport struct {
	Source      string          `json:"source"`
	Timeline    string          `json:"timeline"`
	Chunk       int64           `json:"chunk"`
	GPUHitModel string          `json:"gpu_hit_model"`
	BucketS     float64         `json:"bucket_s"`
	Overall     RejcapRow       `json:"overall"`
	Buckets     []RejcapRow     `json:"buckets"`
	Hist        []RejcapHistBin `json:"tail_histogram"`
}

func (r *RejcapRow) add(t RejcapTurn, caps []int64) {
	if r.rejected == nil {
		r.rejected, r.rejectTail = make([]int, len(caps)), make([]int64, len(caps))
	}
	r.Requests++
	r.Prompt += t.Prompt
	r.Tail += t.Tail
	if t.Cold {
		r.Cold++
	}
	for i, c := range caps {
		if t.Tail > c {
			r.rejected[i]++
			r.rejectTail[i] += t.Tail
		}
	}
}

func pct(a, b float64) float64 {
	if b <= 0 {
		return 0
	}
	return 100 * a / b
}

func (r *RejcapRow) finish(caps []int64) {
	r.ColdPct = pct(float64(r.Cold), float64(r.Requests))
	r.Caps = make([]RejcapCapStat, len(caps))
	for i, c := range caps {
		var n int
		var tail int64
		if r.rejected != nil {
			n, tail = r.rejected[i], r.rejectTail[i]
		}
		r.Caps[i] = RejcapCapStat{Cap: c, Rejected: n, RejectedPct: pct(float64(n), float64(r.Requests)),
			RejectedTail: tail, RejectedTailPct: pct(float64(tail), float64(r.Tail))}
	}
}

// AnalyzeRejcap aggregates turns overall, per bucket (0: none) and into the
// tail histogram. Turns past maxElapsed (0: no limit) are left out.
func AnalyzeRejcap(turns []RejcapTurn, caps []int64, bucket, maxElapsed time.Duration) (overall RejcapRow, buckets []RejcapRow, hist []RejcapHistBin) {
	byBucket := map[int64]*RejcapRow{}
	bins := map[int]*RejcapHistBin{}
	for _, t := range turns {
		if maxElapsed > 0 && t.AtMs > maxElapsed.Milliseconds() {
			continue
		}
		overall.add(t, caps)
		if bucket > 0 {
			b := t.AtMs / bucket.Milliseconds()
			if byBucket[b] == nil {
				byBucket[b] = &RejcapRow{StartS: float64(b) * bucket.Seconds()}
			}
			byBucket[b].add(t, caps)
		}
		k := bits.Len64(uint64(max(t.Tail, 0))) // 0 for a zero tail, else floor(log2)+1
		if bins[k] == nil {
			bins[k] = &RejcapHistBin{}
			if k > 0 {
				bins[k].Lo, bins[k].Hi = 1<<(k-1), 1<<k
			}
		}
		bins[k].Requests++
		bins[k].Tail += t.Tail
	}
	overall.StartS = -1
	overall.finish(caps)
	keys := make([]int64, 0, len(byBucket))
	for k := range byBucket {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(a, b int) bool { return keys[a] < keys[b] })
	for _, k := range keys {
		byBucket[k].finish(caps)
		buckets = append(buckets, *byBucket[k])
	}
	ks := make([]int, 0, len(bins))
	for k := range bins {
		ks = append(ks, k)
	}
	sort.Ints(ks)
	for _, k := range ks {
		b := bins[k]
		b.RequestsPct = pct(float64(b.Requests), float64(overall.Requests))
		b.TailPct = pct(float64(b.Tail), float64(overall.Tail))
		hist = append(hist, *b)
	}
	return overall, buckets, hist
}

// How a request-data record gives its prompt: RejcapPromptServer is
// input_tokens + cached_tokens, the whole prompt the server saw;
// RejcapPromptUncached is input_tokens alone, only what the measured run's
// server computed after its own cache hits.
const (
	RejcapPromptServer   = "server"
	RejcapPromptUncached = "uncached"
)

// FindRequestDataFiles resolves --save-request-data output: a .jsonl file as
// is, or every *.jsonl below a directory (kvlab writes them into timestamped
// subdirectories), sorted.
func FindRequestDataFiles(path string) ([]string, error) {
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !st.IsDir() {
		return []string{path}, nil
	}
	var files []string
	err = filepath.WalkDir(path, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if !d.IsDir() && strings.HasSuffix(d.Name(), ".jsonl") {
			files = append(files, p)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("no .jsonl files under %s", path)
	}
	sort.Strings(files)
	return files, nil
}

// RejcapRequestDataTurns reads one --save-request-data JSONL into turns. A
// conversation is a series_guid (one replay instance), its turns ordered by
// start_time; the timeline starts at the first kept request. Errored requests
// and those with no reported prompt are left out.
func RejcapRequestDataTurns(path, promptMode string, chunk int64, gpu RejcapGPUHit) ([]RejcapTurn, error) {
	c, err := readJSONLContents(path)
	if err != nil {
		return nil, err
	}
	type row struct {
		t      time.Time
		guid   string
		turn   int
		prompt int64
	}
	rows := make([]row, 0, len(c.records))
	for _, r := range c.records {
		p := int64(r.InputTokens)
		if promptMode != RejcapPromptUncached {
			p += int64(r.CachedTokens)
		}
		if r.IsError || p <= 0 {
			continue
		}
		rows = append(rows, row{r.StartTime, r.SeriesGUID, r.Turn, p})
	}
	if len(rows) == 0 {
		return nil, fmt.Errorf("%s: no successful requests with usage", path)
	}
	sort.SliceStable(rows, func(a, b int) bool {
		if !rows[a].t.Equal(rows[b].t) {
			return rows[a].t.Before(rows[b].t)
		}
		if rows[a].guid != rows[b].guid {
			return rows[a].guid < rows[b].guid
		}
		return rows[a].turn < rows[b].turn
	})
	t0 := rows[0].t
	prev := map[string]int64{}
	out := make([]RejcapTurn, len(rows))
	for i, r := range rows {
		p, seen := prev[r.guid]
		prev[r.guid] = r.prompt
		tail := r.prompt - RejcapCached(p, r.prompt, chunk, !seen)
		out[i] = RejcapTurn{AtMs: r.t.Sub(t0).Milliseconds(), Prompt: r.prompt, Tail: gpu.apply(tail), Cold: !seen}
	}
	return out, nil
}

// RejcapReplayTurns computes a replay session's turns, indexed [instance][turn]
// as in the file. A conversation is one instance. Each prompt is the captured
// input_tokens times tokenScale. A request the benchmark replay does not send
// (no captured usage: --replay-skip-no-usage, --replay-no-usage-keep-max-tokens)
// gets Prompt 0 and is no turn of its conversation. AtMs is the request's
// captured timestamp in unix ms, 0 where it does not parse.
func RejcapReplayTurns(s *RouterReplaySession, tokenScale float64, chunk int64, gpu RejcapGPUHit, sendNoUsage bool, keepMaxTokens int) [][]RejcapTurn {
	cfg := AutoBenchmarkConfig{ReplaySendNoUsage: sendNoUsage, ReplayNoUsageKeepMaxTokens: keepMaxTokens}
	out := make([][]RejcapTurn, len(s.Instances))
	for i, in := range s.Instances {
		out[i] = make([]RejcapTurn, len(in.Requests))
		var prev int64
		first := true
		for j, r := range in.Requests {
			p := int64(math.Round(float64(r.InputTokens) * tokenScale))
			if skipNoUsage(cfg, r) || p <= 0 {
				continue
			}
			var at int64
			if ts, err := time.Parse(time.RFC3339Nano, r.Ts); err == nil {
				at = ts.UnixMilli()
			}
			tail := p - RejcapCached(prev, p, chunk, first)
			out[i][j] = RejcapTurn{AtMs: at, Prompt: p, Tail: gpu.apply(tail), Cold: first}
			prev, first = p, false
		}
	}
	return out
}
