package cli

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
	"sync"
	"text/tabwriter"
	"time"

	"github.com/weka/kvlab/benchmark"
)

// ReplayCommands groups the `replay` subcommand tree: offline analysis of a
// replay workload.
type ReplayCommands struct {
	Analyze ReplayAnalyzeCommand `command:"analyze" description:"Estimate how a P/D decode-first reject cap splits load between decode and prefill nodes"`
}

func (r *ReplayCommands) Init() {}

// ReplayAnalyzeCommand estimates, offline, the load a decode-first reject cap
// sends to prefill: a decode node serves a request only if its uncached tail
// is at most the cap, and rejects (503) the rest to the prefill pool.
type ReplayAnalyzeCommand struct {
	RejectCap   string `long:"reject-cap" default:"16k,32k,64k,128k" description:"Comma-separated caps on the uncached tail a decode node serves; k = 1024 tokens"`
	Chunk       string `long:"chunk" default:"1024" description:"KV chunk the cached prefix aligns down to (16 blocks/file x 64 = 1024); k = 1024 tokens"`
	Realtime    bool   `long:"realtime" description:"Replay input: bucket on the real-time replay's clock (--series slots playing think-paced sessions, as router analyze-dataset models them) instead of the captured timestamps"`
	Bucket      string `long:"bucket" default:"5m" description:"Time bucket of the per-bucket table (units s, m, h, d); 0 for the overall figures only"`
	MaxElapsed  string `long:"max-elapsed" description:"Analyse only the first span of the timeline (e.g. 35m); default all of it"`
	GPUHitModel string `long:"gpu-hit-model" default:"none" description:"none: the tail is the prompt past the previous turn's chunk-aligned prompt. frac=F: F of every such tail is assumed found in the decode node's own GPU prefix cache anyway (prefixes shared across conversations), so only the rest counts against the cap"`
	JSON        bool   `long:"json" description:"Print the reports as JSON"`

	RequestData   string  `long:"request-data" description:"A --save-request-data output: a .jsonl file, or a directory searched for *.jsonl (one report per file). Each series_guid is a conversation, ordered by start_time, bucketed on start_time"`
	PromptTokens  string  `long:"prompt-tokens" choice:"server" choice:"uncached" default:"server" description:"Request data: a request's prompt is input_tokens + cached_tokens (server, the whole prompt) or input_tokens alone (uncached: what the measured run computed after its own cache hits)"`
	ReplayFile    string  `long:"router-replay-file" description:"Replay file to analyse (default /kvlab/replay.jsonl when --request-data is not given). Each instance is a conversation"`
	TokenScale    float64 `long:"token-scale" default:"1" description:"Replay: multiply captured prompt tokens by this. A benchmark replay calibrates --replay-token-scale so the server counts each prompt at its captured tokens, so 1 is what a calibrated run serves"`
	SkipNoUsage   string  `long:"replay-skip-no-usage" choice:"true" choice:"false" default:"true" description:"Replay: leave out requests the benchmark does not send for lack of captured usage, as benchmark --replay-skip-no-usage"`
	NoUsageKeep   int     `long:"replay-no-usage-keep-max-tokens" default:"64" description:"Replay: as benchmark --replay-no-usage-keep-max-tokens (no-usage requests with max_tokens <= N are still sent)"`
	Series        int     `long:"series" default:"256" description:"--realtime: fixed slot count, each playing one session at a time"`
	ResponseScale float64 `long:"response-scale" default:"1" description:"--realtime: each request runs for its captured total_ms times this"`
	Strategy      string  `long:"replay-selection-strategy" choice:"reverse-from-end" choice:"beginning" choice:"random" default:"reverse-from-end" description:"--realtime: session order per lap"`
	Horizon       string  `long:"horizon" default:"2h" description:"--realtime: how long to simulate"`
}

func (c *ReplayAnalyzeCommand) Execute(args []string) error {
	caps, err := parseRejcapList(c.RejectCap)
	if err != nil {
		return fmt.Errorf("--reject-cap: %w", err)
	}
	chunk, err := benchmark.ParseRejcapTokens(c.Chunk)
	if err != nil {
		return fmt.Errorf("--chunk: %w", err)
	}
	gpu, err := benchmark.ParseRejcapGPUHit(c.GPUHitModel)
	if err != nil {
		return err
	}
	bucket, err := optionalSpan("bucket", c.Bucket)
	if err != nil {
		return err
	}
	maxElapsed, err := optionalSpan("max-elapsed", c.MaxElapsed)
	if err != nil {
		return err
	}
	if c.TokenScale <= 0 || c.ResponseScale <= 0 {
		return fmt.Errorf("--token-scale and --response-scale must be positive")
	}
	replay := c.ReplayFile
	if replay == "" && c.RequestData == "" {
		replay = "/kvlab/replay.jsonl"
	}

	type input struct{ source, timeline string }
	var reports []benchmark.RejcapReport
	add := func(in input, turns []benchmark.RejcapTurn) {
		rep := benchmark.RejcapReport{Source: in.source, Timeline: in.timeline, Chunk: chunk, GPUHitModel: gpu.String(), BucketS: bucket.Seconds()}
		rep.Overall, rep.Buckets, rep.Hist = benchmark.AnalyzeRejcap(turns, caps, bucket, maxElapsed)
		reports = append(reports, rep)
	}
	if c.RequestData != "" {
		files, err := benchmark.FindRequestDataFiles(c.RequestData)
		if err != nil {
			return fmt.Errorf("--request-data: %w", err)
		}
		for _, f := range files {
			turns, err := benchmark.RejcapRequestDataTurns(f, c.PromptTokens, chunk, gpu)
			if err != nil {
				return err
			}
			add(input{f, "request start_time, prompt " + c.PromptTokens}, turns)
		}
	}
	if replay != "" {
		turns, timeline, err := c.replayTurns(replay, chunk, gpu)
		if err != nil {
			return err
		}
		add(input{replay, timeline}, turns)
	}

	if c.JSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(reports)
	}
	for i, rep := range reports {
		if i > 0 {
			fmt.Println()
		}
		printRejcapReport(os.Stdout, rep)
	}
	return nil
}

// replayTurns reads the replay file's turns on the captured clock, or with
// --realtime on the simulated real-time run's clock.
func (c *ReplayAnalyzeCommand) replayTurns(path string, chunk int64, gpu benchmark.RejcapGPUHit) ([]benchmark.RejcapTurn, string, error) {
	type sess struct {
		turns [][]benchmark.RejcapTurn
		ds    benchmark.DatasetSession
	}
	var (
		mu     sync.Mutex
		out    = map[int]sess{}
		thinks int
	)
	n, err := parseLightSessions(path, func(idx int, l *datasetLightSession) {
		rs := l.toReplay()
		s := sess{turns: benchmark.RejcapReplayTurns(rs, c.TokenScale, chunk, gpu, c.SkipNoUsage == "false", c.NoUsageKeep)}
		withThink := 0
		if c.Realtime {
			s.ds = benchmark.BuildDatasetSession(rs, c.ResponseScale)
			for _, in := range rs.Instances {
				for _, r := range in.Requests {
					if r.ThinkMs != nil {
						withThink++
					}
				}
			}
		}
		mu.Lock()
		out[idx] = s
		thinks += withThink
		mu.Unlock()
	})
	if err != nil {
		return nil, "", err
	}
	if n == 0 {
		return nil, "", fmt.Errorf("%s: no sessions", path)
	}

	var turns []benchmark.RejcapTurn
	if !c.Realtime {
		t0 := int64(math.MaxInt64)
		for i := range n {
			for _, in := range out[i].turns {
				for _, t := range in {
					if t.Prompt > 0 && t.AtMs > 0 {
						t0 = min(t0, t.AtMs)
						turns = append(turns, t)
					}
				}
			}
		}
		for k := range turns {
			turns[k].AtMs -= t0
		}
		return turns, "captured timestamps", nil
	}

	if thinks == 0 {
		return nil, "", fmt.Errorf("%s has no think_ms: real-time think pacing cannot be modelled (regenerate it with 'kvlab router replay-prepare')", path)
	}
	horizon, err := parseSpan("horizon", c.Horizon)
	if err != nil {
		return nil, "", err
	}
	sessions := make([]benchmark.DatasetSession, n)
	index := make(map[*benchmark.DatasetSession]int, n)
	for i := range n {
		sessions[i] = out[i].ds
		index[&sessions[i]] = i
	}
	cfg := benchmark.DatasetSimConfig{
		Strategy:    c.Strategy,
		Series:      c.Series,
		Horizon:     horizon,
		SampleEvery: horizon,
		OnStart: func(s *benchmark.DatasetSession, k int, atMs int64) {
			r := s.Requests[k]
			t := out[index[s]].turns[r.Inst][r.Turn]
			if t.Prompt > 0 {
				t.AtMs = atMs
				turns = append(turns, t)
			}
		},
	}
	if _, err := benchmark.SimulateDataset(sessions, cfg); err != nil {
		return nil, "", err
	}
	return turns, fmt.Sprintf("real-time replay: %d slots, %s, response x%g, %s", c.Series, c.Strategy, c.ResponseScale, c.Horizon), nil
}

func parseRejcapList(s string) ([]int64, error) {
	var out []int64
	for _, f := range strings.Split(s, ",") {
		if strings.TrimSpace(f) == "" {
			continue
		}
		v, err := benchmark.ParseRejcapTokens(f)
		if err != nil {
			return nil, err
		}
		out = append(out, v)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no caps in %q", s)
	}
	return out, nil
}

// optionalSpan parses a duration flag where empty or 0 means none.
func optionalSpan(name, v string) (time.Duration, error) {
	if v = strings.TrimSpace(v); v == "" || v == "0" {
		return 0, nil
	}
	return parseSpan(name, v)
}

func fmtTokK(v int64) string {
	if v%(1<<10) == 0 {
		return fmt.Sprintf("%dk", v>>10)
	}
	return fmt.Sprintf("%d", v)
}

func printRejcapReport(w io.Writer, rep benchmark.RejcapReport) {
	o := rep.Overall
	fmt.Fprintf(w, "source:   %s\ntimeline: %s\nmodel:    cached prefix = previous turn's prompt aligned down to %d; first turn cold; gpu-hit %s\n",
		rep.Source, rep.Timeline, rep.Chunk, rep.GPUHitModel)
	fmt.Fprintf(w, "requests: %d   cold first turns: %d (%.1f%%)   prompt %.1fM   uncached %.1fM (%.1f%% of prompt)\n\n",
		o.Requests, o.Cold, o.ColdPct, float64(o.Prompt)/1e6, float64(o.Tail)/1e6, 100*float64(o.Tail)/math.Max(float64(o.Prompt), 1))

	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "cap\trejected\treq%\tuncached M\tuncached%\t")
	for _, c := range o.Caps {
		fmt.Fprintf(tw, "%s\t%d\t%.1f\t%.1f\t%.1f\t\n", fmtTokK(c.Cap), c.Rejected, c.RejectedPct, float64(c.RejectedTail)/1e6, c.RejectedTailPct)
	}
	tw.Flush()

	if len(rep.Buckets) > 0 {
		fmt.Fprintln(w, "\nper bucket: rejected req% / uncached-token%")
		tw = tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
		hdr := "bucket\treqs\tcold%\tprompt M\tuncached M\t"
		for _, c := range o.Caps {
			hdr += ">" + fmtTokK(c.Cap) + "\t"
		}
		fmt.Fprintln(tw, hdr)
		row := func(label string, r benchmark.RejcapRow) {
			line := fmt.Sprintf("%s\t%d\t%.1f\t%.1f\t%.1f\t", label, r.Requests, r.ColdPct, float64(r.Prompt)/1e6, float64(r.Tail)/1e6)
			for _, c := range r.Caps {
				line += fmt.Sprintf("%.1f / %.1f\t", c.RejectedPct, c.RejectedTailPct)
			}
			fmt.Fprintln(tw, line)
		}
		b := time.Duration(rep.BucketS * float64(time.Second))
		for _, r := range rep.Buckets {
			s := time.Duration(r.StartS * float64(time.Second))
			row(fmtSpan(s)+"-"+fmtSpan(s+b), r)
		}
		row("all", o)
		tw.Flush()
	}

	fmt.Fprintln(w, "\nuncached tail histogram")
	tw = tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "tail\treqs\treq%\tuncached M\tuncached%\t")
	for _, h := range rep.Hist {
		label := "0"
		if h.Hi > 0 {
			label = fmt.Sprintf("[%s,%s)", fmtTokK(h.Lo), fmtTokK(h.Hi))
			if h.Lo < 1024 {
				label = fmt.Sprintf("[%d,%d)", h.Lo, h.Hi)
			}
		}
		fmt.Fprintf(tw, "%s\t%d\t%.1f\t%.1f\t%.1f\t\n", label, h.Requests, h.RequestsPct, float64(h.Tail)/1e6, h.TailPct)
	}
	tw.Flush()
}
