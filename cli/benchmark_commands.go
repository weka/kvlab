package cli

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/weka/kvlab/benchmark"
	"github.com/weka/kvlab/config"
	"github.com/weka/kvlab/llm"
)

const defaultBenchmarkQuestion = "summarize in three words first 3%, last 3%, and middle 20%, clearly separate this three parts in response"

func parseTokenSize(s string) (int, error) {
	s = strings.TrimSpace(strings.ToLower(s))
	if s == "" || s == "0" {
		return 0, nil
	}
	multiplier := 1
	if strings.HasSuffix(s, "k") {
		multiplier = 1000
		s = s[:len(s)-1]
	} else if strings.HasSuffix(s, "m") {
		multiplier = 1000000
		s = s[:len(s)-1]
	}
	n, err := strconv.Atoi(s)
	if err != nil {
		return 0, fmt.Errorf("invalid token size %q: %w", s, err)
	}
	return n * multiplier, nil
}

// parseSeriesIndices parses a comma-separated list of non-negative integers
// (e.g. "3,7,42") into a set. Returns an error if any value is invalid or
// negative.
func parseSeriesIndices(s string) (map[int]bool, error) {
	result := map[int]bool{}
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		n, err := strconv.Atoi(part)
		if err != nil {
			return nil, fmt.Errorf("non-integer value %q in comma list", part)
		}
		if n < 0 {
			return nil, fmt.Errorf("negative index %d is not allowed", n)
		}
		result[n] = true
	}
	if len(result) == 0 {
		return nil, fmt.Errorf("empty index list")
	}
	return result, nil
}

// parseSeriesRange parses an inclusive range expression "A-B" (both 0-based)
// into a set of indices. A must be <= B; both must be non-negative.
func parseSeriesRange(s string) (map[int]bool, error) {
	s = strings.TrimSpace(s)
	parts := strings.SplitN(s, "-", 2)
	if len(parts) != 2 {
		return nil, fmt.Errorf("expected format A-B (e.g. 0-50), got %q", s)
	}
	lo, err := strconv.Atoi(strings.TrimSpace(parts[0]))
	if err != nil {
		return nil, fmt.Errorf("invalid lower bound %q: %w", parts[0], err)
	}
	hi, err := strconv.Atoi(strings.TrimSpace(parts[1]))
	if err != nil {
		return nil, fmt.Errorf("invalid upper bound %q: %w", parts[1], err)
	}
	if lo < 0 || hi < 0 {
		return nil, fmt.Errorf("range bounds must be non-negative, got %d-%d", lo, hi)
	}
	if lo > hi {
		return nil, fmt.Errorf("lower bound %d must be <= upper bound %d", lo, hi)
	}
	result := make(map[int]bool, hi-lo+1)
	for i := lo; i <= hi; i++ {
		result[i] = true
	}
	return result, nil
}

// BenchmarkAutoCommand implements the benchmark auto subcommand
type BenchmarkAutoCommand struct {
	*BenchmarkAutoOptions
}

func (c *BenchmarkAutoCommand) Execute(args []string) error {
	if err := runPreExecute(context.Background()); err != nil {
		return err
	}

	// Resolve models: --model (repeatable) and --models (repeatable) are
	// aliases, merged. Earlier versions had --model as a singular string,
	// which silently dropped all but the last value when callers passed
	// --model multiple times.
	models := append([]string{}, c.Models...)
	models = append(models, c.Model...)
	if len(models) == 0 {
		return fmt.Errorf("at least one model must be specified via --model or --models")
	}

	// Shorthand: a bare http(s) URL is promoted to a dynamic/ spec with
	// type=openai_vllm so users can write --model http://host:port/v1 without
	// repeating the dynamic/type boilerplate every time.
	for i, m := range models {
		models[i] = llm.NormalizeModelSpec(m)
	}

	// Validate each model
	for _, m := range models {
		if err := llm.ValidateModel(m); err != nil {
			return fmt.Errorf("invalid model %s: %w", m, err)
		}
	}

	if config.Config.GlobalModelOverride != "" {
		return fmt.Errorf("--global-model-override cannot be used with benchmark auto; specify model via --model or --models flag")
	}

	c.applyRealtimeDefaults()
	if err := c.resolveVerify(); err != nil {
		return err
	}

	// --series is a shortcut for --start-series=N --max-series=N; enforce mutual exclusivity
	startSeries := c.StartSeries
	maxSeries := c.MaxSeries
	if c.Series > 0 {
		if c.StartSeries > 0 || c.MaxSeries > 0 {
			return fmt.Errorf("--series is mutually exclusive with --start-series and --max-series")
		}
		startSeries = c.Series
		maxSeries = c.Series
	}

	// Validate --hot-series-concurrency.
	if c.HotSeriesConcurrency < 0 {
		return fmt.Errorf("--hot-series-concurrency must be >= 0, got %d", c.HotSeriesConcurrency)
	}
	if c.HotSeriesConcurrency > 0 && startSeries > 0 && c.HotSeriesConcurrency > startSeries {
		return fmt.Errorf("--hot-series-concurrency (%d) must be <= --series/--start-series (%d)", c.HotSeriesConcurrency, startSeries)
	}

	// Determine question
	question := c.Args.Question
	if question == "" {
		question = defaultBenchmarkQuestion
	}

	// Apply profile defaults (only for fields still at their zero/default value)
	const defaultAutoTokens = 100000
	if c.Profile == "agentic" {
		if c.Step == "" {
			c.Step = "3k"
		}
		if c.SharedPrefixPerSeries == 0 {
			c.SharedPrefixPerSeries = 4
		}
		if c.GlobalCacheHitRateTarget == 0 {
			c.GlobalCacheHitRateTarget = 0.95
		}
		if c.Tokens == defaultAutoTokens {
			c.Tokens = 200000
		}
		if c.MaxOutputTokens == 0 {
			c.MaxOutputTokens = 32000
		}
		if !c.ExhaustSessions {
			c.ExhaustSessions = true
		}
	} else if c.Profile != "" {
		return fmt.Errorf("unknown profile %q (supported: agentic)", c.Profile)
	}

	if c.ExhaustSessions && (c.Step == "" || c.Step == "0") {
		return fmt.Errorf("--exhaust-sessions requires --step (directly or via --profile=agentic)")
	}

	// Replay defaults: conversations carry real tool-using assistant turns, so
	// give the model room to respond fully. Manual --max-output-tokens still wins.
	if c.FromDataset != "" && c.MaxOutputTokens == 0 {
		c.MaxOutputTokens = 32000
	}

	// Replay series-count defaults: in replay mode, --replay-series N defines
	// the total work. Unless the user explicitly set --start-series / --max-series
	// (or the --series shortcut), pin both to N so all N conversations can be
	// in flight at once — concurrency is bounded by --concurrency anyway, so
	// extra series slots just wait idle on the gate. Saves the user from
	// repeating the number three times.
	if c.FromDataset != "" && c.ReplaySeries > 0 && c.Series == 0 && c.AdmitEvery <= 0 {
		if startSeries <= 0 {
			startSeries = c.ReplaySeries
		}
		if maxSeries <= 0 {
			maxSeries = c.ReplaySeries
		}
	}

	ctx := context.Background()
	ctx, shutdown, err := config.Init(ctx, "benchmark_auto")
	if err != nil {
		return fmt.Errorf("failed to initialize config: %w", err)
	}
	defer func() {
		_ = shutdown(ctx)
	}()

	// Parse optional timeout
	var timeout time.Duration
	if c.Timeout != "" {
		timeout, err = time.ParseDuration(c.Timeout)
		if err != nil {
			return fmt.Errorf("invalid timeout duration: %w", err)
		}
		fmt.Printf("Timeout: %v\n", timeout)
	}

	// Resolve documentation source
	var autoDocsContent string
	autoDocsDir := c.DocsDir
	if autoDocsDir == "" {
		content, err := benchmark.GetEmbeddedDocs(c.Tokens)
		if err != nil {
			return fmt.Errorf("failed to get embedded docs: %w", err)
		}
		autoDocsContent = content
		autoDocsDir = "(embedded)"
	}

	cfg := benchmark.AutoBenchmarkConfig{
		DocsDir:                       autoDocsDir,
		DocsContent:                   autoDocsContent,
		CorpusASCII:                   flagOn(c.CorpusASCII),
		Models:                        models,
		Question:                      question,
		Timeout:                       timeout,
		MaxSeries:                     maxSeries,
		StartSeries:                   startSeries,
		MaxConcurrency:                c.MaxConcurrency,
		CacheTarget:                   c.CacheTarget,
		CacheWindowSize:               c.CacheWindowSize,
		TTFTDegradationFactor:         c.TTFTDegradationFactor,
		TTFTHitThreshold:              c.TTFTHitThreshold,
		Concurrency:                   c.Concurrency,
		VerboseCache:                  c.VerboseCache,
		PrintResponses:                c.PrintResponses,
		SaveRequestDataDir:            c.SaveRequestData,
		Timeline:                      c.Timeline,
		LivePort:                      c.LivePort,
		LiveBind:                      c.LiveBind,
		LiveMaxRequests:               c.LiveMaxRequests,
		ErrorRateLimit:                c.ErrorRateLimit,
		MaxConsecutiveFailures:        c.MaxConsecutiveFailures,
		MaxTotalErrors:                c.MaxTotalErrors,
		Total:                         c.Total,
		Tokens:                        c.Tokens,
		HotSeriesConcurrency:          c.HotSeriesConcurrency,
		EndpointOverloadThreshold:     c.EndpointOverloadThreshold,
		SharedPrefixPerSeries:         c.SharedPrefixPerSeries,
		GlobalCacheHitRateTarget:      c.GlobalCacheHitRateTarget,
		MaxOutputTokens:               c.MaxOutputTokens,
		ExhaustSessions:               c.ExhaustSessions,
		FromDataset:                   c.FromDataset,
		ReplaySeries:                  c.ReplaySeries,
		ReplayMaxRequestsPerSession:   c.ReplayMaxRequestsPerSession,
		LimitContext:                  c.LimitContext,
		ReplayCharsPerToken:           c.ReplayCharsPerToken,
		ReplayTokenScale:              c.ReplayTokenScale,
		ReplaySystemFirst:             c.ReplaySystemFirst,
		ReplayDropLateSystem:          c.ReplayDropLateSystem,
		VLLMMetricsURLs:               c.VLLMMetricsURLs,
		SGLangMetricsURLs:             c.SGLangMetricsURLs,
		TTFTLimitStat:                 c.TTFTLimitStat,
		ReplayReuseSessions:           c.ReuseSessions(),
		ReplaySendNoUsage:             !flagOn(c.ReplaySkipNoUsage),
		ReplayNoUsageKeepMaxTokens:    c.ReplayNoUsageKeepMaxTokens,
		ReplayStrategy:                c.ReplayStrategy,
		ReplayFrom:                    c.ReplayFrom,
		ReplayAllowUnderfill:          c.ReplayAllowUnderfill,
		ReplayRealtime:                c.ReplayRealtime,
		ReplayTiming:                  c.ReplayTiming,
		AdmitEvery:                    c.AdmitEvery,
		AdmitCount:                    c.AdmitCount,
		TTFTLimit:                     c.TTFTLimit,
		TTFTRetire:                    c.ReplayRealtime && c.Retire(),
		DecodeRateMin:                 c.DecodeRateMin,
		DecodeRateWindow:              c.DecodeRateWindow,
		TTFTRetireMargin:              c.TTFTRetireMargin,
		TTFTWindow:                    c.TTFTWindowDur,
		ReplaySkipIdle:                c.ReplaySkipIdle,
		ReplayNoStamp:                 c.ReplayNoStamp,
		NoStream:                      c.NoStream,
		AbortOnCollapse:               c.AbortOnCollapse,
		ReplayStopAtLowConcurrency:    c.ReplayStopAtLowConcurrency,
		Verify:                        c.Verify,
		VerifyContinueOnContamination: c.VerifyContinueOnContamination,
		DumpDir:                       c.DumpDir,
		DumpLimit:                     c.DumpLimit,
		DumpGarbage:                   flagOn(c.DumpGarbage),
		DumpGarbageDir:                c.DumpGarbageDir,
		ReproRepeat:                   c.ReproRepeat,
		ReproMax:                      c.ReproMax,
		ReproCapture:                  c.ReproCapture,
		ReproNoTokenIDs:               !flagOn(c.ReproTokenIDs),
		DumpMissDir:                   c.DumpMissDir,
		DumpMissSubstitutedOnly:       c.DumpMissSubstitutedOnly,
		Seed:                          c.Seed,
		RouterReplayFile:              c.RouterReplayFile,
		RouterReplayRoles:             c.RouterReplayRoles,
		ReplayOutputRatio:             c.ReplayOutputRatio,
		// Force-output (short continue-generating instruction + vLLM
		VerifyForceEOS:     c.VerifyForceEOS,
		DryRun:             c.DryRun,
		DryRunColdTPS:      c.DryRunColdTPS,
		DryRunWarmTPS:      c.DryRunWarmTPS,
		DryRunOutputTPS:    c.DryRunOutputTPS,
		CacheSimChunkBytes: c.CacheSimChunkBytes,
		FIFOGateOrder:      c.FIFOGateOrder(),
	}

	if c.FromDataset != "" && c.RouterReplayFile != "" {
		return fmt.Errorf("--from-dataset and --router-replay-file are mutually exclusive")
	}

	if err := c.validateVerify(); err != nil {
		return err
	}
	if err := c.validateVerifyForceEOS(); err != nil {
		return err
	}
	if err := c.validateDumpGarbage(); err != nil {
		return err
	}
	if c.DryRun && c.RouterReplayFile == "" {
		return fmt.Errorf("--dry-run requires --router-replay-file")
	}
	if err := c.validateRealtime(os.Stderr); err != nil {
		return err
	}
	if c.RouterReplayFile != "" && c.MaxOutputTokens != 0 {
		fmt.Fprintln(os.Stderr,
			"warning: --max-output-tokens overrides per-request budgets baked into the router replay file")
	}
	if c.ReplayOutputRatio < 0 {
		return fmt.Errorf("--replay-output-ratio must be >= 0, got %v", c.ReplayOutputRatio)
	}
	if c.ReplayOutputRatio > 0 && c.RouterReplayFile == "" {
		return fmt.Errorf("--replay-output-ratio requires --router-replay-file")
	}
	if err := c.validateLateSystem(); err != nil {
		return err
	}

	// Parse --replay-series-indices / --replay-series-range into a set of
	// 0-based session indices. Mutually exclusive with each other; both
	// require --router-replay-file.
	if c.RouterReplaySeriesIndices != "" && c.RouterReplaySeriesRange != "" {
		return fmt.Errorf("--replay-series-indices and --replay-series-range are mutually exclusive")
	}
	if c.RouterReplaySeriesIndices != "" || c.RouterReplaySeriesRange != "" {
		if c.RouterReplayFile == "" {
			return fmt.Errorf("--replay-series-indices/--replay-series-range require --router-replay-file")
		}
	}
	if c.RouterReplaySeriesIndices != "" {
		indices, err := parseSeriesIndices(c.RouterReplaySeriesIndices)
		if err != nil {
			return fmt.Errorf("invalid --replay-series-indices: %w", err)
		}
		cfg.RouterReplaySeriesIndices = indices
	}
	if c.RouterReplaySeriesRange != "" {
		indices, err := parseSeriesRange(c.RouterReplaySeriesRange)
		if err != nil {
			return fmt.Errorf("invalid --replay-series-range: %w", err)
		}
		cfg.RouterReplaySeriesIndices = indices
	}

	if c.Step != "" && c.Step != "0" {
		stepTokens, err := parseTokenSize(c.Step)
		if err != nil {
			return fmt.Errorf("invalid --step: %w", err)
		}
		cfg.Step = stepTokens
	}

	if c.StepStartingTokens != "" && c.StepStartingTokens != "0" {
		startTokens, err := parseTokenSize(c.StepStartingTokens)
		if err != nil {
			return fmt.Errorf("invalid --step-starting-tokens: %w", err)
		}
		cfg.StepStartingTokens = startTokens
	}

	if c.RequestTimeout != "" {
		d, err := time.ParseDuration(c.RequestTimeout)
		if err != nil {
			return fmt.Errorf("invalid --request-timeout: %w", err)
		}
		cfg.RequestTimeout = d
	}
	for _, f := range []struct {
		name, v string
		dst     *time.Duration
	}{{"--ttft-timeout", c.TTFTTimeout, &cfg.TTFTTimeout}, {"--stream-idle-timeout", c.StreamIdleTimeout, &cfg.StreamIdleTimeout}} {
		if f.v == "" {
			continue
		}
		d, err := time.ParseDuration(f.v)
		if err != nil || d < 0 {
			return fmt.Errorf("invalid %s %q", f.name, f.v)
		}
		*f.dst = d
	}

	if c.PrintErrorsThreshold != "" && c.PrintErrorsThreshold != "0" {
		d, err := time.ParseDuration(c.PrintErrorsThreshold)
		if err != nil {
			return fmt.Errorf("invalid --print-errors-threshold: %w", err)
		}
		cfg.PrintErrorsThreshold = d
	}

	if c.DryRun {
		fmt.Fprintf(os.Stderr, "\n*** DRY RUN — no remote requests. Synthetic rates: cold=%d warm=%d output=%d tok/s ***\n\n",
			c.DryRunColdTPS, c.DryRunWarmTPS, c.DryRunOutputTPS)
	}

	return benchmark.RunAutoBenchmark(ctx, cfg)
}

// BenchmarkVisualizeCommand implements the benchmark visualize subcommand
type BenchmarkVisualizeCommand struct {
	*BenchmarkVisualizeOptions
}

func (c *BenchmarkVisualizeCommand) Execute(args []string) error {
	if err := runPreExecute(context.Background()); err != nil {
		return err
	}

	dir := c.Args.Dir
	maxElapsed, err := parseMaxElapsed(c.MaxElapsed)
	if err != nil {
		return err
	}
	generate := benchmark.GenerateVisualizationWithOverwrite
	if c.Timeline {
		generate = benchmark.GenerateVisualizationTimeline
	}
	htmlPath, err := generate(dir, c.Concurrency, maxElapsed, c.Overwrite)
	if err != nil {
		return fmt.Errorf("generate visualization: %w", err)
	}
	fmt.Printf("Visualization saved to: %s\n", htmlPath)
	return nil
}

// BenchmarkTimelineCommand implements the benchmark timeline subcommand: the
// request-timeline view on its own, as a standalone page.
type BenchmarkTimelineCommand struct {
	*BenchmarkTimelineOptions
}

func (c *BenchmarkTimelineCommand) Execute(args []string) error {
	if err := runPreExecute(context.Background()); err != nil {
		return err
	}
	maxElapsed, err := parseMaxElapsed(c.MaxElapsed)
	if err != nil {
		return err
	}
	out, err := benchmark.GenerateTimeline(c.Args.Dir, c.Output, maxElapsed)
	if err != nil {
		return fmt.Errorf("generate timeline: %w", err)
	}
	fmt.Printf("Timeline saved to: %s\n", out)
	return nil
}

// BenchmarkVisualizeMergeCommand implements the benchmark visualize-merge subcommand
type BenchmarkVisualizeMergeCommand struct {
	*BenchmarkVisualizeMergeOptions
}

func (c *BenchmarkVisualizeMergeCommand) Execute(args []string) error {
	if err := runPreExecute(context.Background()); err != nil {
		return err
	}

	dirs := c.Args.Dirs
	if len(dirs) == 0 {
		return fmt.Errorf("at least one directory argument is required")
	}

	if c.All {
		if len(dirs) != 1 {
			return fmt.Errorf("--all expects exactly one parent directory argument")
		}
		parent := dirs[0]
		entries, err := os.ReadDir(parent)
		if err != nil {
			return fmt.Errorf("read parent directory %s: %w", parent, err)
		}
		dirs = nil
		for _, e := range entries {
			if e.IsDir() && !strings.HasPrefix(e.Name(), "merged") {
				dirs = append(dirs, filepath.Join(parent, e.Name()))
			}
		}
		if len(dirs) == 0 {
			return fmt.Errorf("no subdirectories found in %s", parent)
		}
	}

	var labels []string
	if c.Labels != "" {
		for _, l := range strings.Split(c.Labels, ",") {
			labels = append(labels, strings.TrimSpace(l))
		}
		if len(labels) != len(dirs) {
			return fmt.Errorf("--labels count (%d) does not match directory count (%d)", len(labels), len(dirs))
		}
	}

	maxElapsed, err := parseMaxElapsed(c.MaxElapsed)
	if err != nil {
		return err
	}
	htmlPath, err := benchmark.GenerateVisualizationMergedTimeline(dirs, labels, c.Output, c.Concurrency, maxElapsed, c.Baseline, c.Overwrite, c.Timeline)
	if err != nil {
		return fmt.Errorf("generate merged visualization: %w", err)
	}
	fmt.Printf("Merged visualization saved to: %s\n", htmlPath)
	return nil
}

// parseMaxElapsed parses the --max-elapsed duration ("" = no truncation).
func parseMaxElapsed(s string) (time.Duration, error) {
	if s == "" {
		return 0, nil
	}
	d, err := time.ParseDuration(s)
	if err != nil {
		return 0, fmt.Errorf("invalid --max-elapsed %q (want a Go duration like 7h45m, 465m, or 27900s): %w", s, err)
	}
	if d <= 0 {
		return 0, fmt.Errorf("--max-elapsed must be positive, got %s", d)
	}
	return d, nil
}

// BenchmarkThroughputCommand implements the benchmark throughput subcommand
type BenchmarkThroughputCommand struct {
	*BenchmarkThroughputOptions
}

func (c *BenchmarkThroughputCommand) Execute(args []string) error {
	if err := runPreExecute(context.Background()); err != nil {
		return err
	}

	for _, model := range c.Models {
		if err := llm.ValidateModel(model); err != nil {
			return fmt.Errorf("invalid model %s: %w", model, err)
		}
	}

	if config.Config.GlobalModelOverride != "" {
		return fmt.Errorf("--global-model-override cannot be used with benchmark throughput; specify models via --models flag")
	}

	if c.ColdPrefillConcurrency < 0 {
		return fmt.Errorf("--cold-prefill-concurrency must be >= 0, got %d", c.ColdPrefillConcurrency)
	}

	question := c.Question
	if c.Args.Question != "" {
		question = c.Args.Question
	}

	ctx := context.Background()
	ctx, shutdown, err := config.Init(ctx, "benchmark_throughput")
	if err != nil {
		return fmt.Errorf("failed to initialize config: %w", err)
	}
	defer func() {
		_ = shutdown(ctx)
	}()

	// Signal handling
	sigChan := make(chan os.Signal, 1)
	signal.Notify(sigChan, syscall.SIGINT, syscall.SIGTERM)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	go func() {
		sig := <-sigChan
		if !config.Config.JSONOutput {
			fmt.Printf("\n\nReceived signal %v. Stopping benchmark...\n\n", sig)
		}
		cancel()
	}()

	// Apply timeout
	if c.Timeout != "" {
		duration, err := time.ParseDuration(c.Timeout)
		if err != nil {
			return fmt.Errorf("invalid timeout duration: %w", err)
		}
		ctx, cancel = context.WithTimeout(ctx, duration)
		defer cancel()
		if !config.Config.JSONOutput {
			fmt.Printf("  Timeout: %v\n", duration)
		}
	}

	// Resolve documentation
	var docsContent string
	docsDir := c.DocsDir
	if docsDir == "" {
		content, err := benchmark.GetEmbeddedDocs(c.Tokens)
		if err != nil {
			return fmt.Errorf("failed to get embedded docs: %w", err)
		}
		docsContent = content
		docsDir = "(embedded)"
	} else {
		return fmt.Errorf("--docs-dir is not yet supported for throughput benchmark; use embedded docs")
	}
	if flagOn(c.CorpusASCII) {
		docsContent = benchmark.NormalizeCorpusASCII(docsContent)
	}

	if !config.Config.JSONOutput {
		numSeries := c.StartingConcurrency * c.SeriesPerConcurrency
		fmt.Printf("Throughput Benchmark Configuration:\n")
		fmt.Printf("  Documentation: %s\n", docsDir)
		fmt.Printf("  Models: %v\n", c.Models)
		fmt.Printf("  Concurrency: %d\n", c.StartingConcurrency)
		if c.ColdPrefillConcurrency > 0 {
			fmt.Printf("  Cold prefill concurrency: %d\n", c.ColdPrefillConcurrency)
		}
		fmt.Printf("  Series per concurrency: %d (total series: %d)\n", c.SeriesPerConcurrency, numSeries)
		fmt.Printf("  Decode tokens: %d\n", c.DecodeTokens)
		if question != "" {
			fmt.Printf("  Question: %s\n", question)
		}
		fmt.Println()
	}

	var progressCallback func(string)
	if config.Config.JSONOutput {
		progressCallback = func(msg string) { fmt.Fprint(os.Stderr, msg) }
	} else {
		progressCallback = func(msg string) { fmt.Print(msg) }
	}

	if c.AutoSweep {
		// Validate sweep-specific constraints.
		if c.MaxConcurrency < c.StartingConcurrency {
			return fmt.Errorf("--max-concurrency (%d) must be >= --starting-concurrency (%d)", c.MaxConcurrency, c.StartingConcurrency)
		}
		if c.SweepImprovementThreshold < 0 {
			return fmt.Errorf("--sweep-improvement-threshold must be >= 0, got %f", c.SweepImprovementThreshold)
		}

		if !config.Config.JSONOutput {
			fmt.Printf("  Auto-sweep: starting-concurrency=%d, max-concurrency=%d, improvement-threshold=%.0f%%\n\n",
				c.StartingConcurrency, c.MaxConcurrency, c.SweepImprovementThreshold*100)
		}

		// Run sweep per model sequentially (sweeps are slow; parallel would overwhelm the API).
		// Collect into a ThroughputResult so we can reuse FormatText/FormatJSON.
		modelResults := make([]benchmark.ThroughputModelResult, 0, len(c.Models))
		startTime := time.Now()

		for _, model := range c.Models {
			sweepResult, hsResult, err := benchmark.RunThroughputSweep(ctx, model, docsContent, question,
				c.StartingConcurrency, c.ColdPrefillConcurrency, c.SeriesPerConcurrency, c.DecodeTokens, c.Tokens,
				c.MaxConcurrency, c.SweepImprovementThreshold, c.HighSeriesCheck, progressCallback)
			if err != nil {
				if config.Config.JSONOutput {
					errorResult := map[string]interface{}{"success": false, "error": err.Error()}
					return json.NewEncoder(os.Stdout).Encode(errorResult)
				}
				return fmt.Errorf("sweep for model %s failed: %w", model, err)
			}
			// Build a ThroughputModelResult from the best level so the existing
			// summary table still renders useful data.
			var bestLevel benchmark.ThroughputLevelResult
			if len(sweepResult.Levels) > 0 {
				for _, l := range sweepResult.Levels {
					if l.DecodeRate > bestLevel.DecodeRate {
						bestLevel = l
					}
				}
			}

			mr := benchmark.ThroughputModelResult{
				ModelName:        model,
				ModelDisplayName: benchmark.GetModelDisplayName(model),
				ColdPrefillRate:  bestLevel.ColdPrefillRate,
				WarmPrefillRate:  bestLevel.WarmPrefillRate,
				DecodeRate:       bestLevel.DecodeRate,
				DecodeTokens:     c.DecodeTokens,
				Concurrency:      sweepResult.BestConcurrency,
				NumSeries:        bestLevel.PoolSize,
				Sweep:            sweepResult,
				HighSeriesCheck:  hsResult,
			}
			modelResults = append(modelResults, mr)
		}

		result := &benchmark.ThroughputResult{
			Models:               modelResults,
			TotalDuration:        time.Since(startTime),
			Concurrency:          c.StartingConcurrency,
			SeriesPerConcurrency: c.SeriesPerConcurrency,
			DecodeTokens:         c.DecodeTokens,
			Question:             question,
		}

		if config.Config.JSONOutput {
			out, err := result.FormatJSON()
			if err != nil {
				return fmt.Errorf("failed to format JSON output: %w", err)
			}
			fmt.Println(out)
		} else {
			fmt.Println(result.FormatText())
		}
		return nil
	}

	result, err := benchmark.RunThroughput(ctx, c.Models, docsContent, question,
		c.StartingConcurrency, c.ColdPrefillConcurrency, c.SeriesPerConcurrency, c.DecodeTokens, c.Tokens, c.HighSeriesCheck, progressCallback)
	if err != nil {
		if config.Config.JSONOutput {
			errorResult := map[string]interface{}{"success": false, "error": err.Error()}
			return json.NewEncoder(os.Stdout).Encode(errorResult)
		}
		return fmt.Errorf("benchmark failed: %w", err)
	}

	if config.Config.JSONOutput {
		out, err := result.FormatJSON()
		if err != nil {
			return fmt.Errorf("failed to format JSON output: %w", err)
		}
		fmt.Println(out)
	} else {
		fmt.Println(result.FormatText())
	}

	return nil
}

// validateRealtime checks the real-time replay flags against each other.
//
// A pinned pool defeats real-time replay silently: --series sets max-series as
// well as start-series, so the session count stops climbing at the pool size
// and the run reports that number as the fleet's ceiling. That is an error and
// not a warning because the wrong answer is indistinguishable from a
// measurement — nothing downstream looks different.
//
// The other two are warnings: they describe a run that does less than the
// operator asked for, not one that reports something false.
// applyRealtimeDefaults first resolves --replay-realtime: unset, it is on
// whenever --router-replay-file is given, so a plain replay run measures the
// most load the fleet can carry; --replay-realtime=false opts out to a fixed
// --series pool. Real-time replay is then a complete recipe on its own:
// the TTFT-gated ramp (start 32, +16 every minute, uncapped), session reuse
// (the run keeps going until --timeout instead of running out of corpus),
// --ttft-retire with its 15% margin, --decode-rate-min=20 (30s window), and the
// request timeline in the report.
// Every one of them stays overridable by passing the flag explicitly;
// --replay-timing already resolves to think when the file carries think_ms.
func (c *BenchmarkAutoCommand) applyRealtimeDefaults() {
	switch c.ReplayRealtimeFlag {
	case "true":
		c.ReplayRealtime = true
	case "false":
		c.ReplayRealtime = false
	default: // real-time is how a replay runs unless asked otherwise
		c.ReplayRealtime = c.ReplayRealtime || c.RouterReplayFile != ""
	}
	if !c.ReplayRealtime {
		if c.DecodeRateMin < 0 {
			c.DecodeRateMin = 0 // the decode gate is a realtime-replay feature
		}
		return
	}
	if c.AdmitEvery == 0 {
		c.AdmitEvery = time.Minute
	}
	if c.AdmitCount == 0 {
		c.AdmitCount = 16
	}
	if c.StartSeries == 0 && c.Series == 0 {
		c.StartSeries = 32
	}
	if c.DecodeRateMin < 0 {
		c.DecodeRateMin = 20
		if c.NoStream {
			c.DecodeRateMin = 0 // the gate needs per-chunk streamed usage
		}
	}
	c.Timeline = true
}

func (c *BenchmarkAutoCommand) validateRealtime(w io.Writer) error {
	c.applyRealtimeDefaults() // idempotent; Execute applies it first, tests may not
	if c.AdmitCount < 0 {
		return fmt.Errorf("--admit-count must be non-negative (0 means one session)")
	}
	if c.AdmitEvery < 0 {
		return fmt.Errorf("--admit-every must be non-negative")
	}
	if c.AdmitCount > 0 && c.AdmitEvery == 0 {
		return fmt.Errorf("--admit-count requires a positive --admit-every")
	}
	if c.ReplayRealtime && c.Retire() && c.AdmitEvery <= 0 {
		return fmt.Errorf("--ttft-retire needs a positive --admit-every: retiring slots " +
			"with nothing to re-add them would only ever shrink the run (or pass --ttft-retire=false)")
	}
	if c.DecodeRateMin < 0 {
		return fmt.Errorf("--decode-rate-min must be non-negative (0 = off)")
	}
	if c.DecodeRateMin > 0 && c.NoStream {
		return fmt.Errorf("--decode-rate-min needs streamed responses (per-chunk usage); drop --no-stream or pass --decode-rate-min=0")
	}
	if c.DecodeRateMin > 0 && !c.ReplayRealtime {
		return fmt.Errorf("--decode-rate-min needs --replay-realtime")
	}
	if c.DecodeRateMin > 0 && c.DecodeRateWindow <= 0 {
		return fmt.Errorf("--decode-rate-window must be positive")
	}
	if c.TTFTRetireMargin < 0 {
		return fmt.Errorf("--ttft-retire-margin must be non-negative (0.15 = retire at 15%% above --ttft-limit)")
	}
	if c.ReplayRealtime && c.Series > 0 {
		return fmt.Errorf("--series pins the session count, which real-time replay (the default with "+
			"--router-replay-file) grows on its own; drop --series (use --max-series for a safety cap, "+
			"currently %d), or pass --replay-realtime=false for a fixed pool of --series sessions", c.MaxSeries)
	}
	if c.ReplaySkipIdle && !c.ReplayRealtime {
		fmt.Fprintln(w, "warning: --replay-skip-idle has nothing to skip without --replay-realtime; "+
			"a pool that fires back-to-back has no dead time")
	}
	return nil
}

// validateLateSystem rejects asking for both treatments of a late system
// message: one moves it, the other drops it.
func (c *BenchmarkAutoOptions) validateLateSystem() error {
	if c.ReplaySystemFirst && c.ReplayDropLateSystem {
		return fmt.Errorf("--replay-system-first and --replay-drop-late-system are mutually exclusive: one moves late system messages, the other drops them")
	}
	return nil
}

// resolveVerify turns --verify as given into Verify. Unset, it is on wherever
// there is an answer to check: a router replay that sends its requests. Other
// modes and a dry run have none, so there the default is off rather than an
// error; asking for it explicitly still goes through validateVerify.
//
// Any boolean spelling is taken, because BENCHMARK_VERIFY=1 is a normal way to
// write one.
func (c *BenchmarkAutoOptions) resolveVerify() error {
	if c.VerifyFlag == "" {
		c.Verify = c.RouterReplayFile != "" && c.FromDataset == "" && c.DocsDir == "" && !c.DryRun
		return nil
	}
	on, err := strconv.ParseBool(c.VerifyFlag)
	if err != nil {
		return fmt.Errorf("--verify=%s: want true or false", c.VerifyFlag)
	}
	c.Verify = on
	return nil
}

func (c *BenchmarkAutoOptions) validateVerify() error {
	// --verify is ROUTER-REPLAY ONLY, and says so at startup rather than
	// running and reporting nothing.
	//
	// Only a router replay's prompts end in a query with a known answer. The
	// synthetic and dataset modes send prose, which has none to compare a
	// response with. Silently ignoring the flag there would produce a run whose validation section reads all
	// zeroes — indistinguishable from a fleet that passed.
	if c.Verify {
		switch {
		case c.RouterReplayFile == "":
			return fmt.Errorf("--verify requires --router-replay-file: only its prompts " +
				"ask a question with a known answer")
		case c.FromDataset != "":
			return fmt.Errorf("--verify is not supported with --from-dataset: the dataset path " +
				"replays raw text, which has no known answer to compare a response with")
		case c.DocsDir != "":
			return fmt.Errorf("--verify is not supported with --docs-dir (synthetic mode): prompts " +
				"have no known answer to compare a response with")
		}
	}
	return nil
}

// validateDumpGarbage refuses --dump-garbage-dir outside --verify, where the
// capture can never fire: responses are scanned for corruption only under
// coherency verification, so the directory would stay empty for the whole run
// and read as a fleet that produced no garbage.
//
// Only the explicit directory is refused. --dump-garbage is ON by default, so
// erroring on it would reject every unverified run in the tool.
func (c *BenchmarkAutoOptions) validateDumpGarbage() error {
	if c.DumpMissDir != "" && !c.Verify {
		return fmt.Errorf("--dump-miss-dir does not work with --verify=false: answers are only scored in a verified router replay")
	}
	if c.DumpGarbageDir != "" && !c.Verify {
		return fmt.Errorf("--dump-garbage-dir does not work with --verify=false: responses are only scanned for " +
			"corruption in a verified router replay, so nothing would ever be written there")
	}
	return nil
}

// validateVerifyForceEOS refuses --verify-force-eos outside --verify: there it
// would be a no-op masquerading as a choice, since an unverified run
// already forces output volume.
func (c *BenchmarkAutoOptions) validateVerifyForceEOS() error {
	if c.VerifyForceEOS && !c.Verify {
		return fmt.Errorf("--verify-force-eos only applies to a verified router replay; any " +
			"other run already has ignore_eos on")
	}
	return nil
}
