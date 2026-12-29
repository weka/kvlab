package benchmark

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"time"
)

// recordTypeRunParams tags the run-parameter header row in a request-data
// JSONL file. Like recordTypeCacheMetricsSample it rides in the same stream
// and is told apart by record_type; request rows carry no record_type at all.
const recordTypeRunParams = "run_params"

// runParamsSchemaVersion is bumped when the MEANING of an existing field
// changes. Adding a field does not need a bump — readers see the zero value,
// which is indistinguishable from "the run didn't set it" and is exactly how
// they must treat a file written before the field existed.
const runParamsSchemaVersion = 1

// runParamsRecord is a single header row describing the run that produced the
// request rows beneath it, written once when the JSONL is opened.
//
// It exists so downstream tooling stops having to be told, out of band, things
// the run already knew. `kvlab benchmark visualize` needed --concurrency purely
// because the number was nowhere in the data; getting it wrong (or forgetting
// it) silently mis-sized the rolling-percentile window, and nothing in the
// report said so.
//
// Durations are stored as both a number and a string: the number is what code
// reads, the string is what a human greps for. Zero values mean "not set for
// this run" and every consumer MUST treat them the same as a file that predates
// this record — see runParams.concurrencyOr.
type runParamsRecord struct {
	RecordType string    `json:"record_type"`
	Version    int       `json:"params_version"`
	WrittenAt  time.Time `json:"ts"`

	// Identity
	Model string `json:"model"`
	Alias string `json:"alias,omitempty"`
	RunID string `json:"run_id,omitempty"`

	// Workload shape — the parameters that make two runs comparable.
	Concurrency          int    `json:"concurrency"`
	HotSeriesConcurrency int    `json:"hot_series_concurrency"`
	MaxSeries            int    `json:"max_series"`
	StartSeries          int    `json:"start_series"`
	MaxConcurrency       int    `json:"max_concurrency"`
	AdmitCount           int    `json:"admit_count,omitempty"`
	AdmitEvery           string `json:"admit_every,omitempty"`
	ReplayRealtime       bool   `json:"replay_realtime,omitempty"`
	NoStream             bool   `json:"no_stream,omitempty"`
	ReplayTiming         string `json:"replay_timing,omitempty"`

	// Budgets
	TimeoutSec        float64 `json:"timeout_sec,omitempty"`
	Timeout           string  `json:"timeout,omitempty"`
	RequestTimeoutSec float64 `json:"request_timeout_sec,omitempty"`
	RequestTimeout    string  `json:"request_timeout,omitempty"`
	TTFTTimeout       string  `json:"ttft_timeout,omitempty"`
	StreamIdleTimeout string  `json:"stream_idle_timeout,omitempty"`
	// Retry policy: a run that re-sent requests after a 5xx is not comparable
	// with one that recorded each 5xx as an error, so it travels with the run.
	RetryStatuses   []int  `json:"retry_statuses,omitempty"`
	MaxRetries      int    `json:"max_retries,omitempty"`
	RetryDelay      string `json:"retry_delay,omitempty"`
	TotalRequests   int    `json:"total_requests,omitempty"`
	MaxOutputTokens int    `json:"max_output_tokens,omitempty"`

	// Source of work: router replay, dataset replay, or synthetic.
	RouterReplayFile      string  `json:"router_replay_file,omitempty"`
	RouterReplayRoles     string  `json:"router_replay_roles,omitempty"`
	ReplayOutputRatio     float64 `json:"replay_output_ratio,omitempty"`
	ReplayMinOutputTokens int     `json:"replay_min_output_tokens,omitempty"`
	ForceOutputVolume     bool    `json:"force_output_volume,omitempty"`
	FromDataset           string  `json:"from_dataset,omitempty"`
	ReplaySeries          int     `json:"replay_series,omitempty"`
	// Seed reproduces a run's prompts on the same model; the replay content
	// scale, calibrated from it, keeps their sizes on another
	// (replay_calibrate.go).
	Seed                   int64   `json:"seed,omitempty"`
	ReplayTokenScale       float64 `json:"replay_token_scale,omitempty"`
	ReplayTokenScaleSource string  `json:"replay_token_scale_source,omitempty"`
	// CalibrationSec is how long replay calibration took before the run's
	// clock (ts, --timeout) started; it is not part of the measured run.
	CalibrationSec float64 `json:"calibration_sec,omitempty"`

	// Synthetic-prompt shaping (ignored in replay modes).
	Step                  int `json:"step,omitempty"`
	StepStartingTokens    int `json:"step_starting_tokens,omitempty"`
	Tokens                int `json:"tokens,omitempty"`
	SharedPrefixPerSeries int `json:"shared_prefix_per_series,omitempty"`

	// Behaviour switches worth knowing when comparing two runs.
	GlobalCacheHitRateTarget  float64 `json:"global_cache_hit_rate_target,omitempty"`
	EndpointOverloadThreshold float64 `json:"endpoint_overload_threshold,omitempty"`
	FIFOGateOrder             bool    `json:"fifo_gate_order,omitempty"`
	ExhaustSessions           bool    `json:"exhaust_sessions,omitempty"`
	DryRun                    bool    `json:"dry_run,omitempty"`
}

// buildRunParams snapshots cfg into a header record. Called after
// runSingleModelBenchmark has applied its defaults, so the recorded values are
// the ones the run actually used rather than the ones the caller typed.
func buildRunParams(cfg AutoBenchmarkConfig, now time.Time) runParamsRecord {
	p := runParamsRecord{
		RecordType: recordTypeRunParams,
		Version:    runParamsSchemaVersion,
		WrittenAt:  now,

		Model: cfg.Model,
		Alias: extractAlias(cfg.Model),
		RunID: cfg.RunID,

		Concurrency:          cfg.Concurrency,
		HotSeriesConcurrency: cfg.HotSeriesConcurrency,
		MaxSeries:            cfg.MaxSeries,
		StartSeries:          cfg.StartSeries,
		MaxConcurrency:       cfg.MaxConcurrency,
		ReplayRealtime:       cfg.ReplayRealtime,
		NoStream:             cfg.NoStream,
		ReplayTiming:         replayTimingLabel(cfg),

		TotalRequests:   cfg.Total,
		MaxOutputTokens: cfg.MaxOutputTokens,

		RouterReplayFile:      cfg.RouterReplayFile,
		RouterReplayRoles:     cfg.RouterReplayRoles,
		ReplayOutputRatio:     cfg.ReplayOutputRatio,
		ReplayMinOutputTokens: cfg.ReplayMinOutputTokens,
		ForceOutputVolume:     cfg.forceVolume(),
		FromDataset:           cfg.FromDataset,
		ReplaySeries:          cfg.ReplaySeries,

		Seed:                   cfg.Seed,
		ReplayTokenScale:       cfg.replayScale.Scale,
		ReplayTokenScaleSource: cfg.replayScale.Source,
		CalibrationSec:         cfg.replayScale.Elapsed.Seconds(),

		Step:                  cfg.Step,
		StepStartingTokens:    cfg.StepStartingTokens,
		Tokens:                cfg.Tokens,
		SharedPrefixPerSeries: cfg.SharedPrefixPerSeries,

		GlobalCacheHitRateTarget:  cfg.GlobalCacheHitRateTarget,
		EndpointOverloadThreshold: cfg.EndpointOverloadThreshold,
		FIFOGateOrder:             cfg.FIFOGateOrder,
		ExhaustSessions:           cfg.ExhaustSessions,
		DryRun:                    cfg.DryRun,
	}
	if cfg.AdmitEvery > 0 {
		p.AdmitEvery = cfg.AdmitEvery.String()
		p.AdmitCount = max(1, cfg.AdmitCount)
	}
	if cfg.Timeout > 0 {
		p.TimeoutSec = cfg.Timeout.Seconds()
		p.Timeout = cfg.Timeout.String()
	}
	if cfg.RequestTimeout > 0 {
		p.RequestTimeoutSec = cfg.RequestTimeout.Seconds()
		p.RequestTimeout = cfg.RequestTimeout.String()
	}
	if cfg.TTFTTimeout > 0 {
		p.TTFTTimeout = cfg.TTFTTimeout.String()
	}
	if cfg.StreamIdleTimeout > 0 {
		p.StreamIdleTimeout = cfg.StreamIdleTimeout.String()
	}
	if cfg.MaxRetries > 0 && cfg.FromDataset == "" {
		// The dataset path goes through llm.Chat and has no status retry, so
		// recording the policy there would describe a run that did not apply it.
		p.RetryStatuses = cfg.RetryStatuses
		p.MaxRetries = cfg.MaxRetries
		p.RetryDelay = cfg.RetryDelay.String()
	}
	return p
}

// parseRunParams decodes a run_params line. Returns ok=false for anything that
// isn't a well-formed params row, so a caller can keep treating the file as
// legacy rather than acting on half-parsed values.
func parseRunParams(line []byte) (runParamsRecord, bool) {
	var p runParamsRecord
	if err := json.Unmarshal(line, &p); err != nil {
		return runParamsRecord{}, false
	}
	if p.RecordType != recordTypeRunParams {
		return runParamsRecord{}, false
	}
	return p, true
}

// effectiveConcurrency is the request-concurrency the run was held at, or 0
// when the run didn't pin one (hill-climber mode) — in which case there is no
// single number to report and callers fall back to deriving one from the data.
// The hot pool runs on its own gate ON TOP of the normal budget, so the total
// in-flight ceiling is the sum.
func (p runParamsRecord) effectiveConcurrency() int {
	if p.Concurrency <= 0 {
		return 0
	}
	c := p.Concurrency
	if p.HotSeriesConcurrency > 0 {
		c += p.HotSeriesConcurrency
	}
	return c
}

// summaryLine renders the workload shape as a compact one-liner for the report
// header — the parameters that decide whether two arms are comparable at all.
// Empty when the run recorded nothing useful.
func (p runParamsRecord) summaryLine() string {
	parts := make([]string, 0, 6)
	add := func(label string, v int) {
		if v > 0 {
			parts = append(parts, label+"="+strconv.Itoa(v))
		}
	}
	add("conc", p.Concurrency)
	add("hot", p.HotSeriesConcurrency)
	if p.MaxSeries > 0 && p.MaxSeries == p.StartSeries {
		add("series", p.MaxSeries)
	} else {
		add("start-series", p.StartSeries)
		add("max-series", p.MaxSeries)
	}
	add("total", p.TotalRequests)
	if p.Timeout != "" {
		parts = append(parts, "timeout="+p.Timeout)
	}
	if p.RouterReplayFile != "" {
		parts = append(parts, "router-replay")
		if p.Seed != 0 {
			parts = append(parts, "seed="+strconv.FormatInt(p.Seed, 10))
		}
		if p.ReplayTokenScale > 0 {
			parts = append(parts, fmt.Sprintf("replay-token-scale=%.4f (%s)", p.ReplayTokenScale, p.ReplayTokenScaleSource))
		}
	} else if p.FromDataset != "" {
		parts = append(parts, "dataset="+p.FromDataset)
	}
	if p.DryRun {
		parts = append(parts, "dry-run")
	}
	return strings.Join(parts, " ")
}

// replayTimingLabel is the schedule a realtime run actually used, resolved.
func replayTimingLabel(cfg AutoBenchmarkConfig) string {
	if !cfg.ReplayRealtime {
		return ""
	}
	if cfg.replayThink {
		return "think"
	}
	return "absolute"
}
