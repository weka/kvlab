package benchmark

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net/http"
	"os"
	"os/signal"
	"slices"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/weka/kvlab/config"
)

// Replay content is synthesized text sized to the captured bytes, and the
// serving tokenizer counts that text at its own density, not the original
// traffic's: a byte-faithful replay puts ~45-75% of the captured prompt
// tokens through the server, depending on the model. Calibration measures
// the density on the running server before the run starts and scales every
// tokenizable part to compensate (replaySizing.Scale):
//
//  1. Probe: the first request the run would send (role, no-usage and
//     --limit-context filters applied, --replay-drop-late-system trimmed)
//     whose captured prompt exceeds calibrateMinPromptTokens. Sent with
//     max_tokens 1, its own content stamp (probeStamp, so its KV is
//     nobody else's prefix), and never recorded in results or stats.
//  2. Adjust: the server's prompt tokens against the captured prompt give
//     the next scale, by a multiplicative step and then by secant on the
//     last two probes (the prompt is a fixed part — template, stamp,
//     instruction, structure — plus the scaled content).
//  3. Accept a scale whose probe lands within calibrateTolerance of the
//     captured prompt. A run that cannot get there in calibrateMaxProbes
//     fails rather than running at a size it could not hold.
//
// Captured bytes per token differ between the models a capture holds, so the
// scale is relative: a model whose text is much denser or lighter than the
// others' gets a factor on top (replayModelFactors).
//
// Graph content also needs the tokens an id takes, to ask for answers of the
// captured output size; two more probes measure it (measureIDTokens), under a
// given scale too.
//
// The probes follow from the seed, so a seed calibrates to the same scale each
// time on the same model and repeats a run's bytes. The accepted scale is
// printed beside it for another model, whose tokenizer would calibrate to
// another scale (--seed=S --replay-token-scale=X). An explicit
// --replay-token-scale or --replay-chars-per-token skips calibration.
const (
	calibrateMinPromptTokens = 10_000
	calibrateTolerance       = 0.03
	calibrateMaxProbes       = 5 // the default-sized probe plus four adjusted ones
	// calibrateScanSessions bounds how far into the dispatch order the probe
	// search reads; past it the largest candidate seen is used.
	calibrateScanSessions = 2000
	calibrateProbeTimeout = 5 * time.Minute
)

// calibrateTotalTimeout bounds one model's whole calibration (probe pick and
// every probe). Calibration runs before --timeout starts counting, so it
// needs a bound of its own: a server that answers probes but never
// converges is already bounded by calibrateMaxProbes, and this catches the
// one that is merely slow. A var so tests can shorten it.
var calibrateTotalTimeout = 20 * time.Minute

// Where a run's replay sizing came from, for the startup line, summary and
// run params.
const (
	scaleSourceCalibrated    = "calibrated"
	scaleSourceGiven         = "given"
	scaleSourceCharsPerToken = "chars-per-token"
	scaleSourceDryRun        = "dry-run"
)

// calibrationProbe is the request calibration sends and the prompt size it
// aims for.
type calibrationProbe struct {
	req RouterReplayRequest
	// target is the captured prompt tokens of what is sent: the request's
	// InputTokens, less the share of any messages --replay-drop-late-system
	// left out (pro rata by captured bytes).
	target  int
	session string
	turn    int
}

// calibrationStep is one probe: the scale it was built at and what the
// server counted.
type calibrationStep struct {
	Scale        float64
	ServerTokens int
}

// pickCalibrationProbe reads the replay in dispatch order and returns the
// first request the run would send whose captured prompt is over
// calibrateMinPromptTokens, or the largest one within the scan when none is.
// ok is false when the replay holds no request the run would send.
func pickCalibrationProbe(cfg AutoBenchmarkConfig) (calibrationProbe, bool, error) {
	cfg.ReplayReuseSessions = false // one lap holds every request there is
	stream, err := openSessions(cfg, 2)
	if err != nil {
		return calibrationProbe{}, false, err
	}
	defer stream.Close()
	defer stream.Stop()
	includeRole := buildRoleFilter(cfg.RouterReplayRoles)
	var best calibrationProbe
	found := false
	ctx := context.Background()
	for n := 0; n < calibrateScanSessions; n++ {
		sess, _, ok := stream.Pull(ctx)
		if !ok {
			break
		}
		for _, inst := range sess.Instances {
			if !includeRole(inst.Role) {
				continue
			}
			for ti, req := range inst.Requests {
				if skipNoUsage(cfg, req) || exceedsLimitContext(req, cfg.LimitContext) || req.InputTokens <= 0 {
					continue
				}
				p := calibrationProbe{req: req, target: req.InputTokens, session: sess.SessionID, turn: ti + 1}
				if cfg.ReplayDropLateSystem {
					full := req.capturedInputBytes()
					trimmed, dropped := dropLateSystemMessages(req)
					if dropped > 0 && full > 0 {
						p.req = trimmed
						p.target = int(int64(req.InputTokens) * int64(trimmed.capturedInputBytes()) / int64(full))
					}
				}
				if p.target > calibrateMinPromptTokens {
					return p, true, nil
				}
				if !found || p.target > best.target {
					best, found = p, true
				}
			}
		}
	}
	return best, found, nil
}

// probeStamp is the content stamp of a run's calibration probes. It follows
// from the run's own stamp, and so from its seed: ids differ in how many tokens
// they take, and only the same probes give a repeated run the same sizes. It
// differs from the run's stamp to keep the probes' KV out of the run's prefixes.
func probeStamp(runStamp string) string { return "calib-" + shortHashHex("probe "+runStamp) }

// probePromptTokens sends req built at scale as a calibration probe and
// returns the prompt tokens the server reported. The probe is not a run
// request: max_tokens 1, not streamed, stamped with nonce, and nothing about
// it reaches the run's state.
func (p *replayPoster) probePromptTokens(ctx context.Context, req RouterReplayRequest, nonce string, scale float64) (int, error) {
	req.Stream = false
	req.OutputTokens, req.MaxTokens = 1, 1
	req.passStamp = nonce
	if p.systemFirst {
		req = hoistSystemMessages(req)
	}
	sz := replaySizing{Scale: scale}.forModel(req, p.replayModelFactors)
	body, err := buildGraphBody(newGraphSession().prompt(req, nonce, sz, 1), req, p.apiType, p.model, nonce, 1, false, p.reasoningEffort, p.thinking)
	if err != nil {
		return 0, fmt.Errorf("build probe: %w", err)
	}
	return p.sendProbe(ctx, body, nonce)
}

// measureIDTokens returns how many tokens an id of a graph answer takes, its
// separator included: the difference between two probe prompts, one holding a
// longer answer than the other. Every path ends at the root, so its tokens weigh
// more than any other id's, and the answers here end at the root of the content
// stamp the run uses. The other ids are fixed: a seed reproduces the number.
func (p *replayPoster) measureIDTokens(ctx context.Context, stamp string) (float64, error) {
	const pathIDs, paths = 8, 40
	tag, root := graphKey{}.next("id tokens").block(0), newNodeID(graphRootKey(stamp).block(0), 0).String()
	probe := func(paths int) (int, error) {
		answer := make([]graphPath, paths)
		for i := range pathIDs * paths {
			id := newNodeID(tag, i).String()
			if i%pathIDs == pathIDs-1 {
				id = root
			}
			answer[i/pathIDs] = append(answer[i/pathIDs], id)
		}
		prompt := &graphPrompt{msgs: []graphText{{role: "user", text: answerText(answer)}}}
		body, err := buildGraphBody(prompt, RouterReplayRequest{}, p.apiType, p.model, "", 1, false, p.reasoningEffort, p.thinking)
		if err != nil {
			return 0, err
		}
		return p.sendProbe(ctx, body, probeStamp(stamp))
	}
	short, err := probe(1)
	if err != nil {
		return 0, err
	}
	long, err := probe(1 + paths)
	if err != nil {
		return 0, err
	}
	perID := math.Round(100*float64(long-short)/(pathIDs*paths)) / 100
	if perID < 1 {
		return 0, fmt.Errorf("%d more ids took the prompt from %d to %d tokens", pathIDs*paths, short, long)
	}
	return perID, nil
}

// sendProbe sends a calibration probe and returns the prompt tokens the server
// reported for it. It retries the same way do() does: a fleet that is still
// starting when the run begins answers 503, and without this the calibration
// probe would fail the whole run before any request was sent.
func (p *replayPoster) sendProbe(ctx context.Context, body []byte, nonce string) (int, error) {
	ctx, cancel := context.WithTimeout(ctx, calibrateProbeTimeout)
	defer cancel()
	attempts := p.endpointAttempts()
	statusRetries := 0
	for {
		var resp *http.Response
		var raw []byte
		var err error
		var used string
		for i, u := range attempts {
			resp, err = p.sendOnce(ctx, u, body, false, nonce)
			if err != nil {
				return 0, err
			}
			used = u
			raw, _ = io.ReadAll(io.LimitReader(resp.Body, 1<<20))
			resp.Body.Close()
			if resp.StatusCode == http.StatusNotFound && i+1 < len(attempts) {
				continue
			}
			break
		}
		if resp.StatusCode/100 == 2 {
			p.epMu.Lock()
			if p.epResolved == "" {
				p.epResolved = used
			}
			p.epMu.Unlock()
			return promptTokensFromUsage(raw)
		}
		if retry, wait := p.statusRetryPlan(resp.StatusCode, statusRetries); retry {
			select {
			case <-ctx.Done():
				return 0, ctx.Err()
			case <-time.After(wait):
			}
			statusRetries++
			continue
		}
		return 0, fmt.Errorf("status %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
}

// promptTokensFromUsage reads the whole prompt a response's usage reports:
// OpenAI prompt_tokens (cached included), or Anthropic input_tokens plus
// cache read and creation.
func promptTokensFromUsage(raw []byte) (int, error) {
	var r struct {
		Usage struct {
			PromptTokens             int `json:"prompt_tokens"`
			InputTokens              int `json:"input_tokens"`
			CacheReadInputTokens     int `json:"cache_read_input_tokens"`
			CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(raw, &r); err != nil {
		return 0, fmt.Errorf("probe response: %w", err)
	}
	if n := r.Usage.PromptTokens; n > 0 {
		return n, nil
	}
	if n := r.Usage.InputTokens + r.Usage.CacheReadInputTokens + r.Usage.CacheCreationInputTokens; n > 0 {
		return n, nil
	}
	return 0, fmt.Errorf("probe response reports no prompt tokens: %.200s", raw)
}

func withinCalibration(got, target int) bool {
	return math.Abs(float64(got-target)) <= calibrateTolerance*float64(target)
}

// calibrationHeartbeat is how often a calibration step that has not finished
// says so. A var so tests can shorten it.
var calibrationHeartbeat = 10 * time.Second

// calibrationStage logs a step of calibration as it starts, again on every
// heartbeat while it runs, and with its result when the returned func is
// called: a busy server can hold a probe for minutes, and the load has not
// begun, so nothing else would show that the run is alive.
func calibrationStage(name, doing string) (done func(format string, args ...any)) {
	start := time.Now()
	fmt.Fprintf(os.Stderr, "[calibrate][%s] %s...\n", name, doing)
	stop, stopped := make(chan struct{}), make(chan struct{})
	every := calibrationHeartbeat
	go func() {
		defer close(stopped)
		t := time.NewTicker(every)
		defer t.Stop()
		for {
			select {
			case <-stop:
				return
			case <-t.C:
				fmt.Fprintf(os.Stderr, "[calibrate][%s]   still %s, %s so far\n", name, doing, time.Since(start).Round(time.Second))
			}
		}
	}()
	return func(format string, args ...any) {
		close(stop)
		<-stopped
		fmt.Fprintf(os.Stderr, "[calibrate][%s]   %s (%s)\n", name, fmt.Sprintf(format, args...), time.Since(start).Round(100*time.Millisecond))
	}
}

// calibrateScale runs the probe loop against measure (a server probe in a
// run, a fake in tests) and returns the accepted scale and every step taken.
func calibrateScale(target int, measure func(scale float64) (int, error)) (float64, []calibrationStep, error) {
	if target <= 0 {
		return 0, nil, fmt.Errorf("probe has no captured prompt tokens")
	}
	var steps []calibrationStep
	scale := 1.0
	for i := 0; i < calibrateMaxProbes; i++ {
		got, err := measure(scale)
		if err != nil {
			return 0, steps, fmt.Errorf("probe at scale %.4f: %w", scale, err)
		}
		steps = append(steps, calibrationStep{Scale: scale, ServerTokens: got})
		if withinCalibration(got, target) {
			return scale, steps, nil
		}
		next := scale * float64(target) / float64(max(got, 1))
		if n := len(steps); n >= 2 {
			a, b := steps[n-2], steps[n-1]
			if b.ServerTokens != a.ServerTokens {
				if s := b.Scale + float64(target-b.ServerTokens)*(b.Scale-a.Scale)/float64(b.ServerTokens-a.ServerTokens); s > 0 {
					next = s
				}
			}
		}
		// Four decimals is what the run prints, so a scale passed back with
		// --replay-token-scale reproduces the calibrated bytes exactly.
		scale = math.Round(next*1e4) / 1e4
	}
	return 0, steps, fmt.Errorf("server prompt did not come within %.0f%% of the captured %d tokens in %d probes",
		100*calibrateTolerance, target, calibrateMaxProbes)
}

// replaySizingResolution is the scale a run uses and where it came from.
type replaySizingResolution struct {
	Scale  float64
	Source string
	Probe  calibrationProbe
	Steps  []calibrationStep
	// IDTokens is replaySizing.IDTokens, measured on the server.
	IDTokens float64
	// ModelFactors is replayModelFactors of the replay file.
	ModelFactors map[string]float64
	// Elapsed is the wall time calibration took (0 when it did not run):
	// setup time, outside the run's --timeout.
	Elapsed time.Duration
}

// calibrateModels resolves every model's replay sizing, concurrently (each
// model probes its own server), before any model's run starts. The error is
// the first model whose calibration failed; each failure is also printed.
func calibrateModels(ctx context.Context, cfg AutoBenchmarkConfig, models []string) ([]replaySizingResolution, error) {
	// SIGINT during calibration stops it; the run's own handler is not
	// installed yet.
	ctx, stop := signal.NotifyContext(ctx, syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	out := make([]replaySizingResolution, len(models))
	errs := make([]error, len(models))
	var wg sync.WaitGroup
	for i, m := range models {
		mcfg := cfg
		mcfg.Model = m
		wg.Add(1)
		go func() {
			defer wg.Done()
			out[i], errs[i] = calibrateModel(ctx, mcfg)
		}()
	}
	wg.Wait()
	for i, m := range models {
		name := shortModelName(m)
		if errs[i] != nil {
			fmt.Fprintf(os.Stderr, "\n[calibrate][%s] FAILED: %v\n"+
				"[calibrate] the run is not started: its prompts would not carry the captured token volume. "+
				"Pass --replay-token-scale=X to size explicitly (1 = captured bytes, uncalibrated).\n\n",
				name, errs[i])
			continue
		}
		r := out[i]
		fmt.Printf("Replay sizing [%s]: %s\n", name, sizingLine(cfg.Seed, r))
		if r.Source == scaleSourceCalibrated {
			fmt.Printf("  --seed=%d repeats these prompts on the same model; add --replay-token-scale=%.4f to keep the sizes on another\n",
				cfg.Seed, r.Scale)
		}
	}
	if err := errors.Join(errs...); err != nil {
		return nil, fmt.Errorf("replay calibration: %w", err)
	}
	return out, nil
}

// calibrateModel resolves one model's sizing under calibrateTotalTimeout and
// logs the probes and the time taken.
func calibrateModel(ctx context.Context, cfg AutoBenchmarkConfig) (replaySizingResolution, error) {
	name := shortModelName(cfg.Model)
	var poster *replayPoster
	if !cfg.DryRun {
		fmt.Fprintf(os.Stderr, "[calibrate][%s] matching prompt sizes to the server's tokenizer with a few requests "+
			"before the load starts (usually seconds, at most %s; not counted in --timeout)\n", name, calibrateTotalTimeout)
		p, err := newReplayPoster(cfg.Model, config.GetAPIKeys(), "", "", false, 0, 0, 0, nil, nil)
		if err != nil {
			return replaySizingResolution{}, err
		}
		p.systemFirst = cfg.ReplaySystemFirst
		p.applyStatusRetry(cfg)
		poster = p
	}
	start := time.Now()
	cctx, cancel := context.WithTimeout(ctx, calibrateTotalTimeout)
	defer cancel()
	var factors map[string]float64
	var err error
	if poster != nil && cfg.ReplayCharsPerToken <= 0 && cfg.RouterReplayFile != "" {
		done := calibrationStage(name, "comparing the captured models' token sizes in the replay file")
		factors, err = replayModelFactors(cfg.RouterReplayFile)
		done("%d of them need a size of their own", len(factors))
		if err != nil {
			return replaySizingResolution{}, fmt.Errorf("measure captured bytes per token: %w", err)
		}
		for _, m := range slices.Sorted(maps.Keys(factors)) {
			fmt.Fprintf(os.Stderr, "[calibrate][%s] requests captured from %s are sized at %.2f of the scale\n", name, m, factors[m])
		}
		poster.replayModelFactors = factors
	}
	res, err := resolveReplayScale(cctx, cfg, poster)
	res.ModelFactors = factors
	if err == nil && poster != nil {
		stamp := cfg.RunID
		if cfg.ReplayNoStamp {
			stamp = ""
		}
		done := calibrationStage(name, "measuring the size of an answer (2 requests)")
		if res.IDTokens, err = poster.measureIDTokens(cctx, stamp); err != nil {
			err = fmt.Errorf("measure the tokens of an id: %w", err)
			done("failed")
		} else {
			done("an id takes %.2f tokens", res.IDTokens)
		}
	}
	if poster != nil {
		res.Elapsed = time.Since(start)
	}
	if err != nil && ctx.Err() == nil && errors.Is(cctx.Err(), context.DeadlineExceeded) {
		return res, fmt.Errorf("calibration exceeded its %s bound after %d probe(s): %w",
			calibrateTotalTimeout, len(res.Steps), err)
	}
	if err == nil && poster != nil {
		fmt.Fprintf(os.Stderr, "[calibrate][%s] done in %s, starting the load\n",
			name, res.Elapsed.Round(100*time.Millisecond))
	}
	return res, err
}

// resolveReplayScale decides a run's content scale: the explicit one when
// given, none under --replay-chars-per-token or a dry run, and otherwise a
// calibrated one. The error is a calibration that could not converge, or a
// probe the server refused.
func resolveReplayScale(ctx context.Context, cfg AutoBenchmarkConfig, poster *replayPoster) (replaySizingResolution, error) {
	switch {
	case cfg.ReplayTokenScale > 0:
		return replaySizingResolution{Scale: cfg.ReplayTokenScale, Source: scaleSourceGiven}, nil
	case cfg.ReplayCharsPerToken > 0:
		return replaySizingResolution{Source: scaleSourceCharsPerToken}, nil
	case cfg.DryRun:
		return replaySizingResolution{Scale: 1, Source: scaleSourceDryRun}, nil
	}
	name := shortModelName(cfg.Model)
	done := calibrationStage(name, "picking a prompt to measure")
	probe, ok, err := pickCalibrationProbe(cfg)
	done("%d tokens expected (session %s, turn %d)", probe.target, probe.session, probe.turn)
	if err != nil {
		return replaySizingResolution{}, fmt.Errorf("pick a calibration probe: %w", err)
	}
	if !ok {
		return replaySizingResolution{}, fmt.Errorf("the replay holds no request this run would send")
	}
	if probe.target <= calibrateMinPromptTokens {
		fmt.Fprintf(os.Stderr, "[calibrate] warning: no request over %d captured prompt tokens in the first %d sessions; "+
			"probing the largest (%d tokens), where the template's fixed tokens weigh more\n",
			calibrateMinPromptTokens, calibrateScanSessions, probe.target)
	}
	nonce, sent := probeStamp(cfg.RunID), 0
	scale, steps, err := calibrateScale(probe.target, func(s float64) (int, error) {
		sent++
		done := calibrationStage(name, fmt.Sprintf("sending it at scale %.4f (request %d of at most %d)", s, sent, calibrateMaxProbes))
		got, err := poster.probePromptTokens(ctx, probe.req, nonce, s)
		if err != nil {
			done("failed")
			return got, err
		}
		verdict := "adjusting"
		if withinCalibration(got, probe.target) {
			verdict = "accepted"
		}
		done("server counted %d of %d tokens (%.1f%%), %s", got, probe.target, 100*float64(got)/float64(probe.target), verdict)
		return got, nil
	})
	res := replaySizingResolution{Scale: scale, Source: scaleSourceCalibrated, Probe: probe, Steps: steps}
	return res, err
}

// sizingLine is the run's reproduction line: seed and scale together.
func sizingLine(seed int64, r replaySizingResolution) string {
	scale := "off"
	if r.Scale > 0 {
		scale = fmt.Sprintf("%.4f", r.Scale)
	}
	return fmt.Sprintf("seed=%d replay-token-scale=%s (%s)", seed, scale, r.Source)
}
