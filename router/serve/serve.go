// Package serve is the router's entrypoint, and the only part of the router
// visible outside it.
//
// It exists because of Go's internal rule: everything under router/internal is
// importable only from router/, so `kvlab router serve` — which lives in cli/ —
// cannot wire the gateway, pools and proxy itself. Rather than promote those
// packages to public module API, which is a one-way door and would freeze
// internals that are still moving, this package is the seam. cli/ describes
// what it wants; serve builds it.
//
// The alternative shape, a standalone router binary, is what this replaces.
// There is no reason for two programs: the router IS `kvlab router serve`.
package serve

import (
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/weka/kvlab/router/internal/clock"
	"github.com/weka/kvlab/router/internal/dialect"
	"github.com/weka/kvlab/router/internal/dialect/openai"
	k8sdisc "github.com/weka/kvlab/router/internal/discovery/k8s"
	"github.com/weka/kvlab/router/internal/gateway"
	"github.com/weka/kvlab/router/internal/health"
	"github.com/weka/kvlab/router/internal/metrics"
	"github.com/weka/kvlab/router/internal/pd"
	"github.com/weka/kvlab/router/internal/policy/affinity"
	"github.com/weka/kvlab/router/internal/pool"
	"github.com/weka/kvlab/router/internal/prefill"
	"github.com/weka/kvlab/router/internal/proxy"
	"github.com/weka/kvlab/router/internal/registry"
	"github.com/weka/kvlab/router/internal/routing"
	"github.com/weka/kvlab/router/internal/viz"
	"github.com/weka/kvlab/router/internal/vllmmetrics"
)

// registerDialectOnce guards the process-global dialect registry; see Handler.
var registerDialectOnce sync.Once

// Route is one routing rule as an operator writes it.
type Route struct {
	// Patterns are comma-separated substrings of the model name, or "*" /
	// empty for the catch-all a single-fleet router uses.
	Patterns string
	// Endpoints are the interchangeable upstreams serving these models. More
	// than one and the affinity flow routes between them; the pipe-separated
	// form an operator writes (`a|b|c`) is the same syntax the client already
	// accepts for a multi-endpoint model.
	Endpoints []string
	// RewriteModel replaces the request's model before forwarding.
	RewriteModel string
	// StripAuth drops inbound credentials, for an unauthenticated upstream.
	StripAuth bool
	// Name labels the pool in logs and on metrics. Defaults to the patterns,
	// or "default" for the catch-all.
	Name string

	// CredentialFile holds a secret this pool authenticates to its upstreams
	// with, replacing whatever the caller sent.
	//
	// This is what lets one router front both a hosted API the CALLER pays for
	// and an internal fleet the ROUTER holds the key to: the hosted route
	// forwards the user's credential, the internal route substitutes its own.
	// A file rather than a value so the secret never appears in a process
	// listing or a pod spec.
	CredentialFile string

	// ForwardClientCredential passes the caller's own credential to this pool's
	// upstreams. A hosted API the user pays for needs it; an internal fleet
	// must never receive it, which is why it is opt-in.
	ForwardClientCredential bool

	// DiscoverySelector, when set, populates this pool from Kubernetes pods
	// matching a label selector instead of (or alongside) a static endpoint
	// list. Each pod contributes its OWN declared port, which is what a Service
	// cannot express: a fleet run as several DaemonSets, one per GPU topology,
	// commonly listens on a different port per set.
	DiscoverySelector string
	// DiscoveryPort is used for a discovered pod that declares no port of its
	// own; a declared containerPort always wins. DiscoveryPortName picks among
	// several declared ports by name.
	//
	// Both are per route rather than per router, because they describe the POOL
	// being discovered. A router fronting two fleets on different ports could
	// not say so while these were global flags, which defeated the reason pod
	// discovery exists at all.
	DiscoveryPort     int
	DiscoveryPortName string

	// DiscoverModels means the route claims exactly the models its pool
	// serves, learned from the pool's own /v1/models listing once a backend
	// is healthy enough to ask. The listing replaces the rule's patterns:
	// until the first answer lands the route matches nothing, and there is
	// no cost to leaving it on an otherwise-idle host.
	DiscoverModels bool

	// Passive forces this route's endpoints to skip active health probing.
	//
	// Normally this is DISCOVERED rather than declared: a vLLM-style backend
	// answers GET /v1/models, and one that does is probed actively and gets
	// prefix affinity. Anything that does not — a hosted API behind a
	// different surface — falls back to passive automatically.
	//
	// Set this when discovery would guess wrong, or to skip the probe entirely
	// for an upstream you already know is not vLLM. Anthropic is the case that
	// motivated keeping the override: it answers nothing useful at /v1/models
	// and there is no reason to ask it twice.
	Passive bool
}

// Options is everything `kvlab router serve` needs.
type Options struct {
	Listen        string
	MetricsListen string

	Routes []Route

	// --- Listener behaviour.
	APIKey string
	// APIKeyFile is read at startup and takes precedence over APIKey. Prefer it:
	// a key passed as a flag is visible in a process listing and in the pod
	// spec that launched it.
	APIKeyFile    string
	CORSOrigins   []string
	PathAllowlist []string
	// UserPrefix reads the first path segment as the caller's name and strips it
	// before the path is authorised, routed or forwarded — see
	// gateway.Config.UserPrefix.
	UserPrefix            bool
	MaxBodyBytes          int64
	MaxConcurrentRequests int

	// --- The routing flow, shared by every pool.
	NodeConcurrency int64
	// SoftNodeConcurrency makes NodeConcurrency the top of a band: past the soft
	// limit the router prefers to split, and if the guard refuses it queues on a
	// holder rather than spilling onto a backend with none of the prefix. 0 is
	// off.
	SoftNodeConcurrency int64
	// TTFTHard / TTFTSoft split by per-node mean TTFT, parallel to the
	// concurrency band. 0 is off.
	TTFTHard, TTFTSoft time.Duration
	// RelativeTTFT / RelativeDecode switch on splitting a holder off by plain
	// comparison with its peers: p90 TTFT, and live decode tokens. Off by default.
	RelativeTTFT, RelativeDecode bool
	// CostRouting routes every request to the lowest prefill-plus-load cost
	// instead of through the affinity ladder. The zero value is the ladder;
	// the CLI turns it on by default. validateRouting lists what it excludes.
	CostRouting    bool
	RebalanceRatio float64
	// PrefillSplit moves heavy prefills a backend refuses (HTTP 400
	// large_prefill_rejected) onto prefill-only nodes the router sets aside
	// from the fleet. Off by default.
	PrefillSplit bool
	// PDPrefillBackends are the backends that are prefill nodes under vanilla
	// NIXL prefill/decode disaggregation; every other backend is a decode node.
	// Each must be an endpoint of some route. Exclusive with PrefillSplit.
	PDPrefillBackends []string
	// PDOnReject is --pd-on-reject: with PDPrefillBackends, a request goes
	// to a decode node first, and only one it refuses as a large prefill runs
	// the P and D legs. Exclusive with PrefillSplit.
	PDOnReject bool
	// Per-role concurrency bands, used only with PDPrefillBackends. Zero
	// inherits NodeConcurrency / SoftNodeConcurrency. The decode band governs
	// the decode leg and requests that bypass P/D.
	PDPrefillSoftNodeConcurrency int64
	PDPrefillMaxNodeConcurrency  int64
	PDDecodeSoftNodeConcurrency  int64
	PDDecodeMaxNodeConcurrency   int64
	// PrefillNodeBudgetTokens bounds the prefill tokens queued plus in flight
	// on one prefill node.
	PrefillNodeBudgetTokens int64
	// PrefillBudgetSoft is --prefill-budget-soft: prefill.Config's BudgetSoft.
	PrefillBudgetSoft bool
	// PrefillMaxFleetFraction caps the share of a pool that may be prefill
	// nodes; at least one node always stays in decode.
	PrefillMaxFleetFraction float64
	// PrefillConvertAfter and PrefillReleaseIdle are prefill.Config's
	// ConvertAfter and ReleaseIdle; 0 converts and releases at once.
	PrefillConvertAfter time.Duration
	// PrefillDrainMinInterval is --prefill-drain-min-interval, both modes.
	PrefillDrainMinInterval time.Duration
	// PrefillMaxDraining is --prefill-max-draining (reject mode); 0 = no cap.
	PrefillMaxDraining int
	// PrefillMinNodes is --prefill-min-nodes, --prefill-split-mode=pd only.
	PrefillMinNodes int
	// PrefillInitialNodes is --prefill-initial-nodes, reject mode only:
	// prefill.Config's InitialNodes.
	PrefillInitialNodes int
	// PDTTFTWindow, PDTTFTHigh and PDTTFTLow are --pd-ttft-window,
	// --pd-ttft-high and --pd-ttft-low; PDUnknownCostPer1K is
	// --pd-prefill-unknown-cost-per-1k. --prefill-split-mode=pd only.
	PDTTFTWindow int
	// PDTTFTWindowTime is --pd-ttft-window-time; 0 uses the count window.
	PDTTFTWindowTime time.Duration
	// The decode-starvation signal and its rules (--pd-decode-sample-interval,
	// --pd-decode-starve-kv, --pd-decode-starve-waiting,
	// --pd-decode-starve-fraction, --pd-starved-shrink-guard,
	// --pd-starved-ttft-high). --prefill-split-mode=pd only.
	PDDecodeSampleInterval                  time.Duration
	PDDecodeStarveKV, PDDecodeStarveWaiting float64
	PDDecodeStarveFraction                  float64
	PDStarvedShrinkGuard, PDStarvedTTFTHigh time.Duration
	// Decode underutilization (--pd-decode-idle-kv, --pd-decode-idle-fraction,
	// --pd-underutil-ttft-high, --pd-underutil-window-time).
	PDDecodeIdleKV, PDDecodeIdleFraction       float64
	PDUnderutilTTFTHigh, PDUnderutilWindowTime time.Duration
	// PDDrainIncludeStarved is --pd-drain-skip-starved=false: drains may
	// pick a decode node whose latest sample was starved. Zero skips them.
	PDDrainIncludeStarved bool
	PDTTFTHigh, PDTTFTLow time.Duration
	PDUnknownCostPer1K    time.Duration
	PrefillReleaseIdle    time.Duration
	// PrefillStoreUnitTokens is --prefill-store-unit-tokens.
	PrefillStoreUnitTokens int64
	// PrefillSplitMode is --prefill-split-mode: PrefillSplitReject (the
	// default; "" is the same) or PrefillSplitPD.
	PrefillSplitMode string
	// MoveWeight is --move-cost-weight: affinity.Config.MoveWeight. 0 is the
	// default.
	MoveWeight float64
	// AutoModel controls asking a pool what it serves when a route carries no
	// explicit `as <model>`: "auto" (rewrite only when the pool serves exactly
	// one model), "force", or "off". Empty means "auto".
	AutoModel  string
	SplitGuard float64
	// TransientFallback lets a request the split guard refused be SERVED on a
	// backend without recording it as a holder. 0 is off.
	TransientFallback float64
	// RetryTimeLimit is how long to keep re-deciding a request no backend can
	// take before answering 429. 0 answers immediately.
	RetryTimeLimit time.Duration
	TailTTL        time.Duration
	RefusalTTL     time.Duration
	// MaxNodeQueueDepth overrides the depth bound of a backend's
	// --max-node-concurrency wait queue, independent of the concurrency limit
	// itself. 0 (the default) preserves the original behaviour: depth equals
	// the concurrency limit. See gateway.Config.NodeQueueDepth. Only meaningful
	// when NodeConcurrency is also set.
	MaxNodeQueueDepth int64

	// --- Kubernetes discovery, applied to any route carrying a selector.

	// --- Health probing.
	// HealthInterval is how often a HEALTHY backend is re-probed;
	// HealthUnhealthy how often one that is not. They are asymmetric on
	// purpose — see health.Config.
	HealthInterval  time.Duration
	HealthUnhealthy time.Duration
	HealthTimeout   time.Duration
	HealthPath      string

	// DisableVLLMMetrics turns OFF upstream vLLM counter aggregation, which is
	// otherwise on.
	//
	// Inverted deliberately, so the zero value is the default rather than its
	// opposite: a caller building Options without naming this field gets the
	// behaviour the flag documents, and a field that had to be set to get the
	// documented default is a trap.
	//
	// Aggregation is on everywhere and is NOT conditional on the API key. The
	// key governs only where /metrics is exposed. Only endpoints DISCOVERED to
	// be vLLM are scraped, so a hosted API in the same router is never asked for
	// metrics it does not have — the probe already answered that, once, and the
	// answer is reused rather than rediscovered per cycle. An endpoint that
	// cannot be reached simply stops contributing; see the aggregator's delta
	// scheme, which is what makes that safe rather than a reason to opt in.
	DisableVLLMMetrics  bool
	VLLMMetricsInterval time.Duration
	VLLMMetricsNames    []string

	MaxAttempts    int
	RequestTimeout time.Duration
	IdleTimeout    time.Duration
	// UpstreamCredential is presented to upstreams, replacing the client's.
	UpstreamCredential string
	StreamBufferBytes  int
	DrainDeadline      time.Duration

	// Anthropic, when set, serves the Anthropic Messages API by translating it
	// to Chat Completions in front of an OpenAI-only fleet.
	Anthropic *AnthropicOptions

	// Capture, when set, records every proxied exchange. The router's original
	// job — capture traffic for later replay — survives the merge by wrapping
	// the routing gateway rather than being wired through it.
	Capture CaptureHook

	// LogLevel and LogFormat configure the router's own logger when Log is nil.
	LogLevel  string
	LogFormat string
	Log       *slog.Logger
}

// gatewayConfig, flowConfig and healthConfig translate the public Options into
// the internal structs. Options deliberately names no internal type: cli/
// cannot import them, and a facade whose signature leaks what it is hiding
// would not be one.
func (o Options) gatewayConfig() gateway.Config {
	return gateway.Config{
		APIKey:                o.APIKey,
		MaxBodyBytes:          o.MaxBodyBytes,
		MaxConcurrentRequests: o.MaxConcurrentRequests,
		PathAllowlist:         o.PathAllowlist,
		UserPrefix:            o.UserPrefix,
		CORSOrigins:           o.CORSOrigins,
		DefaultCapacity:       1,
		RetryTimeLimit:        o.RetryTimeLimit,
		NodeQueueDepth:        o.MaxNodeQueueDepth,
	}
}

func (o Options) flowConfig() affinity.Config {
	return affinity.Config{
		NodeConcurrency:     o.NodeConcurrency,
		SoftNodeConcurrency: o.SoftNodeConcurrency,
		TTFTHard:            o.TTFTHard,
		TTFTSoft:            o.TTFTSoft,
		RelativeTTFT:        o.RelativeTTFT,
		RelativeDecode:      o.RelativeDecode,
		CostRouting:         o.CostRouting,
		MoveWeight:          o.MoveWeight,
		RebalanceRatio:      o.RebalanceRatio,
		SplitGuard:          o.SplitGuard,
		TransientFallback:   o.TransientFallback,
		TailTTL:             o.TailTTL,
		RefusalTTL:          o.RefusalTTL,
	}
}

// pdOn reports whether requests are served as P/D legs: with a static P set,
// an elastic one, or both (the static set is then the elastic one's floor).
func (o Options) pdOn() bool { return len(o.PDPrefillBackends) > 0 || o.dynamicPD() }

// The --prefill-split-mode values. reject moves only prefills a backend
// refuses, handing them off through the shared KV tier; pd makes every
// request's prefill leg a job and hands it off over NIXL (dynamic vanilla P/D).
const (
	PrefillSplitReject = "reject"
	PrefillSplitPD     = "pd"
)

// The TTFT-driven P/D defaults, for zero Options fields: the provisioning
// window and its thresholds on the time to the prefill's finish (a static
// 9-of-48 P set runs its legs in ~0.3s; an overloaded one ~3s), and the routing cost of 1,000 prompt tokens a
// prefill node does not hold (100k unknown tokens weigh as 1s of estimated
// leg time).
const (
	DefaultPDTTFTWindow       = 32
	DefaultPDTTFTHigh         = 5 * time.Second
	DefaultPDTTFTLow          = time.Second
	DefaultPDUnknownCostPer1K = 10 * time.Millisecond

	DefaultPDDecodeSampleInterval = 5 * time.Second
	DefaultPDDecodeStarveKV       = 0.95
	DefaultPDDecodeStarveWaiting  = 1
	DefaultPDDecodeStarveFraction = 0.5
	DefaultPDStarvedShrinkGuard   = 5 * time.Second
	DefaultPDStarvedTTFTHigh      = 10 * time.Second

	DefaultPDDecodeIdleKV        = 0.6
	DefaultPDDecodeIdleFraction  = 0.5
	DefaultPDUnderutilTTFTHigh   = 2 * time.Second
	DefaultPDUnderutilWindowTime = 10 * time.Second
)

// dynamicPD reports whether the prefill split runs as dynamic vanilla P/D.
func (o Options) dynamicPD() bool {
	return o.PrefillSplit && o.PrefillSplitMode == PrefillSplitPD
}

// pdDynamicConfig is the prefill split's manager configured for dynamic P/D,
// nil without it or for a route the router does not route within. Its node
// concurrency is the P flow's band: the limit a P node's legs run under.
func (o Options) pdDynamicConfig(transparent bool) *prefill.Config {
	if !o.dynamicPD() || transparent {
		return nil
	}
	_, prefillFlow := o.roleFlowConfigs()
	c := o.splitConfig()
	c.NodeConcurrency = prefillFlow.NodeConcurrency
	c.MinPrefill = o.PrefillMinNodes
	or := func(d, def time.Duration) time.Duration {
		if d > 0 {
			return d
		}
		return def
	}
	c.TTFTWindow = o.PDTTFTWindow
	if c.TTFTWindow <= 0 {
		c.TTFTWindow = DefaultPDTTFTWindow
	}
	c.TTFTWindowTime = o.PDTTFTWindowTime
	c.TTFTHigh = or(o.PDTTFTHigh, DefaultPDTTFTHigh)
	c.TTFTLow = or(o.PDTTFTLow, DefaultPDTTFTLow)
	c.UnknownCostPer1K = or(o.PDUnknownCostPer1K, DefaultPDUnknownCostPer1K)
	c.DecodeSampleInterval = or(o.PDDecodeSampleInterval, DefaultPDDecodeSampleInterval)
	c.StarvedShrinkGuard = or(o.PDStarvedShrinkGuard, DefaultPDStarvedShrinkGuard)
	c.StarvedTTFTHigh = or(o.PDStarvedTTFTHigh, DefaultPDStarvedTTFTHigh)
	orf := func(v, def float64) float64 {
		if v > 0 {
			return v
		}
		return def
	}
	c.StarveKV = orf(o.PDDecodeStarveKV, DefaultPDDecodeStarveKV)
	c.StarveWaiting = orf(o.PDDecodeStarveWaiting, DefaultPDDecodeStarveWaiting)
	c.StarveFraction = orf(o.PDDecodeStarveFraction, DefaultPDDecodeStarveFraction)
	c.IdleKV = orf(o.PDDecodeIdleKV, DefaultPDDecodeIdleKV)
	c.IdleFraction = orf(o.PDDecodeIdleFraction, DefaultPDDecodeIdleFraction)
	c.UnderutilTTFTHigh = or(o.PDUnderutilTTFTHigh, DefaultPDUnderutilTTFTHigh)
	c.UnderutilWindowTime = or(o.PDUnderutilWindowTime, DefaultPDUnderutilWindowTime)
	c.DrainSkipStarved = !o.PDDrainIncludeStarved
	return &c
}

// roleFlowConfigs are the decode and prefill flows under P/D: the global flow
// with each role's band overrides applied. Without P/D both are the global flow.
func (o Options) roleFlowConfigs() (decode, prefillFlow affinity.Config) {
	decode, prefillFlow = o.flowConfig(), o.flowConfig()
	if !o.pdOn() {
		return decode, prefillFlow
	}
	override := func(c *affinity.Config, soft, max int64) {
		if soft > 0 {
			c.SoftNodeConcurrency = soft
		}
		if max > 0 {
			c.NodeConcurrency = max
		}
	}
	override(&decode, o.PDDecodeSoftNodeConcurrency, o.PDDecodeMaxNodeConcurrency)
	override(&prefillFlow, o.PDPrefillSoftNodeConcurrency, o.PDPrefillMaxNodeConcurrency)
	return decode, prefillFlow
}

// prefillConfig is nil with the split off, which is what leaves a backend's
// large-prefill refusal reaching the caller unchanged.
func (o Options) prefillConfig() *prefill.Config {
	if !o.PrefillSplit || o.dynamicPD() {
		return nil
	}
	c := o.splitConfig()
	c.InitialNodes = o.PrefillInitialNodes
	return &c
}

// splitConfig is the prefill split's flags, common to both modes.
func (o Options) splitConfig() prefill.Config {
	return prefill.Config{
		NodeConcurrency:  o.NodeConcurrency,
		NodeBudgetTokens: o.PrefillNodeBudgetTokens,
		BudgetSoft:       o.PrefillBudgetSoft,
		MaxFleetFraction: o.PrefillMaxFleetFraction,
		ConvertAfter:     o.PrefillConvertAfter,
		ReleaseIdle:      o.PrefillReleaseIdle,
		StoreUnitTokens:  o.PrefillStoreUnitTokens,
		DrainMinInterval: o.PrefillDrainMinInterval,
		MaxDraining:      o.PrefillMaxDraining,
	}
}

// pdPrefillFor is the part of the P set that belongs to one route.
//
// A discovery-backed route has no static endpoint list to filter by: its pods
// arrive later, at scheme://PodIP:port, and the named URLs are matched against
// them as they appear. It therefore gets the whole set, and a URL that never
// appears is a warning from the pool, not a startup error.
func (o Options) pdPrefillFor(rt Route) []string {
	if rt.DiscoverySelector != "" {
		return o.PDPrefillBackends
	}
	var out []string
	for _, ep := range rt.Endpoints {
		for _, p := range o.PDPrefillBackends {
			if pd.Normalize(p) == pd.Normalize(ep) {
				out = append(out, ep)
				break
			}
		}
	}
	return out
}

// DefaultSplitGuard is the --cache-split-guard default.
const DefaultSplitGuard = affinity.DefaultSplitGuard

// DefaultMoveWeight is the --move-cost-weight default.
const DefaultMoveWeight = affinity.DefaultMoveWeight

// validateRouting rejects settings that only the affinity ladder honours when
// cost routing is on, so they are never silently ignored. The hard filters
// (max node concurrency and its queue, hard TTFT, rebalance ratio, retry time
// limit, refusal and tail TTLs) apply to both modes.
func (o Options) validateRouting() error {
	if o.MoveWeight < 0 {
		return fmt.Errorf("router: --move-cost-weight must not be negative")
	}
	if !o.CostRouting {
		if o.MoveWeight != 0 && o.MoveWeight != DefaultMoveWeight {
			return fmt.Errorf("router: --move-cost-weight only applies to cost routing; drop --no-cost-routing to use it")
		}
		return nil
	}
	ladderOnly := [...]struct {
		flag string
		set  bool
	}{
		{"--soft-node-concurrency", o.SoftNodeConcurrency != 0},
		{"--soft-ttft-split", o.TTFTSoft != 0},
		{"--relative-ttft-split", o.RelativeTTFT},
		{"--relative-decode-split", o.RelativeDecode},
		{"--transient-fallback-threshold", o.TransientFallback != 0},
		{"--cache-split-guard", o.SplitGuard != 0 && o.SplitGuard != DefaultSplitGuard},
		// The per-role soft limits are the ladder's soft band, which cost
		// routing has no use for; the hard per-role caps are honoured by both.
		{"--pd-prefill-soft-node-concurrency", o.PDPrefillSoftNodeConcurrency != 0},
		{"--pd-decode-soft-node-concurrency", o.PDDecodeSoftNodeConcurrency != 0},
	}
	for _, l := range ladderOnly {
		if l.set {
			return fmt.Errorf("router: %s only applies to the affinity ladder; add --no-cost-routing to use it", l.flag)
		}
	}
	return nil
}

// validatePD rejects a P set that cannot work: combined with the prefill
// split, naming a backend no route has, or leaving a pool without a decode
// node.
func (o Options) validatePD() error {
	bands := [...]struct {
		flag string
		v    int64
	}{
		{"--pd-prefill-soft-node-concurrency", o.PDPrefillSoftNodeConcurrency},
		{"--pd-prefill-max-node-concurrency", o.PDPrefillMaxNodeConcurrency},
		{"--pd-decode-soft-node-concurrency", o.PDDecodeSoftNodeConcurrency},
		{"--pd-decode-max-node-concurrency", o.PDDecodeMaxNodeConcurrency},
	}
	for _, b := range bands {
		switch {
		case b.v < 0:
			return fmt.Errorf("router: %s must not be negative", b.flag)
		case b.v > 0 && !o.pdOn():
			return fmt.Errorf("router: %s needs --pd-prefill-backends or --prefill-split-mode=pd", b.flag)
		}
	}
	switch {
	case o.PrefillInitialNodes < 0:
		return errors.New("router: --prefill-initial-nodes must not be negative")
	case o.PrefillInitialNodes > 0 && (!o.PrefillSplit || o.dynamicPD()):
		return errors.New("router: --prefill-initial-nodes needs --prefill-split with --prefill-split-mode=reject (under pd, --pd-prefill-backends names the starting prefill nodes)")
	}
	switch o.PrefillSplitMode {
	case "", PrefillSplitReject:
	case PrefillSplitPD:
		if !o.PrefillSplit {
			return errors.New("router: --prefill-split-mode=pd needs --prefill-split")
		}
		if o.PDTTFTLow > 0 && o.PDTTFTHigh > 0 && o.PDTTFTLow >= o.PDTTFTHigh {
			return errors.New("router: --pd-ttft-low must be below --pd-ttft-high")
		}
		if o.PDStarvedShrinkGuard > 0 && o.PDStarvedTTFTHigh > 0 && o.PDStarvedShrinkGuard > o.PDStarvedTTFTHigh {
			return errors.New("router: --pd-starved-shrink-guard must not be above --pd-starved-ttft-high")
		}
	default:
		return fmt.Errorf("router: --prefill-split-mode %q: want %s or %s", o.PrefillSplitMode, PrefillSplitReject, PrefillSplitPD)
	}
	if o.PDOnReject {
		switch {
		case o.PrefillSplit:
			return errors.New("router: --pd-on-reject uses the static --pd-prefill-backends set; it cannot be combined with --prefill-split (either mode)")
		case len(o.PDPrefillBackends) == 0:
			return errors.New("router: --pd-on-reject needs --pd-prefill-backends")
		}
	}
	if !o.pdOn() {
		return nil
	}
	decode, prefillFlow := o.roleFlowConfigs()
	for _, r := range []struct {
		role      string
		soft, max int64
		c         affinity.Config
	}{
		{"prefill", o.PDPrefillSoftNodeConcurrency, o.PDPrefillMaxNodeConcurrency, prefillFlow},
		{"decode", o.PDDecodeSoftNodeConcurrency, o.PDDecodeMaxNodeConcurrency, decode},
	} {
		if r.soft == 0 && r.max == 0 {
			continue
		}
		if r.c.SoftNodeConcurrency > 0 && r.c.NodeConcurrency <= 0 {
			return fmt.Errorf("router: the %s soft node concurrency needs a max node concurrency", r.role)
		}
		if r.c.SoftNodeConcurrency >= r.c.NodeConcurrency && r.c.SoftNodeConcurrency > 0 {
			return fmt.Errorf("router: the %s soft node concurrency (%d) must be below its max (%d)",
				r.role, r.c.SoftNodeConcurrency, r.c.NodeConcurrency)
		}
	}
	if o.PrefillSplit && !o.dynamicPD() {
		return errors.New("router: --pd-prefill-backends and --prefill-split are mutually exclusive unless --prefill-split-mode=pd")
	}
	for _, p := range o.PDPrefillBackends {
		found := false
		for _, rt := range o.Routes {
			// A discovered pool's members are unknown until it syncs, so the
			// URL may be one of them; the pool warns if it never is.
			found = found || rt.DiscoverySelector != ""
			for _, ep := range rt.Endpoints {
				found = found || pd.Normalize(ep) == pd.Normalize(p)
			}
		}
		if !found {
			return fmt.Errorf("router: --pd-prefill-backends %q is not one of the routes' backends", p)
		}
	}
	for _, rt := range o.Routes {
		if n := len(o.pdPrefillFor(rt)); n > 0 && n >= len(rt.Endpoints) && rt.DiscoverySelector == "" {
			return fmt.Errorf("router: route %q has no decode backend left after --pd-prefill-backends", rt.Patterns)
		}
	}
	return nil
}

func (o Options) healthConfig() health.Config {
	return health.Config{
		Interval: o.HealthInterval, UnhealthyInterval: o.HealthUnhealthy,
		Timeout: o.HealthTimeout, Path: o.HealthPath,
		FailureThreshold: 3, SuccessThreshold: 2,
	}
}

// withDefaults fills what an operator did not set. These used to live in the
// deleted config loader; they belong here, next to the thing that needs them,
// rather than in a layer everything had to construct before it could start.
//
// The health defaults in particular are not optional: a zero probe interval
// panics the ticker, which is a poor way to learn a field was missed.
func (o Options) withDefaults() Options {
	if o.HealthInterval <= 0 {
		o.HealthInterval = 15 * time.Second
	}
	if o.HealthUnhealthy <= 0 || o.HealthUnhealthy > o.HealthInterval {
		o.HealthUnhealthy = min(time.Second, o.HealthInterval)
	}
	if o.HealthTimeout <= 0 || o.HealthTimeout >= o.HealthInterval {
		// A timeout at or above the interval lets probes fall behind forever,
		// which is how v1's health state went stale indefinitely (HLT-2).
		o.HealthTimeout = o.HealthInterval / 2
	}
	if o.HealthPath == "" {
		o.HealthPath = "/health"
	}
	if o.MaxAttempts < 1 {
		o.MaxAttempts = 2
	}
	if o.StreamBufferBytes <= 0 {
		o.StreamBufferBytes = 64 << 10
	}
	if o.DrainDeadline <= 0 {
		o.DrainDeadline = 60 * time.Second
	}
	if o.MaxBodyBytes <= 0 {
		o.MaxBodyBytes = 64 << 20
	}
	return o
}

// Run builds the router and serves until ctx is done.
func Run(ctx context.Context, opts Options) error {
	h, err := Handler(ctx, opts)
	if err != nil {
		return err
	}
	return runServers(ctx, opts, h)
}

// Handler builds the routing handler and starts each pool's background work,
// without owning a listener. Exposed so a test — or an embedder — can drive the
// real router through httptest rather than a port.
func Handler(ctx context.Context, opts Options) (http.Handler, error) {
	log := opts.Log
	if log == nil {
		log = slog.Default()
	}
	if len(opts.Routes) == 0 {
		return nil, errors.New("router: no routes configured; give --route or --backends")
	}
	opts = opts.withDefaults()
	if opts.APIKeyFile != "" {
		b, err := os.ReadFile(opts.APIKeyFile)
		if err != nil {
			return nil, fmt.Errorf("api key file: %w", err)
		}
		opts.APIKey = strings.TrimSpace(string(b))
		if opts.APIKey == "" {
			return nil, fmt.Errorf("api key file %s is empty", opts.APIKeyFile)
		}
	}

	if err := opts.validateRouting(); err != nil {
		return nil, err
	}
	if err := opts.validatePD(); err != nil {
		return nil, err
	}

	// One dialect, registered at the wiring layer rather than as a package side
	// effect, so what is compiled in is explicit (API-3).
	//
	// Once per process: registration panics on a duplicate, and Handler is
	// callable more than once — a test builds several routers, and an embedder
	// may too. The registry is process-global, so this is the one piece of
	// wiring that cannot be per-router.
	d := openai.New()
	registerDialectOnce.Do(func() { dialect.Register(d) })

	clk := clock.Real{}
	// "auto" is the default: it only rewrites when a pool serves exactly one
	// model, which is the case where rewriting cannot send a request somewhere
	// the operator did not intend.
	autoMode := opts.AutoModel
	if autoMode == "" {
		autoMode = autoModelAuto
	}

	var rules []routing.Rule
	var pools []*pool.Pool
	var discovered []*routing.ModelSet
	// Endpoints the startup probe identified as NOT vLLM — a hosted API, most
	// often. The aggregator is told about these so it never asks them for
	// counters they do not have; everything else it works out by scraping,
	// which is what lets a pod added by discovery contribute at all.
	var notEngine []string

	for i, rt := range opts.Routes {
		name := rt.Name
		if name == "" {
			if rt.DiscoverModels {
				name = fmt.Sprintf("discover-%d", i)
			} else {
				name = poolName(rt.Patterns, i)
			}
		}
		var backends []pool.Backend
		// unmanaged counts endpoints the router cannot probe — a hosted API, or
		// anything else that answers neither vLLM metrics nor a model listing.
		unmanaged := 0
		for _, ep := range rt.Endpoints {
			// A backend URL ending in /v1 is almost always a mistake, and it
			// degrades SILENTLY: the router appends the dialect's own paths, so
			// proxying still works, but every probe becomes /v1/health,
			// /v1/metrics or /v1/v1/models and 404s. The endpoint is then
			// classified a hosted API, marked passive, and never actively
			// health-checked — serving fine until it dies, and then still
			// serving as far as the router knows.
			if isRedundantV1(ep) {
				log.Warn("backend URL ends in /v1; the router appends the API path itself, "+
					"so health, metrics and model discovery will all 404 against it. "+
					"Drop the suffix.", "endpoint", ep)
			}
			passive := rt.Passive
			// A pool bound to its only model is one the router manages, whatever
			// the endpoint answers right now. Classifying it by a startup probe
			// would turn an upstream that is merely down into a transparent proxy
			// for the life of the process, and names would never be rewritten.
			if !passive && !(autoMode == autoModelOnly && rt.RewriteModel == "") {
				isEngine := probeIsEngine(ctx, ep, log)
				passive = !isEngine
				if !isEngine {
					notEngine = append(notEngine, ep)
				}
			}
			if passive {
				unmanaged++
			}
			backends = append(backends, pool.Backend{URL: ep, Passive: passive})
		}

		// A route becomes a plain proxy when the router owns nothing about it to
		// manage: one upstream it cannot probe, and no discovery that could add a
		// second. Then affinity has no choice to make, retry has nowhere to go,
		// and the circuit breaker's only effect is to answer 503 in place of what
		// the provider actually said. See proxy.Relay.
		//
		// The single-endpoint condition is load-bearing, not a simplification. Two
		// unmanaged endpoints ARE a fleet the router manages: it picks between
		// them, and then it needs the breaker to notice one has died and the retry
		// to send the request to the other. Dropping both there would leave a dead
		// endpoint in rotation permanently, because passive health never changes
		// on its own.
		transparent := len(rt.Endpoints) == 1 && unmanaged == 1 && rt.DiscoverySelector == ""
		flow, pflow := opts.roleFlowConfigs()
		flow.PoolName = name
		flow.Clock = clk
		pflow.PoolName = name
		pflow.Clock = clk

		p, err := pool.New(pool.Config{
			Name:            name,
			Backends:        backends,
			Flow:            flow,
			PDPrefillFlow:   &pflow,
			Health:          opts.healthConfig(),
			DefaultCapacity: 1,
			DefaultDialect:  d.ID(),
			DrainDeadline:   opts.DrainDeadline,
			PrefillSplit:    opts.prefillConfig(),
			PDPrefill:       opts.pdPrefillFor(rt),
			PDDynamic:       opts.pdDynamicConfig(transparent),
			PDOnReject:      opts.PDOnReject && len(opts.pdPrefillFor(rt)) > 0,
		}, clk, log)
		if err != nil {
			return nil, err
		}
		if rt.DiscoverySelector != "" {
			if err := startPodDiscovery(ctx, opts, rt, p, log); err != nil {
				return nil, fmt.Errorf("pool %q discovery: %w", name, err)
			}
		}
		pools = append(pools, p)
		cred := ""
		if rt.CredentialFile != "" {
			b, err := os.ReadFile(rt.CredentialFile)
			if err != nil {
				return nil, fmt.Errorf("pool %q credential: %w", name, err)
			}
			// Trimmed: a secret written by kubectl or an editor usually ends in
			// a newline, and sending that in a header is a confusing 401.
			cred = strings.TrimSpace(string(b))
			if cred == "" {
				return nil, fmt.Errorf("pool %q credential file %s is empty", name, rt.CredentialFile)
			}
		}
		rule := routing.Rule{
			Patterns:                routing.NormalizePatterns(rt.Patterns),
			Pool:                    p,
			RewriteModel:            rt.RewriteModel,
			StripAuth:               rt.StripAuth,
			Credential:              cred,
			ForwardClientCredential: rt.ForwardClientCredential,
			Transparent:             transparent,
		}
		var discoverSet *routing.ModelSet
		if rt.DiscoverModels {
			// A route with no patterns of its own claims exactly what its
			// backend serves, learned by the same probe that resolves the
			// auto-model rewrite. The discovered set also tells the Messages
			// translation which models are local, which is what makes a bare
			// 'discover => url' translate the fleet and leave the rest alone.
			discoverSet = &routing.ModelSet{}
			rule.Patterns = nil
			rule.Models = discoverSet
		}
		// Discovery only has something to add when the operator was not
		// explicit. It runs in the background against the POOL, and only once a
		// backend is healthy — see automodel.go for why both of those matter.
		//
		// Never for a transparent route: the model the caller named is the model
		// the provider is being asked for, and rewriting it would be the router
		// editing a request it has undertaken to pass through. The probe would
		// also be futile — a hosted listing needs a credential this has none of.
		discoverModels := rt.DiscoverModels && !transparent
		if rt.RewriteModel == "" && autoMode == autoModelOnly {
			rule.AutoModel = &atomic.Pointer[string]{}
			rule.Refusal = &atomic.Pointer[string]{}
			only := &onlyModel{pool: p.Name, model: rule.AutoModel, refusal: rule.Refusal, log: log}
			// Stored directly: not knowing yet is every startup, not an error.
			pending := "the upstream has not said which model it serves yet"
			rule.Refusal.Store(&pending)
			go only.follow(ctx, p.Registry, cred, opts.healthConfig().Interval)
		} else if rt.RewriteModel == "" && autoMode != autoModelOff && !transparent {
			rule.AutoModel = &atomic.Pointer[string]{}
			go resolveAutoModel(ctx, autoMode, p.Name, p.Registry, cred, rule.AutoModel, log)
		}
		if discoverModels {
			// The listing probe runs behind the health check, same ordering as
			// auto-model: a hosted API with no listing answers once, and this
			// is bounded the same way.
			go resolveModelSet(ctx, p.Name, p.Registry, cred, rule.Models, log)
		}
		if discoverSet != nil {
			discovered = append(discovered, discoverSet)
		}
		rules = append(rules, rule)
	}

	tbl, err := routing.NewTable(rules)
	if err != nil {
		return nil, err
	}

	px := proxy.New(proxy.Config{
		MaxAttempts:        opts.MaxAttempts,
		UpstreamCredential: opts.UpstreamCredential,
		StreamBufferBytes:  opts.StreamBufferBytes,
		RequestTimeout:     opts.RequestTimeout,
		IdleTimeout:        opts.IdleTimeout,
	})

	// Declared here, assigned below once the endpoint set is known: the metrics
	// handler closes over it and is read only at request time, long after.
	var agg *vllmmetrics.Aggregator

	// ONE handler value, mounted wherever /metrics is served.
	//
	// Two construction sites would each re-derive their own encoding, which is
	// precisely how a compressed exposition ended up with plain text appended
	// after it. Building it once makes that impossible by construction rather
	// than by both sites remembering.
	metricsHandler := metricsExposition(func() *vllmmetrics.Aggregator { return agg })

	gwCfg := opts.gatewayConfig()
	// A keyless router is a dev or benchmark deployment — an API key is the
	// production shape — and there /metrics is also mounted on the SERVING port.
	//
	// Not a revert of the refusal that used to live there. That removed a
	// passthrough which proxied the scrape to ONE backend and returned its
	// counters as though they were the fleet's; this serves the same correct
	// aggregate the metrics listener serves. What it buys is that a client
	// deriving its scrape target from the serving endpoint — which is what every
	// benchmark does, by stripping /v1 and appending /metrics — resolves without
	// being told a second address. Being told a second address is a step that
	// gets skipped, and the run then records nothing while looking healthy.
	//
	// With a key set the refusal stands: the serving listener is then the
	// user-facing one, and fleet size, backend identity and per-backend load are
	// not a caller's business (GW-13).
	if opts.APIKey == "" {
		gwCfg.MetricsHandler = metricsHandler
		if opts.DisableVLLMMetrics {
			// Aggregation is on by default, so this warns about the state an
			// operator chose rather than one they forgot. The scrape resolves
			// and returns a well-formed exposition carrying the router's own
			// counters and none of the upstream ones, and a client reading
			// cache-source totals from it records zeros that look exactly like
			// an idle fleet.
			slog.Warn("/metrics is served on the inference listener because no API key is set, "+
				"but --no-vllm-metrics turned upstream aggregation off: a scrape here returns "+
				"the router's own metrics only, and a client reading cache-source totals from "+
				"it will record zeros indistinguishable from an idle fleet.",
				"listen", opts.Listen)
		}
	}
	gw := gateway.New(gwCfg, tbl, px, d)

	var inner http.Handler = gw
	if opts.Anthropic != nil {
		opts.Anthropic.Discovered = append(opts.Anthropic.Discovered, discovered...)
		ah, err := opts.Anthropic.middleware(opts, gw, log)
		if err != nil {
			return nil, err
		}
		inner = ah
	}
	handler := captureMiddleware(opts.Capture, inner)

	// Per-backend series (in-flight, requests) are derived from the live pool
	// snapshots at scrape time and dropped after a backend has been down for
	// metrics.BackendSeriesRetention.
	var seriesSrcs []func() []metrics.SeriesBackend
	for _, p := range pools {
		reg := p.Registry
		seriesSrcs = append(seriesSrcs, func() []metrics.SeriesBackend {
			bs := reg.Snapshot().Backends
			out := make([]metrics.SeriesBackend, len(bs))
			for i, b := range bs {
				out[i] = b
			}
			return out
		})
	}
	metrics.BackendSeriesCollector.SetSources(seriesSrcs...)

	for _, p := range pools {
		p.Run(ctx)
	}
	// Fleet load, summarised across every pool so a dashboard does not need a
	// PromQL aggregation just to see whether the fleet is balanced. Computed
	// over AVAILABLE backends only — the same set routing chooses among — so a
	// dead or draining one holding stale load cannot skew it.
	go func() {
		t := time.NewTicker(10 * time.Second)
		defer t.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-t.C:
				publishFleetLoad(pools)
			}
		}
	}()

	if !opts.DisableVLLMMetrics {
		agg = vllmmetrics.New(vllmmetrics.Config{
			Interval: opts.VLLMMetricsInterval,
			Names:    opts.VLLMMetricsNames,
		})
		// Endpoints known at startup NOT to be vLLM are retired immediately, so a
		// hosted API in the same router is never asked for counters it does not
		// have. Everything else is discovered by scraping and latched off after
		// two barren cycles.
		for _, ep := range notEngine {
			agg.Retire(ep)
		}
		// THE LIVE REGISTRY, not a list frozen at startup.
		//
		// This used to close over the endpoints that answered the vLLM probe
		// during construction, which meant a pool populated by pod discovery
		// contributed nothing at all — the probe runs over statically configured
		// endpoints, and a `pods:` selector has none. The router then either
		// exported no upstream counters or, with one static endpoint configured,
		// exported that single pod's numbers as though they were the fleet's.
		// Neither is distinguishable from working if you do not already know the
		// fleet's true totals.
		eps := func() []string {
			seen := map[string]bool{}
			var out []string
			for _, p := range pools {
				for _, b := range p.Registry.Snapshot().Backends {
					if seen[b.URL] {
						continue
					}
					seen[b.URL] = true
					out = append(out, b.URL)
				}
			}
			return out
		}
		// The count is a snapshot of a set that is about to change, so an empty
		// one says so explicitly. A pool populated by pod discovery has nothing
		// in it yet at this point, and "backends=0" beside "aggregating" reads
		// as nothing to scrape — the same absent-versus-zero misreading that has
		// already cost this project fleet time.
		if n := len(eps()); n > 0 {
			log.Info("aggregating upstream vLLM metrics from the live backend set",
				"backends", n, "interval", agg.Interval())
		} else {
			log.Info("aggregating upstream vLLM metrics from the live backend set, which is "+
				"empty right now: discovery and health populate it, and the aggregator re-reads "+
				"it every cycle rather than freezing this list",
				"backends", 0, "interval", agg.Interval())
		}
		go agg.Run(ctx, eps)
		// Coverage is published continuously, not just announced at startup. A
		// fleet that goes entirely unreachable mid-run produces exactly the flat
		// totals an idle one does, and the gauge is the only thing that
		// separates them.
		go func() {
			t := time.NewTicker(agg.Interval())
			defer t.Stop()
			for {
				select {
				case <-ctx.Done():
					return
				case <-t.C:
				}
				contributing, asked := agg.Coverage()
				metrics.VLLMMetricsEndpoints.WithLabelValues("contributing").Set(float64(contributing))
				metrics.VLLMMetricsEndpoints.WithLabelValues("asked").Set(float64(asked))
			}
		}()
	}

	// Metrics, the live KV map and the kubelet's probes on their own listener:
	// diagnostic surface, never reachable on the inference path (GW-13).
	if opts.MetricsListen == "" {
		log.Warn("no metrics listener, so /readiness and /liveness are not served " +
			"anywhere: they carry operational detail and are not exposed on the " +
			"inference listener. Set --metrics-listen to probe this router.")
	}
	if opts.MetricsListen != "" {
		mux := http.NewServeMux()
		mux.Handle("/metrics", metricsHandler)
		// The kubelet's probes live here, not on the inference listener: their
		// answer is operational detail — fleet size, health, and why the router
		// is not ready — and a user-facing router is routinely unauthenticated.
		mux.Handle("/liveness", gw.ProbeHandler())
		mux.Handle("/readiness", gw.ProbeHandler())
		mux.Handle("/health", gw.ProbeHandler())
		mux.Handle("/healthz", gw.ProbeHandler())
		mux.Handle("/livez", gw.ProbeHandler())
		mux.HandleFunc("/router-viz", viz.PageHandler())
		// One KV map per pool; the page takes ?pool=, defaulting to the first.
		mux.HandleFunc("/router-viz/data", vizData(pools))
		srv := &http.Server{
			Addr: opts.MetricsListen, Handler: mux,
			ReadHeaderTimeout: 5 * time.Second,
		}
		go func() {
			if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
				log.Error("metrics listener failed", "err", err)
			}
		}()
		// Shut down on ctx, NOT on a defer here: Handler returns as soon as the
		// handler is built, so a deferred Shutdown would close this listener
		// immediately and /metrics would answer nothing for the process's whole
		// life.
		go func() {
			<-ctx.Done()
			shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			_ = srv.Shutdown(shutCtx)
		}()
	}

	for _, r := range tbl.Rules() {
		log.Info("route", "rule", r.String())
	}

	return handler, nil
}

func runServers(ctx context.Context, opts Options, handler http.Handler) error {
	log := opts.Log
	if log == nil {
		log = slog.Default()
	}
	srv := &http.Server{
		Addr: opts.Listen, Handler: handler,
		ReadHeaderTimeout: 15 * time.Second,
	}
	errCh := make(chan error, 1)
	go func() {
		attrs := []any{"listen", opts.Listen,
			"metrics", opts.MetricsListen, "signals", opts.signalsLog()}
		if opts.prefillConfig() != nil {
			budget := "hard"
			if opts.PrefillBudgetSoft {
				budget = "soft"
			}
			attrs = append(attrs, "prefill_budget", budget)
			if opts.PrefillInitialNodes > 0 {
				attrs = append(attrs, "prefill_initial_nodes", opts.PrefillInitialNodes)
			}
		}
		log.Info("router listening", attrs...)
		errCh <- srv.ListenAndServe()
	}()

	select {
	case err := <-errCh:
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	case <-ctx.Done():
	}

	// Drain: stop accepting, let in-flight requests finish.
	shutCtx, cancel := context.WithTimeout(context.Background(), opts.DrainDeadline)
	defer cancel()
	return srv.Shutdown(shutCtx)
}

// vizData serves the KV map for one pool, selected by ?pool= and defaulting to
// the first — the only one on a single-pool router.
func vizData(pools []*pool.Pool) http.HandlerFunc {
	byName := map[string]*pool.Pool{}
	for _, p := range pools {
		byName[p.Name] = p
	}
	return func(w http.ResponseWriter, r *http.Request) {
		p := pools[0]
		if name := r.URL.Query().Get("pool"); name != "" {
			got, ok := byName[name]
			if !ok {
				http.Error(w, "unknown pool "+name, http.StatusNotFound)
				return
			}
			p = got
		}
		var src viz.DataSource = p.Flow
		if p.Split != nil {
			src = splitSource{inner: p.Flow, m: p.Split}
		}
		if p.PD != nil {
			src = pdSource{inner: p.Flow, set: p.PD}
		}
		viz.DataHandler(src)(w, r)
	}
}

// pdSource labels each backend with its P/D role. Mode reuses the prefill
// split's field: "prefill" for a P node, "decode" for a D node.
type pdSource struct {
	inner viz.DataSource
	set   *pd.Set
}

func (s pdSource) Snapshot(opts viz.SnapshotOptions) viz.Snapshot {
	if s.set.Dynamic != nil {
		// The dynamic P set's roles change at run time; show them, with the
		// manager's pending tokens and counters, as for the prefill split.
		snap := splitSource{inner: s.inner, m: s.set.Dynamic}.Snapshot(opts)
		for i := range snap.Backends {
			snap.Backends[i].Mode = s.set.Role(&registry.Backend{URL: snap.Backends[i].URL})
		}
		return snap
	}
	snap := s.inner.Snapshot(opts)
	for i := range snap.Backends {
		snap.Backends[i].Mode = s.set.Role(&registry.Backend{URL: snap.Backends[i].URL})
	}
	return snap
}

// splitSource adds the prefill split's node modes and counters to the KV map.
type splitSource struct {
	inner viz.DataSource
	m     *prefill.Manager
}

func (s splitSource) Snapshot(opts viz.SnapshotOptions) viz.Snapshot {
	snap := s.inner.Snapshot(opts)
	st := s.m.State()
	byURL := make(map[string]prefill.NodeState, len(st.Nodes))
	for _, n := range st.Nodes {
		byURL[n.URL] = n
	}
	for i := range snap.Backends {
		n, ok := byURL[snap.Backends[i].URL]
		snap.Backends[i].Mode = prefill.Decode.String()
		if ok {
			snap.Backends[i].Mode = n.Mode
			snap.Backends[i].PendingPrefillTokens = n.PendingTokens
		}
	}
	snap.Prefill = &viz.PrefillSplit{
		NodeBudgetTokens: st.NodeBudgetTokens, MaxFleetFraction: st.MaxFleetFraction,
		Rejections: st.Rejections, Jobs: st.Jobs, JobsFailed: st.JobsFailed,
		Conversions: st.Conversions, Releases: st.Releases, BypassFallbacks: st.BypassFallbacks,
	}
	return snap
}

// isRedundantV1 reports whether a backend URL's path is exactly "/v1" — the
// redundant suffix people write out of OpenAI base_url habit.
//
// Deliberately not "ends in /v1": a base path that ends in a version segment
// after something else, like "/inference/v1", is a real sub-mounted API base
// and composes correctly. Only a bare "/v1" is certainly a mistake, because the
// router already appends the API path itself.
func isRedundantV1(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	return strings.TrimRight(u.Path, "/") == "/v1"
}

// probeIsEngine asks an endpoint, ONCE, whether it looks like a self-hosted
// inference engine (vLLM or SGLang): it exports that engine's own metrics, or
// failing that answers GET /v1/models.
//
// Once, and never again. A failed probe is latched by simply not being
// repeated — there is no retry loop and no ticker. An endpoint that is not
// vLLM will never become vLLM, and a router that kept asking would spend a
// request per interval per endpoint forever to learn the same thing. That
// retry-forever shape is exactly what the benchmark's vLLM metrics sampler
// does today, logging "unavailable — still polling every 1m0s" against an
// endpoint that will never answer.
//
// The consequence of guessing wrong is small and self-correcting in the safe
// direction: a false negative means passive health, so the endpoint is still
// served, its health inferred from real traffic instead of probes. A false
// positive would mean probing /health on something that lacks it, which is why
// the probe asks for the thing vLLM definitely serves rather than sniffing.
// knownHostedProviders are APIs that are never a vLLM instance and never
// expose a liveness path. They are recognised by host so the router does not
// conclude "unreachable" from the two things it cannot do to them: read
// vllm: metrics, and probe /health.
//
// Without this they still end up passive — the probe fails and the fallback is
// correct — but at the cost of two requests over the internet per endpoint at
// startup, and a log line that reads like a problem. Naming them makes the
// intent explicit and the startup silent.
//
// A miss is harmless: an unlisted provider takes the probe path and lands in
// the same place. This is an optimisation and a clarity measure, not a
// correctness dependency, which is why it is a short list rather than an
// exhaustive one.
var knownHostedProviders = []string{
	"api.anthropic.com",
	"api.openai.com",
	"generativelanguage.googleapis.com",
	"api.mistral.ai",
	"api.cohere.ai",
	"api.groq.com",
	"openrouter.ai",
	"api.deepseek.com",
	"api.x.ai",
	"bedrock-runtime",  // AWS Bedrock, region-prefixed
	"openai.azure.com", // Azure OpenAI, tenant-prefixed
}

// IsKnownHostedProvider reports whether the endpoint is a hosted API we already
// know cannot be probed.
func IsKnownHostedProvider(endpoint string) bool {
	u, err := url.Parse(endpoint)
	if err != nil {
		return false
	}
	host := strings.ToLower(u.Hostname())
	for _, known := range knownHostedProviders {
		if host == known || strings.Contains(host, known) {
			return true
		}
	}
	return false
}

func probeIsEngine(ctx context.Context, endpoint string, log *slog.Logger) bool {
	if IsKnownHostedProvider(endpoint) {
		log.Info("known hosted provider: passive health, no probe",
			"endpoint", endpoint)
		return false
	}
	// /metrics FIRST, because it is the question that actually matters and the
	// only one whose answer is unambiguous.
	//
	// Wire format and engine are independent: a vLLM instance may be fronted so
	// it accepts Anthropic-format messages, and it still serves vLLM's own
	// Prometheus metrics at /metrics either way. Deciding "is this vLLM" from
	// which request schema it accepts would therefore get exactly that
	// deployment wrong — it would be classed a hosted API and its metrics left
	// unread. What identifies the engine is the engine's own metric names.
	if body, ok := probeGet(ctx, registry.ResolveURL(endpoint, "/metrics"), log); ok && (strings.Contains(body, "vllm:") || strings.Contains(body, "sglang:")) {
		return true
	}
	// Otherwise fall back to the OpenAI model listing. This is a weaker signal —
	// plenty of things serve it — but it is enough to decide the only thing
	// riding on this: whether active health probing can work.
	_, ok := probeGet(ctx, registry.ResolveURL(endpoint, "/v1/models"), log)
	if !ok {
		log.Info("endpoint looks like neither a vLLM instance nor an OpenAI model server; "+
			"treating as passive", "endpoint", endpoint)
	}
	return ok
}

// probeGet performs one bounded GET and returns a prefix of the body. It never
// retries: see probeIsEngine.
func probeGet(ctx context.Context, url string, log *slog.Logger) (string, bool) {
	probeCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(probeCtx, http.MethodGet, url, nil)
	if err != nil {
		return "", false
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", false
	}
	defer resp.Body.Close()
	// Bounded: /metrics on a busy vLLM is large, and this only needs to spot a
	// metric-name prefix near the top.
	b, _ := io.ReadAll(io.LimitReader(resp.Body, 16<<10))
	if resp.StatusCode != http.StatusOK {
		return "", false
	}
	return string(b), true
}

// startPodDiscovery populates a pool from pods matching a label selector.
//
// It only ever PROPOSES backends; the registry decides admission and health
// decides eligibility (SD-4), so a discovered pod is not routed to until it
// passes the same checks a statically configured one does.
func startPodDiscovery(ctx context.Context, opts Options, rt Route, p *pool.Pool, log *slog.Logger) error {
	// In-cluster only. There was a --discover-kubeconfig for running the router
	// outside a cluster, and once the namespace became "whatever namespace this
	// pod is in" that flag could not work: out of a pod there is no service
	// account file to read it from, so discovery failed before it started. A
	// flag that cannot do what it says is worse than no flag.
	client, err := k8sdisc.NewInClusterOrKubeconfig("")
	if err != nil {
		return err
	}
	// Always the router's OWN namespace. There is no option for another one:
	// reading pods across namespaces needs a ClusterRole, and a standing
	// cluster-wide read for every router is a poor trade for a case that a
	// second router in the other namespace covers. Keeping it namespaced is
	// what keeps the RBAC a plain Role.
	//
	// Kubernetes publishes the namespace to every pod through the service
	// account, the same place the token comes from.
	b, err := os.ReadFile("/var/run/secrets/kubernetes.io/serviceaccount/namespace")
	if err != nil {
		return fmt.Errorf("pod discovery needs to run in a pod: %w", err)
	}
	ns := strings.TrimSpace(string(b))
	// The historical default, kept: a pod that declares no port of its own
	// still needs one, and 8000 is what a vLLM listens on.
	port := rt.DiscoveryPort
	if port <= 0 {
		port = 8000
	}
	d, err := k8sdisc.New(k8sdisc.Config{
		Mode:            k8sdisc.ModePod,
		Namespace:       ns,
		Selector:        rt.DiscoverySelector,
		Port:            port,
		PortName:        rt.DiscoveryPortName,
		Scheme:          "http",
		DefaultCapacity: 1,
		DefaultDialect:  "openai",
	}, client, p.Registry, log.With("pool", p.Name))
	if err != nil {
		return err
	}
	go func() {
		if err := d.Run(ctx); err != nil && ctx.Err() == nil {
			log.Error("discovery stopped", "pool", p.Name, "err", err)
		}
	}()
	log.Info("discovering pods by label", "pool", p.Name, "selector", rt.DiscoverySelector,
		"namespace", ns)
	return nil
}

func publishFleetLoad(pools []*pool.Pool) {
	var sum, max, min float64
	n := 0
	for _, p := range pools {
		for _, b := range p.Registry.Snapshot().Backends {
			if !b.Available() {
				continue
			}
			l := b.NormalizedLoad()
			if n == 0 || l > max {
				max = l
			}
			if n == 0 || l < min {
				min = l
			}
			sum += l
			n++
		}
	}
	if n == 0 {
		return
	}
	metrics.WorkerLoadAvg.Set(sum / float64(n))
	metrics.WorkerLoadMax.Set(max)
	metrics.WorkerLoadMin.Set(min)
}

func poolName(patterns string, i int) string {
	p := strings.TrimSpace(patterns)
	if p == "" || p == "*" {
		return affinity.DefaultPoolName
	}
	p = strings.ReplaceAll(p, ",", "-")
	if p == "" {
		return fmt.Sprintf("pool-%d", i)
	}
	return p
}

// signalsLog is the startup signal summary: one per role under P/D, since the
// roles may run different concurrency bands.
func (o Options) signalsLog() string {
	decode, prefillFlow := o.roleFlowConfigs()
	if !o.pdOn() {
		return signalSummary(decode)
	}
	return fmt.Sprintf("prefill=[%s] decode=[%s]", signalSummary(prefillFlow), signalSummary(decode))
}

// signalSummary renders the enabled capacity signals for the startup log. An
// operator could not otherwise tell from the router's own output which are on.
func signalSummary(c affinity.Config) string {
	out := "refused"
	if c.NodeConcurrency > 0 {
		// The soft limit is normalised away when it cannot bind, so printing it
		// only when it survived tells the operator whether the value they passed
		// was accepted rather than merely received.
		if c.SoftNodeConcurrency > 0 {
			out += fmt.Sprintf(",concurrency=%d..%d", c.SoftNodeConcurrency, c.NodeConcurrency)
		} else {
			out += fmt.Sprintf(",concurrency=%d", c.NodeConcurrency)
		}
	}
	if c.TTFTSoft > 0 || c.TTFTHard > 0 {
		out += fmt.Sprintf(",ttft=%v..%v", c.TTFTSoft, c.TTFTHard)
	}
	if c.RelativeTTFT {
		out += ",relative-ttft"
	}
	if c.RelativeDecode {
		out += ",relative-decode"
	}
	if c.CostRouting {
		out += ",cost-routing"
	}
	if c.RebalanceRatio > 0 {
		out += fmt.Sprintf(",imbalance=%.3g", c.RebalanceRatio)
	}
	return out
}

// metricsBuffer captures a handler's output so a second writer can append to it
// before anything reaches the wire.
type metricsBuffer struct {
	hdr    http.Header
	buf    *bytes.Buffer
	status int
}

func (m *metricsBuffer) Header() http.Header         { return m.hdr }
func (m *metricsBuffer) Write(b []byte) (int, error) { return m.buf.Write(b) }
func (m *metricsBuffer) WriteHeader(code int)        { m.status = code }

// acceptsGzip reports whether the client offered gzip, matching the token
// rather than the raw string so "x-gzip" or "gzipfoo" cannot false-positive.
func acceptsGzip(r *http.Request) bool {
	for _, part := range strings.Split(r.Header.Get("Accept-Encoding"), ",") {
		name, _, _ := strings.Cut(strings.TrimSpace(part), ";")
		if strings.EqualFold(name, "gzip") {
			return true
		}
	}
	return false
}

// metricsExposition renders the router's own collectors and, when upstream
// aggregation is on, the vLLM totals, into ONE body encoded ONCE.
//
// The aggregator arrives through a func because it is built after the gateway
// that mounts this: read at request time, by which point setup is long done.
//
// Upstream totals are appended to the router's own exposition so a single
// scrape target covers both. They are rendered rather than registered as
// collectors because their names and labels come from the upstreams, not from
// anything declared here — but that means a second writer touches the response
// after the Prometheus handler has finished, and that handler negotiates
// compression. Letting it compress and then appending plain text yields [gzip
// member][plain text]: a Go client reads the appended bytes as a malformed
// second member and fails with "gzip: invalid header", while a client that
// sends no Accept-Encoding succeeds. So the Prometheus handler renders
// uncompressed and the encoding is chosen here, with the whole body in hand.
func metricsExposition(agg func() *vllmmetrics.Aggregator) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body bytes.Buffer
		rec := &metricsBuffer{hdr: http.Header{}, buf: &body, status: http.StatusOK}
		metrics.Handler(metrics.Registry()).ServeHTTP(rec, r)
		if a := agg(); a != nil {
			_ = a.Render(&body)
		}

		h := w.Header()
		for k, v := range rec.hdr {
			h[k] = v
		}
		h.Del("Content-Length") // the buffer's length is the real one
		if acceptsGzip(r) {
			h.Set("Content-Encoding", "gzip")
			w.WriteHeader(rec.status)
			zw := gzip.NewWriter(w)
			_, _ = zw.Write(body.Bytes())
			_ = zw.Close()
			return
		}
		h.Set("Content-Length", strconv.Itoa(body.Len()))
		w.WriteHeader(rec.status)
		_, _ = w.Write(body.Bytes())
	})
}
