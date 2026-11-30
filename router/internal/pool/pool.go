// Package pool bundles everything needed to route across ONE set of
// interchangeable endpoints: the registry that holds them, the health checker
// that decides which are eligible, the affinity flow that chooses among them,
// and the optional Kubernetes discovery that populates them.
//
// This is the unit the router was missing. `wllm-router` had exactly one of
// these, implicit in its main() wiring, which is why it could front a fleet but
// not a fleet PER MODEL. `kvlab router serve` had the opposite shape: many
// routes, but each pointing at a single URL with no health, no affinity and no
// failover. A pool is what lets one router do both — a route names a pool, and
// inside it the endpoints are interchangeable in exactly the way the client's
// pipe-separated `a|b|c` syntax already implies.
//
// A pool owns its own tree, so two pools never share prefix state. That is
// required rather than convenient: two models' KV caches are unrelated, and
// crediting one for the other's prompt would be the same defect the tree's
// per-model root sentinels exist to prevent, one level up.
package pool

import (
	"context"
	"fmt"
	"log/slog"
	"time"

	"github.com/weka/kvlab/router/internal/circuit"
	"github.com/weka/kvlab/router/internal/clock"
	"github.com/weka/kvlab/router/internal/health"
	"github.com/weka/kvlab/router/internal/metrics"
	"github.com/weka/kvlab/router/internal/pd"
	"github.com/weka/kvlab/router/internal/policy"
	"github.com/weka/kvlab/router/internal/policy/affinity"
	"github.com/weka/kvlab/router/internal/prefill"
	"github.com/weka/kvlab/router/internal/registry"
)

// Backend is one statically configured endpoint.
type Backend struct {
	URL      string
	Model    string
	Locality string
	Dialect  string
	Capacity int64
	// Passive skips active health probing for endpoints that have no health
	// path — a hosted API, say. Health is then inferred from traffic alone.
	Passive bool
	// Router marks an endpoint that is itself a router, so this one does not
	// try to reason about its cache.
	Router bool
}

// Config describes one pool.
type Config struct {
	// Name identifies the pool in logs and in the `pool` label on metrics. It
	// must be unique across a router; the implicit whole-router pool is
	// "default".
	Name string

	Backends []Backend

	// Flow configures the routing flow — the split guard and which signals are
	// enabled. Zero value is valid: the refused signal alone.
	Flow affinity.Config

	Health health.Config

	// DefaultCapacity applies to backends that do not carry their own, and is
	// what Backend.Capacity falls back to.
	DefaultCapacity int64

	// DefaultDialect is the dialect ID for backends that do not name one.
	DefaultDialect string

	DrainDeadline time.Duration

	// PrefillSplit, when set, enables moving heavy prefills a backend refuses
	// onto prefill-only nodes. Its PoolName and Clock are filled in here.
	PrefillSplit *prefill.Config

	// PDPrefill lists the backend URLs that are prefill nodes under
	// prefill/decode disaggregation; every other backend is a decode node.
	// Empty leaves the pool undisaggregated.
	PDPrefill []string
	// PDPrefillFlow, when set, configures the prefill leg's flow in place of
	// Flow, so the P nodes can run a concurrency band of their own. Nil copies
	// Flow.
	PDPrefillFlow *affinity.Config
	// PDDynamic, when set, is dynamic vanilla P/D: the prefill split's
	// manager owns the P set, with PDPrefill as its initial nodes, and every
	// request's prefill leg is one of its jobs. Its PD, Initial, PoolName, Clock, CostPick
	// and OnModeChange are filled in here.
	PDDynamic *prefill.Config
	// PDOnReject serves the static P/D split decode-first: only a request a
	// D node refuses as a large prefill runs the P and D legs
	// (pd.Set.EnableOnReject). It needs PDPrefill and excludes PDDynamic.
	PDOnReject bool

	// OnCircuitTransition, when set, is attached to every backend as it joins,
	// so an operator can tell an overload from an outage.
	OnCircuitTransition func(url string) func(from, to any, ok, fail int)
}

// Pool is one routable set of endpoints.
type Pool struct {
	Name     string
	Registry *registry.Registry
	Flow     *affinity.Policy
	// Split is nil unless Config.PrefillSplit is set.
	Split *prefill.Manager
	// PD is nil unless Config.PDPrefill is set.
	PD *pd.Set
	// PDFlow routes the prefill leg over the P nodes, with prefix state of its
	// own. Flow routes the decode leg.
	PDFlow *affinity.Policy
	// SplitFlow is, under cost routing with the prefill split, the flow that
	// routes prefill jobs over the prefill-mode nodes, with a prefix tree of its
	// own. Flow keeps routing decode. Nil otherwise: the ladder's job pick uses
	// Flow.
	SplitFlow *affinity.Policy

	checker *health.Checker
	clk     clock.Clock
	log     *slog.Logger
}

// New builds a pool and admits its static backends. It does not start any
// background work; call Run for that.
func New(cfg Config, clk clock.Clock, log *slog.Logger) (*Pool, error) {
	if cfg.Name == "" {
		return nil, fmt.Errorf("pool: name is required")
	}
	flow, err := affinity.New(cfg.Flow, policy.LeastOutstanding{})
	if err != nil {
		return nil, fmt.Errorf("pool %q: %w", cfg.Name, err)
	}

	// Under prefill/decode disaggregation the P nodes get a flow of their own:
	// one prefix tree shared by both roles would anchor a request at the deeper
	// run the other role holds, and neither would see its own session as a hit.
	var pflow *affinity.Policy
	pdOn := len(cfg.PDPrefill) > 0 || cfg.PDDynamic != nil
	splitFlow := cfg.PrefillSplit != nil && cfg.Flow.CostRouting && !pdOn
	if pdOn || splitFlow {
		pc := cfg.Flow
		if cfg.PDPrefillFlow != nil {
			pc = *cfg.PDPrefillFlow
		}
		if pc.PoolName == "" {
			pc.PoolName = affinity.DefaultPoolName
		}
		pc.PoolName += ":prefill"
		pflow, err = affinity.New(pc, policy.LeastOutstanding{})
		if err != nil {
			return nil, fmt.Errorf("pool %q: %w", cfg.Name, err)
		}
	}

	opts := registry.Options{
		Clock:         clk,
		DrainDeadline: cfg.DrainDeadline,
		// Per-backend prefix state follows backend lifecycle, so a backend that
		// is discovered and later removed does not leak its marks, and its
		// prefixes are never reassigned to whoever takes its place
		// (CACHE-10, CU-4, CU-12).
		OnAdd: func(b *registry.Backend) {
			flow.AddBackend(b)
			if pflow != nil {
				pflow.AddBackend(b)
			}
		},
		OnDrop: func(b *registry.Backend) {
			flow.DropBackend(b)
			if pflow != nil {
				pflow.DropBackend(b)
			}
		},
	}
	reg := registry.New(opts)

	p := &Pool{
		Name:     cfg.Name,
		Registry: reg,
		Flow:     flow,
		log:      log.With("pool", cfg.Name),
		clk:      clk,
	}

	if splitFlow {
		p.SplitFlow = pflow
	}
	if cfg.PrefillSplit != nil {
		sc := *cfg.PrefillSplit
		sc.PoolName, sc.Clock = cfg.Name, clk
		if sc.Log == nil {
			sc.Log = p.log
		}
		sc.CostPick = p.SplitFlow != nil
		if p.SplitFlow != nil {
			// A node's marks only count while it is in the role that made them:
			// leaving decode, its cache is about to be overwritten by prefill
			// work; leaving prefill, by decode work. Forgetting at the change
			// keeps either tree from crediting a node with KV it no longer holds.
			sc.OnModeChange = func(b *registry.Backend, from, to prefill.Mode) {
				if from == prefill.Decode {
					p.Flow.Forget(b)
				}
				if to == prefill.Decode {
					p.SplitFlow.Forget(b)
				}
			}
		}
		p.Split = prefill.New(sc)
	}

	if cfg.PDOnReject && (len(cfg.PDPrefill) == 0 || cfg.PDDynamic != nil) {
		return nil, fmt.Errorf("pool %q: P/D on reject needs a static prefill set and no dynamic P/D", cfg.Name)
	}
	if pdOn {
		if cfg.PrefillSplit != nil {
			return nil, fmt.Errorf("pool %q: prefill/decode disaggregation and the prefill split are mutually exclusive", cfg.Name)
		}
		p.PD = pd.New(cfg.Name, cfg.PDPrefill)
		p.PDFlow = pflow
		if cfg.PDOnReject {
			p.PD.EnableOnReject()
		}
		if cfg.PDDynamic != nil {
			ec := *cfg.PDDynamic
			ec.PD, ec.Initial = true, cfg.PDPrefill
			ec.PoolName, ec.Clock = cfg.Name, clk
			ec.CostPick = false // P legs are placed by prefill.Manager.PickPrefill
			ec.PrefixValues = pflow.BackendTokens
			if ec.DecodeProbe == nil {
				ec.DecodeProbe = prefill.HTTPDecodeProbe(nil)
			}
			ec.PDMetrics = p.PD.M
			if ec.Log == nil {
				ec.Log = p.log
			}
			// A node's marks count only in the role that made them, as for
			// the prefill split: joining the P set its decode KV is about to
			// be overwritten by prefill work, and leaving it the reverse.
			// A drained node keeps its decode marks until it becomes a
			// prefill node: draining nodes take no decode legs anyway, and a
			// drain abandoned before then returns to decode with its decode
			// KV, and its conversations, intact.
			ec.OnModeChange = func(b *registry.Backend, from, to prefill.Mode) {
				if to == prefill.Prefill {
					p.Flow.Forget(b)
				}
				if to == prefill.Decode {
					pflow.Forget(b)
				}
			}
			p.PD.Dynamic = prefill.New(ec)
			sc := cfg.Flow // its tail TTL is the tier record's retention
			sc.PoolName = cfg.Name + ":stored"
			if p.PD.Stored, err = pd.NewStored(sc); err != nil {
				return nil, fmt.Errorf("pool %q: %w", cfg.Name, err)
			}
		}
	}

	for _, b := range cfg.Backends {
		spec := registry.Spec{
			URL:       b.URL,
			DialectID: orDefault(b.Dialect, cfg.DefaultDialect),
			Prov:      registry.ProvStatic,
			Model:     b.Model,
			Locality:  b.Locality,
			Capacity:  orDefaultInt(b.Capacity, cfg.DefaultCapacity),
		}
		if b.Router {
			spec.Kind = registry.KindRouter
		}
		if b.Passive {
			spec.Health = registry.HealthPassive
		}
		be, err := reg.Add(spec)
		if err != nil {
			return nil, fmt.Errorf("pool %q backend %q: %w", cfg.Name, b.URL, err)
		}
		be.CB.OnTransition(func(from, to circuit.State, ok, fail int) {
			// An operator needs to tell an overload from an outage, and the
			// counters that caused the transition are the only way to.
			metrics.CircuitTransitions.WithLabelValues(be.URL, from.String(), to.String()).Inc()
			p.log.Warn("circuit breaker transition", "backend", be.URL,
				"from", from.String(), "to", to.String(), "window_ok", ok, "window_fail", fail)
		})
		if b.Passive {
			// A passive backend is never probed — its health comes solely from
			// proxied request outcomes (HLT-12). It must therefore start
			// ELIGIBLE, or it waits forever for a check that never runs. This
			// is what a hosted API needs: there is no /health to probe, and
			// probing one means a 404 every interval and a backend that is
			// never usable.
			be.SetHealth(registry.Healthy)
		}
	}

	p.checker = health.New(cfg.Health, reg, clk)
	return p, nil
}

// Run starts the pool's background work: health probing, plus the flow's own
// tail-eviction sweep and gauge publication. It returns when ctx is done.
//
// Eviction and gauge publication run on their own tickers rather than from the
// request path, so a routing decision never pays for either.
func (p *Pool) Run(ctx context.Context) {
	go p.checker.Run(ctx)

	go p.tick(ctx, sweepInterval(p.Flow.TailTTL()), func() { p.Flow.Sweep() })
	go p.tick(ctx, gaugeInterval, p.Flow.PublishGauges)
	if p.PDFlow != nil {
		go p.tick(ctx, sweepInterval(p.PDFlow.TailTTL()), func() { p.PDFlow.Sweep() })
		go p.tick(ctx, gaugeInterval, p.PDFlow.PublishGauges)
	}
	if p.PD != nil {
		go p.watchPD(ctx)
	}
	if p.PD != nil && p.PD.Dynamic != nil {
		go p.PD.Dynamic.Run(ctx, func() []*registry.Backend { return p.Registry.Snapshot().Backends })
	}
	if p.PD != nil && p.PD.Stored != nil {
		go p.tick(ctx, sweepInterval(p.PD.Stored.TailTTL()), p.PD.Stored.Sweep)
		go p.tick(ctx, gaugeInterval, p.PD.Stored.PublishGauges)
	}
	if p.SplitFlow != nil {
		go p.tick(ctx, sweepInterval(p.SplitFlow.TailTTL()), func() { p.SplitFlow.Sweep() })
		go p.tick(ctx, gaugeInterval, p.SplitFlow.PublishGauges)
	}
	if p.Split != nil {
		go p.Split.Run(ctx, func() []*registry.Backend { return p.Registry.Snapshot().Backends })
	}
}

// pdWatchInterval and pdWatchGrace pace the warning about a named prefill URL
// that is not in the pool: discovery gets the grace to find it before its
// absence is news.
const (
	pdWatchInterval = 5 * time.Second
	pdWatchGrace    = 30 * time.Second
)

// watchPD warns, without failing anything, when a named prefill backend is not
// in the pool, or leaves it. With discovery the pool's membership is not known
// at startup, so a wrong or late URL cannot be an exit-time error; until it
// appears the pool simply has no prefill node and requests fall back to decode.
func (p *Pool) watchPD(ctx context.Context) {
	w := pd.NewWatch(p.PD)
	start := p.clk.Now()
	t := time.NewTicker(pdWatchInterval)
	defer t.Stop()
	for {
		for _, ev := range w.Check(p.Registry.Snapshot().Backends, p.clk.Now().Sub(start) >= pdWatchGrace) {
			switch ev.Kind {
			case pd.Back:
				p.log.Info("prefill backend is back", "backend", ev.URL)
			case pd.Gone:
				p.log.Warn("prefill backend left the pool; requests fall back to decode until it returns", "backend", ev.URL)
			default:
				p.log.Warn("--pd-prefill-backends names a backend that has not appeared in the pool; "+
					"requests fall back to decode until it does", "backend", ev.URL)
			}
		}
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}

func (p *Pool) tick(ctx context.Context, every time.Duration, fn func()) {
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			fn()
		}
	}
}

// gaugeInterval is how often tree size and duplication are republished. It is
// deliberately not the health interval: those gauges walk the forest per
// backend, and that cost should not be tied to how aggressively health is
// probed.
const gaugeInterval = 10 * time.Second

// sweepInterval keeps eviction responsive relative to the TTL without spinning:
// a tenth of the TTL, clamped so a very short TTL cannot busy-loop and a very
// long one still gets swept within the minute.
func sweepInterval(ttl time.Duration) time.Duration {
	d := ttl / 10
	return min(max(d, time.Second), time.Minute)
}

func orDefault(v, def string) string {
	if v == "" {
		return def
	}
	return v
}

func orDefaultInt(v, def int64) int64 {
	if v == 0 {
		return def
	}
	return v
}
