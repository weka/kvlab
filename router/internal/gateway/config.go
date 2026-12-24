package gateway

import (
	"net/http"
	"time"

	"github.com/weka/kvlab/router/internal/clock"
	"github.com/weka/kvlab/router/internal/pd"
	"github.com/weka/kvlab/router/internal/prefill"
	"github.com/weka/kvlab/router/internal/proxy"
	"github.com/weka/kvlab/router/internal/registry"
)

// Config is what the HTTP surface itself needs — nothing about routing, which
// arrives through Router.
//
// It is declared here rather than shared with the rest of the router because
// this is the whole of it: seven knobs, all about the listener's own behaviour.
// The previous arrangement passed one 40-field config struct through every
// layer, so a package's real dependencies were invisible and the file+env+flag
// loader behind it had to exist before anything could be constructed at all.
type Config struct {
	// MetricsHandler, when set, serves GET /metrics on the INFERENCE listener
	// too. Set only for a keyless router, where an operator's client can then
	// derive its scrape target from the serving endpoint instead of being told a
	// second address — a step that gets skipped, after which the run records
	// nothing while looking healthy.
	//
	// Nil keeps the refusal, which is what a router with an API key gets: fleet
	// size, backend identity and per-backend load are not a caller's business on
	// a listener that may be public (GW-13).
	//
	// It is the SAME handler value the metrics listener serves, deliberately.
	// Two handlers would each re-derive their own content encoding, and one of
	// them getting that wrong is how a compressed exposition ended up with plain
	// text appended after it.
	MetricsHandler http.Handler

	// APIKey, when set, is required on every inference and admin request.
	// Empty means the listener is unauthenticated, which is logged loudly at
	// startup rather than assumed intentional.
	APIKey string

	// MaxBodyBytes bounds a request body. The body is buffered whole so a retry
	// can replay it (REL-4), so this is the real memory bound per in-flight
	// request, not a formality.
	MaxBodyBytes int64

	// MaxConcurrentRequests bounds in-flight requests router-wide. ZERO — no
	// limit — is the default, and the router then never refuses work on its own
	// account.
	//
	// Capacity is the fleet's answer to give, end to end: a vLLM returns 429
	// when it is full, the flow walks this prefix's other holders, and a 429
	// reaches the client only once nothing can take the request. A router-side
	// ceiling short-circuits all of that with a number that knows nothing about
	// the fleet — it refuses work the backends could still have done, and it
	// does so identically whether they are idle or saturated.
	//
	// Set it when the ROUTER's own memory is the constraint rather than the
	// fleet's: each in-flight request may hold up to MaxBodyBytes buffered for
	// retry, so a small container fronting large bodies has a real ceiling worth
	// naming. That is a deployment fact, not a default.
	MaxConcurrentRequests int

	// PathAllowlist restricts which upstream paths may be proxied. Empty allows
	// the dialect's own routes only.
	PathAllowlist []string

	// UserPrefix reads the FIRST path segment of every request as the caller's
	// name and removes it before anything else looks at the path, so a client
	// that sets its base URL to http://router/<user> identifies itself without
	// a header the SDK has no way to add.
	//
	// Every request is expected to carry one. That is the contract, not a
	// heuristic: there is no way to tell a user named "v1" from a client that
	// forgot its prefix, so the router does not try — a single-segment path is
	// left alone (an infra probe), and everything else surrenders its first
	// segment. A router running this way is dedicated to it.
	//
	// Stripping happens before the allowlist, the mux and the upstream path, so
	// /<user>/v1/messages is authorised, routed and forwarded exactly as
	// /v1/messages. The caller's own path still reaches capture intact.
	UserPrefix bool

	// CORSOrigins are the origins permitted to call the inference listener.
	// A wildcard combined with an API key is rejected at construction (SEC-10).
	CORSOrigins []string

	// DefaultCapacity is applied to a backend added at runtime through the
	// admin endpoints, which carry no capacity of their own.
	DefaultCapacity int64

	// RetryTimeLimit is how long the router will keep re-deciding a request
	// that no backend can currently take, before answering 429. Zero (the
	// default) answers immediately, as it always has.
	//
	// It applies to CAPACITY refusals only — every backend saturated, or the
	// split guard declining to spend idle capacity on a duplicate. Both are
	// transient by nature: they describe the fleet's state this instant, and an
	// in-flight request completing anywhere changes the answer. A client that
	// receives the 429 will retry anyway, so the choice is only whether the
	// waiting happens here, where the fleet's state is already known, or across
	// a round trip.
	//
	// It is NOT a retry budget for failures. A broken backend is retried by the
	// proxy under its own much tighter rules; waiting out a 502 would just delay
	// an error the caller has to handle.
	RetryTimeLimit time.Duration

	// Clock is the time source for that backoff. Nil means clock.Real.
	Clock clock.Clock

	// NodeQueueDepth overrides the depth bound of a backend's --max-node-concurrency
	// wait queue (see awaitSlot). Zero (the default) preserves the original
	// behaviour: depth equals max(1, the concurrency limit) — one waiter per
	// concurrency slot. A positive value sets the depth independently of the
	// concurrency limit, so an operator can make the queue effectively
	// unbounded for a test (a large number) without removing the bound
	// outright, which still protects router memory per the rationale on
	// awaitSlot.
	//
	// Only meaningful when NodeConcurrency (the --max-node-concurrency signal)
	// is also set: with that at zero, SaturatedError is never produced and
	// awaitSlot is never reached, so this field has no effect.
	NodeQueueDepth int64
}

// Redacted returns the config with nothing secret in it, for
// /get_server_info. The API key is the only secret here, and it is reported as
// a boolean rather than a length: a length is a hint (SEC-6, CFG-7).
func (c Config) Redacted() map[string]any {
	return map[string]any{
		"api_key_set":             c.APIKey != "",
		"max_body_bytes":          c.MaxBodyBytes,
		"max_concurrent_requests": c.MaxConcurrentRequests,
		"path_allowlist":          c.PathAllowlist,
		"user_prefix":             c.UserPrefix,
		"cors_origins":            c.CORSOrigins,
	}
}

// Target is one routing destination: a set of interchangeable endpoints and the
// flow that chooses among them.
type Target struct {
	// Name identifies the pool, for logs, admin output and the `pool` metric
	// label.
	Name string
	// Registry holds the pool's endpoints.
	Registry *registry.Registry
	// Selector is the pool's routing flow.
	Selector proxy.Selector
	// RewriteModel, when set, replaces the request's model field before
	// forwarding — the `as <model>` half of a route rule, and what lets a
	// client's name for a model differ from the backend's.
	RewriteModel string
	// Refusal, when set, is why this pool cannot take requests although its
	// backends are healthy; the caller gets it as a 503. A route bound to its
	// pool's only model uses it while there is no such single model.
	Refusal string
	// StripAuth drops inbound credentials before forwarding, for upstreams that
	// are unauthenticated and would reject or log them.
	StripAuth bool
	// Credential, when set, authenticates the ROUTER to this pool's upstreams
	// instead of forwarding the caller's own. It is what lets one router front
	// a hosted API the caller pays for alongside an internal fleet the router
	// holds the key to.
	Credential string
	// ForwardClientCredential passes the caller's own credential upstream,
	// which a hosted API the user pays for requires and an internal one must
	// never receive.
	ForwardClientCredential bool
	// Transparent makes this pool a plain proxy: the upstream's answer is
	// relayed verbatim, and the router applies no circuit breaker, no retry and
	// no routing policy to it.
	//
	// It is set for an upstream the router does not OWN — a hosted API — where
	// every one of those mechanisms is a judgement the router is not in a
	// position to make. See proxy.Relay for what each of them would otherwise
	// do, and serve.Handler for how a route comes to be one.
	Transparent bool
	// Split moves heavy prefills a backend refuses onto prefill-only nodes. Nil
	// leaves the backend's refusal to reach the caller unchanged.
	Split *prefill.Manager
	// PD, when set, runs every chat and completions request as a prefill leg on
	// a P node and then a decode leg on a D node. Nil is ordinary routing.
	PD *pd.Set
	// SplitSelector, when set, is the flow that chooses the node for a
	// prefill-split job, with its own prefix state; nil uses Selector.
	SplitSelector proxy.Selector
	// PrefillSelector is the flow that chooses among the P nodes.
	PrefillSelector proxy.Selector
}

// Router maps a request's model to the pool that serves it.
//
// The gateway deliberately knows nothing about HOW that mapping is configured —
// pattern matching, a catch-all, or a single implicit pool. It asks a question
// and gets a destination.
type Router interface {
	// Route returns the target for a model name. ok is false when nothing
	// matches, which the caller turns into a 404 naming the model rather than a
	// 503, because no amount of retrying will help.
	Route(model string) (Target, bool)
	// Targets returns every configured target, for admin and readiness.
	Targets() []Target
}
