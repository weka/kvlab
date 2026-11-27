// Package proxy forwards a request to a selected backend.
//
// THIS PACKAGE HAS NO TESTS, and three defects were found in it in one week —
// a stream abort that recorded a metric and dropped the error, a label naming a
// cause nothing established, and an attribution that would have blamed a
// caller's own hang-up on the backend. That is not three coincidences. The
// breaker this file feeds is well covered by internal/circuit, so every
// hypothesis about a misbehaving circuit was searched where the light was —
// and the light is where the bugs are not, because the tests already removed
// them.
//
// The assertion that would have caught all three is on the INPUT rather than
// the outcome: for each way a request can end, what pair does Classify receive?
//
//	upstream 500          -> {status: 500, err: nil}   Failure
//	upstream truncation   -> {status: 200, err: set}   Failure
//	client cancel         -> {status: 200, err: nil}   not the backend's fault
//	clean EOF             -> {status: 200, err: nil}   Success
//
// Three of those four rows would have failed this week. A test that only asks
// "does the breaker open on 500s" catches none of the other two.
//
// Still open when this was written: a backend answering 53 consecutive 500s in
// one window — rate 1.0, MinRequests exceeded 2.6x, Closed state — did not open
// its breaker on a live fleet, while the same sequence replayed against the
// breaker in isolation opens it at attempt 21. The divergence is somewhere
// between attempt() returning and Record receiving, which is this file.
//
// It owns the three lifecycles that v1 got wrong:
//
//   - The load lease. Acquired once per attempt, released when the response body
//     is finished — not when headers arrive. v1 charged the decode worker's load
//     at header time, which is exactly the long phase, so measured load for
//     streaming traffic was ~0 (LB-4, A8).
//   - Circuit admission. Allow() is called once, for the selected backend only,
//     after selection. Filtering reads State() and must never consume a
//     half-open probe token (R2).
//   - Retry. Bounded, never after a byte has reached the client, always on a
//     different backend, each attempt with its own lease (REL-1..REL-5, LB-3).
package proxy

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"sync"
	"time"

	"github.com/weka/kvlab/kvcache"
	"github.com/weka/kvlab/router/internal/circuit"
	"github.com/weka/kvlab/router/internal/dialect"
	"github.com/weka/kvlab/router/internal/lease"
	"github.com/weka/kvlab/router/internal/metrics"
	"github.com/weka/kvlab/router/internal/obs"
	"github.com/weka/kvlab/router/internal/policy"
	"github.com/weka/kvlab/router/internal/prefill"
	"github.com/weka/kvlab/router/internal/registry"
)

// Config tunes the outbound side.
type Config struct {
	// MaxAttempts bounds total tries including the first (REL-1).
	MaxAttempts int
	// UpstreamCredential is sent to backends. The CLIENT's credential is never
	// forwarded (AUTH-9, SEC-4) — v1 relayed the router's own inbound secret to
	// every worker and its logs.
	UpstreamCredential string
	// StreamBufferBytes bounds in-flight buffering per stream, giving the client
	// real backpressure. v1 used an unbounded channel, so a slow client made the
	// router absorb an entire generation (STR-1, STR-N1).
	StreamBufferBytes int
	RequestTimeout    time.Duration
	IdleTimeout       time.Duration
	DialTimeout       time.Duration
}

// BackendHeader names, on every relayed response, the upstream URL that
// served it.
const BackendHeader = "X-Kvlab-Backend"

func DefaultConfig() Config {
	return Config{
		MaxAttempts:       2,
		StreamBufferBytes: 64 << 10,
		RequestTimeout:    600 * time.Second,
		IdleTimeout:       300 * time.Second,
		DialTimeout:       10 * time.Second,
	}
}

// hopByHop headers are stripped in both directions (SEC-3). ReverseProxy handles
// the Connection-listed ones; these are the standard set.
var hopByHop = []string{
	"Connection", "Proxy-Connection", "Keep-Alive", "Proxy-Authenticate",
	"Proxy-Authorization", "Te", "Trailer", "Transfer-Encoding", "Upgrade",
}

type Proxy struct {
	cfg  Config
	rp   *httputil.ReverseProxy
	pool *sync.Pool
}

func New(cfg Config) *Proxy {
	if cfg.StreamBufferBytes <= 0 {
		cfg.StreamBufferBytes = 64 << 10
	}
	if cfg.MaxAttempts <= 0 {
		cfg.MaxAttempts = 1
	}
	p := &Proxy{
		cfg: cfg,
		pool: &sync.Pool{New: func() any {
			b := make([]byte, cfg.StreamBufferBytes)
			return &b
		}},
	}
	transport := &http.Transport{
		DialContext:           (&net.Dialer{Timeout: cfg.DialTimeout}).DialContext,
		MaxIdleConnsPerHost:   256,
		IdleConnTimeout:       50 * time.Second,
		ResponseHeaderTimeout: 0, // bounded by the request context instead
		ForceAttemptHTTP2:     false,
	}
	p.rp = &httputil.ReverseProxy{
		Transport: transport,
		// FlushInterval -1 flushes after every write, so inter-token latency is
		// not inflated by proxy-side coalescing (STR-5).
		FlushInterval: -1,
		BufferPool:    p,
		Rewrite:       func(*httputil.ProxyRequest) {}, // set per attempt
		ErrorHandler:  func(http.ResponseWriter, *http.Request, error) {},
	}
	return p
}

// Get and Put implement httputil.BufferPool over a sync.Pool.
func (p *Proxy) Get() []byte  { return *(p.pool.Get().(*[]byte)) }
func (p *Proxy) Put(b []byte) { p.pool.Put(&b) }

// Result reports what happened, for the caller's logging and metrics.
type Result struct {
	Backend  *registry.Backend
	Status   int
	Attempts int
	Err      error
	// Committed is true once any byte reached the client, after which retry is
	// forbidden regardless of what went wrong (REL-3, STR-9).
	Committed bool
	// PrefillRejected is true when the backend refused the request as a large
	// prefill and the caller armed capture with WithRejectCapture. Nothing was
	// written to the client; PrefillTokens is the recompute the engine named,
	// 0 when it named none.
	PrefillRejected bool
	PrefillTokens   int64
}

type rejectCaptureKey struct{}

// WithRejectCapture arms the request's attempts to absorb a large-prefill
// rejection: instead of relaying the 400 to the client, Serve returns with
// Result.PrefillRejected set so the caller can place the prefill elsewhere.
func WithRejectCapture(ctx context.Context) context.Context {
	return context.WithValue(ctx, rejectCaptureKey{}, true)
}

// WithoutRejectCapture disarms it again, for the requests the router itself
// sends after absorbing a rejection: a refusal there is the engine
// misbehaving, and must reach the caller rather than start another round.
func WithoutRejectCapture(ctx context.Context) context.Context {
	return context.WithValue(ctx, rejectCaptureKey{}, false)
}

func capturesRejection(ctx context.Context) bool {
	v, _ := ctx.Value(rejectCaptureKey{}).(bool)
	return v
}

var errNoBackend = errors.New("proxy: no backend accepted the request")

// errRetryable is returned from ModifyResponse to make ReverseProxy discard a
// response instead of copying it to the client, so another backend can be tried.
// It never reaches the client.
var errRetryable = errors.New("proxy: retryable upstream response")

// errPrefillRejected does the same for an absorbed large-prefill rejection.
var errPrefillRejected = errors.New("proxy: large prefill rejected")

// Selector picks a backend from a candidate set.
type Selector interface {
	Select(ctx context.Context, candidates []*registry.Backend, rr *policy.RoutingRequest) (*registry.Backend, error)
	Name() string
}

// OnAccepted is invoked once an upstream has returned response headers for an
// attempt that will actually be relayed — i.e. the backend demonstrably accepted
// the request. Cache-affinity policies commit here rather than at selection time
// (R3): an attempt that fails at connect must leave no trace, or the backend
// looks warm for a prefix it never received.
type OnAccepted func(*registry.Backend)

// OnOutcome reports the upstream status of an attempt, whatever it was, to
// whoever is listening — today the routing flow's signals.
//
// This is the path by which a backend's own 429 becomes a split signal. Nothing
// else in the router is ground truth about a vLLM's capacity: a router-side
// concurrency limit is a guess at --max-num-seqs, an imbalance is a heuristic,
// but a 429 is the engine saying it will not take this request. Without this
// callback the flow can only ever guess.
//
// Separate from OnAccepted because that one means "commit the prefix" and fires
// only on 2xx; this one fires on every completed attempt, including the
// refusals OnAccepted deliberately ignores.
type OnOutcome func(b *registry.Backend, status int)

// Auth says how one route authenticates to its upstreams.
//
// The caller's credential is dropped unless a route explicitly asks to forward
// it. That default is the security posture: a user's personal key reaching an
// internal backend is a leak, and it must take saying so out loud rather than
// forgetting to say otherwise.
//
// Credential wins over Forward: a route the router authenticates to itself
// never also carries the caller's.
type Auth struct {
	Credential string
	// Forward passes the caller's own credential upstream. Required for a
	// hosted API the USER pays for, where the router has no key that could
	// work — and opt-in because the same behaviour pointed at an internal
	// service is a leak.
	Forward bool
	Strip   bool
}

// Serve routes one request, retrying on a different backend where allowed.
func (p *Proxy) Serve(
	w http.ResponseWriter, r *http.Request,
	candidates []*registry.Backend,
	sel Selector, d dialect.Dialect,
	rr *policy.RoutingRequest, body []byte,
	accepted OnAccepted, outcome OnOutcome, auth Auth,
) Result {
	res := Result{}
	remaining := append([]*registry.Backend(nil), candidates...)
	committed := false

	// Two budgets, because a 429 and a 502 mean different things.
	//
	// MaxAttempts bounds retries after a FAILURE — the backend broke, and
	// replaying an expensive request is a cost we cap tightly (default 2).
	//
	// A 429 is not a failure. The backend is healthy and simply full, and the
	// flow's answer is to try this prefix's other holders before it will
	// consider splitting onto a backend that does not hold it at all. That has
	// to be allowed to walk the holder set, so refusals draw on their own
	// budget, bounded by the number of candidates: each refusal both removes
	// that backend from `remaining` and latches it as refused-at-its-current
	// in-flight, so the usable set strictly shrinks and the loop terminates.
	//
	// Splitting is not attempted here. It is what Select does once no holder is
	// usable, which is exactly the state a walk of the holder set leaves behind.
	failovers, maxFailovers := 0, len(candidates)

	for attempt := 0; attempt < p.cfg.MaxAttempts; attempt++ {
		if len(remaining) == 0 {
			break
		}
		//clockexempt: measures the policy Select budget (OBS-8, NFR-2)
		start := time.Now()
		b, err := sel.Select(r.Context(), remaining, rr)
		//clockexempt: measures the policy Select budget (OBS-8, NFR-2)
		metrics.RoutingDecisionDuration.WithLabelValues(sel.Name()).Observe(time.Since(start).Seconds())
		if err != nil || b == nil {
			res.Err = err
			break
		}

		// Circuit admission: exactly once, for the selected backend only.
		permitted, token := b.CB.Allow()
		if !permitted {
			remaining = without(remaining, b)
			attempt-- // a refused admission is not a delivery attempt
			continue
		}

		metrics.PolicySelections.WithLabelValues(sel.Name(), b.URL).Inc()
		prev := res.Backend
		res.Backend = b
		res.Attempts++

		refusalsLeft := failovers < maxFailovers
		canRetry := (attempt+1 < p.cfg.MaxAttempts || refusalsLeft) && len(remaining) > 1
		out := runAttempt(b.CB, token, func() attemptOut {
			return p.attempt(w, r, b, d, body, prefillCharge(rr, b, body), &committed, canRetry, eligible(rr), accepted, outcome, auth)
		})
		if out.ineligible {
			// The backend left the candidate set between the snapshot and
			// its lease: no delivery, and no verdict on it either way.
			res.Backend, res.Attempts = prev, res.Attempts-1
			remaining = without(remaining, b)
			attempt--
			continue
		}
		countOutcome(b, out)

		res.Status, res.Err, res.Committed = out.status, out.err, committed
		if out.rejected {
			res.PrefillRejected, res.PrefillTokens = true, out.rejectedTokens
			return res
		}

		// A refusal does not spend the failure budget: the backend is healthy,
		// it is full, and walking this prefix's remaining holders is the
		// intended response rather than error recovery. It draws on the
		// failover budget instead, which is why this is checked BEFORE the
		// MaxAttempts guard below — at the shipped MaxAttempts of 2 that guard
		// would otherwise end the walk after a single refusal.
		refused := out.status == http.StatusTooManyRequests && failovers < maxFailovers
		if refused && out.retryable && !committed && len(remaining) > 1 {
			failovers++
			attempt-- // undone by the loop's increment: refusals do not count
			metrics.RetriesTotal.WithLabelValues("refused", "retried").Inc()
			remaining = without(remaining, b)
			continue
		}

		if !out.retryable || committed || attempt+1 >= p.cfg.MaxAttempts {
			return res
		}
		metrics.RetriesTotal.WithLabelValues(kindOf(out.err), "retried").Inc()
		remaining = without(remaining, b) // REL-1: a *different* backend
	}

	if res.Backend == nil && res.Err == nil {
		res.Err = errNoBackend
	}
	return res
}

// Relay forwards one request to one upstream and returns whatever that upstream
// answered, unchanged.
//
// This is the whole of what the router does for an upstream it does not own — a
// hosted API, most often. Every mechanism Serve applies is a judgement about a
// fleet the router manages, and none of those judgements can be made about
// somebody else's service:
//
//   - No circuit breaker. Its verdict is "this backend is unhealthy, stop using
//     it", and acting on that means answering 503 in place of whatever the
//     provider actually said. The provider's status IS the answer, and a router
//     that replaces it has hidden the one thing the caller needed to see.
//   - No retry. There is one endpoint, so there is nowhere to retry TO, and
//     replaying a POST against a metered API bills the caller twice for one
//     request.
//   - No policy. Prefix affinity chooses among interchangeable backends; with a
//     single upstream there is no choice to make, and marking it as holding a
//     prefix would record a belief about a KV cache the router cannot see.
//
// What it keeps is what belongs to the router either way: the lease and its
// in-flight accounting, the body and stream limits, the request id, and the
// route's credential rules.
func (p *Proxy) Relay(w http.ResponseWriter, r *http.Request, b *registry.Backend,
	d dialect.Dialect, body []byte, auth Auth) Result {
	committed := false
	// canRetry false is precisely what makes ModifyResponse relay a retryable
	// status instead of discarding it: a 429 or a 503 from the provider is the
	// answer to this request, not a signal to go looking for a better one.
	out := p.attempt(w, r, b, d, body, 0, &committed, false, nil, nil, nil, auth)
	countOutcome(b, out)
	return Result{Backend: b, Status: out.status, Attempts: 1, Err: out.err, Committed: committed}
}

// countOutcome books an attempt against its backend. A client hang-up is
// counted by kind but charged to nobody.
func countOutcome(b *registry.Backend, out attemptOut) {
	switch {
	case out.clientGone:
		metrics.UpstreamErrors.WithLabelValues(b.URL, kindOf(out.err)).Inc()
	case out.err != nil:
		metrics.UpstreamErrors.WithLabelValues(b.URL, kindOf(out.err)).Inc()
		b.Failed.Add(1)
	default:
		b.Served.Add(1)
	}
}

type attemptOut struct {
	status    int
	err       error
	retryable bool
	// rejected and rejectedTokens report an absorbed large-prefill rejection.
	rejected       bool
	rejectedTokens int64
	// ignored marks a rejection relayed to the client rather than absorbed:
	// not a verdict on the backend either way.
	ignored bool
	// clientGone marks an attempt that ended because the inbound request's
	// context was cancelled (the caller hung up) before the upstream answered.
	// It is no verdict on the backend and is never retried: nobody is left to
	// receive the answer.
	clientGone bool
	// ineligible marks an attempt abandoned before anything was sent: the
	// backend failed the request's Eligible check once its lease was held.
	ineligible bool
}

// eligible is rr's re-check of a selected backend, nil when it has none.
func eligible(rr *policy.RoutingRequest) func(*registry.Backend) bool {
	if rr == nil {
		return nil
	}
	return rr.Eligible
}

// runAttempt pairs do's outcome with Record exactly once, whether do returns
// normally or panics.
//
// do is p.attempt, and httputil.ReverseProxy raises http.ErrAbortHandler as a
// real panic when the client goes away mid-stream — routinely, and often for
// many concurrent streams at once, when a load driver aborts. Serve has no
// other defer between Allow and Record, so a panic reaching here unguarded
// would skip Record and leak the matching half-open token forever: the next
// backend probe, and every one after it, would be denied with no path back to
// Closed. Recovering here, resolving the breaker, and re-panicking keeps that
// bookkeeping exception-safe without changing what recoverMiddleware sees.
//
// A client abort says nothing about the backend, so it is classified Ignored,
// the same as a 429. Any other panic is classified Failure: it never reached
// a real (status, err) pair for Classify, and unlike an abort there is no
// reason to believe the backend is blameless.
func runAttempt(cb *circuit.Breaker, token bool, do func() attemptOut) (out attemptOut) {
	defer func() {
		if v := recover(); v != nil {
			cls := circuit.Failure
			if err, ok := v.(error); ok && errors.Is(err, http.ErrAbortHandler) {
				cls = circuit.Ignored
			}
			cb.Record(cls, token)
			panic(v)
		}
	}()
	out = do()
	if out.rejected || out.ignored || out.clientGone || out.ineligible {
		cb.Record(circuit.Ignored, token)
		return out
	}
	cb.Record(circuit.Classify(out.status, out.err), token)
	return out
}

// prefillCharge is the uncached tokens an attempt on b adds to b's prefill
// load: the cost-routing estimate when b is the backend it selected, else the
// full request, since nothing is known to be cached elsewhere. Zero when cost
// routing is off.
func prefillCharge(rr *policy.RoutingRequest, b *registry.Backend, body []byte) int64 {
	if rr == nil || rr.Prefill == nil {
		return 0
	}
	if rr.Prefill.Backend == b {
		return rr.Prefill.Tokens
	}
	return int64(kvcache.EstimateTokens(len(body)))
}

// attempt performs one upstream round trip.
//
// canRetry tells ModifyResponse whether a retryable status should be *rejected*
// (so nothing is written to the client and the caller can try another backend) or
// relayed as the final answer. This is the one genuinely awkward part of building
// on ReverseProxy: by the time the response reaches the client the decision is
// already made, so it has to be made inside ModifyResponse.
func (p *Proxy) attempt(
	w http.ResponseWriter, r *http.Request,
	b *registry.Backend, d dialect.Dialect,
	body []byte, prefillCost int64, committed *bool, canRetry bool, eligible func(*registry.Backend) bool,
	accepted OnAccepted, outcome OnOutcome, auth Auth,
) attemptOut {
	// The lease is the only in-flight increment in the program (LB-1), and the
	// deferred release fires after ServeHTTP returns — i.e. after the response
	// body has been fully copied or the stream has aborted (LB-2, LB-4).
	lse := lease.Acquire(b)
	defer lse.Release()
	// Re-checked only now that the lease is held: a role change that counts
	// the backend's in-flight leases (a drain) either precedes this check and
	// fails it, or follows it and counts this lease.
	if eligible != nil && !eligible(b) {
		return attemptOut{ineligible: true}
	}
	lse.StartActive(int64(kvcache.EstimateTokens(len(body))))
	lse.StartPrefill(prefillCost)

	target, err := url.Parse(b.URL)
	if err != nil {
		return attemptOut{status: 0, err: err, retryable: false}
	}

	// The caller's context, before the attempt derives its own bounded one: it
	// is what tells a client hang-up from the router's timeouts, which cancel
	// only the derived context.
	inbound := r.Context()
	var cancelAttempt context.CancelFunc
	// Bound the upstream call. Without this nothing limits a backend that
	// completes the handshake and then goes silent: the goroutine, the connection
	// and — worse — the load lease are held indefinitely, so that backend's
	// in-flight count never returns and every load-based decision is skewed for
	// the life of the process. RequestTimeout was configured and plumbed but never
	// actually read, so DialTimeout was the only outbound bound in the program.
	{
		var ctx context.Context
		if p.cfg.RequestTimeout > 0 {
			ctx, cancelAttempt = context.WithTimeout(r.Context(), p.cfg.RequestTimeout)
		} else {
			ctx, cancelAttempt = context.WithCancel(r.Context())
		}
		defer cancelAttempt()
		r = r.WithContext(ctx)
	}

	aw := &attemptWriter{ResponseWriter: w, committed: committed}
	scanner := d.NewStreamScanner()

	var upstreamStatus int
	var upstreamErr error
	var rejectedForRetry bool
	var prefillRejected, relayedRejection bool
	var prefillTokens int64
	captureRejection := capturesRejection(r.Context())
	// Hoisted out of the response hook so the caller can ask, after the copy,
	// whether the stream ended cleanly.
	var sb *scanBody

	// TTFT clock: starts at dispatch, stops at the first upstream BODY byte
	// (first SSE token for a streaming reply), observed on the backend only for
	// 2xx. Header time is deliberately not used: vLLM sends headers before
	// prefill finishes. A non-streaming reply's first byte is the whole answer,
	// so its sample is full latency.
	//clockexempt: per-backend latency measurement feeding a signal, not a clock decision
	dispatchAt := time.Now()

	rp := *p.rp // shallow copy: per-attempt hooks, shared transport and pool
	// upstreamURL is the exact URL this attempt posted to, returned to the
	// client as BackendHeader so a request can later be sent again to the
	// instance (and the cache) that served it.
	var upstreamURL string
	rp.Rewrite = func(pr *httputil.ProxyRequest) {
		pr.Out.URL.Scheme = target.Scheme
		pr.Out.URL.Host = target.Host
		pr.Out.Host = target.Host
		if p := joinBase(target.Path, pr.Out.URL.Path); p != pr.Out.URL.Path {
			pr.Out.URL.Path = p
			// RawPath is only valid as an encoding of Path; a stale one would
			// win over the path we just computed.
			pr.Out.URL.RawPath = ""
		}
		if body != nil {
			pr.Out.Body = io.NopCloser(bytes.NewReader(body))
			pr.Out.ContentLength = int64(len(body))
		}
		// Never forward the client's credential to a backend (AUTH-9, SEC-4).
		// Credential handling, in precedence order.
		//
		// The old behaviour here was to strip the caller's credential
		// unconditionally and substitute one global upstream key. That is right
		// for a fleet the router owns and wrong for everything else: it made a
		// route to a hosted API impossible, because the user's key — the only
		// one that can pay for that call — never left the router. A route now
		// says which it wants.
		switch {
		case auth.Credential != "":
			// The router authenticates to this pool itself. The caller's
			// credential is REPLACED, never merged: an internal service has no
			// business seeing a user's personal key.
			pr.Out.Header.Del("Authorization")
			pr.Out.Header.Del("X-Api-Key")
			pr.Out.Header.Set("Authorization", "Bearer "+auth.Credential)
			pr.Out.Header.Set("X-Api-Key", auth.Credential)
			if pr.Out.Header.Get("Anthropic-Version") == "" {
				pr.Out.Header.Set("Anthropic-Version", "2023-06-01")
			}
		case auth.Forward && !auth.Strip:
			// Left as the client sent them: this route reaches an API the user
			// authenticates to directly.
		case auth.Strip:
			// An unauthenticated upstream: forwarding a credential there leaks
			// it into someone else's logs for no benefit.
			pr.Out.Header.Del("Authorization")
			pr.Out.Header.Del("X-Api-Key")
		case p.cfg.UpstreamCredential != "":
			pr.Out.Header.Del("Authorization")
			pr.Out.Header.Del("X-Api-Key")
			pr.Out.Header.Set("Authorization", "Bearer "+p.cfg.UpstreamCredential)
		default:
			// Nothing configured: the caller's credential does NOT go upstream.
			// This is the case that must be safe when an operator says nothing,
			// and leaving it to fall through is how a user's key reaches a
			// backend nobody meant it to.
			pr.Out.Header.Del("Authorization")
			pr.Out.Header.Del("X-Api-Key")
		}
		for _, h := range hopByHop {
			pr.Out.Header.Del(h)
		}
		// Rewrite (not Director) clears inbound X-Forwarded-*, which is the
		// not-trusting-forwarded-headers default we want (SEC-9).
		pr.Out.Header.Set("X-Request-Id", obs.RequestID(r.Context()))
		u := *pr.Out.URL
		u.User, u.RawQuery = nil, ""
		upstreamURL = u.String()
	}
	rp.ModifyResponse = func(resp *http.Response) error {
		upstreamStatus = resp.StatusCode
		if upstreamURL != "" {
			resp.Header.Set(BackendHeader, upstreamURL)
		}
		// A large-prefill rejection is a routing signal, not an outcome: it is
		// recognised before the flow's outcome callback, and runAttempt records
		// it as ignored, so it never feeds the breaker, backend health or the
		// 5xx accounting.
		if resp.StatusCode == http.StatusServiceUnavailable {
			if n, ok := prefill.RejectionFromResponse(resp); ok {
				if captureRejection {
					_ = resp.Body.Close()
					prefillRejected, prefillTokens = true, n
					return errPrefillRejected
				}
				// Not absorbed — the split is off, or this request already
				// carries the bypass — so the caller gets the 503 as sent, but
				// it is still no verdict on the backend and is never retried.
				relayedRejection = true
			}
		}
		// Report the outcome BEFORE the retry branch below returns: a 429 is
		// exactly the case that gets retried, and it is also exactly the signal
		// the flow needs. Reporting after the early return would drop every
		// refusal the router acts on.
		if outcome != nil && !relayedRejection {
			outcome(b, resp.StatusCode)
		}
		if canRetry && !*committed && !relayedRejection && isRetryable(resp.StatusCode, nil) {
			// Returning an error makes ReverseProxy close the upstream body and
			// call ErrorHandler INSTEAD of copying the response. That is what
			// keeps the response uncommitted so another backend can be tried;
			// letting it through first would fix the answer at this attempt.
			rejectedForRetry = true
			return errRetryable
		}
		// Record that this backend served the prefix — but ONLY on success.
		//
		// `< 500` is not sufficient. 429 and 503 are refusals: the backend did no
		// prefill and cached nothing. Committing on a 429 is actively harmful and
		// self-reinforcing — it teaches the trie that the most overloaded backend
		// holds the prefix, so the next matching request is steered at the very
		// node that is shedding load. 4xx generally means the request was rejected
		// before any KV work happened.
		if accepted != nil && resp.StatusCode >= 200 && resp.StatusCode < 300 {
			accepted(b)
		}
		// Content-Type is passed through untouched. v1 forcibly rewrote it to
		// text/event-stream whenever the request asked to stream, so a JSON error
		// body reached the client as a malformed SSE stream (STR-2, STR-N2).
		sb = &scanBody{rc: resp.Body, sc: scanner, d: d, backend: b.URL}
		if resp.StatusCode >= 200 && resp.StatusCode < 300 {
			sb.onFirstByte = func() {
				//clockexempt: per-backend latency measurement
				b.ObserveTTFT(time.Since(dispatchAt))
				// The request is now decoding: count its estimated context
				// (same estimator the policy uses for rr.EstTokens) until the
				// lease releases.
				lse.EndPrefill()
				lse.StartDecode(int64(kvcache.EstimateTokens(len(body))))
			}
		}
		if p.cfg.IdleTimeout > 0 && cancelAttempt != nil {
			sb.idleTimeout = p.cfg.IdleTimeout
			sb.idle = time.AfterFunc(p.cfg.IdleTimeout, func() {
				metrics.StreamAborted.WithLabelValues("idle_timeout").Inc()
				cancelAttempt()
			})
		}
		resp.Body = sb
		return nil
	}
	rp.ErrorHandler = func(_ http.ResponseWriter, _ *http.Request, e error) {
		// Deliberately writes nothing: the caller renders the dialect's error
		// envelope, and writing here would both bypass that and commit the
		// response, foreclosing a retry (API-9, REL-3).
		if !errors.Is(e, errRetryable) && !errors.Is(e, errPrefillRejected) {
			upstreamErr = e
		}
	}

	rp.ServeHTTP(aw, r)

	// A stream that died mid-flight is an upstream failure even though its
	// headers were fine. Without this the breaker sees a 200 and records a
	// success, so a backend that answers every request with a truncated stream
	// looks perfectly healthy to the one mechanism meant to eject it.
	if upstreamErr == nil && sb != nil && sb.aborted != nil {
		upstreamErr = sb.aborted
	}

	out := attemptOut{status: upstreamStatus, err: upstreamErr,
		rejected: prefillRejected, rejectedTokens: prefillTokens, ignored: relayedRejection}
	// The round trip failed while the caller was already gone: the transport
	// reports a cancelled request as an ordinary error, indistinguishable from
	// a refused connection except by this context. A stream cancelled after its
	// headers never gets here (ReverseProxy aborts the handler instead).
	if upstreamErr != nil && inbound.Err() != nil {
		out.clientGone = true
		return out
	}
	out.retryable = !prefillRejected && !relayedRejection && (rejectedForRetry || isRetryable(upstreamStatus, upstreamErr)) && !*committed
	return out
}

// isRetryable is deliberately narrower than v1's set.
//
// 500 is excluded: it may mean the backend already performed non-idempotent
// work, and replaying generation is expensive. 429 and 503 are retryable here
// but are still recorded as circuit *failures* — retrying elsewhere and telling
// the breaker the backend is fine is precisely v1's bug (REL-2, HLT-N4).
func isRetryable(status int, err error) bool {
	if err != nil {
		return true // connection refused / reset / TLS / timeout before response
	}
	switch status {
	case http.StatusBadGateway, http.StatusServiceUnavailable,
		http.StatusGatewayTimeout, http.StatusRequestTimeout,
		http.StatusTooManyRequests:
		return true
	}
	return false
}

func kindOf(err error) error0 {
	switch {
	case err == nil:
		return "status"
	case errors.Is(err, context.Canceled):
		return "client_cancelled"
	case errors.Is(err, context.DeadlineExceeded):
		return "timeout"
	default:
		return "transport"
	}
}

// error0 keeps the metric label a closed enum.
type error0 = string

func without(bs []*registry.Backend, drop *registry.Backend) []*registry.Backend {
	out := bs[:0:0]
	for _, b := range bs {
		if b != drop {
			out = append(out, b)
		}
	}
	return out
}

// attemptWriter records whether any byte has reached the client. Once it has,
// retry is forbidden and the response status is fixed (REL-3).
type attemptWriter struct {
	http.ResponseWriter
	committed *bool
}

func (a *attemptWriter) WriteHeader(code int) {
	*a.committed = true
	a.ResponseWriter.WriteHeader(code)
}

func (a *attemptWriter) Write(p []byte) (int, error) {
	*a.committed = true
	return a.ResponseWriter.Write(p)
}

func (a *attemptWriter) Flush() {
	if f, ok := a.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (a *attemptWriter) Unwrap() http.ResponseWriter { return a.ResponseWriter }

// scanBody feeds the response body through the dialect's terminal scanner so an
// abort can be distinguished from a clean end of stream.
//
// The scan is used ONLY for metrics and abort classification. Binding anything
// load-bearing to it would reintroduce API-N3: a hard-coded OpenAI marker never
// fires on an Anthropic stream, and if the lease depended on it the leak would
// look like gradual capacity loss rather than a bug.
type scanBody struct {
	rc      io.ReadCloser
	sc      dialect.StreamScanner
	d       dialect.Dialect
	backend string
	sawEnd  bool
	// aborted records a stream that ended without its terminal marker, so the
	// caller can report it as the upstream failure it is.
	//
	// Counting it and nothing else was the defect: attemptOut carried
	// {status: 200, err: nil} for a request whose stream died, so the circuit
	// breaker recorded a SUCCESS for a failed request. A backend whose engine
	// had crashed kept answering 200-then-abort, its breaker never opened, and
	// the router went on dispatching to it until the kubelet noticed.
	aborted error

	// tail retains the last maxSniff bytes so usage can be read on Close without
	// buffering the whole response. For a non-streaming reply the body is usually
	// smaller than this, so the tail IS the body; for SSE the final usage frame is
	// by construction at the end.
	tail  []byte
	total int

	// idle cancels the attempt when no body byte arrives for idleTimeout. The
	// overall RequestTimeout bounds the whole call, but a generation that legitimately
	// runs for minutes needs a shorter "stopped producing" signal — otherwise a
	// silent backend holds a goroutine and a load lease for the full request budget.
	idle        *time.Timer
	idleTimeout time.Duration

	// onFirstByte fires once, on the first non-empty body read.
	onFirstByte func()
}

const maxSniff = 64 << 10

func (s *scanBody) Read(p []byte) (int, error) {
	n, err := s.rc.Read(p)
	if s.idle != nil {
		s.idle.Reset(s.idleTimeout)
	}
	if n > 0 {
		if s.onFirstByte != nil {
			s.onFirstByte()
			s.onFirstByte = nil
		}
		s.sawEnd = s.sc.Feed(p[:n])
		s.appendTail(p[:n])
	}
	if err != nil && err != io.EOF && !s.sawEnd {
		// The label has to name what actually happened, and for most of these
		// it is the CALLER hanging up rather than the upstream stopping.
		//
		// A client that goes away cancels the request context, which fails the
		// read of the upstream body — so it arrives here looking exactly like an
		// upstream abort. Labelling it "upstream_error" asserts a cause the code
		// has not established, and on a saturated fleet it is the whole
		// population: measured live, this counter tracked
		// router_client_disconnects_total sample for sample.
		//
		// Same reasoning as the attribution below. A caller giving up is not the
		// backend's fault, and blaming it would eject healthy backends on
		// exactly the fleet that can least afford to lose one.
		if errors.Is(err, context.Canceled) {
			metrics.StreamAborted.WithLabelValues("client_disconnect").Inc()
		} else {
			metrics.StreamAborted.WithLabelValues("upstream_error").Inc()
			if s.aborted == nil {
				s.aborted = fmt.Errorf("upstream stream aborted before its terminal marker: %w", err)
			}
		}
	}
	return n, err
}

func (s *scanBody) appendTail(p []byte) {
	s.total += len(p)
	s.tail = append(s.tail, p...)
	if len(s.tail) > maxSniff {
		s.tail = s.tail[len(s.tail)-maxSniff:]
	}
}

// Close extracts the worker's reported cached-token count.
//
// This is the closed loop on prefix-cache prediction: without it
// router_cache_observed_fraction is never emitted and there is no way to tell
// whether the router's guesses correspond to anything real. Note the worker must
// run with --enable-prompt-tokens-details or the field is simply absent, in which
// case nothing is recorded rather than a misleading zero.
func (s *scanBody) Close() error {
	if s.idle != nil {
		s.idle.Stop()
	}
	s.observeUsage()
	return s.rc.Close()
}

func (s *scanBody) observeUsage() {
	if s.d == nil || len(s.tail) == 0 {
		return
	}
	span := s.tail
	// For SSE the usage lives in the last complete `data: {...}` frame.
	if i := bytes.LastIndex(span, []byte("data: ")); i >= 0 {
		span = span[i+len("data: "):]
		if j := bytes.IndexByte(span, '\n'); j >= 0 {
			span = span[:j]
		}
	} else if s.total > len(s.tail) {
		// A non-SSE body larger than the tail buffer: the retained bytes are a
		// fragment, not valid JSON. Skip rather than parse garbage.
		return
	}
	u, ok := s.d.ExtractUsage(span)
	if !ok || u.PromptTokens <= 0 {
		return
	}
	frac := float64(u.CachedTokens) / float64(u.PromptTokens)
	metrics.CacheObservedFraction.Observe(frac)
	metrics.SetObservedShadow(frac)
}

// joinBase composes the upstream path from the backend's configured base path
// and the client's request path. The rule lives in registry, next to the
// Canonical that decided a backend URL keeps its path at all, so that client
// traffic and the router's own probes cannot drift apart.
func joinBase(base, path string) string { return registry.JoinBasePath(base, path) }
