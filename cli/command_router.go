package cli

import (
	"bytes"
	"compress/flate"
	"compress/gzip"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/andybalholm/brotli"
	"github.com/klauspost/compress/zstd"
	"github.com/weka/kvlab/router/serve"
)

// RouterServeCommand implements the `kvlab router serve` subcommand: a model-aware HTTP
// reverse proxy. Inspects each request's JSON body for the `model` field and
// dispatches to upstreams declared on the command line.
//
// Routing rule syntax (repeatable --route, plus an optional --default):
//
//		"<pattern> => <upstream>[ as <rewrite-model>]"
//
//	  - <pattern>: comma-separated case-insensitive substrings of the requested
//	    model name, or "*" for catch-all.
//	  - <upstream>: scheme://host[:port][/base-path] — the request's path and
//	    query are appended.
//	  - <rewrite-model>: optional. If set, the JSON body's "model" field is
//	    overwritten before forwarding.
//
// First matching --route wins; --default applies if nothing matched.
type RouterServeCommand struct {
	Listen        string        `short:"l" long:"listen" default:":25201" description:"Address to listen on (e.g. :25201 or 127.0.0.1:25201)"`
	Routes        []string      `short:"r" long:"route" description:"Routing rule: '<pattern> => <upstream>[ as <model>]'. Pattern is comma-separated substrings or '*'. Repeat for multiple rules; first match wins."`
	Default       string        `short:"d" long:"default" description:"Catch-all rule: '<upstream>[ as <model>]'. Used when no --route matches."`
	StripAuth     []string      `long:"strip-auth-when" description:"Strip Authorization/x-api-key headers when route pattern matches (comma-separated patterns, repeatable). Useful for unauth'd local upstreams."`
	AutoModel     string        `long:"auto-model" choice:"auto" choice:"off" choice:"force" choice:"only" default:"auto" description:"For routes with no explicit 'as <model>', ask the upstream (GET /v1/models) what it serves and rewrite the request's model to it. 'auto' (default) only rewrites when the upstream serves exactly one model; 'force' always takes the first listed; 'only' maps every request to the one model the upstream serves, follows it when it changes, and answers 503 while the upstream lists several or none; 'off' disables probing."`
	LogHeaders    bool          `long:"log-headers" description:"Log full request/response headers (verbose, may leak tokens)"`
	Capture       string        `long:"capture" choice:"raw" choice:"redacted" description:"Capture each request/response to JSONL for later analysis or replay. 'raw' saves bodies as-is (auth headers always redacted); 'redacted' replaces bodies with 'REDACTED_TOKENS=<approx>'."`
	CaptureDir    string        `long:"capture-dir" description:"Override capture output directory. Default: ~/.kvlab/router/capture/<mode>/"`
	CaptureInst   string        `long:"capture-instance" description:"Name this router in its capture file names: router-<day>-<instance>.jsonl. Set it to something unique per process (a pod name) when several routers write to one directory; two processes must never append to the same file."`
	CaptureSplit  bool          `long:"capture-split-api" description:"Write captures to a directory per API under the capture directory: anthropic/, openai/, and other/ for paths that are neither."`
	CaptureBuffer int           `long:"capture-buffer" default:"512" description:"Async capture channel buffer size; overflow records are dropped and counted."`
	DrainTimeout  time.Duration `long:"drain-timeout" default:"5m" description:"Grace period on SIGTERM/SIGINT: readiness flips to 503 (pod is removed from Service endpoints) and in-flight requests are allowed to finish. Forced shutdown after this deadline."`
	UserPrefix    bool          `long:"user-prefix" description:"Enable per-user path prefix routing. When set, requests at /<user>/v1/<rest> route as /v1/<rest> upstream and the leading path segment is captured as the request's user. Lets clients distinguish themselves by setting ANTHROPIC_BASE_URL=http://router:port/<user>. Default off — behavior is unchanged unless this is enabled."`

	// --- Fleet routing. A --route with several pipe-separated endpoints, or
	// --backends, turns on prefix-cache affinity across them.
	Backends           []string      `long:"backends" description:"Endpoints for the implicit catch-all pool, comma- or pipe-separated. Shorthand for --route '* => a|b|c' — the simplest router: route every model to this set."`
	Passive            bool          `long:"passive-health" description:"Skip active health probing. Required for upstreams with no /health endpoint (a hosted API); their health is inferred from proxied request outcomes."`
	MetricsListen      string        `long:"metrics-listen" default:"127.0.0.1:29000" description:"Address for /metrics and the live KV map at /router-viz. Separate from the inference listener: diagnostic surface is never reachable on the serving path. Empty disables it."`
	MaxNodeConc        int64         `long:"max-node-concurrency" description:"Enables the concurrency split signal: treat a backend at or above this many in-flight requests as saturated without waiting for it to say so. Set it to the backends' vLLM --max-num-seqs. 0 = off; the backend's own 429 remains the ultimate signal either way. When a request's single preferred backend is saturated this way and --retry-time-limit is set, the request waits in a FIFO queue bound to that one backend (depth = this limit) instead of polling the fleet, woken the instant a lease on it releases — preserving the prefix-cache locality the backend was picked for. A queue already at depth answers 503 immediately; a queued request that outlasts --retry-time-limit answers the same 429 it would have without queueing. See router_backend_queued, router_backend_queue_wait_seconds and router_backend_queue_full_total."`
	TTFTHard           time.Duration `long:"hard-ttft-split" description:"Excludes any backend whose p90 time-to-first-token over a rolling 30s window (dispatch to first response body byte, 2xx only; needs >=8 samples) is at or above this, like a node at --max-node-concurrency. Independent of concurrency. 0 = off."`
	TTFTSoft           time.Duration `long:"soft-ttft-split" description:"Needs --no-cost-routing. When the affinity-preferred backend's rolling-30s p90 TTFT exceeds this, prefer splitting to another node (guarded by --cache-split-guard, falling back to queueing on the holder), stacking with --soft-node-concurrency. Works without --hard-ttft-split. 0 = off."`
	RelativeTTFT       bool          `long:"relative-ttft-split" description:"Needs --no-cost-routing. Relative TTFT split (no tunable): skip an affinity holder whose rolling-30s p90 TTFT is above the lowest p90 among the other usable backends, and split only onto a backend whose p90 is below the holder's (a backend with <8 samples reads 0 and is eligible). If none qualifies the request stays on the holder. Guarded by --cache-split-guard. Off by default."`
	RelativeDecode     bool          `long:"relative-decode-split" description:"Needs --no-cost-routing. Relative decode-load split (no tunable): load = estimated context tokens (body bytes/4) of in-flight requests past their first response byte. Skip an affinity holder when some other backend's load + this request's tokens is below the holder's load, and split only onto such a backend, so the target is still less loaded than the holder after taking the request. If none qualifies the request stays on the holder. Guarded by --cache-split-guard. Off by default."`
	CostRouting        bool          `long:"cost-routing" description:"No-op, kept so existing launches keep starting: cost routing is now the default. Use --no-cost-routing for the affinity ladder."`
	NoCostRouting      bool          `long:"no-cost-routing" description:"Route with the affinity ladder instead of the default cost routing (which sends every request to the usable backend with the lowest cost: the tokens it would have to prefill there plus the context tokens that backend is already serving; no tunable). Required by --soft-node-concurrency, --soft-ttft-split, --relative-ttft-split, --relative-decode-split, --transient-fallback-threshold, a non-default --cache-split-guard, and the --pd-*-soft-node-concurrency bands, which only the ladder honours. Cost routing still honours --max-node-concurrency (and its queue), --hard-ttft-split, --rebalance-ratio, --retry-time-limit, --cache-refusal-ttl and --cache-tail-ttl."`
	SoftNodeConc       int64         `long:"soft-node-concurrency" description:"Needs --no-cost-routing. Turns --max-node-concurrency into a band rather than a cliff. Below this a holder is a plain cache hit; at or above it the router prefers to split the request elsewhere; and if nothing clears --cache-split-guard the request goes BACK to the least-loaded holder and queues there until the hard limit. That last step is the point: it keeps the request on a backend that already has the KV rather than paying a full prefill on one that does not. Must be below --max-node-concurrency, which must be set. 0 = off, and the hard limit stays a single cliff."`
	RebalanceRatio     float64       `long:"rebalance-ratio" description:"The imbalance split signal: a backend is saturated while (inflight - fleetMin)/inflight exceeds this. At 0.5 a backend carrying more than twice the fleet minimum stops taking new work. Off by default: a fleet where prefix affinity is working is SUPPOSED to look imbalanced, and spreading it costs cache hits without buying throughput."`
	SplitGuard         float64       `long:"cache-split-guard" default:"0.20" description:"Ladder only (--no-cost-routing; a non-default value is an error under cost routing). A prefix is split onto a backend only while its in-flight is below limit*(1-this). Higher keeps the holder set tighter at the cost of splitting less readily; too low and every backend ends up holding every prefix."`
	TailTTL            time.Duration `long:"cache-tail-ttl" default:"5m" description:"How long a leaf of the shared prefix tree may go untouched before eviction. Memory pressure only: eviction never removes a run that still has children."`
	TransientFallback  float64       `long:"transient-fallback-threshold" description:"Needs --no-cost-routing. Serve a request the split guard refused on a backend WITHOUT recording it as a holder, while that backend is below ref*(1-this) — the same reference the guard measures against. Must be BELOW --cache-split-guard to do anything, since it is the looser bar: at 0.05 against a guard of 0.20, a backend under 80% of the holders' load takes the prefix and keeps it, one between 80% and 95% serves the request and is forgotten. 0 = off, and the guard's rejection is final."`
	PrefillSplit       bool          `long:"prefill-split" description:"Move heavy prefills off decode nodes. When a backend refuses a request with HTTP 503 with an X-Weka-Prefill-Reject header (its WEKA_PREFILL_REJECT_TOKENS), the router runs that prefill on a node it has set aside — draining it of decode work first — then sends the request for decode as usual; the client never sees the refusal. Needs a KV tier the nodes share, or the decode node recomputes what the prefill node computed. With this off, the 503 reaches the client unchanged. Off by default."`
	PrefillSplitMode   string        `long:"prefill-split-mode" default:"reject" choice:"reject" choice:"pd" description:"With --prefill-split, which requests go to a prefill node and how they come back. reject: only a request a backend refuses as a large prefill (503 X-Weka-Prefill-Reject), handed back through the shared KV tier (store, then the decode node loads it). pd: dynamic vanilla P/D over NIXL: EVERY chat/completions request first runs as a prefill leg (max_tokens=1, kv_transfer_params.do_remote_decode) on a prefill node, then goes to a decode node with the returned kv_transfer_params; engines run kv_both with the token P/D boundary. Under pd a leg never waits in the router: it goes at once to the active prefill node with the lowest cost (--pd-prefill-unknown-cost-per-1k). Provisioning is separate and follows the mean time to the prefill's finish of recent requests (--pd-ttft-window, --pd-ttft-high, --pd-ttft-low): high drains a decode node into prefill, low returns a prefill node to decode. --pd-prefill-backends, if set, start as prefill nodes; --prefill-min-nodes is the fewest kept; --prefill-max-fleet-fraction the most. A draining or prefill node never takes a decode leg."`
	PDPrefill          []string      `long:"pd-prefill-backends" description:"Vanilla vLLM NIXL prefill/decode disaggregation. Comma-separated backend URLs that are PREFILL nodes (a subset of --backends, or with --backends=pods:<selector> the discovered http://<PodIP>:<port> URLs, which may appear after start: a missing one only logs a warning); the rest are decode nodes. Every chat/completions request then goes to a prefill node first (a copy with max_tokens=1 and kv_transfer_params.do_remote_decode), and its returned kv_transfer_params go with the original request to a decode node. Both nodes are chosen by the same prefix-affinity and load flow as ordinary routing, over their own set. A failed prefill leg sends the request to a decode node alone, which recomputes. With --prefill-split it needs --prefill-split-mode=pd, and names the nodes the dynamic prefill set starts with. /v1/messages is served over decode nodes only. Off when empty."`
	PDOnReject         bool          `long:"pd-on-reject" description:"With --pd-prefill-backends: serve decode-first instead of running every request through a prefill node. Each request goes to a decode node as an ordinary request (it loads its prefix from the shared KV tier and computes the rest); only one the decode node refuses as a large prefill (503 large_prefill_rejected, the engine's WEKA_PREFILL_REJECT_TOKENS) is re-sent as a prefill leg on a prefill node plus a decode leg with its kv_transfer_params, both carrying vllm_xargs.weka_prefill=1 so neither can be refused again. The refusal comes before any response byte, so streaming callers never see it. Prefill nodes take no decode-first traffic. A refused /v1/messages request goes back to a decode node with the bypass. Not combinable with --prefill-split."`
	PDPrefillSoft      int64         `long:"pd-prefill-soft-node-concurrency" description:"Needs --no-cost-routing. With --pd-prefill-backends: --soft-node-concurrency for the prefill nodes only. 0 = inherit the global value. Same rules: below the (effective) prefill max."`
	PDPrefillMax       int64         `long:"pd-prefill-max-node-concurrency" description:"With --pd-prefill-backends: --max-node-concurrency for the prefill nodes only. 0 = inherit the global value."`
	PDDecodeSoft       int64         `long:"pd-decode-soft-node-concurrency" description:"Needs --no-cost-routing. With --pd-prefill-backends: --soft-node-concurrency for the decode nodes only, which also covers requests that bypass prefill (/v1/messages). 0 = inherit the global value. Same rules: below the (effective) decode max."`
	PDDecodeMax        int64         `long:"pd-decode-max-node-concurrency" description:"With --pd-prefill-backends: --max-node-concurrency for the decode nodes only. A decode-only node can carry far more concurrent requests than a mixed one. 0 = inherit the global value."`
	PrefillBudget      int64         `long:"prefill-node-budget-tokens" description:"Most prefill tokens queued plus in flight on one prefill node. A job larger than this still runs on an otherwise empty node. 0 = 4000000. Not used by --prefill-split-mode=pd, whose legs never wait in the router."`
	PrefillBudgetSoft  bool          `long:"prefill-budget-soft" description:"With --prefill-split-mode=reject: --prefill-node-budget-tokens only steers where jobs go and when a decode node drains into prefill; a job on a prefill node is sent to its engine at once, however many tokens the node is already running, instead of waiting in the router for room (router_prefill_queued_jobs then counts only jobs waiting on a draining node or for --max-node-concurrency). A job sent over budget stays on its node even when a later conversion frees room elsewhere. Off by default: the budget also bounds what is sent to a node."`
	PrefillFraction    float64       `long:"prefill-max-fleet-fraction" default:"0.5" description:"Largest share of a pool that may be draining or prefill nodes: floor(nodes * this), and at least one node always stays in decode. Under --prefill-split-mode=pd every prefill node counts toward it."`
	PrefillConvert     time.Duration `long:"prefill-convert-after" description:"With --prefill-split: drain another decode node for prefill only once the least-loaded prefill node has been over --prefill-node-budget-tokens for this long; jobs queue on it meanwhile. A drained node serves no new decode and no prefill until its decodes finish, so a brief overflow is cheaper to queue than to convert for. 0 = convert at once."`
	PrefillDrainMin    time.Duration `long:"prefill-drain-min-interval" default:"5s" description:"With --prefill-split (either mode): at least this long between two decisions to drain a decode node into prefill. An overflow from an over-estimated prefill charge, or from a burst that finishes quickly, gets this long to clear before another decode node is given up; jobs queue on the prefill nodes meanwhile (router_prefill_drains_deferred_total counts the jobs held back). Never delays the first prefill node. 0 = no limit."`
	PrefillMaxDraining int           `long:"prefill-max-draining" default:"2" description:"With --prefill-split-mode=reject: at most this many decode nodes drain into prefill at once; jobs queue on the prefill nodes meanwhile (router_prefill_drains_deferred_total counts the jobs held back). A drain also waits while the nodes already draining, each counted as --prefill-node-budget-tokens of room, cover the pending prefill tokens. 0 = no cap."`
	PDTTFTWindow       int           `long:"pd-ttft-window" default:"32" description:"With --prefill-split-mode=pd and --pd-ttft-window-time 0: how many recent P/D requests the provisioning signal averages; after an action the next waits --prefill-drain-min-interval and this many fresh requests. The signal is the time to the prefill's finish: router arrival to the prefill leg's kv_transfer_params (router wait plus prefill service), for requests whose prefill leg handed off its KV. What decode adds after the hand-off is not in it. A window with no request in the last 10s takes no action."`
	PDTTFTWindowTime   time.Duration `long:"pd-ttft-window-time" default:"30s" description:"With --prefill-split-mode=pd: the provisioning signal is the mean time to the prefill's finish (arrival to the prefill leg's kv_transfer_params) of the requests in the last this long, instead of the last --pd-ttft-window requests. The window restarts at every provisioning action, and the next action waits for a full window (and --prefill-drain-min-interval): a drain changes prefill times only once it has become a prefill node. A window with fewer than 16 requests, or none, takes no action: an idle fleet keeps its prefill nodes. 0 = use the count window."`
	PDDecodeSample     time.Duration `long:"pd-decode-sample-interval" default:"5s" description:"With --prefill-split-mode=pd: how often every decode node's /metrics is read for the decode-starvation signal: vllm:kv_cache_usage_perc (the highest across its engines) and vllm:num_requests_waiting (summed)."`
	PDDecodeStarveKV   float64       `long:"pd-decode-starve-kv" default:"0.95" description:"With --prefill-split-mode=pd: a decode node is starved at a sample when its KV cache usage is at least this (0-1) and --pd-decode-starve-waiting requests are waiting on it."`
	PDDecodeStarveW    float64       `long:"pd-decode-starve-waiting" default:"1" description:"With --prefill-split-mode=pd: the requests that must be waiting on a decode node, with --pd-decode-starve-kv KV usage, for it to count as starved at a sample."`
	PDDecodeStarveF    float64       `long:"pd-decode-starve-fraction" default:"0.5" description:"With --prefill-split-mode=pd: the decode side is starved while the share of starved decode nodes, averaged over the provisioning window (--pd-ttft-window-time, restarting at every action), is at least this. router_pd_decode_starved is that test applied to router_pd_decode_starved_fraction; both are published together, from the window the last decision read. No sample is not starved. While starved: a prefill node returns to decode below --pd-starved-shrink-guard, one is added at --pd-starved-ttft-high or above, and in between the window holds."`
	PDStarvedGuard     time.Duration `long:"pd-starved-shrink-guard" default:"5s" description:"With --prefill-split-mode=pd, while the decode side is starved: below this mean time to the prefill's finish a prefill node returns to decode (the newest drain is abandoned first)."`
	PDStarvedHigh      time.Duration `long:"pd-starved-ttft-high" default:"10s" description:"With --prefill-split-mode=pd, while the decode side is starved: at or above this mean time to the prefill's finish a decode node is still drained into prefill; between --pd-starved-shrink-guard and this the window holds."`
	PDDecodeIdleKV     float64       `long:"pd-decode-idle-kv" default:"0.6" description:"With --prefill-split-mode=pd: a decode node is idle at a sample when its KV cache usage is below this (0-1) and nothing is waiting on it."`
	PDDecodeIdleF      float64       `long:"pd-decode-idle-fraction" default:"0.5" description:"With --prefill-split-mode=pd: the decode side is underutilized while the share of idle decode nodes, averaged over the samples of the last --pd-underutil-window-time since the last provisioning action, is at least this; router_pd_decode_underutilized is that test applied to router_pd_decode_underutilized_fraction, both published together. No sample is not underutilized. Starvation takes precedence. While underutilized the window in force is --pd-underutil-window-time, no prefill node returns to decode, and one is added at --pd-underutil-ttft-high or above (else the window holds). Above 1 turns it off."`
	PDUnderutilHigh    time.Duration `long:"pd-underutil-ttft-high" default:"2s" description:"With --prefill-split-mode=pd, while the decode side is underutilized: at or above this mean time to the prefill's finish a decode node is drained into prefill; below it the window holds."`
	PDUnderutilWindow  time.Duration `long:"pd-underutil-window-time" default:"10s" description:"With --prefill-split-mode=pd: the window underutilization is judged on, and, while the decode side is underutilized, the provisioning window in force (prefill-finish mean, starvation and pacing) instead of --pd-ttft-window-time. It restarts at every action."`
	PDDrainSkipStarved string        `long:"pd-drain-skip-starved" choice:"true" choice:"false" default:"true" optional:"yes" optional-value:"true" description:"With --prefill-split-mode=pd (default on): a drain into prefill, for any reason (ttft_high, decode_starved_ttft_high, underutil_ttft_high, min_nodes), never picks a decode node that is starved by its LATEST decode sample (KV cache usage at or above --pd-decode-starve-kv and requests waiting at or above --pd-decode-starve-waiting; no sample yet, or an unread one, is not starved). With every decode node starved nothing is drained: the window holds (reason drain_blocked_all_starved) and restarts. router_pd_drain_candidates counts the decode nodes a drain may pick. --pd-drain-skip-starved=false picks among all decode nodes."`
	PDTTFTHigh         time.Duration `long:"pd-ttft-high" default:"5s" description:"With --prefill-split-mode=pd, while the decode side is not starved: at or above this mean time to the prefill's finish (see --pd-ttft-window) one decode node is drained into prefill. After any provisioning action the next waits --prefill-drain-min-interval and --pd-ttft-window fresh requests."`
	PDTTFTLow          time.Duration `long:"pd-ttft-low" default:"1s" description:"With --prefill-split-mode=pd, while the decode side is not starved: at or below this mean time to the prefill's finish (see --pd-ttft-window) the newest drain is abandoned, or else the prefill node holding the fewest prefix tokens returns to decode (no new legs, then decode once its in-flight legs end); never below --prefill-min-nodes."`
	PDUnknownCost      time.Duration `long:"pd-prefill-unknown-cost-per-1k" default:"10ms" description:"With --prefill-split-mode=pd: a prefill leg goes to the active prefill node with the lowest cost, its estimated leg time (service EWMA x (1 + legs in flight / 4)) plus this much per 1,000 prompt tokens the node is not known to hold in its prefill tree. Known prefix is free. Legs never wait in the router."`
	PrefillMinNodes    int           `long:"prefill-min-nodes" default:"1" description:"With --prefill-split-mode=pd: the fewest prefill nodes. None is released below it, and the router drains decode nodes to reach it (with no --pd-prefill-backends, at start). --pd-prefill-backends are only the nodes that start as prefill nodes; they are released like any other."`
	PrefillInitial     int           `long:"prefill-initial-nodes" description:"With --prefill-split-mode=reject: this many nodes are prefill nodes from the start, so a cold-start burst of large prefills finds them ready rather than waiting for drains (--prefill-convert-after, --prefill-drain-min-interval). Each is taken, straight into prefill, as soon as it is healthy and has nothing in flight (with --backends=pods:<selector> as pods appear, until the count is reached), spread across hosts, then by URL; never beyond --prefill-max-fleet-fraction. They are ordinary prefill nodes afterwards: --prefill-release-idle returns them to decode like any other, but its clock starts only when a node finishes its first job, so they wait for the first burst however late it comes, and they are not taken again. Not a floor. 0 = off: the fleet starts with no prefill node. Not valid with --prefill-split-mode=pd (use --pd-prefill-backends)."`
	PrefillStoreUnit   int64         `long:"prefill-store-unit-tokens" description:"With --prefill-split under cost routing: the granularity, in tokens, at which the shared KV tier stores a prompt. After a successful prefill job the decode resend treats floor(prompt/unit)*unit leading tokens as loadable by every decode node (no node is charged prefill for them); a node holding more keeps that advantage only past the cut. 0 = the whole prompt."`
	MoveWeight         float64       `long:"move-cost-weight" default:"4" description:"Cost routing, for P/D legs (--pd-prefill-backends) and --prefill-split jobs: how many times the tokens a node lacks (to recompute on a prefill node, or to receive by KV transfer on a decode node) weigh against that node's load. A conversation leaves the node holding its prefix only when that node's extra queue or load exceeds this many times the cost of moving. 1 is a greedy time-to-first-token choice, which is unstable on a compute-bound fleet without a shared KV tier. Ordinary requests are unaffected."`
	PrefillIdle        time.Duration `long:"prefill-release-idle" description:"With --prefill-split: a prefill node returns to decode only after this long with no prefill job, so a burst arriving just after its last job finds it ready rather than draining a node afresh. 0 = return at once. Under --prefill-split-mode=pd never below --prefill-min-nodes."`
	RetryTimeLimit     time.Duration `long:"retry-time-limit" description:"Keep re-deciding a request that no backend can currently take for up to this long before answering 429, backing off 10ms/20ms/50ms/... to 3s with jitter. Applies to CAPACITY refusals only — every backend saturated, or the split guard declining a duplicate — both of which stop being true the moment any in-flight request completes. A client would retry anyway; this does the waiting where the fleet's state is already known. 0 = off, answer immediately. NOTE this is a per-attempt hold, not a per-request budget: a client that retries a shed request pays it again on every attempt, so the added latency is this value TIMES the attempt count. Measured against a client retrying ~18 times, a 10s setting produced ~190s of added latency before the request finally failed. Also the wait budget for --max-node-concurrency's per-backend queue (see there): this is reused rather than adding a second timeout flag, since both describe the same thing — how long to wait out a capacity refusal before answering 429."`
	MaxNodeQueueDepth  int64         `long:"max-node-concurrency-queue-depth" description:"Overrides the depth of --max-node-concurrency's per-backend wait queue, independent of the concurrency limit itself. 0 (the default) preserves the original behaviour exactly: depth equals --max-node-concurrency's value, one queue slot per concurrency slot. Set a positive number to size the queue independently — e.g. a large value to make it effectively unbounded for a test that wants requests arriving at full capacity to actually wait rather than risk an early 503 from too tight a bound. It is still a bound, not true unlimited queueing: router memory is the reason one exists at all (see --max-node-concurrency). Only meaningful when --max-node-concurrency is also set; with that at 0 the whole signal is inert and this flag is a no-op."`
	RefusalTTL         time.Duration `long:"cache-refusal-ttl" default:"2s" description:"How long a backend's own 429 keeps it out of its prefixes. Cleared early by any success from it, and by its in-flight dropping below the level it refused at."`

	// --- Listener behaviour.
	APIKeyFile          string        `long:"api-key-file" description:"Read the inbound API key from this file. PREFER this to --api-key: a key given as a flag is visible in a process listing and in the pod spec that launched it."`
	APIKey              string        `long:"api-key" description:"Require this key on inference and admin requests. Empty leaves the listener unauthenticated, which is logged loudly at startup."`
	CORSOrigins         []string      `long:"cors-origins" description:"Origins permitted to call the inference listener. '*' cannot be combined with --api-key."`
	PathAllowlist       []string      `long:"path-allowlist" description:"Restrict which upstream paths may be proxied. Empty allows every path."`
	MaxBodyBytes        int64         `long:"max-body-bytes" default:"67108864" description:"Maximum request body. Bodies are buffered whole so a retry can replay them, so this is the real per-request memory bound."`
	MaxConcurrent       int           `long:"max-concurrent-requests" description:"Router-wide in-flight cap, OFF by default. Set it and the router sheds 503 router_at_capacity above that many requests in flight. Leave it unset and capacity is decided end to end: a vLLM answers 429 when it is full, the flow tries this prefix's other holders, and the router answers 429 only once nothing can take the request. An arbitrary router-side ceiling refuses work the fleet could still do, and does it without knowing anything about the fleet."`
	MaxAttempts         int           `long:"max-attempts" default:"2" description:"Upstream attempts including the first, after a FAILURE. A 429 does not spend this budget: refusals draw on their own, bounded by the number of endpoints."`
	RequestTimeout      time.Duration `long:"request-timeout" default:"600s" description:"Overall upstream request deadline."`
	IdleTimeout         time.Duration `long:"idle-timeout" default:"300s" description:"Abort a stream that has produced nothing for this long."`
	UpstreamCred        string        `long:"upstream-credential" description:"Credential presented to upstreams, replacing the client's."`
	HealthInterval      time.Duration `long:"health-interval" default:"15s" description:"How often a HEALTHY backend is re-probed. Can be slow: a healthy backend that breaks is caught by real traffic failing, since an upstream 5xx trips its circuit and removes it from selection."`
	HealthUnhealthy     time.Duration `long:"health-unhealthy-interval" default:"1s" description:"How often a backend that is NOT healthy is re-probed. Much shorter on purpose: a recovered backend stays out of rotation for this long, and every request that could have used its warm cache goes somewhere colder."`
	HealthTimeout       time.Duration `long:"health-timeout" default:"5s" description:"Health probe timeout. Must be below the interval, or probes fall behind forever."`
	HealthPath          string        `long:"health-path" default:"/health" description:"Path probed on each backend."`
	VLLMMetrics         bool          `long:"vllm-metrics" description:"No-op, kept so existing deployments keep starting: aggregation is now on by default. Use --no-vllm-metrics to turn it off."`
	NoVLLMMetrics       bool          `long:"no-vllm-metrics" description:"Turn OFF aggregation of upstream vLLM counters into router-level totals. Aggregation is on by default and is not conditional on the API key — the key governs only WHERE /metrics is exposed. Only endpoints discovered to be vLLM are scraped, so a hosted API in the same router is never asked. Totals accumulate DELTAS, so they never go backwards when a pod restarts or the fleet scales down, and an unreachable backend simply stops contributing rather than failing the cycle — which is why this needs no opt-in. Watch router_vllm_metrics_endpoints to tell an idle fleet from an unreachable one."`
	VLLMMetricsEvery    time.Duration `long:"vllm-metrics-interval" default:"30s" description:"How often each discovered vLLM endpoint is scraped."`
	VLLMMetricsNames    []string      `long:"vllm-metrics-name" description:"Upstream counter to aggregate; repeatable. Default: vllm:prompt_tokens_by_source_total, sglang:cached_tokens_total and sglang:prompt_tokens_total. Re-exporting every series would multiply cardinality by the fleet size."`
	BackendMetrics      bool          `long:"backend-metrics" description:"Engine-neutral alias of --vllm-metrics (no-op: aggregation is on by default)."`
	NoBackendMetrics    bool          `long:"no-backend-metrics" description:"Engine-neutral alias of --no-vllm-metrics. The aggregator covers vLLM and SGLang backends alike; either flag turns it off."`
	BackendMetricsEvery time.Duration `long:"backend-metrics-interval" description:"Engine-neutral alias of --vllm-metrics-interval; when set it wins."`
	BackendMetricsNames []string      `long:"backend-metrics-name" description:"Engine-neutral alias of --vllm-metrics-name; repeatable, and combined with it. Default: vllm:prompt_tokens_by_source_total, sglang:cached_tokens_total and sglang:prompt_tokens_total (request-level counters only — never add per-rank gauges)."`
	// --- Anthropic Messages API translation.
	AnthropicAPI      bool     `long:"anthropic-api" description:"Serve the Anthropic Messages API (POST /v1/messages, /v1/messages/count_tokens) by translating to the backends' /v1/chat/completions and back: system, text/image/tool_use/tool_result blocks, tools and tool_choice, stop sequences, sampling params, thinking, streaming (SSE) and errors. Lets an Anthropic client such as Claude Code use an OpenAI-only fleet. Translated requests are routed exactly like chat completions. Off by default; with it off /v1/messages is proxied untranslated."`
	AnthropicModelMap []string `long:"anthropic-model-map" description:"With --anthropic-api: '<pattern>=<model>' sets the model names to translate. Pattern is comma-separated case-insensitive substrings or '*'; first match wins; repeatable. E.g. '*=my-org/my-model' translates every Claude model name Claude Code sends (main and small/fast) to the backend's. A model matching no rule is a native Anthropic model: the Messages request is forwarded UNTRANSLATED to its route — the way to put a route to https://api.anthropic.com ('using client') behind the same router while serving local models. Responses echo the client's name."`
	AnthropicThinking string   `long:"anthropic-thinking" choice:"request" choice:"always" choice:"never" default:"request" description:"With --anthropic-api: when the backend's reasoning (reasoning_content / reasoning) is returned as thinking blocks. 'request' (default): only when the request enabled thinking, as Anthropic does; 'always'; 'never'. Reasoning not returned is dropped."`
	AnthropicThinkKw  []string `long:"anthropic-thinking-kwarg" default:"thinking" description:"With --anthropic-api: chat_template_kwargs key set true/false from the request's thinking (enabled/adaptive vs disabled); repeatable. 'thinking' is DeepSeek's switch, 'enable_thinking' Qwen's. A request without thinking leaves the backend's default. Pass an empty value to send none."`
	AnthropicMaxTok   int      `long:"anthropic-max-tokens-cap" description:"With --anthropic-api: clamp the client's max_tokens to this. Claude Code asks for 32k+ output tokens on every request, which a backend whose context cannot fit prompt+max_tokens rejects. 0 = forward as sent."`
	AnthropicDebugDir string   `long:"anthropic-debug-dir" description:"With --anthropic-api: append every exchange in both formats (Anthropic request, translated OpenAI request, raw backend response, translated response) to <dir>/anthropic-exchanges.jsonl. Bodies only, never headers. For diagnosing translation vs model behaviour; contains full prompts."`

	LogLevel  string `long:"log-level" default:"info" description:"debug, info, warn or error."`
	LogFormat string `long:"log-format" choice:"json" choice:"text" default:"json" description:"Log output format."`
}

type routeRule struct {
	patterns []string // lowercased substrings; empty means catch-all (or discover)
	// endpoints are the interchangeable upstreams serving these models. One is
	// a plain proxy; several and the affinity flow routes between them. The
	// pipe-separated form is the same syntax the client already accepts for a
	// multi-endpoint model, so `a|b|c` means the same thing on both sides.
	endpoints []string
	// discoverSelector populates the pool from Kubernetes pods by label,
	// written as an endpoint of the form pods:<selector>.
	discoverSelector string
	// discoverPort and discoverPortName come from the same token, as
	// "pods:<selector>:<port|name>". Per route, because two pools may live on
	// different ports and a single global flag could not say so.
	discoverPort     int
	discoverPortName string
	rewriteModel     string
	// credentialFile holds the router's own key for this pool, from
	// "<upstream> using <file>".
	credentialFile string
	// forwardClient passes the caller's own credential upstream ("using client").
	forwardClient bool
	stripAuth     bool
	// passive skips active health probing, for an upstream with no /health —
	// a hosted API. Its health is inferred from proxied request outcomes.
	passive bool

	// autoModel holds the model discovered from the upstream's /v1/models when
	// the rule carries no explicit `as <model>` (see command_router_automodel.go).
	// Nil until a probe succeeds, and written by a background retry goroutine
	// while requests are being served — hence the atomic. Read via
	// effectiveRewrite, never directly.
	autoModel atomic.Pointer[string]
	// discover means the route has no patterns of its own: ask the pool
	// what it serves and match on the answer, and translate exactly those
	// models. Set by the 'discover' pattern: 'discover => url'.
	discover bool
}

// effectiveRewrite is the model name to write into the forwarded body, or ""
// to forward the client's own. An explicit `as <model>` always wins over
// discovery: the operator said it, we don't second-guess it.
func (r *routeRule) effectiveRewrite() string {
	if r.rewriteModel != "" {
		return r.rewriteModel
	}
	if m := r.autoModel.Load(); m != nil {
		return *m
	}
	return ""
}

func (r *routeRule) matches(model string) bool {
	if r.discover {
		// A discover rule claims nothing locally; the gateway route inside
		// serve is matched on the derived listing instead.
		return false
	}
	if len(r.patterns) == 0 {
		return true
	}
	lower := strings.ToLower(model)
	for _, p := range r.patterns {
		if strings.Contains(lower, p) {
			return true
		}
	}
	return false
}

func (r *routeRule) describe() string {
	pat := "*"
	if len(r.patterns) > 0 {
		pat = strings.Join(r.patterns, ",")
	}
	out := fmt.Sprintf("%s => %s", pat, strings.Join(r.endpoints, "|"))
	if r.rewriteModel != "" {
		out += " as " + r.rewriteModel
	} else if m := r.autoModel.Load(); m != nil {
		out += " as " + *m + " (auto-discovered)"
	}
	if r.stripAuth {
		out += " (strip-auth)"
	}
	return out
}

// validateRouting rejects contradictory routing-mode flags.
func (c *RouterServeCommand) validateRouting() error {
	if c.CostRouting && c.NoCostRouting {
		return fmt.Errorf("--cost-routing and --no-cost-routing are mutually exclusive")
	}
	return nil
}

func (c *RouterServeCommand) Execute(args []string) error {
	if err := c.validateRouting(); err != nil {
		return err
	}
	rules, err := c.buildRules()
	if err != nil {
		return err
	}
	if len(rules) == 0 {
		return fmt.Errorf("no routes configured: provide --backends, --route or --default")
	}

	stripPatterns := normalizePatternList(c.StripAuth)
	for _, r := range rules {
		// A discover rule carries no patterns, so it matches the '*' strip
		// token like a catch-all does.
		if matchesAny(r.patterns, stripPatterns) || (len(r.patterns) == 0 && hasCatchAll(stripPatterns)) {
			r.stripAuth = true
		}
	}

	var hook serve.CaptureHook
	if c.Capture != "" {
		dir := resolveCaptureDir(c.CaptureDir, c.Capture)
		sink, err := newCaptureSink(captureMode(c.Capture), dir, c.CaptureInst, c.CaptureSplit, c.CaptureBuffer)
		if err != nil {
			return fmt.Errorf("init capture: %w", err)
		}
		defer sink.close()
		hook = &captureAdapter{sink: sink}
		log.Printf("capture: mode=%s dir=%s buffer=%d", c.Capture, dir, c.CaptureBuffer)
	}

	routes := make([]serve.Route, 0, len(rules))
	for _, r := range rules {
		pat := "*"
		if len(r.patterns) > 0 {
			pat = strings.Join(r.patterns, ",")
		}
		routes = append(routes, serve.Route{
			Patterns:                pat,
			Endpoints:               r.endpoints,
			DiscoverySelector:       r.discoverSelector,
			DiscoveryPort:           r.discoverPort,
			DiscoveryPortName:       r.discoverPortName,
			CredentialFile:          r.credentialFile,
			ForwardClientCredential: r.forwardClient,
			RewriteModel:            r.rewriteModel,
			StripAuth:               r.stripAuth,
			Passive:                 c.Passive,
			DiscoverModels:          r.discover,
		})
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	return serve.Run(ctx, serve.Options{
		Listen:                c.Listen,
		MetricsListen:         c.MetricsListen,
		Routes:                routes,
		APIKey:                c.APIKey,
		APIKeyFile:            c.APIKeyFile,
		CORSOrigins:           c.CORSOrigins,
		PathAllowlist:         c.PathAllowlist,
		UserPrefix:            c.UserPrefix,
		MaxBodyBytes:          c.MaxBodyBytes,
		MaxConcurrentRequests: c.MaxConcurrent,
		NodeConcurrency:       c.MaxNodeConc,
		SoftNodeConcurrency:   c.SoftNodeConc,
		TTFTHard:              c.TTFTHard,
		TTFTSoft:              c.TTFTSoft,
		RelativeTTFT:          c.RelativeTTFT,
		RelativeDecode:        c.RelativeDecode,
		CostRouting:           !c.NoCostRouting,
		RebalanceRatio:        c.RebalanceRatio,
		PrefillSplit:          c.PrefillSplit,
		PDPrefillBackends:     splitList(joinBackends(c.PDPrefill)),
		PDOnReject:            c.PDOnReject,

		PDPrefillSoftNodeConcurrency: c.PDPrefillSoft,
		PDPrefillMaxNodeConcurrency:  c.PDPrefillMax,
		PDDecodeSoftNodeConcurrency:  c.PDDecodeSoft,
		PDDecodeMaxNodeConcurrency:   c.PDDecodeMax,
		PrefillNodeBudgetTokens:      c.PrefillBudget,
		PrefillBudgetSoft:            c.PrefillBudgetSoft,
		PrefillMaxFleetFraction:      c.PrefillFraction,
		PrefillConvertAfter:          c.PrefillConvert,
		PrefillReleaseIdle:           c.PrefillIdle,
		PrefillStoreUnitTokens:       c.PrefillStoreUnit,
		PrefillDrainMinInterval:      c.PrefillDrainMin,
		PrefillMaxDraining:           c.PrefillMaxDraining,
		PDTTFTWindow:                 c.PDTTFTWindow,
		PDTTFTWindowTime:             c.PDTTFTWindowTime,
		PDDecodeSampleInterval:       c.PDDecodeSample,
		PDDecodeStarveKV:             c.PDDecodeStarveKV,
		PDDecodeStarveWaiting:        c.PDDecodeStarveW,
		PDDecodeStarveFraction:       c.PDDecodeStarveF,
		PDStarvedShrinkGuard:         c.PDStarvedGuard,
		PDStarvedTTFTHigh:            c.PDStarvedHigh,
		PDDecodeIdleKV:               c.PDDecodeIdleKV,
		PDDecodeIdleFraction:         c.PDDecodeIdleF,
		PDUnderutilTTFTHigh:          c.PDUnderutilHigh,
		PDUnderutilWindowTime:        c.PDUnderutilWindow,
		PDDrainIncludeStarved:        c.PDDrainSkipStarved == "false",
		PDTTFTHigh:                   c.PDTTFTHigh,
		PDTTFTLow:                    c.PDTTFTLow,
		PDUnknownCostPer1K:           c.PDUnknownCost,
		PrefillMinNodes:              c.PrefillMinNodes,
		PrefillInitialNodes:          c.PrefillInitial,
		PrefillSplitMode:             c.PrefillSplitMode,
		MoveWeight:                   c.MoveWeight,
		AutoModel:                    c.AutoModel,
		SplitGuard:                   c.SplitGuard,
		TransientFallback:            c.TransientFallback,
		RetryTimeLimit:               c.RetryTimeLimit,
		TailTTL:                      c.TailTTL,
		RefusalTTL:                   c.RefusalTTL,
		MaxNodeQueueDepth:            c.MaxNodeQueueDepth,
		HealthInterval:               c.HealthInterval,
		HealthUnhealthy:              c.HealthUnhealthy,
		HealthTimeout:                c.HealthTimeout,
		HealthPath:                   c.HealthPath,
		DisableVLLMMetrics:           c.NoVLLMMetrics || c.NoBackendMetrics,
		VLLMMetricsInterval:          c.metricsInterval(),
		VLLMMetricsNames:             append(append([]string(nil), c.VLLMMetricsNames...), c.BackendMetricsNames...),
		MaxAttempts:                  c.MaxAttempts,
		RequestTimeout:               c.RequestTimeout,
		IdleTimeout:                  c.IdleTimeout,
		UpstreamCredential:           c.UpstreamCred,
		DrainDeadline:                c.DrainTimeout,
		Capture:                      hook,
		Anthropic:                    c.anthropicOptions(),
		LogLevel:                     c.LogLevel,
		LogFormat:                    c.LogFormat,
	})
}

// captureAdapter turns serve's routing-outcome view into the capture record
// schema the replay tooling reads. serve knows nothing about that schema, and
// this file knows nothing about routing — which is the point of the seam.
type captureAdapter struct {
	sink *captureSink
}

func (a *captureAdapter) Record(ev serve.Captured) {
	if ev.RespTruncated {
		log.Printf("capture: [#%d] response exceeded the capture limit; usage may be missing", ev.ID)
	}
	if body, err := decompressBody(ev.RespBody, ev.RespHeaders.Get("Content-Encoding")); err != nil {
		log.Printf("capture: [#%d] response not decoded, storing as received: %v", ev.ID, err)
	} else {
		ev.RespBody = body
	}
	rec := buildCaptureRecord(a.sink.mode, ev.ID, ev.Started, ev.Request,
		ev.InboundHeaders, ev.ReqBody, ev.Backend, ev.Pool, ev.ModelOut,
		ev.Status, ev.RespHeaders, ev.RespBody, ev.UpstreamLatency, ev.Total, nil, ev.User)
	if rec != nil {
		a.sink.offer(rec)
	}
}

func trackInFlight(wg *sync.WaitGroup, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		wg.Add(1)
		defer wg.Done()
		next.ServeHTTP(w, r)
	})
}

// joinBackends turns the --backends shorthand into the endpoint half of a
// route. Commas separate endpoints, EXCEPT inside a pods: token, where a comma
// separates labels:
//
//	--backends pods:app=vllm,tier=prod
//
// Rewriting every comma to a pipe — which is what this did — split that
// selector into two endpoints, one of them the nonsense "tier=prod". The
// shorthand has to survive the syntax it is shorthand for.
// splitList undoes joinBackends: a pipe-joined list back into its elements.
func splitList(joined string) []string {
	if joined == "" {
		return nil
	}
	return strings.Split(joined, "|")
}

func joinBackends(backends []string) string {
	var out []string
	for _, b := range backends {
		for _, part := range strings.Split(b, "|") {
			part = strings.TrimSpace(part)
			if part == "" {
				continue
			}
			if strings.HasPrefix(part, "pods:") {
				out = append(out, part) // commas here are label separators
				continue
			}
			for _, ep := range strings.Split(part, ",") {
				if ep = strings.TrimSpace(ep); ep != "" {
					out = append(out, ep)
				}
			}
		}
	}
	return strings.Join(out, "|")
}

func (c *RouterServeCommand) buildRules() ([]*routeRule, error) {
	var rules []*routeRule
	for _, spec := range c.Routes {
		r, err := parseRoute(spec)
		if err != nil {
			return nil, fmt.Errorf("invalid --route %q: %w", spec, err)
		}
		rules = append(rules, r)
	}
	// --backends is the simplest form: route every model to this set. It is
	// shorthand for "* => a|b|c", which is why it produces a rule rather than a
	// special case downstream.
	if len(c.Backends) > 0 {
		joined := joinBackends(c.Backends)
		r, err := parseRoute("* => " + joined)
		if err != nil {
			return nil, fmt.Errorf("invalid --backends %q: %w", joined, err)
		}
		rules = append(rules, r)
	}
	if c.Default != "" {
		// Treat --default as "* => <upstream>[ as <model>]"
		r, err := parseRoute("* => " + c.Default)
		if err != nil {
			return nil, fmt.Errorf("invalid --default %q: %w", c.Default, err)
		}
		rules = append(rules, r)
	}
	return rules, nil
}

func parseRoute(spec string) (*routeRule, error) {
	sep := "=>"
	idx := strings.Index(spec, sep)
	if idx < 0 {
		// Allow single '=' as a fallback separator.
		if eq := strings.Index(spec, "="); eq > 0 {
			idx = eq
			sep = "="
		} else {
			return nil, fmt.Errorf("expected '<pattern> => <upstream>'")
		}
	}
	lhs := strings.TrimSpace(spec[:idx])
	rhs := strings.TrimSpace(spec[idx+len(sep):])
	if lhs == "" || rhs == "" {
		return nil, fmt.Errorf("empty pattern or upstream")
	}

	upstreams, credRef := splitUsing(rhs)
	forwardClient := strings.EqualFold(credRef, "client")
	credFile := credRef
	if forwardClient {
		credFile = ""
	}
	upstreams, rewrite := splitAsModel(upstreams)
	var endpoints []string
	var selector string
	var discPort int
	var discPortName string
	for _, raw := range strings.Split(upstreams, "|") {
		raw = strings.TrimSpace(raw)
		if raw == "" {
			continue
		}
		// pods:<selector> populates the pool from Kubernetes instead of naming
		// endpoints. It is an endpoint position rather than a separate flag so
		// one route still describes one pool, and so a pool can mix discovered
		// pods with statically named ones during a migration.
		if rest, ok := strings.CutPrefix(raw, "pods:"); ok {
			sel, port, portName, err := parsePodsToken(rest)
			if err != nil {
				return nil, err
			}
			selector, discPort, discPortName = sel, port, portName
			continue
		}
		u, err := url.Parse(raw)
		if err != nil {
			return nil, fmt.Errorf("bad upstream URL %q: %w", raw, err)
		}
		if u.Scheme == "" || u.Host == "" {
			return nil, fmt.Errorf("upstream must include scheme and host: %q", raw)
		}
		endpoints = append(endpoints, strings.TrimRight(u.String(), "/"))
	}
	if len(endpoints) == 0 && selector == "" {
		return nil, fmt.Errorf("no upstream endpoints")
	}

	var patterns []string
	discover := false
	if lhs != "*" {
		if strings.EqualFold(lhs, "discover") {
			// 'discover => url': claim exactly the models this pool serves,
			// by their own ids, once its /v1/models answers. Until then the
			// route matches nothing, and the request falls through to the
			// next rule.
			discover = true
		} else {
			patterns = normalizePatternList([]string{lhs})
		}
	}
	return &routeRule{patterns: patterns, endpoints: endpoints,
		discoverSelector: selector, discoverPort: discPort, discoverPortName: discPortName,
		rewriteModel:   rewrite,
		credentialFile: credFile, forwardClient: forwardClient, discover: discover}, nil
}

// parsePodsToken reads the endpoint form
//
//	pods:<label-selector>[:<port>|:<port-name>]
//
// The port lives in the route rather than in a flag of its own because it
// belongs to the pool being described, not to the router. A router fronting two
// fleets on different ports had no way to say so when this was one global flag,
// which defeated the reason pod discovery exists.
//
// A colon is safe as the separator: Kubernetes label keys and values admit
// alphanumerics, '-', '_', '.' and a '/' in the key, and never ':'.
//
// Discovery always searches the router's OWN namespace. There is no syntax for
// another one, deliberately — reading pods across namespaces needs a ClusterRole,
// and a standing cluster-wide read for every router is a poor trade for a case
// that a second router in the other namespace covers.
func parsePodsToken(rest string) (selector string, port int, portName string, err error) {
	rest = strings.TrimSpace(rest)
	if i := strings.LastIndexByte(rest, ':'); i >= 0 {
		selector, rest = strings.TrimSpace(rest[:i]), strings.TrimSpace(rest[i+1:])
		if rest == "" {
			return "", 0, "", fmt.Errorf("pods:%s — empty port after ':'", selector)
		}
		if n, convErr := strconv.Atoi(rest); convErr == nil {
			if n <= 0 || n > 65535 {
				return "", 0, "", fmt.Errorf("pods:%s — port %d out of range", selector, n)
			}
			port = n
		} else {
			portName = rest
		}
	} else {
		selector = rest
	}
	if selector == "" {
		return "", 0, "", fmt.Errorf("pods: needs a label selector")
	}
	return selector, port, portName, nil
}

// splitUsing separates "<upstream> using <ref>", how this pool authenticates.
//
//	using /path/to/secret   the ROUTER's own key, read from a mounted file — a
//	                        path rather than a value so the secret never appears
//	                        in a process listing or a pod spec
//	using client            forward the CALLER's credential, which a hosted API
//	                        the user pays for requires
//
// Neither means send no credential at all, which is the safe default: a user's
// key reaching an internal backend has to take saying so out loud.
func splitUsing(s string) (rest, credFile string) {
	lower := strings.ToLower(s)
	idx := strings.LastIndex(lower, " using ")
	if idx < 0 {
		return strings.TrimSpace(s), ""
	}
	return strings.TrimSpace(s[:idx]), strings.TrimSpace(s[idx+7:])
}

// splitAsModel separates "<upstream> as <model>" (case-insensitive " as ").
func splitAsModel(s string) (upstream, model string) {
	lower := strings.ToLower(s)
	idx := strings.Index(lower, " as ")
	if idx < 0 {
		return strings.TrimSpace(s), ""
	}
	return strings.TrimSpace(s[:idx]), strings.TrimSpace(s[idx+4:])
}

// normalizePatternList flattens comma-separated entries, trims, and lowercases.
// Returns nil if any entry is "*" (signaling catch-all).
func normalizePatternList(specs []string) []string {
	var out []string
	for _, spec := range specs {
		for _, p := range strings.Split(spec, ",") {
			p = strings.TrimSpace(strings.ToLower(p))
			if p == "" {
				continue
			}
			out = append(out, p)
		}
	}
	return out
}

func hasCatchAll(patterns []string) bool {
	for _, p := range patterns {
		if p == "*" {
			return true
		}
	}
	return false
}

func matchesAny(rulePatterns, stripPatterns []string) bool {
	for _, sp := range stripPatterns {
		for _, rp := range rulePatterns {
			if rp == sp {
				return true
			}
		}
	}
	return false
}

func extractModel(body []byte) string {
	if len(body) == 0 {
		return ""
	}
	var probe struct {
		Model string `json:"model"`
	}
	_ = json.Unmarshal(body, &probe)
	return probe.Model
}

type captureMode string

const (
	captureRaw      captureMode = "raw"
	captureRedacted captureMode = "redacted"
)

type captureRecord struct {
	ID                uint64 `json:"id"`
	Ts                string `json:"ts"`
	Method            string `json:"method"`
	Path              string `json:"path"`
	Query             string `json:"query"`
	UpstreamURL       string `json:"upstream_url"`
	RoutePattern      string `json:"route_pattern"`
	ModelIn           string `json:"model_in"`
	ModelOut          string `json:"model_out,omitempty"`
	Status            int    `json:"status"`
	UpstreamLatencyMs int64  `json:"upstream_latency_ms"`
	TotalMs           int64  `json:"total_ms"`
	Error             string `json:"error,omitempty"`
	// User is set when --user-prefix is enabled and the request path was
	// /<user>/v1/...; the leading segment is stripped before forwarding
	// upstream. Empty otherwise.
	User     string      `json:"user,omitempty"`
	Request  captureBody `json:"request"`
	Response captureBody `json:"response"`
}

type captureBody struct {
	Headers http.Header     `json:"headers"`
	Body    json.RawMessage `json:"body"`
}

type captureSink struct {
	mode    captureMode
	dir     string
	inst    string
	ch      chan *captureRecord
	done    chan struct{}
	dropped atomic.Uint64
	// closeMu orders offers against close: a request that outlives the drain
	// deadline still records, and must not send on a closed channel.
	closeMu sync.RWMutex
	closed  bool
	mu      sync.Mutex
	// files holds the open file per API directory, all for fileDay. Without
	// splitAPI there is one, under the empty name.
	splitAPI bool
	files    map[string]*os.File
	fileDay  string
}

func resolveCaptureDir(override, mode string) string {
	if override != "" {
		if strings.HasPrefix(override, "~/") {
			home, _ := os.UserHomeDir()
			return filepath.Join(home, override[2:])
		}
		return override
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".kvlab", "router", "capture", mode)
}

// newCaptureSink proves it can create files before returning, so a directory the
// process cannot write to is a startup failure rather than a log line per lost
// record.
func newCaptureSink(mode captureMode, dir, instance string, splitAPI bool, buf int) (*captureSink, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	if buf <= 0 {
		buf = 512
	}
	if strings.ContainsAny(instance, `/\`) {
		return nil, fmt.Errorf("capture instance %q must not contain a path separator", instance)
	}
	s := &captureSink{mode: mode, dir: dir, inst: instance, splitAPI: splitAPI, files: map[string]*os.File{},
		ch: make(chan *captureRecord, buf), done: make(chan struct{})}
	probe, err := os.CreateTemp(dir, ".writable-*")
	if err != nil {
		return nil, fmt.Errorf("capture directory is not writable: %w", err)
	}
	probe.Close()
	if err := os.Remove(probe.Name()); err != nil {
		return nil, err
	}
	go s.run()
	return s, nil
}

// close writes what is still queued and closes the file. Records offered
// afterwards are dropped.
func (s *captureSink) close() {
	s.closeMu.Lock()
	if s.closed {
		s.closeMu.Unlock()
		return
	}
	s.closed = true
	close(s.ch)
	s.closeMu.Unlock()
	<-s.done
	s.mu.Lock()
	defer s.mu.Unlock()
	s.closeFiles()
}

func (s *captureSink) closeFiles() {
	for _, f := range s.files {
		if err := f.Close(); err != nil {
			log.Printf("capture close: %v", err)
		}
	}
	clear(s.files)
}

func (s *captureSink) offer(rec *captureRecord) {
	s.closeMu.RLock()
	defer s.closeMu.RUnlock()
	if !s.closed {
		select {
		case s.ch <- rec:
			return
		default:
		}
	}
	log.Printf("capture: record dropped (%d so far)", s.dropped.Add(1))
}

func (s *captureSink) run() {
	defer close(s.done)
	for rec := range s.ch {
		if err := s.write(rec); err != nil {
			log.Printf("capture write: %v", err)
		}
	}
}

func (s *captureSink) write(rec *captureRecord) error {
	day := time.Now().UTC().Format("2006-01-02")
	s.mu.Lock()
	defer s.mu.Unlock()
	api := ""
	if s.splitAPI {
		api = captureAPI(rec.Path, rec.User)
	}
	f, err := s.fileFor(day, api)
	if err != nil {
		return err
	}
	data, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	data = append(data, '\n')
	_, err = f.Write(data)
	return err
}

// fileFor returns the open file for day and api, starting new ones when the day
// turns.
func (s *captureSink) fileFor(day, api string) (*os.File, error) {
	if s.fileDay != day {
		s.closeFiles()
		s.fileDay = day
	}
	if f, ok := s.files[api]; ok {
		return f, nil
	}
	dir := filepath.Join(s.dir, api)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	name := "router-" + day
	if s.inst != "" {
		name += "-" + s.inst
	}
	f, err := os.OpenFile(filepath.Join(dir, name+".jsonl"), os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return nil, err
	}
	s.files[api] = f
	return f, nil
}

// sensitiveHeaders are redacted before any capture or log write. Headers are
// still forwarded to the upstream unchanged (unless --strip-auth-when matches)
// — this list only gates what lands in capture JSONL and kubectl logs.
var sensitiveHeaders = []string{
	"authorization",       // Anthropic, OpenAI, Groq, Cohere — "Bearer …"
	"proxy-authorization", // any proxy in front
	"x-api-key",           // Anthropic
	"anthropic-beta",      // Anthropic feature-gating (not a secret, but routinely bundled with keys)
	"x-goog-api-key",      // Gemini
	"openai-organization", // OpenAI
	"openai-project",      // OpenAI
	"cookie",              // session tokens
	"set-cookie",          // server-issued session tokens
}

// sensitiveQueryParams are query-string keys whose values are redacted in
// captures and logs. Gemini's REST API accepts `?key=<api_key>`; generic
// `access_token`/`token` are covered for completeness.
var sensitiveQueryParams = []string{"key", "api_key", "apikey", "access_token", "token"}

func redactHeaders(h http.Header) http.Header {
	if h == nil {
		return nil
	}
	out := make(http.Header, len(h))
	for k, v := range h {
		out[k] = v
	}
	for _, k := range sensitiveHeaders {
		if out.Get(k) != "" {
			out.Set(k, "REDACTED")
		}
	}
	return out
}

// redactQuery returns the raw query with sensitive parameter values replaced
// by "REDACTED". Order and unknown params are preserved.
func redactQuery(raw string) string {
	if raw == "" {
		return raw
	}
	values, err := url.ParseQuery(raw)
	if err != nil {
		// On parse failure, err on the side of safety.
		return "REDACTED"
	}
	redacted := false
	for _, k := range sensitiveQueryParams {
		if _, ok := values[k]; ok {
			values.Set(k, "REDACTED")
			redacted = true
		}
	}
	if !redacted {
		return raw
	}
	return values.Encode()
}

func buildCaptureRecord(mode captureMode, reqID uint64, started time.Time, r *http.Request, inboundHeaders http.Header, reqBody []byte, upstreamURL string, routePattern string, rewroteTo string, status int, respHeader http.Header, respBody []byte, upstreamLatency, total time.Duration, callErr error, user string) *captureRecord {
	rec := &captureRecord{
		ID:                reqID,
		Ts:                started.UTC().Format(time.RFC3339Nano),
		Method:            r.Method,
		Path:              r.URL.Path,
		Query:             redactQuery(r.URL.RawQuery),
		UpstreamURL:       upstreamURL,
		RoutePattern:      "*",
		ModelIn:           extractModel(reqBody),
		ModelOut:          rewroteTo,
		Status:            status,
		UpstreamLatencyMs: upstreamLatency.Milliseconds(),
		TotalMs:           total.Milliseconds(),
		User:              user,
	}
	rec.RoutePattern = routePattern
	if callErr != nil {
		rec.Error = callErr.Error()
	}
	// Auth headers are always redacted, even in raw mode — live OAuth tokens
	// must not land on disk. Body redaction is gated on mode.
	// In raw mode, store body as a JSON-quoted string inside json.RawMessage.
	var reqBodyJSON, respBodyJSON json.RawMessage
	if len(reqBody) > 0 {
		reqBodyJSON, _ = json.Marshal(string(reqBody))
	} else {
		reqBodyJSON = json.RawMessage("\"\"")
	}
	if len(respBody) > 0 {
		respBodyJSON, _ = json.Marshal(string(respBody))
	} else {
		respBodyJSON = json.RawMessage("\"\"")
	}
	rec.Request = captureBody{Headers: redactHeaders(inboundHeaders), Body: reqBodyJSON}
	rec.Response = captureBody{Headers: redactHeaders(respHeader), Body: respBodyJSON}
	if mode == captureRedacted {
		applyBodyRedaction(rec)
	}
	return rec
}

// decompressBody undoes the common HTTP Content-Encodings so the capture
// file holds plaintext bodies (Go's json.Marshal would otherwise convert
// invalid UTF-8 bytes to U+FFFD, making compressed SSE streams unrecoverable
// from the capture). Only runs on the capture path — the proxied response
// bytes forwarded to the client are untouched.
func decompressBody(body []byte, encoding string) ([]byte, error) {
	switch strings.ToLower(strings.TrimSpace(encoding)) {
	case "", "identity":
		return body, nil
	case "gzip":
		zr, err := gzip.NewReader(bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		defer zr.Close()
		return io.ReadAll(zr)
	case "deflate":
		zr := flate.NewReader(bytes.NewReader(body))
		defer zr.Close()
		return io.ReadAll(zr)
	case "br":
		return io.ReadAll(brotli.NewReader(bytes.NewReader(body)))
	case "zstd":
		zr, err := zstd.NewReader(bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		defer zr.Close()
		return io.ReadAll(zr)
	default:
		return nil, fmt.Errorf("unsupported Content-Encoding %q", encoding)
	}
}

// applyBodyRedaction replaces body content with structured redacted schemas.
// Shared between the live `--capture redacted` path and the offline
// `router-redact-raw` conversion so the two produce byte-identical output
// for the same inputs.
func applyBodyRedaction(rec *captureRecord) {
	rec.Request.Headers = redactHeaders(rec.Request.Headers)
	rec.Response.Headers = redactHeaders(rec.Response.Headers)

	// Idempotency check: if already redacted with schema, skip
	if len(rec.Request.Body) > 0 {
		var probe map[string]interface{}
		if err := json.Unmarshal(rec.Request.Body, &probe); err == nil {
			if schema, ok := probe["_schema"].(string); ok && (schema == "req-v1" || schema == "resp-v1") {
				// Already redacted, skip
				return
			}
		}
	}

	reqBodyBytes := rawBodyBytes(rec.Request.Body)
	respBodyBytes := rawBodyBytes(rec.Response.Body)
	// Build together so per-block token counts can be allocated from the
	// response's server-reported usage — the offline and live paths share
	// this helper, producing byte-identical output for the same inputs.
	rec.Request.Body, rec.Response.Body = BuildRedactedPair(reqBodyBytes, respBodyBytes)
}

// rawBodyBytes unwraps a raw-mode Body (stored as a JSON-quoted string
// inside json.RawMessage) back to its original []byte. Falls back to
// returning the RawMessage unchanged for inputs that aren't a JSON string.
func rawBodyBytes(body json.RawMessage) []byte {
	if len(body) == 0 {
		return nil
	}
	var s string
	if err := json.Unmarshal(body, &s); err == nil {
		return []byte(s)
	}
	return body
}

// metricsInterval resolves the engine-neutral interval alias over the
// vLLM-named flag.
func (c *RouterServeCommand) metricsInterval() time.Duration {
	if c.BackendMetricsEvery > 0 {
		return c.BackendMetricsEvery
	}
	return c.VLLMMetricsEvery
}

// anthropicOptions is nil unless --anthropic-api is set.
func (c *RouterServeCommand) anthropicOptions() *serve.AnthropicOptions {
	if !c.AnthropicAPI {
		return nil
	}
	var kw []string
	for _, k := range c.AnthropicThinkKw {
		if k = strings.TrimSpace(k); k != "" {
			kw = append(kw, k)
		}
	}
	return &serve.AnthropicOptions{
		ModelMap:       c.AnthropicModelMap,
		ThinkingKwargs: kw,
		Thinking:       c.AnthropicThinking,
		MaxTokensCap:   c.AnthropicMaxTok,
		DebugDir:       c.AnthropicDebugDir,
	}
}
