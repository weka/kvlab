package benchmark

import (
	"time"

	"github.com/weka/kvlab/llm"
	"github.com/weka/kvlab/tools"
)

// RequestMetrics captures metrics for a single LLM request
type RequestMetrics struct {
	// repro is the exchange a dead-series capture may keep (repro.go); nil
	// unless the capture is on and the response was garbage, missed or leaked.
	repro *reproExchange
	// Skipped: request filtered out pre-send (--limit-context); counted as
	// neither completed nor error by the auto aggregator.
	Skipped    bool
	RequestNum int    // Request number (1-based) within a series
	SeriesNum  int    // Series number (1-based) within a cycle
	CycleNum   int    // Cycle number (1-based)
	SeriesGUID string // GUID for the series this request belongs to
	// XRequestID is the X-Request-Id header this request was sent with. vLLM
	// adopts it as its request id, so server log lines can be matched to a
	// record (e.g. a cross-contamination hit) without guessing by timestamp.
	XRequestID string
	// TimeToFirstToken is what the CALLER waited: every 429 backed off plus the
	// attempt that finally answered. There is no per-attempt variant, on
	// purpose.
	//
	// Retries are a client transport detail and must not become a dimension a
	// reader has to reason about. A caller who waited twelve seconds waited
	// twelve seconds, and "the last attempt was fast" is not a fact any consumer
	// of a benchmark needs — including the cache-hit heuristic, which will
	// therefore call more requests misses on a saturated fleet. That is Anton's
	// call and it is the right one: a fleet that made the client queue did not
	// serve that request from cache in any sense the caller experienced.
	TimeToFirstToken  time.Duration
	TotalResponseTime time.Duration // Total time for request
	UsageData         tools.ExecutionUsageData
	// UsageObserved is true when the response actually carried a usage
	// object (set by consumeOpenAISSE/consumeOpenAIPlain when present).
	// kvlab tolerates a response that omits usage entirely — UsageData then
	// stays all-zero rather than erroring — which is exactly what silently
	// renders a flat/zero "Totals (ingest)" chart for an SGLang run missing
	// stream_options.include_usage support or a required server flag. This
	// field lets the run summary tell "no ingest happened" apart from
	// "ingest was never reported" (see the openai_sglang no-usage warning in
	// auto.go).
	UsageObserved bool
	// CachedDetails is SGLang's per-tier cached-token split for this request
	// (sglext.cached_tokens_details); nil when the server reported none.
	CachedDetails *llm.CachedTokensDetails
	// KV is vLLM's per-request token sources, recompute counters and engine
	// timings (--enable-request-kv-details); nil when the server reported none.
	KV *llm.KVDetails
	// live identifies this request in the live view's in-flight table; the
	// zero value means no live view is attached.
	live liveToken
	// progress reports a running request\'s first token and stream deltas to the
	// live view; nil when no live view is attached.
	progress *liveProgress
	// watch enforces --ttft-timeout and --stream-idle-timeout on a streamed
	// request; the consumers report its tokens and chunks. nil when unset.
	watch *streamWatch
	// Slot is the concurrency slot that issued the request (see slotInfo).
	Slot slotInfo
	// ReadyAt is when the request became eligible to send (its turn was due /
	// its predecessor had finished); SentAt is when it was actually issued after
	// the concurrency gate opened. Their difference is client-side wait.
	ReadyAt, SentAt time.Time
	// ThinkPause is the deliberate pause before the request became eligible.
	ThinkPause time.Duration
	Error      error
	Response   string // The actual response content
	// ContentOnly is the assistant's content stream WITHOUT the reasoning
	// trace. Response merges reasoning in, so a UUID recalled inside a
	// reasoning trace still counts as PRESENT; that merge is wrong for any
	// check that cares about ORDER, because a model that emits reasoning
	// streams it BEFORE its content and it lands at the front of Response.
	//
	// Score presence against Response, ordering against ContentOnly and
	// ReasoningOnly. Both are empty when a consumer does not split the
	// channels — callers fall back to Response.
	ContentOnly string
	// ReasoningOnly is the reasoning/thinking trace alone. Ordering is scored
	// leniently: a model that opens its reasoning with the recited list has
	// demonstrated the same recall as one that opens its content with it, and
	// which channel it chose is a serving-stack detail, not a cache result.
	ReasoningOnly    string
	IsImplicitCached bool    // True if TTFT is 50%+ faster than baseline for this series
	IsEmpty          bool    // True if the response body was empty (potential server error)
	LocalCacheRatio  float64 // estimated fraction of this request's prompt that was repeated (in [0,1])
	CachedPrompt     string  // Full system prompt text (only populated on error/empty for diagnostics)
	Question         string  // The user question sent with the request (only populated on error/empty)
	RawResponseTail  string  // raw SSE tail (last bytes); only populated on error/empty for diagnostics
	// Retries429 / RetryWait record the client-side backoff a request spent
	// waiting out 429s before it was served (or gave up). TimeToFirstToken
	// measures the attempt that actually ran, so it stays a server-latency
	// number; TotalResponseTime INCLUDES RetryWait, because that is how long
	// the caller really waited.
	Retries429 int
	// Volume conformity operands (replay only; see volume.go). OutputTarget
	// is the max_tokens this request carried on the wire — the captured
	// output budget. CapturedInputTokens / CapturedInputBytes are the
	// capture's prompt tokens and request bytes; WireInputBytes is the body
	// as posted.
	OutputTarget        int
	CapturedInputTokens int
	CapturedInputBytes  int
	WireInputBytes      int
	RetryWait           time.Duration

	// UUID validation (router-replay --verify only). All nil/zero
	// when the feature is off (default) or on the synthetic path, which never
	// populates these.
	ConvIdx       int      // session index within cfg.replayUUIDSets (== seriesNum-1)
	ExpectedUUIDs []string // this session's own N-UUID list, in order
	UUIDFound     []bool   // parallel to ExpectedUUIDs: whether each was found in Response or thinking
	// LeakChecked records that this request's response WAS scanned for
	// contamination, which is a different population from the recite-scored
	// requests below: a zero contamination count is only meaningful against
	// the number of responses actually looked at.
	LeakChecked bool
	// ReciteBudgetShort marks a request whose captured output budget could not
	// carry even one id, so presence was never asked and must not be scored.
	// Counted and reported separately: an unanswerable question recorded as a
	// miss would read as a coherency failure.
	ReciteBudgetShort bool
	// Miss attribution and ask-quality signals — see classifyRecite. A raw
	// PRESENCE_MISS count sums unrelated causes; these separate them so a
	// prompt defect can never be read as a cache result.
	MissSubstituted int
	MissAbsent      int
	// UUIDRecoveredPerChannel counts UUIDs found intact in one channel but
	// split in the merged Response (a miss under merged-only scoring).
	UUIDRecoveredPerChannel int
	// MissStrays: the non-asked own-prompt markers the response carried (the
	// evidence for MissSubstituted), with turn index and channel.
	MissStrays       []strayMarker
	ReciteEchoedTags bool
	ReciteNoIDs      bool
	// GarbageChecked records that this response WAS scanned for corruption,
	// which is what makes "no garbage" different from "never looked". It is
	// also the population the per-series garbage run is measured over: an
	// errored or empty request is no evidence either way, so it must neither
	// break a run of corrupt responses nor join one.
	GarbageChecked bool
	// ResponseGarbage: the response carried replacement characters, NULs or
	// stray control characters — decode-level corruption from the serving
	// stack, which no amount of model non-compliance can produce.
	ResponseGarbage bool
	// GarbageVerdict classifies the corruption's situation: "post_eos" (a
	// literal stop token precedes it), "tail_babble" (runs to the end of the
	// budget), "guid_babble" (the tail is invented uuid shapes), or
	// "mid_response" (none of the above — the only class the harness's own
	// ignore_eos setting cannot explain).
	GarbageVerdict string
	// EchoedReplacement: U+FFFD runes in the response not scored as garbage
	// because the prompt carried U+FFFD too (classifyGarbageFor).
	EchoedReplacement int
	LeakedUUIDs       []string // "uuid(series=N)" entries for any OTHER session's UUID found here
	ExactMatch        bool     // content OR reasoning opens with the ordered, comma-joined ExpectedUUIDs list (output conformity)
}
