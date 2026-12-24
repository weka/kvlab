package serve

import (
	"bytes"
	"io"
	"net/http"
	"sync/atomic"
	"time"

	"github.com/weka/kvlab/router/internal/obs"
)

// Captured is one proxied request/response pair, as the capture sink sees it.
type Captured struct {
	ID             uint64
	Started        time.Time
	Request        *http.Request
	InboundHeaders http.Header
	ReqBody        []byte
	RespHeaders    http.Header
	RespBody       []byte
	Status         int
	// Pool, Backend and ModelOut are the routing outcome. A record that cannot
	// say where a request went is not much of a record.
	Pool     string
	Backend  string
	ModelOut string
	// User is the caller a per-user path prefix named, empty when the router
	// does not run with prefixes.
	User string
	// RespTruncated reports that the response outgrew captureBodyLimit, so
	// RespBody is a prefix and whatever ended the stream is missing from it.
	RespTruncated bool
	// UpstreamLatency is the time to the response's first byte or status line;
	// Total is the time to its last.
	UpstreamLatency time.Duration
	Total           time.Duration
}

// CaptureHook receives each proxied exchange. It is an interface so this
// package needs to know nothing about capture formats, redaction or sinks —
// those live in cli/, which owns the schema the replay tooling reads.
type CaptureHook interface {
	Record(Captured)
}

// captureMiddleware records each exchange, wrapping the routing gateway rather
// than living inside it.
//
// Capture used to be interleaved through the old proxy handler's own request
// lifecycle, which is why the two routers could not merge without it: the
// gateway streams responses and knows nothing about capture, and the capture
// code knew everything about a proxy that no longer exists. As middleware it
// needs a few things from inside — which pool served the request, which
// upstream, and which user the path named — and those arrive through
// obs.RouteInfo, the same fill-in-from-the-handler indirection the access log
// already uses.
//
// Response bodies are teed, not buffered whole and replayed: a streaming
// generation runs for minutes and can reach tens of megabytes, and holding one
// to rewrite it afterwards would add that to live memory for every concurrent
// stream.
func captureMiddleware(hook CaptureHook, next http.Handler) http.Handler {
	if hook == nil {
		return next
	}
	var seq atomic.Uint64
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		//clockexempt: measures the exchange for the capture record, not a decision
		started := time.Now()
		id := seq.Add(1)
		// Snapshotted before anything downstream can strip credentials: a
		// record should say what the client actually sent.
		inbound := r.Header.Clone()

		var reqBody []byte
		if r.Body != nil && r.Method != http.MethodGet {
			// Already bounded by the gateway's MaxBytesReader.
			if b, err := io.ReadAll(r.Body); err == nil {
				reqBody = b
				r.Body = io.NopCloser(bytes.NewReader(b))
			}
		}

		// Installed HERE, outside the gateway, so the holder capture reads is the
		// same one the handlers within write to. The gateway's own access log
		// reuses it rather than replacing it.
		rctx, ri := obs.WithRouteHolder(r.Context())
		r = r.WithContext(rctx)

		cw := &captureWriter{ResponseWriter: w}
		next.ServeHTTP(cw, r)

		//clockexempt: measures the exchange for the capture record, not a decision
		total := time.Since(started)
		upstreamLatency := total
		if !cw.firstWrite.IsZero() {
			upstreamLatency = cw.firstWrite.Sub(started)
		}
		hook.Record(Captured{
			ID: id, Started: started, Request: r, InboundHeaders: inbound,
			ReqBody: reqBody, RespHeaders: cw.Header(), RespBody: cw.body.Bytes(),
			Status: cw.statusOr(http.StatusOK), Pool: ri.Pool, Backend: ri.Backend,
			ModelOut: ri.ModelOut, User: ri.User, RespTruncated: cw.truncated,
			UpstreamLatency: upstreamLatency, Total: total,
		})
	})
}

// captureWriter records the status, tees a bounded prefix of the body, and
// notes when the response began.
//
// Every capture mode needs the body: a redacted record stores none of it, but
// its usage, stop reason and output-block sizes are derived from it.
//
// It forwards Flush because the responses it wraps are usually SSE streams:
// without that the chunks pile up and a client sees a whole generation arrive
// at once, which is the difference between a working router and one that
// appears to hang.
type captureWriter struct {
	http.ResponseWriter
	status     int
	body       bytes.Buffer
	truncated  bool
	firstWrite time.Time
}

func (c *captureWriter) markFirstWrite() {
	if c.firstWrite.IsZero() {
		//clockexempt: measures the exchange for the capture record, not a decision
		c.firstWrite = time.Now()
	}
}

func (c *captureWriter) WriteHeader(status int) {
	c.status = status
	c.markFirstWrite()
	c.ResponseWriter.WriteHeader(status)
}

func (c *captureWriter) Write(b []byte) (int, error) {
	if c.status == 0 {
		c.status = http.StatusOK
	}
	c.markFirstWrite()
	keep := min(len(b), captureBodyLimit-c.body.Len())
	c.body.Write(b[:keep])
	if keep < len(b) {
		c.truncated = true
	}
	return c.ResponseWriter.Write(b)
}

func (c *captureWriter) Flush() {
	if f, ok := c.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (c *captureWriter) statusOr(def int) int {
	if c.status == 0 {
		return def
	}
	return c.status
}

// captureBodyLimit bounds the retained response body per record. It is a memory
// bound per in-flight request, set well above a real generation: usage and the
// stop reason arrive in a stream's LAST events, so a limit a long answer can
// reach loses exactly the fields a record is kept for.
const captureBodyLimit = 16 << 20
