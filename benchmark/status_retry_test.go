package benchmark

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

// The unavailable-fleet retry (--retry-statuses / --max-retries / --retry-delay)
// is opt-in: with no configuration a 503 is recorded as the error it is, which
// TestReplayDoesNotRetryOtherStatuses pins. These tests cover the opted-in
// behaviour, the counters it moves, and the ceiling the policy has to respect.

// statusRetryPoster is a poster whose status-retry policy is set the way the
// CLI sets it, so the tests exercise the same path a run does.
func statusRetryPoster(t *testing.T, base string, statuses []int, maxRetries int, delay time.Duration) *replayPoster {
	t.Helper()
	p := backoffTestPoster(t, base, retry429Budget)
	p.applyStatusRetry(AutoBenchmarkConfig{RetryStatuses: statuses, MaxRetries: maxRetries, RetryDelay: delay})
	return p
}

// failedNTimes serves `status` for the first n requests, then a valid
// completion. It reports how many attempts the server saw and records the
// X-Request-Id of every one, so the tests can assert the retries are the SAME
// request and not a fresh one.
func failedNTimes(status, n int) (ts *httptest.Server, attempts func() int, requestIDs func() []string) {
	var mu sync.Mutex
	seen := 0
	var ids []string
	ts = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		seen++
		ids = append(ids, r.Header.Get("X-Request-Id"))
		fail := seen <= n
		mu.Unlock()
		if fail {
			w.WriteHeader(status)
			fmt.Fprint(w, `{"error":{"type":"no_healthy_backends"}}`)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"choices":[{"message":{"content":"ok"}}],`+
			`"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11}}`)
	}))
	return ts, func() int {
			mu.Lock()
			defer mu.Unlock()
			return seen
		}, func() []string {
			mu.Lock()
			defer mu.Unlock()
			return append([]string(nil), ids...)
		}
}

func TestReplayWaitsOut503sWhenOptedIn(t *testing.T) {
	ts, attempts, ids := failedNTimes(http.StatusServiceUnavailable, 3)
	defer ts.Close()

	p := statusRetryPoster(t, ts.URL, []int{503}, 10, 5*time.Millisecond)
	st := &autoState{stream: newCompletionStream(200)}

	m := p.do(context.Background(), backoffTestReq(), 1, "s", "i", 1, st)
	if m.Error != nil {
		t.Fatalf("request failed despite the fleet recovering: %v", m.Error)
	}
	if got := attempts(); got != 4 {
		t.Errorf("server saw %d attempts, want 4 (3 x 503 + 1 served)", got)
	}
	if m.RetriesStatus != 3 {
		t.Errorf("RetriesStatus = %d, want 3", m.RetriesStatus)
	}
	if m.RetryStatusWait <= 0 {
		t.Error("RetryStatusWait not recorded, so the cost of the wait is invisible")
	}
	// Every attempt must carry the SAME request id: this is one request re-sent,
	// not three different requests.
	for i, id := range ids() {
		if id != ids()[0] {
			t.Errorf("attempt %d has X-Request-Id %q, want the first attempt's %q", i, id, ids()[0])
		}
	}
	// TTFT absorbs the wait, the same way it absorbs the 429 backoff: a caller
	// who waited out three 503s did not get a fast first token.
	if m.TimeToFirstToken <= m.RetryStatusWait {
		t.Errorf("TimeToFirstToken %v excludes the %v spent waiting out 503s", m.TimeToFirstToken, m.RetryStatusWait)
	}
	if m.TotalResponseTime <= m.RetryStatusWait {
		t.Errorf("TotalResponseTime %v excludes the %v the caller spent waiting", m.TotalResponseTime, m.RetryStatusWait)
	}
}

func TestReplayGivesUpAfterMaxRetries(t *testing.T) {
	ts, attempts, _ := failedNTimes(http.StatusServiceUnavailable, 1<<30)
	defer ts.Close()

	p := statusRetryPoster(t, ts.URL, []int{503}, 3, time.Millisecond)
	st := &autoState{stream: newCompletionStream(200)}

	m := p.do(context.Background(), backoffTestReq(), 1, "s", "i", 1, st)
	if m.Error == nil {
		t.Fatal("a fleet that never recovers must surface the 503")
	}
	if got := attempts(); got != 4 {
		t.Errorf("server saw %d attempts, want 4 (the first + 3 retries)", got)
	}
	if m.RetriesStatus != 3 {
		t.Errorf("RetriesStatus = %d, want 3", m.RetriesStatus)
	}
	// The message must stay classifiable as an http error (errorKindOf keys on
	// the "status " prefix) and must say the retries were spent.
	if errorKindOf(m.Error) != ErrorKindHTTP {
		t.Errorf("error %q no longer classifies as %s", m.Error, ErrorKindHTTP)
	}
	for _, want := range []string{"503", "3 retries", "elapsed", "sleeping"} {
		if !strings.Contains(m.Error.Error(), want) {
			t.Errorf("error %q is missing %q", m.Error, want)
		}
	}
}

// A status that is NOT in the configured set must not be retried, even when
// retries are enabled: the operator picked what to wait out.
func TestReplayRetriesOnlyTheConfiguredStatuses(t *testing.T) {
	ts, attempts, _ := failedNTimes(http.StatusBadGateway, 1<<30)
	defer ts.Close()

	p := statusRetryPoster(t, ts.URL, []int{503}, 10, time.Millisecond)
	st := &autoState{stream: newCompletionStream(200)}

	m := p.do(context.Background(), backoffTestReq(), 1, "s", "i", 1, st)
	if m.Error == nil {
		t.Fatal("a 502 with only 503 configured must fail the request")
	}
	if got := attempts(); got != 1 {
		t.Errorf("server saw %d attempts for an unconfigured 502, want 1", got)
	}
	if m.RetriesStatus != 0 {
		t.Errorf("RetriesStatus = %d for an unconfigured status, want 0", m.RetriesStatus)
	}
}

// maxRetries 0 is the default and must change nothing at all.
func TestReplayNoRetriesWhenMaxRetriesZero(t *testing.T) {
	ts, attempts, _ := failedNTimes(http.StatusServiceUnavailable, 1<<30)
	defer ts.Close()

	p := statusRetryPoster(t, ts.URL, []int{503}, 0, time.Millisecond)
	st := &autoState{stream: newCompletionStream(200)}

	m := p.do(context.Background(), backoffTestReq(), 1, "s", "i", 1, st)
	if m.Error == nil {
		t.Fatal("a 503 with --max-retries 0 must fail the request, as it always has")
	}
	if got := attempts(); got != 1 {
		t.Errorf("server saw %d attempts with max-retries 0, want 1", got)
	}
	if m.RetriesStatus != 0 {
		t.Errorf("RetriesStatus = %d, want 0", m.RetriesStatus)
	}
}

// A request cancelled while it is sleeping between attempts must stop promptly
// and be classified as a deadline, not as an http error.
func TestReplayStatusRetryStopsOnContextCancel(t *testing.T) {
	ts, _, _ := failedNTimes(http.StatusServiceUnavailable, 1<<30)
	defer ts.Close()

	p := statusRetryPoster(t, ts.URL, []int{503}, 100, time.Hour)
	st := &autoState{stream: newCompletionStream(200)}

	ctx, cancel := context.WithCancel(context.Background())
	go func() { time.Sleep(20 * time.Millisecond); cancel() }()
	start := time.Now()
	m := p.do(ctx, backoffTestReq(), 1, "s", "i", 1, st)
	if time.Since(start) > 5*time.Second {
		t.Fatalf("do() took %v to notice a cancelled context", time.Since(start))
	}
	if m.Error == nil {
		t.Fatal("a cancelled request must report an error")
	}
	// The sleep was cut short, so no retry completed: the counter stays 0 and
	// the error is the cancellation, not an http answer.
	if m.RetriesStatus != 0 {
		t.Errorf("RetriesStatus = %d after a cancelled sleep, want 0 (no retry completed)", m.RetriesStatus)
	}
}

// A fleet that was down for longer than the 429 backoff budget and is then up
// but saturated must still get its 429 waited out: the two policies do not
// share a budget, and time spent waiting out 503s must not spend the 429 one.
func TestReplayStatusRetryDoesNotSpendThe429Budget(t *testing.T) {
	var mu sync.Mutex
	seen := 0
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		seen++
		n := seen
		mu.Unlock()
		switch {
		case n <= 2:
			w.WriteHeader(http.StatusServiceUnavailable)
			fmt.Fprint(w, `{"error":{"type":"no_healthy_backends"}}`)
		case n == 3:
			w.Header().Set("Retry-After", "1")
			w.WriteHeader(http.StatusTooManyRequests)
			fmt.Fprint(w, `{"error":{"code":"split_guard_blocked"}}`)
		default:
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprint(w, `{"choices":[{"message":{"content":"ok"}}],`+
				`"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11}}`)
		}
	}))
	defer ts.Close()

	// The 429 budget is tiny — far smaller than the 503 waits — so any leak of
	// the 503 time into it would make the 429 fail immediately.
	const budget = 50 * time.Millisecond
	p := backoffTestPoster(t, ts.URL, budget)
	p.applyStatusRetry(AutoBenchmarkConfig{RetryStatuses: []int{503}, MaxRetries: 5, RetryDelay: 40 * time.Millisecond})
	st := &autoState{stream: newCompletionStream(200)}

	m := p.do(context.Background(), backoffTestReq(), 1, "s", "i", 1, st)
	if m.Error != nil {
		t.Fatalf("the 503 wait spent the 429 budget: %v", m.Error)
	}
	if m.RetriesStatus != 2 || m.Retries429 != 1 {
		t.Errorf("RetriesStatus=%d Retries429=%d, want 2 and 1", m.RetriesStatus, m.Retries429)
	}
	mu.Lock()
	defer mu.Unlock()
	if seen != 4 {
		t.Errorf("server saw %d attempts, want 4 (2 x 503, 1 x 429, 1 served)", seen)
	}
}

// The 429 and status-retry aggregates are what the summary lines print. The
// 429 pair was read but never written (the "429 backoff" line could never
// appear), so both pairs are pinned here.
func TestRecordReplayRequestAccumulatesRetryCounters(t *testing.T) {
	cfg := AutoBenchmarkConfig{Model: "dynamic/http://h:1/v1,type=openai_vllm,model=m"}
	st := newTestAutoState(4)
	var cold time.Duration
	recordReplayRequest(cfg, st, nil, RequestMetrics{
		Retries429: 2, RetryWait: 30 * time.Millisecond,
		RetriesStatus: 3, RetryStatusWait: 15 * time.Second,
	}, false, &cold)
	recordReplayRequest(cfg, st, nil, RequestMetrics{Error: fmt.Errorf("status 503: down")}, false, &cold)

	if got := st.totalRetries429.Load(); got != 2 {
		t.Errorf("totalRetries429 = %d, want 2", got)
	}
	if got := st.totalRetryWaitNs.Load(); got != int64(30*time.Millisecond) {
		t.Errorf("totalRetryWaitNs = %d, want %d", got, int64(30*time.Millisecond))
	}
	if got := st.totalRetriesStatus.Load(); got != 3 {
		t.Errorf("totalRetriesStatus = %d, want 3", got)
	}
	if got := st.totalRetryStatusWaitNs.Load(); got != int64(15*time.Second) {
		t.Errorf("totalRetryStatusWaitNs = %d, want %d", got, int64(15*time.Second))
	}
}
