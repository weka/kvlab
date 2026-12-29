package benchmark

import (
	"fmt"
	"testing"
	"time"
)

// The 429 backoff aggregates are what the "429 backoff" summary line prints.
// They were read but never written, so the line could never appear however
// many sheds a run waited out.
func TestRecordReplayRequestAccumulates429RetryCounters(t *testing.T) {
	cfg := AutoBenchmarkConfig{Model: "dynamic/http://h:1/v1,type=openai_vllm,model=m"}
	st := newTestAutoState(4)
	var cold time.Duration

	recordReplayRequest(cfg, st, nil, RequestMetrics{
		Retries429: 2, RetryWait: 30 * time.Millisecond,
	}, false, &cold)
	recordReplayRequest(cfg, st, nil, RequestMetrics{
		Error: fmt.Errorf("status 429: shed"), Retries429: 1, RetryWait: time.Second,
	}, false, &cold)

	if got := st.totalRetries429.Load(); got != 3 {
		t.Errorf("totalRetries429 = %d, want 3 (2 on a served request, 1 on one that gave up)", got)
	}
	if got, want := st.totalRetryWaitNs.Load(), int64(30*time.Millisecond+time.Second); got != want {
		t.Errorf("totalRetryWaitNs = %d, want %d", got, want)
	}
}
