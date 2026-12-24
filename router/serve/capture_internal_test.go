package serve

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

type recordingHook struct{ got Captured }

func (h *recordingHook) Record(c Captured) { h.got = c }

// Usage arrives at the end of a stream, so a long answer has to be retained to
// its last byte, and one past the limit has to say it was cut.
func TestCaptureRetainsLongResponses(t *testing.T) {
	for _, tc := range []struct {
		name      string
		size      int
		truncated bool
	}{{"several MiB", 5 << 20, false}, {"exactly the limit", captureBodyLimit, false},
		{"past the limit", captureBodyLimit + 1, true}} {
		t.Run(tc.name, func(t *testing.T) {
			hook := &recordingHook{}
			h := captureMiddleware(hook, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(http.StatusOK)
				time.Sleep(20 * time.Millisecond)
				_, _ = w.Write(bytes.Repeat([]byte("x"), tc.size))
			}))
			client := httptest.NewRecorder()
			h.ServeHTTP(client, httptest.NewRequest(http.MethodPost, "/v1/messages", nil))

			if client.Body.Len() != tc.size {
				t.Errorf("client received %d bytes, want all %d", client.Body.Len(), tc.size)
			}
			if hook.got.RespTruncated != tc.truncated || len(hook.got.RespBody) != min(tc.size, captureBodyLimit) {
				t.Errorf("captured %d bytes, truncated=%v", len(hook.got.RespBody), hook.got.RespTruncated)
			}
			if hook.got.Total-hook.got.UpstreamLatency < 15*time.Millisecond {
				t.Errorf("latency %v total %v: latency must stop at the first byte",
					hook.got.UpstreamLatency, hook.got.Total)
			}
		})
	}
}
