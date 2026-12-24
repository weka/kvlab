package cli

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/andybalholm/brotli"
	"github.com/klauspost/compress/zstd"
	"github.com/weka/kvlab/router/serve"
)

const captureSSE = `event: message_start
data: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":11,"cache_creation_input_tokens":22,"cache_read_input_tokens":33,"output_tokens":1}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"PRIVATE"}}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}

`

func encodeBody(t *testing.T, enc, s string) []byte {
	t.Helper()
	var buf bytes.Buffer
	var w io.WriteCloser
	switch enc {
	case "":
		return []byte(s)
	case "gzip":
		w = gzip.NewWriter(&buf)
	case "br":
		w = brotli.NewWriter(&buf)
	case "zstd":
		zw, err := zstd.NewWriter(&buf)
		if err != nil {
			t.Fatal(err)
		}
		w = zw
	}
	if _, err := io.WriteString(w, s); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// A redacted record derives usage and the stop reason from the response, so it
// has to survive whichever encoding the client negotiated with the provider,
// and none of the content may reach the file.
func TestRedactedCaptureKeepsUsageForEveryEncoding(t *testing.T) {
	for _, enc := range []string{"", "gzip", "br", "zstd"} {
		t.Run("enc="+enc, func(t *testing.T) {
			dir := t.TempDir()
			sink, err := newCaptureSink(captureRedacted, dir, "pod-a", false, 8)
			if err != nil {
				t.Fatal(err)
			}
			h := http.Header{"Content-Type": {"text/event-stream"}}
			if enc != "" {
				h.Set("Content-Encoding", enc)
			}
			(&captureAdapter{sink: sink}).Record(serve.Captured{
				ID: 1, Started: time.Now(), User: "alice", Status: 200,
				Request:        httptest.NewRequest(http.MethodPost, "/alice/v1/messages", nil),
				InboundHeaders: http.Header{"X-Api-Key": {"PRIVATE"}},
				ReqBody:        []byte(`{"model":"m","messages":[{"role":"user","content":"PRIVATE"}]}`),
				RespHeaders:    h, RespBody: encodeBody(t, enc, captureSSE),
				UpstreamLatency: time.Second, Total: 3 * time.Second,
			})
			sink.close()

			files, _ := filepath.Glob(filepath.Join(dir, "router-*-pod-a.jsonl"))
			if len(files) != 1 {
				t.Fatalf("want one file named for the instance, got %v", files)
			}
			data, err := os.ReadFile(files[0])
			if err != nil {
				t.Fatal(err)
			}
			if strings.Contains(string(data), "PRIVATE") {
				t.Fatal("content or a credential reached a redacted capture")
			}
			var rec struct {
				User              string
				UpstreamLatencyMs int64 `json:"upstream_latency_ms"`
				TotalMs           int64 `json:"total_ms"`
				Response          struct{ Body redactedResponse }
			}
			if err := json.Unmarshal(data, &rec); err != nil {
				t.Fatal(err)
			}
			u := rec.Response.Body.Usage
			if u == nil || u.InputTokens != 11 || u.CacheReadInputTokens != 33 || u.OutputTokens != 7 {
				t.Errorf("usage = %+v, want what the server reported", u)
			}
			if rec.Response.Body.StopReason != "end_turn" || rec.User != "alice" {
				t.Errorf("stop reason %q, user %q", rec.Response.Body.StopReason, rec.User)
			}
			if rec.UpstreamLatencyMs != 1000 || rec.TotalMs != 3000 {
				t.Errorf("latency %d total %d, want 1000 and 3000", rec.UpstreamLatencyMs, rec.TotalMs)
			}
		})
	}
}

func TestCaptureSinkRefusesAnUnwritableDirectory(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root ignores directory permissions")
	}
	dir := t.TempDir()
	if err := os.Chmod(dir, 0o555); err != nil {
		t.Fatal(err)
	}
	if _, err := newCaptureSink(captureRedacted, dir, "", false, 8); err == nil {
		t.Fatal("a sink that cannot write must fail at startup")
	}
}

func TestCaptureSinkFlushesOnCloseAndDropsAfter(t *testing.T) {
	dir := t.TempDir()
	sink, err := newCaptureSink(captureRaw, dir, "", false, 64)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 50 {
		sink.offer(&captureRecord{ID: uint64(i + 1)})
	}
	sink.close()
	sink.offer(&captureRecord{ID: 99})
	files, _ := filepath.Glob(filepath.Join(dir, "*.jsonl"))
	data, err := os.ReadFile(files[0])
	if err != nil {
		t.Fatal(err)
	}
	if n := bytes.Count(data, []byte("\n")); n != 50 {
		t.Errorf("wrote %d records, want all 50 queued before close", n)
	}
	if sink.dropped.Load() != 1 {
		t.Errorf("dropped = %d, want the one offered after close", sink.dropped.Load())
	}
}

func countLines(t *testing.T, path string) int {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return bytes.Count(data, []byte("\n"))
}
