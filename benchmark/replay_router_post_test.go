package benchmark

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/weka/kvlab/llm"
)

// newTestAutoState mirrors the fields runAutoBenchmark builds that the replay
// dispatch path dereferences — see the autoState literal in auto.go. gateLimit
// sizes the concurrency gate, which has to be at least the number of requests a
// test wants in flight at once.
func newTestAutoState(gateLimit int) *autoState {
	return &autoState{
		stream:         newCompletionStream(200),
		gate:           newConcurrencyGate(gateLimit, false),
		datasetTracker: newActiveDatasetTracker(),
		ttft:           newTTFTWindow(30 * time.Second),
		skipClk:        newSkipClock(false),
		lag:            &pacingLag{},
		estimator:      newCacheEstimator(0),
	}
}

// TestReplayEndpointResolution covers the attempt-then-fallback contract:
// bare-root bases fall back to /v1 on 404 and latch that form; /v1 bases
// work on the first attempt with no doubled probe; non-404 errors never
// trigger the fallback; concurrent first requests race the latch benignly
// (duplicate probes allowed, single winner).
func TestReplayEndpointResolution(t *testing.T) {
	newVLLMStyleServer := func() (*httptest.Server, func() []string) {
		var mu sync.Mutex
		var paths []string
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			paths = append(paths, r.URL.Path)
			mu.Unlock()
			if r.URL.Path != "/v1/chat/completions" {
				w.WriteHeader(404)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprint(w, `{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11}}`)
		}))
		return ts, func() []string {
			mu.Lock()
			defer mu.Unlock()
			return append([]string{}, paths...)
		}
	}
	minimalReq := RouterReplayRequest{
		RequestID:    1,
		Stream:       false,
		OutputTokens: 10,
		Messages: []RouterReplayMessage{
			{Role: "user", Hash: "h1", Bytes: 40, BlockTypes: []string{"text"}},
		},
	}
	keys := llm.APIKeys{OpenAI: "sk-test"}
	newState := func() *autoState { return &autoState{stream: newCompletionStream(200)} }
	mustPoster := func(t *testing.T, spec string) *replayPoster {
		t.Helper()
		p, err := newReplayPoster(spec, keys, "", "", false, 0, 0, 0, nil, nil)
		if err != nil {
			t.Fatalf("newReplayPoster: %v", err)
		}
		return p
	}

	t.Run("bare root falls back to /v1 and latches", func(t *testing.T) {
		ts, seen := newVLLMStyleServer()
		defer ts.Close()
		p := mustPoster(t, fmt.Sprintf("dynamic/%s,type=openai_vllm,model=m", ts.URL))
		if m := p.do(context.Background(), minimalReq, 1, "s", "i", 1, newState()); m.Error != nil {
			t.Fatalf("first request: %v", m.Error)
		}
		got := seen()
		if len(got) != 2 || got[0] != "/chat/completions" || got[1] != "/v1/chat/completions" {
			t.Fatalf("probe sequence = %v, want [/chat/completions /v1/chat/completions]", got)
		}
		if p.epResolved != ts.URL+"/v1/chat/completions" || !p.epFellBack {
			t.Errorf("latch = %q fellBack=%v, want fallback latched", p.epResolved, p.epFellBack)
		}
		// Latched: the second request goes straight to /v1, one wire call.
		if m := p.do(context.Background(), minimalReq, 2, "s", "i", 1, newState()); m.Error != nil {
			t.Fatalf("second request: %v", m.Error)
		}
		if got = seen(); len(got) != 3 || got[2] != "/v1/chat/completions" {
			t.Fatalf("post-latch paths = %v, want exactly one /v1 request appended", got)
		}
	})

	t.Run("/v1 base works first try, no doubled probe", func(t *testing.T) {
		ts, seen := newVLLMStyleServer()
		defer ts.Close()
		p := mustPoster(t, fmt.Sprintf("dynamic/%s/v1,type=openai_vllm,model=m", ts.URL))
		if m := p.do(context.Background(), minimalReq, 1, "s", "i", 1, newState()); m.Error != nil {
			t.Fatalf("request: %v", m.Error)
		}
		got := seen()
		if len(got) != 1 || got[0] != "/v1/chat/completions" {
			t.Fatalf("paths = %v, want exactly [/v1/chat/completions] (no /v1/v1 probe)", got)
		}
		if p.epResolved != ts.URL+"/v1/chat/completions" || p.epFellBack {
			t.Errorf("latch = %q fellBack=%v, want primary latched without fallback", p.epResolved, p.epFellBack)
		}
	})

	t.Run("non-404 does not trigger fallback", func(t *testing.T) {
		var mu sync.Mutex
		hits := 0
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			hits++
			mu.Unlock()
			w.WriteHeader(500)
		}))
		defer ts.Close()
		p := mustPoster(t, fmt.Sprintf("dynamic/%s,type=openai_vllm,model=m", ts.URL))
		m := p.do(context.Background(), minimalReq, 1, "s", "i", 1, newState())
		if m.Error == nil || !strings.Contains(m.Error.Error(), "status 500") {
			t.Fatalf("expected status-500 error, got %v", m.Error)
		}
		mu.Lock()
		n := hits
		mu.Unlock()
		if n != 1 {
			t.Errorf("server saw %d requests, want 1 (500 must not trigger the /v1 fallback)", n)
		}
		// The 500 DOES latch, and that is the point of the rule: a 404 means the
		// path is wrong, anything else means the path is right and something
		// else went wrong. This assertion used to require the opposite — no
		// latch on any failure — and was left behind when the latch rule
		// changed, so the suite has been red since. What this subtest is
		// actually for is the `hits != 1` check above: a 500 must not send the
		// client probing the /v1 form.
		if got := p.endpointAttempts(); len(got) != 1 {
			t.Errorf("endpoint attempts = %v, want the primary latched: a non-404 answer means "+
				"the path was right, so the form is resolved and must not be probed again", got)
		}
	})

	t.Run("concurrent first requests latch benignly", func(t *testing.T) {
		ts, seen := newVLLMStyleServer()
		defer ts.Close()
		p := mustPoster(t, fmt.Sprintf("dynamic/%s,type=openai_vllm,model=m", ts.URL))
		const n = 8
		errs := make([]error, n)
		var wg sync.WaitGroup
		for i := 0; i < n; i++ {
			wg.Add(1)
			go func(i int) {
				defer wg.Done()
				m := p.do(context.Background(), minimalReq, 1, "s", fmt.Sprintf("i%d", i), 1, newState())
				errs[i] = m.Error
			}(i)
		}
		wg.Wait()
		for i, err := range errs {
			if err != nil {
				t.Fatalf("concurrent request %d: %v", i, err)
			}
		}
		if p.epResolved != ts.URL+"/v1/chat/completions" || !p.epFellBack {
			t.Fatalf("latch after concurrent start = %q fellBack=%v", p.epResolved, p.epFellBack)
		}
		// Duplicate probes during the race are allowed; once latched, a new
		// request adds exactly one wire call.
		before := len(seen())
		if m := p.do(context.Background(), minimalReq, 2, "s", "i", 1, newState()); m.Error != nil {
			t.Fatalf("post-latch request: %v", m.Error)
		}
		after := seen()
		if len(after) != before+1 || after[len(after)-1] != "/v1/chat/completions" {
			t.Fatalf("post-latch added %d calls (last %q), want exactly one /v1 call",
				len(after)-before, after[len(after)-1])
		}
	})
}

func TestNewReplayPoster_OpenAI(t *testing.T) {
	tests := []struct {
		name         string
		modelSpec    string
		wantType     string
		wantPrimary  string
		wantFallback string
		wantErr      bool
	}{
		{
			// The primary attempt honors the operator's /v1 base verbatim;
			// the fallback candidate exists but only fires on 404.
			name:         "openai type, /v1 base",
			modelSpec:    "dynamic/http://127.0.0.1:8000/v1,type=openai,model=gpt-4",
			wantType:     "openai",
			wantPrimary:  "http://127.0.0.1:8000/v1/chat/completions",
			wantFallback: "http://127.0.0.1:8000/v1/v1/chat/completions",
		},
		{
			name:         "openai_vllm type, /v1 base",
			modelSpec:    "dynamic/http://127.0.0.1:8000/v1,type=openai_vllm,model=my-model",
			wantType:     "openai_vllm",
			wantPrimary:  "http://127.0.0.1:8000/v1/chat/completions",
			wantFallback: "http://127.0.0.1:8000/v1/v1/chat/completions",
		},
		{
			name:         "openai_sglang type, /v1 base",
			modelSpec:    "dynamic/http://127.0.0.1:8000/v1,type=openai_sglang,model=my-model",
			wantType:     "openai_sglang",
			wantPrimary:  "http://127.0.0.1:8000/v1/chat/completions",
			wantFallback: "http://127.0.0.1:8000/v1/v1/chat/completions",
		},
		{
			name:         "anthropic type, /v1 base",
			modelSpec:    "dynamic/http://127.0.0.1:8000/v1,type=anthropic,model=claude",
			wantType:     "anthropic",
			wantPrimary:  "http://127.0.0.1:8000/v1/messages",
			wantFallback: "http://127.0.0.1:8000/v1/v1/messages",
		},
		{
			name:         "bare URL defaults to openai_vllm via NormalizeModelSpec",
			modelSpec:    llm.NormalizeModelSpec("http://127.0.0.1:8000/v1") + ",model=test-model", // add explicit model to avoid discovery
			wantType:     "openai_vllm",
			wantPrimary:  "http://127.0.0.1:8000/v1/chat/completions",
			wantFallback: "http://127.0.0.1:8000/v1/v1/chat/completions",
		},
		{
			// Bare-root base: the primary honors it verbatim (would 404 on
			// real vLLM), the fallback inserts the /v1 that vLLM serves.
			name:         "openai_vllm, bare-root base",
			modelSpec:    "dynamic/http://127.0.0.1:8000,type=openai_vllm,model=my-model",
			wantType:     "openai_vllm",
			wantPrimary:  "http://127.0.0.1:8000/chat/completions",
			wantFallback: "http://127.0.0.1:8000/v1/chat/completions",
		},
		{
			name:         "anthropic, bare-root base",
			modelSpec:    "dynamic/http://127.0.0.1:8000,type=anthropic,model=claude",
			wantType:     "anthropic",
			wantPrimary:  "http://127.0.0.1:8000/messages",
			wantFallback: "http://127.0.0.1:8000/v1/messages",
		},
		{
			// A /v2 base is honored verbatim — the old TrimSuffix design
			// would have mangled only /v1; the fallback still inserts /v1
			// after the prefix (and only fires on 404).
			name:         "openai_vllm, /v2 base",
			modelSpec:    "dynamic/http://127.0.0.1:8000/v2,type=openai_vllm,model=my-model",
			wantType:     "openai_vllm",
			wantPrimary:  "http://127.0.0.1:8000/v2/chat/completions",
			wantFallback: "http://127.0.0.1:8000/v2/v1/chat/completions",
		},
		{
			// Arbitrary path prefixes (proxies) are honored on the first try.
			name:         "openai_vllm, proxy prefix base",
			modelSpec:    "dynamic/http://127.0.0.1:8000/proxy/llm,type=openai_vllm,model=my-model",
			wantType:     "openai_vllm",
			wantPrimary:  "http://127.0.0.1:8000/proxy/llm/chat/completions",
			wantFallback: "http://127.0.0.1:8000/proxy/llm/v1/chat/completions",
		},
		{
			name:      "unsupported type (rejected)",
			modelSpec: "dynamic/http://127.0.0.1:8000/v1,type=gemini_native,model=gemini",
			wantErr:   true,
		},
	}

	keys := llm.APIKeys{OpenAI: "sk-test", Anthropic: "ak-test"}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := newReplayPoster(tt.modelSpec, keys, "", "", false, 0, 0, 0, nil, nil)
			if tt.wantErr {
				if err == nil {
					t.Errorf("expected error, got nil")
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if p.apiType != tt.wantType {
				t.Errorf("apiType = %q, want %q", p.apiType, tt.wantType)
			}
			if p.epPrimary != tt.wantPrimary {
				t.Errorf("epPrimary = %q, want %q", p.epPrimary, tt.wantPrimary)
			}
			if p.epFallback != tt.wantFallback {
				t.Errorf("epFallback = %q, want %q", p.epFallback, tt.wantFallback)
			}
			if got := p.endpointAttempts(); len(got) != 2 || got[0] != tt.wantPrimary || got[1] != tt.wantFallback {
				t.Errorf("endpointAttempts pre-latch = %v, want [primary fallback]", got)
			}
		})
	}
}

// TestOpenAIReplayEndToEnd spawns an httptest server that speaks the OpenAI
// SSE chat/completions protocol and verifies that the poster correctly
// builds the request body, sends it, and parses the response.
func TestOpenAIReplayEndToEnd(t *testing.T) {
	// Track what was received so we can verify the translation.
	var receivedBody map[string]interface{}
	var receivedPath string
	var receivedAuth string

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		receivedPath = r.URL.Path
		receivedAuth = r.Header.Get("Authorization")

		// vLLM-shaped: only /v1/chat/completions exists. With a bare-root
		// base the poster's first attempt (/chat/completions) 404s here and
		// the /v1 fallback carries the request — this e2e exercises that.
		if r.URL.Path != "/v1/chat/completions" {
			w.WriteHeader(404)
			return
		}

		if err := json.NewDecoder(r.Body).Decode(&receivedBody); err != nil {
			t.Errorf("failed to decode request body: %v", err)
			w.WriteHeader(400)
			return
		}

		// Return a valid OpenAI SSE stream.
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)

		// First content chunk.
		fmt.Fprintf(w, `data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"test-model","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}`+"\n\n")
		// Flusher required for streaming.
		if flusher, ok := w.(http.Flusher); ok {
			flusher.Flush()
		}
		time.Sleep(5 * time.Millisecond)

		// More content.
		fmt.Fprintf(w, `data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"test-model","choices":[{"index":0,"delta":{"content":" world"},"finish_reason":null}]}`+"\n\n")
		if flusher, ok := w.(http.Flusher); ok {
			flusher.Flush()
		}
		time.Sleep(5 * time.Millisecond)

		// Final chunk with usage.
		fmt.Fprintf(w, `data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"test-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":42,"completion_tokens":2,"total_tokens":44,"prompt_tokens_details":{"cached_tokens":20}}}`+"\n\n")
		if flusher, ok := w.(http.Flusher); ok {
			flusher.Flush()
		}

		fmt.Fprintf(w, "data: [DONE]\n\n")
	}))
	defer ts.Close()

	modelSpec := fmt.Sprintf("dynamic/%s,type=openai,model=test-model", ts.URL)
	keys := llm.APIKeys{OpenAI: "sk-test-123"}
	p, err := newReplayPoster(modelSpec, keys, "", "", false, 0, 0, 0, nil, nil)
	if err != nil {
		t.Fatalf("newReplayPoster: %v", err)
	}

	// Build a minimal replay request that simulates a real captured session.
	req := RouterReplayRequest{
		RequestID:    1,
		Stream:       true,
		OutputTokens: 100,
		SystemBlocks: []RouterReplaySystemBlock{
			// >=200B so it is kept (not treated as the droppable per-request
			// header block; see effectiveSystemBlocks).
			{Hash: "syshash", Bytes: 250},
		},
		Messages: []RouterReplayMessage{
			{
				Role:       "user",
				Hash:       "msghash1",
				Bytes:      60,
				BlockTypes: []string{"text"},
			},
			{
				Role:       "assistant",
				Hash:       "msghash2",
				Bytes:      40,
				BlockTypes: []string{"text"},
			},
			{
				Role:       "user",
				Hash:       "msghash3",
				Bytes:      50,
				BlockTypes: []string{"text"},
			},
		},
	}

	st := &autoState{
		stream: newCompletionStream(200),
	}

	ctx := context.Background()
	metrics := p.do(ctx, req, 1, "session-1", "instance-1", 1, st)

	// Verify no error.
	if metrics.Error != nil {
		t.Fatalf("unexpected error: %v", metrics.Error)
	}

	// Verify path.
	if receivedPath != "/v1/chat/completions" {
		t.Errorf("received path = %q, want /v1/chat/completions", receivedPath)
	}

	// Verify auth header.
	if receivedAuth != "Bearer sk-test-123" {
		t.Errorf("received Authorization = %q, want Bearer sk-test-123", receivedAuth)
	}

	// Verify the translated body has OpenAI-format messages.
	messages, ok := receivedBody["messages"].([]interface{})
	if !ok {
		t.Fatal("body.messages is not an array")
	}
	// Expected: system(1 stamp + 1 sys block) + user + assistant + user = 5 messages.
	if len(messages) < 3 {
		t.Fatalf("expected >= 3 messages, got %d", len(messages))
	}
	// First message should be system (the runID stamp — no runID in this test so it should be absent);
	// actually runID is "", so no stamp. Let's verify the first system block.
	if msg0, ok := messages[0].(map[string]interface{}); ok {
		if msg0["role"] != "system" {
			t.Errorf("first message role = %q, want system", msg0["role"])
		}
	}
	// Content should be a string, not an array.
	if msg1, ok := messages[1].(map[string]interface{}); ok {
		if _, isStr := msg1["content"].(string); !isStr {
			t.Errorf("content is not a plain string for text-only message: %T", msg1["content"])
		}
	}

	// Verify response content.
	if metrics.Response != "Hello world" {
		t.Errorf("response = %q, want %q", metrics.Response, "Hello world")
	}

	// Verify TTFT was captured.
	if metrics.TimeToFirstToken <= 0 {
		t.Error("TTFT was not captured")
	}

	// Verify usage data.
	// prompt_tokens=42, cached_tokens=20 → net InputTokens = 42-20 = 22.
	if metrics.UsageData.InputTokens.Count != 22 {
		t.Errorf("input tokens = %d, want 22 (net: prompt 42 - cached 20)", metrics.UsageData.InputTokens.Count)
	}
	if metrics.UsageData.OutputTokens.Count != 2 {
		t.Errorf("output tokens = %d, want 2", metrics.UsageData.OutputTokens.Count)
	}
	if metrics.UsageData.CachedTokens.Count != 20 {
		t.Errorf("cached tokens = %d, want 20", metrics.UsageData.CachedTokens.Count)
	}
}

// TestOpenAISGLangReplaySetsReturnCachedTokensDetails confirms
// type=openai_sglang is accepted by newReplayPoster's type allow-list and
// that the wire body it builds carries return_cached_tokens_details — SGLang's
// per-request opt-in for usage.prompt_tokens_details.cached_tokens (vLLM's
// equivalent is the server-launch flag --enable-prompt-tokens-details, so
// type=openai_vllm needs no such field — see TestOpenAIReplayEndToEnd, which
// exercises type=openai without it). Without this, cache hit rate reads as 0
// against every SGLang response, same failure mode as an unflagged vLLM
// server.
func TestOpenAISGLangReplaySetsReturnCachedTokensDetails(t *testing.T) {
	var receivedBody map[string]interface{}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			w.WriteHeader(404)
			return
		}
		if err := json.NewDecoder(r.Body).Decode(&receivedBody); err != nil {
			t.Errorf("failed to decode request body: %v", err)
			w.WriteHeader(400)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		fmt.Fprintf(w, `data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"test-model","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}`+"\n\n")
		if flusher, ok := w.(http.Flusher); ok {
			flusher.Flush()
		}
		fmt.Fprintf(w, `data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"test-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11,"prompt_tokens_details":{"cached_tokens":5}}}`+"\n\n")
		fmt.Fprintf(w, "data: [DONE]\n\n")
	}))
	defer ts.Close()

	modelSpec := fmt.Sprintf("dynamic/%s,type=openai_sglang,model=test-model", ts.URL)
	keys := llm.APIKeys{OpenAI: "sk-test-123"}
	p, err := newReplayPoster(modelSpec, keys, "", "", false, 0, 0, 0, nil, nil)
	if err != nil {
		t.Fatalf("newReplayPoster: %v", err)
	}
	if p.apiType != "openai_sglang" {
		t.Fatalf("apiType = %q, want openai_sglang", p.apiType)
	}

	req := RouterReplayRequest{
		RequestID:    1,
		Stream:       true,
		OutputTokens: 100,
		SystemBlocks: []RouterReplaySystemBlock{{Hash: "syshash", Bytes: 250}},
		Messages: []RouterReplayMessage{
			{Role: "user", Hash: "msghash1", Bytes: 60, BlockTypes: []string{"text"}},
		},
	}
	st := &autoState{stream: newCompletionStream(200)}
	metrics := p.do(context.Background(), req, 1, "session-1", "instance-1", 1, st)
	if metrics.Error != nil {
		t.Fatalf("unexpected error: %v", metrics.Error)
	}
	if v, ok := receivedBody["return_cached_tokens_details"]; !ok || v != true {
		t.Errorf("return_cached_tokens_details = %v (present=%v), want true", v, ok)
	}
	if metrics.UsageData.CachedTokens.Count != 5 {
		t.Errorf("cached tokens = %d, want 5", metrics.UsageData.CachedTokens.Count)
	}
}

// TestOpenAIBodyBuilderExtra verifies edge cases of the OpenAI body builder:
// zero-length system blocks (just runID stamp), non-streaming mode (no
// stream_options), and missing messages.
func TestOpenAIBodyBuilderExtra(t *testing.T) {
	t.Run("runID stamp prepended", func(t *testing.T) {
		req := RouterReplayRequest{
			Stream:       true,
			OutputTokens: 100,
			Messages: []RouterReplayMessage{
				{Role: "user", Hash: "h1", Bytes: 50, BlockTypes: []string{"text"}},
			},
		}
		parsed := wireBody(t, req, "openai", "run-42")
		msgs := parsed["messages"].([]interface{})
		if len(msgs) != 2 {
			t.Fatalf("expected 2 messages (stamp and instruction, user), got %d", len(msgs))
		}
		msg0 := msgs[0].(map[string]interface{})
		if msg0["role"] != "system" {
			t.Errorf("first msg role = %q, want system", msg0["role"])
		}
		if c, ok := msg0["content"].(string); !ok || !strings.Contains(c, "RUN_GUID: run-42") {
			t.Errorf("stamp content missing RUN_GUID: %v", msg0["content"])
		}
	})

	t.Run("non-streaming omits stream_options", func(t *testing.T) {
		req := RouterReplayRequest{
			Stream:       false,
			OutputTokens: 100,
			Messages: []RouterReplayMessage{
				{Role: "user", Hash: "h1", Bytes: 50, BlockTypes: []string{"text"}},
			},
		}
		parsed := wireBody(t, req, "openai", "")
		if _, exists := parsed["stream_options"]; exists {
			t.Error("stream_options present in non-streaming request")
		}
		if st, ok := parsed["stream"].(bool); !ok || st {
			t.Errorf("stream = %v, want false", parsed["stream"])
		}
	})

	t.Run("temperature and top_p forwarded", func(t *testing.T) {
		temp := 0.7
		topp := 0.9
		req := RouterReplayRequest{
			Stream:       true,
			OutputTokens: 100,
			Temperature:  &temp,
			TopP:         &topp,
			Messages: []RouterReplayMessage{
				{Role: "user", Hash: "h1", Bytes: 50, BlockTypes: []string{"text"}},
			},
		}
		parsed := wireBody(t, req, "openai", "")
		if tVal, ok := parsed["temperature"].(float64); !ok || tVal != 0.7 {
			t.Errorf("temperature = %v, want 0.7", parsed["temperature"])
		}
		if pVal, ok := parsed["top_p"].(float64); !ok || pVal != 0.9 {
			t.Errorf("top_p = %v, want 0.9", parsed["top_p"])
		}
		// top_k and thinking must NOT appear (Anthropic-only).
		if _, exists := parsed["top_k"]; exists {
			t.Error("top_k should not appear in OpenAI body")
		}
		if _, exists := parsed["thinking"]; exists {
			t.Error("thinking should not appear in OpenAI body")
		}
	})

	t.Run("empty messages and no system blocks", func(t *testing.T) {
		req := RouterReplayRequest{
			Stream:       true,
			OutputTokens: 100,
		}
		parsed := wireBody(t, req, "openai", "")
		msgs := parsed["messages"].([]interface{})
		if len(msgs) != 2 {
			t.Errorf("expected 2 messages (the instruction and the query), got %d", len(msgs))
		}
	})
}

// TestOpenAINonStreamingEndToEnd verifies the non-streaming (plain JSON) response
// parsing path through the full HTTP round-trip.
func TestOpenAINonStreamingEndToEnd(t *testing.T) {

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(200)
		fmt.Fprintf(w, `{
			"id": "chatcmpl-1",
			"object": "chat.completion",
			"model": "test-model",
			"choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello world"}, "finish_reason": "stop"}],
			"usage": {"prompt_tokens": 30, "completion_tokens": 2, "total_tokens": 32, "prompt_tokens_details": {"cached_tokens": 10}}
		}`)
	}))
	defer ts.Close()

	modelSpec := fmt.Sprintf("dynamic/%s,type=openai,model=test-model", ts.URL)
	keys := llm.APIKeys{OpenAI: "sk-test"}
	p, err := newReplayPoster(modelSpec, keys, "", "", false, 0, 0, 0, nil, nil)
	if err != nil {
		t.Fatalf("newReplayPoster: %v", err)
	}

	req := RouterReplayRequest{
		RequestID:    1,
		Stream:       false,
		OutputTokens: 100,
		Messages: []RouterReplayMessage{
			{Role: "user", Hash: "h1", Bytes: 50, BlockTypes: []string{"text"}},
		},
	}

	st := &autoState{stream: newCompletionStream(200)}
	metrics := p.do(context.Background(), req, 1, "s1", "i1", 1, st)

	if metrics.Error != nil {
		t.Fatalf("unexpected error: %v", metrics.Error)
	}
	if metrics.Response != "Hello world" {
		t.Errorf("response = %q, want %q", metrics.Response, "Hello world")
	}
	// prompt_tokens=30, cached_tokens=10 → net InputTokens = 30-10 = 20.
	if metrics.UsageData.InputTokens.Count != 20 {
		t.Errorf("input tokens = %d, want 20 (net: prompt 30 - cached 10)", metrics.UsageData.InputTokens.Count)
	}
	if metrics.UsageData.OutputTokens.Count != 2 {
		t.Errorf("output tokens = %d, want 2", metrics.UsageData.OutputTokens.Count)
	}
	if metrics.UsageData.CachedTokens.Count != 10 {
		t.Errorf("cached tokens = %d, want 10", metrics.UsageData.CachedTokens.Count)
	}
}

// TestOpenAIErrorResponse verifies that server errors are propagated correctly.
func TestOpenAIErrorResponse(t *testing.T) {

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(500)
		fmt.Fprintln(w, `{"error": "internal server error"}`)
	}))
	defer ts.Close()

	modelSpec := fmt.Sprintf("dynamic/%s,type=openai,model=test-model", ts.URL)
	keys := llm.APIKeys{OpenAI: "sk-test"}
	p, err := newReplayPoster(modelSpec, keys, "", "", false, 0, 0, 0, nil, nil)
	if err != nil {
		t.Fatalf("newReplayPoster: %v", err)
	}

	req := RouterReplayRequest{
		Stream:       false,
		OutputTokens: 100,
		Messages: []RouterReplayMessage{
			{Role: "user", Hash: "h1", Bytes: 50, BlockTypes: []string{"text"}},
		},
	}

	st := &autoState{stream: newCompletionStream(200)}
	metrics := p.do(context.Background(), req, 1, "s1", "i1", 1, st)

	if metrics.Error == nil {
		t.Fatal("expected error for 500 response, got nil")
	}
	if !strings.Contains(metrics.Error.Error(), "500") {
		t.Errorf("error should mention status 500: %v", metrics.Error)
	}
}

// TestOpenAISSEWithoutUsage verifies that servers that omit the usage field
// (like sglang sometimes does) don't crash the parser.
func TestOpenAISSEWithoutUsage(t *testing.T) {

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		fmt.Fprintf(w, `data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}`+"\n\n")
		if flusher, ok := w.(http.Flusher); ok {
			flusher.Flush()
		}
		fmt.Fprintf(w, "data: [DONE]\n\n")
	}))
	defer ts.Close()

	modelSpec := fmt.Sprintf("dynamic/%s,type=openai,model=test-model", ts.URL)
	keys := llm.APIKeys{OpenAI: "sk-test"}
	p, err := newReplayPoster(modelSpec, keys, "", "", false, 0, 0, 0, nil, nil)
	if err != nil {
		t.Fatalf("newReplayPoster: %v", err)
	}

	req := RouterReplayRequest{
		Stream:       true,
		OutputTokens: 100,
		Messages: []RouterReplayMessage{
			{Role: "user", Hash: "h1", Bytes: 50, BlockTypes: []string{"text"}},
		},
	}

	st := &autoState{stream: newCompletionStream(200)}
	metrics := p.do(context.Background(), req, 1, "s1", "i1", 1, st)

	if metrics.Error != nil {
		// "empty response from model" is acceptable for no-usage streams.
		t.Logf("error (expected for no-usage stream): %v", metrics.Error)
	}
	if metrics.Response != "ok" {
		t.Errorf("response = %q, want %q", metrics.Response, "ok")
	}
}

// TestConsumeOpenAIPlainMergesReasoning covers the M2 fix: a non-streaming
// OpenAI response's message.reasoning_content must be merged into
// m.Response alongside message.content, matching consumeOpenAISSE's
// streaming behavior — otherwise a UUID recited/leaked only in the
// reasoning channel would be invisible to the presence/leak scan.
func TestConsumeOpenAIPlainMergesReasoning(t *testing.T) {
	body := strings.NewReader(`{
		"choices": [{"index": 0, "message": {"role": "assistant", "content": "the answer is 42", "reasoning_content": "let me think about uuid-in-reasoning first"}, "finish_reason": "stop"}],
		"usage": {"prompt_tokens": 10, "completion_tokens": 5}
	}`)
	var m RequestMetrics
	consumeOpenAIPlain(body, time.Now(), &m)

	if !strings.Contains(m.Response, "uuid-in-reasoning") {
		t.Errorf("m.Response = %q, want it to contain the reasoning_content text", m.Response)
	}
	if !strings.Contains(m.Response, "the answer is 42") {
		t.Errorf("m.Response = %q, want it to also contain message.content", m.Response)
	}
}

// TestConsumeOpenAIPlainMergesReasoningVLLMField covers vLLM's alternate
// "reasoning" field name (used when reasoning_content is absent).
func TestConsumeOpenAIPlainMergesReasoningVLLMField(t *testing.T) {
	body := strings.NewReader(`{
		"choices": [{"index": 0, "message": {"role": "assistant", "content": "final text", "reasoning": "uuid-in-vllm-reasoning-field"}, "finish_reason": "stop"}],
		"usage": {"prompt_tokens": 10, "completion_tokens": 5}
	}`)
	var m RequestMetrics
	consumeOpenAIPlain(body, time.Now(), &m)

	if !strings.Contains(m.Response, "uuid-in-vllm-reasoning-field") {
		t.Errorf("m.Response = %q, want it to contain the reasoning field text", m.Response)
	}
}

// TestRecordReplayRequestTracksUsageObserved exercises the actual wiring the
// openai_sglang no-usage warning depends on end-to-end: recordReplayRequest
// (shared by both replay.go and router-replay's dispatch loop) must latch
// autoState.sawResponseEver on any completed, non-skipped request, and
// sawUsageEver only when that request's RequestMetrics.UsageObserved was
// true — mirroring consumeOpenAISSE/consumeOpenAIPlain's signal.
func TestRecordReplayRequestTracksUsageObserved(t *testing.T) {
	cfg := AutoBenchmarkConfig{Model: "dynamic/http://h:1/v1,type=openai_sglang,model=m"}

	t.Run("usage never observed across any completed request", func(t *testing.T) {
		st := newTestAutoState(4)
		var cold time.Duration
		recordReplayRequest(cfg, st, nil, RequestMetrics{UsageObserved: false}, true, &cold)
		recordReplayRequest(cfg, st, nil, RequestMetrics{UsageObserved: false}, false, &cold)
		if !st.sawResponseEver.Load() {
			t.Error("sawResponseEver = false, want true: two requests completed without error")
		}
		if st.sawUsageEver.Load() {
			t.Error("sawUsageEver = true, want false: no request ever set UsageObserved")
		}
	})

	t.Run("usage observed on at least one request", func(t *testing.T) {
		st := newTestAutoState(4)
		var cold time.Duration
		recordReplayRequest(cfg, st, nil, RequestMetrics{UsageObserved: false}, true, &cold)
		recordReplayRequest(cfg, st, nil, RequestMetrics{UsageObserved: true}, false, &cold)
		if !st.sawUsageEver.Load() {
			t.Error("sawUsageEver = false, want true: one request set UsageObserved")
		}
	})

	t.Run("an error response does not count either way", func(t *testing.T) {
		st := newTestAutoState(4)
		var cold time.Duration
		recordReplayRequest(cfg, st, nil, RequestMetrics{Error: fmt.Errorf("boom")}, true, &cold)
		if st.sawResponseEver.Load() {
			t.Error("sawResponseEver = true, want false: the only request errored")
		}
	})

	t.Run("a skipped request does not count either way", func(t *testing.T) {
		st := newTestAutoState(4)
		var cold time.Duration
		recordReplayRequest(cfg, st, nil, RequestMetrics{Skipped: true}, true, &cold)
		if st.sawResponseEver.Load() {
			t.Error("sawResponseEver = true, want false: the only request was skipped (--limit-context)")
		}
	})
}

// TestConsumeOpenAIPlainUsageObserved locks down the presence signal that
// the openai_sglang "no usage ever observed" warning depends on: a response
// carrying a usage object (even an all-zero one) must set UsageObserved,
// and one omitting it entirely must not — while UsageData itself stays
// all-zero in both cases (unchanged prior behavior).
func TestConsumeOpenAIPlainUsageObserved(t *testing.T) {
	t.Run("usage present", func(t *testing.T) {
		body := strings.NewReader(`{
			"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
			"usage": {"prompt_tokens": 10, "completion_tokens": 5}
		}`)
		var m RequestMetrics
		consumeOpenAIPlain(body, time.Now(), &m)
		if !m.UsageObserved {
			t.Error("UsageObserved = false, want true: the response carried a usage object")
		}
		if m.UsageData.InputTokens.Count != 10 || m.UsageData.OutputTokens.Count != 5 {
			t.Errorf("UsageData = %+v, want input=10 output=5", m.UsageData)
		}
	})
	t.Run("usage absent entirely", func(t *testing.T) {
		body := strings.NewReader(`{
			"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}]
		}`)
		var m RequestMetrics
		consumeOpenAIPlain(body, time.Now(), &m)
		if m.UsageObserved {
			t.Error("UsageObserved = true, want false: no usage field was present")
		}
		if m.UsageData.InputTokens.Count != 0 || m.UsageData.OutputTokens.Count != 0 || m.UsageData.CachedTokens.Count != 0 {
			t.Errorf("UsageData = %+v, want all-zero (unchanged prior behavior)", m.UsageData)
		}
	})
	t.Run("usage present but all-zero", func(t *testing.T) {
		// Distinguishes "reported as zero" from "never reported" — a
		// genuinely empty exchange must still set UsageObserved.
		body := strings.NewReader(`{
			"choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
			"usage": {"prompt_tokens": 0, "completion_tokens": 0}
		}`)
		var m RequestMetrics
		consumeOpenAIPlain(body, time.Now(), &m)
		if !m.UsageObserved {
			t.Error("UsageObserved = false, want true: usage was present, just zero-valued")
		}
	})
}

// TestConsumeOpenAISSEUsageObserved is the streaming counterpart: usage
// arrives (or doesn't) on the final SSE chunk.
func TestConsumeOpenAISSEUsageObserved(t *testing.T) {
	t.Run("final chunk carries usage", func(t *testing.T) {
		sse := strings.Join([]string{
			`data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}`,
			`data: {"choices":[{"index":0,"delta":{}}],"usage":{"prompt_tokens":10,"completion_tokens":5}}`,
			`data: [DONE]`,
			"",
		}, "\n")
		var m RequestMetrics
		consumeOpenAISSE(strings.NewReader(sse), time.Now(), &m)
		if !m.UsageObserved {
			t.Error("UsageObserved = false, want true: the final chunk carried usage")
		}
	})
	t.Run("usage never appears on any chunk", func(t *testing.T) {
		// The documented sglang gap: stream_options.include_usage was sent
		// but the server never answers with a usage-bearing chunk.
		sse := strings.Join([]string{
			`data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}`,
			`data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
			`data: [DONE]`,
			"",
		}, "\n")
		var m RequestMetrics
		consumeOpenAISSE(strings.NewReader(sse), time.Now(), &m)
		if m.UsageObserved {
			t.Error("UsageObserved = true, want false: no chunk ever carried usage")
		}
		if m.UsageData.InputTokens.Count != 0 || m.UsageData.OutputTokens.Count != 0 || m.UsageData.CachedTokens.Count != 0 {
			t.Errorf("UsageData = %+v, want all-zero", m.UsageData)
		}
	})
}

// TestConsumePlainMergesThinking covers the M2 fix: a non-streaming
// Anthropic response's "thinking" content block must be merged into
// m.Response alongside "text" blocks, matching consumeSSE's streaming
// behavior — otherwise a UUID recited/leaked only in the thinking channel
// would be invisible to the presence/leak scan.
func TestConsumePlainMergesThinking(t *testing.T) {
	body := strings.NewReader(`{
		"content": [
			{"type": "thinking", "thinking": "pondering uuid-in-thinking-block"},
			{"type": "text", "text": "here is my answer"}
		],
		"stop_reason": "end_turn",
		"usage": {"input_tokens": 10, "output_tokens": 5}
	}`)
	var m RequestMetrics
	consumePlain(body, time.Now(), &m)

	if !strings.Contains(m.Response, "uuid-in-thinking-block") {
		t.Errorf("m.Response = %q, want it to contain the thinking block text", m.Response)
	}
	if !strings.Contains(m.Response, "here is my answer") {
		t.Errorf("m.Response = %q, want it to also contain the text block", m.Response)
	}
}

// TestCrossContaminationDetectedEndToEnd drives a real response through do()
// from a server that deliberately leaks: the check is exercised as wiring, where
// a leaking engine would put the id, not as a function call.
//
// Session 2 is the caller. The server plants an id of session 1 in the response
// body, which is what a KV or scheduling leak looks like from the client:
// content the request never sent.
func TestCrossContaminationDetectedEndToEnd(t *testing.T) {
	// The sessions share their first message and differ in the second.
	request := func(own string) RouterReplayRequest {
		return RouterReplayRequest{OutputTokens: 100, Messages: []RouterReplayMessage{userText("both-carry", 4000), userText(own, 4000)}}
	}
	last := func(p *graphPrompt) string { ids := p.ids(); return ids[len(ids)-1] }
	theirSession := newGraphSession()
	theirs, mine := theirSession.prompt(request("s1-own"), "", replaySizing{}, 100), soloPrompt(request("s2-own"))
	shared := mine.ids()[5]
	if shared != theirs.ids()[5] || last(mine) == last(theirs) {
		t.Fatal("fixture is wrong: the first message must give both sessions the same ids, the second must not")
	}

	var plant string // what the server puts into its reply, set per subtest
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(200)
		fmt.Fprintf(w, `{
			"id": "chatcmpl-1",
			"object": "chat.completion",
			"model": "test-model",
			"choices": [{"index": 0, "message": {"role": "assistant", "content": %q}, "finish_reason": "stop"}],
			"usage": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35}
		}`, plant)
	}))
	defer ts.Close()

	short := request("s2-own")
	short.OutputTokens = 5 // the reply uses the budget up before the first ancestor
	for _, c := range []struct {
		name, plant string
		req         RouterReplayRequest
		leaks, due  bool
	}{
		{"an id of another session", "recalling: " + last(theirs), request("s2-own"), true, true},
		{"an id of its own", "recalling: " + last(mine), request("s2-own"), false, true},
		{"an id both sessions sent", "recalling: " + shared, request("s2-own"), false, true},
		{"a reply too short to be due an id", last(theirs), short, true, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			plant = c.plant
			p, err := newReplayPoster(fmt.Sprintf("dynamic/%s,type=openai,model=test-model", ts.URL), llm.APIKeys{OpenAI: "sk-test"}, "", "", false, 0, 0, 0, nil, nil)
			if err != nil {
				t.Fatalf("newReplayPoster: %v", err)
			}
			p.uuidEnabled, p.graphs = true, newGraphOwners()
			m := p.do(context.Background(), c.req, 1, "s2", "i1", 2, &autoState{stream: newCompletionStream(200)})
			if m.Error != nil {
				t.Fatalf("unexpected error: %v", m.Error)
			}
			if !m.LeakChecked {
				t.Fatal("the response was never scanned")
			}
			if (len(m.LeakedUUIDs) == 1 && m.LeakedUUIDs[0] == last(theirs)) != c.leaks || !c.leaks && len(m.LeakedUUIDs) != 0 {
				t.Errorf("LeakedUUIDs = %v, want a leak: %v", m.LeakedUUIDs, c.leaks)
			}
			if (len(m.ExpectedUUIDs) > 0) != c.due {
				t.Errorf("%d ids due, want some: %v", len(m.ExpectedUUIDs), c.due)
			}
		})
	}
}

// TestSessionClaimsItsContentAndDetectsLeaks drives runRouterReplaySession, the
// dispatch path itself: a session that is not entered in the owner table, or a
// poster that is not given it, still finds leaks but cannot say whose they are.
func TestSessionClaimsItsContentAndDetectsLeaks(t *testing.T) {
	other := newGraphSession()
	theirs := other.prompt(RouterReplayRequest{Messages: []RouterReplayMessage{userText("other-own", 4000)}}, "", replaySizing{}, 100)
	foreign := theirs.ids()[5]
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(200)
		fmt.Fprintf(w, `{
			"id": "chatcmpl-1",
			"object": "chat.completion",
			"model": "test-model",
			"choices": [{"index": 0, "message": {"role": "assistant", "content": %q}, "finish_reason": "stop"}],
			"usage": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35}
		}`, "as I recall, "+foreign)
	}))
	defer ts.Close()

	owners := newGraphOwners()
	owners.add(other, uuidHolder{Series: 99, SessionID: "other"})
	owners.claim(other, theirs.blocks)
	cfg := AutoBenchmarkConfig{
		Model:         fmt.Sprintf("dynamic/%s,type=openai,model=test-model", ts.URL),
		Verify:        true,
		ReplayNoStamp: true,
		graphs:        owners,
	}
	own := RouterReplayRequest{RequestID: 1, OutputTokens: 100, Messages: []RouterReplayMessage{userText("mine-own", 4000)}}
	sess := RouterReplaySession{
		SessionID: "s-under-test",
		Instances: []RouterReplayInstance{{InstanceID: "i1", Role: "main", Requests: []RouterReplayRequest{own}}},
	}
	st := newTestAutoState(4)
	out := captureStderr(t, func() {
		runRouterReplaySession(context.Background(), cfg, st, nil, sess, 1, endpointPicker{}, 30*time.Second, newConcurrencyGate(4, false))
	})
	if got := st.valCrossContamUUIDs.Load(); got != 1 || !strings.Contains(out, "series=99 session=other") {
		t.Errorf("%d leaks counted, want 1 attributed to series 99:\n%s", got, out)
	}
	ids := soloPrompt(own).ids()
	if from := owners.origin(ids[len(ids)-1], newGraphSession()); from.Sessions != 1 || from.First.SessionID != "s-under-test" || !from.First.finished {
		t.Errorf("the session's own ids are recorded as %+v, want it, finished", from)
	}
}

// TestPassStampReachesTheContent drives runRouterReplaySession twice over one
// session, pass 0 then pass 1, and reads the ids off the wire. Only the caller
// knows which stamp is the pass's; with the run's, two live passes of one session
// would send the same content.
func TestPassStampReachesTheContent(t *testing.T) {
	var mu sync.Mutex
	var bodies []string
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		bodies = append(bodies, string(b))
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(200)
		fmt.Fprint(w, `{"id":"c","object":"chat.completion","model":"test-model",
			"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11}}`)
	}))
	defer ts.Close()

	cfg := AutoBenchmarkConfig{
		Model:  fmt.Sprintf("dynamic/%s,type=openai,model=test-model", ts.URL),
		Verify: true,
		RunID:  "run-7",
		graphs: newGraphOwners(),
	}
	sess := RouterReplaySession{
		SessionID: "s1",
		Instances: []RouterReplayInstance{{
			InstanceID: "i1",
			Requests: []RouterReplayRequest{{
				RequestID: 1, OutputTokens: 50,
				Messages: []RouterReplayMessage{userText("turn-a", 40)},
			}},
		}},
	}

	idsOf := func(pass int) []string {
		mu.Lock()
		bodies = nil
		mu.Unlock()
		s := sess
		s.pass = pass
		st := newTestAutoState(4)
		runRouterReplaySession(context.Background(), cfg, st, nil, s, 1,
			endpointPicker{}, 30*time.Second,
			newConcurrencyGate(4, false))
		mu.Lock()
		defer mu.Unlock()
		var out []string
		for _, b := range bodies {
			out = append(out, uuidRe.FindAllString(b, -1)...)
		}
		return out
	}

	p0, p1 := idsOf(0), idsOf(1)
	if len(p0) == 0 || len(p1) == 0 {
		t.Fatalf("no ids on the wire (pass0=%d pass1=%d); the test cannot see what it asserts",
			len(p0), len(p1))
	}
	for _, id := range p0 {
		if slices.Contains(p1, id) {
			t.Fatalf("pass 0 and pass 1 both sent %s", id)
		}
	}
}

// Response merges the reasoning trace, so an id leaked only there is still seen;
// ContentOnly must not carry it, because the answer is read from the content.
func TestContentOnlySeparatesReasoningFromContent(t *testing.T) {
	body := strings.NewReader(`{
		"choices": [{"index": 0, "message": {"role": "assistant", "content": "u1, u2", "reasoning": "first I recall u1, u2 then answer"}, "finish_reason": "stop"}],
		"usage": {"prompt_tokens": 10, "completion_tokens": 5}
	}`)
	var m RequestMetrics
	consumeOpenAIPlain(body, time.Now(), &m)

	if !strings.Contains(m.Response, "first I recall") {
		t.Errorf("m.Response = %q, want the reasoning merged in for presence scoring", m.Response)
	}
	if strings.Contains(m.ContentOnly, "first I recall") {
		t.Errorf("m.ContentOnly = %q, want it free of the reasoning trace", m.ContentOnly)
	}
	if m.ContentOnly != "u1, u2" {
		t.Errorf("m.ContentOnly = %q, want exactly the content", m.ContentOnly)
	}
}

// TestContentOnlyStreamingSeparatesReasoning is the SSE counterpart: vLLM
// streams reasoning deltas before content deltas, so Response leads with the
// trace while ContentOnly must accumulate content alone.
func TestContentOnlyStreamingSeparatesReasoning(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}`,
		`data: {"choices":[{"index":0,"delta":{"reasoning":"thinking about u1, u2"}}]}`,
		`data: {"choices":[{"index":0,"delta":{"content":"u1, u2"}}]}`,
		`data: [DONE]`,
		"",
	}, "\n")
	var m RequestMetrics
	consumeOpenAISSE(strings.NewReader(sse), time.Now(), &m)

	if !strings.Contains(m.Response, "thinking about") {
		t.Errorf("m.Response = %q, want reasoning merged for presence", m.Response)
	}
	if m.ContentOnly != "u1, u2" {
		t.Errorf("m.ContentOnly = %q, want only the content deltas", m.ContentOnly)
	}
}

// The answer is the content; the reasoning stands in when there is none.
func TestAnswerChannel(t *testing.T) {
	for _, c := range []struct{ content, want string }{{"Sure.", "Sure."}, {"", "thought"}, {" \n", "thought"}} {
		if got := answerChannel(&RequestMetrics{ContentOnly: c.content, ReasoningOnly: "thought"}); got != c.want {
			t.Errorf("content %q: answer %q, want %q", c.content, got, c.want)
		}
	}
}
