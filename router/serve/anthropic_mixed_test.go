package serve_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/weka/kvlab/router/internal/mockvllm"
	"github.com/weka/kvlab/router/serve"
)

// recordingHostedAPI is a stand-in for https://api.anthropic.com: it records
// what it received and answers in the Anthropic shape. It exposes /v1/models
// the way the real API does, with Anthropic's has_more/last_id pagination.
type recordingHostedAPI struct {
	*httptest.Server

	// SSE, when non-empty, is the exact body answered for POST
	// /v1/messages when the request has "stream":true. The real API emits
	// an event sequence; echoing a fixed body lets the test assert the
	// router relays it byte-for-byte instead of reassembling it.
	SSE string

	mu            sync.Mutex
	messages      []recordedRequest
	countTokens   []recordedRequest
	modelListings int
}

type recordedRequest struct {
	Path             string
	Model            string
	AnthropicVersion string
	XApiKey          string
	Body             string
}

func newRecordingHostedAPI(t *testing.T, modelIDs []string) *recordingHostedAPI {
	t.Helper()
	h := &recordingHostedAPI{}
	h.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		recorded := recordedRequest{
			Path:             r.URL.Path,
			AnthropicVersion: r.Header.Get("Anthropic-Version"),
			XApiKey:          r.Header.Get("X-Api-Key"),
		}
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/v1/models":
			page := map[string]any{
				"data":     modelIDsToObjects(modelIDs),
				"has_more": false,
				"last_id":  modelIDs[len(modelIDs)-1],
			}
			h.mu.Lock()
			h.modelListings++
			h.mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(page)
			return
		case r.Method == http.MethodPost && r.URL.Path == "/v1/messages":
			b, _ := io.ReadAll(r.Body)
			recorded.Body = string(b)
			recorded.Model = modelFromBody(b)
			h.mu.Lock()
			h.messages = append(h.messages, recorded)
			h.mu.Unlock()
			stream := strings.Contains(string(b), `"stream":true`) ||
				strings.Contains(string(b), `"stream": true`)
			if h.SSE != "" && stream {
				w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
				_, _ = io.WriteString(w, h.SSE)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprintf(w, `{"id":"msg_hosted","type":"message","role":"assistant","model":%q,`+
				`"content":[{"type":"text","text":"answer from the hosted api"}],`+
				`"stop_reason":"end_turn","stop_sequence":null,`+
				`"usage":{"input_tokens":10,"cache_read_input_tokens":0,"output_tokens":4}}`, recorded.Model)
			return
		case r.Method == http.MethodPost && r.URL.Path == "/v1/messages/count_tokens":
			b, _ := io.ReadAll(r.Body)
			recorded.Body = string(b)
			recorded.Model = modelFromBody(b)
			h.mu.Lock()
			h.countTokens = append(h.countTokens, recorded)
			h.mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprint(w, `{"input_tokens":42}`)
			return
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(h.Server.Close)
	return h
}

func modelIDsToObjects(ids []string) []map[string]any {
	out := make([]map[string]any, 0, len(ids))
	for _, id := range ids {
		out = append(out, map[string]any{"type": "model", "id": id})
	}
	return out
}

func modelFromBody(b []byte) string {
	var req struct {
		Model string `json:"model"`
	}
	_ = json.Unmarshal(b, &req)
	return req.Model
}

func (h *recordingHostedAPI) reset() {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.messages = nil
	h.countTokens = nil
}

func (h *recordingHostedAPI) messageCalls() []recordedRequest {
	h.mu.Lock()
	defer h.mu.Unlock()
	return append([]recordedRequest(nil), h.messages...)
}

func (h *recordingHostedAPI) countTokenCalls() []recordedRequest {
	h.mu.Lock()
	defer h.mu.Unlock()
	return append([]recordedRequest(nil), h.countTokens...)
}

// The mixed deployment: one router, --anthropic-api on, a translated
// OpenAI-only fleet for the local model, and a route to an Anthropic-format
// upstream for everything else. This is the shape a Claude Code session
// points at: both pools' models in the listing, each request routed by
// model to the upstream that can actually serve it.
func TestMixedAnthropicAndLocalModels(t *testing.T) {
	fleet, _ := mockFleet(t, 2, mockvllm.SurfaceVLLM)
	hosted := newRecordingHostedAPI(t, []string{"claude-fable-5-2", "claude-sonnet-5-5"})

	rt := startRouter(t, serve.Options{
		AutoModel: "off",
		Anthropic: &serve.AnthropicOptions{
			ModelMap:       []string{"local=backend-model"},
			ThinkingKwargs: []string{"thinking"},
		},
		Routes: []serve.Route{
			{Name: "local", Patterns: "backend-model", Endpoints: fleet},
			{Name: "anthropic", Patterns: "*", Endpoints: []string{hosted.URL},
				ForwardClientCredential: true, Passive: true},
		},
	})

	// The local fleet must become healthy before routing; the hosted pool
	// is passive, i.e. eligible immediately.
	eventually(t, func() bool {
		resp, err := http.Get(rt.URL + "/workers")
		if err != nil {
			return false
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return resp.StatusCode == http.StatusOK &&
			strings.Count(string(b), `"health":"healthy"`) >= len(fleet)
	})

	// The merged listing shows both pools' models: the fleet's own (from
	// GET /v1/models on mock-vllm) and the hosted API's claude models.
	listReq, _ := http.NewRequest(http.MethodGet, rt.URL+"/v1/models", nil)
	listReq.Header.Set("X-Api-Key", "sk-ant-user-key")
	listReq.Header.Set("Anthropic-Version", "2023-06-01")
	listResp, err := rt.Client().Do(listReq)
	if err != nil {
		t.Fatal(err)
	}
	var listing struct {
		Data []struct {
			ID   string `json:"id"`
			Pool string `json:"pool"`
		} `json:"data"`
	}
	b, _ := io.ReadAll(listResp.Body)
	listResp.Body.Close()
	if err := json.Unmarshal(b, &listing); err != nil {
		t.Fatalf("merged listing is not JSON: %v", err)
	}
	ids := map[string]string{}
	for _, m := range listing.Data {
		ids[m.ID] = m.Pool
	}
	for _, want := range []struct{ id, pool string }{
		{"local-model", "local"},
		{"claude-fable-5-2", "anthropic"},
		{"claude-sonnet-5-5", "anthropic"},
	} {
		if got := ids[want.id]; got != want.pool {
			t.Errorf("merged /v1/models: %q from pool %q, want pool %q (full listing: %v)",
				want.id, got, want.pool, ids)
		}
	}

	// A local-model request is TRANSLATED: the hosted API sees nothing,
	// and the fleet answers in Anthropic shape.
	local := messagesCall(t, context.Background(), rt, `{"model":"local-model","max_tokens":20,
	  "messages":[{"role":"user","content":"Hello"}]}`, `{"text":"hi from the fleet"}`)
	var localMsg map[string]any
	_ = json.NewDecoder(local.Body).Decode(&localMsg)
	local.Body.Close()
	if local.StatusCode != http.StatusOK {
		t.Fatalf("local model: status %d", local.StatusCode)
	}
	if calls := hosted.messageCalls(); len(calls) != 0 {
		t.Fatalf("a local-model request leaked to the hosted API: %+v", calls)
	}

	// An Anthropic model in the same client goes out UNTRANSLATED: the
	// hosted API sees the original Messages body, the original
	// anthropic-version header and the CALLER's key — and not the
	// translated chat-completions shape.
	ant := messagesCall(t, context.Background(), rt, `{"model":"claude-fable-5-2","max_tokens":20,
	  "system":[{"type":"text","text":"you are terse","cache_control":{"type":"ephemeral"}}],
	  "messages":[{"role":"user","content":"Hello, Anthropic"}]}`, "")
	antBody, _ := io.ReadAll(ant.Body)
	ant.Body.Close()
	if ant.StatusCode != http.StatusOK {
		t.Fatalf("anthropic model: status %d: %s", ant.StatusCode, antBody)
	}
	var antMsg map[string]any
	if err := json.Unmarshal(antBody, &antMsg); err != nil {
		t.Fatalf("hosted answer not passed through as JSON: %v (%s)", err, antBody)
	}
	if antMsg["id"] != "msg_hosted" {
		t.Errorf("hosted model: id %q, want the upstream's own (untranslated) response", antMsg["id"])
	}
	calls := hosted.messageCalls()
	if len(calls) != 1 {
		t.Fatalf("hosted API saw %d requests, want 1", len(calls))
	}
	got := calls[0]
	if got.Model != "claude-fable-5-2" {
		t.Errorf("hosted API saw model %q, want claude-fable-5-2", got.Model)
	}
	if got.AnthropicVersion != "2023-06-01" {
		t.Errorf("hosted API saw anthropic-version %q, want 2023-06-01", got.AnthropicVersion)
	}
	if got.XApiKey != "sk-ant-client-key" {
		t.Errorf("hosted API saw x-api-key %q, want the caller's key", got.XApiKey)
	}
	// The body must be the Messages body as written — including the
	// cache_control the translation deliberately drops, and without the
	// system message rewritten into the chat-completions shape.
	if !strings.Contains(got.Body, `"cache_control"`) {
		t.Errorf("hosted API received a translated body (no cache_control): %s", got.Body)
	}
	if strings.Contains(got.Body, `"role":"system"`) {
		t.Errorf("hosted API received a chat-completions system message: %s", got.Body)
	}

	// count_tokens takes the same fork: the local model is counted by the
	// translator, the Anthropic model is forwarded to the hosted API's
	// own count_tokens and its answer returned verbatim.
	localCTReq, _ := http.NewRequest(http.MethodPost, rt.URL+"/v1/messages/count_tokens",
		strings.NewReader(`{"model":"local-model","messages":[{"role":"user","content":"hello"}]}`))
	localCTResp, err := rt.Client().Do(localCTReq)
	if err != nil {
		t.Fatal(err)
	}
	localCT, _ := io.ReadAll(localCTResp.Body)
	localCTResp.Body.Close()
	if localCTResp.StatusCode != http.StatusOK ||
		!strings.Contains(string(localCT), "input_tokens") {
		t.Errorf("local count_tokens: %d %s", localCTResp.StatusCode, localCT)
	}
	if got := hosted.countTokenCalls(); len(got) != 0 {
		t.Fatalf("a local count_tokens leaked to the hosted API: %+v", got)
	}

	antCTReq, _ := http.NewRequest(http.MethodPost, rt.URL+"/v1/messages/count_tokens",
		strings.NewReader(`{"model":"claude-fable-5-2","messages":[{"role":"user","content":"hello"}]}`))
	antCTReq.Header.Set("Content-Type", "application/json")
	antCTReq.Header.Set("X-Api-Key", "sk-ant-user-key-2")
	antCTReq.Header.Set("Anthropic-Version", "2023-06-01")
	antCTResp, err := rt.Client().Do(antCTReq)
	if err != nil {
		t.Fatal(err)
	}
	antCT, _ := io.ReadAll(antCTResp.Body)
	antCTResp.Body.Close()
	cts := hosted.countTokenCalls()
	if len(cts) != 1 {
		t.Fatalf("hosted API saw %d count_tokens requests, want 1", len(cts))
	}
	if cts[0].XApiKey != "sk-ant-user-key-2" {
		t.Errorf("count_tokens forwarded with key %q, want the caller's", cts[0].XApiKey)
	}
	if !strings.Contains(cts[0].Body, `"hello"`) || strings.Contains(cts[0].Body, `"role":"system"`) {
		t.Errorf("count_tokens body not forwarded as written: %s", cts[0].Body)
	}
	// The hosted API answered {"input_tokens":42}; the client gets 42, not
	// the router's own byte estimate.
	if !strings.Contains(string(antCT), `"input_tokens":42`) {
		t.Errorf("count_tokens response was translated (or misrouted): %s", antCT)
	}
}

// A stream from the hosted API must arrive byte-shaped as the upstream sent
// it. The router relays the untranslated response; it does not assemble or
// re-emit it.
func TestMixedHostedModelStreamingPassesThrough(t *testing.T) {
	const sse = "event: message_start\n" +
		`data: {"type":"message_start","message":{"id":"msg_hosted","type":"message","role":"assistant","model":"claude-fable-5-2","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":9,"cache_read_input_tokens":0,"output_tokens":1}}}` + "\n\n" +
		"event: content_block_start\n" +
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}` + "\n\n" +
		"event: content_block_delta\n" +
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"sentinel-bytes"}}` + "\n\n" +
		"event: content_block_stop\n" +
		`data: {"type":"content_block_stop","index":0}` + "\n\n" +
		"event: message_delta\n" +
		`data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}` + "\n\n" +
		"event: message_stop\n" +
		`data: {"type":"message_stop"}` + "\n\n"

	hosted := newRecordingHostedAPI(t, []string{"claude-fable-5-2"})
	hosted.SSE = sse

	rt := startRouter(t, serve.Options{
		AutoModel: "off",
		Anthropic: &serve.AnthropicOptions{ModelMap: []string{"local=backend-model"}},
		Routes: []serve.Route{
			{Name: "anthropic", Patterns: "*", Endpoints: []string{hosted.URL},
				ForwardClientCredential: true, Passive: true},
		},
	})

	req, _ := http.NewRequest(http.MethodPost, rt.URL+"/v1/messages", strings.NewReader(
		`{"model":"claude-fable-5-2","max_tokens":20,"stream":true,
		  "messages":[{"role":"user","content":"stream please"}]}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Anthropic-Version", "2023-06-01")
	req.Header.Set("X-Api-Key", "sk-ant-client-key")
	resp, err := rt.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d: %s", resp.StatusCode, body)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("content type %q, want text/event-stream relayed verbatim", ct)
	}
	if string(body) != sse {
		t.Errorf("the relayed stream was reassembled or truncated\ngot  %q\nwant %q", body, sse)
	}
}

// 'discover => url': the route claims exactly the models the pool serves,
// listed by GET /v1/models, and the Messages translation covers exactly
// those models — the client never names a model the fleet does not serve,
// no model map required. Each upstream answers with a distinguishable
// message id, so "routed to the local pool" and "forwarded to Anthropic"
// never look alike regardless of when discovery lands.
func TestDiscoverRouteClaimsServedModels(t *testing.T) {
	fleet, _ := mockFleet(t, 2, mockvllm.SurfaceVLLM)
	hosted := newRecordingHostedAPI(t, []string{"claude-fable-5-2"})

	rt := startRouter(t, serve.Options{
		AutoModel: "off",
		Anthropic: &serve.AnthropicOptions{ThinkingKwargs: []string{}},
		Routes: []serve.Route{
			{Name: "local", DiscoverModels: true, Endpoints: fleet},
			{Name: "anthropic", Patterns: "*", Endpoints: []string{hosted.URL},
				ForwardClientCredential: true, Passive: true},
		},
	})
	defer rt.Close()

	// Discovery is asynchronous: until the pool's listing has been read the
	// route claims nothing. Wait for the fleet's own answer, which the mock
	// stamps with a msg_mock-* id; the hosted stand-in stamps msg_hosted.
	eventually(t, func() bool {
		local := messagesCall(t, context.Background(), rt, `{"model":"local-model","max_tokens":4,
		  "messages":[{"role":"user","content":"hi"}]}`, "")
		defer local.Body.Close()
		b, _ := io.ReadAll(local.Body)
		return local.StatusCode == http.StatusOK && strings.Contains(string(b), `mock-`)
	})
	// Polls before discovery lands legitimately fell through to the
	// catch-all (nothing else matched yet); discard them.
	hosted.reset()

	// The merged listing carries the fleet's id and Anthropic's.
	listReq, _ := http.NewRequest(http.MethodGet, rt.URL+"/v1/models", nil)
	listReq.Header.Set("X-Api-Key", "sk-ant-client-key")
	listResp, err := rt.Client().Do(listReq)
	if err != nil {
		t.Fatal(err)
	}
	listBody, _ := io.ReadAll(listResp.Body)
	listResp.Body.Close()
	var listing struct {
		Data []struct {
			ID   string `json:"id"`
			Pool string `json:"pool"`
		} `json:"data"`
	}
	if err := json.Unmarshal(listBody, &listing); err != nil {
		t.Fatalf("merged listing is not JSON: %v: %s", err, listBody)
	}
	ids := map[string]string{}
	for _, m := range listing.Data {
		ids[m.ID] = m.Pool
	}
	if got := ids["local-model"]; got != "local" {
		t.Errorf("merged models: local-model from pool %q, want local (listing %s)", got, listBody)
	}
	if got := ids["claude-fable-5-2"]; got != "anthropic" {
		t.Errorf("merged models: claude-fable-5-2 from pool %q, want anthropic", got)
	}

	// A Claude model stays native: the hosted API sees it untranslated,
	// with the caller's key; the fleet sees nothing of it.
	ant := messagesCall(t, context.Background(), rt, `{"model":"claude-fable-5-2","max_tokens":20,
	  "messages":[{"role":"user","content":"Hello"}]}`, "")
	antBody, _ := io.ReadAll(ant.Body)
	ant.Body.Close()
	if ant.StatusCode != http.StatusOK {
		t.Fatalf("claude model: status %d: %s", ant.StatusCode, antBody)
	}
	calls := hosted.messageCalls()
	if len(calls) != 1 || calls[0].Model != "claude-fable-5-2" {
		t.Fatalf("hosted API calls %+v, want exactly one for claude-fable-5-2", calls)
	}
}
