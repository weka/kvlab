package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/sashabaranov/go-openai/jsonschema"
	"github.com/weka/kvlab/llm/mockserver"
	"github.com/weka/kvlab/tools"
)

// These tests hold every wire protocol to the same conversation contract,
// through the public Chat interface against each protocol's scripted server:
//
//   - a failed call leaves the conversation exactly as it was, so retrying it
//     sends the same request again (never a second copy of the new turn);
//   - tool results reach the wire once, in the order the model issued the calls;
//   - a conversation snapshot restored into a fresh client continues the same
//     conversation.

// mockStep is one scripted server reply, independent of the wire protocol.
type mockStep struct {
	text  string
	calls []string // tool names; call IDs are assigned by the protocol harness
	fail  int      // HTTP status to fail with instead of replying
}

// protocolHarness runs one wire protocol's scripted server behind a Chat.
type protocolHarness struct {
	name string
	// start serves the script and returns a fresh client for it, the body of
	// the most recent request the server received, and a cleanup function.
	start func(t *testing.T, script []mockStep) (newChat func() Chat, lastBody func() []byte, stop func())
	// userTurns counts the user-authored turns in a request body.
	userTurns func(t *testing.T, body []byte) int
	// toolResults lists the tool-call IDs answered in a request body, in wire order.
	toolResults func(t *testing.T, body []byte) []string
}

func testConfig(baseURL string) LLMConfig {
	return LLMConfig{
		Model:                  "conformance-model",
		APIKey:                 "test-api-key",
		BaseURL:                baseURL,
		MaxTokens:              1024,
		StreamResponseCallback: func(string) {},
		StreamThinkingCallback: func(string) {},
	}
}

func decodeBody(t *testing.T, body []byte) map[string]interface{} {
	t.Helper()
	var m map[string]interface{}
	if err := json.Unmarshal(body, &m); err != nil {
		t.Fatalf("request body is not JSON: %v\n%s", err, body)
	}
	return m
}

func listOf(v interface{}) []interface{} {
	l, _ := v.([]interface{})
	return l
}

func mapOf(v interface{}) map[string]interface{} {
	m, _ := v.(map[string]interface{})
	return m
}

func conformanceHarnesses() []protocolHarness {
	return []protocolHarness{
		{
			name: "anthropic",
			start: func(t *testing.T, script []mockStep) (func() Chat, func() []byte, func()) {
				var turns []mockserver.MockTurn
				for i, s := range script {
					switch {
					case s.fail != 0:
						turns = append(turns, mockserver.MockTurn{Error: &mockserver.MockError{StatusCode: s.fail, Type: "api_error", Message: "scripted failure"}})
					default:
						turn := mockserver.MockTurn{Content: s.text}
						for j, name := range s.calls {
							turn.ToolCalls = append(turn.ToolCalls, mockserver.ToolCall{Name: name, Args: `{}`, ID: callID(i, j)})
						}
						turns = append(turns, turn)
					}
				}
				srv := mockserver.NewMockServer(turns)
				last := func() []byte {
					bodies := srv.GetReceivedBodies()
					if len(bodies) == 0 {
						return nil
					}
					return bodies[len(bodies)-1]
				}
				return func() Chat { return NewAnthropicLLMClient(testConfig(srv.URL)) }, last, srv.Close
			},
			userTurns: func(t *testing.T, body []byte) int {
				n := 0
				for _, m := range listOf(decodeBody(t, body)["messages"]) {
					if mapOf(m)["role"] != "user" {
						continue
					}
					for _, b := range listOf(mapOf(m)["content"]) {
						if mapOf(b)["type"] == "text" {
							n++
							break
						}
					}
				}
				return n
			},
			toolResults: func(t *testing.T, body []byte) []string {
				var ids []string
				for _, m := range listOf(decodeBody(t, body)["messages"]) {
					for _, b := range listOf(mapOf(m)["content"]) {
						if mapOf(b)["type"] == "tool_result" {
							ids = append(ids, mapOf(b)["tool_use_id"].(string))
						}
					}
				}
				return ids
			},
		},
		{
			name: "openai-chat",
			start: func(t *testing.T, script []mockStep) (func() Chat, func() []byte, func()) {
				var turns []mockserver.OpenAIMockTurn
				for i, s := range script {
					switch {
					case s.fail != 0:
						turns = append(turns, mockserver.OpenAIMockTurn{Error: &mockserver.OpenAIMockError{StatusCode: s.fail, Message: "scripted failure"}})
					default:
						turn := mockserver.OpenAIMockTurn{Content: s.text}
						for j, name := range s.calls {
							turn.ToolCalls = append(turn.ToolCalls, mockserver.OpenAIToolCall{Name: name, Args: `{}`, ID: callID(i, j)})
						}
						turns = append(turns, turn)
					}
				}
				srv := mockserver.NewOpenAIMockServer(turns)
				return func() Chat { return NewOpenAiLLMClient(testConfig(srv.BaseURL)) }, srv.LastRequestBytes, srv.Close
			},
			userTurns: func(t *testing.T, body []byte) int {
				n := 0
				for _, m := range listOf(decodeBody(t, body)["messages"]) {
					if mapOf(m)["role"] == "user" {
						n++
					}
				}
				return n
			},
			toolResults: func(t *testing.T, body []byte) []string {
				var ids []string
				for _, m := range listOf(decodeBody(t, body)["messages"]) {
					if mapOf(m)["role"] == "tool" {
						ids = append(ids, mapOf(m)["tool_call_id"].(string))
					}
				}
				return ids
			},
		},
		{
			name: "openai-responses",
			start: func(t *testing.T, script []mockStep) (func() Chat, func() []byte, func()) {
				var turns []mockserver.OpenAIResponsesMockTurn
				for i, s := range script {
					switch {
					case s.fail != 0:
						turns = append(turns, mockserver.OpenAIResponsesMockTurn{Error: &mockserver.OpenAIResponsesMockError{StatusCode: s.fail, Message: "scripted failure"}})
					default:
						turn := mockserver.OpenAIResponsesMockTurn{Content: s.text}
						for j, name := range s.calls {
							turn.ToolCalls = append(turn.ToolCalls, mockserver.OpenAIResponsesToolCall{Name: name, Args: `{}`, ID: callID(i, j)})
						}
						turns = append(turns, turn)
					}
				}
				srv := mockserver.NewOpenAIResponsesMockServer(turns)
				return func() Chat { return NewOpenAiResponsesLLMClient(testConfig(srv.BaseURL)) }, srv.LastRequestBytes, srv.Close
			},
			userTurns: func(t *testing.T, body []byte) int {
				n := 0
				for _, item := range listOf(decodeBody(t, body)["input"]) {
					if mapOf(item)["role"] == "user" {
						n++
					}
				}
				return n
			},
			toolResults: func(t *testing.T, body []byte) []string {
				var ids []string
				for _, item := range listOf(decodeBody(t, body)["input"]) {
					if mapOf(item)["type"] == "function_call_output" {
						ids = append(ids, mapOf(item)["call_id"].(string))
					}
				}
				return ids
			},
		},
		{
			name: "gemini",
			start: func(t *testing.T, script []mockStep) (func() Chat, func() []byte, func()) {
				var turns []mockserver.GeminiMockTurn
				for _, s := range script {
					switch {
					case s.fail != 0:
						turns = append(turns, mockserver.GeminiMockTurn{Error: &mockserver.GeminiMockError{StatusCode: s.fail, Message: "scripted failure"}})
					default:
						turn := mockserver.GeminiMockTurn{Content: s.text}
						for _, name := range s.calls {
							turn.ToolCalls = append(turn.ToolCalls, mockserver.GeminiToolCall{Name: name, Args: map[string]interface{}{}})
						}
						turns = append(turns, turn)
					}
				}
				srv := mockserver.NewGeminiMockServer(turns)
				return func() Chat { return NewGeminiLLMClient(testConfig(srv.BaseURL)) }, srv.LastRequestBytes, srv.Close
			},
			userTurns: func(t *testing.T, body []byte) int {
				n := 0
				for _, c := range listOf(decodeBody(t, body)["contents"]) {
					if mapOf(c)["role"] != "user" {
						continue
					}
					for _, p := range listOf(mapOf(c)["parts"]) {
						if _, ok := mapOf(p)["text"]; ok {
							n++
							break
						}
					}
				}
				return n
			},
			toolResults: func(t *testing.T, body []byte) []string {
				// Gemini answers a call by function name, not ID; report the names.
				var names []string
				for _, c := range listOf(decodeBody(t, body)["contents"]) {
					for _, p := range listOf(mapOf(c)["parts"]) {
						if fr := mapOf(mapOf(p)["functionResponse"]); fr != nil {
							names = append(names, fr["name"].(string))
						}
					}
				}
				return names
			},
		},
	}
}

func callID(step, idx int) string {
	return "call_s" + string(rune('0'+step)) + "_" + string(rune('0'+idx))
}

func twoToolSet() *tools.ToolSet {
	return &tools.ToolSet{Tools: map[string]*tools.Tool{
		"alpha": {Name: "alpha", Description: "a", Properties: map[string]jsonschema.Definition{}},
		"beta":  {Name: "beta", Description: "b", Properties: map[string]jsonschema.Definition{}},
	}}
}

// A failed Request must not leave its user turn behind: the retry carries the
// new turn exactly once.
func TestConformance_FailedRequestRetrySendsTurnOnce(t *testing.T) {
	for _, h := range conformanceHarnesses() {
		t.Run(h.name, func(t *testing.T) {
			newChat, last, stop := h.start(t, []mockStep{
				{text: "first answer"},
				{fail: 503},
				{fail: 503},
				{text: "second answer"},
			})
			defer stop()
			chat := newChat()
			ctx := context.Background()

			if _, err := chat.Request(ctx, TextParts("one"), nil); err != nil {
				t.Fatalf("first request: %v", err)
			}
			for i := 0; i < 2; i++ {
				if _, err := chat.Request(ctx, TextParts("two"), nil); err == nil {
					t.Fatalf("attempt %d: expected scripted failure", i)
				}
			}
			if _, err := chat.Request(ctx, TextParts("two"), nil); err != nil {
				t.Fatalf("retry: %v", err)
			}
			want := 2
			if h.name == "openai-responses" {
				want = 1 // chained on the previous response: only the new turn is sent
			}
			if got := h.userTurns(t, last()); got != want {
				t.Fatalf("retry sent %d user turns, want %d:\n%s", got, want, last())
			}
		})
	}
}

// Tool results delivered through SetPendingToolResults must survive a failed
// call (the retry still carries them) and go out once, in call order.
func TestConformance_PendingToolResultsSurviveFailure(t *testing.T) {
	for _, h := range conformanceHarnesses() {
		t.Run(h.name, func(t *testing.T) {
			newChat, last, stop := h.start(t, []mockStep{
				{calls: []string{"beta", "alpha"}},
				{fail: 500},
				{text: "done"},
			})
			defer stop()
			chat := newChat()
			ctx := context.Background()
			ts := twoToolSet()

			resp, err := chat.Request(ctx, TextParts("go"), ts)
			if err != nil {
				t.Fatalf("first request: %v", err)
			}
			if len(resp.ToolCalls) != 2 {
				t.Fatalf("expected 2 tool calls, got %d", len(resp.ToolCalls))
			}
			results := map[string]string{
				resp.ToolCalls[0].CallId: "r0",
				resp.ToolCalls[1].CallId: "r1",
			}
			chat.SetPendingToolResults(results)
			if _, err := chat.Request(ctx, TextParts("and also this"), ts); err == nil {
				t.Fatal("expected scripted failure")
			}
			if _, err := chat.Request(ctx, TextParts("and also this"), ts); err != nil {
				t.Fatalf("retry: %v", err)
			}
			got := h.toolResults(t, last())
			want := []string{resp.ToolCalls[0].CallId, resp.ToolCalls[1].CallId}
			if h.name == "gemini" {
				want = []string{"beta", "alpha"}
			}
			if len(got) != len(want) || got[0] != want[0] || got[1] != want[1] {
				t.Fatalf("tool results on the wire = %v, want %v:\n%s", got, want, last())
			}
		})
	}
}

// Respond carries tool results once, in the order the model issued the calls,
// however often it is retried.
func TestConformance_RespondRetryKeepsCallOrder(t *testing.T) {
	for _, h := range conformanceHarnesses() {
		t.Run(h.name, func(t *testing.T) {
			newChat, last, stop := h.start(t, []mockStep{
				{calls: []string{"beta", "alpha"}},
				{fail: 502},
				{text: "done"},
			})
			defer stop()
			chat := newChat()
			ctx := context.Background()
			ts := twoToolSet()

			resp, err := chat.Request(ctx, TextParts("go"), ts)
			if err != nil {
				t.Fatalf("first request: %v", err)
			}
			results := map[string]string{
				resp.ToolCalls[0].CallId: "r0",
				resp.ToolCalls[1].CallId: "r1",
			}
			if _, err := chat.Respond(ctx, results, nil, ts); err == nil {
				t.Fatal("expected scripted failure")
			}
			if _, err := chat.Respond(ctx, results, nil, ts); err != nil {
				t.Fatalf("retry: %v", err)
			}
			got := h.toolResults(t, last())
			want := []string{resp.ToolCalls[0].CallId, resp.ToolCalls[1].CallId}
			if h.name == "gemini" {
				want = []string{"beta", "alpha"}
			}
			if len(got) != len(want) || got[0] != want[0] || got[1] != want[1] {
				t.Fatalf("tool results on the wire = %v, want %v:\n%s", got, want, last())
			}
		})
	}
}

// runToolLoop drives one tool round trip and leaves the conversation at an
// assistant text turn: user → tool calls → tool results → answer.
func runToolLoop(t *testing.T, chat Chat) *Response {
	t.Helper()
	ctx := context.Background()
	ts := twoToolSet()
	chat.SetSystemBlocks([]SystemBlock{
		{ID: "stable", Content: "You are a test assistant.", Cache: true},
		{ID: "volatile", Content: "Session notes.", Cache: false},
	})
	resp, err := chat.Request(ctx, TextParts("start"), ts)
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	results := map[string]string{}
	for i, tc := range resp.ToolCalls {
		results[tc.CallId] = "result " + string(rune('A'+i))
	}
	resp, err = chat.Respond(ctx, results, nil, ts)
	if err != nil {
		t.Fatalf("respond: %v", err)
	}
	return resp
}

// A snapshot restored into a fresh client continues the conversation exactly
// as the original client would: the next request is byte-identical.
func TestConformance_SnapshotRestoreContinuesConversation(t *testing.T) {
	for _, h := range conformanceHarnesses() {
		t.Run(h.name, func(t *testing.T) {
			newChat, last, stop := h.start(t, []mockStep{
				{calls: []string{"beta", "alpha"}},
				{text: "answer"},
				{text: "original continues"},
				{text: "restored continues"},
			})
			defer stop()
			ctx := context.Background()

			original := newChat()
			runToolLoop(t, original)
			snapshot := original.(ConversationHolder).Conversation()

			// The snapshot survives a JSON round trip, as it would through storage.
			stored, err := json.Marshal(snapshot)
			if err != nil {
				t.Fatal(err)
			}
			var loaded Conversation
			if err := json.Unmarshal(stored, &loaded); err != nil {
				t.Fatal(err)
			}

			if _, err := original.Request(ctx, TextParts("next"), twoToolSet()); err != nil {
				t.Fatalf("original next: %v", err)
			}
			want := string(last())
			if want == "" {
				t.Fatal("server captured no request body")
			}

			restored := newChat()
			restored.(ConversationHolder).RestoreConversation(loaded)
			if _, err := restored.Request(ctx, TextParts("next"), twoToolSet()); err != nil {
				t.Fatalf("restored next: %v", err)
			}
			if got := string(last()); got != want {
				t.Fatalf("restored client sent a different request:\n got: %s\nwant: %s", got, want)
			}
		})
	}
}

// Legacy recovery state (the last raw request and response) rebuilds a
// conversation whose next request matches the original client's.
func TestConformance_LegacyRecoveryContinuesConversation(t *testing.T) {
	for _, h := range conformanceHarnesses() {
		if h.name == "openai-responses" {
			continue // its raw state holds only the chained delta: nothing to rebuild
		}
		t.Run(h.name, func(t *testing.T) {
			newChat, last, stop := h.start(t, []mockStep{
				{calls: []string{"beta", "alpha"}},
				{text: "answer"},
				{text: "original continues"},
				{text: "recovered continues"},
			})
			defer stop()
			ctx := context.Background()

			original := newChat()
			resp := runToolLoop(t, original)
			state := NewProviderRecoveryState(h.name, string(clientTypeOf(original)), "conformance-model", resp.RawRequestJSON, resp.RawResponseJSON)

			if _, err := original.Request(ctx, TextParts("next"), twoToolSet()); err != nil {
				t.Fatalf("original next: %v", err)
			}
			want := string(last())
			if want == "" {
				t.Fatal("server captured no request body")
			}

			recovered := newChat()
			if err := RecoverProviderHistory(ctx, recovered, state); err != nil {
				t.Fatalf("recover: %v", err)
			}
			if _, err := recovered.Request(ctx, TextParts("next"), twoToolSet()); err != nil {
				t.Fatalf("recovered next: %v", err)
			}
			if got := string(last()); got != want {
				t.Fatalf("recovered client sent a different request:\n got: %s\nwant: %s", got, want)
			}
		})
	}
}

func clientTypeOf(chat Chat) ClientType {
	switch chat.(type) {
	case *AnthropicLLMClient:
		return ClientTypeAnthropic
	case *OpenAiChat:
		return ClientTypeOpenAI
	case *OpenAiResponsesChat:
		return ClientTypeOpenAIResponses
	case *GeminiLLMClient:
		return ClientTypeGeminiNative
	}
	return ""
}

// A stream cut off before its end-of-response marker fails the call and
// commits nothing, however much text already streamed.
func TestConformance_TruncatedStreamIsNotCommitted(t *testing.T) {
	cases := []struct {
		name  string
		proto wireProtocol
		body  string
	}{
		{"anthropic", anthropicProtocol{}, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{}}}\n\n" +
			"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\"}}\n\n" +
			"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"partial\"}}\n\n"},
		{"openai-chat", openaiChatProtocol{}, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"}}]}\n\n"},
		{"openai-responses", openaiResponsesProtocol{}, "data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n"},
		{"gemini", geminiProtocol{}, `[{"candidates":[{"content":{"role":"model","parts":[{"text":"partial"}]}}]}`},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var streamed string
			_, _, err := c.proto.readResponse(context.Background(), strings.NewReader(c.body), streamSink{text: func(s string) { streamed += s }})
			if !errors.Is(err, ErrIncompleteStream) {
				t.Fatalf("err = %v, want ErrIncompleteStream", err)
			}
			if streamed != "partial" {
				t.Errorf("streamed %q before the cut, want %q", streamed, "partial")
			}
		})
	}
}

// Recovery state carrying the conversation restores into a client of any
// protocol: a session can resume on a different provider, and OpenAI Responses
// sessions, whose raw state cannot be rebuilt, resume too.
func TestConformance_ConversationStateRecoversAcrossProtocols(t *testing.T) {
	harnesses := conformanceHarnesses()
	for _, from := range harnesses {
		for _, to := range harnesses {
			t.Run(from.name+"->"+to.name, func(t *testing.T) {
				newFrom, _, stopFrom := from.start(t, []mockStep{{calls: []string{"beta", "alpha"}}, {text: "answer"}})
				defer stopFrom()
				newTo, last, stopTo := to.start(t, []mockStep{{text: "resumed"}})
				defer stopTo()
				ctx := context.Background()

				original := newFrom()
				resp := runToolLoop(t, original)
				state := NewProviderRecoveryState(from.name, string(clientTypeOf(original)), "m", resp.RawRequestJSON, resp.RawResponseJSON).WithConversation(original)
				stored, err := state.ToJSON()
				if err != nil {
					t.Fatal(err)
				}
				loaded, err := FromJSON(stored)
				if err != nil {
					t.Fatal(err)
				}

				resumed := newTo()
				if err := RecoverProviderHistory(ctx, resumed, loaded); err != nil {
					t.Fatalf("recover: %v", err)
				}
				if _, err := resumed.Request(ctx, TextParts("next"), twoToolSet()); err != nil {
					t.Fatalf("resumed request: %v", err)
				}
				// The resumed request carries the whole history: both tool
				// results and both user turns (a protocol that chains on its
				// own server-side state sends only the new turn).
				body := last()
				wantResults, wantUsers := 2, 2
				if to.name == "openai-responses" && from.name == "openai-responses" {
					wantResults, wantUsers = 0, 1
				}
				if got := len(to.toolResults(t, body)); got != wantResults {
					t.Errorf("tool results in resumed request = %d, want %d:\n%s", got, wantResults, body)
				}
				if got := to.userTurns(t, body); got != wantUsers {
					t.Errorf("user turns in resumed request = %d, want %d:\n%s", got, wantUsers, body)
				}
			})
		}
	}
}

// Whatever the server sent as the model's output goes back on later requests
// exactly as received: block order, key order and argument key order.
func TestConformance_ServerOutputIsReplayedVerbatim(t *testing.T) {
	cases := []struct {
		name   string
		proto  wireProtocol
		stream string
		want   []string // compact JSON the next request must contain verbatim
	}{
		{
			name:  "anthropic",
			proto: anthropicProtocol{config: LLMConfig{Model: "m", MaxTokens: 10}},
			stream: "data: {\"type\":\"message_start\",\"message\":{\"usage\":{}}}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"text\":\"\",\"type\":\"text\"}}\n\n" +
				"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n" +
				"data: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"name\":\"f\",\"id\":\"t1\",\"input\":{}}}\n\n" +
				"data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"z\\\":1,\\\"a\\\":2}\"}}\n\n" +
				"data: {\"type\":\"content_block_stop\",\"index\":1}\n\n" +
				"data: {\"type\":\"message_stop\"}\n\n",
			want: []string{`{"text":"hi","type":"text"}`, `{"type":"tool_use","name":"f","id":"t1","input":{"z":1,"a":2}}`},
		},
		{
			name:   "gemini",
			proto:  geminiProtocol{config: LLMConfig{Model: "m"}},
			stream: `[{"candidates":[{"content":{"role":"model","parts":[{"text":"he"}]}}]},{"candidates":[{"content":{"role":"model","parts":[{"text":"llo","thoughtSignature":"s1"},{"thoughtSignature":"s2","functionCall":{"args":{"z":1,"a":2},"name":"f"}}]}}]}]`,
			// A fragment carrying a signature is never merged with another part.
			want: []string{`{"text":"he"},{"text":"llo","thoughtSignature":"s1"},{"thoughtSignature":"s2","functionCall":{"args":{"z":1,"a":2},"name":"f"}}`},
		},
		{
			name:  "openai-responses",
			proto: openaiResponsesProtocol{config: LLMConfig{Model: "m"}},
			stream: "data: {\"type\":\"response.completed\",\"response\":{\"output\":[" +
				`{"type":"reasoning","id":"rs_1","summary":[]},` +
				`{"type":"function_call","status":"completed","name":"f","call_id":"c1","arguments":"{\"z\":1,\"a\":2}","id":"fc_1"}` +
				"]}}\n\n",
			want: []string{`{"type":"reasoning","id":"rs_1","summary":[]}`, `{"type":"function_call","status":"completed","name":"f","call_id":"c1","arguments":"{\"z\":1,\"a\":2}","id":"fc_1"}`},
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			ctx := context.Background()
			turn, _, err := c.proto.readResponse(ctx, strings.NewReader(c.stream), streamSink{})
			if err != nil {
				t.Fatalf("read: %v", err)
			}
			conv := Conversation{Turns: []Turn{
				{Role: RoleUser, Blocks: []Block{{Type: BlockText, Text: "go"}}},
				*turn,
				{Role: RoleUser, Blocks: []Block{{Type: BlockToolResult, ToolCallID: turn.Blocks[len(turn.Blocks)-1].ToolCallID, Text: "r"}}},
			}}
			_, body, err := c.proto.newRequest(ctx, &conv, nil)
			if err != nil {
				t.Fatalf("render: %v", err)
			}
			var compact bytes.Buffer
			if err := json.Compact(&compact, body); err != nil {
				t.Fatal(err)
			}
			for _, w := range c.want {
				if !strings.Contains(compact.String(), w) {
					t.Errorf("next request does not carry %s verbatim:\n%s", w, compact.String())
				}
			}
		})
	}
}
