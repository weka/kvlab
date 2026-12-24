package cli

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"
)

func redactPair(t *testing.T, req, resp string) (redactedRequest, redactedResponse) {
	t.Helper()
	a, b := BuildRedactedPair([]byte(req), []byte(resp))
	if s := string(a) + string(b); strings.Contains(s, "PRIVATE") {
		t.Fatalf("content reached the redacted record: %s", s)
	}
	var q redactedRequest
	var r redactedResponse
	if err := json.Unmarshal(a, &q); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &r); err != nil {
		t.Fatal(err)
	}
	return q, r
}

const openAIChatReq = `{"model":"m","max_completion_tokens":50,"messages":[
{"role":"system","content":"PRIVATE"},{"role":"user","content":"PRIVATE"},
{"role":"assistant","content":null,"reasoning_content":"PRIVATE","tool_calls":[{"id":"call_1","type":"function","function":{"name":"PRIVATE","arguments":"{}"}}]},
{"role":"tool","tool_call_id":"call_1","content":"PRIVATE"}]}`

// Whole and streamed forms of one answer have to redact to the same record.
func TestRedactOpenAIChat(t *testing.T) {
	whole := `{"id":"c1","object":"chat.completion","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","content":null,"reasoning":"PRIVATE","tool_calls":[
{"id":"call_2","function":{"name":"PRIVATE","arguments":"{\"prompt\":\"PRIVATE\"}"}},{"id":"call_3","function":{"name":"other","arguments":"{}"}}]}}],
"usage":{"prompt_tokens":100,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":64}}}`
	stream := `data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","reasoning":"PRIV"}}]}

data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning":"ATE"}}]}

data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_2","function":{"name":"PRIVATE","arguments":"{\"prompt\":"}}]}}]}

data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"PRIVATE\"}"}}]}}]}

data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_3","function":{"name":"other","arguments":"{}"}}]}}]}

data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}

data: {"id":"c1","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":100,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":64}}}

data: [DONE]
`
	for name, body := range map[string]string{"whole": whole, "stream": stream} {
		t.Run(name, func(t *testing.T) {
			req, resp := redactPair(t, openAIChatReq, body)
			if u := resp.Usage; u == nil || u.InputTokens != 36 || u.CacheReadInputTokens != 64 || u.OutputTokens != 20 {
				t.Errorf("usage = %+v, want 36 uncached, 64 cached, 20 out", u)
			}
			if resp.MessageID != "c1" || resp.StopReason != "tool_calls" {
				t.Errorf("id %q stop %q", resp.MessageID, resp.StopReason)
			}
			if len(resp.OutputBlocks) != 3 {
				t.Fatalf("blocks = %+v, want thinking and two tool calls", resp.OutputBlocks)
			}
			th, a, b := resp.OutputBlocks[0], resp.OutputBlocks[1], resp.OutputBlocks[2]
			if th.Type != "thinking" || th.Bytes != 7 || a.ToolUseID != "call_2" ||
				a.PromptHash != sha256Short([]byte("PRIVATE")) || b.ToolUseID != "call_3" {
				t.Errorf("blocks = %+v", resp.OutputBlocks)
			}
			if req.MaxTokens != 50 || len(req.Messages) != 4 || req.Messages[1].SeedHash == "" {
				t.Fatalf("request = %+v", req)
			}
			call, result := req.Messages[2], req.Messages[3]
			if len(call.ToolUseIDs) != 1 || len(result.ToolResultIDs) != 1 ||
				call.ToolUseIDs[0] != result.ToolResultIDs[0] || result.BlockTypes[0] != "tool_result" {
				t.Errorf("a tool result must point at its call: %+v, %+v", call, result)
			}
			if req.Messages[1].Tokens == 0 {
				t.Error("server-reported usage must be spread over the request's messages")
			}
		})
	}
}

func TestRedactOpenAICompletionsAndResponses(t *testing.T) {
	req, resp := redactPair(t, `{"model":"m","max_tokens":8,"prompt":"PRIVATE"}`,
		`{"id":"t1","object":"text_completion","choices":[{"index":0,"text":"PRIVATE","finish_reason":"length"}],"usage":{"prompt_tokens":3,"completion_tokens":8}}`)
	if len(req.Messages) != 1 || resp.Usage.InputTokens != 3 || resp.StopReason != "length" || resp.OutputBlocks[0].Bytes != 7 {
		t.Errorf("completions: %+v / %+v", req, resp)
	}

	const obj = `{"id":"r1","object":"response","status":"completed","output":[
{"type":"reasoning","content":[{"type":"reasoning_text","text":"PRIVATE"}]},
{"type":"function_call","call_id":"call_9","name":"PRIVATE","arguments":"{}"},
{"type":"message","content":[{"type":"output_text","text":"PRIVATE"}]}],
"usage":{"input_tokens":30,"input_tokens_details":{"cached_tokens":10},"output_tokens":5}}`
	oneLine := strings.ReplaceAll(obj, "\n", "")
	for name, body := range map[string]string{"whole": obj,
		"stream": "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"PRIVATE\"}\n\n" +
			"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":" + oneLine + "}\n\n"} {
		t.Run(name, func(t *testing.T) {
			req, resp := redactPair(t, `{"model":"m","max_output_tokens":9,"instructions":"PRIVATE","input":[
{"role":"user","content":[{"type":"input_text","text":"PRIVATE"}]},
{"type":"function_call","call_id":"call_8","name":"PRIVATE","arguments":"{}"},
{"type":"function_call_output","call_id":"call_8","output":"PRIVATE"}]}`, body)
			if len(req.SystemBlocks) != 1 || len(req.Messages) != 3 || req.MaxTokens != 9 ||
				req.Messages[0].BlockTypes[0] != "text" || req.Messages[2].ToolResultIDs[0] != "call_8" {
				t.Errorf("request = %+v", req)
			}
			if resp.Usage == nil || resp.Usage.InputTokens != 20 || resp.Usage.CacheReadInputTokens != 10 ||
				resp.StopReason != "completed" || len(resp.OutputBlocks) != 3 || resp.OutputBlocks[1].ToolUseID != "call_9" {
				t.Errorf("response = %+v", resp)
			}
		})
	}
}

func TestCaptureSplitsByAPI(t *testing.T) {
	dir := t.TempDir()
	sink, err := newCaptureSink(captureRedacted, dir, "pod", true, 16)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range []struct{ user, path string }{
		{"alice", "/alice/v1/messages"}, {"", "/v1/messages/count_tokens"}, {"messages", "/messages/v1/chat/completions"},
		{"bob", "/bob/v1/completions"}, {"bob", "/bob/v1/responses"}, {"bob", "/bob/v1/models"}, {"", "/bob"},
	} {
		sink.offer(&captureRecord{User: r.user, Path: r.path})
	}
	sink.close()
	for api, want := range map[string]int{"anthropic": 2, "openai": 3, "other": 2} {
		files, _ := filepath.Glob(filepath.Join(dir, api, "router-*-pod.jsonl"))
		if len(files) != 1 {
			t.Fatalf("%s: files %v", api, files)
		}
		if n := countLines(t, files[0]); n != want {
			t.Errorf("%s: %d records, want %d", api, n, want)
		}
	}
	if stray, _ := filepath.Glob(filepath.Join(dir, "*.jsonl")); len(stray) != 0 {
		t.Errorf("records outside the API directories: %v", stray)
	}
}
