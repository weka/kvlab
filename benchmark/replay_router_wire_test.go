package benchmark

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/weka/kvlab/llm"
)

// The run stamp opens the system prompt on both wire formats, and is absent
// without a run id.
func TestRunStampLeadsThePrompt(t *testing.T) {
	const stamp = "<ignore>RUN_GUID: test-run-id</ignore>"
	for _, blocks := range [][]RouterReplaySystemBlock{nil, {{Hash: "h1", Bytes: 250, CacheControl: "ephemeral"}, {Hash: "h2", Bytes: 300}}} {
		req := RouterReplayRequest{SystemBlocks: blocks}
		for _, runID := range []string{"test-run-id", ""} {
			anthropic := wireBody(t, req, "anthropic", runID)["system"].([]interface{})
			openai := wireBody(t, req, "openai", runID)["messages"].([]interface{})
			if len(anthropic) != 1+len(blocks) {
				t.Errorf("%d system blocks, want the instruction and %d", len(anthropic), len(blocks))
			}
			lead := anthropic[0].(map[string]interface{})
			if _, ok := lead["cache_control"]; ok {
				t.Error("the lead block must not have cache_control")
			}
			for api, text := range map[string]string{"anthropic": lead["text"].(string), "openai": openai[0].(map[string]interface{})["content"].(string)} {
				if strings.HasPrefix(text, stamp) != (runID != "") {
					t.Errorf("%s, run id %q: the prompt opens with %.60q", api, runID, text)
				}
			}
		}
	}
}

// The estimator's text is all of what is sent, in order.
func TestCanonicalIsTheWholePrompt(t *testing.T) {
	req := RouterReplayRequest{
		SystemBlocks: []RouterReplaySystemBlock{{Hash: "sys1", Bytes: 1000}},
		Tools:        &RouterReplayToolsSpec{Hash: "tools1", Bytes: 1500, Count: 2},
		Messages:     []RouterReplayMessage{userText("msg1", 1000)},
	}
	p := soloPrompt(req)
	pieces := []string{p.system[0].text, p.system[1].text, p.tools[0], p.tools[1]}
	for _, m := range p.msgs {
		pieces = append(pieces, m.text)
	}
	if got := p.canonical(); got != strings.Join(pieces, "") || len(got) != p.textBytes() {
		t.Errorf("canonical is %d bytes, textBytes says %d", len(got), p.textBytes())
	}
}

// TestEffectiveSystemBlocksSkipsHeader verifies the per-request <200B header
// block (SystemBlocks[0]) is dropped from the wire body and the cache estimator,
// while the shared system blocks behind it are preserved. This is the replay
// hit-rate fix: the unique-per-request header poisons vLLM's sequential prefix
// cache; dropping it lets the GPU/weka cache key on the stable shared prompt.
func TestEffectiveSystemBlocksSkipsHeader(t *testing.T) {
	// effectiveSystemBlocks unit behavior.
	cases := []struct {
		name string
		in   []RouterReplaySystemBlock
		want int
	}{
		{"drops <200B block0", []RouterReplaySystemBlock{{Hash: "hdr", Bytes: 106}, {Hash: "sys1", Bytes: 5000}, {Hash: "sys2", Bytes: 3000}}, 2},
		{"keeps >=200B block0", []RouterReplaySystemBlock{{Hash: "sys0", Bytes: 5000}, {Hash: "sys1", Bytes: 3000}}, 2},
		{"single small block dropped", []RouterReplaySystemBlock{{Hash: "hdr", Bytes: 106}}, 0},
		{"empty", nil, 0},
	}
	for _, c := range cases {
		if got := len(effectiveSystemBlocks(c.in)); got != c.want {
			t.Errorf("%s: effectiveSystemBlocks len = %d, want %d", c.name, got, c.want)
		}
	}

	// On the wire: requests that differ in their header alone send the same body.
	var bodies [2]string
	for i, header := range []string{"one", "another"} {
		req := RouterReplayRequest{SystemBlocks: []RouterReplaySystemBlock{{Hash: header, Bytes: 106}, {Hash: "shared-sys1", Bytes: 5000}}}
		bodies[i] = string(wireBytes(t, req, "openai", "", replaySizing{}))
	}
	if bodies[0] != bodies[1] {
		t.Error("the per-request header reaches the body")
	}
}

// TestPickMaxTokensOutputRatio verifies --replay-output-ratio retargeting:
// when outputRatio > 0 and InputTokens is known, max_tokens is retargeted to
// round(InputTokens * outputRatio), overriding the recorded output_tokens.
// With outputRatio == 0, the original output_tokens/max_tokens precedence is
// unchanged.
func TestPickMaxTokensOutputRatio(t *testing.T) {
	cases := []struct {
		name        string
		req         RouterReplayRequest
		outputRatio float64
		want        int
	}{
		{
			name:        "ratio retargets above original output_tokens",
			req:         RouterReplayRequest{InputTokens: 1000, OutputTokens: 20},
			outputRatio: 0.5,
			want:        500,
		},
		{
			name:        "ratio zero falls back to original output_tokens",
			req:         RouterReplayRequest{InputTokens: 1000, OutputTokens: 20},
			outputRatio: 0,
			want:        20,
		},
		{
			name:        "ratio rounds to nearest",
			req:         RouterReplayRequest{InputTokens: 999},
			outputRatio: 0.3333,
			want:        333, // round(999*0.3333) = round(332.9667) = 333
		},
		{
			name:        "ratio floors at 1, never 0",
			req:         RouterReplayRequest{InputTokens: 1},
			outputRatio: 0.1,
			want:        1, // round(1*0.1) = round(0.1) = 0, floored to 1
		},
		{
			name:        "ratio set but InputTokens unknown falls back",
			req:         RouterReplayRequest{OutputTokens: 42},
			outputRatio: 0.5,
			want:        42,
		},
		{
			name:        "ratio sizes off full input (gross), cache_read ignored",
			req:         RouterReplayRequest{InputTokens: 2000, CacheReadTokens: 1500, OutputTokens: 10},
			outputRatio: 0.5,
			want:        1000, // round(2000 * 0.5); full prompt (gross) basis
		},
		{
			name:        "no ratio, no output_tokens, falls back to max_tokens",
			req:         RouterReplayRequest{MaxTokens: 77},
			outputRatio: 0,
			want:        77,
		},
		{
			name:        "no ratio, nothing set, guard of 1",
			req:         RouterReplayRequest{},
			outputRatio: 0,
			want:        1,
		},
	}
	for _, c := range cases {
		if got := pickMaxTokens(c.req, c.outputRatio, 0); got != c.want {
			t.Errorf("%s: pickMaxTokens() = %d, want %d", c.name, got, c.want)
		}
	}
}

// ignore_eos is all that forcing the output volume changes in a request, and
// Anthropic has no such field.
func TestForceVolumeSetsIgnoreEOS(t *testing.T) {
	req := RouterReplayRequest{OutputTokens: 100, Messages: []RouterReplayMessage{userText("u", 3000)}}
	for _, api := range []string{"openai", "openai_sglang", "anthropic"} {
		var bodies [2]map[string]interface{}
		for i, force := range []bool{false, true} {
			b, err := buildGraphBody(soloPrompt(req), req, api, "m", "", 100, force, "", "")
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(b, &bodies[i]); err != nil {
				t.Fatal(err)
			}
		}
		if _, ok := bodies[0]["ignore_eos"]; ok || (bodies[1]["ignore_eos"] == true) != (api != "anthropic") {
			t.Errorf("%s: ignore_eos = %v unforced, %v forced", api, bodies[0]["ignore_eos"], bodies[1]["ignore_eos"])
		}
		delete(bodies[1], "ignore_eos")
		if !reflect.DeepEqual(bodies[0], bodies[1]) {
			t.Errorf("%s: forcing the volume changed more than ignore_eos", api)
		}
	}
}

// TestReasoningEffortAndThinkingOnTheWire verifies
// reasoning_effort's tri-state handling and thinking's plain passthrough (see
// replayPoster.reasoningEffort and thinking): reasoning_effort defaults to an explicit "none" when the model
// spec doesn't set it (some servers otherwise default to a high effort that
// skews replay content and timing), "omit" reproduces the pre-existing
// behavior of sending no key at all, and any other value is forwarded
// verbatim. thinking has no default — absent unless the spec sets it.
func TestReasoningEffortAndThinkingOnTheWire(t *testing.T) {
	req := RouterReplayRequest{InputTokens: 100}

	cases := []struct {
		name            string
		reasoningEffort string
		thinking        string
		wantEffort      *string // nil = key absent
		wantThinking    *string // nil = key absent
	}{
		{name: "unset defaults to none", reasoningEffort: "", thinking: "", wantEffort: strPtr("none"), wantThinking: nil},
		{name: "low forwarded verbatim", reasoningEffort: "low", thinking: "", wantEffort: strPtr("low"), wantThinking: nil},
		{name: "omit drops the key", reasoningEffort: "omit", thinking: "", wantEffort: nil, wantThinking: nil},
		{name: "thinking forwarded when set", reasoningEffort: "", thinking: "on", wantEffort: strPtr("none"), wantThinking: strPtr("on")},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			body, err := buildGraphBody(soloPrompt(req), req, "openai", "model", "", 1, false, c.reasoningEffort, c.thinking)
			if err != nil {
				t.Fatalf("build: %v", err)
			}
			var parsed map[string]interface{}
			if err := json.Unmarshal(body, &parsed); err != nil {
				t.Fatalf("unmarshal: %v", err)
			}
			got, ok := parsed["reasoning_effort"]
			if c.wantEffort == nil {
				if ok {
					t.Errorf("reasoning_effort present = %v, want absent", got)
				}
			} else if !ok || got != *c.wantEffort {
				t.Errorf("reasoning_effort = %v (present=%v), want %q", got, ok, *c.wantEffort)
			}
			got, ok = parsed["thinking"]
			if c.wantThinking == nil {
				if ok {
					t.Errorf("thinking present = %v, want absent", got)
				}
			} else if !ok || got != *c.wantThinking {
				t.Errorf("thinking = %v (present=%v), want %q", got, ok, *c.wantThinking)
			}
		})
	}
}

func strPtr(s string) *string { return &s }

// TestPickMaxTokensFloor pins --replay-min-output-tokens: it raises a budget
// that would otherwise be too small for a model to finish reasoning and then
// answer, and never lowers one that is already larger.
func TestPickMaxTokensFloor(t *testing.T) {
	req := RouterReplayRequest{InputTokens: 4000, OutputTokens: 19}

	if got := pickMaxTokens(req, 0, 0); got != 19 {
		t.Errorf("floor off: pickMaxTokens() = %d, want the recorded 19", got)
	}

	if got := pickMaxTokens(req, 0, 512); got != 512 {
		t.Errorf("floor on: pickMaxTokens() = %d, want 512", got)
	}

	// A budget already above the floor is untouched.
	big := RouterReplayRequest{InputTokens: 4000, OutputTokens: 4096}
	if got := pickMaxTokens(big, 0, 512); got != 4096 {
		t.Errorf("floor must not lower a larger budget: got %d, want 4096", got)
	}

	// The floor also applies over --replay-output-ratio, which scales with
	// input and so still yields tiny budgets on short turns.
	short := RouterReplayRequest{InputTokens: 100}
	if got := pickMaxTokens(short, 0.02, 512); got != 512 {
		t.Errorf("floor over ratio: got %d, want 512", got)
	}
}

// The output budget a poster settles on, ratio and floor included, is the
// max_tokens it sends, and the query asks for an answer that fits it.
func TestOutputBudgetReachesTheWire(t *testing.T) {
	var body []byte
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ = io.ReadAll(r.Body)
	}))
	defer ts.Close()
	for _, api := range []string{"openai", "anthropic"} {
		for _, c := range []struct {
			ratio float64
			floor int
			want  int
		}{{0, 0, 19}, {0.25, 0, 1000}, {0, 512, 512}} {
			p, err := newReplayPoster(fmt.Sprintf("dynamic/%s,type=%s,model=m", ts.URL, api), llm.APIKeys{OpenAI: "k", Anthropic: "k"}, "", "", false, 0, 0, 0, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			p.outputRatio, p.minOutputTokens = c.ratio, c.floor
			req := RouterReplayRequest{InputTokens: 4000, OutputTokens: 19, Messages: []RouterReplayMessage{userText("u", 40_000)}}
			p.do(context.Background(), req, 1, "s", "i", 1, &autoState{stream: newCompletionStream(200)})
			var sent struct {
				MaxTokens int `json:"max_tokens"`
			}
			if err := json.Unmarshal(body, &sent); err != nil {
				t.Fatal(err)
			}
			query := newGraphSession().prompt(req, "", replaySizing{}, c.want).query
			if sent.MaxTokens != c.want || !strings.Contains(string(body), query) {
				t.Errorf("%s, ratio %v, floor %d: max_tokens = %d, want %d and its query", api, c.ratio, c.floor, sent.MaxTokens, c.want)
			}
		}
	}
}

// The run stamp must ALSO ride inside the tool list: chat templates such as
// DeepSeek-V4's render tool schemas before the first system message, which
// otherwise leaves the whole (run-independent) tool section as a KV prefix
// shared across runs. Both wire formats put the marker at index 0 and drop
// it when there is no run id.
func TestRunGUIDStampToolPrependedWhenToolsPresent(t *testing.T) {
	req := RouterReplayRequest{
		SystemBlocks: []RouterReplaySystemBlock{{Hash: "hash-1", Bytes: 250}},
		Tools:        &RouterReplayToolsSpec{Hash: "tools-1", Count: 3, Bytes: 900},
	}
	wantDesc := "<ignore>RUN_GUID: test-run-id</ignore> Marker only. Never call this tool."

	// Anthropic shape.
	parsed := wireBody(t, req, "anthropic", "test-run-id")
	tools := parsed["tools"].([]interface{})
	if len(tools) != 4 {
		t.Fatalf("anthropic: expected marker + 3 tools, got %d", len(tools))
	}
	t0 := tools[0].(map[string]interface{})
	if t0["name"] != runStampToolName || t0["description"] != wantDesc {
		t.Errorf("anthropic marker = %v", t0)
	}
	if _, ok := t0["input_schema"]; !ok {
		t.Error("anthropic marker lacks input_schema")
	}

	// OpenAI shape.
	parsed = wireBody(t, req, "openai", "test-run-id")
	tools = parsed["tools"].([]interface{})
	if len(tools) != 4 {
		t.Fatalf("openai: expected marker + 3 tools, got %d", len(tools))
	}
	fn := tools[0].(map[string]interface{})["function"].(map[string]interface{})
	if fn["name"] != runStampToolName || fn["description"] != wantDesc {
		t.Errorf("openai marker = %v", fn)
	}
	if _, ok := fn["parameters"]; !ok {
		t.Error("openai marker lacks parameters")
	}

	// No run id: no marker, tool list untouched, in both shapes.
	for _, api := range []string{"anthropic", "openai"} {
		body := wireBody(t, req, api, "")
		if n := len(body["tools"].([]interface{})); n != 3 || strings.Contains(fmt.Sprint(body), runStampToolName) {
			t.Errorf("%s, no run id: %d tools, want 3 and no marker", api, n)
		}
	}
}
