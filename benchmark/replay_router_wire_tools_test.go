package benchmark

import (
	"encoding/json"
	"testing"
)

// TestOpenAIVsAnthropicBodySize pins the token-count gap between the two wire
// builders. The two dialects have to put a request of the same shape on the
// wire at the same size, or an arm run against an OpenAI endpoint is not
// carrying the load an Anthropic one carries and the two results are not
// comparable — and the tools array, which is most of a tools-heavy request, is
// where that last diverged.
func TestOpenAIVsAnthropicBodySize(t *testing.T) {
	toolsSpec := &RouterReplayToolsSpec{
		Count: 8,
		Bytes: 6000,
		Hash:  "synth-tools-hash",
	}
	sysBlocks := []RouterReplaySystemBlock{
		{Hash: "sys-1", Bytes: 800, CacheControl: "ephemeral"},
		{Hash: "sys-2", Bytes: 400},
	}
	msgs := []RouterReplayMessage{
		{Role: "user", Hash: "msg-1", BlockTypes: []string{"text"}, Bytes: 200},
		{Role: "assistant", Hash: "msg-2", BlockTypes: []string{"text", "tool_use"}, Bytes: 300,
			ToolUseIDs: []string{"tu_abc123"}},
		{Role: "user", Hash: "msg-3", BlockTypes: []string{"tool_result", "text"}, Bytes: 300,
			ToolResultIDs: []string{"tu_abc123"}},
	}

	req := RouterReplayRequest{
		Stream:       false,
		MaxTokens:    2048,
		SystemBlocks: sysBlocks,
		Tools:        toolsSpec,
		Messages:     msgs,
	}

	anthBody, openaiBody := wireBytes(t, req, "anthropic", "", replaySizing{}), wireBytes(t, req, "openai", "", replaySizing{})
	anthTok := len(anthBody) / 4
	openaiTok := len(openaiBody) / 4
	ratio := float64(openaiTok) / float64(anthTok)

	t.Logf("SYNTHETIC — Anthropic tokens(est): %d  OpenAI tokens(est): %d  ratio: %.3f",
		anthTok, openaiTok, ratio)

	// Parse OpenAI body and assert tools array presence + shape.
	var parsed map[string]interface{}
	if err := json.Unmarshal(openaiBody, &parsed); err != nil {
		t.Fatalf("unmarshal openai body: %v", err)
	}
	toolsRaw, ok := parsed["tools"]
	if !ok {
		t.Fatal("OpenAI body is missing 'tools' array")
	}
	toolsArr, ok := toolsRaw.([]interface{})
	if !ok {
		t.Fatalf("OpenAI body 'tools' is not an array, got %T", toolsRaw)
	}
	if len(toolsArr) != toolsSpec.Count {
		t.Errorf("OpenAI tools count = %d, want %d", len(toolsArr), toolsSpec.Count)
	}
	for i, raw := range toolsArr {
		entry, ok := raw.(map[string]interface{})
		if !ok {
			t.Errorf("tools[%d] is not an object", i)
			continue
		}
		if entry["type"] != "function" {
			t.Errorf("tools[%d].type = %v, want function", i, entry["type"])
		}
		fn, ok := entry["function"].(map[string]interface{})
		if !ok {
			t.Errorf("tools[%d].function is not an object", i)
			continue
		}
		name, _ := fn["name"].(string)
		if name == "" {
			t.Errorf("tools[%d].function.name is empty", i)
		}
	}

	// Body size should be within 15% of Anthropic for this tools-heavy fixture.
	if ratio < 0.85 {
		t.Errorf("OpenAI/Anthropic size ratio %.3f < 0.85 — tools array is too small", ratio)
	}
	if ratio > 1.15 {
		t.Errorf("OpenAI/Anthropic size ratio %.3f > 1.15 — tools array is unexpectedly large", ratio)
	}
}
