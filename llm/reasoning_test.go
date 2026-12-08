package llm

import (
	"context"
	"encoding/json"
	"reflect"
	"testing"
)

func TestAnthropicReasoning(t *testing.T) {
	cases := []struct {
		control ReasoningControl
		effort  ReasoningEffort
		want    string
	}{
		{ReasoningControlBudget, "", `null`},
		{ReasoningControlBudget, ReasoningEffortNone, `null`},
		{ReasoningControlBudget, ReasoningEffortLow, `{"thinking":{"budget_tokens":3000,"type":"enabled"}}`},
		{ReasoningControlBudget, ReasoningEffortHigh, `{"thinking":{"budget_tokens":30000,"type":"enabled"}}`},
		{ReasoningControlLevel, "", `null`},
		{ReasoningControlLevel, ReasoningEffortOmit, `null`},
		{ReasoningControlLevel, ReasoningEffortNone, `{"output_config":{"effort":"low"}}`},
		{ReasoningControlLevel, ReasoningEffortMedium, `{"output_config":{"effort":"medium"},"thinking":{"type":"adaptive"}}`},
	}
	for _, c := range cases {
		got, _ := json.Marshal(anthropicReasoning(LLMConfig{ReasoningControl: c.control, ReasoningEffort: c.effort}))
		if string(got) != c.want {
			t.Errorf("control %q effort %q: got %s, want %s", c.control, c.effort, got, c.want)
		}
	}
}

func TestGeminiThinkingConfig(t *testing.T) {
	cases := []struct {
		control ReasoningControl
		effort  ReasoningEffort
		want    map[string]interface{}
	}{
		{ReasoningControlBudget, "", nil},
		{ReasoningControlBudget, ReasoningEffortNone, map[string]interface{}{"thinkingBudget": 0}},
		{ReasoningControlBudget, ReasoningEffortHigh, map[string]interface{}{"thinkingBudget": 24576}},
		{ReasoningControlLevel, "", nil},
		{ReasoningControlLevel, ReasoningEffortNone, map[string]interface{}{"thinkingLevel": "low"}},
		{ReasoningControlLevel, ReasoningEffortHigh, map[string]interface{}{"thinkingLevel": "high"}},
	}
	for _, c := range cases {
		got := geminiThinkingConfig(LLMConfig{ReasoningControl: c.control, ReasoningEffort: c.effort})
		if !reflect.DeepEqual(got, c.want) {
			t.Errorf("control %q effort %q: got %v, want %v", c.control, c.effort, got, c.want)
		}
	}
}

func TestResponsesReasoningEffort(t *testing.T) {
	conv := Conversation{Turns: []Turn{{Role: RoleUser, Blocks: []Block{{Type: BlockText, Text: "hi"}}}}}
	for effort, want := range map[ReasoningEffort]interface{}{
		"":                    nil,
		ReasoningEffortOmit:   nil,
		ReasoningEffortMedium: map[string]interface{}{"effort": "medium"},
	} {
		_, body, err := openaiResponsesProtocol{config: LLMConfig{Model: "m", ReasoningEffort: effort}}.newRequest(context.Background(), &conv, nil)
		if err != nil {
			t.Fatal(err)
		}
		var payload map[string]interface{}
		_ = json.Unmarshal(body, &payload)
		if !reflect.DeepEqual(payload["reasoning"], want) {
			t.Errorf("effort %q: reasoning = %v, want %v", effort, payload["reasoning"], want)
		}
	}
}
