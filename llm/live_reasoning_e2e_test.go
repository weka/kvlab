package llm

import (
	"context"
	"os"
	"testing"
	"time"
)

// Live check that each provider accepts the reasoning fields this package
// sends, for both controls. Runs only with KVLAB_LIVE_REASONING=1 and the
// provider's API key; every request is a one-word exchange.
func TestLive_ReasoningFieldsAccepted(t *testing.T) {
	if os.Getenv("KVLAB_LIVE_REASONING") != "1" {
		t.Skip("set KVLAB_LIVE_REASONING=1 to run against the real providers")
	}
	type tc struct {
		keyEnv  string
		newChat func(LLMConfig) Chat
		model   string
		control ReasoningControl
		effort  ReasoningEffort
	}
	cases := []tc{
		{"ANTHROPIC_API_KEY", NewAnthropicLLMClient, "claude-haiku-4-5-20251001", ReasoningControlBudget, ReasoningEffortLow},
		{"ANTHROPIC_API_KEY", NewAnthropicLLMClient, "claude-opus-4-6", ReasoningControlLevel, ReasoningEffortLow},
		{"ANTHROPIC_API_KEY", NewAnthropicLLMClient, "claude-sonnet-5-5", ReasoningControlLevel, ReasoningEffortNone},
		{"ANTHROPIC_API_KEY", NewAnthropicLLMClient, "claude-haiku-5-5", ReasoningControlLevel, ReasoningEffortHigh},
		{"GEMINI_API_KEY", NewGeminiLLMClient, "gemini-2.5-flash-lite", ReasoningControlBudget, ReasoningEffortLow},
		{"GEMINI_API_KEY", NewGeminiLLMClient, "gemini-3.5-flash-lite", ReasoningControlLevel, ReasoningEffortNone},
		{"GEMINI_API_KEY", NewGeminiLLMClient, "gemini-4-hydrogen", ReasoningControlLevel, ReasoningEffortHigh},
		{"OPENAI_API_KEY", NewOpenAiResponsesLLMClient, "gpt-6.2-sol", "", ReasoningEffortLow},
		{"OPENAI_API_KEY", NewOpenAiResponsesLLMClient, "gpt-5.4-mini", "", ReasoningEffortNone},
	}
	for _, c := range cases {
		t.Run(c.model+"/"+string(c.effort), func(t *testing.T) {
			key := os.Getenv(c.keyEnv)
			if key == "" {
				t.Skipf("%s not set", c.keyEnv)
			}
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
			defer cancel()
			chat := c.newChat(LLMConfig{Model: c.model, APIKey: key, MaxTokens: 4096, ReasoningControl: c.control, ReasoningEffort: c.effort})
			resp, err := chat.Request(ctx, TextParts("Reply with the single word: ok"), nil)
			if err != nil {
				t.Fatalf("rejected: %v", err)
			}
			t.Logf("content %q, output %d tokens, reasoning %d tokens", resp.Content, resp.Usage.CompletionTokens, resp.Usage.ReasoningTokens)
		})
	}
}
