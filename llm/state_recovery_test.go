package llm

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/weka/kvlab/tools"
)

// ---- helpers ----

// buildState constructs a ProviderRecoveryState from raw req/resp JSON.
func buildState(provider, clientType, modelID string, reqJSON, respJSON []byte) *ProviderRecoveryState {
	return NewProviderRecoveryState(provider, clientType, modelID,
		json.RawMessage(reqJSON), json.RawMessage(respJSON))
}

// ---- nil / empty ----

func TestRecoverProviderHistory_NilState(t *testing.T) {
	err := RecoverProviderHistory(context.Background(), &mockChatForRecovery{}, nil)
	if err != nil {
		t.Errorf("expected no error for nil state: %v", err)
	}
}

func TestRecoverProviderHistory_EmptyState(t *testing.T) {
	state := NewProviderRecoveryState("openai", "openai", "gpt-4", nil, nil)
	err := RecoverProviderHistory(context.Background(), &mockChatForRecovery{}, state)
	if err != nil {
		t.Errorf("expected no error for empty state: %v", err)
	}
}

// ---- Anthropic ----

func TestRecoverAnthropicHistory(t *testing.T) {
	ctx := context.Background()
	client := NewAnthropicLLMClient(testConfig("http://unused")).(*AnthropicLLMClient)

	// Simulate the last exchange: request has full 3-message history.
	req, _ := json.Marshal(map[string]interface{}{
		"model": "claude-3-5-sonnet-20241022",
		"system": []interface{}{
			map[string]interface{}{"type": "text", "text": "You are helpful."},
		},
		"messages": []interface{}{
			map[string]interface{}{"role": "user", "content": []interface{}{
				map[string]interface{}{"type": "text", "text": "What is 2+2?"},
			}},
			map[string]interface{}{"role": "assistant", "content": []interface{}{
				map[string]interface{}{"type": "text", "text": "4."},
			}},
			map[string]interface{}{"role": "user", "content": []interface{}{
				map[string]interface{}{"type": "text", "text": "What is 3+3?"},
			}},
		},
	})
	resp, _ := json.Marshal(map[string]interface{}{
		"content": []interface{}{
			map[string]interface{}{"type": "text", "text": "6."},
		},
	})
	state := buildState("anthropic", "anthropic", "claude-3-5-sonnet-20241022", req, resp)

	if err := RecoverProviderHistory(ctx, client, state); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// 3 msgs from request + 1 assistant from response = 4
	conv := client.Conversation()
	assertRoles(t, conv, RoleUser, RoleAssistant, RoleUser, RoleAssistant)
	if len(conv.System) == 0 || conv.System[0].Content != "You are helpful." {
		t.Errorf("system prompt = %+v, want %q", conv.System, "You are helpful.")
	}
}

func TestRecoverAnthropicHistory_ToolUse(t *testing.T) {
	client := NewAnthropicLLMClient(testConfig("http://unused")).(*AnthropicLLMClient)

	req, _ := json.Marshal(map[string]interface{}{
		"messages": []interface{}{
			map[string]interface{}{"role": "user", "content": "Use the calculator tool"},
		},
	})
	resp, _ := json.Marshal(map[string]interface{}{
		"content": []interface{}{
			map[string]interface{}{"type": "text", "text": "I'll use the calculator."},
			map[string]interface{}{"type": "tool_use", "id": "toolu_01ABC", "name": "calculator", "input": map[string]interface{}{"expr": "2+2"}},
		},
	})
	state := buildState("anthropic", "anthropic", "claude-3", req, resp)

	if err := RecoverProviderHistory(context.Background(), client, state); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	conv := client.Conversation()
	assertRoles(t, conv, RoleUser, RoleAssistant)
	blocks := conv.Turns[1].Blocks
	if len(blocks) != 2 || blocks[1].Type != BlockToolCall || blocks[1].ToolCallID != "toolu_01ABC" || blocks[1].ToolArgs != `{"expr":"2+2"}` {
		t.Errorf("assistant blocks = %+v, want text + calculator call", blocks)
	}
}

// ---- OpenAI ----

func TestRecoverOpenAIHistory(t *testing.T) {
	client := NewOpenAiLLMClient(testConfig("http://unused")).(*OpenAiChat)

	req, _ := json.Marshal(map[string]interface{}{
		"messages": []interface{}{
			map[string]interface{}{"role": "user", "content": "capital of France?"},
			map[string]interface{}{"role": "assistant", "content": "Paris."},
			map[string]interface{}{"role": "user", "content": "population?"},
		},
	})
	resp, _ := json.Marshal(map[string]interface{}{
		"choices": []interface{}{
			map[string]interface{}{
				"message": map[string]interface{}{"role": "assistant", "content": "~2.2M."},
			},
		},
	})
	state := buildState("openai", "openai", "gpt-4o-mini", req, resp)

	if err := RecoverProviderHistory(context.Background(), client, state); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	assertRoles(t, client.Conversation(), RoleUser, RoleAssistant, RoleUser, RoleAssistant)
}

func TestRecoverOpenAIHistory_ToolCalls(t *testing.T) {
	client := NewOpenAiLLMClient(testConfig("http://unused")).(*OpenAiChat)

	req, _ := json.Marshal(map[string]interface{}{
		"messages": []interface{}{
			map[string]interface{}{"role": "user", "content": "Read file.txt"},
		},
	})
	resp, _ := json.Marshal(map[string]interface{}{
		"choices": []interface{}{
			map[string]interface{}{
				"message": map[string]interface{}{
					"role":    "assistant",
					"content": "",
					"tool_calls": []interface{}{
						map[string]interface{}{
							"id": "call_abc", "type": "function",
							"function": map[string]interface{}{"name": "read_file", "arguments": `{"path":"file.txt"}`},
						},
					},
				},
			},
		},
	})
	state := buildState("openai", "openai", "gpt-4o", req, resp)

	if err := RecoverProviderHistory(context.Background(), client, state); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	conv := client.Conversation()
	assertRoles(t, conv, RoleUser, RoleAssistant)
	if ids := client.GetDanglingToolUseIDs(); len(ids) != 1 || ids[0] != "call_abc" {
		t.Fatalf("dangling calls = %v, want [call_abc]", ids)
	}
	if b := conv.Turns[1].Blocks[0]; b.ToolName != "read_file" {
		t.Errorf("tool call name = %q, want read_file", b.ToolName)
	}
}

// ---- Gemini ----

func TestRecoverGeminiHistory(t *testing.T) {
	client := NewGeminiLLMClient(testConfig("http://unused")).(*GeminiLLMClient)

	req, _ := json.Marshal(map[string]interface{}{
		"contents": []interface{}{
			map[string]interface{}{"role": "user", "parts": []interface{}{map[string]interface{}{"text": "Explain qubits."}}},
			map[string]interface{}{"role": "model", "parts": []interface{}{map[string]interface{}{"text": "Qubits are..."}}},
			map[string]interface{}{"role": "user", "parts": []interface{}{map[string]interface{}{"text": "More detail?"}}},
		},
	})
	resp, _ := json.Marshal(map[string]interface{}{
		"candidates": []interface{}{
			map[string]interface{}{
				"content": map[string]interface{}{
					"role":  "model",
					"parts": []interface{}{map[string]interface{}{"text": "Detailed explanation."}},
				},
			},
		},
	})
	state := buildState("gemini", "gemini_native", "gemini-2.5-flash", req, resp)

	if err := RecoverProviderHistory(context.Background(), client, state); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	assertRoles(t, client.Conversation(), RoleUser, RoleAssistant, RoleUser, RoleAssistant)
}

// ---- OpenAI Responses (stateless) ----

func TestRecoverProviderHistory_OpenAIResponses_Stateless(t *testing.T) {
	req := json.RawMessage(`{"model":"gpt-4o-mini","prompt":"test"}`)
	resp := json.RawMessage(`{"id":"resp_123"}`)
	state := buildState("openai", "openai_responses", "gpt-4o-mini", req, resp)

	err := RecoverProviderHistory(context.Background(), &mockChatForRecovery{}, state)
	if err != nil {
		t.Errorf("stateless API should not error: %v", err)
	}
}

// ---- Unknown client type ----

func TestRecoverProviderHistory_UnsupportedClientType(t *testing.T) {
	req := json.RawMessage(`{}`)
	resp := json.RawMessage(`{}`)
	state := buildState("unknown", "unknown_client", "model", req, resp)

	err := RecoverProviderHistory(context.Background(), &mockChatForRecovery{}, state)
	if err == nil {
		t.Error("expected error for unsupported client type")
	}
}

func assertRoles(t *testing.T, conv Conversation, roles ...string) {
	t.Helper()
	if len(conv.Turns) != len(roles) {
		t.Fatalf("expected %d turns, got %d: %+v", len(roles), len(conv.Turns), conv.Turns)
	}
	for i, role := range roles {
		if conv.Turns[i].Role != role {
			t.Errorf("turn %d role = %q, want %q", i, conv.Turns[i].Role, role)
		}
	}
}

// ---- mock ----

type mockChatForRecovery struct{}

func (m *mockChatForRecovery) Request(ctx context.Context, content []ContentPart, toolset *tools.ToolSet) (*Response, error) {
	return nil, nil
}
func (m *mockChatForRecovery) Respond(ctx context.Context, toolResponses map[string]string, additionalMessages []Message, toolset *tools.ToolSet) (*Response, error) {
	return nil, nil
}
func (m *mockChatForRecovery) SetSystemBlocks(blocks []SystemBlock)      {}
func (m *mockChatForRecovery) ClearHistory()                             {}
func (m *mockChatForRecovery) SetPendingToolResults(r map[string]string) {}
func (m *mockChatForRecovery) GetDanglingToolUseIDs() []string           { return nil }
