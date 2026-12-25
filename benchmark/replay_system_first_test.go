package benchmark

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

// lateSystemRequest is a captured agentic turn: a leading system block, then
// user / assistant tool_use / user tool_result, with a per-turn reminder as a
// system message after the tool turns and a developer message after that.
func lateSystemRequest() RouterReplayRequest {
	return RouterReplayRequest{
		MaxTokens:    64,
		OutputTokens: 32,
		SystemBlocks: []RouterReplaySystemBlock{{Hash: "sys-a", Bytes: 250}},
		Messages: []RouterReplayMessage{
			{Role: "user", Hash: "u1", BlockTypes: []string{"text"}, Bytes: 120},
			{Role: "assistant", Hash: "a1", BlockTypes: []string{"text", "tool_use"}, Bytes: 160, ToolUseIDs: []string{"call_1"}},
			{Role: "user", Hash: "u2", BlockTypes: []string{"tool_result"}, Bytes: 120, ToolResultIDs: []string{"call_1"}},
			{Role: "system", Hash: "rem1", BlockTypes: []string{"text"}, Bytes: 90},
			{Role: "user", Hash: "u3", BlockTypes: []string{"text"}, Bytes: 100},
			{Role: "developer", Hash: "dev1", BlockTypes: []string{"text"}, Bytes: 70},
		},
	}
}

func TestHoistSystemMessagesOrder(t *testing.T) {
	req := lateSystemRequest()
	got := hoistSystemMessages(req)
	var hashes, roles []string
	for _, m := range got.Messages {
		hashes = append(hashes, m.Hash)
		roles = append(roles, m.Role)
	}
	if want := "rem1,dev1,u1,a1,u2,u3"; strings.Join(hashes, ",") != want {
		t.Fatalf("order = %s, want %s", strings.Join(hashes, ","), want)
	}
	if want := "system,system,user,assistant,user,user"; strings.Join(roles, ",") != want {
		t.Fatalf("roles = %s, want %s", strings.Join(roles, ","), want)
	}
	if got.hoistedSystem != 2 {
		t.Fatalf("hoistedSystem = %d, want 2", got.hoistedSystem)
	}
	// The caller's request is untouched (posters share session data).
	if req.Messages[3].Hash != "rem1" || req.Messages[5].Role != "developer" {
		t.Fatal("hoistSystemMessages mutated its input")
	}
}

// openAIRoles returns the role sequence of an OpenAI chat body.
func openAIRoles(t *testing.T, body []byte) []string {
	t.Helper()
	var parsed struct {
		Messages []map[string]interface{} `json:"messages"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		t.Fatal(err)
	}
	var roles []string
	for _, m := range parsed.Messages {
		roles = append(roles, m["role"].(string))
	}
	return roles
}

func TestSystemFirstOpenAINoLateSystemAfterConversation(t *testing.T) {
	req := hoistSystemMessages(lateSystemRequest())
	body := wireBytes(t, req, "openai", "run", replaySizing{})
	roles := openAIRoles(t, body)
	seenConv := false
	nSys := 0
	for _, r := range roles {
		if r == "system" {
			nSys++
			if seenConv {
				t.Fatalf("system message after a conversation turn: %v", roles)
			}
		} else {
			seenConv = true
		}
	}
	// Stamp and instruction, 1 system block, 2 hoisted.
	if nSys != 4 {
		t.Fatalf("system messages = %d, want 4 (%v)", nSys, roles)
	}

	// Without the flag the reminder stays where it was captured.
	plain := wireBytes(t, lateSystemRequest(), "openai", "run", replaySizing{})
	if r := openAIRoles(t, plain); !strings.Contains(strings.Join(r, ","), "user,system,user") {
		t.Fatalf("flag-off body lost the captured late system message: %v", r)
	}
}

func TestSystemFirstNoSystemMessagesUnchanged(t *testing.T) {
	req := lateSystemRequest()
	var conv []RouterReplayMessage
	for _, m := range req.Messages {
		if !isSystemRole(m.Role) {
			conv = append(conv, m)
		}
	}
	req.Messages = conv
	hoisted := hoistSystemMessages(req)
	if hoisted.hoistedSystem != 0 {
		t.Fatalf("hoistedSystem = %d, want 0", hoisted.hoistedSystem)
	}
	for _, api := range []string{"openai", "anthropic"} {
		if !bytes.Equal(wireBytes(t, req, api, "run", replaySizing{}), wireBytes(t, hoisted, api, "run", replaySizing{})) {
			t.Fatalf("%s body changed for a request with no system messages", api)
		}
	}
}

func TestSystemFirstAnthropicSystemArray(t *testing.T) {
	req := hoistSystemMessages(lateSystemRequest())
	body := wireBytes(t, req, "anthropic", "run", replaySizing{})
	var parsed struct {
		System   []map[string]interface{} `json:"system"`
		Messages []map[string]interface{} `json:"messages"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		t.Fatal(err)
	}
	// Stamp and instruction, 1 block, 2 hoisted, in captured order.
	if len(parsed.System) != 4 {
		t.Fatalf("system blocks = %d, want 4", len(parsed.System))
	}
	one := req
	one.Messages = append([]RouterReplayMessage{req.Messages[0]}, req.Messages[2:]...)
	if alone := soloStamped(one); parsed.System[2]["text"] != alone.system[2].text || parsed.System[3]["text"] == alone.system[2].text {
		t.Fatal("hoisted system text out of order")
	}
	for _, m := range parsed.Messages {
		if m["role"] == "system" {
			t.Fatal("system role left inside messages")
		}
	}
	// The example's two, the query of the captured assistant turn joining u1, and
	// the 4 that are not system messages.
	if len(parsed.Messages) != 6 {
		t.Fatalf("messages = %d, want 6", len(parsed.Messages))
	}
}

// soloStamped is req's prompt under the stamp the bodies above are built with.
func soloStamped(req RouterReplayRequest) *graphPrompt {
	return newGraphSession().prompt(req, "run", replaySizing{}, pickMaxTokens(req, 0, 0))
}
