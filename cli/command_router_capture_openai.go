package cli

import (
	"encoding/json"
	"strings"
)

// OpenAI-style traffic in the redacted capture schema. Chat completions,
// completions and responses land in the same req-v1 / resp-v1 records as the
// Messages API, so one set of tools reads both:
//
//   - tool calls are tool_use blocks, tool messages tool_result blocks, and
//     reasoning is a thinking block;
//   - usage follows the schema's convention that input_tokens EXCLUDES cached
//     tokens, where OpenAI's prompt_tokens includes them;
//   - stop_reason is the server's own word ("stop", "tool_calls"), not a
//     translation of it.

// captureAPI names the API a request path belongs to, once the user prefix is
// off it: "anthropic", "openai", or "other" for whatever is neither (model
// listings, probes).
func captureAPI(path, user string) string {
	if user != "" {
		path = strings.TrimPrefix(path, "/"+user)
	}
	path = strings.TrimPrefix(strings.TrimPrefix(path, "/v1"), "/")
	first, _, _ := strings.Cut(path, "/")
	switch first {
	case "messages":
		return "anthropic"
	case "chat", "completions", "responses", "embeddings":
		return "openai"
	}
	return "other"
}

// addOpenAIRequest fills in what an OpenAI request spells differently. The
// parts it shares with the Messages API are already in result.
func addOpenAIRequest(raw map[string]json.RawMessage, result *redactedRequest) {
	for _, k := range []string{"max_completion_tokens", "max_output_tokens"} {
		if v, ok := raw[k]; ok && result.MaxTokens == 0 {
			_ = json.Unmarshal(v, &result.MaxTokens)
		}
	}
	if v, ok := raw["instructions"]; ok && string(v) != "null" {
		result.SystemBlocks = append(result.SystemBlocks, parseSystemBlocks(v)...)
	}
	if len(result.Messages) > 0 {
		return
	}
	for _, k := range []string{"prompt", "input"} {
		if v, ok := raw[k]; ok {
			result.Messages = parseOpenAIInput(v)
			return
		}
	}
}

// parseOpenAIInput reads a completions prompt or a responses input: one string,
// or a list whose entries are messages, tool calls, tool outputs or reasoning.
func parseOpenAIInput(v json.RawMessage) []redactedMessage {
	asUser := func(content json.RawMessage) []redactedMessage {
		m, _ := json.Marshal(map[string]json.RawMessage{"role": json.RawMessage(`"user"`), "content": content})
		if rm := parseOneMessage(m); rm != nil {
			return []redactedMessage{*rm}
		}
		return nil
	}
	var s string
	if json.Unmarshal(v, &s) == nil {
		return asUser(v)
	}
	var items []json.RawMessage
	if json.Unmarshal(v, &items) != nil {
		return nil
	}
	var out []redactedMessage
	for _, item := range items {
		var it struct {
			Type   string `json:"type"`
			Role   string `json:"role"`
			CallID string `json:"call_id"`
		}
		if json.Unmarshal(item, &it) != nil {
			if json.Unmarshal(item, &s) == nil {
				out = append(out, asUser(item)...)
			}
			continue
		}
		if it.Role != "" {
			if rm := parseOneMessage(item); rm != nil {
				out = append(out, *rm)
			}
			continue
		}
		rm := redactedMessage{Role: "assistant", Hash: sha256Short(canonicalJSON(item)), Bytes: len(canonicalJSON(item))}
		switch it.Type {
		case "function_call":
			rm.BlockTypes, rm.ToolUseIDs = []string{"tool_use"}, nonEmpty(it.CallID)
		case "function_call_output":
			rm.Role = "tool"
			rm.BlockTypes, rm.ToolResultIDs = []string{"tool_result"}, nonEmpty(it.CallID)
		case "reasoning":
			rm.BlockTypes = []string{"thinking"}
		default:
			rm.BlockTypes = []string{it.Type}
		}
		out = append(out, rm)
	}
	return out
}

func nonEmpty(s string) []string {
	if s == "" {
		return nil
	}
	return []string{s}
}

func canonicalJSON(raw json.RawMessage) []byte {
	var v any
	if json.Unmarshal(raw, &v) != nil {
		return raw
	}
	out, _ := json.Marshal(v)
	return out
}

type openAIUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	PromptDetails    struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
	InputDetails struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"input_tokens_details"`
}

func (u *openAIUsage) redacted() *redactedUsage {
	if u == nil {
		return nil
	}
	cached := u.PromptDetails.CachedTokens + u.InputDetails.CachedTokens
	return &redactedUsage{
		InputTokens:          max(u.PromptTokens+u.InputTokens-cached, 0),
		CacheReadInputTokens: cached,
		OutputTokens:         u.CompletionTokens + u.OutputTokens,
	}
}

type openAIToolCall struct {
	Index    int    `json:"index"`
	ID       string `json:"id"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type openAIMessage struct {
	Content          string           `json:"content"`
	Refusal          string           `json:"refusal"`
	Reasoning        string           `json:"reasoning"`
	ReasoningContent string           `json:"reasoning_content"`
	ToolCalls        []openAIToolCall `json:"tool_calls"`
}

// openAIChunk is a chat or text completion, whole or one event of a stream:
// the two differ only in whether a choice carries a message or a delta.
type openAIChunk struct {
	ID      string `json:"id"`
	Choices []struct {
		Index        int           `json:"index"`
		Text         string        `json:"text"`
		Message      openAIMessage `json:"message"`
		Delta        openAIMessage `json:"delta"`
		FinishReason string        `json:"finish_reason"`
	} `json:"choices"`
	Usage *openAIUsage `json:"usage"`
}

// openAICompletion accumulates chunks into output blocks, in the order each
// block first appeared.
type openAICompletion struct {
	id, stop string
	usage    *openAIUsage
	order    []openAIBlockKey
	blocks   map[openAIBlockKey]*openAIBlock
}

type openAIBlockKey struct {
	choice int
	kind   string
	tool   int
}

type openAIBlock struct {
	bytes    int
	id, name string
	args     strings.Builder
}

func (c *openAICompletion) block(k openAIBlockKey) *openAIBlock {
	if b, ok := c.blocks[k]; ok {
		return b
	}
	if c.blocks == nil {
		c.blocks = map[openAIBlockKey]*openAIBlock{}
	}
	b := &openAIBlock{}
	c.blocks[k], c.order = b, append(c.order, k)
	return b
}

func (c *openAICompletion) add(ch openAIChunk) {
	if ch.ID != "" {
		c.id = ch.ID
	}
	if ch.Usage != nil {
		c.usage = ch.Usage
	}
	for _, choice := range ch.Choices {
		if choice.FinishReason != "" {
			c.stop = choice.FinishReason
		}
		if choice.Text != "" {
			c.block(openAIBlockKey{choice.Index, "text", 0}).bytes += len(choice.Text)
		}
		for _, m := range []openAIMessage{choice.Message, choice.Delta} {
			// The two reasoning spellings carry the same text when both appear.
			if n := max(len(m.Reasoning), len(m.ReasoningContent)); n > 0 {
				c.block(openAIBlockKey{choice.Index, "thinking", 0}).bytes += n
			}
			if n := len(m.Content) + len(m.Refusal); n > 0 {
				c.block(openAIBlockKey{choice.Index, "text", 0}).bytes += n
			}
			for i, tc := range m.ToolCalls {
				// A whole message lists its calls in order without an index.
				b := c.block(openAIBlockKey{choice.Index, "tool_use", max(tc.Index, i)})
				if tc.ID != "" {
					b.id = tc.ID
				}
				b.name += tc.Function.Name
				b.args.WriteString(tc.Function.Arguments)
			}
		}
	}
}

func (c *openAICompletion) fill(result *redactedResponse) {
	result.MessageID, result.StopReason, result.Usage = c.id, c.stop, c.usage.redacted()
	for _, k := range c.order {
		b := c.blocks[k]
		if k.kind == "tool_use" {
			result.OutputBlocks = append(result.OutputBlocks, openAIToolBlock(b.id, b.name, b.args.String()))
			continue
		}
		result.OutputBlocks = append(result.OutputBlocks, redactedOutputBlock{Type: k.kind, Bytes: b.bytes})
	}
}

func openAIToolBlock(id, name, args string) redactedOutputBlock {
	ob := redactedOutputBlock{Type: "tool_use", Bytes: len(args), ToolUseID: id, ToolNameHash: sha256Short([]byte(name))}
	var input map[string]any
	if json.Unmarshal([]byte(args), &input) == nil {
		if p, ok := input["prompt"].(string); ok {
			if stripped := stripSystemReminders(p); stripped != "" {
				ob.PromptHash = sha256Short([]byte(stripped))
			}
		}
	}
	return ob
}

// openAIResponse is the responses API's result object, returned whole or inside
// the event that ends its stream.
type openAIResponse struct {
	ID         string       `json:"id"`
	Status     string       `json:"status"`
	Usage      *openAIUsage `json:"usage"`
	Incomplete struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Output []struct {
		Type      string `json:"type"`
		CallID    string `json:"call_id"`
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
		Content   []struct {
			Text    string `json:"text"`
			Refusal string `json:"refusal"`
		} `json:"content"`
		Summary []struct {
			Text string `json:"text"`
		} `json:"summary"`
	} `json:"output"`
}

func (r openAIResponse) fill(result *redactedResponse) {
	result.MessageID, result.StopReason, result.Usage = r.ID, r.Status, r.Usage.redacted()
	if r.Incomplete.Reason != "" {
		result.StopReason = r.Incomplete.Reason
	}
	for _, o := range r.Output {
		ob := redactedOutputBlock{Type: o.Type}
		switch o.Type {
		case "function_call":
			ob = openAIToolBlock(o.CallID, o.Name, o.Arguments)
		case "message":
			ob.Type = "text"
		case "reasoning":
			ob.Type = "thinking"
		}
		for _, c := range o.Content {
			ob.Bytes += len(c.Text) + len(c.Refusal)
		}
		for _, s := range o.Summary {
			ob.Bytes += len(s.Text)
		}
		result.OutputBlocks = append(result.OutputBlocks, ob)
	}
}

// parseOpenAIResponse fills result from an OpenAI-shaped body, whole or
// streamed, reporting whether the body was one.
func parseOpenAIResponse(body []byte, result *redactedResponse) bool {
	var whole struct {
		Object string `json:"object"`
	}
	if json.Unmarshal(body, &whole) == nil {
		switch whole.Object {
		case "chat.completion", "text_completion":
			var ch openAIChunk
			var c openAICompletion
			if err := json.Unmarshal(body, &ch); err != nil {
				result.ParseError = err.Error()
				return true
			}
			c.add(ch)
			c.fill(result)
			return true
		case "response":
			var r openAIResponse
			if err := json.Unmarshal(body, &r); err != nil {
				result.ParseError = err.Error()
				return true
			}
			r.fill(result)
			return true
		}
		return false
	}

	var completion openAICompletion
	found := false
	for line := range strings.Lines(string(body)) {
		data, ok := strings.CutPrefix(line, "data:")
		if !ok {
			continue
		}
		var ev struct {
			Object   string          `json:"object"`
			Type     string          `json:"type"`
			Response *openAIResponse `json:"response"`
		}
		if json.Unmarshal([]byte(data), &ev) != nil {
			continue
		}
		switch {
		case ev.Object == "chat.completion.chunk" || ev.Object == "text_completion":
			var ch openAIChunk
			if json.Unmarshal([]byte(data), &ch) == nil {
				completion.add(ch)
				found = true
			}
		case ev.Response != nil && (ev.Type == "response.completed" || ev.Type == "response.incomplete" || ev.Type == "response.failed"):
			ev.Response.fill(result)
			return true
		case ev.Type == "message_start":
			return false // the Messages API; nothing after this is OpenAI's
		}
	}
	if found {
		completion.fill(result)
	}
	return found
}
