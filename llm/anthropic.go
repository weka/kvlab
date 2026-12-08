package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	anthropic "github.com/anthropics/anthropic-sdk-go"
	"github.com/weka/go-weka-observability/instrumentation"

	"github.com/weka/kvlab/tools"
)

type ContentBlock struct {
	Type      string          `json:"type"`
	Text      string          `json:"text,omitempty"`
	Thinking  string          `json:"thinking,omitempty"`
	Signature string          `json:"signature,omitempty"`
	Data      string          `json:"data,omitempty"`
	Id        string          `json:"id,omitempty"`
	Name      string          `json:"name,omitempty"` // tool name
	Input     json.RawMessage `json:"input,omitempty"`
	Content   json.RawMessage `json:"content,omitempty"`     // for web_search_tool_result
	ToolUseId string          `json:"tool_use_id,omitempty"` // for server tool results
}

type AnthropicCacheControl struct {
	Type string `json:"type"`
}
type AnthropicSystemMessage struct {
	Text         string                 `json:"text"`
	Type         string                 `json:"type"`
	CacheControl *AnthropicCacheControl `json:"cache_control,omitempty"`
}

// AnthropicLLMClient is a Chat over Anthropic's Messages API.
type AnthropicLLMClient struct {
	*chatSession
}

// NewAnthropicLLMClient creates and returns a new AnthropicLLMClient.
func NewAnthropicLLMClient(config LLMConfig) Chat {
	if config.MaxTokens == 0 {
		config.MaxTokens = 64000
	}
	return &AnthropicLLMClient{newChatSession(config, anthropicProtocol{config: config})}
}

// anthropicProtocol renders conversations as Messages API requests.
type anthropicProtocol struct {
	config LLMConfig
}

func (anthropicProtocol) clientType() ClientType { return ClientTypeAnthropic }
func (anthropicProtocol) providerName() string   { return "Anthropic" }

// anthropicSystem renders system blocks in the caller's order — Anthropic caches
// per block, so no reordering is needed — each cacheable block carrying its own
// breakpoint.
func anthropicSystem(blocks []SystemBlock) []AnthropicSystemMessage {
	out := make([]AnthropicSystemMessage, 0, len(blocks))
	for i, b := range blocks {
		text := b.Content
		if i == 0 {
			text = systemPreamble + text
		}
		msg := AnthropicSystemMessage{Text: text, Type: "text"}
		if b.Cache {
			msg.CacheControl = &AnthropicCacheControl{Type: "ephemeral"}
		}
		out = append(out, msg)
	}
	return out
}

// anthropicContent renders a turn's blocks as Messages API content blocks.
func anthropicContent(blocks []Block) []interface{} {
	out := make([]interface{}, 0, len(blocks))
	for _, b := range blocks {
		if b.Protocol == ClientTypeAnthropic && len(b.Native) > 0 {
			// A block Anthropic produced goes back exactly as it was received.
			// An empty text block is the one exception: the API rejects it.
			if b.Type != BlockText || b.Text != "" {
				out = append(out, b.Native)
			}
			continue
		}
		switch b.Type {
		case BlockText:
			if b.Text != "" {
				out = append(out, map[string]interface{}{"type": "text", "text": b.Text})
			}
		case BlockImage:
			if len(b.Data) > 0 {
				out = append(out, map[string]interface{}{
					"type":   "image",
					"source": map[string]interface{}{"type": "base64", "media_type": b.MimeType, "data": encodeBase64(b.Data)},
				})
			} else if b.URL != "" {
				out = append(out, map[string]interface{}{
					"type":   "image",
					"source": map[string]interface{}{"type": "url", "url": b.URL},
				})
			}
		case BlockFile:
			if len(b.Data) > 0 {
				out = append(out, map[string]interface{}{
					"type":   "document",
					"source": map[string]interface{}{"type": "base64", "media_type": b.MimeType, "data": encodeBase64(b.Data)},
				})
			}
		case BlockToolResult:
			result := map[string]interface{}{"type": "tool_result", "content": b.Text, "tool_use_id": b.ToolCallID}
			if b.IsError {
				result["is_error"] = true
			}
			out = append(out, result)
		case BlockToolCall:
			out = append(out, map[string]interface{}{"type": "tool_use", "id": b.ToolCallID, "name": b.ToolName, "input": validArgs(b.ToolArgs)})
		case BlockThinking:
			// A thinking block is only accepted back with the signature
			// Anthropic issued for it.
			if b.Protocol == ClientTypeAnthropic && b.Signature != "" {
				out = append(out, map[string]interface{}{"type": "thinking", "thinking": b.Text, "signature": b.Signature})
			}
		}
	}
	return out
}

// anthropicReasoning renders the configured reasoning effort as request fields.
//
// Budget control (models before Claude 4.6) enables manual thinking with a
// token budget. Level control (Claude 4.6 and later) uses adaptive thinking
// and output_config.effort; "none" sends effort low without enabling
// thinking, since later models think regardless and some reject disabling it.
func anthropicReasoning(config LLMConfig) map[string]interface{} {
	effort := config.ReasoningEffort
	if config.ReasoningControl == ReasoningControlLevel {
		switch effort {
		case "", ReasoningEffortOmit:
			return nil
		case ReasoningEffortNone:
			return map[string]interface{}{"output_config": map[string]interface{}{"effort": "low"}}
		default:
			return map[string]interface{}{
				"thinking":      map[string]interface{}{"type": "adaptive"},
				"output_config": map[string]interface{}{"effort": string(effort)},
			}
		}
	}
	budget := map[ReasoningEffort]int{ReasoningEffortLow: 3000, ReasoningEffortMedium: 8000, ReasoningEffortHigh: 30000}[effort]
	if budget == 0 {
		return nil
	}
	return map[string]interface{}{"thinking": map[string]interface{}{"type": "enabled", "budget_tokens": budget}}
}

func (p anthropicProtocol) newRequest(ctx context.Context, conv *Conversation, toolset *tools.ToolSet) (*http.Request, []byte, error) {

	// No per-message cache_control: top-level automatic caching places the breakpoint.
	messages := make([]map[string]interface{}, 0, len(conv.Turns))
	for _, t := range conv.Turns {
		content := anthropicContent(t.Blocks)
		if len(content) == 0 {
			continue // Anthropic rejects empty turns
		}
		messages = append(messages, map[string]interface{}{"role": t.Role, "content": content})
	}

	payload := map[string]interface{}{
		"model":         p.config.Model,
		"max_tokens":    p.config.MaxTokens,
		"messages":      messages,
		"stream":        true,
		"cache_control": map[string]string{"type": "ephemeral"}, // automatic caching: API places breakpoint on last cacheable block
	}
	if len(conv.System) > 0 {
		payload["system"] = anthropicSystem(conv.System)
	}
	for key, value := range anthropicReasoning(p.config) {
		payload[key] = value
	}
	var requestTools []interface{}
	if toolset != nil {
		toolsData := toolset.AsAnthropic()
		if len(toolsData) > 0 {
			// Explicit cache breakpoint on the last tool.
			toolsData[len(toolsData)-1].CacheControl = anthropic.F(anthropic.CacheControlEphemeralParam{
				Type: anthropic.F(anthropic.CacheControlEphemeralTypeEphemeral),
			})
			for _, t := range toolsData {
				requestTools = append(requestTools, t)
			}
		}
	}
	if p.config.WebSearchEnabled {
		requestTools = append(requestTools, map[string]interface{}{"type": "web_search_20250305", "name": "web_search"})
	}
	if len(requestTools) > 0 {
		payload["tools"] = requestTools
	}

	body, err := json.MarshalIndent(payload, "", "  ")
	if err != nil {
		return nil, nil, err
	}

	// BaseURL (a mock server, or a dynamic model's vLLM endpoint) replaces the
	// canonical endpoint. Dynamic models pass an OpenAI-style base ending in
	// /v1, which is trimmed so the path is not doubled.
	endpoint := "https://api.anthropic.com/v1/messages"
	if p.config.BaseURL != "" {
		base := strings.TrimRight(p.config.BaseURL, "/")
		base = strings.TrimSuffix(base, "/v1")
		endpoint = base + "/v1/messages"
	}
	req, err := http.NewRequestWithContext(ctx, "POST", endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", p.config.APIKey)
	req.Header.Set("anthropic-version", "2023-06-01")
	req.Header.Set("Accept", "application/json")
	return req, body, nil
}

func (p anthropicProtocol) readResponse(ctx context.Context, body io.Reader, stream streamSink) (*Turn, *Response, error) {
	ctx, span, end := instrumentation.GetLogSpan(ctx, "anthropic.readResponse")
	defer end()

	var usageData UsageData
	var thinkingCharCount int
	var builders []*strings.Builder
	var contentBlocks []*ContentBlock
	var natives []json.RawMessage // each block as the server sent it, completed at its stop event
	complete := false

	reader := bufio.NewReader(body)
	for !complete {
		line, err := reader.ReadString('\n')
		if err != nil {
			if err == io.EOF {
				break
			}
			return nil, nil, err
		}
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data: "))
		if data == "[DONE]" {
			complete = true
			break
		}

		var event struct {
			Type  string `json:"type"`
			Index int    `json:"index"`
			Delta struct {
				Type        string `json:"type"`
				Text        string `json:"text,omitempty"`
				Thinking    string `json:"thinking,omitempty"`
				Signature   string `json:"signature,omitempty"`
				StopReason  string `json:"stop_reason,omitempty"`
				PartialJson string `json:"partial_json,omitempty"`
			} `json:"delta"`
			ContentBlock ContentBlock `json:"content_block"`
			Usage        struct {
				OutputTokens int `json:"output_tokens"`
			} `json:"usage"`
			Message struct {
				Usage struct {
					InputTokens              int `json:"input_tokens"`
					CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
					CacheReadInputTokens     int `json:"cache_read_input_tokens"`
					OutputTokens             int `json:"output_tokens"`
				} `json:"usage"`
			} `json:"message"`
		}
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			return nil, nil, fmt.Errorf("anthropic stream: malformed event: %w", err)
		}
		if (event.Type == "content_block_delta" || event.Type == "content_block_stop") &&
			(event.Index < 0 || event.Index >= len(contentBlocks)) {
			return nil, nil, fmt.Errorf("anthropic stream: event for unknown content block %d", event.Index)
		}

		switch event.Type {
		case "content_block_start":
			var start struct {
				ContentBlock json.RawMessage `json:"content_block"`
			}
			if err := json.Unmarshal([]byte(data), &start); err != nil {
				return nil, nil, fmt.Errorf("anthropic stream: malformed block start: %w", err)
			}
			block := event.ContentBlock
			contentBlocks = append(contentBlocks, &block)
			builders = append(builders, &strings.Builder{})
			natives = append(natives, start.ContentBlock)
		case "content_block_delta":
			switch event.Delta.Type {
			case "signature_delta":
				contentBlocks[event.Index].Signature = event.Delta.Signature
			case "thinking_delta":
				stream.Thinking(event.Delta.Thinking)
				builders[event.Index].WriteString(event.Delta.Thinking)
				thinkingCharCount += len(event.Delta.Thinking)
			case "text_delta":
				stream.Text(event.Delta.Text)
				builders[event.Index].WriteString(event.Delta.Text)
			case "input_json_delta":
				builders[event.Index].WriteString(event.Delta.PartialJson)
			}
		case "content_block_stop":
			block := contentBlocks[event.Index]
			built := builders[event.Index].String()
			var fields []jsonField
			switch block.Type {
			case "text":
				block.Text = built
				fields = append(fields, jsonField{"text", jsonString(built)})
			case "thinking":
				block.Thinking = built
				fields = append(fields, jsonField{"thinking", jsonString(built)})
				if block.Signature != "" {
					fields = append(fields, jsonField{"signature", jsonString(block.Signature)})
				}
			case "tool_use", "server_tool_use":
				if built == "" || !json.Valid([]byte(built)) {
					built = "{}"
				}
				block.Input = json.RawMessage(built)
				fields = append(fields, jsonField{"input", json.RawMessage(built)})
			}
			native, err := patchObject(natives[event.Index], fields...)
			if err != nil {
				return nil, nil, fmt.Errorf("anthropic stream: %w", err)
			}
			natives[event.Index] = native
		case "message_delta":
			if event.Usage.OutputTokens > 0 {
				usageData.CompletionTokens += event.Usage.OutputTokens
			}
		case "message_stop":
			complete = true
		case "message_start":
			// PromptTokens = non-cached input only (Anthropic reports cached separately).
			if event.Message.Usage.InputTokens > 0 {
				usageData.PromptTokens = event.Message.Usage.InputTokens
			}
			if event.Message.Usage.CacheCreationInputTokens > 0 {
				usageData.CacheTokens5Min = event.Message.Usage.CacheCreationInputTokens
			}
			if event.Message.Usage.CacheReadInputTokens > 0 {
				usageData.CachedTokens = event.Message.Usage.CacheReadInputTokens
			}
			if event.Message.Usage.OutputTokens > 0 {
				usageData.CompletionTokens = event.Message.Usage.OutputTokens
			}
		case "ping":
		case "error":
			// Error events mid-stream (e.g. overloaded) are reported as 529 so
			// callers retry them like the HTTP status.
			var errEvent struct {
				Error struct {
					Type string `json:"type"`
				} `json:"error"`
			}
			if jsonErr := json.Unmarshal([]byte(data), &errEvent); jsonErr == nil && errEvent.Error.Type != "" {
				return nil, nil, &APIError{StatusCode: 529, Body: data, Provider: "Anthropic"}
			}
			return nil, nil, fmt.Errorf("streaming error event: %s", data)
		default:
			return nil, nil, fmt.Errorf("unexpected event type: %s", data)
		}
	}
	if !complete {
		return nil, nil, ErrIncompleteStream
	}

	turn := &Turn{Role: RoleAssistant}
	var toolCalls []ToolCall
	var allText, allThinking strings.Builder
	for i, block := range contentBlocks {
		b := Block{Protocol: ClientTypeAnthropic, Native: natives[i]}
		switch block.Type {
		case "text":
			b.Type, b.Text = BlockText, block.Text
			allText.WriteString(block.Text)
		case "thinking":
			b.Type, b.Text, b.Signature = BlockThinking, block.Thinking, block.Signature
			if block.Thinking != "" {
				if allThinking.Len() > 0 {
					allThinking.WriteString("\n\n")
				}
				allThinking.WriteString(block.Thinking)
			}
		case "tool_use":
			b.Type, b.ToolCallID, b.ToolName, b.ToolArgs = BlockToolCall, block.Id, block.Name, string(block.Input)
			toolCalls = append(toolCalls, ToolCall{Name: block.Name, Args: string(block.Input), CallId: block.Id})
		default:
			// Server tool use and results, redacted thinking: no neutral form.
			b.Type = BlockNative
		}
		turn.Blocks = append(turn.Blocks, b)
	}

	// Rough estimation: ~4 characters per reasoning token.
	if thinkingCharCount > 0 {
		usageData.ReasoningTokens = thinkingCharCount / 4
	}
	usageData.TotalTokens = usageData.PromptTokens + usageData.CompletionTokens + usageData.CachedTokens + usageData.CacheTokens5Min
	span.SetValues("llm.prompt_tokens", usageData.PromptTokens, "llm.completion_tokens", usageData.CompletionTokens, "llm.cached_tokens", usageData.CachedTokens)

	// The raw SSE stream is not valid JSON; a response in the non-streaming
	// format is synthesized for logging and legacy state recovery.
	syntheticResponse, _ := json.Marshal(map[string]interface{}{"content": natives})

	return turn, &Response{
		Content:         allText.String(),
		Thinking:        allThinking.String(),
		ToolCalls:       toolCalls,
		Usage:           usageData,
		RawResponseJSON: syntheticResponse,
	}, nil
}
