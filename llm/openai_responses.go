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

	"github.com/weka/go-weka-observability/instrumentation"
	"github.com/weka/kvlab/tools"
)

// ResponsesMessage represents a message in the Responses API format
type ResponsesMessage struct {
	Role    string                 `json:"role"`
	Content []ResponsesContentPart `json:"content,omitempty"`
}

type ResponsesContentPart struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	ImageURL string `json:"image_url,omitempty"`
	FileData string `json:"file_data,omitempty"`
	Filename string `json:"filename,omitempty"`
}

// ResponsesToolCallOutput represents tool call output for the Responses API
type ResponsesToolCallOutput struct {
	Type   string `json:"type"`
	CallId string `json:"call_id"`
	Output string `json:"output"`
}

// ResponsesFunctionCall is a function call the model made, as an input item.
type ResponsesFunctionCall struct {
	Type      string `json:"type"`
	CallId    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// OpenAiResponsesChat is a Chat over the OpenAI Responses API.
type OpenAiResponsesChat struct {
	*chatSession
}

func NewOpenAiResponsesLLMClient(llmConfig LLMConfig) Chat {
	if llmConfig.MaxTokens == 0 {
		llmConfig.MaxTokens = 32000
	}
	if llmConfig.BaseURL == "" {
		llmConfig.BaseURL = "https://api.openai.com/v1/"
	}
	// API key must be provided through the constructor
	if llmConfig.APIKey == "" {
		panic("OpenAI API key is required in LLMConfig")
	}
	return &OpenAiResponsesChat{newChatSession(llmConfig, openaiResponsesProtocol{config: llmConfig})}
}

// openaiResponsesProtocol renders conversations as Responses API input. When
// the last assistant turn carries the server's response ID, the request chains
// on it with previous_response_id and sends only the turns after it (the
// server holds the rest, which also keeps its prompt cache warm). Otherwise —
// a new, cleared or restored conversation — it sends the whole conversation.
type openaiResponsesProtocol struct {
	config LLMConfig
}

func (openaiResponsesProtocol) clientType() ClientType { return ClientTypeOpenAIResponses }
func (openaiResponsesProtocol) providerName() string   { return "OpenAI Responses" }

func responsesUserContent(blocks []Block) []ResponsesContentPart {
	var parts []ResponsesContentPart
	for _, b := range blocks {
		switch b.Type {
		case BlockText:
			parts = append(parts, ResponsesContentPart{Type: "input_text", Text: b.Text})
		case BlockImage:
			url := b.URL
			if url == "" && len(b.Data) > 0 {
				url = fmt.Sprintf("data:%s;base64,%s", b.MimeType, encodeBase64(b.Data))
			}
			if url != "" {
				parts = append(parts, ResponsesContentPart{Type: "input_image", ImageURL: url})
			}
		case BlockFile:
			if len(b.Data) > 0 {
				name := b.Name
				if name == "" {
					name = "file"
				}
				parts = append(parts, ResponsesContentPart{
					Type:     "input_file",
					FileData: fmt.Sprintf("data:%s;base64,%s", b.MimeType, encodeBase64(b.Data)),
					Filename: name,
				})
			}
		}
	}
	return parts
}

// responsesInput renders turns as Responses API input items. Output items the
// server produced go back exactly as received.
func responsesInput(turns []Turn) []interface{} {
	var input []interface{}
	for _, t := range turns {
		switch t.Role {
		case RoleUser:
			var content []Block
			for _, b := range t.Blocks {
				if b.Type == BlockToolResult {
					input = append(input, ResponsesToolCallOutput{Type: "function_call_output", CallId: b.ToolCallID, Output: b.Text})
				} else {
					content = append(content, b)
				}
			}
			if parts := responsesUserContent(content); len(parts) > 0 {
				input = append(input, ResponsesMessage{Role: "user", Content: parts})
			}
		case RoleAssistant:
			var text []Block
			for _, b := range t.Blocks {
				switch {
				case b.Protocol == ClientTypeOpenAIResponses && len(b.Native) > 0:
					input = append(input, b.Native)
				case b.Type == BlockText:
					text = append(text, b)
				case b.Type == BlockToolCall:
					input = append(input, ResponsesFunctionCall{Type: "function_call", CallId: b.ToolCallID, Name: b.ToolName, Arguments: b.ToolArgs})
				}
			}
			if text := textOf(text); text != "" {
				input = append(input, ResponsesMessage{Role: "assistant", Content: []ResponsesContentPart{{Type: "output_text", Text: text}}})
			}
		}
	}
	return input
}

func (p openaiResponsesProtocol) newRequest(ctx context.Context, conv *Conversation, toolset *tools.ToolSet) (*http.Request, []byte, error) {
	payload := map[string]interface{}{
		"model":  p.config.Model,
		"stream": true,
	}
	if last, i := conv.lastAssistant(); last != nil && last.ResponseID != "" {
		payload["previous_response_id"] = last.ResponseID
		payload["input"] = responsesInput(conv.Turns[i+1:])
	} else {
		var input []interface{}
		// Each system block is its own message, for automatic caching.
		for _, text := range systemTexts(conv.System) {
			input = append(input, ResponsesMessage{Role: "system", Content: []ResponsesContentPart{{Type: "input_text", Text: text}}})
		}
		payload["input"] = append(input, responsesInput(conv.Turns)...)
	}
	if p.config.MaxTokens > 0 {
		payload["max_output_tokens"] = p.config.MaxTokens
	}
	if effort := p.config.ReasoningEffort; effort != "" && effort != ReasoningEffortOmit {
		payload["reasoning"] = map[string]interface{}{"effort": string(effort)}
	}

	var requestTools []map[string]interface{}
	if toolset != nil {
		requestTools = toolset.AsOpenAiResponses()
		// Models that require a tool call every turn (e.g. gpt-5.3-codex).
		if p.config.ForceToolCall {
			payload["tool_choice"] = "required"
		}
	}
	if p.config.WebSearchEnabled {
		requestTools = append(requestTools, map[string]interface{}{"type": "web_search_preview"})
	}
	if requestTools != nil {
		payload["tools"] = requestTools
	}

	body, err := json.Marshal(payload)
	if err != nil {
		return nil, nil, err
	}
	req, err := http.NewRequestWithContext(ctx, "POST", p.config.BaseURL+"responses", bytes.NewReader(body))
	if err != nil {
		return nil, nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+p.config.APIKey)
	return req, body, nil
}

// Responses API streaming event types
type ResponsesStreamEvent struct {
	Type           string                `json:"type"`
	SequenceNumber int                   `json:"sequence_number"`
	Response       *ResponsesResponse    `json:"response,omitempty"`
	OutputIndex    int                   `json:"output_index,omitempty"`
	Item           *ResponsesOutputItem  `json:"item,omitempty"`
	ItemId         string                `json:"item_id,omitempty"`
	ContentIndex   int                   `json:"content_index,omitempty"`
	Part           *ResponsesContentPart `json:"part,omitempty"`
	Delta          string                `json:"delta,omitempty"`
	Text           string                `json:"text,omitempty"`
}

type ResponsesResponse struct {
	Id                 string                `json:"id"`
	Object             string                `json:"object"`
	CreatedAt          int64                 `json:"created_at"`
	Status             string                `json:"status"`
	Model              string                `json:"model"`
	Output             []ResponsesOutputItem `json:"output"`
	Usage              *ResponsesUsage       `json:"usage,omitempty"`
	PreviousResponseId *string               `json:"previous_response_id"`
}

type ResponsesOutputItem struct {
	Id      string                 `json:"id"`
	Type    string                 `json:"type"`
	Status  string                 `json:"status"`
	Content []ResponsesContentPart `json:"content"`
	Role    string                 `json:"role"`
	// Tool call fields
	CallId    string `json:"call_id,omitempty"`
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`
}

type ResponsesUsage struct {
	InputTokens         int                          `json:"input_tokens"`
	OutputTokens        int                          `json:"output_tokens"`
	TotalTokens         int                          `json:"total_tokens"`
	InputTokensDetails  *ResponsesInputTokenDetails  `json:"input_tokens_details,omitempty"`
	OutputTokensDetails *ResponsesOutputTokenDetails `json:"output_tokens_details,omitempty"`
	// Cost is OpenRouter's provider-reported USD charge. Pointer so an absent
	// field (every other server) stays distinguishable from a legitimate 0.
	Cost *float64 `json:"cost,omitempty"`
}

type ResponsesInputTokenDetails struct {
	CachedTokens int `json:"cached_tokens"`
}

type ResponsesOutputTokenDetails struct {
	ReasoningTokens int `json:"reasoning_tokens"`
}

func (p openaiResponsesProtocol) readResponse(ctx context.Context, body io.Reader, stream streamSink) (*Turn, *Response, error) {
	ctx, logger, end := instrumentation.GetLogSpan(ctx, "openaiResponses.readResponse")
	defer end()

	reader := bufio.NewReader(body)
	var contentBuilder strings.Builder
	var toolCalls []ToolCall
	var usageData UsageData
	var responseID string
	var outputItems []json.RawMessage // the completed output, as the server sent it
	itemToCallID := make(map[string]string)
	completed := false

	for !completed {
		line, err := reader.ReadString('\n')
		if err != nil {
			if err == io.EOF {
				break
			}
			return nil, nil, err
		}
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")
		if data == "[DONE]" {
			break
		}

		var ev ResponsesStreamEvent
		if err := json.Unmarshal([]byte(data), &ev); err != nil {
			logger.Error(err, "Error unmarshaling stream response", "data", data)
			continue
		}
		if ev.Response != nil && ev.Response.Id != "" {
			responseID = ev.Response.Id
		}

		switch ev.Type {
		case "response.output_text.delta":
			stream.Text(ev.Delta)
			contentBuilder.WriteString(ev.Delta)

		case "response.output_text.done":
			if ev.Text != "" && contentBuilder.String() != ev.Text {
				contentBuilder.Reset()
				contentBuilder.WriteString(ev.Text)
			}

		case "response.output_item.added":
			if ev.Item != nil && ev.Item.Type == "function_call" {
				callID := ev.Item.CallId
				if callID == "" {
					callID = ev.Item.Id
				}
				itemToCallID[ev.Item.Id] = callID
				toolCalls = append(toolCalls, ToolCall{CallId: callID, Name: ev.Item.Name})
			}

		case "response.function_call_arguments.delta":
			// Route by item_id; without one, the delta belongs to the latest call.
			if len(toolCalls) == 0 || ev.Delta == "" {
				continue
			}
			if ev.ItemId == "" {
				toolCalls[len(toolCalls)-1].Args += ev.Delta
				continue
			}
			target := itemToCallID[ev.ItemId]
			for i := range toolCalls {
				if toolCalls[i].CallId == target {
					toolCalls[i].Args += ev.Delta
					break
				}
			}

		case "response.completed":
			completed = true
			if ev.Response == nil {
				continue
			}
			var raw struct {
				Response struct {
					Output []json.RawMessage `json:"output"`
				} `json:"response"`
			}
			if err := json.Unmarshal([]byte(data), &raw); err == nil {
				outputItems = raw.Response.Output
			}
			// PromptTokens = non-cached input only (OpenAI includes cached in input_tokens).
			if u := ev.Response.Usage; u != nil {
				usageData.PromptTokens = u.InputTokens
				usageData.CompletionTokens = u.OutputTokens
				usageData.TotalTokens = u.TotalTokens
				if u.InputTokensDetails != nil {
					usageData.CachedTokens = u.InputTokensDetails.CachedTokens
					usageData.PromptTokens -= usageData.CachedTokens
				}
				if u.OutputTokensDetails != nil {
					usageData.ReasoningTokens = u.OutputTokensDetails.ReasoningTokens
				}
				if u.Cost != nil {
					usageData.Cost = *u.Cost
				}
			}
			// The final output carries each call's name.
			for _, item := range ev.Response.Output {
				if item.Type != "function_call" {
					continue
				}
				target := itemToCallID[item.Id]
				for i := range toolCalls {
					if toolCalls[i].CallId == target {
						toolCalls[i].Name = item.Name
						break
					}
				}
			}

		case "response.failed", "error":
			return nil, nil, fmt.Errorf("responses stream failed: %s", data)

		case "response.incomplete":
			return nil, nil, fmt.Errorf("%w: %s", ErrIncompleteStream, data)
		}
	}
	if !completed {
		return nil, nil, ErrIncompleteStream
	}

	logger.SetValues("llm.prompt_tokens", usageData.PromptTokens, "llm.completion_tokens", usageData.CompletionTokens, "llm.cached_tokens", usageData.CachedTokens, "llm.reasoning_tokens", usageData.ReasoningTokens)

	content := contentBuilder.String()
	turn := &Turn{Role: RoleAssistant, ResponseID: responseID}
	if len(outputItems) > 0 {
		// The turn is the server's output items, each kept raw, in order.
		for _, raw := range outputItems {
			var item struct {
				Type      string                 `json:"type"`
				Content   []ResponsesContentPart `json:"content"`
				CallId    string                 `json:"call_id"`
				Name      string                 `json:"name"`
				Arguments string                 `json:"arguments"`
			}
			if err := json.Unmarshal(raw, &item); err != nil {
				return nil, nil, fmt.Errorf("responses output item: %w", err)
			}
			b := Block{Type: BlockNative, Protocol: ClientTypeOpenAIResponses, Native: raw}
			switch item.Type {
			case "message":
				b.Type = BlockText
				for _, c := range item.Content {
					if c.Type == "output_text" {
						b.Text += c.Text
					}
				}
			case "function_call":
				b.Type, b.ToolCallID, b.ToolName, b.ToolArgs = BlockToolCall, item.CallId, item.Name, item.Arguments
			}
			turn.Blocks = append(turn.Blocks, b)
		}
	} else {
		if content != "" {
			turn.Blocks = append(turn.Blocks, Block{Type: BlockText, Text: content})
		}
		for _, tc := range toolCalls {
			turn.Blocks = append(turn.Blocks, Block{Type: BlockToolCall, ToolCallID: tc.CallId, ToolName: tc.Name, ToolArgs: tc.Args})
		}
	}

	// A response in the non-streaming output format, for logging.
	synthetic := make([]interface{}, 0)
	if len(outputItems) > 0 {
		for _, raw := range outputItems {
			synthetic = append(synthetic, raw)
		}
	} else {
		if content != "" {
			synthetic = append(synthetic, map[string]interface{}{
				"type":    "message",
				"content": []map[string]interface{}{{"type": "output_text", "text": content}},
			})
		}
		for _, tc := range toolCalls {
			synthetic = append(synthetic, map[string]interface{}{
				"type": "function_call", "call_id": tc.CallId, "name": tc.Name, "arguments": tc.Args,
			})
		}
	}
	syntheticResponse, _ := json.Marshal(map[string]interface{}{"output": synthetic})

	return turn, &Response{
		Content:         content,
		ToolCalls:       toolCalls,
		Usage:           usageData,
		RawResponseJSON: syntheticResponse,
	}, nil
}
