package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"sort"
	"strings"

	"github.com/weka/go-weka-observability/instrumentation"
	"github.com/weka/kvlab/tools"
)

type ChatMessage struct {
	Role       string `json:"role"`
	ToolCallId string `json:"tool_call_id,omitempty"`
	Content    string `json:"content,omitempty"`
}

type OpenAIFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type OpenAIFunctionCall struct {
	Id       string         `json:"id"`
	Type     string         `json:"type"`
	Function OpenAIFunction `json:"function"`
}

type OpenaiMessage struct {
	Role         string               `json:"role"`
	Content      interface{}          `json:"content,omitempty"`
	ToolCallId   string               `json:"tool_call_id,omitempty"`
	FunctionCall []OpenAIFunctionCall `json:"tool_calls,omitempty"`
}

// OpenAiChat is a Chat over the OpenAI Chat Completions API and the servers
// compatible with it (vLLM, SGLang, OpenRouter, Groq).
type OpenAiChat struct {
	*chatSession
}

func NewOpenAiLLMClient(llmConfig LLMConfig) Chat {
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
	return &OpenAiChat{newChatSession(llmConfig, openaiChatProtocol{config: llmConfig})}
}

// openaiChatProtocol renders conversations as Chat Completions requests.
type openaiChatProtocol struct {
	config LLMConfig
}

func (openaiChatProtocol) clientType() ClientType { return ClientTypeOpenAI }
func (openaiChatProtocol) providerName() string   { return "OpenAI" }

// openaiUserContent renders user content: a lone text block as a plain string
// (what every compatible server accepts), anything else as a content array.
func openaiUserContent(blocks []Block) interface{} {
	if len(blocks) == 1 && blocks[0].Type == BlockText {
		return blocks[0].Text
	}
	parts := make([]map[string]interface{}, 0, len(blocks))
	for _, b := range blocks {
		switch b.Type {
		case BlockText:
			parts = append(parts, map[string]interface{}{"type": "text", "text": b.Text})
		case BlockImage:
			url := b.URL
			if url == "" && len(b.Data) > 0 {
				url = fmt.Sprintf("data:%s;base64,%s", b.MimeType, encodeBase64(b.Data))
			}
			if url != "" {
				parts = append(parts, map[string]interface{}{"type": "image_url", "image_url": map[string]interface{}{"url": url}})
			}
		case BlockFile:
			// PDFs go the same way as images, as a base64 data URL.
			if len(b.Data) > 0 {
				url := fmt.Sprintf("data:%s;base64,%s", b.MimeType, encodeBase64(b.Data))
				parts = append(parts, map[string]interface{}{"type": "image_url", "image_url": map[string]interface{}{"url": url}})
			}
		}
	}
	return parts
}

// openaiMessages renders the conversation as Chat Completions messages. Tool
// results become "tool" messages ahead of the user content of their turn.
func openaiMessages(conv *Conversation) []OpenaiMessage {
	var msgs []OpenaiMessage
	for _, text := range systemTexts(conv.System) {
		msgs = append(msgs, OpenaiMessage{Role: "system", Content: text})
	}
	for _, t := range conv.Turns {
		switch t.Role {
		case RoleUser:
			var content []Block
			for _, b := range t.Blocks {
				if b.Type == BlockToolResult {
					msgs = append(msgs, OpenaiMessage{Role: "tool", ToolCallId: b.ToolCallID, Content: b.Text})
				} else {
					content = append(content, b)
				}
			}
			if len(content) > 0 {
				msgs = append(msgs, OpenaiMessage{Role: "user", Content: openaiUserContent(content)})
			}
		case RoleAssistant:
			msg := OpenaiMessage{Role: "assistant", Content: textOf(t.Blocks)}
			for _, b := range t.Blocks {
				if b.Type == BlockToolCall {
					msg.FunctionCall = append(msg.FunctionCall, OpenAIFunctionCall{
						Id:       b.ToolCallID,
						Type:     "function",
						Function: OpenAIFunction{Name: b.ToolName, Arguments: b.ToolArgs},
					})
				}
			}
			msgs = append(msgs, msg)
		}
	}
	return msgs
}

func (p openaiChatProtocol) newRequest(ctx context.Context, conv *Conversation, toolset *tools.ToolSet) (*http.Request, []byte, error) {
	maxTokensKey := "max_completion_tokens"
	if p.config.UseCompatMaxTokens {
		maxTokensKey = "max_tokens"
	}
	payload := map[string]interface{}{
		"model":          p.config.Model,
		maxTokensKey:     p.config.MaxTokens,
		"messages":       openaiMessages(conv),
		"stream":         true,
		"stream_options": map[string]interface{}{"include_usage": true},
	}
	if toolset != nil {
		payload["tools"] = toolset.AsOpenAi()
	}
	if value, ok := ResolveReasoningEffort(p.config.ReasoningEffort); ok {
		payload["reasoning_effort"] = value
	}
	if p.config.Thinking != "" {
		payload["thinking"] = p.config.Thinking
	}
	// Extra body parameters (e.g. OpenRouter provider preferences).
	for key, value := range p.config.ExtraBodyParams {
		payload[key] = value
	}

	body, err := json.Marshal(payload)
	if err != nil {
		return nil, nil, err
	}
	req, err := http.NewRequestWithContext(ctx, "POST", p.config.BaseURL+"chat/completions", bytes.NewReader(body))
	if err != nil {
		return nil, nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+p.config.APIKey)
	return req, body, nil
}

func (p openaiChatProtocol) readResponse(ctx context.Context, body io.Reader, stream streamSink) (*Turn, *Response, error) {
	ctx, logger, end := instrumentation.GetLogSpan(ctx, "openai.readResponse")
	defer end()

	reader := bufio.NewReader(body)
	var contentBuilder, thinkingBuilder strings.Builder
	toolCallsByIndex := make(map[int]*ToolCall)
	var usageData UsageData
	// A turn is complete at [DONE]; a finish_reason also proves the model
	// finished, for servers that close the stream without [DONE].
	done, finished := false, false

	for !done {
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
			done = true
			break
		}

		var streamResp OpenAIStreamResponse
		if err := json.Unmarshal([]byte(data), &streamResp); err != nil {
			logger.Error(err, "Error unmarshaling stream response", "data", data)
			return nil, nil, fmt.Errorf("error unmarshaling stream response: %v", err)
		}

		// PromptTokens = non-cached input only (OpenAI includes cached in prompt_tokens).
		if streamResp.Usage != nil {
			usageData.PromptTokens = streamResp.Usage.PromptTokens
			usageData.CompletionTokens = streamResp.Usage.CompletionTokens
			usageData.TotalTokens = streamResp.Usage.TotalTokens
			if streamResp.Usage.PromptDetails != nil {
				usageData.CachedTokens = streamResp.Usage.PromptDetails.CachedTokens
				usageData.PromptTokens -= usageData.CachedTokens
			}
			if streamResp.Usage.CompletionDetails != nil {
				usageData.ReasoningTokens = streamResp.Usage.CompletionDetails.ReasoningTokens
			}
			if kv := streamResp.Usage.KV(); kv != nil {
				usageData.KV = kv
			}
			if v, ok := streamResp.Usage.Cost.Value(); ok {
				usageData.Cost = &v
			}
		}
		if streamResp.SGLExt != nil && streamResp.SGLExt.CachedTokensDetails != nil {
			usageData.CachedDetails = streamResp.SGLExt.CachedTokensDetails
		}
		if len(streamResp.Choices) == 0 {
			continue // usage-only chunk
		}

		choice := streamResp.Choices[0]
		if choice.FinishReason != "" {
			finished = true
		}
		delta := choice.Delta
		// OpenAI streams reasoning as "reasoning_content", vLLM as "reasoning".
		reasoningChunk := delta.ReasoningContent
		if reasoningChunk == "" {
			reasoningChunk = delta.Reasoning
		}
		if reasoningChunk != "" {
			stream.Thinking(reasoningChunk)
			thinkingBuilder.WriteString(reasoningChunk)
		}
		if delta.Content != "" {
			stream.Text(delta.Content)
			contentBuilder.WriteString(delta.Content)
		}
		for _, tc := range delta.ToolCalls {
			call, exists := toolCallsByIndex[tc.Index]
			if !exists {
				toolCallsByIndex[tc.Index] = &ToolCall{CallId: tc.Id, Name: tc.Function.Name, Args: tc.Function.Arguments}
				continue
			}
			if tc.Function.Name != "" {
				call.Name = tc.Function.Name
			}
			call.Args += tc.Function.Arguments
		}
	}
	if !done && !finished {
		return nil, nil, ErrIncompleteStream
	}

	logger.SetValues("llm.prompt_tokens", usageData.PromptTokens, "llm.completion_tokens", usageData.CompletionTokens, "llm.cached_tokens", usageData.CachedTokens, "llm.reasoning_tokens", usageData.ReasoningTokens)

	// Tool calls in the order the model issued them.
	indexes := make([]int, 0, len(toolCallsByIndex))
	for i := range toolCallsByIndex {
		indexes = append(indexes, i)
	}
	sort.Ints(indexes)
	var toolCalls []ToolCall
	for _, i := range indexes {
		toolCalls = append(toolCalls, *toolCallsByIndex[i])
	}

	content := contentBuilder.String()
	turn := &Turn{Role: RoleAssistant}
	if thinking := thinkingBuilder.String(); thinking != "" {
		turn.Blocks = append(turn.Blocks, Block{Type: BlockThinking, Text: thinking, Protocol: ClientTypeOpenAI})
	}
	if content != "" {
		turn.Blocks = append(turn.Blocks, Block{Type: BlockText, Text: content})
	}
	for _, tc := range toolCalls {
		turn.Blocks = append(turn.Blocks, Block{Type: BlockToolCall, ToolCallID: tc.CallId, ToolName: tc.Name, ToolArgs: tc.Args})
	}

	// The raw SSE stream is not valid JSON; a response in the non-streaming
	// format is synthesized for logging and legacy state recovery.
	syntheticMsg := map[string]interface{}{"role": "assistant", "content": content}
	if len(toolCalls) > 0 {
		tcList := make([]map[string]interface{}, len(toolCalls))
		for i, tc := range toolCalls {
			tcList[i] = map[string]interface{}{
				"id":       tc.CallId,
				"type":     "function",
				"function": map[string]interface{}{"name": tc.Name, "arguments": tc.Args},
			}
		}
		syntheticMsg["tool_calls"] = tcList
	}
	syntheticResponse, _ := json.Marshal(map[string]interface{}{
		"choices": []interface{}{map[string]interface{}{"message": syntheticMsg}},
	})

	return turn, &Response{
		Content:         content,
		Thinking:        thinkingBuilder.String(),
		ToolCalls:       toolCalls,
		Usage:           usageData,
		RawResponseJSON: syntheticResponse,
	}, nil
}

type OpenAIStreamChoice struct {
	Index        int    `json:"index"`
	FinishReason string `json:"finish_reason"`
	Delta        struct {
		Role             string                 `json:"role"`
		Content          string                 `json:"content"`
		ReasoningContent string                 `json:"reasoning_content"`
		Reasoning        string                 `json:"reasoning"` // vLLM uses "reasoning" instead of "reasoning_content"
		ToolCalls        []OpenAIStreamToolCall `json:"tool_calls"`
		Refusal          *string                `json:"refusal"`
	} `json:"delta"`
}

type OpenAIStreamToolCall struct {
	Index    int    `json:"index"`
	Id       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type OpenAIStreamResponse struct {
	Id                string               `json:"id"`
	Object            string               `json:"object"`
	Created           int64                `json:"created"`
	Model             string               `json:"model"`
	ServiceTier       string               `json:"service_tier"`
	SystemFingerprint string               `json:"system_fingerprint"`
	Choices           []OpenAIStreamChoice `json:"choices"`
	Usage             *OpenAIUsage         `json:"usage,omitempty"`
	// SGLExt carries SGLang's extension block. With return_cached_tokens_details
	// set, the per-tier cached-token breakdown arrives here, in a chunk of its
	// own (possibly with empty choices) or alongside the final usage chunk.
	SGLExt *SGLExt `json:"sglext,omitempty"`
}

// SGLExt is the "sglext" object SGLang adds to chat completion responses.
type SGLExt struct {
	CachedTokensDetails *CachedTokensDetails `json:"cached_tokens_details,omitempty"`
}

// OpenAIUsage represents the usage data from OpenAI API responses
type OpenAIUsage struct {
	PromptTokens      int                           `json:"prompt_tokens"`
	CompletionTokens  int                           `json:"completion_tokens"`
	TotalTokens       int                           `json:"total_tokens"`
	PromptDetails     *OpenAIPromptTokenDetails     `json:"prompt_tokens_details,omitempty"`
	CompletionDetails *OpenAICompletionTokenDetails `json:"completion_tokens_details,omitempty"`
	// Timings is vLLM's vllm_request_timings (--enable-request-kv-details).
	Timings *RequestTimings `json:"vllm_request_timings,omitempty"`
	// Cost is the provider-reported USD charge when the server reports one;
	// Value reports ok=false otherwise.
	Cost ReportedCost `json:"cost"`
}

// ReportedCost is a provider-reported USD charge: a JSON number, or absent /
// not a number. OpenAI-compatible servers disagree on usage.cost's meaning
// (Perplexity sends an object with total_cost), so a non-number must never
// fail decoding of the rest of the usage; it just leaves the cost not
// reported. Pointer-free with a Set flag so "absent" (including null) cannot
// be mistaken for a reported $0.
type ReportedCost struct {
	USD float64
	Set bool
}

// Value returns the reported charge and whether the server reported one.
func (c ReportedCost) Value() (float64, bool) { return c.USD, c.Set }

// UnmarshalJSON reads a JSON number as a reported charge and ignores any
// other shape (null, string, object, array, bool) as not reported. A plain
// float64 field would also accept null as 0 and an object would fail the
// whole response's decode.
func (c *ReportedCost) UnmarshalJSON(b []byte) error {
	t := bytes.TrimSpace(b)
	if len(t) == 0 || (t[0] != '-' && (t[0] < '0' || t[0] > '9')) {
		return nil
	}
	var v float64
	if err := json.Unmarshal(t, &v); err != nil {
		return nil
	}
	c.USD, c.Set = v, true
	return nil
}

// KV returns the per-request KV details vLLM attached to this usage, or nil.
func (u *OpenAIUsage) KV() *KVDetails {
	if u == nil {
		return nil
	}
	var src *KVSources
	var rc *KVRecompute
	if u.PromptDetails != nil {
		src, rc = u.PromptDetails.KVSources, u.PromptDetails.KVRecompute
	}
	return NewKVDetails(src, rc, u.Timings)
}

type OpenAIPromptTokenDetails struct {
	CachedTokens int `json:"cached_tokens"`
	AudioTokens  int `json:"audio_tokens"`
	// KVSources and KVRecompute are vLLM's --enable-request-kv-details
	// extension; nil from every other server.
	KVSources   *KVSources   `json:"kv_sources,omitempty"`
	KVRecompute *KVRecompute `json:"kv_recompute,omitempty"`
}

type OpenAICompletionTokenDetails struct {
	ReasoningTokens          int `json:"reasoning_tokens"`
	AudioTokens              int `json:"audio_tokens"`
	AcceptedPredictionTokens int `json:"accepted_prediction_tokens"`
	RejectedPredictionTokens int `json:"rejected_prediction_tokens"`
}

// encodeBase64 encodes byte data to base64 string
func encodeBase64(data []byte) string {
	return base64.StdEncoding.EncodeToString(data)
}

// Transcribe sends audio data to OpenAI Whisper API for transcription
func (l *OpenAiChat) Transcribe(ctx context.Context, audioData []byte, format string) (string, error) {
	ctx, logger, end := instrumentation.GetLogSpan(ctx, "OpenAiChat.Transcribe")
	defer end()

	logger.Debug("Transcribing audio", "format", format, "size", len(audioData))

	// Create multipart form data
	var requestBody bytes.Buffer
	multipartWriter := multipart.NewWriter(&requestBody)

	// Add the audio file
	filename := fmt.Sprintf("audio.%s", format)
	fileWriter, err := multipartWriter.CreateFormFile("file", filename)
	if err != nil {
		return "", fmt.Errorf("failed to create form file: %w", err)
	}
	if _, err := fileWriter.Write(audioData); err != nil {
		return "", fmt.Errorf("failed to write audio data: %w", err)
	}

	// Add the model field
	if err := multipartWriter.WriteField("model", "whisper-1"); err != nil {
		return "", fmt.Errorf("failed to write model field: %w", err)
	}

	// Close the multipart writer to finalize the request body
	if err := multipartWriter.Close(); err != nil {
		return "", fmt.Errorf("failed to close multipart writer: %w", err)
	}

	// Create the HTTP request
	req, err := http.NewRequestWithContext(ctx, "POST", l.config.BaseURL+"audio/transcriptions", &requestBody)
	if err != nil {
		return "", fmt.Errorf("failed to create request: %w", err)
	}
	req.Header.Set("Content-Type", multipartWriter.FormDataContentType())
	req.Header.Set("Authorization", "Bearer "+l.config.APIKey)

	// Log the HTTP request (without body since it's binary)
	LogHTTPRequest(ctx, req, []byte("[binary audio data]"))

	// Send the request
	resp, err := l.httpClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("request failed: %w", err)
	}

	// Wrap response body with logging wrapper
	resp.Body = NewLoggingResponseBody(ctx, resp.Body, resp.StatusCode, resp.Header)
	defer resp.Body.Close()

	// Read the response body
	responseBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", fmt.Errorf("failed to read response: %w", err)
	}

	// Check for non-200 status codes
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("Whisper API error: status %d, body: %s", resp.StatusCode, string(responseBytes))
	}

	// Parse the response
	var result struct {
		Text string `json:"text"`
	}
	if err := json.Unmarshal(responseBytes, &result); err != nil {
		return "", fmt.Errorf("failed to parse response: %w", err)
	}

	logger.Debug("Transcription successful", "text_length", len(result.Text))
	return result.Text, nil
}
