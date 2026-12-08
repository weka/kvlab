package llm

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"sort"
	"strings"

	"github.com/weka/go-weka-observability/instrumentation"
	"github.com/weka/kvlab/tools"
)

// GeminiLLMClient is a Chat over Gemini's native streamGenerateContent API.
type GeminiLLMClient struct {
	*chatSession
}

type GeminiStreamMessage struct {
	Candidates    []GeminiCandidate   `json:"candidates"`
	UsageMetadata GeminiUsageMetadata `json:"usageMetadata"`
	ModelVersion  string              `json:"modelVersion"`
}

type GeminiCandidate struct {
	Content      GeminiCandidateContent `json:"content"`
	FinishReason string                 `json:"finishReason"`
}

type GeminiCandidateContent struct {
	Parts []GeminiPart `json:"parts"`
	Role  string       `json:"role"`
}

type GeminiFunctionCall struct {
	Name string      `json:"name"`
	Args interface{} `json:"args"`
}

type GeminiUsageMetadata struct {
	PromptTokenCount        int                 `json:"promptTokenCount"`
	CandidatesTokenCount    int                 `json:"candidatesTokenCount"`
	TotalTokenCount         int                 `json:"totalTokenCount"`
	ThoughtsTokenCount      int                 `json:"thoughtsTokenCount"`
	CachedContentTokenCount int                 `json:"cachedContentTokenCount"`
	PromptTokensDetails     []GeminiTokenDetail `json:"promptTokensDetails"`
	CandidatesTokensDetails []GeminiTokenDetail `json:"candidatesTokensDetails"`
}

type GeminiTokenDetail struct {
	Modality   string `json:"modality"`
	TokenCount int    `json:"tokenCount"`
}

// GeminiMessage represents a message in the conversation
type GeminiMessage struct {
	Role  string       `json:"role,omitempty"`
	Parts []GeminiPart `json:"parts"`
}

// GeminiPart represents a part of a message
type GeminiPart struct {
	Text             string                `json:"text,omitempty"`
	InlineData       *GeminiInlineData     `json:"inlineData,omitempty"`
	FunctionCall     *GeminiFunctionCall   `json:"functionCall,omitempty"`
	FunctionResult   *GeminiFunctionResult `json:"functionResponse,omitempty"`
	ThoughtSignature string                `json:"thoughtSignature,omitempty"`
}

// GeminiInlineData represents inline data (images, files)
type GeminiInlineData struct {
	MimeType string `json:"mimeType"`
	Data     string `json:"data"` // base64 encoded
}

// GeminiFunctionCall represents a function call
// GeminiFunctionResult represents a function result
type GeminiFunctionResult struct {
	Name     string                 `json:"name"`
	Response map[string]interface{} `json:"response,omitempty"`
}

// GeminiFunctionDeclaration represents a function declaration
type GeminiFunctionDeclaration struct {
	Name        string                 `json:"name"`
	Description string                 `json:"description"`
	Parameters  map[string]interface{} `json:"parameters"`
}

// GeminiTool represents a tool
type GeminiTool struct {
	FunctionDeclarations []GeminiFunctionDeclaration `json:"functionDeclarations"`
}

// NewGeminiLLMClient creates a new GeminiLLMClient with streaming support
func NewGeminiLLMClient(config LLMConfig) Chat {
	if config.MaxTokens == 0 {
		config.MaxTokens = 64000
	}
	return &GeminiLLMClient{newChatSession(config, geminiProtocol{config: config})}
}

// geminiProtocol renders conversations as Gemini contents.
type geminiProtocol struct {
	config LLMConfig
}

func (geminiProtocol) clientType() ClientType { return ClientTypeGeminiNative }
func (geminiProtocol) providerName() string   { return "Gemini" }

// geminiParts renders the blocks of turn i. Gemini answers a function call by
// the function's name, which is resolved from the call the result answers.
func geminiParts(conv *Conversation, i int) ([]GeminiPart, error) {
	var parts []GeminiPart
	for _, b := range conv.Turns[i].Blocks {
		switch b.Type {
		case BlockText:
			if b.Text == "" {
				continue
			}
			part := GeminiPart{Text: b.Text}
			if b.Protocol == ClientTypeGeminiNative {
				part.ThoughtSignature = b.Signature
			}
			parts = append(parts, part)
		case BlockImage, BlockFile:
			if len(b.Data) == 0 {
				return nil, fmt.Errorf("%s content has no data", b.Type)
			}
			parts = append(parts, GeminiPart{InlineData: &GeminiInlineData{MimeType: b.MimeType, Data: base64.StdEncoding.EncodeToString(b.Data)}})
		case BlockToolCall:
			var args interface{}
			if err := json.Unmarshal(validArgs(b.ToolArgs), &args); err != nil {
				return nil, err
			}
			part := GeminiPart{FunctionCall: &GeminiFunctionCall{Name: b.ToolName, Args: args}}
			if b.Protocol == ClientTypeGeminiNative {
				part.ThoughtSignature = b.Signature
			}
			parts = append(parts, part)
		case BlockToolResult:
			parts = append(parts, GeminiPart{FunctionResult: &GeminiFunctionResult{
				Name:     conv.toolNameFor(i, b.ToolCallID),
				Response: map[string]interface{}{"result": b.Text},
			}})
		}
	}
	return parts, nil
}

func (p geminiProtocol) newRequest(ctx context.Context, conv *Conversation, toolset *tools.ToolSet) (*http.Request, []byte, error) {
	contents := make([]GeminiMessage, 0, len(conv.Turns))
	for i, t := range conv.Turns {
		parts, err := geminiParts(conv, i)
		if err != nil {
			return nil, nil, fmt.Errorf("failed to convert content: %w", err)
		}
		if len(parts) == 0 {
			continue
		}
		role := "user"
		if t.Role == RoleAssistant {
			role = "model"
		}
		contents = append(contents, GeminiMessage{Role: role, Parts: parts})
	}

	generationConfig := map[string]interface{}{"maxOutputTokens": p.config.MaxTokens}
	// Gemini 2.5/3 Pro cannot disable thinking (a zero budget is ignored there);
	// 2.5 Flash can.
	switch p.config.ReasoningEffort {
	case ReasoningEffortNone:
		generationConfig["thinkingConfig"] = map[string]interface{}{"thinkingBudget": 0}
	case ReasoningEffortLow:
		generationConfig["thinkingConfig"] = map[string]interface{}{"thinkingBudget": 1024}
	case ReasoningEffortMedium:
		generationConfig["thinkingConfig"] = map[string]interface{}{"thinkingBudget": 8192}
	case ReasoningEffortHigh:
		generationConfig["thinkingConfig"] = map[string]interface{}{"thinkingBudget": 24576}
	}

	payload := map[string]interface{}{
		"contents":         contents,
		"generationConfig": generationConfig,
	}
	if system := systemTexts(conv.System); len(system) > 0 {
		parts := make([]map[string]interface{}, len(system))
		for i, text := range system {
			parts[i] = map[string]interface{}{"text": text}
		}
		payload["system_instruction"] = map[string]interface{}{"parts": parts}
	}

	var requestTools []interface{}
	if toolset != nil && len(toolset.Tools) > 0 {
		for _, t := range convertGeminiToolset(toolset) {
			requestTools = append(requestTools, t)
		}
		if len(requestTools) > 0 {
			// AUTO, not ANY: the model decides when to stop calling tools.
			payload["tool_config"] = map[string]interface{}{
				"function_calling_config": map[string]interface{}{"mode": "AUTO"},
			}
		}
	}
	if p.config.WebSearchEnabled {
		requestTools = append(requestTools, map[string]interface{}{"google_search": map[string]interface{}{}})
	}
	if len(requestTools) > 0 {
		payload["tools"] = requestTools
	}

	body, err := json.Marshal(payload)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to marshal request: %w", err)
	}
	if os.Getenv("GEMINI_DEBUG_RESPONSES") == "true" {
		cyan(fmt.Sprintf("[GEMINI DEBUG] Outgoing request body: %s\n", string(body)))
	}

	baseURL := p.config.BaseURL
	if baseURL == "" {
		baseURL = "https://generativelanguage.googleapis.com"
	}
	apiURL := fmt.Sprintf("%s/v1beta/models/%s:streamGenerateContent", baseURL, p.config.Model)
	req, err := http.NewRequestWithContext(ctx, "POST", apiURL, bytes.NewReader(body))
	if err != nil {
		return nil, nil, fmt.Errorf("failed to create request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	// The key goes in a header, not the URL, so request logs never carry it.
	req.Header.Set("x-goog-api-key", p.config.APIKey)
	return req, body, nil
}

func (p geminiProtocol) readResponse(ctx context.Context, body io.Reader, stream streamSink) (*Turn, *Response, error) {
	ctx, span, end := instrumentation.GetLogSpan(ctx, "gemini.readResponse")
	defer end()
	debug := os.Getenv("GEMINI_DEBUG_RESPONSES") == "true"

	var responseContent strings.Builder
	var textSignature string
	var toolCalls []ToolCall
	var functionCallParts []GeminiPart
	var usageData UsageData

	// The stream is one JSON array of chunks; it is complete when the array closes.
	dec := json.NewDecoder(body)
	token, err := dec.Token()
	if err != nil {
		return nil, nil, fmt.Errorf("failed to read opening token: %w", err)
	}
	if delim, ok := token.(json.Delim); !ok || delim != '[' {
		return nil, nil, fmt.Errorf("expected '[' at start of array, got %v", token)
	}
	for dec.More() {
		var streamMsg GeminiStreamMessage
		if err := dec.Decode(&streamMsg); err != nil {
			return nil, nil, fmt.Errorf("failed to decode message: %w", err)
		}
		if debug {
			msgJSON, _ := json.MarshalIndent(streamMsg, "", "  ")
			cyan(fmt.Sprintf("[GEMINI DEBUG] Stream message: %s\n", string(msgJSON)))
		}

		// PromptTokens = non-cached input only (Gemini includes cached in PromptTokenCount).
		if streamMsg.UsageMetadata.TotalTokenCount > 0 {
			usageData.PromptTokens = streamMsg.UsageMetadata.PromptTokenCount
			usageData.CompletionTokens = streamMsg.UsageMetadata.CandidatesTokenCount
			usageData.TotalTokens = streamMsg.UsageMetadata.TotalTokenCount
			usageData.ReasoningTokens = streamMsg.UsageMetadata.ThoughtsTokenCount
			usageData.CachedTokens = streamMsg.UsageMetadata.CachedContentTokenCount
			usageData.PromptTokens -= usageData.CachedTokens
			if debug {
				yellow(fmt.Sprintf("[GEMINI DEBUG] Usage: Prompt=%d, Completion=%d, Total=%d, Reasoning=%d, Cached=%d\n",
					usageData.PromptTokens, usageData.CompletionTokens, usageData.TotalTokens,
					usageData.ReasoningTokens, usageData.CachedTokens))
			}
		}

		if len(streamMsg.Candidates) == 0 {
			continue
		}
		for _, part := range streamMsg.Candidates[0].Content.Parts {
			if part.Text != "" {
				responseContent.WriteString(part.Text)
				stream.Text(part.Text)
				if part.ThoughtSignature != "" {
					textSignature = part.ThoughtSignature
				}
			}
			if part.FunctionCall != nil {
				functionCallParts = append(functionCallParts, part)
				argsJSON, err := json.Marshal(part.FunctionCall.Args)
				if err != nil {
					argsJSON = []byte("{}")
				}
				// Gemini issues no call IDs; index-based IDs keep calls to the
				// same tool apart within a turn.
				toolCalls = append(toolCalls, ToolCall{
					Name:   part.FunctionCall.Name,
					Args:   string(argsJSON),
					CallId: fmt.Sprintf("call_%d", len(toolCalls)),
				})
			}
		}
	}
	if token, err := dec.Token(); err != nil || token != json.Delim(']') {
		return nil, nil, ErrIncompleteStream
	}

	span.SetValues("llm.prompt_tokens", usageData.PromptTokens, "llm.completion_tokens", usageData.CompletionTokens, "llm.cached_tokens", usageData.CachedTokens, "llm.reasoning_tokens", usageData.ReasoningTokens)

	turn := &Turn{Role: RoleAssistant}
	if responseContent.Len() > 0 {
		turn.Blocks = append(turn.Blocks, Block{Type: BlockText, Text: responseContent.String(), Signature: textSignature, Protocol: ClientTypeGeminiNative})
	}
	for i, tc := range toolCalls {
		// Gemini requires each call's thought signature back on later turns.
		turn.Blocks = append(turn.Blocks, Block{
			Type: BlockToolCall, ToolCallID: tc.CallId, ToolName: tc.Name, ToolArgs: tc.Args,
			Signature: functionCallParts[i].ThoughtSignature, Protocol: ClientTypeGeminiNative,
		})
	}

	// The stream is an array of chunks; a response in the non-streaming format
	// is synthesized for logging and legacy state recovery.
	var parts []map[string]interface{}
	if responseContent.Len() > 0 {
		parts = append(parts, map[string]interface{}{"text": responseContent.String()})
	}
	for _, part := range functionCallParts {
		syntheticPart := map[string]interface{}{"functionCall": part.FunctionCall}
		if part.ThoughtSignature != "" {
			syntheticPart["thoughtSignature"] = part.ThoughtSignature
		}
		parts = append(parts, syntheticPart)
	}
	syntheticResponse, _ := json.Marshal(map[string]interface{}{
		"candidates": []interface{}{
			map[string]interface{}{"content": map[string]interface{}{"role": "model", "parts": parts}},
		},
	})

	return turn, &Response{
		Content:         responseContent.String(),
		ToolCalls:       toolCalls,
		Usage:           usageData,
		RawResponseJSON: syntheticResponse,
	}, nil
}

// convertToolset converts a ToolSet to Gemini tools format
func convertGeminiToolset(toolset *tools.ToolSet) []GeminiTool {
	var geminiTools []GeminiTool
	if toolset == nil {
		return geminiTools
	}

	for _, tool := range toolset.SortedTools() {
		// Create function declaration
		functionDeclaration := GeminiFunctionDeclaration{
			Name:        tool.Name,
			Description: tool.Description,
			Parameters: map[string]interface{}{
				"type":       "object",
				"properties": make(map[string]interface{}),
				"required":   tool.Required,
			},
		}

		// Convert properties
		properties := functionDeclaration.Parameters["properties"].(map[string]interface{})
		propKeys := make([]string, 0, len(tool.Properties))
		for k := range tool.Properties {
			propKeys = append(propKeys, k)
		}
		sort.Strings(propKeys)
		for _, propName := range propKeys {
			propDef := tool.Properties[propName]
			propMap := map[string]interface{}{
				"type":        propDef.Type,
				"description": propDef.Description,
			}

			// Handle array items
			if propDef.Type == "array" && propDef.Items != nil {
				propMap["items"] = map[string]interface{}{
					"type": propDef.Items.Type,
				}
				if propDef.Items.Description != "" {
					propMap["items"].(map[string]interface{})["description"] = propDef.Items.Description
				}
			}

			//TODO: WARN: Gemini API requires Objects to be well-typed, i.e describing all keys, additional properties also are not supported
			// meaning, we cannot use it for plan executor which has Object for inputs
			// will either have to hack it to be in different format, or alternatively generate tool per next step. Which is really not fun and bans more dynamic use of steps by agent, like re-writing them on the flight
			// we dont have deep structures now, so assuming used only as a map
			//if propDef.Type == "object" && propDef.Items != nil {
			// delete(propMap, "items")
			// propMap["additionalProperties"] = map[string]interface{}{
			//    "type":        propDef.Items.Type,
			//    "description": propDef.Items.Description,
			// }
			//}

			// Handle enum values
			if len(propDef.Enum) > 0 {
				propMap["enum"] = propDef.Enum
			}

			properties[propName] = propMap
		}

		// Add function declaration to tools
		geminiTools = append(geminiTools, GeminiTool{
			FunctionDeclarations: []GeminiFunctionDeclaration{functionDeclaration},
		})
	}

	return geminiTools
}
