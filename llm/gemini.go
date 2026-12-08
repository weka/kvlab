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

// geminiContent is one rendered turn; parts stay raw so a part the server
// produced goes back byte for byte.
type geminiContent struct {
	Role  string            `json:"role,omitempty"`
	Parts []json.RawMessage `json:"parts"`
}

// geminiParts renders the blocks of turn i. Gemini answers a function call by
// the function's name, which is resolved from the call the result answers.
func geminiParts(conv *Conversation, i int) ([]json.RawMessage, error) {
	var parts []json.RawMessage
	add := func(part GeminiPart) error {
		raw, err := json.Marshal(part)
		if err != nil {
			return err
		}
		parts = append(parts, raw)
		return nil
	}
	for _, b := range conv.Turns[i].Blocks {
		if b.Protocol == ClientTypeGeminiNative && len(b.Native) > 0 {
			parts = append(parts, b.Native)
			continue
		}
		var err error
		switch b.Type {
		case BlockText:
			if b.Text != "" {
				err = add(GeminiPart{Text: b.Text})
			}
		case BlockImage, BlockFile:
			if len(b.Data) == 0 {
				return nil, fmt.Errorf("%s content has no data", b.Type)
			}
			err = add(GeminiPart{InlineData: &GeminiInlineData{MimeType: b.MimeType, Data: base64.StdEncoding.EncodeToString(b.Data)}})
		case BlockToolCall:
			err = add(GeminiPart{FunctionCall: &GeminiFunctionCall{Name: b.ToolName, Args: validArgs(b.ToolArgs)}})
		case BlockToolResult:
			err = add(GeminiPart{FunctionResult: &GeminiFunctionResult{
				Name:     conv.toolNameFor(i, b.ToolCallID),
				Response: map[string]interface{}{"result": b.Text},
			}})
		}
		if err != nil {
			return nil, err
		}
	}
	return parts, nil
}

// geminiThinkingConfig renders the configured reasoning effort.
//
// Budget control (Gemini 2.5) sets thinkingBudget; 0 disables thinking where
// the model allows it. Level control (Gemini 3 and later) sets thinkingLevel;
// "none" maps to low, the lowest level every such model accepts (Gemini 4
// cannot disable thinking and rejects "minimal").
func geminiThinkingConfig(config LLMConfig) map[string]interface{} {
	effort := config.ReasoningEffort
	if config.ReasoningControl == ReasoningControlLevel {
		switch effort {
		case "", ReasoningEffortOmit:
			return nil
		case ReasoningEffortNone:
			return map[string]interface{}{"thinkingLevel": "low"}
		default:
			return map[string]interface{}{"thinkingLevel": string(effort)}
		}
	}
	budget, ok := map[ReasoningEffort]int{ReasoningEffortNone: 0, ReasoningEffortLow: 1024, ReasoningEffortMedium: 8192, ReasoningEffortHigh: 24576}[effort]
	if !ok {
		return nil
	}
	return map[string]interface{}{"thinkingBudget": budget}
}

func (p geminiProtocol) newRequest(ctx context.Context, conv *Conversation, toolset *tools.ToolSet) (*http.Request, []byte, error) {
	contents := make([]geminiContent, 0, len(conv.Turns))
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
		contents = append(contents, geminiContent{Role: role, Parts: parts})
	}

	generationConfig := map[string]interface{}{"maxOutputTokens": p.config.MaxTokens}
	if thinking := geminiThinkingConfig(p.config); thinking != nil {
		generationConfig["thinkingConfig"] = thinking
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

	// The model turn as the server sent it: each part raw, in order. Text
	// streams as fragments of one part; consecutive fragments are joined into
	// the first one, keeping its keys and order.
	type modelPart struct {
		raw  json.RawMessage
		text *strings.Builder // non-nil for a text part still collecting fragments
		sig  string
		call *ToolCall
	}
	var modelParts []*modelPart
	var responseContent strings.Builder
	var toolCalls []ToolCall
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
		var chunk struct {
			Candidates []struct {
				Content struct {
					Parts []json.RawMessage `json:"parts"`
				} `json:"content"`
			} `json:"candidates"`
			UsageMetadata GeminiUsageMetadata `json:"usageMetadata"`
		}
		if err := dec.Decode(&chunk); err != nil {
			return nil, nil, fmt.Errorf("failed to decode message: %w", err)
		}
		if debug {
			msgJSON, _ := json.MarshalIndent(chunk, "", "  ")
			cyan(fmt.Sprintf("[GEMINI DEBUG] Stream message: %s\n", string(msgJSON)))
		}

		// PromptTokens = non-cached input only (Gemini includes cached in PromptTokenCount).
		if u := chunk.UsageMetadata; u.TotalTokenCount > 0 {
			usageData.PromptTokens = u.PromptTokenCount
			usageData.CompletionTokens = u.CandidatesTokenCount
			usageData.TotalTokens = u.TotalTokenCount
			usageData.ReasoningTokens = u.ThoughtsTokenCount
			usageData.CachedTokens = u.CachedContentTokenCount
			usageData.PromptTokens -= usageData.CachedTokens
			if debug {
				yellow(fmt.Sprintf("[GEMINI DEBUG] Usage: Prompt=%d, Completion=%d, Total=%d, Reasoning=%d, Cached=%d\n",
					usageData.PromptTokens, usageData.CompletionTokens, usageData.TotalTokens,
					usageData.ReasoningTokens, usageData.CachedTokens))
			}
		}
		if len(chunk.Candidates) == 0 {
			continue
		}
		for _, raw := range chunk.Candidates[0].Content.Parts {
			var part struct {
				Text             string `json:"text"`
				ThoughtSignature string `json:"thoughtSignature"`
				FunctionCall     *struct {
					Name string          `json:"name"`
					Args json.RawMessage `json:"args"`
				} `json:"functionCall"`
			}
			if err := json.Unmarshal(raw, &part); err != nil {
				return nil, nil, fmt.Errorf("failed to decode part: %w", err)
			}
			switch {
			case part.FunctionCall != nil:
				args := string(part.FunctionCall.Args)
				if args == "" || args == "null" {
					args = "{}"
				}
				// Gemini issues no call IDs; index-based IDs keep calls to the
				// same tool apart within a turn.
				call := ToolCall{Name: part.FunctionCall.Name, Args: args, CallId: fmt.Sprintf("call_%d", len(toolCalls))}
				toolCalls = append(toolCalls, call)
				modelParts = append(modelParts, &modelPart{raw: append(json.RawMessage(nil), raw...), call: &call, sig: part.ThoughtSignature})
			case part.Text != "":
				responseContent.WriteString(part.Text)
				stream.Text(part.Text)
				// Join unsigned fragments of one text part; a fragment carrying a
				// thought signature stays a part of its own, and nothing joins a
				// signed part (Gemini rejects merging signed and unsigned parts).
				var last *modelPart
				if n := len(modelParts); n > 0 && modelParts[n-1].text != nil && modelParts[n-1].sig == "" && part.ThoughtSignature == "" {
					last = modelParts[n-1]
				} else {
					last = &modelPart{raw: append(json.RawMessage(nil), raw...), text: &strings.Builder{}, sig: part.ThoughtSignature}
					modelParts = append(modelParts, last)
				}
				last.text.WriteString(part.Text)
			default:
				// Parts with no neutral form are kept as sent.
				modelParts = append(modelParts, &modelPart{raw: append(json.RawMessage(nil), raw...)})
			}
		}
	}
	if token, err := dec.Token(); err != nil || token != json.Delim(']') {
		return nil, nil, ErrIncompleteStream
	}

	span.SetValues("llm.prompt_tokens", usageData.PromptTokens, "llm.completion_tokens", usageData.CompletionTokens, "llm.cached_tokens", usageData.CachedTokens, "llm.reasoning_tokens", usageData.ReasoningTokens)

	turn := &Turn{Role: RoleAssistant}
	natives := make([]json.RawMessage, 0, len(modelParts))
	for _, mp := range modelParts {
		b := Block{Protocol: ClientTypeGeminiNative, Native: mp.raw, Signature: mp.sig}
		switch {
		case mp.text != nil:
			fields := []jsonField{{"text", jsonString(mp.text.String())}}
			if mp.sig != "" {
				fields = append(fields, jsonField{"thoughtSignature", jsonString(mp.sig)})
			}
			native, err := patchObject(mp.raw, fields...)
			if err != nil {
				return nil, nil, err
			}
			b.Type, b.Text, b.Native = BlockText, mp.text.String(), native
		case mp.call != nil:
			// Gemini requires each call's thought signature back on later turns:
			// the raw part carries it.
			b.Type, b.ToolCallID, b.ToolName, b.ToolArgs = BlockToolCall, mp.call.CallId, mp.call.Name, mp.call.Args
		default:
			b.Type = BlockNative
		}
		turn.Blocks = append(turn.Blocks, b)
		natives = append(natives, b.Native)
	}

	// The stream is an array of chunks; a response in the non-streaming format,
	// made of the parts as received, is synthesized for logging and legacy
	// state recovery.
	syntheticResponse, _ := json.Marshal(map[string]interface{}{
		"candidates": []interface{}{
			map[string]interface{}{"content": map[string]interface{}{"role": "model", "parts": natives}},
		},
	})

	return turn, &Response{
		Content:         responseContent.String(),
		ToolCalls:       toolCalls,
		Usage:           usageData,
		RawResponseJSON: syntheticResponse,
	}, nil
}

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
