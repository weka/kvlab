package llm

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/weka/go-weka-observability/instrumentation"
)

// RecoverProviderHistory restores a chat's conversation from saved provider
// recovery state. Returns nil when there is nothing to recover.
//
// State carrying a Conversation restores it directly, into a client of any
// protocol. Older state holds only the last raw request and response of one
// protocol; they are decoded into a Conversation, which needs a client of that
// same protocol to be meaningful.
func RecoverProviderHistory(ctx context.Context, chat Chat, state *ProviderRecoveryState) error {
	ctx, logger, end := instrumentation.GetLogSpan(ctx, "RecoverProviderHistory")
	defer end()

	if state != nil && state.Conversation != nil {
		holder, ok := chat.(ConversationHolder)
		if !ok {
			return fmt.Errorf("chat %T cannot restore a conversation", chat)
		}
		holder.RestoreConversation(*state.Conversation)
		logger.Info("Recovered conversation", "turns", len(state.Conversation.Turns))
		return nil
	}
	if state == nil || (len(state.LastRequest) == 0 && len(state.LastResponse) == 0) {
		logger.Info("No provider state to recover")
		return nil
	}
	logger.Info("Recovering provider history from last exchange",
		"provider", state.Provider, "client_type", state.ClientType, "model_id", state.ModelID)

	var conv Conversation
	var err error
	switch ClientType(state.ClientType) {
	case ClientTypeAnthropic:
		conv, err = decodeAnthropicExchange(state.LastRequest, state.LastResponse)
	case ClientTypeOpenAI:
		conv, err = decodeOpenAIExchange(state.LastRequest, state.LastResponse)
	case ClientTypeOpenAIResponses:
		// The last request holds only the turns after the server-side chain,
		// whose ID was not saved: there is nothing to rebuild from.
		logger.Info("OpenAI Responses API is stateless, no history recovery needed")
		return nil
	case ClientTypeGeminiNative:
		conv, err = decodeGeminiExchange(state.LastRequest, state.LastResponse)
	default:
		return fmt.Errorf("unsupported client type for recovery: %s", state.ClientType)
	}
	if err != nil {
		return err
	}
	holder, ok := chat.(ConversationHolder)
	if !ok {
		return fmt.Errorf("chat %T cannot restore a conversation", chat)
	}
	holder.RestoreConversation(conv)
	logger.Info("Recovered provider history", "turns", len(conv.Turns))
	return nil
}

// decodeSystem turns rendered system texts back into blocks, removing the
// preamble the renderer adds and putting the block that carried it first.
// Every block is marked cacheable, which keeps the rendered order; which
// blocks were volatile is not recoverable from the rendering.
func decodeSystem(texts []string) []SystemBlock {
	var blocks []SystemBlock
	for _, text := range texts {
		if rest, ok := strings.CutPrefix(text, systemPreamble); ok {
			blocks = append([]SystemBlock{{Content: rest, Cache: true}}, blocks...)
			continue
		}
		blocks = append(blocks, SystemBlock{Content: text, Cache: true})
	}
	return blocks
}

// appendTurn adds blocks to the conversation, merging them into the last turn
// when it has the same role (decoded formats may split one turn in two).
func appendTurn(conv *Conversation, role string, blocks []Block) {
	if len(blocks) == 0 {
		return
	}
	if n := len(conv.Turns); n > 0 && conv.Turns[n-1].Role == role {
		conv.Turns[n-1].Blocks = append(conv.Turns[n-1].Blocks, blocks...)
		return
	}
	conv.Turns = append(conv.Turns, Turn{Role: role, Blocks: blocks})
}

// --- Anthropic ---

// decodeAnthropicBlocks decodes rendered content blocks. Blocks of an assistant
// turn keep their raw form, so they are sent back exactly as before.
func decodeAnthropicBlocks(content json.RawMessage, assistant bool) ([]Block, error) {
	var text string
	if json.Unmarshal(content, &text) == nil {
		return []Block{{Type: BlockText, Text: text}}, nil
	}
	var raw []json.RawMessage
	if err := json.Unmarshal(content, &raw); err != nil {
		return nil, fmt.Errorf("anthropic content: %w", err)
	}
	var blocks []Block
	for _, r := range raw {
		var cb struct {
			ContentBlock
			Source struct {
				MediaType string `json:"media_type"`
				Data      string `json:"data"`
				URL       string `json:"url"`
			} `json:"source"`
			IsError bool `json:"is_error"`
		}
		if err := json.Unmarshal(r, &cb); err != nil {
			return nil, fmt.Errorf("anthropic block: %w", err)
		}
		switch cb.Type {
		case "text":
			blocks = append(blocks, Block{Type: BlockText, Text: cb.Text})
		case "image", "document":
			b := Block{Type: BlockImage, MimeType: cb.Source.MediaType, URL: cb.Source.URL}
			if cb.Type == "document" {
				b.Type = BlockFile
			}
			if cb.Source.Data != "" {
				data, err := base64.StdEncoding.DecodeString(cb.Source.Data)
				if err != nil {
					return nil, fmt.Errorf("anthropic %s data: %w", cb.Type, err)
				}
				b.Data = data
			}
			blocks = append(blocks, b)
		case "tool_result":
			blocks = append(blocks, Block{Type: BlockToolResult, ToolCallID: cb.ToolUseId, Text: toolResultText(cb.Content), IsError: cb.IsError})
		case "tool_use":
			blocks = append(blocks, Block{Type: BlockToolCall, ToolCallID: cb.Id, ToolName: cb.Name, ToolArgs: string(cb.Input)})
		case "thinking":
			blocks = append(blocks, Block{Type: BlockThinking, Text: cb.Thinking, Signature: cb.Signature, Protocol: ClientTypeAnthropic})
		default:
			blocks = append(blocks, Block{Type: BlockNative, Protocol: ClientTypeAnthropic, Native: append(json.RawMessage(nil), r...)})
			continue
		}
		if assistant {
			blocks[len(blocks)-1].Protocol = ClientTypeAnthropic
			blocks[len(blocks)-1].Native = append(json.RawMessage(nil), r...)
		}
	}
	return blocks, nil
}

// toolResultText reads a tool_result's content: a string, or text blocks.
func toolResultText(content json.RawMessage) string {
	var s string
	if json.Unmarshal(content, &s) == nil {
		return s
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	_ = json.Unmarshal(content, &parts)
	var out []string
	for _, p := range parts {
		if p.Type == "text" {
			out = append(out, p.Text)
		}
	}
	return strings.Join(out, "\n")
}

func decodeAnthropicExchange(request, response json.RawMessage) (Conversation, error) {
	var req struct {
		System []struct {
			Text         string          `json:"text"`
			CacheControl json.RawMessage `json:"cache_control"`
		} `json:"system"`
		Messages []struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(request, &req); err != nil {
		return Conversation{}, fmt.Errorf("failed to unmarshal Anthropic request: %w", err)
	}
	var conv Conversation
	// Anthropic system blocks are rendered in caller order: nothing to reorder.
	for i, s := range req.System {
		text := s.Text
		if i == 0 {
			text = strings.TrimPrefix(text, systemPreamble)
		}
		conv.System = append(conv.System, SystemBlock{Content: text, Cache: len(s.CacheControl) > 0})
	}
	for _, m := range req.Messages {
		blocks, err := decodeAnthropicBlocks(m.Content, m.Role == RoleAssistant)
		if err != nil {
			return Conversation{}, err
		}
		appendTurn(&conv, m.Role, blocks)
	}
	if len(response) > 0 {
		var resp struct {
			Content json.RawMessage `json:"content"`
		}
		if err := json.Unmarshal(response, &resp); err != nil {
			return Conversation{}, fmt.Errorf("failed to unmarshal Anthropic response: %w", err)
		}
		if len(resp.Content) > 0 {
			blocks, err := decodeAnthropicBlocks(resp.Content, true)
			if err != nil {
				return Conversation{}, err
			}
			appendTurn(&conv, RoleAssistant, blocks)
		}
	}
	return conv, nil
}

// --- OpenAI Chat Completions ---

func decodeOpenAIUserContent(content interface{}) []Block {
	switch v := content.(type) {
	case string:
		return []Block{{Type: BlockText, Text: v}}
	case []interface{}:
		var blocks []Block
		for _, item := range v {
			m, _ := item.(map[string]interface{})
			switch m["type"] {
			case "text":
				text, _ := m["text"].(string)
				blocks = append(blocks, Block{Type: BlockText, Text: text})
			case "image_url":
				img, _ := m["image_url"].(map[string]interface{})
				url, _ := img["url"].(string)
				blocks = append(blocks, decodeDataURL(url))
			}
		}
		return blocks
	}
	return nil
}

// decodeDataURL turns a data: URL back into inline bytes; other URLs stay URLs.
func decodeDataURL(url string) Block {
	b := Block{Type: BlockImage, URL: url}
	rest, ok := strings.CutPrefix(url, "data:")
	if !ok {
		return b
	}
	mime, data, ok := strings.Cut(rest, ";base64,")
	if !ok {
		return b
	}
	decoded, err := base64.StdEncoding.DecodeString(data)
	if err != nil {
		return b
	}
	b = Block{Type: BlockImage, MimeType: mime, Data: decoded}
	if !strings.HasPrefix(mime, "image/") {
		b.Type = BlockFile
	}
	return b
}

func decodeOpenAIMessage(conv *Conversation, msg OpenaiMessage, system *[]string) {
	switch msg.Role {
	case "system":
		text, _ := msg.Content.(string)
		*system = append(*system, text)
	case "tool":
		text, _ := msg.Content.(string)
		appendTurn(conv, RoleUser, []Block{{Type: BlockToolResult, ToolCallID: msg.ToolCallId, Text: text}})
	case "user":
		appendTurn(conv, RoleUser, decodeOpenAIUserContent(msg.Content))
	case "assistant":
		var blocks []Block
		if text, _ := msg.Content.(string); text != "" {
			blocks = append(blocks, Block{Type: BlockText, Text: text})
		}
		for _, fc := range msg.FunctionCall {
			blocks = append(blocks, Block{Type: BlockToolCall, ToolCallID: fc.Id, ToolName: fc.Function.Name, ToolArgs: fc.Function.Arguments})
		}
		conv.Turns = append(conv.Turns, Turn{Role: RoleAssistant, Blocks: blocks})
	}
}

func decodeOpenAIExchange(request, response json.RawMessage) (Conversation, error) {
	var req struct {
		Messages []OpenaiMessage `json:"messages"`
	}
	if err := json.Unmarshal(request, &req); err != nil {
		return Conversation{}, fmt.Errorf("failed to unmarshal OpenAI request: %w", err)
	}
	var conv Conversation
	var system []string
	for _, m := range req.Messages {
		decodeOpenAIMessage(&conv, m, &system)
	}
	if len(response) > 0 {
		var resp struct {
			Choices []struct {
				Message OpenaiMessage `json:"message"`
			} `json:"choices"`
		}
		if err := json.Unmarshal(response, &resp); err != nil {
			return Conversation{}, fmt.Errorf("failed to unmarshal OpenAI response: %w", err)
		}
		if len(resp.Choices) > 0 {
			decodeOpenAIMessage(&conv, resp.Choices[0].Message, &system)
		}
	}
	conv.System = decodeSystem(system)
	return conv, nil
}

// --- Gemini ---

// rawGeminiContent is a rendered Gemini turn with its parts kept raw.
type rawGeminiContent struct {
	Role  string            `json:"role"`
	Parts []json.RawMessage `json:"parts"`
}

// decodeGeminiContent decodes a rendered turn. Parts of a model turn keep their
// raw form, so they are sent back exactly as before.
func decodeGeminiContent(conv *Conversation, msg rawGeminiContent) error {
	role := RoleUser
	if msg.Role == "model" {
		role = RoleAssistant
	}
	var blocks []Block
	for _, raw := range msg.Parts {
		var p struct {
			Text             string            `json:"text"`
			ThoughtSignature string            `json:"thoughtSignature"`
			InlineData       *GeminiInlineData `json:"inlineData"`
			FunctionCall     *struct {
				Name string          `json:"name"`
				Args json.RawMessage `json:"args"`
			} `json:"functionCall"`
			FunctionResult *GeminiFunctionResult `json:"functionResponse"`
		}
		if err := json.Unmarshal(raw, &p); err != nil {
			return fmt.Errorf("gemini part: %w", err)
		}
		var b Block
		switch {
		case p.Text != "":
			b = Block{Type: BlockText, Text: p.Text, Signature: p.ThoughtSignature}
		case p.InlineData != nil:
			data, err := base64.StdEncoding.DecodeString(p.InlineData.Data)
			if err != nil {
				return fmt.Errorf("gemini inline data: %w", err)
			}
			b = Block{Type: BlockImage, MimeType: p.InlineData.MimeType, Data: data}
			if !strings.HasPrefix(p.InlineData.MimeType, "image/") {
				b.Type = BlockFile
			}
		case p.FunctionCall != nil:
			args := string(p.FunctionCall.Args)
			if args == "" || args == "null" {
				args = "{}"
			}
			b = Block{Type: BlockToolCall, ToolName: p.FunctionCall.Name, ToolArgs: args, Signature: p.ThoughtSignature}
		case p.FunctionResult != nil:
			result, _ := p.FunctionResult.Response["result"].(string)
			b = Block{Type: BlockToolResult, ToolName: p.FunctionResult.Name, Text: result}
		default:
			if role != RoleAssistant {
				continue
			}
			b = Block{Type: BlockNative}
		}
		if role == RoleAssistant {
			b.Protocol = ClientTypeGeminiNative
			b.Native = append(json.RawMessage(nil), raw...)
		}
		blocks = append(blocks, b)
	}
	appendTurn(conv, role, blocks)
	return nil
}

// assignGeminiCallIDs gives decoded calls the per-turn IDs the client issues
// and points each result at the call it answers: the first unanswered call of
// the same name in the preceding assistant turn.
func assignGeminiCallIDs(conv *Conversation) {
	for ti := range conv.Turns {
		t := &conv.Turns[ti]
		if t.Role == RoleAssistant {
			n := 0
			for bi := range t.Blocks {
				if t.Blocks[bi].Type == BlockToolCall {
					t.Blocks[bi].ToolCallID = fmt.Sprintf("call_%d", n)
					n++
				}
			}
			continue
		}
		used := map[string]bool{}
		for bi := range t.Blocks {
			b := &t.Blocks[bi]
			if b.Type != BlockToolResult {
				continue
			}
			if ti > 0 && conv.Turns[ti-1].Role == RoleAssistant {
				for _, call := range conv.Turns[ti-1].Blocks {
					if call.Type == BlockToolCall && call.ToolName == b.ToolName && !used[call.ToolCallID] {
						b.ToolCallID = call.ToolCallID
						used[call.ToolCallID] = true
						break
					}
				}
			}
			if b.ToolCallID == "" {
				b.ToolCallID = b.ToolName
			}
			b.ToolName = ""
		}
	}
}

func decodeGeminiExchange(request, response json.RawMessage) (Conversation, error) {
	var req struct {
		Contents          []rawGeminiContent `json:"contents"`
		SystemInstruction *struct {
			Parts []struct {
				Text string `json:"text"`
			} `json:"parts"`
		} `json:"system_instruction"`
	}
	if err := json.Unmarshal(request, &req); err != nil {
		return Conversation{}, fmt.Errorf("failed to unmarshal Gemini request: %w", err)
	}
	var conv Conversation
	if req.SystemInstruction != nil {
		var texts []string
		for _, p := range req.SystemInstruction.Parts {
			texts = append(texts, p.Text)
		}
		conv.System = decodeSystem(texts)
	}
	for _, c := range req.Contents {
		if err := decodeGeminiContent(&conv, c); err != nil {
			return Conversation{}, err
		}
	}
	if len(response) > 0 {
		var resp struct {
			Candidates []struct {
				Content rawGeminiContent `json:"content"`
			} `json:"candidates"`
		}
		if err := json.Unmarshal(response, &resp); err != nil {
			return Conversation{}, fmt.Errorf("failed to unmarshal Gemini response: %w", err)
		}
		if len(resp.Candidates) > 0 {
			if err := decodeGeminiContent(&conv, resp.Candidates[0].Content); err != nil {
				return Conversation{}, err
			}
		}
	}
	assignGeminiCallIDs(&conv)
	return conv, nil
}
