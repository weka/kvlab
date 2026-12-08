package llm

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sync"

	"github.com/weka/kvlab/tools"
)

// ErrIncompleteStream is returned when a response stream ends before the
// protocol's end-of-response marker: the turn was cut off and is not committed.
var ErrIncompleteStream = errors.New("response stream ended before completion")

// wireProtocol is one provider wire format. It is stateless: it renders a
// conversation into a request and parses a response into an assistant turn,
// and never holds or mutates conversation state.
type wireProtocol interface {
	// clientType names the protocol on provider-specific blocks it produces.
	clientType() ClientType
	// providerName labels APIErrors.
	providerName() string
	// newRequest renders conv, whose final turn is the user turn being sent,
	// as the HTTP request for the next assistant turn.
	newRequest(ctx context.Context, conv *Conversation, toolset *tools.ToolSet) (*http.Request, []byte, error)
	// readResponse parses a successful response body into the assistant turn
	// and the caller-facing Response (RawResponseJSON included). It returns
	// ErrIncompleteStream if the body ends before the end-of-response marker.
	readResponse(ctx context.Context, body io.Reader, stream streamSink) (*Turn, *Response, error)
}

// streamSink receives output as it streams. Output streamed during a call that
// later fails has already reached the sink; only the conversation is
// transactional.
type streamSink struct {
	text     func(string)
	thinking func(string)
}

func (s streamSink) Text(t string) {
	if s.text != nil && t != "" {
		s.text(t)
	}
}

func (s streamSink) Thinking(t string) {
	if s.thinking != nil && t != "" {
		s.thinking(t)
	}
}

// chatSession implements Chat for every wire protocol. It owns the
// conversation and applies one rule to all of them: a call renders the
// conversation plus the new user turn, and the conversation only changes when
// the call returns a complete assistant turn. A failed call leaves no trace, so
// retrying it sends the same request again.
//
// A session runs one exchange at a time; concurrent Request/Respond calls on
// the same session are not supported. Conversation and RestoreConversation are
// safe to call while an exchange is in flight.
type chatSession struct {
	httpClient *http.Client
	config     LLMConfig
	proto      wireProtocol

	mu                 sync.Mutex
	conv               Conversation
	pendingToolResults map[string]string
	// generation counts deliberate replacements of the conversation
	// (ClearHistory, RestoreConversation); an exchange started before one
	// does not commit over it.
	generation uint64
}

func newChatSession(config LLMConfig, proto wireProtocol) *chatSession {
	return &chatSession{httpClient: sharedHTTPClient, config: config, proto: proto}
}

// Request sends a user turn: any pending tool results, then content.
func (s *chatSession) Request(ctx context.Context, content []ContentPart, toolset *tools.ToolSet) (*Response, error) {
	s.mu.Lock()
	turn := Turn{Role: RoleUser}
	turn.Blocks = append(s.conv.toolResultBlocks(s.pendingToolResults), blocksFromParts(content)...)
	s.mu.Unlock()

	resp, err := s.exchange(ctx, turn, toolset)
	if err == nil {
		s.mu.Lock()
		s.pendingToolResults = nil
		s.mu.Unlock()
	}
	return resp, err
}

// Respond answers the last assistant turn's tool calls, adding any messages to
// the same user turn.
func (s *chatSession) Respond(ctx context.Context, toolResponses map[string]string, additionalMessages []Message, toolset *tools.ToolSet) (*Response, error) {
	s.mu.Lock()
	n := len(s.conv.Turns)
	if n == 0 {
		s.mu.Unlock()
		return nil, fmt.Errorf("no history to respond to")
	}
	if s.conv.Turns[n-1].Role != RoleAssistant {
		s.mu.Unlock()
		return nil, fmt.Errorf("last message is not from assistant")
	}
	turn := Turn{Role: RoleUser}
	turn.Blocks = append(s.conv.toolResultBlocks(toolResponses), blocksFromMessages(additionalMessages)...)
	s.mu.Unlock()

	if len(turn.Blocks) == 0 {
		return nil, errNothingToSend
	}
	return s.exchange(ctx, turn, toolset)
}

// exchange sends conversation+turn and commits both turns only on success.
func (s *chatSession) exchange(ctx context.Context, turn Turn, toolset *tools.ToolSet) (*Response, error) {
	s.mu.Lock()
	base, generation := s.conv, s.generation
	s.mu.Unlock()
	candidate := base.withTurn(turn)

	req, body, err := s.proto.newRequest(ctx, &candidate, toolset)
	if err != nil {
		return nil, err
	}
	LogHTTPRequest(ctx, req, body)

	httpResp, err := s.httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	httpResp.Body = NewLoggingResponseBody(ctx, httpResp.Body, httpResp.StatusCode, httpResp.Header)
	defer httpResp.Body.Close()

	// Capture every byte read, error or success, for the raw exchange log.
	var raw bytes.Buffer
	reader := io.TeeReader(httpResp.Body, &raw)

	if httpResp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(reader)
		return nil, &APIError{StatusCode: httpResp.StatusCode, Body: string(b), Provider: s.proto.providerName(), RawResponseBytes: raw.Bytes()}
	}

	assistant, resp, err := s.proto.readResponse(ctx, reader, streamSink{text: s.config.StreamResponseCallback, thinking: s.config.StreamThinkingCallback})
	if err != nil {
		var apiErr *APIError
		if errors.As(err, &apiErr) && apiErr.RawResponseBytes == nil {
			apiErr.RawResponseBytes = raw.Bytes()
		}
		return nil, err
	}
	// Drain what follows the end marker so the connection can be reused.
	_, _ = io.Copy(io.Discard, reader)

	s.mu.Lock()
	if s.generation == generation {
		candidate.System = s.conv.System // a SetSystemBlocks during the call wins
		s.conv = candidate.withTurn(*assistant)
	}
	s.mu.Unlock()

	resp.RawRequestJSON = body
	resp.RawResponseBytes = raw.Bytes()
	return resp, nil
}

func (s *chatSession) SetSystemBlocks(blocks []SystemBlock) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.conv.System = append([]SystemBlock(nil), blocks...)
}

// ClearHistory drops every turn and any pending tool results (they answer
// calls that no longer exist), keeping the system prompt.
func (s *chatSession) ClearHistory() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.conv.Turns = nil
	s.pendingToolResults = nil
	s.generation++
}

func (s *chatSession) SetPendingToolResults(toolResponses map[string]string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.pendingToolResults = toolResponses
}

func (s *chatSession) GetDanglingToolUseIDs() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.conv.danglingToolCallIDs()
}

// Conversation returns a copy of the committed conversation.
func (s *chatSession) Conversation() Conversation {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.conv.Clone()
}

// RestoreConversation replaces the conversation, e.g. with one persisted
// earlier, possibly by a client of another protocol.
func (s *chatSession) RestoreConversation(conv Conversation) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.conv = conv.Clone()
	s.pendingToolResults = nil
	s.generation++
}

// ConversationHolder is implemented by every Chat this package returns: it
// exposes the conversation as the state to persist, and restores it.
type ConversationHolder interface {
	Conversation() Conversation
	RestoreConversation(Conversation)
}
