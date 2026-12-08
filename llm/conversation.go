package llm

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
)

// Conversation is the provider-neutral record of a chat: the system prompt and
// every committed turn. It is the single source of truth a Chat keeps. Each
// wire protocol renders the whole Conversation into its own request format on
// every call, so no protocol holds conversation state of its own, and a
// Conversation can be persisted and restored into any client.
type Conversation struct {
	System []SystemBlock `json:"system,omitempty"`
	Turns  []Turn        `json:"turns,omitempty"`
}

// Turn roles.
const (
	RoleUser      = "user"
	RoleAssistant = "assistant"
)

// Turn is one message of the conversation. A user turn carries tool results
// (first, in the order the model issued the calls) followed by user content; an
// assistant turn carries what the model produced, in the order it produced it.
type Turn struct {
	Role   string  `json:"role"`
	Blocks []Block `json:"blocks,omitempty"`
	// ResponseID is the provider's ID for an assistant turn, used by protocols
	// that can chain on server-side state instead of resending the history.
	ResponseID string `json:"response_id,omitempty"`
}

// BlockType names what a Block carries.
type BlockType string

const (
	BlockText       BlockType = "text"
	BlockImage      BlockType = "image"
	BlockFile       BlockType = "file"
	BlockThinking   BlockType = "thinking"
	BlockToolCall   BlockType = "tool_call"
	BlockToolResult BlockType = "tool_result"
	// BlockNative is provider-native content with no neutral equivalent (server
	// tool use, redacted thinking, reasoning items). Only the protocol that
	// produced it renders it; every other protocol leaves it out.
	BlockNative BlockType = "native"
)

// Block is one piece of a turn.
type Block struct {
	Type BlockType `json:"type"`
	// Text is the text of a text block, the reasoning of a thinking block, or
	// the output of a tool result.
	Text string `json:"text,omitempty"`

	MimeType string `json:"mime_type,omitempty"`
	Name     string `json:"name,omitempty"` // file name of a file block
	Data     []byte `json:"data,omitempty"`
	URL      string `json:"url,omitempty"`

	ToolCallID string `json:"tool_call_id,omitempty"`
	ToolName   string `json:"tool_name,omitempty"`
	ToolArgs   string `json:"tool_args,omitempty"` // JSON object
	IsError    bool   `json:"is_error,omitempty"`

	// Signature is the provider's opaque signature over this block (Anthropic
	// thinking signature, Gemini thought signature). It is only valid for the
	// protocol named in Protocol.
	Signature string `json:"signature,omitempty"`
	// Protocol is the wire protocol that produced provider-specific data on
	// this block (Signature, Native).
	Protocol ClientType `json:"protocol,omitempty"`
	// Native is the block exactly as the server sent it, key order included.
	// The protocol named in Protocol sends it back verbatim, so later requests
	// repeat the model's output the way the server represents it; every other
	// protocol renders the block from its neutral fields.
	Native json.RawMessage `json:"native,omitempty"`
}

// Clone returns a copy that shares no slices with c that a later append or
// assignment could write through. Byte payloads (Data, Native) are treated as
// immutable and shared.
func (c Conversation) Clone() Conversation {
	out := Conversation{
		System: append([]SystemBlock(nil), c.System...),
		Turns:  make([]Turn, len(c.Turns)),
	}
	for i, t := range c.Turns {
		t.Blocks = append([]Block(nil), t.Blocks...)
		out.Turns[i] = t
	}
	if len(out.Turns) == 0 {
		out.Turns = nil
	}
	return out
}

// withTurn returns the conversation with turn appended, never writing into the
// backing array of c.Turns.
func (c Conversation) withTurn(turn Turn) Conversation {
	turns := make([]Turn, len(c.Turns), len(c.Turns)+2)
	copy(turns, c.Turns)
	c.Turns = append(turns, turn)
	return c
}

// lastAssistant returns the most recent assistant turn and its index, or -1.
func (c *Conversation) lastAssistant() (*Turn, int) {
	for i := len(c.Turns) - 1; i >= 0; i-- {
		if c.Turns[i].Role == RoleAssistant {
			return &c.Turns[i], i
		}
	}
	return nil, -1
}

// danglingToolCallIDs returns the tool calls of the final turn when it is an
// assistant turn: calls the conversation has not answered yet.
func (c *Conversation) danglingToolCallIDs() []string {
	if len(c.Turns) == 0 || c.Turns[len(c.Turns)-1].Role != RoleAssistant {
		return nil
	}
	var ids []string
	for _, b := range c.Turns[len(c.Turns)-1].Blocks {
		if b.Type == BlockToolCall {
			ids = append(ids, b.ToolCallID)
		}
	}
	return ids
}

// toolNameFor resolves the name of the tool call a result at turn index
// answers, searching the assistant turns before it. Protocols that answer
// calls by name rather than ID need it.
func (c *Conversation) toolNameFor(turnIdx int, callID string) string {
	for i := turnIdx - 1; i >= 0; i-- {
		if c.Turns[i].Role != RoleAssistant {
			continue
		}
		for _, b := range c.Turns[i].Blocks {
			if b.Type == BlockToolCall && b.ToolCallID == callID {
				return b.ToolName
			}
		}
	}
	return callID
}

// toolResultBlocks turns a call-ID→output map into result blocks ordered as
// the model issued the calls in the last assistant turn. IDs the turn does not
// know follow, sorted, so the order never depends on map iteration.
func (c *Conversation) toolResultBlocks(results map[string]string) []Block {
	if len(results) == 0 {
		return nil
	}
	blocks := make([]Block, 0, len(results))
	seen := make(map[string]bool, len(results))
	if last, _ := c.lastAssistant(); last != nil {
		for _, b := range last.Blocks {
			if b.Type != BlockToolCall || seen[b.ToolCallID] {
				continue
			}
			if out, ok := results[b.ToolCallID]; ok {
				blocks = append(blocks, Block{Type: BlockToolResult, ToolCallID: b.ToolCallID, Text: out})
				seen[b.ToolCallID] = true
			}
		}
	}
	var rest []string
	for id := range results {
		if !seen[id] {
			rest = append(rest, id)
		}
	}
	sort.Strings(rest)
	for _, id := range rest {
		blocks = append(blocks, Block{Type: BlockToolResult, ToolCallID: id, Text: results[id]})
	}
	return blocks
}

// blocksFromParts converts caller content parts into blocks.
func blocksFromParts(parts []ContentPart) []Block {
	blocks := make([]Block, 0, len(parts))
	for _, part := range parts {
		switch p := part.(type) {
		case *TextContent:
			blocks = append(blocks, Block{Type: BlockText, Text: p.Text})
		case *ImageContent:
			blocks = append(blocks, Block{Type: BlockImage, MimeType: p.MimeType, Data: p.Data, URL: p.URL})
		case *FileContent:
			blocks = append(blocks, Block{Type: BlockFile, MimeType: p.MimeType, Name: p.Name, Data: p.Data})
		}
	}
	return blocks
}

// blocksFromMessages converts the additional messages passed to Respond into
// blocks of the same user turn.
func blocksFromMessages(msgs []Message) []Block {
	var blocks []Block
	for _, msg := range msgs {
		switch v := msg.Content.(type) {
		case string:
			if v != "" {
				blocks = append(blocks, Block{Type: BlockText, Text: v})
			}
		case []ContentPart:
			blocks = append(blocks, blocksFromParts(v)...)
		case []interface{}:
			// Pre-rendered Anthropic-style content blocks: keep their text.
			for _, item := range v {
				if m, ok := item.(map[string]interface{}); ok && m["type"] == "text" {
					if text, _ := m["text"].(string); text != "" {
						blocks = append(blocks, Block{Type: BlockText, Text: text})
					}
				}
			}
		}
	}
	return blocks
}

// textOf concatenates the text blocks of a turn.
func textOf(blocks []Block) string {
	var s string
	for _, b := range blocks {
		if b.Type == BlockText {
			s += b.Text
		}
	}
	return s
}

// validArgs returns args as a JSON object, substituting {} for an empty or
// malformed one: a model's broken tool arguments must not make every later
// request of the conversation unserializable.
func validArgs(args string) json.RawMessage {
	if args == "" || !json.Valid([]byte(args)) {
		return json.RawMessage(`{}`)
	}
	return json.RawMessage(args)
}

const systemPreamble = "Strictly follow instructions set as system prompt\n\n"

// systemTexts renders system blocks for protocols that cache by prefix: the
// preamble goes on the caller's first block, then cacheable blocks are moved
// ahead of the volatile ones.
func systemTexts(blocks []SystemBlock) []string {
	var cacheable, volatile []string
	for i, b := range blocks {
		text := b.Content
		if i == 0 {
			text = systemPreamble + text
		}
		if b.Cache {
			cacheable = append(cacheable, text)
		} else {
			volatile = append(volatile, text)
		}
	}
	return append(cacheable, volatile...)
}

// errNothingToSend is returned by Respond when it was given no tool results
// and no messages.
var errNothingToSend = fmt.Errorf("respond: no tool results or messages to send")

// jsonField is one key of a JSON object and its raw value.
type jsonField struct {
	key   string
	value json.RawMessage
}

// patchObject sets fields on a JSON object while keeping the object's own key
// order: a key the object has keeps its position, a new key is appended in
// the order given. It is how a block the server streamed in pieces is
// completed without reordering what the server sent.
func patchObject(obj json.RawMessage, fields ...jsonField) (json.RawMessage, error) {
	dec := json.NewDecoder(bytes.NewReader(obj))
	if tok, err := dec.Token(); err != nil || tok != json.Delim('{') {
		return nil, fmt.Errorf("patchObject: not a JSON object: %s", obj)
	}
	var ordered []jsonField
	for dec.More() {
		tok, err := dec.Token()
		if err != nil {
			return nil, err
		}
		var value json.RawMessage
		if err := dec.Decode(&value); err != nil {
			return nil, err
		}
		ordered = append(ordered, jsonField{key: tok.(string), value: value})
	}
	for _, f := range fields {
		found := false
		for i := range ordered {
			if ordered[i].key == f.key {
				ordered[i].value = f.value
				found = true
				break
			}
		}
		if !found {
			ordered = append(ordered, f)
		}
	}
	var buf bytes.Buffer
	buf.WriteByte('{')
	for i, f := range ordered {
		if i > 0 {
			buf.WriteByte(',')
		}
		key, _ := json.Marshal(f.key)
		buf.Write(key)
		buf.WriteByte(':')
		buf.Write(f.value)
	}
	buf.WriteByte('}')
	return buf.Bytes(), nil
}

// jsonString encodes s as a JSON string value.
func jsonString(s string) json.RawMessage {
	b, _ := json.Marshal(s)
	return b
}
