package benchmark

// Wire reconstruction for tree-aware router replay.
//
// The replay-v3 file carries a per-request structured spec (system_blocks,
// tools, messages) lifted directly from the redacted capture. The original
// content is gone, but the schema preserved enough metadata — block types,
// per-block sizes (bytes + tokens), tool_use / tool_result ids,
// cache_control flags, and a hash per block — that we can rebuild an HTTP
// body whose shape and size match the original wire form.
//
// The text itself is built in replay_graph.go; this file has the pieces both wire
// formats need: which messages go where, how large each block is, and the tool
// definitions. synthText, corpus text keyed by a block's hash, serves the other
// commands that regenerate a capture.

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"
	"unicode/utf8"
)

// isSystemRole reports whether a captured message role is an instruction
// role: "system", or OpenAI's "developer" (the same thing under its newer
// name).
func isSystemRole(role string) bool {
	return role == "system" || role == "developer"
}

// hoistSystemMessages implements --replay-system-first. It returns req with
// every system/developer message moved, in captured order, to the front of
// Messages (developer renamed system) and records how many it moved in
// hoistedSystem. The remaining messages keep their captured order.
//
// Captures place a system message wherever the client sent it, so a per-turn
// reminder lands after tool-use turns; chat templates that accept a system
// message only at the start reject such a request. The hoisted messages go
// straight after the request's own system blocks: OpenAI as one system message each (consecutive with
// the leading system run), Anthropic as one text block each in the system
// array. Each hoisted message keeps its own entry rather than being joined
// into one, so its synthesized bytes are the same as when it is sent in place.
//
// A request with no system/developer message comes back unchanged.
func hoistSystemMessages(req RouterReplayRequest) RouterReplayRequest {
	n := 0
	for _, m := range req.Messages {
		if isSystemRole(m.Role) {
			n++
		}
	}
	if n == 0 {
		return req
	}
	out := make([]RouterReplayMessage, 0, len(req.Messages))
	for _, m := range req.Messages {
		if isSystemRole(m.Role) {
			m.Role = "system"
			out = append(out, m)
		}
	}
	for _, m := range req.Messages {
		if !isSystemRole(m.Role) {
			out = append(out, m)
		}
	}
	req.Messages = out
	req.hoistedSystem = n
	return req
}

// dropLateSystemMessages implements --replay-drop-late-system. It returns req
// without the system/developer messages that follow its first non-system
// message, and how many it removed; a leading run of system messages stays
// where it is.
//
// Whether a message is dropped depends only on what precedes it, and a
// session's turn N carries turn N-1's messages as its own leading messages, so
// every turn drops the same ones: turn N's body remains an extension of turn
// N-1's and prefix-cache reuse is the capture's. That is the difference from
// --replay-system-first, which moves late messages ahead of the history and
// so changes every turn's prefix. The cost is fidelity: the dropped
// reminders are not sent at all.
func dropLateSystemMessages(req RouterReplayRequest) (RouterReplayRequest, int) {
	first := -1
	n := 0
	for i, m := range req.Messages {
		if !isSystemRole(m.Role) {
			if first < 0 {
				first = i
			}
		} else if first >= 0 {
			n++
		}
	}
	if n == 0 {
		return req, 0
	}
	out := make([]RouterReplayMessage, 0, len(req.Messages)-n)
	for i, m := range req.Messages {
		if i > first && isSystemRole(m.Role) {
			continue
		}
		out = append(out, m)
	}
	req.Messages = out
	return req, n
}

// splitHoistedSystem splits req.Messages into the messages hoistSystemMessages
// moved to the front and the conversation that follows them.
func splitHoistedSystem(req RouterReplayRequest) (hoisted, conv []RouterReplayMessage) {
	n := req.hoistedSystem
	if n > len(req.Messages) {
		n = len(req.Messages)
	}
	return req.Messages[:n], req.Messages[n:]
}

// pickMaxTokens picks the per-request max_tokens cap. When outputRatio > 0
// (--replay-output-ratio) the cap is retargeted to outputRatio * InputTokens
// (the FULL prompt), so the target output:input ratio is defined against the
// full prompt. Sizing off only the new/uncached input was considered and
// rejected: with heavy prefix caching the new input is a small fraction of the
// prompt, which collapses output. This overrides the recorded output_tokens,
// which otherwise pins max_tokens to what the model produced in the original
// capture (making the model stop early on replay). Otherwise falls back to the
// original precedence: output_tokens, then max_tokens, then 1 as a guard.
// minOutputTokens is a FLOOR under every replayed request's max_tokens
// (--replay-min-output-tokens; 0 = no floor). It travels with outputRatio, on
// the poster and through the body builders, rather than in package state:
// posters are built per instance on concurrent session goroutines, so a
// package variable set there would race with every other session's reads.
//
// A ratio cannot express this. --replay-output-ratio scales with InputTokens, so
// short early turns still get single-digit budgets, and the recorded
// OutputTokens are whatever the original capture happened to produce — a median
// of 19 tokens on the 5k-session set. That is survivable for a model that
// answers immediately and fatal for one that reasons first: it spends the whole
// budget thinking, gets cut off at finish_reason=length, and is scored as having
// failed to answer. The floor gives every request room to finish reasoning AND
// answer, so the score measures recall rather than output budget.
func pickMaxTokens(req RouterReplayRequest, outputRatio float64, minOutputTokens int) int {
	n := pickMaxTokensRaw(req, outputRatio)
	if minOutputTokens > 0 && n < minOutputTokens {
		return minOutputTokens
	}
	return n
}

func pickMaxTokensRaw(req RouterReplayRequest, outputRatio float64) int {
	if outputRatio > 0 && req.InputTokens > 0 {
		n := int(math.Round(float64(req.InputTokens) * outputRatio))
		if n < 1 {
			n = 1
		}
		return n
	}
	if req.OutputTokens > 0 {
		return req.OutputTokens
	}
	if req.MaxTokens > 0 {
		return req.MaxTokens
	}
	return 1
}

// effectiveSystemBlocks drops the per-request billing/preamble header block
// (SystemBlocks[0] when <200B) before it is emitted on the wire or fed to the
// cache estimator. That header carries a ~unique hash per request; unlike
// Anthropic's breakpoint cache (whose breakpoints sit on the SHARED system
// blocks that follow), it poisons vLLM's sequential prefix-block hashing —
// denying the GPU/weka cache a stable key for the shared system prompt behind
// it. Mirrors BuildReplayRequestPrefix (replay_router.go:730), which already
// skips exactly this block for the offline prefix definition.
func effectiveSystemBlocks(blocks []RouterReplaySystemBlock) []RouterReplaySystemBlock {
	if len(blocks) > 0 && blocks[0].Bytes < 200 {
		return blocks[1:]
	}
	return blocks
}

// runStampToolName / runStampToolDescription are the marker tool that carries
// the run stamp INSIDE the tool list. Some chat templates (DeepSeek-V4's
// deepseek_v4 tokenizer mode, measured 2026-09-24) render the tool schemas
// BEFORE the first system message, so a session with 100 synthesized tools
// (~45k tokens) had its `<ignore>RUN_GUID</ignore>` system stamp land at token
// ~45,400 and shared its first ~176 KV blocks with every other run and every
// other series carrying those tools. Putting the same stamp into the FIRST tool
// makes the tool section itself run-unique regardless of template order.
// The name/description are shared by both wire formats so the canonical
// fingerprint stays format-independent.
const runStampToolName = "run_guid_marker"

func runStampToolDescription(runID string) string {
	return fmt.Sprintf("<ignore>RUN_GUID: %s</ignore> Marker only. Never call this tool.", runID)
}

// prependRunStampTool returns tools with the run-stamp marker at index 0 when
// runID is set (anthropic shape: name/description/input_schema).
func prependRunStampTool(tools []map[string]interface{}, runID string) []map[string]interface{} {
	if runID == "" {
		return tools
	}
	marker := map[string]interface{}{
		"name":        runStampToolName,
		"description": runStampToolDescription(runID),
		"input_schema": map[string]interface{}{
			"type":       "object",
			"properties": map[string]interface{}{},
		},
	}
	return append([]map[string]interface{}{marker}, tools...)
}

// prependRunStampToolOpenAI is prependRunStampTool for the OpenAI
// {"type":"function","function":{...}} shape.
func prependRunStampToolOpenAI(tools []map[string]interface{}, runID string) []map[string]interface{} {
	if runID == "" {
		return tools
	}
	marker := map[string]interface{}{
		"type": "function",
		"function": map[string]interface{}{
			"name":        runStampToolName,
			"description": runStampToolDescription(runID),
			"parameters": map[string]interface{}{
				"type":       "object",
				"properties": map[string]interface{}{},
			},
		},
	}
	return append([]map[string]interface{}{marker}, tools...)
}

// toolSkeleton is tool i of spec in the Anthropic shape with an empty
// description: the structure every synthesized tool carries.
func toolSkeleton(spec *RouterReplayToolsSpec, i int) map[string]interface{} {
	return map[string]interface{}{
		"name":        fmt.Sprintf("tool_%s_%03d", shortHashHex(spec.Hash), i),
		"description": "",
		"input_schema": map[string]interface{}{
			"type":       "object",
			"properties": map[string]interface{}{},
		},
	}
}

// toolShares is the size of each tool's description (see toolDescriptions).
func toolShares(spec *RouterReplayToolsSpec, sz replaySizing) []int {
	n := spec.Count
	if n <= 0 {
		n = 1
	}
	skeleton := 2 + (n - 1) // [ ] and the commas
	// Skeletons differ only in the number in the name, three digits or more.
	b, _ := json.Marshal(toolSkeleton(spec, 0))
	for i := 0; i < n; i++ {
		skeleton += len(b) + max(0, len(strconv.Itoa(i))-3)
	}
	shares := evenShares(sz.budget(spec.Bytes, spec.Tokens)-skeleton, n)
	for i := range shares {
		shares[i] = sz.scaled(shares[i])
	}
	return shares
}

func roleOrUser(role string) string {
	if role == "user" || role == "assistant" || role == "system" {
		return role
	}
	return "user"
}

// messageSkeleton is m's content array with every content string empty: the
// block types, tool ids and tool names buildMessageContent emits, nothing
// sized yet.
func messageSkeleton(m RouterReplayMessage) []map[string]interface{} {
	tuIdx, trIdx := 0, 0
	out := make([]map[string]interface{}, 0, len(m.BlockTypes))
	for i, t := range m.BlockTypes {
		blockSeed := fmt.Sprintf("%s:block:%d", m.contentSeed(), i)
		switch t {
		case "tool_use":
			id := ""
			if tuIdx < len(m.ToolUseIDs) {
				id = m.ToolUseIDs[tuIdx]
				tuIdx++
			}
			out = append(out, map[string]interface{}{
				"type":  "tool_use",
				"id":    id,
				"name":  fmt.Sprintf("tool_%s", shortHashHex(blockSeed)),
				"input": map[string]interface{}{"_padding": ""},
			})
		case "tool_result":
			id := ""
			if trIdx < len(m.ToolResultIDs) {
				id = m.ToolResultIDs[trIdx]
				trIdx++
			}
			out = append(out, map[string]interface{}{
				"type":        "tool_result",
				"tool_use_id": id,
				"content":     "",
			})
		case "thinking":
			out = append(out, map[string]interface{}{"type": "thinking", "thinking": "", "signature": ""})
		default:
			// text, and every kind replay sends as text (image, document,
			// redacted_thinking, ...).
			out = append(out, map[string]interface{}{"type": "text", "text": ""})
		}
	}
	return out
}

// blockWeight is a block type's relative share of its message's content
// bytes. The capture keeps no per-block sizes, so these come from raw
// captures that still had content (Claude Code traffic, 70k distinct
// messages, April-July 2026), fitted so that each type's synthesized bytes
// summed over those messages match its real bytes: an even split gave
// thinking 4.2x its text and starved its signature, and inflated short
// assistant text 1.7x. Weights matter only between blocks of different
// types in one message. Kinds without enough data (image, document, ...)
// weigh as text.
func blockWeight(blockType string) int {
	switch blockType {
	case "tool_result":
		return 2364
	case "tool_use":
		return 1736
	case "thinking":
		return 6394
	}
	return 1000
}

// thinkingTextPermille is the thinking text's share of a thinking block, the
// rest being its signature (measured on the same raw captures: 235 bytes of
// thinking to 1700 of signature on average).
const thinkingTextPermille = 122

// weightedShares splits budget over len(weights) blocks in proportion to
// weights, by cumulative rounding so the shares sum to budget exactly, each
// at least minBlockBytes (when budget does not cover that floor, every block
// gets the floor).
func weightedShares(budget int, weights []int) []int {
	n := len(weights)
	shares := make([]int, n)
	if n == 0 {
		return shares
	}
	if budget < n*minBlockBytes {
		for i := range shares {
			shares[i] = minBlockBytes
		}
		return shares
	}
	total := 0
	for _, w := range weights {
		total += w
	}
	free := budget - n*minBlockBytes
	cum, prev := 0, 0
	for i, w := range weights {
		cum += w
		at := int(int64(free) * int64(cum) / int64(total))
		shares[i] = minBlockBytes + at - prev
		prev = at
	}
	return shares
}

// minBlockBytes floors each block's share when a message's captured bytes do
// not cover its skeleton (tiny messages whose original used the shorter
// string-content form): an empty text block is rejected by some servers.
const minBlockBytes = 4

// evenShares splits budget over n blocks, the remainder going one byte each
// to the first blocks, so the shares sum to budget exactly whenever budget
// covers the minBlockBytes floor.
func evenShares(budget, n int) []int {
	shares := make([]int, n)
	if n == 0 {
		return shares
	}
	if budget < n*minBlockBytes {
		budget = n * minBlockBytes
	}
	per, rem := budget/n, budget%n
	for i := range shares {
		shares[i] = per
		if i < rem {
			shares[i]++
		}
	}
	return shares
}

// synthText returns a deterministic string of approximately n bytes drawn
// from docs at an offset chosen by sha256(seed). Same seed → same bytes,
// so two replays of the same original block produce identical content and
// the server's prefix cache treats them identically.
//
// We slice the docs corpus starting at a hash-derived offset; for n
// larger than len(docs)-offset we wrap.
//
// Every cut falls on a rune boundary, and the output is always exactly n
// bytes of valid UTF-8 (docs being valid UTF-8, which loading ensures):
// the start offset moves forward to the next rune start, a chunk ends
// before a rune that would overrun it, and a final rune that does not fit
// in the remaining bytes is replaced by ASCII spaces. Cutting through a
// multi-byte rune would put bytes on the wire that encoding/json turns into
// U+FFFD, which a model may then echo back and the verify pass would score
// as decode corruption.
func synthText(seed string, n int, docs string) string {
	if n <= 0 {
		return ""
	}
	if len(docs) == 0 {
		// Fallback: repeat the hash so we always have *something* of the
		// right size.
		base := seed
		if base == "" {
			base = "x"
		}
		return cutRunes(strings.Repeat(base, (n/len(base))+1), n)
	}
	off := hashOffset(seed, len(docs))
	for off < len(docs) && !utf8.RuneStart(docs[off]) {
		off++
	}
	var b strings.Builder
	b.Grow(n)
	for b.Len() < n {
		if off >= len(docs) {
			off = 0
		}
		end := min(off+n-b.Len(), len(docs))
		for end > off && end < len(docs) && !utf8.RuneStart(docs[end]) {
			end--
		}
		if end == off {
			// The next rune is longer than the bytes left.
			b.WriteString(strings.Repeat(" ", n-b.Len()))
			break
		}
		b.WriteString(docs[off:end])
		off = end
	}
	return b.String()
}

// cutRunes is s[:n] on a rune boundary, padded back to n bytes with ASCII
// spaces when the boundary falls short.
func cutRunes(s string, n int) string {
	if n >= len(s) {
		return s
	}
	end := n
	for end > 0 && !utf8.RuneStart(s[end]) {
		end--
	}
	return s[:end] + strings.Repeat(" ", n-end)
}

// replaySizing is how replay sizes synthesized content. By default every
// part is sized to its captured bytes (see buildMessageContent). Scale, when
// set (> 0 and != 1), multiplies the bytes of everything the server
// tokenizes: system text, tool descriptions, and message content, tool_use
// input included. Structure and thinking signatures keep their captured
// sizes. The scale comes from --replay-token-scale or from calibration
// against the serving tokenizer (replay_calibrate.go); it corrects the
// density of synthesized text, which is the same text in every part, so
// tools scale with the rest. CharsPerToken (--replay-chars-per-token) sizes
// from captured tokens instead of bytes.
type replaySizing struct {
	CharsPerToken float64
	Scale         float64
	IDTokens      float64 // output tokens per id of an answer, 0 = not measured
	ModelFactor   float64 // the captured model's share in Scale, 0 = none (replayModelFactors)
}

// budget is a part's size before scaling: captured bytes, or captured tokens
// times CharsPerToken.
func (z replaySizing) budget(bytes, tokens int) int {
	return sizeBudget(bytes, tokens, z.CharsPerToken)
}

// scaled applies Scale to n tokenizable bytes.
func (z replaySizing) scaled(n int) int {
	if z.Scale <= 0 || z.Scale == 1 || n <= 0 {
		return n
	}
	return int(math.Round(float64(n) * z.Scale))
}

// systemBytes is a system block's synthesized text size. The block's
// captured bytes include its JSON structure; the text is sized to all of it,
// a few bytes over, which keeps every system prompt the size it has always
// been at scale 1.
func (z replaySizing) systemBytes(b RouterReplaySystemBlock) int {
	return z.scaled(z.budget(b.Bytes, b.Tokens))
}

// sizeBudget picks the byte budget for a content-sizing site. By default
// (charsPerToken == 0, or the block carries no captured Tokens count) it
// falls back to the capture's raw byte count — byte-faithful sizing.
// With --replay-chars-per-token set and tokens > 0, it instead returns
// round(tokens * charsPerToken): the serving tokenizer's count on synthetic
// text runs ~3-4 chars/token, so byte-faithful replay bodies under-tokenize
// relative to the original (production) capture; sizing off the captured
// token count lands the replay's token count near the original's.
func sizeBudget(bytes int, tokens int, charsPerToken float64) int {
	if charsPerToken > 0 && tokens > 0 {
		return int(math.Round(float64(tokens) * charsPerToken))
	}
	return bytes
}

func hashOffset(seed string, mod int) int {
	if mod <= 0 {
		return 0
	}
	h := sha256.Sum256([]byte(seed))
	v := binary.BigEndian.Uint64(h[:8])
	return int(v % uint64(mod))
}

func shortHashHex(seed string) string {
	h := sha256.Sum256([]byte(seed))
	return fmt.Sprintf("%x", h[:4])
}

// openAITools wraps one description per tool in the OpenAI shape.
func openAITools(spec *RouterReplayToolsSpec, descs []string) []map[string]interface{} {
	tools := make([]map[string]interface{}, 0, len(descs))
	for i, d := range descs {
		tools = append(tools, map[string]interface{}{
			"type": "function",
			"function": map[string]interface{}{
				"name":        fmt.Sprintf("tool_%s_%03d", shortHashHex(spec.Hash), i),
				"description": d,
				"parameters": map[string]interface{}{
					"type":       "object",
					"properties": map[string]interface{}{},
				},
			},
		})
	}
	return tools
}

// ---- OpenAI /v1/chat/completions body builder ----
