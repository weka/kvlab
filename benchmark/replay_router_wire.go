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
// Determinism: every synthesized block is keyed by its original hash, so
// two requests that referenced the same block (same hash) emit byte-
// identical bytes for it. That preserves the server's prefix-cache hit
// pattern as the original capture experienced it.
//
// Content source: bytes are drawn from the embedded docs corpus, sliced
// at an offset derived from the hash. For sizes larger than the corpus
// we wrap around. Tools are synthesized as N valid tool definitions
// proportioned to fill the original tools.bytes total.

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"unicode/utf8"

	"github.com/weka/kvlab/llm"
)

// verboseOutputInstruction is appended as a system block/message in every
// replay mode. Retargeting max_tokens upward (e.g. via --replay-output-ratio)
// is a no-op unless the model is actually nudged to keep generating instead
// of stopping at its natural response length, so this instruction is injected
// to make the cap load-bearing.
const verboseOutputInstruction = "Provide a thorough, detailed response and keep elaborating rather than stopping early."

// replayLengthAsk names the CURRENT request's output budget to the model, in
// words. The generic keep-elaborating instruction holds ~50% conformity on
// large budgets and stronger generic wording measured WORSE — a model has no
// way to know how much elaboration is wanted, so it guesses. The budget is
// known per request, and the only cache-safe place for per-request text is
// the tail, after the shared history: a varying instruction in the system
// slot would fork every request's prefix at the top and destroy the replay's
// sharing structure.
//
// The ask names TWICE the captured length (1 token ~ 0.75 English words, so
// words = 1.5 x tokens ~ 2x the true size). Overshooting is free — the server
// clamps at max_tokens — and the model delivers a consistent fraction of
// whatever figure it is given. The curve measured at 300 requests: asking the
// exact length yields 84.8% conformity, twice yields 90.5%, four times drops
// to 72.6% — a number too far past plausible gets discounted the same way
// "write infinitely" does. Two is the peak, hard-coded rather than exposed:
// it compensates for how models discount length asks, which is not a property
// an operator tunes per run.
//
// Below ~16 tokens no ask is made: "write about 6 words" reads as a trick,
// and tiny budgets conform by clamping anyway.
func replayLengthAsk(maxTokens int) string {
	if maxTokens < 16 {
		return ""
	}
	words := maxTokens * 3 / 2
	return fmt.Sprintf("\n\nWrite a response of at least %d words. Keep elaborating with relevant"+
		" detail until you reach that length — do not stop short of it.", words)
}

// buildAnthropicMessagesBody reconstructs the body of a POST /v1/messages
// request that matches the original capture's shape and size as closely
// as possible. Returns the marshaled JSON bytes and the canonical text
// string (all synthesized content concatenated in generation order) for
// feeding into the content-level cache estimator.
//
// inj carries the UUID cache-coherency injection (--verify,
// router path — see replay_router_uuid.go); nil means "no injection",
// leaving the body byte-for-byte identical to before this feature existed.
func buildAnthropicMessagesBody(req RouterReplayRequest, docs string, modelName string, runID string, outputRatio float64, minOutputTokens int, forceVolume bool, sz replaySizing, inj *uuidInjection) ([]byte, string, error) {
	var stampByHash map[string]turnStamp
	if inj != nil {
		stampByHash = inj.StampByHash
	}
	body := map[string]interface{}{
		"model":      modelName,
		"max_tokens": pickMaxTokens(req, outputRatio, minOutputTokens),
		"stream":     req.Stream,
	}
	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	if req.TopP != nil {
		body["top_p"] = *req.TopP
	}
	if req.TopK != nil {
		body["top_k"] = *req.TopK
	}
	if len(req.Thinking) > 0 {
		body["thinking"] = json.RawMessage(req.Thinking)
	}

	var systemArr []map[string]interface{}
	if len(req.SystemBlocks) > 0 {
		systemArr = buildSystem(effectiveSystemBlocks(req.SystemBlocks), docs, sz)
	}
	if runID != "" {
		stamp := map[string]interface{}{
			"type": "text",
			"text": fmt.Sprintf("<ignore>RUN_GUID: %s</ignore>", runID),
		}
		systemArr = append([]map[string]interface{}{stamp}, systemArr...)
	}

	// Both modes carry the instruction — see the openai path's comment.
	systemArr = append(systemArr, map[string]interface{}{
		"type": "text",
		"text": verboseOutputInstruction,
	})
	hoisted, convMsgs := splitHoistedSystem(req)
	hoistedText := make([]string, len(hoisted))
	for i, m := range hoisted {
		hoistedText[i] = hoistedSystemText(m, docs, sz)
		systemArr = append(systemArr, map[string]interface{}{
			"type": "text",
			"text": hoistedText[i],
		})
	}
	if len(systemArr) > 0 {
		body["system"] = systemArr
	}
	if req.Tools != nil && req.Tools.Count > 0 {
		body["tools"] = prependRunStampTool(buildTools(req.Tools, docs, sz), runID)
	}
	var msgs []map[string]interface{}
	if len(convMsgs) > 0 {
		msgs = buildMessages(convMsgs, docs, sz, stampByHash)
	}
	tail := ""
	if inj != nil {
		tail = replayReciteWindowInstruction(inj.ReciteLabels)
	}
	tail += replayLengthAsk(pickMaxTokens(req, outputRatio, minOutputTokens))
	if tail != "" {
		msgs = appendTailMessageAnthropic(msgs, tail)
	}
	if len(msgs) > 0 {
		body["messages"] = msgs
	}

	// Collect canonical text for the cache estimator. Uses the SAME
	// buildMessageContent(m, docs, stampByHash) call as buildMessages above
	// so the cache-estimate canonical matches the wire body exactly
	// (including any inline turn-stamp markers).
	var canonical strings.Builder
	if runID != "" {
		canonical.WriteString(fmt.Sprintf("<ignore>RUN_GUID: %s</ignore>", runID))
	}
	for _, b := range effectiveSystemBlocks(req.SystemBlocks) {
		canonical.WriteString(synthText(b.Hash, sz.systemBytes(b), docs))
	}
	// Hoisted system messages ride in the system array, ahead of the tools.
	for _, t := range hoistedText {
		canonical.WriteString(t)
	}
	if req.Tools != nil && req.Tools.Count > 0 {
		for _, d := range toolDescriptions(req.Tools, docs, sz) {
			canonical.WriteString(d)
		}
	}
	for _, m := range convMsgs {
		blocks := buildMessageContent(m, docs, sz, stampByHash)
		for _, blk := range blocks {
			if t, ok := blk["text"]; ok {
				canonical.WriteString(fmt.Sprintf("%v", t))
			}
			if t, ok := blk["content"]; ok {
				canonical.WriteString(fmt.Sprintf("%v", t))
			}
			if t, ok := blk["thinking"]; ok {
				canonical.WriteString(fmt.Sprintf("%v", t))
			}
			if t, ok := blk["input"]; ok {
				if mm, ok2 := t.(map[string]interface{}); ok2 {
					if p, ok3 := mm["_padding"]; ok3 {
						canonical.WriteString(fmt.Sprintf("%v", p))
					}
				}
			}
		}
	}
	if inj != nil {
		canonical.WriteString(replayReciteWindowInstruction(inj.ReciteLabels))
	}

	bodyBytes, err := json.Marshal(body)
	return bodyBytes, canonical.String(), err
}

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
// message only at the start reject such a request. Both body builders put the
// hoisted messages straight after the request's own system blocks and the
// output instruction: OpenAI as one system message each (consecutive with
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

// hoistedSystemText flattens a hoisted system message to the one string the
// Anthropic system array carries for it, joining its blocks with a newline as
// the OpenAI builder does for a system-role message.
func hoistedSystemText(m RouterReplayMessage, docs string, sz replaySizing) string {
	var parts []string
	for _, blk := range buildMessageContent(m, docs, sz, nil) {
		for _, k := range []string{"text", "content", "thinking"} {
			if t, ok := blk[k]; ok {
				parts = append(parts, fmt.Sprintf("%v", t))
			}
		}
	}
	return strings.Join(parts, "\n")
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
// failed to recite. The floor gives every request room to finish reasoning AND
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

// buildSystem rebuilds the system array as a list of text blocks sized to
// match each original system block's bytes (or, with sz.CharsPerToken > 0, its
// captured token count). cache_control is preserved when present so the
// server caches at the same boundaries.
func buildSystem(blocks []RouterReplaySystemBlock, docs string, sz replaySizing) []map[string]interface{} {
	out := make([]map[string]interface{}, 0, len(blocks))
	for _, b := range blocks {
		entry := map[string]interface{}{
			"type": "text",
			"text": synthText(b.Hash, sz.systemBytes(b), docs),
		}
		if b.CacheControl != "" {
			entry["cache_control"] = map[string]string{"type": b.CacheControl}
		}
		out = append(out, entry)
	}
	return out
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

// buildTools rebuilds an Anthropic tools array of Count entries that
// canonically marshals to the original Bytes (or, with sz.CharsPerToken > 0, is
// sized off the captured Tokens instead). Each tool has a stable name derived
// from the tools.hash + its index, and a description padded with docs to
// round out the total size.
func buildTools(spec *RouterReplayToolsSpec, docs string, sz replaySizing) []map[string]interface{} {
	descs := toolDescriptions(spec, docs, sz)
	tools := make([]map[string]interface{}, len(descs))
	for i, d := range descs {
		t := toolSkeleton(spec, i)
		t["description"] = d
		tools[i] = t
	}
	return tools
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

// toolDescriptions synthesizes the description of each of spec's Count
// tools. The capture's tools bytes are the canonical JSON of the whole tools
// array, so the descriptions split what is left of it after the array of
// skeletons (toolSkeleton, brackets and commas) evenly: the synthesized array
// in the Anthropic shape is as long as the captured one. The original
// tools' schemas are prompt content too; here they ride in the
// descriptions. Both wire formats send these same descriptions, so the
// content a server tokenizes does not depend on the format.
func toolDescriptions(spec *RouterReplayToolsSpec, docs string, sz replaySizing) []string {
	n := spec.Count
	if n <= 0 {
		n = 1
	}
	skeleton := 2 + (n - 1) // [ ] and the commas
	for i := 0; i < n; i++ {
		b, _ := json.Marshal(toolSkeleton(spec, i))
		skeleton += len(b)
	}
	shares := evenShares(sz.budget(spec.Bytes, spec.Tokens)-skeleton, n)
	out := make([]string, n)
	for i := range out {
		out[i] = synthText(fmt.Sprintf("%s:tool:%d", spec.Hash, i), sz.scaled(shares[i]), docs)
	}
	return out
}

// buildMessages rebuilds the messages array — preserving role and block
// shape of each message. Every block's content is sized to an even share of
// the message's captured Bytes (see buildMessageContent). For tool_use and
// tool_result blocks
// we preserve the original ids verbatim so the conversation maintains a
// valid reference graph that matches what the original capture sent.
// stampByHash is inj.StampByHash (nil when --verify is off) —
// threaded down to buildMessageContent, which appends each qualifying
// turn's inline UUID marker to its own synthesized content.
func buildMessages(msgs []RouterReplayMessage, docs string, sz replaySizing, stampByHash map[string]turnStamp) []map[string]interface{} {
	out := make([]map[string]interface{}, 0, len(msgs))
	for _, m := range msgs {
		content := buildMessageContent(m, docs, sz, stampByHash)
		entry := map[string]interface{}{
			"role":    roleOrUser(m.Role),
			"content": content,
		}
		// Anthropic's cache_control sits on individual content blocks, not
		// on the message — but the redacted form aggregated message-level
		// cache_control. Apply it to the last content block of this
		// message (which is the canonical anchor point in the original).
		if m.CacheControl != "" && len(content) > 0 {
			last := content[len(content)-1]
			last["cache_control"] = map[string]string{"type": m.CacheControl}
			content[len(content)-1] = last
		}
		out = append(out, entry)
	}
	return out
}

func roleOrUser(role string) string {
	if role == "user" || role == "assistant" || role == "system" {
		return role
	}
	return "user"
}

// appendTailMessageAnthropic appends text (the windowed recite ask — see
// replayReciteWindowInstruction) to the end of an Anthropic messages array,
// preserving strict user/
// assistant role alternation (Anthropic rejects consecutive same-role
// messages, and "system" is not a valid role inside `messages` at all):
//   - if the array is empty, or the last message is role "assistant", a
//     NEW role="user" message carrying the text is appended (valid
//     alternation; a fresh assistant turn should never have text
//     injected into it after the fact).
//   - if the last message is role "user" (the common case — router-replay
//     requests carry history up to, but not including, the response being
//     generated), the text is appended as an additional content block on
//     THAT message instead of a new one.
func appendTailMessageAnthropic(msgs []map[string]interface{}, text string) []map[string]interface{} {
	if text == "" {
		return msgs
	}
	newUserMsg := map[string]interface{}{
		"role":    "user",
		"content": []map[string]interface{}{{"type": "text", "text": text}},
	}
	if len(msgs) == 0 {
		return append(msgs, newUserMsg)
	}
	last := msgs[len(msgs)-1]
	if last["role"] != "user" {
		return append(msgs, newUserMsg)
	}
	content, _ := last["content"].([]map[string]interface{})
	content = append(content, map[string]interface{}{"type": "text", "text": text})
	last["content"] = content
	msgs[len(msgs)-1] = last
	return msgs
}

// buildMessageContent materializes per-block content for one message.
// block_types lists the kinds in order; we use tool_use_ids and
// tool_result_ids to populate ids on the matching blocks (in order of
// appearance in block_types).
//
// Sizing: the capture records one byte count per message — the canonical
// JSON of the whole message, role and content array included — and nothing
// per block. The message is first built as its skeleton (every block with
// empty content, ids and names in place), and the captured bytes minus the
// skeleton's canonical JSON size are split over EVERY block: text,
// tool_result content, thinking, tool_use input (a "_padding" string inside
// the input object), image and any other kind, in proportion to its type's
// weight (blockWeight). So the synthesized message, marshaled in the
// capture's (Anthropic) shape, is as long as the captured one, and its
// content bytes are the capture's less only the JSON structure both carry.
//
// A thinking block's share is mostly its signature, as in the capture: the
// thinking text gets thinkingTextPermille of it and a synthesized
// "signature" the rest. A server does not tokenize a signature, so the
// prompt carries the thinking text the original did, not its signature's
// bytes as text.
//
// Images become text blocks of their share, never image data: the capture
// sized an image by its base64 payload, which is what the share reproduces
// in bytes, though a real image tokenizes far below its payload.
//
// Content seed and size come from m.contentSource(): the message's own hash
// and captured size, or, for a message that repeats an earlier one but for
// its cache_control marker, that earlier message's (carryContentSeeds), so
// both are sent with the same content bytes.
//
// stampByHash is inj.StampByHash (nil when --verify is off, or
// when this message isn't a qualifying turn). When m's content seed is a key
// in stampByHash, the labeled marker "\n\n[turn-N id: <uuid>]" is appended to
// the LAST "text"-type block's synthesized content, at a position wholly
// determined by that seed (the one synthText keys on) — so two
// requests carrying the same turn emit byte-identical content for it,
// preserving the within-session cache-hit property. Only count==1
// (genuinely per-session) messages are ever present in stampByHash — see
// isQualifyingUserTurn — so a cross-session-shared message is never
// perturbed.
func buildMessageContent(m RouterReplayMessage, docs string, sz replaySizing, stampByHash map[string]turnStamp) []map[string]interface{} {
	out := messageSkeleton(m)
	weights := make([]int, len(out))
	for i, t := range m.BlockTypes {
		weights[i] = blockWeight(t)
	}
	src := m.contentSource()
	sized := m
	sized.Bytes, sized.Tokens, sized.CacheControl = src.Bytes, src.Tokens, src.CacheControl
	shares := weightedShares(sz.budget(sized.Bytes, sized.Tokens)-messageSkeletonBytes(sized, out), weights)
	for i, blk := range out {
		blockSeed := fmt.Sprintf("%s:block:%d", src.Seed, i)
		// sz.scaled applies a calibrated content scale to what the server
		// tokenizes; a signature is not tokenized and keeps its share.
		switch m.BlockTypes[i] {
		case "text":
			blk["text"] = synthText(blockSeed, sz.scaled(shares[i]), docs)
		case "tool_use":
			blk["input"] = map[string]interface{}{"_padding": synthText(blockSeed+":input", sz.scaled(shares[i]), docs)}
		case "tool_result":
			blk["content"] = synthText(blockSeed+":result", sz.scaled(shares[i]), docs)
		case "thinking":
			text := shares[i] * thinkingTextPermille / 1000
			blk["thinking"] = synthText(blockSeed+":thinking", sz.scaled(text), docs)
			blk["signature"] = synthText(blockSeed+":signature", shares[i]-text, docs)
		case "image":
			blk["text"] = synthText(blockSeed+":image", sz.scaled(shares[i]), docs)
		default:
			blk["text"] = synthText(blockSeed+":fallback", sz.scaled(shares[i]), docs)
		}
	}
	if stamp, ok := stampByHash[src.Seed]; ok {
		marker := "\n\n[" + stamp.Label + " id: " + stamp.UUID + "]"
		for i := len(out) - 1; i >= 0; i-- {
			if out[i]["type"] == "text" {
				out[i]["text"] = fmt.Sprintf("%v", out[i]["text"]) + marker
				break
			}
		}
	}
	return out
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

// messageSkeletonBytes is the canonical JSON size of m with skeleton as its
// content: the capture's own measure (json.Marshal of the message object),
// so captured bytes minus this is exactly the content the capture's size
// leaves room for. cache_control counts because buildMessages puts it on the
// last block, as the capture's message carried it. The role is the captured
// one, with "developer" measured as "system" so --replay-system-first (which
// renames it) does not change a message's content.
func messageSkeletonBytes(m RouterReplayMessage, skeleton []map[string]interface{}) int {
	content := make([]map[string]interface{}, len(skeleton))
	copy(content, skeleton)
	if m.CacheControl != "" && len(content) > 0 {
		last := make(map[string]interface{}, len(content[len(content)-1])+1)
		for k, v := range content[len(content)-1] {
			last[k] = v
		}
		last["cache_control"] = map[string]string{"type": m.CacheControl}
		content[len(content)-1] = last
	}
	role := m.Role
	if isSystemRole(role) {
		role = "system"
	}
	b, _ := json.Marshal(map[string]interface{}{"role": role, "content": content})
	return len(b)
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

// buildOpenAITools rebuilds the tools array in the OpenAI
// {"type":"function","function":{...}} wrapper shape, with the same names
// and descriptions as buildTools (see toolDescriptions).
func buildOpenAITools(spec *RouterReplayToolsSpec, docs string, sz replaySizing) []map[string]interface{} {
	descs := toolDescriptions(spec, docs, sz)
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

// buildOpenAIChatCompletionsBody translates a router-replay request
// (originally captured in Anthropic /v1/messages format) into an
// OpenAI-compatible /v1/chat/completions body. The same deterministic synth
// content is used, so prefix-cache patterns are preserved. Returns the
// marshaled JSON bytes and a canonical text string for the cache estimator.
//
// Key translations:
//   - System blocks become "system"-role messages prepended to the messages
//     array. Anthropic's bare-string system is not supported in the replay
//     path (the capture always uses content-block arrays).
//   - Per-block content arrays are collapsed into plain strings where the
//     message only has text blocks (the common case). Multi-block messages
//     (text + tool_use, or text + tool_result) are downgraded to text-only
//     with a warning because OpenAI's tool-use wire format is structurally
//     different (tool_calls delta vs content blocks with ids). Tool-use
//     translation is deferred to a follow-up.
//   - Anthropic-specific fields (top_k, thinking) are dropped.
//   - Stream options with include_usage are set so we get token counts in
//     the final SSE chunk.
//
// inj carries the UUID cache-coherency injection (--verify,
// router path — see replay_router_uuid.go); nil means "no injection".
// reasoningEffort and thinking come from the model spec's reasoning_effort=/
// thinking= parameters (llm.DynamicModelConfig — see replayPoster's fields of
// the same name).
//
// reasoningEffort is resolved by llm.ResolveReasoningEffort — the same
// three-state contract the generic OpenAI Chat client (llm/openai.go) uses,
// so replay and non-replay traffic default identically: unset sends "none"
// explicitly (some servers default a high effort otherwise — vLLM 0.28
// defaults DeepSeek-V4 to "high", which injects a large reasoning
// instruction that skews replay content and timing); "omit" drops the key
// from the body entirely, for reproducing a run captured before this field
// was ever sent; any other value (low/medium/high/max/...) is forwarded
// verbatim.
//
// thinking is a plain passthrough with no default, mirroring how the
// non-replay OpenAI client (llm/openai.go) forwards it: added to the body
// only when non-empty.
//
// sglang requests cached-token reporting per-request via
// return_cached_tokens_details. That is necessary but not sufficient: the
// server must ALSO be launched with --enable-cache-report
// (sglang/srt/entrypoints/openai/serving_chat.py checks both the request
// field and tokenizer_manager.server_args.enable_cache_report) — the same
// two-sided requirement as vLLM's --enable-prompt-tokens-details flag.
// Without either half, usage.prompt_tokens_details is simply absent from
// every SGLang response, and cache hit rate always reads as 0 — see
// cacheWarningMessage in auto.go, which surfaces this in the run summary.
func buildOpenAIChatCompletionsBody(req RouterReplayRequest, docs string, modelName string, runID string, outputRatio float64, minOutputTokens int, forceVolume bool, sz replaySizing, inj *uuidInjection, reasoningEffort string, thinking string, sglang bool) ([]byte, string, error) {
	var stampByHash map[string]turnStamp
	if inj != nil {
		stampByHash = inj.StampByHash
	}
	body := map[string]interface{}{
		"model":      modelName,
		"max_tokens": pickMaxTokens(req, outputRatio, minOutputTokens),
		"stream":     req.Stream,
	}
	if sglang {
		body["return_cached_tokens_details"] = true
	}
	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	if req.TopP != nil {
		body["top_p"] = *req.TopP
	}
	if req.Stream {
		so := map[string]interface{}{"include_usage": true}
		if !sglang && openAIContinuousUsage.Load() {
			// Per-chunk usage gives the decode-rate gate exact streamed token
			// counts (a delta can carry several tokens under spec decode).
			so["continuous_usage_stats"] = true
		}
		body["stream_options"] = so
	}
	if value, ok := llm.ResolveReasoningEffort(llm.ReasoningEffort(reasoningEffort)); ok {
		body["reasoning_effort"] = value
	}
	if thinking != "" {
		body["thinking"] = thinking
	}

	// Build messages array: system blocks first, then user/assistant messages.
	messages := make([]map[string]interface{}, 0)

	// System blocks become system-role messages at the front of the array.
	if len(req.SystemBlocks) > 0 {
		sysBlocks := buildSystem(effectiveSystemBlocks(req.SystemBlocks), docs, sz)
		for _, b := range sysBlocks {
			text := ""
			if t, ok := b["text"]; ok {
				text = fmt.Sprintf("%v", t)
			}
			messages = append(messages, map[string]interface{}{
				"role":    "system",
				"content": text,
			})
		}
	}
	if runID != "" {
		stamp := map[string]interface{}{
			"role":    "system",
			"content": fmt.Sprintf("<ignore>RUN_GUID: %s</ignore>", runID),
		}
		messages = append([]map[string]interface{}{stamp}, messages...)
	}

	// The keep-generating instruction rides in both modes, so forced and
	// unforced runs send byte-identical prompts and differ only by
	// ignore_eos — the clean A/B for whether prompting alone can hold output
	// at the captured budget.
	messages = append(messages, map[string]interface{}{
		"role":    "system",
		"content": verboseOutputInstruction,
	})
	if forceVolume {
		// --force-output-volume: vLLM ignores the stop token, so the
		// (possibly retargeted) budget is filled deterministically — 100%
		// conformity, at the cost of padding every response past its natural
		// end with degenerate output. The default leaves the prompt in
		// charge: ~90% conformity, genuine text throughout.
		body["ignore_eos"] = true
	}

	// Convert conversation messages. For text-only messages we produce a
	// plain-string content field (which OpenAI and most OpenAI-compatible
	// servers handle). Mixed-block messages (tool_use, tool_result, thinking)
	// are flattened to text: we extract the synthesized text content from
	// each block and join them with newlines, and log a one-time warning so
	// the operator knows tool fidelity is lost.
	if len(req.Messages) > 0 {
		openaiMsgs := buildOpenAIMessages(req.Messages, docs, sz, stampByHash)
		messages = append(messages, openaiMsgs...)
	}

	tailAsk := ""
	if inj != nil {
		tailAsk = replayReciteWindowInstruction(inj.ReciteLabels)
	}
	tailAsk += replayLengthAsk(pickMaxTokens(req, outputRatio, minOutputTokens))
	if tailAsk != "" {
		messages = appendTailMessageOpenAI(messages, tailAsk)
	}

	body["messages"] = messages
	if req.Tools != nil && req.Tools.Count > 0 {
		body["tools"] = prependRunStampToolOpenAI(buildOpenAITools(req.Tools, docs, sz), runID)
	}

	// Collect canonical text for the cache estimator (system blocks +
	// messages). Uses the SAME buildMessageContent(m, docs, stampByHash)
	// call as buildOpenAIMessages above so the cache-estimate canonical
	// matches the wire body exactly (including any inline turn-stamp
	// markers).
	var canonical strings.Builder
	if runID != "" {
		canonical.WriteString(fmt.Sprintf("<ignore>RUN_GUID: %s</ignore>", runID))
	}
	for _, b := range effectiveSystemBlocks(req.SystemBlocks) {
		canonical.WriteString(synthText(b.Hash, sz.systemBytes(b), docs))
	}
	for _, m := range req.Messages {
		blocks := buildMessageContent(m, docs, sz, stampByHash)
		for _, blk := range blocks {
			if t, ok := blk["text"]; ok {
				canonical.WriteString(fmt.Sprintf("%v", t))
			}
			if t, ok := blk["content"]; ok {
				canonical.WriteString(fmt.Sprintf("%v", t))
			}
			if t, ok := blk["thinking"]; ok {
				canonical.WriteString(fmt.Sprintf("%v", t))
			}
		}
	}
	if inj != nil {
		canonical.WriteString(replayReciteWindowInstruction(inj.ReciteLabels))
	}

	bodyBytes, err := json.Marshal(body)
	return bodyBytes, canonical.String(), err
}

// appendTailMessageOpenAI appends text (the windowed recite ask — see
// replayReciteWindowInstruction) to the end of an OpenAI messages array.
// Unlike Anthropic, OpenAI has no
// strict role-alternation requirement, but we still fold the text into the
// last message's content when that message is one the model would read as
// its own turn's input (user/system/tool) rather than always creating a
// new message — keeping the shape close to a real client's behavior. If
// the last message is "assistant" (or there are no messages at all), a new
// role="user" message carrying the text is appended instead.
func appendTailMessageOpenAI(msgs []map[string]interface{}, text string) []map[string]interface{} {
	if text == "" {
		return msgs
	}
	newUserMsg := map[string]interface{}{"role": "user", "content": text}
	if len(msgs) == 0 {
		return append(msgs, newUserMsg)
	}
	last := msgs[len(msgs)-1]
	role, _ := last["role"].(string)
	if role == "assistant" {
		return append(msgs, newUserMsg)
	}
	existing, _ := last["content"].(string)
	if existing != "" {
		last["content"] = existing + "\n\n" + text
	} else {
		last["content"] = text
	}
	msgs[len(msgs)-1] = last
	return msgs
}

// buildOpenAIMessages converts router-replay messages into OpenAI chat
// messages. tool_use blocks become tool_calls on the assistant message;
// tool_result blocks become separate role="tool" messages. Orphaned
// tool_result blocks (no matching prior tool_call) are folded into user text.
// stampByHash is threaded through to buildMessageContent (see its doc).
func buildOpenAIMessages(msgs []RouterReplayMessage, docs string, sz replaySizing, stampByHash map[string]turnStamp) []map[string]interface{} {
	out := make([]map[string]interface{}, 0, len(msgs))
	seenToolCallIDs := map[string]bool{}

	for _, m := range msgs {
		blocks := buildMessageContent(m, docs, sz, stampByHash)
		role := roleOrUser(m.Role)

		if role == "assistant" {
			var textParts []string
			var toolCalls []map[string]interface{}
			for _, blk := range blocks {
				switch blk["type"] {
				case "tool_use":
					id := fmt.Sprintf("%v", blk["id"])
					name := fmt.Sprintf("%v", blk["name"])
					argBytes, _ := json.Marshal(blk["input"])
					toolCalls = append(toolCalls, map[string]interface{}{
						"id":   id,
						"type": "function",
						"function": map[string]interface{}{
							"name":      name,
							"arguments": string(argBytes),
						},
					})
					seenToolCallIDs[id] = true
				case "text":
					textParts = append(textParts, fmt.Sprintf("%v", blk["text"]))
				case "thinking":
					textParts = append(textParts, fmt.Sprintf("%v", blk["thinking"]))
				default:
					if t, ok := blk["text"]; ok {
						textParts = append(textParts, fmt.Sprintf("%v", t))
					}
				}
			}
			msg := map[string]interface{}{
				"role":    "assistant",
				"content": strings.Join(textParts, "\n"),
			}
			if len(toolCalls) > 0 {
				msg["tool_calls"] = toolCalls
			}
			out = append(out, msg)
		} else {
			var textParts []string
			var toolMsgs []map[string]interface{}
			for _, blk := range blocks {
				switch blk["type"] {
				case "tool_result":
					id := fmt.Sprintf("%v", blk["tool_use_id"])
					if id != "" && seenToolCallIDs[id] {
						toolMsgs = append(toolMsgs, map[string]interface{}{
							"role":         "tool",
							"tool_call_id": id,
							"content":      fmt.Sprintf("%v", blk["content"]),
						})
					} else {
						// Orphan: fold content into user text to keep the request valid.
						textParts = append(textParts, fmt.Sprintf("%v", blk["content"]))
					}
				case "text":
					textParts = append(textParts, fmt.Sprintf("%v", blk["text"]))
				case "thinking":
					textParts = append(textParts, fmt.Sprintf("%v", blk["thinking"]))
				default:
					if t, ok := blk["text"]; ok {
						textParts = append(textParts, fmt.Sprintf("%v", t))
					}
				}
			}
			// Emit valid tool messages first, then user text if any (or always
			// when no tool messages were emitted).
			out = append(out, toolMsgs...)
			if len(textParts) > 0 || len(toolMsgs) == 0 {
				out = append(out, map[string]interface{}{
					"role":    role,
					"content": strings.Join(textParts, "\n"),
				})
			}
		}
	}
	return out
}
