package benchmark

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"strings"
	"text/tabwriter"
	"time"
)

// Resending a kept request, and judging what comes back.
//
// Two callers, one engine: runAutoRepro after a benchmark (every repro/ entry
// K times to the backend that served it, so it reads the same warm cache) and
// `kvlab debug resend` by hand (any endpoint: the same one, a fresh
// deployment, an HBM-only server, optionally salted so no cache can serve the
// prompt). Both send strictly one request at a time: a resend measures the
// cache's state, and concurrent resends would change it.

// reproFirstDeltas is how many content deltas keep their raw bytes. The
// GLM-5.3-Flash pattern this is for is a single U+FFFD at character 0, so
// the first token's bytes are the evidence.
const reproFirstDeltas = 3

// sseDelta is one content-carrying event as it arrived: the raw event line,
// the text it carried (and its bytes in hex, so an invalid sequence decoded
// to U+FFFD stays visible as EF BF BD), and the token ids or token bytes when
// the server returned logprobs.
type sseDelta struct {
	Index         int      `json:"index"`
	Channel       string   `json:"channel"` // content | reasoning
	Raw           string   `json:"raw"`
	Text          string   `json:"text"`
	TextHex       string   `json:"text_hex"`
	Tokens        []string `json:"tokens,omitempty"`
	TokenBytesHex []string `json:"token_bytes_hex,omitempty"`
}

type deltaLogprobs struct {
	Content []struct {
		Token string `json:"token"`
		Bytes []int  `json:"bytes"`
	} `json:"content"`
}

// deltaEvent decodes both wire formats' content events.
type deltaEvent struct {
	Type  string `json:"type"`
	Delta struct {
		Type     string `json:"type"`
		Text     string `json:"text"`
		Thinking string `json:"thinking"`
	} `json:"delta"`
	Choices []struct {
		Delta struct {
			Content          *string `json:"content"`
			ReasoningContent *string `json:"reasoning_content"`
			Reasoning        *string `json:"reasoning"`
		} `json:"delta"`
		Message struct {
			Content          *string `json:"content"`
			ReasoningContent *string `json:"reasoning_content"`
			Reasoning        *string `json:"reasoning"`
		} `json:"message"`
		Logprobs *deltaLogprobs `json:"logprobs"`
	} `json:"choices"`
	Content []struct {
		Type     string `json:"type"`
		Text     string `json:"text"`
		Thinking string `json:"thinking"`
	} `json:"content"`
}

func newDelta(i int, channel, raw, text string, lp *deltaLogprobs) sseDelta {
	d := sseDelta{Index: i, Channel: channel, Raw: raw, Text: text, TextHex: hex.EncodeToString([]byte(text))}
	if lp != nil {
		for _, c := range lp.Content {
			d.Tokens = append(d.Tokens, c.Token)
			if c.Bytes != nil {
				b := make([]byte, len(c.Bytes))
				for j, v := range c.Bytes {
					b[j] = byte(v)
				}
				d.TokenBytesHex = append(d.TokenBytesHex, hex.EncodeToString(b))
			}
		}
	}
	return d
}

// firstContentDeltas returns the first n events of raw (an SSE stream or a
// plain JSON body, either wire format) that carried content or reasoning
// text. A plain body is one delta holding the whole message.
func firstContentDeltas(raw []byte, n int) []sseDelta {
	var out []sseDelta
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) > 0 && trimmed[0] == '{' {
		var ev deltaEvent
		if json.Unmarshal(trimmed, &ev) != nil {
			return nil
		}
		raw := string(trimmed)
		if len(raw) > 2048 {
			raw = raw[:2048]
		}
		for _, c := range ev.Choices {
			for _, x := range []struct {
				ch string
				v  *string
			}{{"reasoning", c.Message.ReasoningContent}, {"reasoning", c.Message.Reasoning}, {"content", c.Message.Content}} {
				if x.v != nil && *x.v != "" && len(out) < n {
					out = append(out, newDelta(len(out), x.ch, raw, *x.v, c.Logprobs))
				}
			}
		}
		for _, b := range ev.Content {
			if t := b.Text + b.Thinking; t != "" && len(out) < n {
				ch := "content"
				if b.Type == "thinking" {
					ch = "reasoning"
				}
				out = append(out, newDelta(len(out), ch, raw, t, nil))
			}
		}
		return out
	}
	sc := bufio.NewScanner(bytes.NewReader(raw))
	sc.Buffer(make([]byte, 1<<16), 16<<20)
	for sc.Scan() && len(out) < n {
		line := sc.Text()
		data, ok := strings.CutPrefix(line, "data:")
		if !ok {
			continue
		}
		data = strings.TrimSpace(data)
		if data == "" || data == "[DONE]" {
			continue
		}
		var ev deltaEvent
		if json.Unmarshal([]byte(data), &ev) != nil {
			continue
		}
		if ev.Type == "content_block_delta" {
			if ev.Delta.Text != "" {
				out = append(out, newDelta(len(out), "content", line, ev.Delta.Text, nil))
			} else if ev.Delta.Thinking != "" {
				out = append(out, newDelta(len(out), "reasoning", line, ev.Delta.Thinking, nil))
			}
			continue
		}
		for _, c := range ev.Choices {
			text, ch := "", "content"
			switch {
			case c.Delta.ReasoningContent != nil && *c.Delta.ReasoningContent != "":
				text, ch = *c.Delta.ReasoningContent, "reasoning"
			case c.Delta.Reasoning != nil && *c.Delta.Reasoning != "":
				text, ch = *c.Delta.Reasoning, "reasoning"
			case c.Delta.Content != nil && *c.Delta.Content != "":
				text = *c.Delta.Content
			}
			if text != "" && len(out) < n {
				out = append(out, newDelta(len(out), ch, line, text, c.Logprobs))
			}
		}
	}
	return out
}

// withTokenIDs asks an OpenAI-compatible server for per-token logprobs with
// token ids in place of token text (vLLM's return_tokens_as_token_ids). Both
// leave the prompt, and so its cache lookup, unchanged. A body that already
// sets logprobs is left alone.
func withTokenIDs(body []byte) ([]byte, bool) {
	t := bytes.TrimLeft(body, " \t\r\n")
	if len(t) == 0 || t[0] != '{' || bytes.Contains(body, []byte(`"logprobs"`)) {
		return body, false
	}
	out := make([]byte, 0, len(t)+64)
	out = append(out, '{')
	out = append(out, `"logprobs":true,"return_tokens_as_token_ids":true`...)
	rest := bytes.TrimLeft(t[1:], " \t\r\n")
	if len(rest) > 0 && rest[0] != '}' {
		out = append(out, ',')
	}
	return append(out, rest...), true
}

// saltBody prepends a nonce line to the first thing the server tokenizes:
// for OpenAI the first message, for Anthropic the system prompt when there
// is one (it renders ahead of the messages), else the first message. Every
// token after it then differs from anything cached, on any tier.
func saltBody(body []byte, apiType, nonce string) ([]byte, error) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(body, &obj); err != nil {
		return nil, fmt.Errorf("salt: request body: %w", err)
	}
	line := nonce + "\n"
	if apiType == "anthropic" {
		if sys, ok := obj["system"]; ok && len(bytes.TrimSpace(sys)) > 0 && string(bytes.TrimSpace(sys)) != "null" {
			salted, err := saltContent(sys, line)
			if err != nil {
				return nil, err
			}
			obj["system"] = salted
			return json.Marshal(obj)
		}
	}
	var msgs []map[string]json.RawMessage
	if err := json.Unmarshal(obj["messages"], &msgs); err != nil || len(msgs) == 0 {
		return nil, fmt.Errorf("salt: request has no messages")
	}
	salted, err := saltContent(msgs[0]["content"], line)
	if err != nil {
		return nil, err
	}
	msgs[0]["content"] = salted
	b, err := json.Marshal(msgs)
	if err != nil {
		return nil, err
	}
	obj["messages"] = b
	return json.Marshal(obj)
}

// saltContent prefixes a content value: a string, or a list of blocks whose
// first text block gets the line (a text block is inserted when none leads).
func saltContent(raw json.RawMessage, line string) (json.RawMessage, error) {
	var s string
	if len(bytes.TrimSpace(raw)) == 0 || string(bytes.TrimSpace(raw)) == "null" {
		return json.Marshal(line)
	}
	if json.Unmarshal(raw, &s) == nil {
		return json.Marshal(line + s)
	}
	var blocks []map[string]any
	if err := json.Unmarshal(raw, &blocks); err != nil {
		return nil, fmt.Errorf("salt: content is neither a string nor a block list")
	}
	if len(blocks) > 0 && blocks[0]["type"] == "text" {
		if t, ok := blocks[0]["text"].(string); ok {
			blocks[0]["text"] = line + t
			return json.Marshal(blocks)
		}
	}
	blocks = append([]map[string]any{{"type": "text", "text": line}}, blocks...)
	return json.Marshal(blocks)
}

// resendNonce is a fresh salt line.
func resendNonce() string {
	b := make([]byte, 12)
	_, _ = rand.Read(b)
	return "kvlab-resend-salt " + hex.EncodeToString(b)
}

// resender sends kept requests one at a time.
type resender struct {
	client  *http.Client
	apiKey  string
	timeout time.Duration
	// tokenIDs asks OpenAI-compatible servers for token ids; a server that
	// refuses the fields (4xx) is asked again without them, and not again.
	tokenIDs   bool
	noTokenIDs map[string]bool
}

func newResender(apiKey string, timeout time.Duration, tokenIDs bool) *resender {
	if timeout <= 0 {
		timeout = 10 * time.Minute
	}
	return &resender{client: &http.Client{}, apiKey: apiKey, timeout: timeout, tokenIDs: tokenIDs, noTokenIDs: map[string]bool{}}
}

// reproAttempt is one resend's result.
type reproAttempt struct {
	N          int            `json:"n"`
	URL        string         `json:"url"`
	Salt       string         `json:"salt,omitempty"`
	Status     int            `json:"status"`
	Error      string         `json:"error,omitempty"`
	Verdict    string         `json:"verdict"`
	Signature  reproSignature `json:"signature"`
	Detail     string         `json:"verdict_detail,omitempty"`
	Usage      reproUsage     `json:"usage"`
	TTFTMillis int64          `json:"ttft_ms"`
	TotalMs    int64          `json:"total_ms"`
	TokenIDs   bool           `json:"token_ids_requested"`
	// FirstDeltas holds the raw bytes of the first content deltas.
	FirstDeltas []sseDelta `json:"first_deltas,omitempty"`
	SentAt      time.Time  `json:"sent_at"`

	raw                          []byte
	response, content, reasoning string
}

// send posts body to target once (twice when the server refuses the token-id
// fields) and parses the response as the benchmark does.
func (r *resender) send(ctx context.Context, target, apiType string, headers map[string]string, body []byte, stream bool) reproAttempt {
	a := reproAttempt{URL: target, SentAt: time.Now()}
	sendBody := body
	if r.tokenIDs && apiType != "anthropic" && !r.noTokenIDs[target] {
		sendBody, a.TokenIDs = withTokenIDs(body)
	}
	for {
		resp, err := r.post(ctx, target, apiType, headers, sendBody, stream)
		if err != nil {
			a.Error = err.Error()
			return a
		}
		if a.TokenIDs && (resp.StatusCode == http.StatusBadRequest || resp.StatusCode == http.StatusUnprocessableEntity) {
			io.Copy(io.Discard, io.LimitReader(resp.Body, 1<<16))
			resp.Body.Close()
			r.noTokenIDs[target] = true
			sendBody, a.TokenIDs = body, false
			continue
		}
		defer resp.Body.Close()
		a.Status = resp.StatusCode
		if resp.StatusCode/100 != 2 {
			b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
			a.raw = b
			a.Error = fmt.Sprintf("status %d: %s", resp.StatusCode, strings.TrimSpace(string(b)))
			return a
		}
		var capture bytes.Buffer
		tee := io.TeeReader(resp.Body, &capture)
		var m RequestMetrics
		start := time.Now()
		switch {
		case apiType == "anthropic" && stream:
			consumeSSE(tee, start, &m)
		case apiType == "anthropic":
			consumePlain(tee, start, &m)
		case stream:
			consumeOpenAISSE(tee, start, &m)
		default:
			consumeOpenAIPlain(tee, start, &m)
		}
		_, _ = io.Copy(io.Discard, tee)
		a.raw = capture.Bytes()
		a.response, a.content, a.reasoning = m.Response, m.ContentOnly, m.ReasoningOnly
		if m.Error != nil {
			a.Error = m.Error.Error()
		}
		a.Usage = reproUsageOf(&m)
		a.TTFTMillis = m.TimeToFirstToken.Milliseconds()
		a.TotalMs = time.Since(a.SentAt).Milliseconds()
		a.FirstDeltas = firstContentDeltas(a.raw, reproFirstDeltas)
		return a
	}
}

func (r *resender) post(ctx context.Context, target, apiType string, headers map[string]string, body []byte, stream bool) (*http.Response, error) {
	ctx, cancel := context.WithTimeout(ctx, r.timeout)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, target, bytes.NewReader(body))
	if err != nil {
		cancel()
		return nil, err
	}
	resendIfConnectionWasClosed(req)
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	req.Header.Set("Content-Type", "application/json")
	if stream {
		req.Header.Set("Accept", "text/event-stream")
	}
	if apiType == "anthropic" {
		req.Header.Set("X-Api-Key", r.apiKey)
		if req.Header.Get("Anthropic-Version") == "" {
			req.Header.Set("Anthropic-Version", "2023-06-01")
		}
	} else {
		req.Header.Set("Authorization", "Bearer "+r.apiKey)
	}
	resp, err := r.client.Do(req)
	if err != nil {
		cancel()
		return nil, err
	}
	resp.Body = cancelOnClose{resp.Body, cancel}
	return resp, nil
}

type cancelOnClose struct {
	io.ReadCloser
	cancel context.CancelFunc
}

func (c cancelOnClose) Close() error { err := c.ReadCloser.Close(); c.cancel(); return err }

// judge classifies an attempt with the benchmark's classifier, against the
// original's reference markers, and compares it with the original verdict.
func (a *reproAttempt) judge(orig reproSignature, ref reproRef) {
	if a.Error != "" && a.response == "" {
		a.Verdict = reproError
		return
	}
	a.Signature, a.Detail = classifyReproResponse(a.response, a.content, a.reasoning, a.Usage.OutputTokens, ref)
	a.Verdict = compareRepro(orig, a.Signature)
}

// save writes an attempt's raw and merged response beside the entry.
func (a *reproAttempt) save(dir, prefix string) {
	_ = os.MkdirAll(dir, 0o755)
	_ = os.WriteFile(filepath.Join(dir, prefix+".response.raw"), a.raw, 0o644)
	_ = os.WriteFile(filepath.Join(dir, prefix+".response.merged.txt"), mergedResponse(a.response, a.raw), 0o644)
	if b, err := json.MarshalIndent(a, "", "  "); err == nil {
		_ = os.WriteFile(filepath.Join(dir, prefix+".json"), append(b, '\n'), 0o644)
	}
}

// reproTarget is where a kept request goes again: the backend that served
// it, when the router said and the backend speaks the same API (its path
// ends like the one sent; a router that translated the request reports a
// backend this body is not for), else the URL it was sent to.
func reproTarget(m reproMeta) string {
	if m.Backend != "" {
		if bu, err := url.Parse(m.Backend); err == nil && bu.Host != "" {
			if path.Base(bu.Path) == path.Base(m.Path) {
				return m.Backend
			}
		}
	}
	return m.URL
}

// reproEntryResult is one entry's auto-repro.
type reproEntryResult struct {
	Dir          string         `json:"dir"`
	Reason       string         `json:"reason"`
	Recovered    bool           `json:"recovered_in_run"`
	Target       string         `json:"target"`
	Original     reproSignature `json:"original"`
	OrigCached   int            `json:"original_cached_tokens"`
	Attempts     []reproAttempt `json:"attempts"`
	Reproduces   int            `json:"reproduces"`
	Clean        int            `json:"clean"`
	Differs      int            `json:"differs"`
	Errors       int            `json:"errors"`
	Reproducible bool           `json:"reproducible"`
}

// reproSummary is repro/summary.json and the report's block.
type reproSummary struct {
	Model         string             `json:"model"`
	Dir           string             `json:"dir"`
	Repeat        int                `json:"repeat"`
	Captured      int                `json:"captured"`
	Reproducible  int                `json:"reproducible"`
	CleanAll      int                `json:"clean_on_all"`
	Contamination int                `json:"cross_contamination"`
	RecoveredRun  int                `json:"recovered_in_run"`
	Dropped       int                `json:"dropped_over_cap"`
	Elapsed       string             `json:"elapsed"`
	Entries       []reproEntryResult `json:"entries"`
}

// runAutoRepro resends every kept entry repeat times, sequentially, and
// writes repro/summary.json. It runs after the load has ended, under its own
// context: none of it counts against --timeout.
func runAutoRepro(ctx context.Context, c *reproCapture, entries []*reproEntry, repeat int, reqTimeout time.Duration, tokenIDs bool) *reproSummary {
	if len(entries) == 0 {
		return nil
	}
	start := time.Now()
	s := &reproSummary{Model: c.model, Dir: filepath.Dir(entries[0].Dir), Repeat: repeat,
		Captured: len(entries), Contamination: c.contamination, Dropped: c.dropped}
	fmt.Fprintf(os.Stderr, "[repro] resending %d kept request(s) x%d, one at a time (outside --timeout)\n", len(entries), repeat)
	for _, e := range entries {
		res := reproEntryResult{Dir: e.Dir, Reason: e.Meta.Reason, Recovered: e.recovered, Target: reproTarget(e.Meta),
			Original: e.Meta.Signature, OrigCached: e.Meta.Usage.CachedTokens}
		body, err := os.ReadFile(filepath.Join(e.Dir, "request.json"))
		if err != nil {
			res.Errors = repeat
			s.Entries = append(s.Entries, res)
			continue
		}
		rs := newResender(e.apiKey, reqTimeout, tokenIDs)
		for k := 1; k <= repeat && ctx.Err() == nil; k++ {
			a := rs.send(ctx, res.Target, e.Meta.APIType, e.Meta.Headers, body, e.Meta.Stream)
			a.N = k
			ref := e.Meta.Ref
			ref.PromptReplacement = ref.PromptReplacement || promptHasReplacement(body)
			a.judge(e.Meta.Signature, ref)
			a.save(e.Dir, fmt.Sprintf("repro-%d", k))
			switch a.Verdict {
			case reproReproduces:
				res.Reproduces++
			case reproClean:
				res.Clean++
			case reproDiffers:
				res.Differs++
			default:
				res.Errors++
			}
			fmt.Fprintf(os.Stderr, "[repro] %s #%d -> %s (%s, cached %d/%d)\n",
				filepath.Base(e.Dir), k, a.Verdict, a.Signature.Kind, a.Usage.CachedTokens, a.Usage.PromptTokens)
			res.Attempts = append(res.Attempts, a)
		}
		res.Reproducible = res.Reproduces > 0
		if res.Recovered {
			s.RecoveredRun++
		}
		if res.Reproducible {
			s.Reproducible++
		}
		if res.Clean == repeat {
			s.CleanAll++
		}
		if b, err := json.MarshalIndent(res, "", "  "); err == nil {
			_ = os.WriteFile(filepath.Join(e.Dir, "repro.json"), append(b, '\n'), 0o644)
		}
		s.Entries = append(s.Entries, res)
	}
	s.Elapsed = time.Since(start).Round(time.Second).String()
	if b, err := json.MarshalIndent(s, "", "  "); err == nil {
		_ = os.WriteFile(filepath.Join(s.Dir, "summary.json"), append(b, '\n'), 0o644)
	}
	return s
}

// printReproSummary is the report's block.
func printReproSummary(s *reproSummary) {
	if s == nil {
		return
	}
	fmt.Printf(" Dead-series repro  : %d captured, %d reproducible (same signature >=1/%d), %d clean on all %d, cross-contamination %d\n",
		s.Captured, s.Reproducible, s.Repeat, s.CleanAll, s.Repeat, s.Contamination)
	fmt.Printf("                      %d of the %d recovered later in the run\n", s.RecoveredRun, s.Captured)
	if s.Dropped > 0 {
		fmt.Printf("                      %d more not kept (over --repro-max)\n", s.Dropped)
	}
	w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	for _, e := range s.Entries {
		rec := "died"
		if e.Recovered {
			rec = "recovered"
		}
		fmt.Fprintf(w, "   %s\t%s\t%s\t%s\tsame=%d clean=%d differs=%d err=%d\t%s\n", filepath.Base(e.Dir), e.Reason,
			e.Original.Kind, rec, e.Reproduces, e.Clean, e.Differs, e.Errors, cachedList(e.Attempts))
	}
	w.Flush()
	fmt.Printf("   %-17s: %s\n", "summary", filepath.Join(s.Dir, "summary.json"))
}

func cachedList(as []reproAttempt) string {
	parts := make([]string, len(as))
	for i, a := range as {
		parts[i] = fmt.Sprintf("%d/%d", a.Usage.CachedTokens, a.Usage.PromptTokens)
	}
	return "cached " + strings.Join(parts, " ")
}
