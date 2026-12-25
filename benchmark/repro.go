package benchmark

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/weka/kvlab/llm"
)

// Dead-series capture: the requests behind a fault, kept whole so they can be
// sent again.
//
// A verify verdict says a response was corrupt; it cannot say whether the
// corruption lives in the KV the server read (it then comes back when the
// same prompt is sent again to the same warm cache, and goes away on a fresh
// one) or in the model (it comes back on any cache, an HBM-only server
// included). Telling them apart takes the exact bytes of the request, the
// backend that served it, and the bad response it produced, which is what
// this keeps for:
//
//   - every CROSS_CONTAMINATION hit: another session's id in a
//     response has no innocent cause, so every one is kept;
//   - every DEAD instance, by the two shapes replay_verify_instance.go
//     already tracks: back-to-back garbage (both responses of the run are
//     kept) and a miss never recovered from to the end of the session (the
//     tail's first and last responses).
//
// It is on exactly when the garbage capture (or a wider one) is, and writes
// under that capture's directory, in repro/. A candidate (a garbage or
// missed response that may yet turn out to be a dead instance's) is spooled
// to a private temporary directory as it happens, so memory does not grow
// with the number of instances in trouble, and is deleted again the moment
// the instance recovers. After the run the repro/ entries are resent by
// runAutoRepro (repro_resend.go) and by hand with `kvlab debug resend`.
type reproCapture struct {
	dumper   *requestDumper
	model    string
	max      int // promoted entries the run keeps at most
	mode     string
	mu       sync.Mutex
	closed   bool
	spoolDir string
	spoolErr error
	seq      int

	byDispatch map[string]*reproInstance
	captured   []*reproEntry
	// contamination counts kept entries whose reason is cross_contamination;
	// dropped the entries the cap turned away.
	contamination int
	dropped       int
	warned        bool
}

// reproMaxPerInstance bounds what one instance contributes: a dead instance
// stays dead for the rest of its session, and its first few responses say
// what the next twenty would.
const reproMaxPerInstance = 3

// defaultReproMax is the run's cap. Each entry is resent K times after the
// run on prompts of up to a few hundred thousand tokens, one at a time, so
// this bounds the auto-repro's wall time as much as the disk.
const defaultReproMax = 50

// What the capture keeps beyond contamination (--repro-capture).
const (
	// reproCaptureGarbage keeps every garbage-flagged response as it
	// happens, whether or not its instance later recovers, plus the dead
	// instances' misses. A single corrupt response followed by clean turns
	// (a lone U+FFFD at the first token, say) is exactly the fault a resend
	// on the same warm cache can place, and the dead-only rule never keeps
	// it.
	reproCaptureGarbage = "garbage"
	// reproCaptureDead keeps only dead instances' responses.
	reproCaptureDead = "dead"
)

func newReproCapture(d *requestDumper, model string, max int, mode string) *reproCapture {
	if d == nil {
		return nil
	}
	if max <= 0 {
		max = defaultReproMax
	}
	if mode == "" {
		mode = reproCaptureGarbage
	}
	return &reproCapture{dumper: d, model: model, max: max, mode: mode, byDispatch: map[string]*reproInstance{}}
}

// reproInstance is one dispatch's (series|session:instance) running state,
// mirroring instanceVerifyHistory's rules.
type reproInstance struct {
	prevGarbage      bool
	prevGarbageEntry *reproPending
	kept             int

	misses, missTail    int
	tailFirst, tailLast *reproPending

	// open are this instance's kept entries no clean response has followed
	// yet; the next one marks them recovered.
	open []*reproEntry
}

// reproPending is one spooled exchange.
type reproPending struct {
	dir         string
	meta        reproMeta
	garbageRole bool
	missRole    bool
	promoted    bool
	inst        *reproInstance
	apiKey      string
}

// reproEntry is one kept exchange, in repro/<name>.
type reproEntry struct {
	Dir  string
	Meta reproMeta
	// recovered: a clean classified response of the same instance followed
	// this one; laterTurns counts the classified responses that followed.
	recovered  bool
	laterTurns int
	// apiKey is the poster's credential, held for the auto-repro and never
	// written.
	apiKey string
}

// reproExchange is what poster.do hands over for a response that may matter:
// the bytes and the derived meta. Nothing is written until observe decides.
type reproExchange struct {
	meta     reproMeta
	request  []byte
	response []byte
	merged   []byte
	apiKey   string
}

// reproMeta is meta.json: everything needed to send the request again and to
// judge what comes back.
type reproMeta struct {
	Model      string `json:"model"`
	APIType    string `json:"api_type"`
	Series     int    `json:"series"`
	Session    string `json:"session"`
	Instance   string `json:"instance"`
	Turn       int    `json:"turn"`
	XRequestID string `json:"x_request_id"`
	// Reason is why the entry was kept: cross_contamination, garbage (a
	// garbage-flagged response, --repro-capture=garbage), garbage_run or
	// never_recovered.
	Reason string `json:"reason"`
	// Recovered, filled in when the run ends: whether a clean classified
	// response of the same instance came after this one. false with
	// LaterTurns 0 means the instance had no later response at all.
	Recovered  *bool `json:"recovered,omitempty"`
	LaterTurns int   `json:"later_classified_turns"`

	Method  string            `json:"method"`
	URL     string            `json:"url"`
	Path    string            `json:"path"`
	Headers map[string]string `json:"headers"`
	Stream  bool              `json:"stream"`
	// Backend is the upstream URL the router reported (X-Kvlab-Backend), empty
	// when the request went straight to a server or through a router that
	// does not say.
	Backend string `json:"backend_url,omitempty"`

	SentAt      time.Time `json:"sent_at"`
	CompletedAt time.Time `json:"completed_at"`
	TTFTMillis  int64     `json:"ttft_ms"`
	Status      int       `json:"status"`

	Signature     reproSignature `json:"signature"`
	VerdictDetail string         `json:"verdict_detail,omitempty"`
	Ref           reproRef       `json:"ref"`
	Usage         reproUsage     `json:"usage"`
	FirstDeltas   []sseDelta     `json:"first_deltas,omitempty"`
}

// reproUsage is the server's account of the prompt: whether a resend really
// hit the cache is read from CachedTokens.
type reproUsage struct {
	PromptTokens int                      `json:"prompt_tokens"`
	CachedTokens int                      `json:"cached_tokens"`
	OutputTokens int                      `json:"output_tokens"`
	KV           *llm.KVDetails           `json:"kv,omitempty"`
	Cached       *llm.CachedTokensDetails `json:"cached_details,omitempty"`
}

func reproUsageOf(m *RequestMetrics) reproUsage {
	return reproUsage{
		PromptTokens: m.UsageData.InputTokens.Count + m.UsageData.CachedTokens.Count,
		CachedTokens: m.UsageData.CachedTokens.Count,
		OutputTokens: m.UsageData.OutputTokens.Count,
		KV:           m.KV,
		Cached:       m.CachedDetails,
	}
}

// reproRef is what a response is judged against: the ids that were
// due, the ones its prompt carried, and the other sessions' ids the bad
// response leaked.
type reproRef struct {
	Expected []string `json:"expected_uuids,omitempty"`
	Own      []string `json:"own_uuids,omitempty"`
	Leaked   []string `json:"leaked_uuids,omitempty"`
	// Answer is the whole correct answer. An id is due at one place, so a
	// response is scored against the answer and not for holding each expected
	// id. Empty in captures made by a build that asked for ids by turn.
	Answer string `json:"expected_answer,omitempty"`
	// MaxTokens is the output budget; a response that used it up was cut off
	// and owes the answer only as far as it had room for.
	MaxTokens int `json:"max_tokens,omitempty"`
	// PromptReplacement: the prompt carries U+FFFD, so a U+FFFD in the
	// response may be an echo of it and is not scored as garbage.
	PromptReplacement bool `json:"prompt_has_replacement,omitempty"`
}

// reproSignature is one response's verdict, by the benchmark's own
// classifiers: classifyGarbage and garbageVerdictOf for corruption, the score
// of the answer, and the leaked ids.
type reproSignature struct {
	// Kind is the most specific fault: cross_contamination, garbage,
	// presence_miss, or clean.
	Kind           string `json:"kind"`
	GarbageVerdict string `json:"garbage_verdict,omitempty"`
	FirstBadRune   int    `json:"first_bad_rune"` // -1 when none
	Replacement    int    `json:"replacement_runes,omitempty"`
	Nul            int    `json:"nul_bytes,omitempty"`
	// EchoedReplacement: U+FFFD runes left unscored because the prompt has
	// U+FFFD (verdict echoed_replacement when nothing else is wrong).
	EchoedReplacement int      `json:"echoed_replacement_runes,omitempty"`
	Control           int      `json:"control_runes,omitempty"`
	Missing           []string `json:"missing_uuids,omitempty"`
	Leaked            []string `json:"leaked_uuids,omitempty"`
}

const (
	reproKindContamination = "cross_contamination"
	reproKindGarbage       = "garbage"
	reproKindMiss          = "presence_miss"
	reproKindClean         = "clean"
	// reproKindEchoed: only U+FFFD the prompt also carries; not a fault, but
	// a resend that hits it is told apart from a plainly clean one.
	reproKindEchoed = "echoed_replacement"

	reproReproduces = "reproduces"
	reproClean      = "clean"
	reproDiffers    = "differs"
	reproError      = "error"
)

// leakedMarker strips a "(series=N...)" owner label.
func leakedMarker(s string) string {
	if i := strings.IndexByte(s, '('); i > 0 {
		return s[:i]
	}
	return s
}

// classifyReproResponse judges a response the way do() judges a run's:
// the answer against the correct one, corruption by classifyGarbage. A resend
// has no table of owners, so contamination is whether the same foreign ids
// (ref.Leaked) come back.
func classifyReproResponse(resp, content, reasoning string, outputTokens int, ref reproRef) (reproSignature, string) {
	sig := reproSignature{Kind: reproKindClean, FirstBadRune: -1}
	has := func(u string) bool {
		return strings.Contains(resp, u) || strings.Contains(content, u) || strings.Contains(reasoning, u)
	}
	for _, l := range ref.Leaked {
		if u := leakedMarker(l); u != "" && has(u) {
			sig.Leaked = append(sig.Leaked, u)
		}
	}
	if ref.Answer != "" {
		s := scoreGraphAnswer(ref.Answer, answerChannel(&RequestMetrics{ContentOnly: content, ReasoningOnly: reasoning}), outputTokens >= ref.MaxTokens)
		for i, u := range s.Expected {
			if !s.Found[i] {
				sig.Missing = append(sig.Missing, u)
			}
		}
	} else {
		for _, u := range ref.Expected {
			if !has(u) {
				sig.Missing = append(sig.Missing, u)
			}
		}
	}
	detail := ""
	g := classifyGarbageFor(resp, ref.PromptReplacement)
	sig.EchoedReplacement = g.EchoedReplacement
	if g.bad() {
		own := make(map[string]bool, len(ref.Own))
		for _, u := range ref.Own {
			own[u] = true
		}
		sig.GarbageVerdict, detail = garbageVerdictOf(resp, g, own)
		sig.FirstBadRune, sig.Replacement, sig.Nul, sig.Control = g.FirstOffset, g.Replacement, g.Nul, g.Control
	}
	switch {
	case len(sig.Leaked) > 0:
		sig.Kind = reproKindContamination
	case g.bad():
		sig.Kind = reproKindGarbage
	case len(sig.Missing) > 0:
		sig.Kind = reproKindMiss
	case sig.EchoedReplacement > 0:
		sig.Kind = reproKindEchoed
	}
	return sig, detail
}

// compareRepro is a resend's verdict against the original: the same fault
// again (for garbage: the same verdict class; for a miss: the same ids
// missing), none at all, or a different one.
func compareRepro(orig, got reproSignature) string {
	if got.Kind == reproKindClean || got.Kind == reproKindEchoed {
		return reproClean
	}
	if orig.Kind != got.Kind {
		return reproDiffers
	}
	switch got.Kind {
	case reproKindGarbage:
		if orig.GarbageVerdict == got.GarbageVerdict {
			return reproReproduces
		}
		return reproDiffers
	case reproKindMiss:
		if slices.Equal(orig.Missing, got.Missing) {
			return reproReproduces
		}
		return reproDiffers
	}
	return reproReproduces
}

// garbageVerdictOf names where corruption sits, for the [verify] GARBAGE line
// and the request data: the code is GarbageVerdict, the text the line's
// verdict. See the comments at its call in do().
func garbageVerdictOf(resp string, g garbageReport, own map[string]bool) (code, text string) {
	code, text = "mid_response", "MID-RESPONSE (ordinary text resumes after the corruption)"
	switch {
	case g.EOSByte >= 0 && g.EOSByte <= g.FirstByte:
		code = "post_eos"
		text = fmt.Sprintf("post-EOS (%d stop attempt(s), first %q at byte %d; ignore_eos continuation)", g.EOSCount, g.EOSMarker, g.EOSByte)
	case g.tailBabble():
		code = "tail_babble"
		text = "tail garbage (corruption runs to the end of the response — nothing clean resumed before the budget ran out)"
	default:
		// "Clean text after" only means DECODABLE text after. A model whose
		// context is full of markers babbles in guid shapes, which are valid
		// UTF-8 — observed live as a 4102-rune tail of recombined uuid
		// fragments earning the MID-RESPONSE verdict. Novel guid-density in
		// the tail reclassifies it.
		if tg, tn, dense := tailGuidBabble(resp[g.LastByte:], own); dense {
			code = "guid_babble"
			text = fmt.Sprintf("guid-babble tail (%d guid-shaped strings, %d novel recombinations — invention, not content)", tg, tn)
		}
	}
	return code, text
}

// reproHeaders keeps the request headers that are not credentials.
func reproHeaders(h map[string][]string) map[string]string {
	out := map[string]string{}
	for k, v := range h {
		switch strings.ToLower(k) {
		case "authorization", "x-api-key", "cookie", "proxy-authorization":
			continue
		}
		if len(v) > 0 {
			out[k] = v[0]
		}
	}
	return out
}

// observe folds one completed request into the capture, in the series' own
// order (called from recordReplayRequest, beside instanceVerifyHistory's
// observe, with the same flags). m.repro carries the exchange when do()
// thought it might matter; requests without one still advance the state, a
// clean response being what releases a candidate.
func (c *reproCapture) observe(m *RequestMetrics, asked, missed bool) {
	if c == nil {
		return
	}
	ex := m.repro
	if !m.GarbageChecked && !asked && len(m.LeakedUUIDs) == 0 {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return
	}
	key := strconv.Itoa(m.SeriesNum) + "|" + m.SeriesGUID
	s := c.byDispatch[key]
	if s == nil {
		s = &reproInstance{}
		c.byDispatch[key] = s
	}
	var pend *reproPending
	spool := func() *reproPending {
		if pend == nil && ex != nil {
			pend = c.spool(ex, s)
		}
		return pend
	}

	if m.GarbageChecked {
		for _, e := range s.open {
			e.laterTurns++
			e.recovered = e.recovered || !m.ResponseGarbage
		}
		if !m.ResponseGarbage {
			s.open = nil
		}
	}
	if len(m.LeakedUUIDs) > 0 {
		c.promote(spool(), "cross_contamination", true)
	}
	if m.GarbageChecked {
		if m.ResponseGarbage {
			if s.prevGarbage {
				c.promote(s.prevGarbageEntry, "garbage_run", false)
				s.prevGarbageEntry = nil
				c.promote(spool(), "garbage_run", false)
			} else if c.mode == reproCaptureGarbage {
				c.promote(spool(), "garbage", false)
			} else if p := spool(); p != nil {
				p.garbageRole = true
				s.prevGarbageEntry = p
			}
			s.prevGarbage = true
		} else {
			if p := s.prevGarbageEntry; p != nil {
				p.garbageRole = false
				c.release(p)
			}
			s.prevGarbage, s.prevGarbageEntry = false, nil
		}
	}
	if asked {
		if missed {
			s.misses++
			s.missTail++
			if p := spool(); p != nil {
				p.missRole = true
				if s.missTail == 1 {
					s.tailFirst = p
				} else {
					if old := s.tailLast; old != nil {
						old.missRole = false
						c.release(old)
					}
					s.tailLast = p
				}
			}
		} else {
			for _, p := range []*reproPending{s.tailFirst, s.tailLast} {
				if p != nil {
					p.missRole = false
					c.release(p)
				}
			}
			s.missTail, s.tailFirst, s.tailLast = 0, nil, nil
		}
	}
	if pend != nil {
		c.release(pend)
	}
}

// spool writes the exchange's bytes to the private spool directory. nil when
// it cannot (reported once): a capture never fails the request it observes.
func (c *reproCapture) spool(ex *reproExchange, inst *reproInstance) *reproPending {
	if c.spoolDir == "" && c.spoolErr == nil {
		c.spoolDir, c.spoolErr = os.MkdirTemp("", "kvlab-repro-spool-")
		if c.spoolErr != nil {
			fmt.Fprintf(os.Stderr, "[repro] cannot create a spool directory: %v (dead-series capture disabled)\n", c.spoolErr)
		}
	}
	if c.spoolErr != nil {
		return nil
	}
	c.seq++
	dir := filepath.Join(c.spoolDir, strconv.Itoa(c.seq))
	if err := writeReproFiles(dir, ex.request, ex.response, ex.merged); err != nil {
		c.warnOnce("cannot spool a candidate: %v", err)
		_ = os.RemoveAll(dir)
		return nil
	}
	meta := ex.meta
	return &reproPending{dir: dir, meta: meta, inst: inst, apiKey: ex.apiKey}
}

func writeReproFiles(dir string, request, response, merged []byte) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	for name, b := range map[string][]byte{
		"request.json": request, "response.raw": response, "response.merged.txt": merged,
	} {
		if err := os.WriteFile(filepath.Join(dir, name), b, 0o644); err != nil {
			return err
		}
	}
	return nil
}

// promote moves a spooled exchange into repro/ as a kept entry. Contamination
// is exempt from the per-instance cap (every hit is kept), not from the
// run's.
func (c *reproCapture) promote(p *reproPending, reason string, contamination bool) {
	if p == nil || p.promoted {
		return
	}
	if len(c.captured) >= c.max || (!contamination && p.inst.kept >= reproMaxPerInstance) {
		if len(c.captured) >= c.max {
			c.dropped++
			c.warnOnce("reached --repro-max=%d kept requests; later dead-series requests are not kept", c.max)
		}
		return
	}
	root := c.dumper.ensureDir()
	if root == "" {
		return
	}
	root = filepath.Join(root, "repro")
	if err := os.MkdirAll(root, 0o755); err != nil {
		c.warnOnce("cannot create %s: %v", root, err)
		return
	}
	base := fmt.Sprintf("s%03d-%s-t%03d", p.meta.Series, sanitizeName(p.meta.Instance), p.meta.Turn)
	dst := filepath.Join(root, base)
	for n := 2; ; n++ {
		if _, err := os.Stat(dst); os.IsNotExist(err) {
			break
		}
		dst = filepath.Join(root, fmt.Sprintf("%s-%d", base, n))
	}
	if err := moveDir(p.dir, dst); err != nil {
		c.warnOnce("cannot keep %s: %v", dst, err)
		return
	}
	p.promoted = true
	p.meta.Reason = reason
	if b, err := json.MarshalIndent(p.meta, "", "  "); err == nil {
		_ = os.WriteFile(filepath.Join(dst, "meta.json"), append(b, '\n'), 0o644)
	}
	p.inst.kept++
	if contamination {
		c.contamination++
	}
	e := &reproEntry{Dir: dst, Meta: p.meta, apiKey: p.apiKey}
	c.captured = append(c.captured, e)
	p.inst.open = append(p.inst.open, e)
	fmt.Fprintf(os.Stderr, "[repro] kept %s (%s, %s) in %s\n", base, reason, p.meta.Signature.Kind, dst)
}

// release deletes a spooled exchange nothing holds any more.
func (c *reproCapture) release(p *reproPending) {
	if p == nil || p.promoted || p.garbageRole || p.missRole {
		return
	}
	_ = os.RemoveAll(p.dir)
	p.dir = ""
}

func (c *reproCapture) warnOnce(format string, args ...any) {
	if c.warned {
		return
	}
	c.warned = true
	fmt.Fprintf(os.Stderr, "[repro] "+format+"\n", args...)
}

// finalize closes the capture at the end of the model's run: instances whose
// miss tail ran to the end (instanceVerifyTotals' never-recovered rule) keep
// the tail's first and last responses, the spool is removed, and the kept
// entries are returned in the order they were kept.
func (c *reproCapture) finalize() []*reproEntry {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return c.captured
	}
	c.closed = true
	keys := make([]string, 0, len(c.byDispatch))
	for k := range c.byDispatch {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		s := c.byDispatch[k]
		if s.misses > 0 && s.misses == s.missTail && s.missTail >= 2 {
			c.promote(s.tailFirst, "never_recovered", false)
			c.promote(s.tailLast, "never_recovered", false)
		}
	}
	if c.spoolDir != "" {
		_ = os.RemoveAll(c.spoolDir)
	}
	for _, e := range c.captured {
		rec := e.recovered
		e.Meta.Recovered, e.Meta.LaterTurns = &rec, e.laterTurns
		if b, err := json.MarshalIndent(e.Meta, "", "  "); err == nil {
			_ = os.WriteFile(filepath.Join(e.Dir, "meta.json"), append(b, '\n'), 0o644)
		}
	}
	return c.captured
}

// moveDir renames src to dst, copying when they are on different file
// systems (the spool is under $TMPDIR, the capture may be on a PVC).
func moveDir(src, dst string) error {
	if err := os.Rename(src, dst); err == nil {
		return nil
	}
	if err := os.MkdirAll(dst, 0o755); err != nil {
		return err
	}
	entries, err := os.ReadDir(src)
	if err != nil {
		return err
	}
	for _, e := range entries {
		if err := copyFile(filepath.Join(src, e.Name()), filepath.Join(dst, e.Name())); err != nil {
			return err
		}
	}
	return os.RemoveAll(src)
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}

// reproBackendHeader is the response header the kvlab router sets to the
// upstream URL that served a request.
const reproBackendHeader = "X-Kvlab-Backend"

// reproExchangeFor assembles the exchange do() hands to the capture.
func (p *replayPoster) reproExchangeFor(m *RequestMetrics, req RouterReplayRequest, ids []string, graphAnswer string,
	attemptURL, xRequestID, sessionID, instanceID string, seriesNum, turnIdx int,
	sentAt time.Time, resp *http.Response, body, raw []byte) *reproExchange {
	ref := reproRef{Expected: m.ExpectedUUIDs, Answer: graphAnswer, MaxTokens: m.OutputTarget, PromptReplacement: promptHasReplacement(body)}
	ref.Own = slices.Sorted(slices.Values(ids))
	for _, l := range m.LeakedUUIDs {
		ref.Leaked = append(ref.Leaked, leakedMarker(l))
	}
	sig, detail := classifyReproResponse(m.Response, m.ContentOnly, m.ReasoningOnly, m.UsageData.OutputTokens.Count, ref)
	path := attemptURL
	if u, err := url.Parse(attemptURL); err == nil {
		path = u.Path
	}
	headers := map[string]string{"Content-Type": "application/json", "X-Request-Id": xRequestID, "Accept": "application/json"}
	if req.Stream {
		headers["Accept"] = "text/event-stream"
	}
	if p.apiType == "anthropic" {
		headers["Anthropic-Version"] = "2023-06-01"
	}
	meta := reproMeta{
		Model: p.model, APIType: p.apiType,
		Series: seriesNum, Session: sessionID, Instance: instanceID, Turn: turnIdx, XRequestID: xRequestID,
		Method: http.MethodPost, URL: attemptURL, Path: path, Headers: headers, Stream: req.Stream,
		Backend: resp.Header.Get(reproBackendHeader),
		SentAt:  sentAt, CompletedAt: time.Now(), TTFTMillis: m.TimeToFirstToken.Milliseconds(), Status: resp.StatusCode,
		Signature: sig, VerdictDetail: detail, Ref: ref, Usage: reproUsageOf(m),
		FirstDeltas: firstContentDeltas(raw, reproFirstDeltas),
	}
	return &reproExchange{
		meta: meta, request: append([]byte(nil), body...), response: append([]byte(nil), raw...),
		merged: mergedResponse(m.Response, raw), apiKey: p.apiKey,
	}
}
