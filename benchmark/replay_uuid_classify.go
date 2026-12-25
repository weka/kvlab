package benchmark

import (
	"bytes"
	"fmt"
	"strings"
)

// strayMarker is an id from this request's own prompt that the response has
// although it was not due: which node the model went to instead. Idx is the
// node's place in the prompt, from 0.
type strayMarker struct {
	UUID  string `json:"uuid"`
	Idx   int    `json:"turn_idx"`
	Label string `json:"label"`
	// Where is "content", "reasoning", "both" or "unsplit" (the consumer did
	// not separate the channels, so only the merged text was searched).
	Where string `json:"where"`
}

// maxStrays bounds the per-request stray list: a model babbling recombined
// markers could otherwise put hundreds into one JSONL row.
const maxStrays = 8

// findStrays lists the prompt's ids that are in the response and were not due,
// in prompt order. content/reasoning are the split channels (both empty when the
// consumer does not split them).
func findStrays(resp, content, reasoning string, due, ids []string) []strayMarker {
	asked := make(map[string]bool, len(due))
	for _, u := range due {
		asked[u] = true
	}
	present := make(map[string]bool)
	for _, u := range uuidRe.FindAllString(resp, -1) {
		present[u] = true
	}
	split := content != "" || reasoning != ""
	var out []strayMarker
	for i, u := range ids {
		if len(out) == maxStrays {
			break
		}
		if asked[u] || !present[u] {
			continue
		}
		where := "unsplit"
		if split {
			inC, inR := strings.Contains(content, u), strings.Contains(reasoning, u)
			switch {
			case inC && inR:
				where = "both"
			case inC:
				where = "content"
			case inR:
				where = "reasoning"
			}
		}
		out = append(out, strayMarker{UUID: u, Idx: i, Label: fmt.Sprintf("node-%d", i+1), Where: where})
	}
	return out
}

// garbageReport breaks decode-level corruption down far enough to act on.
//
// A bare count of 338 garbage responses says only "something is wrong
// somewhere"; tuning the detector — or blaming the right layer — needs to know
// WHICH corruption, WHERE in the response, and what the bytes around it were.
// U+FFFD means the wire bytes were not valid UTF-8 (the decoder put it there);
// a NUL or stray C0 control survived decoding intact, which points further up
// the stack than the transport.
type garbageReport struct {
	Replacement int // U+FFFD runes
	// EchoedReplacement counts U+FFFD runes NOT scored as corruption because
	// the prompt itself carries U+FFFD: replay content cut mid-UTF-8 reaches
	// the server as U+FFFD, and a model reciting that text back reproduces it
	// faithfully. Kept so the class stays visible (echoed_replacement).
	EchoedReplacement int
	Nul               int // 0x00 bytes
	Control           int // other C0 controls, excluding \t \n \r
	FirstOffset       int // rune offset of the first bad rune
	LastOffset        int // rune offset of the last bad rune
	TotalRunes        int // response length, so the offsets read as positions
	FirstByte         int // byte offset of the first bad rune, for substring-position comparisons
	LastByte          int // byte offset just past the last bad rune, where the tail begins
	// EOSByte/EOSMarker locate the FIRST literal stop-token in the text, if
	// any is visible — see eosMarkers. -1 when none is. EOSCount is how many
	// appear in total: under ignore_eos a model can stop, be forced onward,
	// and stop again, so one response may carry several — and an excerpt
	// around the garbage can show a LATER one than the verdict names, which
	// reads as a contradiction unless the count says otherwise.
	EOSByte   int
	EOSMarker string
	EOSCount  int
	// CleanAfter is how many runes of clean text follow the LAST bad rune.
	// This is the discriminator that matters under ignore_eos: a model
	// generating past its natural stop babbles to the END of its budget, so
	// tail garbage with nothing clean after it is the harness's own doing,
	// while corruption with real prose resuming after it cannot be explained
	// that way and points at the serving stack.
	CleanAfter int
	// Excerpt is the printable neighbourhood of the first bad rune, so the
	// on-screen line shows the corruption in context instead of a number.
	Excerpt string
}

// tailBabble reports whether the garbage runs to (nearly) the end of the
// response — the shape generation-past-EOS produces. The 24-rune allowance
// covers a trailing quote or newline the decoder emitted after the last bad
// rune.
func (g garbageReport) tailBabble() bool { return g.bad() && g.CleanAfter <= 24 }

func (g garbageReport) bad() bool { return g.Replacement+g.Nul+g.Control > 0 }

// classifyGarbage scans once and reports every kind. The detector stays as
// narrow as responseIsGarbage always was — these three signals need no
// cooperation from the model and have no innocent cause — it just stops
// discarding the details.
func classifyGarbage(resp string) garbageReport { return classifyGarbageFor(resp, false) }

// classifyGarbageFor is classifyGarbage for a response to a prompt that may
// itself contain U+FFFD. With promptHasReplacement, a U+FFFD in the response
// can be the model echoing its input, so replacement runes count into
// EchoedReplacement instead of corruption; NUL and stray control runes, which
// a prompt cannot hand the model that way, still count.
func classifyGarbageFor(resp string, promptHasReplacement bool) garbageReport {
	g := garbageReport{FirstOffset: -1, LastOffset: -1, FirstByte: -1, EOSByte: -1}
	runes := []rune(resp)
	g.TotalRunes = len(runes)
	byteIdx := 0
	for i, r := range runes {
		bad := false
		switch {
		case r == '\uFFFD' && promptHasReplacement:
			g.EchoedReplacement++
		case r == '\uFFFD':
			g.Replacement++
			bad = true
		case r == 0:
			g.Nul++
			bad = true
		case r < 0x20 && r != '\n' && r != '\t' && r != '\r':
			g.Control++
			bad = true
		}
		if bad {
			g.LastOffset = i
			g.LastByte = byteIdx + len(string(r))
			if g.FirstOffset < 0 {
				g.FirstOffset = i
				g.FirstByte = byteIdx
				lo, hi := i-24, i+24
				if lo < 0 {
					lo = 0
				}
				if hi > len(runes) {
					hi = len(runes)
				}
				g.Excerpt = fmt.Sprintf("%q", string(runes[lo:hi]))
			}
		}
		byteIdx += len(string(r))
	}
	if g.LastOffset >= 0 {
		g.CleanAfter = g.TotalRunes - g.LastOffset - 1
	}
	if pos, marker := eosMarker(resp); pos >= 0 {
		g.EOSByte, g.EOSMarker = pos, marker
		for _, m := range eosMarkers {
			g.EOSCount += strings.Count(resp, m)
		}
	}
	return g
}

// eosMarkers are stop tokens that decode to a visible literal when generation
// is forced past them. Under ignore_eos the engine samples the stop token,
// declines to stop, and the decoder renders it into the text — observed
// verbatim with DeepSeek's <｜end▁of▁sentence｜> immediately preceding the
// babble. Its position is the natural end of the response, which no client-side
// heuristic could otherwise locate.
var eosMarkers = []string{
	"<｜end▁of▁sentence｜>", // DeepSeek
	"<|end▁of▁sentence|>", // DeepSeek, ASCII-pipe variant
	"<|endoftext|>",       // GPT family
	"<|eot_id|>",          // Llama 3
	"<|im_end|>",          // ChatML
	"</s>",                // Llama 2 / Mistral
}

func eosMarker(resp string) (int, string) {
	best, which := -1, ""
	for _, m := range eosMarkers {
		if i := strings.Index(resp, m); i >= 0 && (best < 0 || i < best) {
			best, which = i, m
		}
	}
	return best, which
}

// responseIsGarbage reports decode-level corruption in a response: replacement
// characters, NUL bytes, or C0 control characters other than tab/newline/CR.
//
// This is the one bad signal besides contamination that needs no cooperation
// from the model. A model can decline to answer
// and still be served intact context; it cannot emit U+FFFD on its own —
// json.Unmarshal put it there because the bytes off the wire were not valid
// UTF-8, which points at the serving stack, not at instruction-following.
//
// Deliberately narrow. Repetition loops, truncation and incoherent prose are
// all real degradations, but each has innocent causes (sampling, max_tokens,
// the corpus itself), and a "garbage" counter that fires on innocent causes
// gets ignored — this one firing at all is worth reading the capture.
func responseIsGarbage(resp string) bool {
	return classifyGarbage(resp).bad()
}

// tailGuidBabble examines the text after the last bad rune for the babble
// mode observed live: a model whose context holds dozens of [turn-N id: ...]
// markers, forced past its stop by ignore_eos, babbles in GUID SHAPES —
// recombined fragments of markers it saw, valid UTF-8 throughout. That tail
// reads as "clean text resumed" to a decodability test and earned the one
// verdict reserved for corruption that generation-past-stop cannot explain.
// Density of guid-shaped strings separates the two: prose does not contain
// runs of uuid-shaped tokens, and recall does not contain NOVEL ones — a
// recombination is a string no session ever minted, so novelty against the
// request's own markers is what proves the tail is invention rather than
// content.
func tailGuidBabble(tail string, own map[string]bool) (guids, novel int, dense bool) {
	matches := uuidRe.FindAllString(tail, -1)
	guids = len(matches)
	covered := 0
	for _, m := range matches {
		covered += len(m)
		if !own[m] {
			novel++
		}
	}
	// Three or more guid-shaped strings occupying a third of the tail is not
	// prose; requiring at least one novel one keeps a legitimate full recall
	// (every id real, none invented) out of the babble bucket.
	dense = guids >= 3 && novel >= 1 && len(tail) > 0 && float64(covered)/float64(len(tail)) >= 0.3
	return guids, novel, dense
}

// promptHasReplacement reports whether a request body carries U+FFFD: as raw
// UTF-8 (EF BF BD), or as the JSON escape encoding/json writes for invalid
// UTF-8 in a string (which is how a replay fragment cut mid-sequence goes out).
func promptHasReplacement(body []byte) bool {
	return bytes.Contains(body, []byte("\uFFFD")) ||
		bytes.Contains(body, []byte(`\ufffd`)) || bytes.Contains(body, []byte(`\uFFFD`))
}
