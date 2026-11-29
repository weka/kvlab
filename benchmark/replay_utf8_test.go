package benchmark

import (
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"
)

// A corpus dense in multi-byte runes: 2-, 3- and 4-byte sequences, so any
// byte cut almost always lands inside one.
var multiByteDocs = strings.Repeat("naïve café — 价格 5 € 日本語のテキスト 🎉🚀 Ωμέγα; ", 4000)

// synthText cuts on rune boundaries and still returns exactly n bytes.
func TestSynthTextIsValidUTF8AtExactSize(t *testing.T) {
	for seed := 0; seed < 64; seed++ {
		for _, n := range []int{1, 2, 3, 5, 7, 17, 100, 333, 4096, len(multiByteDocs) + 11} {
			s := synthText(fmt.Sprintf("seed-%d", seed), n, multiByteDocs)
			if len(s) != n {
				t.Fatalf("seed %d n %d: %d bytes", seed, n, len(s))
			}
			if !utf8.ValidString(s) {
				t.Fatalf("seed %d n %d: invalid UTF-8 %q", seed, n, s[max(0, len(s)-12):])
			}
		}
	}
	if a, b := synthText("same", 777, multiByteDocs), synthText("same", 777, multiByteDocs); a != b {
		t.Fatal("same seed, different bytes")
	}
}

// No prompt the replay builders generate carries invalid UTF-8 or U+FFFD,
// on either wire format and at any content scale, over a corpus where byte
// cuts would almost always split a rune.
func TestGeneratedReplayPromptsAreValidUTF8(t *testing.T) {
	sess := calibrationSession()
	for _, scale := range []float64{0, 1, 1.6895, 0.731} {
		sz := replaySizing{Scale: scale}
		for _, req := range sess.Instances[0].Requests {
			for _, api := range []string{"anthropic", "openai", "openai_sglang"} {
				var body []byte
				var err error
				if api == "anthropic" {
					body, _, err = buildAnthropicMessagesBody(req, multiByteDocs, "m", "run-x", 0, 0, false, sz, nil)
				} else {
					body, _, err = buildOpenAIChatCompletionsBody(req, multiByteDocs, "m", "run-x", 0, 0, false, sz, nil, "", "", api == "openai_sglang")
				}
				if err != nil {
					t.Fatal(err)
				}
				if !utf8.Valid(body) || promptHasReplacement(body) {
					i := strings.Index(string(body), "\\ufffd")
					t.Fatalf("%s scale %v request %d: prompt carries U+FFFD / invalid UTF-8 near %d: %.80s",
						api, scale, req.RequestID, i, string(body[max(0, i-40):]))
				}
			}
		}
	}
}

// The synthetic-mode helpers keep the corpus valid too: stamping GUIDs into
// it, truncating it to a token budget, and the embedded corpus's own cut.
func TestCorpusCutsAreValidUTF8(t *testing.T) {
	stamped := stampDocsWithGUID(multiByteDocs[:50_000], "0b7c2c4e-aaaa-bbbb-cccc-000000000001")
	if len(stamped) != 50_000 || !utf8.ValidString(stamped) {
		t.Fatalf("stamped corpus: %d bytes, valid=%v", len(stamped), utf8.ValidString(stamped))
	}
	if !strings.Contains(stamped, "0b7c2c4e-aaaa-bbbb-cccc-000000000001") {
		t.Fatal("no stamp landed")
	}
	for tokens := 1; tokens < 400; tokens += 7 {
		if s := truncateToApproxTokens(multiByteDocs, tokens); !utf8.ValidString(s) {
			t.Fatalf("truncate to %d tokens: invalid UTF-8", tokens)
		}
	}
	for _, tok := range []int{1, 13, 1000, 4097} {
		doc, err := GetEmbeddedDocs(tok)
		if err != nil {
			t.Fatal(err)
		}
		if !utf8.ValidString(doc) {
			t.Fatalf("embedded docs at %d tokens: invalid UTF-8", tok)
		}
	}
	if s := cutRunes("ab€", 3); s != "ab " {
		t.Fatalf("cutRunes = %q, want the cut rune padded", s)
	}
}
