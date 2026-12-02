package benchmark

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

func TestNormalizeCorpusASCII(t *testing.T) {
	cases := []struct{ in, want string }{
		{"plain ASCII\n\tstays", "plain ASCII\n\tstays"},
		{"Cuvier’s “Règne Animal”", `Cuvier's "Regne Animal"`},
		{"‘quoted’ — dash – en ― bar", "'quoted' - dash - en - bar"},
		{"wait…", "wait..."},
		{"a b c d　e", "a b c d e"},
		{"Cæsar, Œdipus, œuvre, Straße", "Caesar, OEdipus, oeuvre, Strasse"},
		{"naïve café façade Ångström Lacépède", "naive cafe facade Angstrom Lacepede"},
		{"ﬁne ﬂow ½", "fine flow 1/2"},
		{"é combining", "e combining"},
		{"\u200fחו\u200e Greek ϰητος, 日本語 🎉", " Greek ,  "},
		{"£5 and 30°", "GBP5 and 30 deg"},
		{"bell\x07 cr\r\n del\x7f nul\x00", "bell cr\n del nul"},
		{"soft\u00adhyphen zero\u200bwidth bom\ufeff", "softhyphen zerowidth bom"},
		{"\ufffd", ""},
	}
	for _, c := range cases {
		if got := NormalizeCorpusASCII(c.in); got != c.want {
			t.Errorf("NormalizeCorpusASCII(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func assertCorpusASCII(t *testing.T, what, s string) {
	t.Helper()
	for i, r := range s {
		if !corpusASCIIAllowed(r) {
			t.Fatalf("%s: %U at byte %d outside the corpus set: %q", what, r, i, s[max(0, i-30):min(len(s), i+30)])
		}
	}
}

// The embedded corpus, normalized, is entirely in the allowed set and is
// idempotent under a second pass.
func TestEmbeddedCorpusNormalizesToASCII(t *testing.T) {
	doc, err := GetEmbeddedDocs(0)
	if err != nil {
		t.Fatal(err)
	}
	n := NormalizeCorpusASCII(doc)
	assertCorpusASCII(t, "embedded corpus", n)
	if NormalizeCorpusASCII(n) != n {
		t.Fatal("normalization is not idempotent")
	}
	for _, w := range []string{"Cuvier's", "Lacepede", "Caesar"} {
		if !strings.Contains(n, w) {
			t.Errorf("normalized corpus lacks %q", w)
		}
	}
}

// walkStrings calls f for every string (keys included) in decoded JSON.
func walkStrings(v any, f func(string)) {
	switch x := v.(type) {
	case string:
		f(x)
	case []any:
		for _, e := range x {
			walkStrings(e, f)
		}
	case map[string]any:
		for k, e := range x {
			f(k)
			walkStrings(e, f)
		}
	}
}

// Every request body the replay builders produce from a normalized corpus
// carries only the allowed set -- system blocks, tool descriptions, message
// text, tool inputs/results and thinking alike -- on both wire formats and
// at several content scales, even from a corpus dense in non-ASCII runes.
func TestReplayPromptsFromNormalizedCorpusAreASCII(t *testing.T) {
	embedded, err := GetEmbeddedDocs(0)
	if err != nil {
		t.Fatal(err)
	}
	for name, raw := range map[string]string{"multibyte": multiByteDocs, "embedded": embedded} {
		docs := NormalizeCorpusASCII(raw)
		sess := calibrationSession()
		for _, scale := range []float64{0, 1, 1.6895, 0.731} {
			sz := replaySizing{Scale: scale}
			for _, req := range sess.Instances[0].Requests {
				for _, api := range []string{"anthropic", "openai", "openai_sglang"} {
					var body []byte
					if api == "anthropic" {
						body, _, err = buildAnthropicMessagesBody(req, docs, "m", "run-x", 0, 0, false, sz, nil)
					} else {
						body, _, err = buildOpenAIChatCompletionsBody(req, docs, "m", "run-x", 0, 0, false, sz, nil, "", "", api == "openai_sglang")
					}
					if err != nil {
						t.Fatal(err)
					}
					var v any
					if err := json.Unmarshal(body, &v); err != nil {
						t.Fatal(err)
					}
					what := fmt.Sprintf("%s corpus, %s, scale %v, request %d", name, api, scale, req.RequestID)
					walkStrings(v, func(s string) { assertCorpusASCII(t, what, s) })
				}
			}
		}
	}
}
