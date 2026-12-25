package benchmark

import (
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
