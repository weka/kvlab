package benchmark

import (
	"strings"
	"unicode"

	"golang.org/x/text/unicode/norm"
)

// corpusASCIIMap spells out the characters whose ASCII form is not what NFKD
// plus dropping combining marks would give: typographic punctuation,
// ligatures and letters with no decomposition, spaces, and the invisible
// format characters that must vanish rather than become a space.
var corpusASCIIMap = map[rune]string{
	// Quotes and primes.
	'\u2018': "'", '\u2019': "'", '\u201A': "'", '\u201B': "'", '\u2032': "'",
	'\u2039': "'", '\u203A': "'",
	'\u201C': `"`, '\u201D': `"`, '\u201E': `"`, '\u201F': `"`, '\u2033': `"`,
	'\u00AB': `"`, '\u00BB': `"`,
	// Dashes and minus.
	'\u2010': "-", '\u2011': "-", '\u2012': "-", '\u2013': "-", '\u2014': "-",
	'\u2015': "-", '\u2212': "-",
	// Ellipsis, bullets, misc punctuation.
	'\u2026': "...", '\u2044': "/", '\u2022': "*", '\u00B7': ".", '\u00D7': "x", '\u00F7': "/",
	'\u00A9': "(c)", '\u00AE': "(r)", '\u2122': "(tm)", '\u00A7': "S", '\u00B6': "P",
	'\u00B0': " deg", '\u00A3': "GBP", '\u20AC': "EUR", '\u00A5': "JPY", '\u00A2': "c",
	// Ligatures and letters NFKD leaves alone.
	'\u00C6': "AE", '\u00E6': "ae", '\u0152': "OE", '\u0153': "oe", '\u00DF': "ss",
	'\u00D8': "O", '\u00F8': "o", '\u0110': "D", '\u0111': "d", '\u0141': "L",
	'\u0142': "l", '\u00DE': "Th", '\u00FE': "th", '\u00D0': "D", '\u00F0': "d",
	'\u0131': "i",
	// Spaces.
	'\u00A0': " ", '\u2000': " ", '\u2001': " ", '\u2002': " ", '\u2003': " ",
	'\u2004': " ", '\u2005': " ", '\u2006': " ", '\u2007': " ", '\u2008': " ",
	'\u2009': " ", '\u200A': " ", '\u202F': " ", '\u205F': " ", '\u3000': " ",
	'\r': "",
}

// NormalizeCorpusASCII rewrites corpus text into printable ASCII plus '\n'
// and '\t'. Typographic punctuation, ligatures and odd spaces map through
// corpusASCIIMap; anything else is NFKD-decomposed and its combining marks
// dropped (è -> e); what is still outside the set (other scripts, emoji,
// symbols, control and format characters such as bidi marks) is dropped.
//
// Models occasionally answer an accented letter, or wander off a recited
// word, by sampling a vocabulary token whose own bytes are U+FFFD. Prompts
// with nothing but ASCII give them the least reason to: they recite ASCII.
// The function is pure, so content stays a deterministic function of the
// corpus and the per-request seed.
func NormalizeCorpusASCII(s string) string {
	ascii := true
	for i := 0; i < len(s); i++ {
		if c := s[i]; c >= 0x7F || (c < 0x20 && c != '\n' && c != '\t') {
			ascii = false
			break
		}
	}
	if ascii {
		return s
	}
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		writeCorpusASCII(&b, r)
	}
	return b.String()
}

func writeCorpusASCII(b *strings.Builder, r rune) {
	if corpusASCIIAllowed(r) {
		b.WriteRune(r)
		return
	}
	if rep, ok := corpusASCIIMap[r]; ok {
		b.WriteString(rep)
		return
	}
	if r < 0x80 || unicode.Is(unicode.Mn, r) {
		return // control character, or a bare combining mark
	}
	for _, d := range norm.NFKD.String(string(r)) {
		switch {
		case corpusASCIIAllowed(d):
			b.WriteRune(d)
		case d != r:
			if rep, ok := corpusASCIIMap[d]; ok {
				b.WriteString(rep)
			}
		}
	}
}

// corpusASCIIAllowed is the character set NormalizeCorpusASCII emits.
func corpusASCIIAllowed(r rune) bool {
	return (r >= 0x20 && r < 0x7F) || r == '\n' || r == '\t'
}
