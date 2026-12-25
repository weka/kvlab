package benchmark

import "testing"

// TestSizeBudget unit-tests the sizeBudget helper that every replay
// content-sizing site now routes through: token-based sizing when
// charsPerToken > 0 AND the block carries a captured Tokens count,
// byte-faithful sizing (the historical behavior) otherwise.
func TestSizeBudget(t *testing.T) {
	cases := []struct {
		name          string
		bytes         int
		tokens        int
		charsPerToken float64
		want          int
	}{
		{"charsPerToken off falls back to bytes", 50, 100, 0, 50},
		{"charsPerToken negative falls back to bytes", 50, 100, -1, 50},
		{"tokens unset (0) falls back to bytes even with charsPerToken set", 50, 0, 3.4, 50},
		{"token-based sizing", 50, 100, 3.4, 340},
		{"token-based sizing rounds to nearest", 1, 1, 3.4, 3}, // round(3.4) = 3
		{"token-based sizing rounds half up", 1, 5, 0.5, 3},    // round(2.5) = 3 (round-half-away-from-zero)
	}
	for _, c := range cases {
		if got := sizeBudget(c.bytes, c.tokens, c.charsPerToken); got != c.want {
			t.Errorf("%s: sizeBudget(%d, %d, %v) = %d, want %d", c.name, c.bytes, c.tokens, c.charsPerToken, got, c.want)
		}
	}
}

// --replay-chars-per-token sizes a block from its captured tokens instead of its
// captured bytes, to a whole number of node lines.
func TestCharsPerTokenSizesTheText(t *testing.T) {
	req := RouterReplayRequest{SystemBlocks: []RouterReplaySystemBlock{{Hash: "sys", Bytes: 5000, Tokens: 2000}}}
	for _, c := range []struct {
		charsPerToken float64
		want          int
	}{{0, 5000}, {3.4, 6800}} {
		p := newGraphSession().prompt(req, "", replaySizing{CharsPerToken: c.charsPerToken}, 100)
		if got := len(p.system[1].text); got > c.want || got < c.want-graphLineBytes {
			t.Errorf("chars per token %v: %d bytes, want %d", c.charsPerToken, got, c.want)
		}
	}
}
