package benchmark

import (
	"strings"
	"testing"
)

// A replay prompt is printable ASCII and newlines, on every wire format and at
// any content scale, so a U+FFFD in a response is never an echo of it.
func TestGeneratedReplayPromptsAreASCII(t *testing.T) {
	for _, scale := range []float64{0, 1, 1.6895, 0.731} {
		for _, req := range calibrationSession().Instances[0].Requests {
			for _, api := range []string{"anthropic", "openai", "openai_sglang"} {
				body := wireBytes(t, req, api, "run-x", replaySizing{Scale: scale})
				if i := strings.IndexFunc(string(body), func(r rune) bool { return r < ' ' || r > '~' }); i >= 0 || promptHasReplacement(body) {
					t.Fatalf("%s scale %v request %d: not ASCII at %d", api, scale, req.RequestID, i)
				}
			}
		}
	}
}
