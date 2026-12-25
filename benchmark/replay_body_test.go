package benchmark

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func userText(hash string, bytes int) RouterReplayMessage {
	return RouterReplayMessage{Role: "user", Hash: hash, Bytes: bytes, BlockTypes: []string{"text"}}
}

func assistantText(hash string, bytes int) RouterReplayMessage {
	return RouterReplayMessage{Role: "assistant", Hash: hash, Bytes: bytes, BlockTypes: []string{"text"}}
}

// soloPrompt is the prompt a poster with no stamp and no scale sends for req on
// its own: what a test server has to answer.
func soloPrompt(req RouterReplayRequest) *graphPrompt {
	return newGraphSession().prompt(req, "", replaySizing{}, pickMaxTokens(req, 0, 0))
}

// wireBytes is req's body as the first request of a session.
func wireBytes(t testing.TB, req RouterReplayRequest, apiType, stamp string, sz replaySizing) []byte {
	t.Helper()
	maxTokens := pickMaxTokens(req, 0, 0)
	p := newGraphSession().prompt(req, stamp, sz, maxTokens)
	b, err := buildGraphBody(p, req, apiType, "m", stamp, maxTokens, false, "", "")
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func wireBody(t testing.TB, req RouterReplayRequest, apiType, stamp string) map[string]interface{} {
	t.Helper()
	var body map[string]interface{}
	if err := json.Unmarshal(wireBytes(t, req, apiType, stamp, replaySizing{}), &body); err != nil {
		t.Fatal(err)
	}
	return body
}

// writeReplayV3File marshals a header + sessions into a replay-v3 JSONL
// file under t.TempDir() and returns its path.
func writeReplayV3File(t *testing.T, sessions []RouterReplaySession) string {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "replay.jsonl")
	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("create temp replay file: %v", err)
	}
	defer f.Close()

	hdr := RouterReplayHeader{
		Schema: "replay-v3",
		Summary: RouterReplaySummary{
			Sessions: len(sessions),
		},
	}
	enc := json.NewEncoder(f)
	if err := enc.Encode(hdr); err != nil {
		t.Fatalf("encode header: %v", err)
	}
	for _, s := range sessions {
		if err := enc.Encode(s); err != nil {
			t.Fatalf("encode session: %v", err)
		}
	}
	return path
}
