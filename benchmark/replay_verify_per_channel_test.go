package benchmark

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
)

// A delta that carries both content and reasoning splits an id of the answer in
// the merged Response. The answer is read from the content, where it is whole.
func TestAnswerIsReadFromTheContentChannel(t *testing.T) {
	req := RouterReplayRequest{Stream: true, OutputTokens: 100, Messages: []RouterReplayMessage{userText("turn-a", 4000)}}
	answer := soloPrompt(req).answerText
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		chunk := func(delta map[string]string) {
			b, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": delta}}})
			fmt.Fprintf(w, "data: %s\n\n", b)
		}
		chunk(map[string]string{"content": answer[:50], "reasoning": "hmm"})
		chunk(map[string]string{"content": answer[50:]})
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer ts.Close()

	p := newContamTestPoster(t, ts.URL, newGraphOwners(), true)
	m := p.do(context.Background(), req, 3, "s", "i1", 1, &autoState{stream: newCompletionStream(200)})
	if strings.Contains(m.Response, answer) || m.ContentOnly != answer {
		t.Fatalf("fixture is not interleaved: response %q", m.Response)
	}
	if !m.ExactMatch || len(m.UUIDFound) == 0 || slices.Contains(m.UUIDFound, false) || m.MissAbsent+m.MissSubstituted != 0 {
		t.Errorf("a correct answer scored exact=%v found=%v", m.ExactMatch, m.UUIDFound)
	}
}
