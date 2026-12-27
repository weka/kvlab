package benchmark

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
)

// A U+FFFD the prompt also carries is not corruption: the model may be
// reciting its input. Replacement runes then count as echoed; NUL and control
// runes, which the prompt cannot hand over that way, still flag the response.
func TestEchoedReplacementIsNotGarbage(t *testing.T) {
	lone := "�The answer is forty-two."
	if g := classifyGarbageFor(lone, false); !g.bad() || g.Replacement != 1 {
		t.Fatalf("without U+FFFD in the prompt: bad=%v replacement=%d, want garbage", g.bad(), g.Replacement)
	}
	g := classifyGarbageFor(lone, true)
	if g.bad() || g.Replacement != 0 || g.EchoedReplacement != 1 {
		t.Fatalf("prompt has U+FFFD: bad=%v replacement=%d echoed=%d, want echoed only", g.bad(), g.Replacement, g.EchoedReplacement)
	}
	if g := classifyGarbageFor("� ok \x00 tail", true); !g.bad() || g.Nul != 1 || g.EchoedReplacement != 1 || g.FirstOffset != 5 {
		t.Fatalf("NUL beside an echoed U+FFFD: bad=%v nul=%d echoed=%d first=%d", g.bad(), g.Nul, g.EchoedReplacement, g.FirstOffset)
	}
	if g := classifyGarbageFor("a\x07b", true); !g.bad() || g.Control != 1 {
		t.Fatalf("control rune not counted with the prompt flag on")
	}

	sig, _ := classifyReproResponse(lone, "", "", 0, reproRef{PromptReplacement: true})
	if sig.Kind != reproKindEchoed || sig.EchoedReplacement != 1 {
		t.Fatalf("repro signature %+v, want echoed_replacement", sig)
	}
	if v := compareRepro(reproSignature{Kind: reproKindGarbage, GarbageVerdict: "mid_response"}, sig); v != reproClean {
		t.Fatalf("an echoed U+FFFD judged %q against a garbage original, want clean", v)
	}
}

// The prompt check sees U+FFFD both ways it leaves kvlab: as raw UTF-8, and
// as the � escape encoding/json writes for a string cut mid-UTF-8.
func TestPromptHasReplacement(t *testing.T) {
	cut, _ := json.Marshal(map[string]string{"content": "price: 5 \xe2\x82"}) // "€" cut after two bytes
	if !strings.Contains(string(cut), "\\ufffd") {
		t.Fatalf("premise: encoding/json wrote %s", cut)
	}
	for _, c := range []struct {
		body string
		want bool
	}{
		{string(cut), true},
		{`{"content":"raw ` + "�" + `"}`, true},
		{"{\"content\":\"\\uFFFD\"}", true},
		{`{"content":"price: 5 €"}`, false},
	} {
		if got := promptHasReplacement([]byte(c.body)); got != c.want {
			t.Errorf("%s: %v, want %v", c.body, got, c.want)
		}
	}
}

// End to end through do(): a U+FFFD in the answer is garbage the first time.
// Once the prompt carries one, here in the reasoning kept with an answer, a lone
// one in a later answer is recorded as echoed.
func TestDoDoesNotFlagEchoedReplacement(t *testing.T) {
	srv := newReproServer(t, true)
	rig := newReproRig(t, srv.ts.URL, true, "")
	req := RouterReplayRequest{Stream: true, OutputTokens: 64, graph: newGraphSession(), Messages: []RouterReplayMessage{userText("u1", 400)}}
	run := func(turn int) (m RequestMetrics) {
		captureStderr(t, func() { m = rig.p.do(context.Background(), req, turn, "sess", "inst", 4, rig.st) })
		if m.Error != nil {
			t.Fatal(m.Error)
		}
		return m
	}
	if m := run(1); !m.ResponseGarbage || m.EchoedReplacement != 0 {
		t.Fatalf("clean prompt: garbage=%v echoed=%d, want garbage", m.ResponseGarbage, m.EchoedReplacement)
	}
	for k, turn := range req.graph.turns {
		turn.reasoning, turn.reasoningKey = "\uFFFD", "reasoning"
		req.graph.record(k, turn)
	}
	req.Messages = append(req.Messages, assistantText("a1", 100), userText("u2", 400))
	m := run(2)
	if !promptHasReplacement(srv.received()[1]) {
		t.Fatal("premise: the prompt did not carry U+FFFD")
	}
	if m.ResponseGarbage || m.EchoedReplacement != 1 {
		t.Fatalf("garbage=%v echoed=%d, want an echoed U+FFFD and no garbage", m.ResponseGarbage, m.EchoedReplacement)
	}
}
