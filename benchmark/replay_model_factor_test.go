package benchmark

import (
	"maps"
	"strings"
	"testing"
)

func TestModelFactors(t *testing.T) {
	many := func(d float64) []float64 {
		v := make([]float64, 3*modelFactorMinInstances)
		for i := range v {
			v[i] = d + 0.01*float64(i%3)
		}
		v[0] = 40 // one prompt with an image
		return v
	}
	got := modelFactors(map[string][]float64{
		"a": many(2.5), "b": many(2.6), "dense": many(3.4), "rare": {9, 9, 9},
	})
	if want := map[string]float64{"dense": 0.77}; !maps.Equal(got, want) {
		t.Errorf("factors = %v, want %v", got, want)
	}
	if got := modelFactors(nil); len(got) != 0 {
		t.Errorf("nothing measured gave %v", got)
	}
}

func TestBytesPerToken(t *testing.T) {
	small := RouterReplayRequest{Model: "m", InputTokens: 10, Messages: []RouterReplayMessage{userText("a", 5)}}
	large := RouterReplayRequest{Model: "m", InputTokens: 40_000, Messages: []RouterReplayMessage{userText("a", 100_000)}}
	model, d, ok := capturedDensity([]RouterReplayRequest{small, large, small})
	if !ok || model != "m" || d < 2.4 || d > 2.6 {
		t.Errorf("got %q %.2f %v, want m at 2.5", model, d, ok)
	}
	large.Model = "other"
	for name, reqs := range map[string][]RouterReplayRequest{"none": nil, "small": {small}, "switched": {small, large}} {
		if _, _, ok := capturedDensity(reqs); ok {
			t.Errorf("%s: measured", name)
		}
	}
}

// A conversation keeps its size when the capture switches models: the later
// prompt still extends the earlier one.
func TestModelSwitchKeepsThePrefix(t *testing.T) {
	first, second := graphReq(userText("u0", 9000)), graphReq(userText("u0", 9000), assistantText("a0", 300), userText("u1", 900))
	first.Model, second.Model = "dense", "plain"
	sess := RouterReplaySession{Instances: []RouterReplayInstance{{Requests: []RouterReplayRequest{first, second}}}}
	sizeByFirstModel(&sess)
	p := &replayPoster{replayTokenScale: 0.6, replayModelFactors: map[string]float64{"dense": 0.75}}
	g := newGraphSession()
	var got []string
	for _, r := range sess.Instances[0].Requests {
		sz := p.sizing(r)
		if sz.ModelFactor != 0.75 {
			t.Fatalf("sized with %+v", sz)
		}
		q := g.prompt(r, "s", sz, 200)
		g.record(q.key, graphTurn{query: q.query, content: q.answerText, overrun: q.overrun})
		got = append(got, flat(q))
	}
	if !strings.HasPrefix(got[1], got[0]) {
		t.Error("the prefix changed with the model")
	}
	plain := newGraphSession().prompt(first, "s", p.sizing(RouterReplayRequest{Model: "plain"}), 200)
	if r := float64(len(got[0])) / float64(len(flat(plain))); r < 0.7 || r > 0.85 {
		t.Errorf("the dense model's prompt is %.2f of the plain one's, want about 0.75", r)
	}
}
