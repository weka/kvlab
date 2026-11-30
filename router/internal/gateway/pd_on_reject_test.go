package gateway_test

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/weka/kvlab/router/internal/metrics"
	"github.com/weka/kvlab/router/internal/mockvllm"
)

// These run --pd-on-reject: a static P/D split served decode-first, where
// only a request a D node refuses as a large prefill takes the P and D legs.

func newPDOnRejectFleet(t *testing.T, nP, nD int, surface ...mockvllm.Surface) *pdFleet {
	t.Helper()
	c := pdFleetConfig{nP: nP, nD: nD, rejectTokens: rejectAt, onReject: true}
	if len(surface) > 0 {
		c.surface = surface[0]
	}
	return newPDFleetWith(t, c)
}

func (c pdCall) bypass() bool {
	var x map[string]any
	_ = json.Unmarshal(c.body["vllm_xargs"], &x)
	return x["weka_prefill"] != nil
}

func (c pdCall) hasParams() bool {
	_, ok := c.body["kv_transfer_params"]
	return ok
}

func (f *pdFleet) all() []pdCall { return f.callsOf(func(pdCall) bool { return true }) }

type onRejectCounters struct{ rejections, handoffs, legsOK float64 }

func readOnRejectCounters() onRejectCounters {
	return onRejectCounters{
		rejections: testutil.ToFloat64(metrics.PrefillRejections.WithLabelValues("default")),
		handoffs:   testutil.ToFloat64(metrics.PDRejectHandoffs.WithLabelValues("default")),
		legsOK:     testutil.ToFloat64(metrics.PDPrefillLegs.WithLabelValues("default", "ok")),
	}
}

func (a onRejectCounters) sub(b onRejectCounters) onRejectCounters {
	return onRejectCounters{a.rejections - b.rejections, a.handoffs - b.handoffs, a.legsOK - b.legsOK}
}

func TestPDOnRejectServesAnUnrefusedRequestOnADecodeNodeAlone(t *testing.T) {
	f := newPDOnRejectFleet(t, 1, 2)
	before := readOnRejectCounters()
	status, body := f.post(t, "/v1/chat/completions", chatBody("hello there", false))
	if status != http.StatusOK {
		t.Fatalf("client saw %d: %s", status, body)
	}
	calls := f.all()
	if len(calls) != 1 {
		t.Fatalf("calls = %+v, want one", calls)
	}
	c := calls[0]
	if f.isP(c.node) || c.isPrefillLeg() || c.hasParams() || c.bypass() {
		t.Errorf("call = node %d prefillLeg=%v params=%v bypass=%v, want a plain request on a D node",
			c.node, c.isPrefillLeg(), c.hasParams(), c.bypass())
	}
	if d := readOnRejectCounters().sub(before); d != (onRejectCounters{}) {
		t.Errorf("counters moved: %+v", d)
	}
}

// A refused request runs the P leg and then the D leg with the P node's
// kv_transfer_params, both with the bypass; the caller sees one 200.
func TestPDOnRejectRefusedRequestRunsThePDLegsWithTheBypass(t *testing.T) {
	for _, stream := range []bool{false, true} {
		name := map[bool]string{false: "json", true: "stream"}[stream]
		t.Run(name, func(t *testing.T) {
			f := newPDOnRejectFleet(t, 1, 2)
			before := readOnRejectCounters()
			resp, err := http.Post(f.srv.URL+"/v1/chat/completions", "application/json",
				strings.NewReader(chatBody(heavyPrompt("x"), stream)))
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			raw := readAll(t, resp)
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("client saw %d: %s", resp.StatusCode, raw)
			}
			if strings.Contains(raw, "large_prefill_rejected") {
				t.Fatalf("refusal reached the client: %s", raw)
			}
			if stream {
				if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
					t.Errorf("Content-Type = %q", ct)
				}
				if !strings.Contains(raw, "data: [DONE]") {
					t.Errorf("stream not terminated: %s", raw)
				}
			}

			calls := f.all()
			if len(calls) != 3 {
				t.Fatalf("calls = %d (%+v), want refused D, P leg, D leg", len(calls), calls)
			}
			first, pleg, dleg := calls[0], calls[1], calls[2]
			if f.isP(first.node) || first.bypass() || first.hasParams() {
				t.Errorf("first call: node %d bypass=%v params=%v, want a plain request on a D node",
					first.node, first.bypass(), first.hasParams())
			}
			if !f.isP(pleg.node) || !pleg.isPrefillLeg() || !pleg.bypass() {
				t.Errorf("second call: node %d prefillLeg=%v bypass=%v, want a bypassed P leg on a P node",
					pleg.node, pleg.isPrefillLeg(), pleg.bypass())
			}
			if f.isP(dleg.node) || dleg.isPrefillLeg() || !dleg.bypass() {
				t.Errorf("third call: node %d prefillLeg=%v bypass=%v, want a bypassed decode leg on a D node",
					dleg.node, dleg.isPrefillLeg(), dleg.bypass())
			}
			var kv struct {
				RemotePrefill bool   `json:"do_remote_prefill"`
				EngineID      string `json:"remote_engine_id"`
			}
			_ = json.Unmarshal(dleg.body["kv_transfer_params"], &kv)
			if !kv.RemotePrefill || kv.EngineID == "" {
				t.Errorf("decode leg kv_transfer_params = %s", dleg.body["kv_transfer_params"])
			}
			if string(dleg.body["max_tokens"]) != "4" || stream && string(dleg.body["stream"]) != "true" {
				t.Errorf("decode leg max_tokens=%s stream=%s", dleg.body["max_tokens"], dleg.body["stream"])
			}
			for _, c := range calls {
				if c.requestID != first.requestID {
					t.Errorf("request IDs differ: %q vs %q", c.requestID, first.requestID)
				}
			}
			if d := readOnRejectCounters().sub(before); d != (onRejectCounters{1, 1, 1}) {
				t.Errorf("counter deltas = %+v, want one rejection, handoff and ok leg", d)
			}
		})
	}
}

// P nodes take only prefill legs: no request goes to one decode-first, under
// the cap or over it.
func TestPDOnRejectPrefillNodesTakeNoDecodeFirstTraffic(t *testing.T) {
	f := newPDOnRejectFleet(t, 2, 2)
	for i := range 12 {
		prompt := "short " + string(rune('a'+i))
		if i%3 == 0 {
			prompt = heavyPrompt(string(rune('a' + i)))
		}
		if status, body := f.post(t, "/v1/chat/completions", chatBody(prompt, i%2 == 0)); status != http.StatusOK {
			t.Fatalf("request %d: %d %s", i, status, body)
		}
	}
	var legs int
	for _, c := range f.all() {
		switch {
		case f.isP(c.node) && !c.isPrefillLeg():
			t.Errorf("P node %d got a decode-first request", c.node)
		case !f.isP(c.node) && c.isPrefillLeg():
			t.Errorf("D node %d got a prefill leg", c.node)
		case c.isPrefillLeg():
			legs++
		}
	}
	if legs != 4 {
		t.Errorf("prefill legs = %d, want one per heavy request (4)", legs)
	}
}

// A request that arrives with the bypass already set is never refused and
// never captured: it is served on a D node like any other.
func TestPDOnRejectClientBypassIsServedDecodeOnly(t *testing.T) {
	f := newPDOnRejectFleet(t, 1, 1)
	var doc map[string]any
	_ = json.Unmarshal([]byte(chatBody(heavyPrompt("y"), false)), &doc)
	doc["vllm_xargs"] = map[string]any{"weka_prefill": 1}
	b, _ := json.Marshal(doc)
	if status, body := f.post(t, "/v1/chat/completions", string(b)); status != http.StatusOK {
		t.Fatalf("%d %s", status, body)
	}
	calls := f.all()
	if len(calls) != 1 || f.isP(calls[0].node) || calls[0].hasParams() {
		t.Fatalf("calls = %+v, want one plain call on the D node", calls)
	}
}

// /v1/messages has no field for NIXL params: a refused one goes back to a D
// node with the bypass, which computes the prompt.
func TestPDOnRejectRefusedMessagesRequestIsResentToADecodeNode(t *testing.T) {
	f := newPDOnRejectFleet(t, 1, 2, mockvllm.SurfaceAnthropic)
	before := readOnRejectCounters()
	b, _ := json.Marshal(map[string]any{"model": "m", "max_tokens": 4,
		"messages": []map[string]any{{"role": "user", "content": heavyPrompt("z")}}})
	status, body := f.post(t, "/v1/messages", string(b))
	if status != http.StatusOK {
		t.Fatalf("%d %s", status, body)
	}
	calls := f.all()
	if len(calls) != 2 {
		t.Fatalf("calls = %+v, want the refused one and its resend", calls)
	}
	for i, c := range calls {
		if f.isP(c.node) || c.hasParams() {
			t.Errorf("call %d on node %d params=%v, want a D node without params", i, c.node, c.hasParams())
		}
	}
	if calls[0].bypass() || !calls[1].bypass() {
		t.Errorf("bypass = %v, %v; want only the resend", calls[0].bypass(), calls[1].bypass())
	}
	if d := readOnRejectCounters().sub(before); d != (onRejectCounters{rejections: 1}) {
		t.Errorf("counter deltas = %+v, want one rejection and no handoff", d)
	}
}

func readAll(t *testing.T, resp *http.Response) string {
	t.Helper()
	var sb strings.Builder
	buf := make([]byte, 32<<10)
	for {
		n, err := resp.Body.Read(buf)
		sb.Write(buf[:n])
		if err != nil {
			return sb.String()
		}
	}
}
