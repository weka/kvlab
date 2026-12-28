package llm

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
)

// usage.cost is not an OpenAI field, and servers that do use the name disagree
// on its shape: OpenRouter sends a number, Perplexity sends an object
// (cost.total_cost). A non-numeric cost must decode as "not reported" instead
// of failing the response.
func TestReportedCostUnmarshal(t *testing.T) {
	cases := []struct {
		name string
		raw  string
		usd  float64
		set  bool
	}{
		{"number", `{"cost":0.95}`, 0.95, true},
		{"zero", `{"cost":0}`, 0, true},
		{"absent", `{}`, 0, false},
		{"null", `{"cost":null}`, 0, false},
		{"object", `{"cost":{"total_cost":0.5}}`, 0, false},
		{"string", `{"cost":"0.95"}`, 0, false},
		{"array", `{"cost":[]}`, 0, false},
		{"bool", `{"cost":true}`, 0, false},
		{"overflow", `{"cost":1e999}`, 0, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var u OpenAIUsage
			if err := json.Unmarshal([]byte(c.raw), &u); err != nil {
				t.Fatalf("decode failed: %v", err)
			}
			got, ok := u.Cost.Value()
			if ok != c.set || got != c.usd {
				t.Errorf("cost = (%v, %v), want (%v, %v)", got, ok, c.usd, c.set)
			}
		})
	}
}

func TestOpenAIStreamCostTolerant(t *testing.T) {
	chunk := func(cost string) string {
		usage := `"prompt_tokens":10,"completion_tokens":2,"total_tokens":12`
		if cost != "" {
			usage += `,"cost":` + cost
		}
		return strings.Join([]string{
			`data: {"id":"c","choices":[{"index":0,"delta":{"content":"hi"}}]}`, ``,
			`data: {"id":"c","choices":[],"usage":{` + usage + `}}`, ``,
			`data: [DONE]`, ``,
		}, "\n")
	}
	cases := []struct {
		name string
		cost string
		usd  float64
		set  bool
	}{
		{"number", `0.95`, 0.95, true},
		{"zero", `0`, 0, true},
		{"object", `{"total_cost":0.5}`, 0, false},
		{"null", `null`, 0, false},
		{"absent", ``, 0, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, resp, err := openaiChatProtocol{}.readResponse(context.Background(), strings.NewReader(chunk(c.cost)), streamSink{})
			if err != nil {
				t.Fatalf("readResponse: %v", err)
			}
			if resp.Usage.PromptTokens != 10 || resp.Usage.CompletionTokens != 2 {
				t.Errorf("usage = %+v, want tokens still decoded", resp.Usage)
			}
			if c.set {
				if resp.Usage.Cost == nil || *resp.Usage.Cost != c.usd {
					t.Errorf("Cost = %v, want %v", resp.Usage.Cost, c.usd)
				}
			} else if resp.Usage.Cost != nil {
				t.Errorf("Cost = %v, want nil (not reported)", *resp.Usage.Cost)
			}
		})
	}
}

func TestOpenAIResponsesStreamCostTolerant(t *testing.T) {
	event := func(cost string) string {
		usage := `"input_tokens":10,"output_tokens":2,"total_tokens":12`
		if cost != "" {
			usage += `,"cost":` + cost
		}
		return strings.Join([]string{
			`data: {"type":"response.output_text.delta","delta":"hi"}`, ``,
			`data: {"type":"response.completed","response":{"id":"r1","output":[],"usage":{` + usage + `}}}`, ``,
		}, "\n")
	}
	cases := []struct {
		name string
		cost string
		usd  float64
		set  bool
	}{
		{"number", `0.95`, 0.95, true},
		{"zero", `0`, 0, true},
		{"object", `{"total_cost":0.5}`, 0, false},
		{"null", `null`, 0, false},
		{"absent", ``, 0, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, resp, err := openaiResponsesProtocol{}.readResponse(context.Background(), strings.NewReader(event(c.cost)), streamSink{})
			if err != nil {
				t.Fatalf("readResponse: %v", err)
			}
			if resp.Content != "hi" || resp.Usage.PromptTokens != 10 || resp.Usage.CompletionTokens != 2 {
				t.Errorf("response = %+v, want content and tokens still decoded", resp)
			}
			if c.set {
				if resp.Usage.Cost == nil || *resp.Usage.Cost != c.usd {
					t.Errorf("Cost = %v, want %v", resp.Usage.Cost, c.usd)
				}
			} else if resp.Usage.Cost != nil {
				t.Errorf("Cost = %v, want nil (not reported)", *resp.Usage.Cost)
			}
		})
	}
}
