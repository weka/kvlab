package llm

import (
	"context"
	"fmt"
	"math/rand"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/sashabaranov/go-openai/jsonschema"
	"github.com/weka/kvlab/tools"
)

// Live prompt-caching check against the real providers. It runs only with
// KVLAB_LIVE_CACHE=1 and the provider's API key set, and costs a few cents:
// per provider, three requests over a ~5k-token prefix on a small model.
//
// The conversation is user → tool call → tool result → answer → user. Each
// request repeats the previous one as its prefix, including the model output
// the client sends back. If the client sent that output back in any form the
// server does not see as identical to what it produced, the server's cache
// would stop matching at that point: so every request must read from cache
// (nearly) the whole of the previous request's prompt.
//
// The prefix is unique per run, so no earlier run can have warmed the cache,
// and long enough for every provider's minimum cacheable length (4096 tokens
// for the smallest Claude models).

type liveProvider struct {
	name   string
	keyEnv string
	chat   func(key string) Chat
	// expectedRead is the least a request must read from cache, given the
	// previous request's usage, if its prefix matches what the server cached.
	expectedRead func(prev UsageData) int
}

// Anthropic caches up to the automatic breakpoint: the next request reads
// everything the previous one read or wrote.
func anthropicRead(prev UsageData) int { return prev.CachedTokens + prev.CacheTokens5Min }

// OpenAI caches the previous prompt in whole 128-token blocks; a lookup may
// come up one block short of the longest match (seen with requests chained on
// previous_response_id, where the client sends no history at all).
func openaiRead(prev UsageData) int { return promptTotal(prev)/128*128 - 128 }

func liveProviders() []liveProvider {
	cfg := func(model, key string) LLMConfig {
		return LLMConfig{Model: model, APIKey: key, MaxTokens: 300}
	}
	return []liveProvider{
		{name: "anthropic", keyEnv: "ANTHROPIC_API_KEY", expectedRead: anthropicRead, chat: func(key string) Chat {
			return NewAnthropicLLMClient(cfg("claude-haiku-4-5", key))
		}},
		{name: "openai-chat", keyEnv: "OPENAI_API_KEY", expectedRead: openaiRead, chat: func(key string) Chat {
			c := cfg("gpt-4.1-mini", key)
			c.ReasoningEffort = ReasoningEffortOmit
			return NewOpenAiLLMClient(c)
		}},
		{name: "openai-responses", keyEnv: "OPENAI_API_KEY", expectedRead: openaiRead, chat: func(key string) Chat {
			return NewOpenAiResponsesLLMClient(cfg("gpt-4.1-mini", key))
		}},
		// Gemini's implicit caching is best effort and has no guaranteed extent:
		// its reads are reported, not asserted.
		{name: "gemini", keyEnv: "GEMINI_API_KEY", expectedRead: func(UsageData) int { return 0 }, chat: func(key string) Chat {
			c := cfg("gemini-2.5-flash", key)
			c.ReasoningEffort = ReasoningEffortNone
			return NewGeminiLLMClient(c)
		}},
	}
}

// uniquePrefix is ~5k tokens of filler that starts with a per-run nonce.
func uniquePrefix() string {
	words := strings.Fields("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu")
	r := rand.New(rand.NewSource(time.Now().UnixNano()))
	var b strings.Builder
	fmt.Fprintf(&b, "Run %d. You are a terse assistant. Reference material follows; ignore it unless asked.\n", r.Int63())
	for i := 0; i < 4500; i++ {
		b.WriteString(words[r.Intn(len(words))])
		if i%20 == 19 {
			b.WriteString(".\n")
		} else {
			b.WriteByte(' ')
		}
	}
	return b.String()
}

// filler is n words of unique filler text.
func filler(n int) string {
	words := strings.Fields("lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt ut labore")
	r := rand.New(rand.NewSource(time.Now().UnixNano()))
	var b strings.Builder
	for i := 0; i < n; i++ {
		b.WriteString(words[r.Intn(len(words))])
		b.WriteByte(' ')
	}
	return b.String()
}

// promptTotal is the whole prompt of a request: uncached, cache-read and
// cache-written tokens.
func promptTotal(u UsageData) int { return u.PromptTokens + u.CachedTokens + u.CacheTokens5Min }

// liveGap spaces the requests so each one's cache entries exist before the
// next request looks them up.
const liveGap = 5 * time.Second

func TestLive_PromptCacheCoversReplayedOutput(t *testing.T) {
	if os.Getenv("KVLAB_LIVE_CACHE") != "1" {
		t.Skip("set KVLAB_LIVE_CACHE=1 to run against the real providers")
	}
	ts := &tools.ToolSet{Tools: map[string]*tools.Tool{
		"lookup": {Name: "lookup", Description: "Look up a value by key.", Required: []string{"key"},
			Properties: map[string]jsonschema.Definition{"key": {Type: jsonschema.String, Description: "the key"}}},
	}}
	for _, p := range liveProviders() {
		t.Run(p.name, func(t *testing.T) {
			key := os.Getenv(p.keyEnv)
			if key == "" {
				t.Skipf("%s not set", p.keyEnv)
			}
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
			defer cancel()
			chat := p.chat(key)
			chat.SetSystemBlocks([]SystemBlock{{ID: "ref", Content: uniquePrefix(), Cache: true}})

			var usages []UsageData
			resp, err := chat.Request(ctx, TextParts("Call the lookup tool with key \"alpha\". Do not answer before calling it."), ts)
			if err != nil {
				t.Fatalf("request 1: %v", err)
			}
			usages = append(usages, resp.Usage)
			if len(resp.ToolCalls) == 0 {
				t.Fatalf("model made no tool call: %q", resp.Content)
			}
			results := map[string]string{}
			for _, tc := range resp.ToolCalls {
				results[tc.CallId] = "The value for alpha is 42."
			}
			time.Sleep(liveGap)
			resp, err = chat.Respond(ctx, results, nil, ts)
			if err != nil {
				t.Fatalf("request 2: %v", err)
			}
			usages = append(usages, resp.Usage)
			// A long user turn pushes the cacheable region past every model
			// output sent back so far, so the next request's cache read must
			// cover that output.
			time.Sleep(liveGap)
			resp, err = chat.Request(ctx, TextParts("Notes, no reply needed beyond 'ok':\n"+filler(900)), ts)
			if err != nil {
				t.Fatalf("request 3: %v", err)
			}
			usages = append(usages, resp.Usage)
			time.Sleep(liveGap)
			resp, err = chat.Request(ctx, TextParts("Reply with the single word: ok"), ts)
			if err != nil {
				t.Fatalf("request 4: %v", err)
			}
			usages = append(usages, resp.Usage)

			if p.name == "openai-responses" {
				// Resume from the conversation alone, with no server-side chain:
				// the full input is rendered from the server's own output items,
				// and must match the prompt the server cached for the chain.
				conv := chat.(ConversationHolder).Conversation()
				for i := range conv.Turns {
					conv.Turns[i].ResponseID = ""
				}
				fresh := p.chat(key)
				fresh.(ConversationHolder).RestoreConversation(conv)
				time.Sleep(liveGap)
				resp, err = fresh.Request(ctx, TextParts("Reply with the single word: ok"), ts)
				if err != nil {
					t.Fatalf("request 5 (restored, unchained): %v", err)
				}
				usages = append(usages, resp.Usage)
			}

			for i, u := range usages {
				t.Logf("request %d: prompt %d = uncached %d + cache read %d + cache write %d",
					i+1, promptTotal(u), u.PromptTokens, u.CachedTokens, u.CacheTokens5Min)
			}
			for i := 1; i < len(usages); i++ {
				want := p.expectedRead(usages[i-1])
				if got := usages[i].CachedTokens; got < want {
					t.Errorf("request %d read %d cached tokens, want at least %d: the prefix sent did not match what the server cached",
						i+1, got, want)
				}
			}
		})
	}
}
