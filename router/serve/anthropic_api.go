package serve

import (
	"fmt"
	"log/slog"
	"net/http"

	"github.com/weka/kvlab/router/internal/anthropicapi"
	"github.com/weka/kvlab/router/internal/routing"
)

// AnthropicOptions configures the Anthropic Messages API translation mode
// (`--anthropic-api`). With it on, POST /v1/messages and
// /v1/messages/count_tokens are answered by translating to the fleet's
// /v1/chat/completions and back, so an Anthropic client — Claude Code among
// them — can use an OpenAI-only backend, tools and streaming included.
//
// A Messages request whose model matches none of the map rules is a Native
// Anthropic model: it reaches the gateway untranslated, so one router can
// serve a translated OpenAI-only backend for the models the map names and an
// Anthropic-format upstream (usually the hosted Anthropic API) for the rest.
type AnthropicOptions struct {
	// ModelMap entries are "<pattern>=<model>": comma-separated substrings of
	// the client's model name (or "*"), first match wins. An unmatched name
	// is not translated; it is forwarded untranslated to the route that
	// serves it. With no entries and no discovered sets every request is
	// translated.
	ModelMap []string
	// Discovered sets are the exact ids the named pools serve, learned on a
	// background goroutine from each pool's own /v1/models listing. A set
	// that is still empty at request time behaves as if it listed nothing:
	// the translation falls through to the map and the default.
	Discovered []*routing.ModelSet
	// ThinkingKwargs are chat_template_kwargs keys set to the request's
	// thinking on/off. Empty sends none.
	ThinkingKwargs []string
	// Thinking is "request" (default), "always" or "never": when backend
	// reasoning is returned as thinking blocks.
	Thinking string
	// MaxTokensCap clamps the client's max_tokens; 0 leaves it.
	MaxTokensCap int
	// DebugDir records every exchange in both formats; empty is off.
	DebugDir string
}

func (a *AnthropicOptions) middleware(opts Options, next http.Handler, log *slog.Logger) (http.Handler, error) {
	cfg := anthropicapi.Config{
		ThinkingKwargs: a.ThinkingKwargs,
		MaxTokensCap:   a.MaxTokensCap,
		MaxBodyBytes:   opts.MaxBodyBytes,
		UserPrefix:     opts.UserPrefix,
		DebugDir:       a.DebugDir,
		Log:            log,
	}
	switch a.Thinking {
	case "", "request":
		cfg.Thinking = anthropicapi.ThinkingRequest
	case "always":
		cfg.Thinking = anthropicapi.ThinkingAlways
	case "never":
		cfg.Thinking = anthropicapi.ThinkingNever
	default:
		return nil, fmt.Errorf("--anthropic-thinking: want request, always or never, got %q", a.Thinking)
	}
	for _, m := range a.ModelMap {
		r, err := anthropicapi.ParseModelRule(m)
		if err != nil {
			return nil, fmt.Errorf("--anthropic-model-map: %w", err)
		}
		cfg.ModelMap = append(cfg.ModelMap, r)
	}
	for _, set := range a.Discovered {
		cfg.Discovered = append(cfg.Discovered, set)
	}
	log.Info("serving the Anthropic Messages API by translation to chat completions",
		"model_map", a.ModelMap, "thinking", cfg.Thinking, "thinking_kwargs", a.ThinkingKwargs,
		"max_tokens_cap", a.MaxTokensCap)
	if a.DebugDir != "" {
		log.Warn("--anthropic-debug-dir records full request and response bodies", "dir", a.DebugDir)
	}
	return anthropicapi.Middleware(cfg, next), nil
}
