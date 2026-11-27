package cli

import (
	"context"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/weka/kvlab/benchmark"
)

// DebugCommands groups the `debug` subcommand tree: raw tools that work on
// captured requests outside the benchmark machinery.
type DebugCommands struct {
	Resend DebugResendCommand `command:"resend" description:"Send captured requests again, one at a time, and classify each response against the original"`
}

func (d *DebugCommands) Init() {}

// DebugResendCommand implements `kvlab debug resend`.
type DebugResendCommand struct {
	URL      string        `long:"url" description:"Endpoint to send to (full URL, or a base the recorded path is appended to). Default: the backend that served a repro entry, else the URL it was sent to."`
	Repeat   int           `long:"repeat" default:"1" description:"Times each input is sent, sequentially."`
	Salt     bool          `long:"salt" description:"Prepend a fresh nonce line to the first tokenized text (OpenAI: first message; Anthropic: system prompt, else first message) on every attempt, so no cache on the server can serve the prompt."`
	Out      string        `long:"out" description:"Directory for the attempts (one subdirectory per input). Default: beside each input, resend-<UTC stamp>."`
	APIKey   string        `long:"api-key" description:"Credential to send. Default: the configured provider key."`
	APIType  string        `long:"api-type" choice:"anthropic" choice:"openai" choice:"openai_vllm" choice:"openai_sglang" description:"API of a bare request file (default: from meta.json, else anthropic for a /messages path, else openai)."`
	Timeout  time.Duration `long:"timeout" default:"10m" description:"Per-request timeout."`
	TokenIDs string        `long:"token-ids" choice:"true" choice:"false" default:"true" optional:"yes" optional-value:"true" description:"Ask OpenAI-compatible servers for logprobs with token ids (falls back silently when refused)."`
	Args     struct {
		Inputs []string `positional-arg-name:"input" required:"1" description:"repro entry directories (request.json + meta.json) or request body files"`
	} `positional-args:"yes"`
}

func (c *DebugResendCommand) Execute(args []string) error {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	if err := runPreExecute(ctx); err != nil {
		return err
	}
	return benchmark.RunResend(ctx, benchmark.ResendConfig{
		URL: c.URL, Repeat: c.Repeat, Salt: c.Salt, OutDir: c.Out, APIKey: c.APIKey, APIType: c.APIType,
		Timeout: c.Timeout, TokenIDs: flagOn(c.TokenIDs), Inputs: append(c.Args.Inputs, args...), Out: os.Stdout,
	})
}
