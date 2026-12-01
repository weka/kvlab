// Command kvlab-core is a standalone binary exposing the benchmark, router,
// and eval subcommand trees.
package main

import (
	"fmt"
	"os"

	"github.com/jessevdk/go-flags"
	"github.com/weka/kvlab/cli"
)

// Options defines the kvlab-core command structure: benchmark, router, and
// eval subcommand trees plus global flags.
type Options struct {
	cli.GlobalOptions

	Benchmark cli.BenchmarkCommands `command:"benchmark" description:"Benchmark LLM models"`
	Router    cli.RouterCommands    `command:"router" description:"Router commands for LLM proxy and capture analysis"`
	Eval      cli.EvalCommands      `command:"eval" description:"Evaluate LLM model capabilities"`
	Debug     cli.DebugCommands     `command:"debug" description:"Debugging tools for captured requests"`
	Replay    cli.ReplayCommands    `command:"replay" description:"Offline analysis of a replay workload"`
}

func main() {
	var opts Options
	opts.Benchmark.Init()
	opts.Router.Init()
	opts.Eval.Init()
	opts.Debug.Init()
	opts.Replay.Init()

	parser := flags.NewParser(&opts, flags.Default)
	parser.ShortDescription = "kvlab-core - LLM benchmarking, router/proxy, and replay toolkit"
	parser.LongDescription = `kvlab-core exposes the benchmark, router, and eval subcommand trees against
any dynamic model spec (dynamic/<url>,type=anthropic|openai|...) or
openrouter/... spec. No static named-model registry is included — embed this
module in an application that registers llm.ResolveModel /
llm.LookupModelByIdentifier hooks for named-model support.`

	cli.SetGlobalOptions(&opts.GlobalOptions)

	_, err := parser.Parse()
	if err != nil {
		if flagsErr, ok := err.(*flags.Error); ok {
			if flagsErr.Type == flags.ErrHelp {
				os.Exit(0)
			}
		}
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}
