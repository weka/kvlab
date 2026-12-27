package cli

import (
	"context"
	"fmt"

	"github.com/weka/kvlab/benchmark"
	"github.com/weka/kvlab/config"
	"github.com/weka/kvlab/llm"
)

// EvalSimpleToolCommand implements the eval simple-tool subcommand
type EvalSimpleToolCommand struct {
	*EvalSimpleToolOptions
}

func (c *EvalSimpleToolCommand) Execute(args []string) error {
	if err := runPreExecute(context.Background()); err != nil {
		return err
	}

	// Validate model
	if err := llm.ValidateModel(c.Model); err != nil {
		return fmt.Errorf("invalid model %s: %w", c.Model, err)
	}

	// Validate global model override if provided
	if config.Config.GlobalModelOverride != "" {
		return fmt.Errorf("--global-model-override cannot be used with eval command; specify model via --model flag")
	}

	// Initialize config
	ctx := context.Background()
	ctx, shutdown, err := config.Init(ctx, "eval_simple_tool")
	if err != nil {
		return fmt.Errorf("failed to initialize config: %w", err)
	}
	defer shutdown(ctx)

	// Run the tool chain evaluation
	result, err := benchmark.RunToolChainEvaluation(ctx, c.Model, c.TargetCount)
	if err != nil && result == nil {
		return fmt.Errorf("evaluation failed: %w", err)
	}

	// Print results
	fmt.Printf("\n=== TOOL CHAIN EVALUATION RESULTS ===\n")
	fmt.Printf("Model: %s\n", result.Model)
	fmt.Printf("Target value: %d\n", result.TargetValue)
	fmt.Printf("Expected tool calls: %d\n", result.ExpectedCalls)
	fmt.Printf("Actual tool calls: %d\n", result.ToolInvocations)
	fmt.Printf("Final value: %d\n", result.FinalValue)
	fmt.Printf("Success: %v\n", result.Success)
	if result.ErrorMessage != "" {
		fmt.Printf("Error: %s\n", result.ErrorMessage)
	}
	fmt.Printf("\nUsage Statistics:\n")
	fmt.Printf("  Requests: %d\n", result.RequestCount)
	fmt.Printf("  Input tokens: %d\n", result.InputTokens)
	fmt.Printf("  Output tokens: %d\n", result.OutputTokens)
	fmt.Printf("  Reasoning tokens: %d\n", result.ReasoningTokens)
	fmt.Printf("  Cached tokens: %d\n", result.CachedTokens)
	fmt.Printf("  Total cost: $%.6f\n", result.TotalCost)
	fmt.Printf("\nFinal response: %s\n", result.FinalResponse)

	// Return error if not successful
	if !result.Success {
		return fmt.Errorf("evaluation did not succeed")
	}

	return nil
}
