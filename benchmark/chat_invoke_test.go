package benchmark

import (
	"context"
	"math"
	"strings"
	"testing"

	"github.com/weka/kvlab/llm"
	"github.com/weka/kvlab/tools"
)

// An agentic model can emit tool_calls even in a call that configured no
// ToolSet at all. That must be recorded as a tool-not-found result the
// caller's normal scoring can see, never a panic: GetToolByName has to accept
// a nil receiver.
func TestExecuteToolCallsParallelNilToolSetDoesNotPanic(t *testing.T) {
	usage := &tools.ExecutionUsageData{}
	calls := llm.ToolsCalls{{Name: "search", Args: "{}", CallId: "call-1"}}

	responses := executeToolCallsParallel(context.Background(), nil, "test/model", calls, usage)

	got, ok := responses["call-1"]
	if !ok {
		t.Fatalf("no response recorded for call-1; responses=%v", responses)
	}
	if !strings.Contains(got, "search") || !strings.Contains(got, "not found") {
		t.Errorf("expected a %q not-found result naming the tool, got %q", "search", got)
	}
}

// Same contract when a real ToolSet exists but doesn't contain the name the
// model called — GetToolByName returns nil either way, and both paths must
// converge on the same "not found" result rather than one of them panicking.
func TestExecuteToolCallsParallelUnknownToolNameDoesNotPanic(t *testing.T) {
	toolset := tools.NewToolSet()
	toolset.AddTool(tools.NewTool("known_tool", "a tool that exists", nil, nil,
		func(ctx context.Context, params string) (*tools.ToolResult, error) {
			return &tools.ToolResult{Content: "should not be called"}, nil
		}))
	usage := &tools.ExecutionUsageData{}
	calls := llm.ToolsCalls{{Name: "unknown_tool", Args: "{}", CallId: "call-2"}}

	responses := executeToolCallsParallel(context.Background(), toolset, "test/model", calls, usage)

	got, ok := responses["call-2"]
	if !ok {
		t.Fatalf("no response recorded for call-2; responses=%v", responses)
	}
	if !strings.Contains(got, "unknown_tool") || !strings.Contains(got, "not found") {
		t.Errorf("expected a %q not-found result naming the tool, got %q", "unknown_tool", got)
	}
}

// A tool call the ToolSet DOES recognize still runs normally — the nil/
// unknown-name handling above must not have broken the found path.
func TestExecuteToolCallsParallelKnownToolRuns(t *testing.T) {
	toolset := tools.NewToolSet()
	toolset.AddTool(tools.NewTool("known_tool", "a tool that exists", nil, nil,
		func(ctx context.Context, params string) (*tools.ToolResult, error) {
			return &tools.ToolResult{Content: "ran ok"}, nil
		}))
	usage := &tools.ExecutionUsageData{}
	calls := llm.ToolsCalls{{Name: "known_tool", Args: "{}", CallId: "call-3"}}

	responses := executeToolCallsParallel(context.Background(), toolset, "test/model", calls, usage)

	if got := responses["call-3"]; got != "ran ok" {
		t.Errorf("responses[call-3] = %q, want %q", got, "ran ok")
	}
}

// TotalCost is the authoritative USD total: the provider-reported charge when
// the response carried one (including a reported $0 for a free request), the
// price-table estimate otherwise. The four bucket costs are always the
// estimate, regardless of what the provider reported.
func TestAccumulateUsageTotalCost(t *testing.T) {
	info := llm.ModelInfo{
		InputCostPerMillion:  10,
		OutputCostPerMillion: 40,
	}
	const stepEstimate = (10*10.0 + 20*40.0) / 1_000_000
	usage := &tools.ExecutionUsageData{}

	// No reported cost: TotalCost is the table estimate.
	accumulateUsage(usage, info, llm.UsageData{PromptTokens: 10, CompletionTokens: 20})
	if math.Abs(usage.TotalCost-stepEstimate) > 1e-12 {
		t.Errorf("TotalCost = %v, want estimate %v", usage.TotalCost, stepEstimate)
	}

	// Reported cost replaces the estimate for that response only.
	reported := 0.5
	accumulateUsage(usage, info, llm.UsageData{PromptTokens: 10, CompletionTokens: 20, Cost: &reported})
	if want := stepEstimate + 0.5; math.Abs(usage.TotalCost-want) > 1e-12 {
		t.Errorf("TotalCost = %v, want %v", usage.TotalCost, want)
	}

	// A reported $0 is a free request: no estimate is added for it.
	zero := 0.0
	before := usage.TotalCost
	accumulateUsage(usage, info, llm.UsageData{PromptTokens: 10, CompletionTokens: 20, Cost: &zero})
	if usage.TotalCost != before {
		t.Errorf("TotalCost = %v, want unchanged %v for a reported $0", usage.TotalCost, before)
	}

	// Bucket costs are the estimate for every response, reported or not.
	if want := 3 * stepEstimate; math.Abs(usage.InputTokens.Cost+usage.OutputTokens.Cost-want) > 1e-12 {
		t.Errorf("bucket costs = %v, want estimate %v", usage.InputTokens.Cost+usage.OutputTokens.Cost, want)
	}
	if usage.RequestCount != 3 {
		t.Errorf("RequestCount = %d, want 3", usage.RequestCount)
	}
}
