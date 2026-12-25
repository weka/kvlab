package benchmark

import "testing"

// TestRunIDIsAFunctionOfTheSeed: one printed number has to reproduce a run, and
// a run with no seed given has to be distinct from every other.
func TestRunIDIsAFunctionOfTheSeed(t *testing.T) {
	if runIDFromSeed(7) != runIDFromSeed(7) {
		t.Error("runIDFromSeed is not deterministic; --seed could not reproduce a run")
	}
	if runIDFromSeed(7) == runIDFromSeed(8) {
		t.Error("runIDFromSeed ignores the seed; every run would share content and start warm")
	}
	// Deliberately NOT UUID-shaped: the stamp sits above every id in the prompt,
	// where a UUID would be a plausible wrong answer.
	if uuidRe.MatchString(runIDFromSeed(7)) {
		t.Errorf("run id %q is UUID-shaped: it is the first UUID in every prompt, and a model asked "+
			"for an id has every reason to reach for it", runIDFromSeed(7))
	}
	a, err := resolveRunSeed(0)
	if err != nil {
		t.Fatalf("resolveRunSeed: %v", err)
	}
	b, _ := resolveRunSeed(0)
	if a == b {
		t.Error("an unseeded run drew the same seed twice; two runs would share prefixes and the " +
			"second's cache hit rate would measure the first's leftovers")
	}
	if a < 0 || b < 0 {
		t.Errorf("drew a negative seed (%d, %d); it is printed for a human to paste back into --seed", a, b)
	}
	if got, err := resolveRunSeed(42); err != nil || got != 42 {
		t.Errorf("resolveRunSeed(42) = %d, %v; an explicit seed must be used verbatim", got, err)
	}
}
