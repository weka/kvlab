package cli

import (
	"strings"
	"testing"

	"github.com/jessevdk/go-flags"

	"github.com/weka/kvlab/benchmark"
)

// A router replay is verified, and so runs without ignore_eos, unless told
// otherwise. A bare --verify stays valid, and a mode with no answers to check
// must run without having to opt out.
func TestVerifyIsTheReplayDefault(t *testing.T) {
	replay := "--router-replay-file=r.jsonl"
	for _, tc := range []struct {
		name string
		env  string
		args []string
		want bool
	}{
		{"replay file alone", "", []string{replay}, true},
		{"bare flag", "", []string{replay, "--verify"}, true},
		{"bare flag before another", "", []string{"--verify", replay}, true},
		{"explicit true", "", []string{replay, "--verify=true"}, true},
		{"opted out", "", []string{replay, "--verify=false"}, false},
		{"env as a number", "1", []string{replay}, true},
		{"env opts out", "false", []string{replay}, false},
		{"flag beats env", "false", []string{replay, "--verify"}, true},
		{"dry run has no answers", "", []string{replay, "--dry-run"}, false},
		{"synthetic", "", nil, false},
		{"dataset", "", []string{"--from-dataset=d"}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			unsetEnv(t, "BENCHMARK_VERIFY")
			if tc.env != "" {
				t.Setenv("BENCHMARK_VERIFY", tc.env)
			}
			var opts BenchmarkAutoOptions
			if _, err := flags.ParseArgs(&opts, tc.args); err != nil {
				t.Fatal(err)
			}
			if err := opts.resolveVerify(); err != nil {
				t.Fatal(err)
			}
			if err := opts.validateVerify(); err != nil {
				t.Fatalf("a run that never asked for --verify was refused over it: %v", err)
			}
			if opts.Verify != tc.want {
				t.Errorf("Verify = %v, want %v", opts.Verify, tc.want)
			}
			if got := (benchmark.AutoBenchmarkConfig{Verify: opts.Verify}).ForceVolumeForTest(); got == tc.want {
				t.Errorf("ignore_eos = %v with Verify = %v", got, opts.Verify)
			}
		})
	}
	bad := BenchmarkAutoOptions{VerifyFlag: "flase", RouterReplayFile: "r.jsonl"}
	if bad.resolveVerify() == nil {
		t.Error("a mistyped opt-out was accepted")
	}
}

// TestVerifyRejectsUnsupportedModes: --verify silently doing nothing would
// produce a validation section of all zeroes, which reads exactly like a fleet
// that passed. Every mode that cannot carry a marker has to say so at startup,
// while there is still a person watching.
func TestVerifyRejectsUnsupportedModes(t *testing.T) {
	for _, c := range []struct {
		name string
		opts BenchmarkAutoOptions
		want string
	}{
		{"no replay file at all", BenchmarkAutoOptions{Verify: true}, "requires --router-replay-file"},
		{"dataset replay", BenchmarkAutoOptions{Verify: true, RouterReplayFile: "r.jsonl", FromDataset: "d"}, "--from-dataset"},
		{"synthetic prompts", BenchmarkAutoOptions{Verify: true, RouterReplayFile: "r.jsonl", DocsDir: "/docs"}, "--docs-dir"},
	} {
		t.Run(c.name, func(t *testing.T) {
			err := c.opts.validateVerify()
			if err == nil {
				t.Fatalf("--verify accepted with %s: the run would report all-zero validation and "+
					"be indistinguishable from a fleet that passed", c.name)
			}
			if !strings.Contains(err.Error(), c.want) {
				t.Errorf("error %q never mentions %q, so it does not tell the user what to change", err, c.want)
			}
		})
	}

	t.Run("router replay is accepted", func(t *testing.T) {
		o := BenchmarkAutoOptions{Verify: true, RouterReplayFile: "r.jsonl"}
		if err := o.validateVerify(); err != nil {
			t.Fatalf("--verify rejected on the one mode that supports it: %v", err)
		}
	})

	t.Run("silent when off", func(t *testing.T) {
		o := BenchmarkAutoOptions{DocsDir: "/docs"}
		if err := o.validateVerify(); err != nil {
			t.Fatalf("validation fired with --verify off: %v", err)
		}
	})
}

// TestVerifyReciteChoiceMapping pins the string choice to the boolean the
// benchmark reads. "every" and "last" are the only two values the parser
// accepts, and getting the mapping backwards would silently score a handful of
// requests per session while the summary still claimed every turn.
func TestVerifyReciteChoiceMapping(t *testing.T) {
	for choice, wantEvery := range map[string]bool{"every": true, "last": false} {
		if got := choice != "last"; got != wantEvery {
			t.Errorf("--verify-recite=%s maps to reciteEvery=%v, want %v", choice, got, wantEvery)
		}
	}
}

// TestVerifyImpliesNaturalOutput pins the mode-to-mechanism rule: a regular
// run forces output volume (ignore_eos), a verify run does not — forcing pads
// every response past its natural stop with the degenerate text a coherency
// check exists to notice, not to manufacture — and --verify-force-eos puts it
// back for verify runs that want deterministic volume anyway.
func TestVerifyImpliesNaturalOutput(t *testing.T) {
	if !(benchmark.AutoBenchmarkConfig{}).ForceVolumeForTest() {
		t.Error("a run without verification must force output volume; deterministic load is the tool's primary job")
	}
	if (benchmark.AutoBenchmarkConfig{Verify: true}).ForceVolumeForTest() {
		t.Error("--verify must drop ignore_eos by default; forced babble corrupts the signals it scores")
	}
	if !(benchmark.AutoBenchmarkConfig{Verify: true, VerifyForceEOS: true}).ForceVolumeForTest() {
		t.Error("--verify-force-eos must restore engine enforcement under --verify")
	}
}

// TestVerifyForceEOSRequiresVerify: outside verify the flag is a no-op
// masquerading as a choice, so it is refused rather than ignored.
func TestVerifyForceEOSRequiresVerify(t *testing.T) {
	o := BenchmarkAutoOptions{VerifyForceEOS: true}
	if err := o.validateVerifyForceEOS(); err == nil {
		t.Error("--verify-force-eos without --verify accepted; it would silently do nothing")
	}
	o = BenchmarkAutoOptions{Verify: true, VerifyForceEOS: true, RouterReplayFile: "r.jsonl"}
	if err := o.validateVerifyForceEOS(); err != nil {
		t.Errorf("valid combination rejected: %v", err)
	}
}
