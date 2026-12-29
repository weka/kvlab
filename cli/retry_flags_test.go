package cli

import (
	"strings"
	"testing"
	"time"

	"github.com/jessevdk/go-flags"
)

// --retry-statuses is opt-in per status code, and the validation is what keeps
// it from colliding with the two statuses that already mean something else to
// the client: 429 (its own backoff budget) and 404 (the /v1 endpoint fallback).
func TestParseRetryStatuses(t *testing.T) {
	t.Run("accepts 5xx codes", func(t *testing.T) {
		got, err := parseRetryStatuses("503")
		if err != nil || len(got) != 1 || got[0] != 503 {
			t.Fatalf("parseRetryStatuses(503) = %v, %v; want [503], nil", got, err)
		}
		got, err = parseRetryStatuses("502, 503 ,504")
		if err != nil || len(got) != 3 || got[0] != 502 || got[2] != 504 {
			t.Fatalf("parseRetryStatuses(502,503,504) = %v, %v; want [502 503 504], nil", got, err)
		}
	})

	t.Run("rejects what the retry path cannot honour", func(t *testing.T) {
		for _, tc := range []struct{ in, want string }{
			{"429", "backoff budget"},
			{"404", "path form"},
			{"400", "5xx"},
			{"200", "5xx"},
			{"abc", "not a status code"},
			{"", "no status codes"},
		} {
			if _, err := parseRetryStatuses(tc.in); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("parseRetryStatuses(%q): err = %v, want one mentioning %q", tc.in, err, tc.want)
			}
		}
	})
}

// The defaults are the fast-abort behaviour: no retries, 503 named, 5s delay.
// Asserted through the real flag parser, because a `default:` tag only takes
// effect when the command is parsed.
func TestRetryFlagDefaults(t *testing.T) {
	var c BenchmarkAutoOptions
	p := flags.NewParser(&c, flags.Default)
	if _, err := p.ParseArgs([]string{}); err != nil {
		t.Fatalf("parse: %v", err)
	}
	if c.MaxRetries != 0 {
		t.Errorf("--max-retries default = %d, want 0 (no retry: abort quickly as before)", c.MaxRetries)
	}
	if c.RetryStatuses != "503" {
		t.Errorf("--retry-statuses default = %q, want \"503\"", c.RetryStatuses)
	}
	if d, err := time.ParseDuration(c.RetryDelay); err != nil || d != 5*time.Second {
		t.Errorf("--retry-delay default = %q, want 5s", c.RetryDelay)
	}
}
