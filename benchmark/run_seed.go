package benchmark

import (
	crand "crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"os"
)

// The run's identity, and the one number that reproduces it.
//
// A run is separated from every other run by its RUN_GUID stamp, which is
// prepended to every prompt so a new run is cold for its own prefixes whatever
// the fleet served before. The seed produces the stamp, and the stamp produces
// everything derived from it, the ids in the prompts included. One printed number
// reproduces a run exactly.
//
// The cost of that is real and belongs in the caller's face rather than in a
// doc comment: two runs at the same seed emit IDENTICAL content, so the second
// starts warm on the first's prefixes and its cache hit rate describes the
// leftovers rather than the fleet. That is the one thing this repo's replay
// invariant exists to prevent, which is why an explicit seed warns and the
// default draws a fresh one.
func resolveRunSeed(seed int64) (int64, error) {
	if seed != 0 {
		return seed, nil
	}
	var b [8]byte
	if _, err := crand.Read(b[:]); err != nil {
		return 0, fmt.Errorf("draw run seed: %w", err)
	}
	// Cleared sign bit: the seed is printed for a human to copy back into
	// --seed, and a leading minus invites being dropped or mis-shell-quoted.
	return int64(binary.LittleEndian.Uint64(b[:]) >> 1), nil
}

// runIDFromSeed derives the run stamp, deliberately NOT UUID-shaped.
//
// The stamp is prepended to every prompt as <ignore>RUN_GUID: ...</ignore>,
// above a tree of UUIDs the model is asked about. A UUID-shaped stamp would be a
// plausible wrong answer. A plain hex digest cannot be confused with a node, and
// uuidRe does not match it, so the contamination scan never picks it up.
func runIDFromSeed(seed int64) string {
	var s [8]byte
	binary.LittleEndian.PutUint64(s[:], uint64(seed))
	sum := sha256.Sum256(append([]byte("kvlab-run-id:"), s[:]...))
	return "run" + hex.EncodeToString(sum[:12])
}

// appendUUID writes 16 bytes in the canonical hyphenated form. By hand, not with
// fmt: a replay writes thousands of ids per request.
func appendUUID(b []byte, raw [16]byte) []byte {
	const digits = "0123456789abcdef"
	for i, c := range raw {
		if i == 4 || i == 6 || i == 8 || i == 10 {
			b = append(b, '-')
		}
		b = append(b, digits[c>>4], digits[c&15])
	}
	return b
}

// applyRunSeed fixes cfg.Seed and the run stamp it produces, and says out loud
// what an explicit seed costs.
//
// A run is comparable to another only if it started cold for its own prefixes.
// Reusing a seed reproduces the content exactly, so the second run starts warm
// on the first's and its cache hit rate describes what was left behind — the
// one explanation this repo's replay invariant forbids reaching for. Nobody
// should discover that from a doc comment after the numbers look good.
func applyRunSeed(cfg *AutoBenchmarkConfig) error {
	seed, err := resolveRunSeed(cfg.Seed)
	if err != nil {
		return err
	}
	if cfg.Seed != 0 {
		fmt.Fprintf(os.Stderr,
			"warning: --seed=%d reproduces this run's content exactly. Any earlier run with this "+
				"seed left the same prefixes on the fleet, so cache hit rate here measures those "+
				"leftovers, not a cold start. Omit --seed unless you are deliberately replaying "+
				"identical content.\n", seed)
	}
	cfg.Seed = seed
	cfg.RunID = runIDFromSeed(seed)
	fmt.Printf("Run seed: %d (run-id %s) — pass --seed=%d to reproduce this run's content\n",
		seed, cfg.RunID, seed)
	return nil
}
