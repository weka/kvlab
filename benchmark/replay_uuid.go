package benchmark

import "regexp"

// uuidRe matches a canonical hyphenated UUID string (8-4-4-4-12 hex digits).
// It finds the ids in a response without knowing which ones to expect.
var uuidRe = regexp.MustCompile(`[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}`)
