package routing

import "sync/atomic"

// ModelSet names, per rule, the models a pool serves.
//
// The entries are filled in asynchronously, by the same background probe that
// resolves a pool's auto-model; empty until then. A rule that lists its served
// models here is matched on them instead of its configured patterns, which is
// how a route written as a bare URL serves exactly what its backend serves —
// no hand-written pattern or --anthropic-model-map required.
type ModelSet struct {
	items atomic.Pointer[[]string]
}

// Set replaces the listed models. Empty and nil both clear the listing.
func (s *ModelSet) Set(models []string) {
	cp := append([]string(nil), models...)
	s.items.Store(&cp)
}

// Load returns the listed models, or nil while nothing is known.
func (s *ModelSet) Load() []string {
	if s == nil {
		return nil
	}
	if p := s.items.Load(); p != nil {
		return *p
	}
	return nil
}
