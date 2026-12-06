package anthropicapi

import (
	"testing"

	"github.com/weka/kvlab/router/internal/proxy"
)

// The marker identifies responses that came from an upstream, so a test
// that sees only the header value cannot be the only place the spelling
// is checked.
func TestUpstreamMarkerHeaderMatchesProxy(t *testing.T) {
	if upstreamServedHeader != proxy.BackendHeader {
		t.Fatalf("upstream marker constant = %q, proxy.BackendHeader = %q", upstreamServedHeader, proxy.BackendHeader)
	}
}
