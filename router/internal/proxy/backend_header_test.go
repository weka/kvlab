package proxy

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/weka/kvlab/router/internal/dialect/openai"
)

// Every relayed response names the upstream URL that served it, so a client
// can send the same request again to the same instance.
func TestRelayedResponseNamesItsBackend(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{}`))
	}))
	defer up.Close()
	b := decodeBackend(t, up.URL)
	rec := httptest.NewRecorder()
	New(DefaultConfig()).attempt(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil),
		b, openai.New(), []byte(`{}`), 0, new(bool), false, nil, nil, nil, Auth{})
	if got, want := rec.Header().Get(BackendHeader), up.URL+"/v1/chat/completions"; got != want {
		t.Fatalf("%s = %q, want %q", BackendHeader, got, want)
	}
}
