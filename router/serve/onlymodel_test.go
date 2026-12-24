package serve_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/weka/kvlab/router/serve"
)

// A router bound to its upstream's only model follows that model through its
// whole life: down at startup, up, redeployed as another model, and briefly
// serving two.
func TestOnlyModelFollowsTheUpstream(t *testing.T) {
	var up atomic.Bool
	var listing, unmapped atomic.Pointer[string]
	set := func(ids ...string) {
		s := `{"data":[{"id":"` + strings.Join(ids, `"},{"id":"`) + `"}]}`
		listing.Store(&s)
	}
	set("model-a")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case !up.Load():
			w.WriteHeader(http.StatusServiceUnavailable)
		case r.URL.Path == "/health":
		case r.URL.Path == "/v1/models":
			_, _ = io.WriteString(w, *listing.Load())
		case r.URL.Path == "/v1/messages":
			var req struct{ Model string }
			_ = json.NewDecoder(r.Body).Decode(&req)
			if strings.HasPrefix(req.Model, "claude") {
				unmapped.Store(&req.Model)
			}
			_, _ = io.WriteString(w, req.Model)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	h, err := serve.Handler(ctx, serve.Options{
		AutoModel: "only", HealthInterval: 20 * time.Millisecond,
		HealthUnhealthy: 20 * time.Millisecond, HealthTimeout: time.Second,
		Routes: []serve.Route{{Patterns: "*", Endpoints: []string{srv.URL}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	rt := httptest.NewServer(h)
	defer rt.Close()
	post := func() (int, string) {
		resp, err := rt.Client().Post(rt.URL+"/v1/messages", "application/json",
			strings.NewReader(`{"model":"claude-opus","messages":[{"role":"user","content":"x"}]}`))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return resp.StatusCode, string(b)
	}
	serves := func(model string) func() bool {
		return func() bool { code, body := post(); return code == http.StatusOK && body == model }
	}

	if code, _ := post(); code != http.StatusServiceUnavailable {
		t.Errorf("upstream down: status %d, want 503", code)
	}
	up.Store(true)
	eventually(t, serves("model-a"))
	set("model-b")
	eventually(t, serves("model-b"))
	set("model-b", "model-c")
	eventually(t, func() bool {
		code, body := post()
		return code == http.StatusServiceUnavailable && strings.Contains(body, "model-b, model-c")
	})
	set("model-c")
	eventually(t, serves("model-c"))
	if m := unmapped.Load(); m != nil {
		t.Errorf("the upstream was sent the client's own model name %q", *m)
	}
}
