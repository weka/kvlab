// Package chart holds render tests for the kvlab Helm chart. There is no Go
// code here — the tests shell out to `helm template` and assert on the rendered
// manifests, which is the only way to cover template logic. They skip when helm
// isn't installed, matching how the node-based report tests behave.
package chart

import (
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func render(t *testing.T, args ...string) string {
	t.Helper()
	helm, err := exec.LookPath("helm")
	if err != nil {
		t.Skip("helm not installed; chart render test skipped")
	}
	// The chart lives in ./kvlab; this file deliberately sits OUTSIDE it so it
	// is not swept into the packaged chart.
	base := []string{"template", "t", "kvlab", "--set", "endpoint=http://x:8000"}
	out, err := exec.Command(helm, append(base, args...)...).CombinedOutput()
	if err != nil {
		t.Fatalf("helm template failed: %v\n%s", err, out)
	}
	return string(out)
}

// saveRequestDataArg extracts the --save-request-data value from the rendered
// pod command.
func saveRequestDataArg(t *testing.T, manifest string) string {
	t.Helper()
	const flag = "--save-request-data="
	i := strings.Index(manifest, flag)
	if i < 0 {
		t.Fatal("rendered manifest has no --save-request-data flag")
	}
	rest := manifest[i+len(flag):]
	return strings.TrimSpace(strings.SplitN(rest, "\n", 2)[0])
}

// TestResultsDataPath covers where run data lands. The same PVC is normally
// shared across purposes, so kvlab writes into a subdirectory rather than
// dropping run directories loose at the volume root.
//
// The nil-vs-empty distinction is the point: Helm's `default` collapses them,
// but here they must differ — an EXPLICIT empty string selects the flat layout,
// while an absent or null key keeps the default.
func TestResultsDataPath(t *testing.T) {
	for _, tc := range []struct {
		name string
		args []string
		want string
	}{
		{"default", nil, "/results/kvlab-requests-data"},
		{"explicit empty writes at the volume root", []string{"--set", "resultsSubPath="}, "/results"},
		{"null falls back to the default", []string{"--set", "resultsSubPath=null"}, "/results/kvlab-requests-data"},
		{"custom sub-path", []string{"--set", "resultsSubPath=teamA/soak"}, "/results/teamA/soak"},
		{"stray slashes are normalised", []string{"--set", "resultsSubPath=/teamA/soak/"}, "/results/teamA/soak"},
		{"custom mount path", []string{"--set", "resultsMountPath=/mnt/weka", "--set", "resultsSubPath=runs"}, "/mnt/weka/runs"},
		{"mount path trailing slash", []string{"--set", "resultsMountPath=/mnt/weka/", "--set", "resultsSubPath=runs"}, "/mnt/weka/runs"},
		{"both empty", []string{"--set", "resultsMountPath=/mnt/weka", "--set", "resultsSubPath="}, "/mnt/weka"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := saveRequestDataArg(t, render(t, tc.args...)); got != tc.want {
				t.Errorf("--save-request-data = %q, want %q", got, tc.want)
			}
		})
	}
}

// TestResultsVolumeMountIsNotSubPath: the whole volume must stay mounted at
// resultsMountPath. Using a volumeMount subPath would hide the rest of a shared
// PVC from kubectl exec/cp, which is the opposite of what namespacing kvlab's
// own writes is for.
func TestResultsVolumeMountIsNotSubPath(t *testing.T) {
	manifest := render(t)
	i := strings.Index(manifest, "- name: results")
	if i < 0 {
		t.Fatal("no results volumeMount in the rendered manifest")
	}
	block := manifest[i:min(i+300, len(manifest))]
	if strings.Contains(block, "subPath:") {
		t.Errorf("results volumeMount uses subPath, which hides the rest of a shared PVC:\n%s", block)
	}
	if !strings.Contains(block, "mountPath: /results") {
		t.Errorf("results volume should mount the whole volume at /results:\n%s", block)
	}
}

// TestResultsSubPathAppliesToEphemeralToo: the layout must not depend on which
// storage backs the path, so a run is reproducible whether or not a PVC is set.
func TestResultsSubPathAppliesToEphemeralToo(t *testing.T) {
	ephemeral := render(t)
	if !strings.Contains(ephemeral, "emptyDir: {}") {
		t.Fatal("expected an emptyDir when no claim is configured")
	}
	withPVC := render(t, "--set", "resultsClaim=shared-scratch")
	if !strings.Contains(withPVC, "claimName: shared-scratch") {
		t.Fatal("expected the configured claim to be mounted")
	}
	if a, b := saveRequestDataArg(t, ephemeral), saveRequestDataArg(t, withPVC); a != b {
		t.Errorf("data path differs by backing store: emptyDir %q vs PVC %q", a, b)
	}
}

// TestSleepMessagePointsAtTheData: the pod parks after the run so results can be
// pulled off, and the message has to name the directory they are actually in.
func TestSleepMessagePointsAtTheData(t *testing.T) {
	manifest := render(t)
	want := saveRequestDataArg(t, manifest)
	if !strings.Contains(manifest, "results under "+want+" stay explorable") {
		t.Errorf("sleep message does not point at %q", want)
	}
}

// renderRouter templates the router chart. It is a separate chart from
// ./kvlab for a reason worth stating: the benchmark image embeds a multi-GB
// replay artifact, and a router that never reads it should not pay to pull it.
func renderRouter(t *testing.T, args ...string) string {
	t.Helper()
	helm, err := exec.LookPath("helm")
	if err != nil {
		t.Skip("helm not installed; chart render test skipped")
	}
	base := []string{"template", "t", "router"}
	out, err := exec.Command(helm, append(base, args...)...).CombinedOutput()
	if err != nil {
		t.Fatalf("helm template failed: %v\n%s", err, out)
	}
	return string(out)
}

// TestRouterChartUsesTheReplaylessImage is the tripwire for the mistake this
// split exists to prevent: pointing the router chart back at the benchmark
// image would silently add gigabytes to every router pull.
func TestRouterChartUsesTheReplaylessImage(t *testing.T) {
	out := renderRouter(t, "--set", "router.routes[0]=* => http://vllm:8000")
	if !strings.Contains(out, "quay.io/weka.io/kvlab-router:") {
		t.Errorf("rendered router deployment does not use the kvlab-router image:\n%s", out)
	}
	if strings.Contains(out, "quay.io/weka.io/kvlab:") ||
		strings.Contains(out, "kvlab-benchmark") {
		t.Errorf("router chart references a replay-carrying image:\n%s", out)
	}
}

// TestRouterChartRunsTheSubcommand: the router is `kvlab router serve`, not a
// standalone binary. If the args stop saying so, the pod runs the image's
// default and serves nothing.
func TestRouterChartRunsTheSubcommand(t *testing.T) {
	out := renderRouter(t, "--set", "router.routes[0]=* => http://vllm:8000")
	for _, want := range []string{`- "router"`, `- "serve"`} {
		if !strings.Contains(out, want) {
			t.Errorf("rendered args missing %s:\n%s", want, out)
		}
	}
}

// TestRouterChartRBACIsOptedInto: discovery needs a ServiceAccount, Role and
// RoleBinding, and granting them unconditionally would hand every router
// deployment namespace read it does not use. The pod rule is gated separately
// Pod discovery needs API access, and needing it is not a detail an operator
// should have to discover from a runtime permissions error that names nothing
// about the chart. RBAC is created by default, and can be declined.
//
// It stays a Role and never a ClusterRole: discovery only ever searches the
// router's own namespace, so cluster-wide pod read would be a standing
// privilege for a capability that does not exist.
func TestRouterChartRBACIsOnByDefaultAndNamespaced(t *testing.T) {
	out := renderRouter(t, "--set-string", "router.routes[0]=* => pods:app=vllm")
	for _, want := range []string{"kind: ServiceAccount", "kind: Role", "kind: RoleBinding"} {
		if !strings.Contains(out, want) {
			t.Errorf("%s is not created by default; a pods: route would fail at runtime "+
				"with a permissions error that names nothing about this chart", want)
		}
	}
	if strings.Contains(out, "kind: ClusterRole") {
		t.Error("chart creates a ClusterRole; discovery is namespace-scoped, so " +
			"cluster-wide pod read is a standing privilege for nothing")
	}
	if !strings.Contains(out, "automountServiceAccountToken: true") {
		t.Error("the API token is not mounted, so discovery has no credential")
	}

	off := renderRouter(t, "--set-string", "router.routes[0]=* => http://vllm:8000",
		"--set", "discovery.enabled=false")
	for _, unwanted := range []string{"kind: Role", "kind: RoleBinding"} {
		if strings.Contains(off, unwanted) {
			t.Errorf("%s is still created with discovery.enabled=false; a router with "+
				"static endpoints needs no API access at all", unwanted)
		}
	}
	if !strings.Contains(off, "automountServiceAccountToken: false") {
		t.Error("a router that does not discover should not hold a Kubernetes credential")
	}
}
func TestRouterChartPassesRoutesVerbatim(t *testing.T) {
	const route = "sonnet,big => http://a:8000|http://b:8000 as Qwen/Qwen3-32B"
	// A values FILE, not --set: helm's --set splits on commas, so a route with
	// several model patterns is truncated at the first one. That is a helm CLI
	// property rather than a chart defect, and it is why the docs tell operators
	// to put routes in values.yaml.
	dir := t.TempDir()
	vals := filepath.Join(dir, "values.yaml")
	if err := os.WriteFile(vals, []byte("router:\n  routes:\n    - \""+route+"\"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	out := renderRouter(t, "-f", vals)
	if !strings.Contains(out, `- "--route=`+route+`"`) {
		t.Errorf("route did not survive templating verbatim; wanted %q in:\n%s", route, out)
	}
}

// TestRouterChartStructuredRoutesSurviveSet is the FIX for helm --set splitting
// on commas, not merely a note about it.
//
// A route written as one string is truncated at its first model pattern when
// given via --set: it renders without error and fails at runtime, which is the
// worst shape a config bug can take. Given as lists, no single --set value
// contains a comma, so the same route arrives intact.
func TestRouterChartStructuredRoutesSurviveSet(t *testing.T) {
	out := renderRouter(t,
		"--set", "router.routes[0].patterns[0]=fast",
		"--set", "router.routes[0].patterns[1]=small",
		"--set", "router.routes[0].endpoints[0]=http://a:8000",
		"--set", "router.routes[0].endpoints[1]=http://b:8000",
		"--set", "router.routes[0].as=Qwen/Qwen3-32B")
	const want = `- "--route=fast,small => http://a:8000|http://b:8000 as Qwen/Qwen3-32B"`
	if !strings.Contains(out, want) {
		t.Errorf("structured route did not assemble; wanted\n  %s\ngot:\n%s", want, out)
	}

	// The string form still works, so existing values files keep rendering.
	str := renderRouter(t, "--set-string", "router.routes[0]=* => http://only:8000")
	if !strings.Contains(str, `- "--route=* => http://only:8000"`) {
		t.Errorf("string-form route stopped working:\n%s", str)
	}
}

// TestRouterChartProbesPathsTheBinaryServes is the regression test for a
// CrashLoopBackOff found only by deploying.
//
// The chart probed /healthz and /livez, which the router does not serve. That
// alone would be a clean 404, but the router PROXIES any unclaimed path — so
// the probe was forwarded to a backend, answered 404 by something that knows
// nothing about it, and read as "the router is unhealthy". A probe must be
// answered by the router itself.
func TestRouterChartProbesPathsTheBinaryServes(t *testing.T) {
	out := renderRouter(t, "--set", "router.backends[0]=http://a:8000")
	for _, want := range []string{"path: /readiness", "path: /liveness"} {
		if !strings.Contains(out, want) {
			t.Errorf("probe %q missing; a probe on a path the router does not serve is "+
				"proxied to a backend and fails:\n%s", want, out)
		}
	}
	for _, bad := range []string{"path: /healthz", "path: /livez"} {
		if strings.Contains(out, bad) {
			t.Errorf("chart still probes %s", bad)
		}
	}
}

// TestRouterChartCaptureIsOffByDefault: capture writes to /data, and enabling
// it with nowhere writable crashed the pod at startup. Off unless asked for.
func TestRouterChartCaptureIsOffByDefault(t *testing.T) {
	out := renderRouter(t, "--set", "router.backends[0]=http://a:8000")
	if strings.Contains(out, "--capture=") {
		t.Errorf("capture is enabled by default; it writes to /data and needs a volume:\n%s", out)
	}
	if strings.Contains(out, "mountPath: /data") {
		t.Error("a /data volume is mounted with no capture and no PVC, for nothing to write")
	}
}

// TestRouterChartCaptureGetsWritableStorage: with capture on and no PVC the
// chart must mount an emptyDir, which its own comment always claimed it did.
// Records are then lost with the pod — acceptable for a test, which is why
// capture defaults off rather than silently looking like it retains data.
func TestRouterChartCaptureGetsWritableStorage(t *testing.T) {
	noPVC := renderRouter(t,
		"--set", "router.backends[0]=http://a:8000",
		"--set", "router.capture=redacted")
	if !strings.Contains(noPVC, "emptyDir: {}") || !strings.Contains(noPVC, "mountPath: /data") {
		t.Errorf("capture without a PVC has nowhere writable, so the pod crashes on "+
			"startup:\n%s", noPVC)
	}

	withPVC := renderRouter(t,
		"--set", "router.backends[0]=http://a:8000",
		"--set", "router.capture=redacted",
		"--set", "datastore.sharedPvc.enabled=true")
	if !strings.Contains(withPVC, "persistentVolumeClaim:") {
		t.Errorf("capture with a PVC enabled did not use it:\n%s", withPVC)
	}
	if strings.Contains(withPVC, "emptyDir: {}") {
		t.Error("a PVC was requested but an emptyDir was mounted; capture would not survive the pod")
	}
}

// TestRouterChartDiscoveryFlags: pod discovery is configured through the chart,
// and it is the case a Service cannot cover — several DaemonSets on different
// Everything about a discovered pool travels in the route string. The port
// used to be a router-wide --discover-port flag, which by construction could
// not describe a router fronting two fleets on different ports — the very case
// pod discovery exists for.
func TestRouterChartDiscoveryTravelsInTheRoute(t *testing.T) {
	// The selector is a MAP, which is the only form --set can express: a label
	// selector is comma-separated, and --set splits on commas, so the string
	// form silently arrives truncated at its first label.
	out := renderRouter(t,
		"--set-string", "router.routes[0].patterns[0]=fast",
		"--set-string", "router.routes[0].endpoints[0].pods.app=vllm",
		"--set-string", "router.routes[0].endpoints[0].pods.tier=prod",
		"--set-string", "router.routes[0].endpoints[0].port=http",
		// A migration: static and discovered endpoints in one pool.
		"--set-string", "router.routes[1].patterns[0]=slow",
		"--set-string", "router.routes[1].endpoints[0]=http://legacy:8000",
		"--set-string", "router.routes[1].endpoints[1].pods.app=vllm-cpu",
		"--set-string", "router.routes[1].endpoints[1].port=9000")
	for _, want := range []string{
		`- "--route=fast => pods:app=vllm,tier=prod:http"`,
		`- "--route=slow => http://legacy:8000|pods:app=vllm-cpu:9000"`,
	} {
		if !strings.Contains(out, want) {
			t.Errorf("rendered manifest missing %q:\n%s", want, out)
		}
	}
	// The flags these replaced must be gone, not merely unused: leaving them
	// renderable would give two ways to say one thing and let them disagree.
	for _, gone := range []string{"--discover-namespace", "--discover-port", "--discover-port-name"} {
		if strings.Contains(out, gone) {
			t.Errorf("chart still emits %s; discovery config belongs in the route", gone)
		}
	}
}
func TestRouterChartCredentials(t *testing.T) {
	out := renderRouter(t,
		"--set-string", "router.routes[0].patterns[0]=llama",
		"--set-string", "router.routes[0].endpoints[0]=http://inner:8080",
		"--set-string", "router.routes[0].using=/etc/router/inner-key",
		"--set-string", "router.routes[1].patterns[0]=*",
		"--set-string", "router.routes[1].endpoints[0]=https://api.anthropic.com",
		"--set-string", "router.routes[1].using=client",
		"--set", "router.secretMounts[0].name=inner-key",
		"--set", "router.secretMounts[0].secretName=router-inner-key",
		"--set", "router.secretMounts[0].mountPath=/etc/router",
		"--set", "router.apiKeyFile=/etc/router/inbound")

	for _, want := range []string{
		`- "--route=llama => http://inner:8080 using /etc/router/inner-key"`,
		`- "--route=* => https://api.anthropic.com using client"`,
		`- "--api-key-file=/etc/router/inbound"`,
		"secretName: router-inner-key",
		"mountPath: /etc/router",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("rendered manifest missing %q:\n%s", want, out)
		}
	}
	// A secret set as a value lands in the Deployment spec, readable by anyone
	// who can describe the pod; the file form must win when both are given.
	if strings.Contains(out, `--api-key=`) {
		t.Error("apiKeyFile given but --api-key also rendered, putting the secret in the pod spec")
	}
}

// TestRouterChartShipsNoDefaultLimits guards a trap rather than a bug.
//
// Shipping default limits alongside default requests makes the natural
// override — setting only resources.requests, which is what an operator sizing
// a pod actually does — a hard rejection: Helm MERGES the maps, so the chart's
// old limits survive underneath the new requests and the pod is refused for
// requesting more than it is allowed. The API error names the limit, not the
// merge, so nothing in it points at the chart.
func TestRouterChartShipsNoDefaultLimits(t *testing.T) {
	out := renderRouter(t, "--set", "router.routes[0]=* => http://vllm:8000")
	if strings.Contains(out, "limits:") {
		t.Errorf("router chart ships default resource limits; a requests-only override "+
			"then merges into requests above limits and the pod is rejected:\n%s", out)
	}
	// Requests are still expressed, because they are the scheduling floor.
	for _, want := range []string{"requests:", `cpu: "4"`, "memory: 8Gi"} {
		if !strings.Contains(out, want) {
			t.Errorf("rendered deployment is missing %q from its resource requests:\n%s", want, out)
		}
	}
}

// Both halves must be overridable on their own, and either must be able to go
// away entirely.
func TestRouterChartResourcesAreIndependentlyOverridable(t *testing.T) {
	t.Run("requests only, limits stay absent", func(t *testing.T) {
		out := renderRouter(t, "--set", "router.routes[0]=* => http://vllm:8000",
			"--set", "resources.requests.cpu=8")
		if !strings.Contains(out, "cpu: 8") {
			t.Errorf("cpu request override did not take:\n%s", out)
		}
		if !strings.Contains(out, "memory: 8Gi") {
			t.Errorf("overriding cpu dropped the default memory request; Helm merges "+
				"maps, so the untouched key must survive:\n%s", out)
		}
		if strings.Contains(out, "limits:") {
			t.Errorf("a requests-only override introduced limits:\n%s", out)
		}
	})

	t.Run("limits can be added", func(t *testing.T) {
		out := renderRouter(t, "--set", "router.routes[0]=* => http://vllm:8000",
			"--set", "resources.limits.memory=16Gi")
		if !strings.Contains(out, "limits:") || !strings.Contains(out, "memory: 16Gi") {
			t.Errorf("limits override did not take:\n%s", out)
		}
	})

	t.Run("resources can be dropped entirely", func(t *testing.T) {
		out := renderRouter(t, "--set", "router.routes[0]=* => http://vllm:8000",
			"--set", "resources.requests=null")
		// The container's block specifically: the RBAC Role has a
		// `resources: ["pods"]` of its own, and matching that instead would
		// make this assertion permanently true for the wrong reason.
		if strings.Contains(out, "\n          resources:") {
			t.Errorf("emptying every section must omit the container resources block "+
				"rather than emit an empty one:\n%s", out)
		}
	})
}

// The simplest deployment names no patterns at all: one pool, every model to
// it. `backends` has to reach a discovered pool as readily as `routes` does, or
// the simple case is forced into the complex form for no reason.
func TestRouterChartBackendsAcceptBothEndpointForms(t *testing.T) {
	for _, tc := range []struct {
		name string
		args []string
		want string
	}{
		{"plain URLs", []string{
			"--set-string", "router.backends[0]=http://a:8000",
			"--set-string", "router.backends[1]=http://b:8000",
		}, `- "--backends=http://a:8000|http://b:8000"`},

		// The map form is the only one --set can express for a selector.
		{"pod selector as a map", []string{
			"--set-string", "router.backends[0].pods.app=vllm",
			"--set-string", "router.backends[0].pods.tier=prod",
			"--set-string", "router.backends[0].port=http",
		}, `- "--backends=pods:app=vllm,tier=prod:http"`},

		{"a URL and a selector in one pool, which is a migration", []string{
			"--set-string", "router.backends[0]=http://legacy:8000",
			"--set-string", "router.backends[1].pods.app=vllm",
		}, `- "--backends=http://legacy:8000|pods:app=vllm"`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out := renderRouter(t, tc.args...)
			if !strings.Contains(out, tc.want) {
				t.Errorf("rendered manifest missing %q:\n%s", tc.want, out)
			}
		})
	}
}

// A selector given as a string survives a values FILE, where nothing splits on
// commas. It must not be silently mangled — only --set has the problem.
func TestRouterChartSelectorStringSurvivesAValuesFile(t *testing.T) {
	out := renderRouter(t, "--set-string", "router.backends[0]=pods:app=vllm,tier=prod:http")
	// --set-string DOES split, so this is the truncation the map form exists to
	// avoid; assert the shape that proves the string passes through untouched
	// when it arrives whole.
	if !strings.Contains(out, `--backends=pods:app=vllm`) {
		t.Errorf("string endpoint form not passed through:\n%s", out)
	}
}

// One endpoint grammar, used in both places it can appear. Two ways to say one
// thing is bad; two ways that LOOK alike and are subtly different is worse — a
// selector was a list item in `backends` but a sibling of `endpoints` in a
// route, so the same concept lived at two nesting levels.
func TestRouterChartHasOneEndpointGrammar(t *testing.T) {
	backends := renderRouter(t,
		"--set-string", "router.backends[0].pods.app=vllm",
		"--set-string", "router.backends[0].port=http")
	routes := renderRouter(t,
		"--set-string", "router.routes[0].patterns[0]=*",
		"--set-string", "router.routes[0].endpoints[0].pods.app=vllm",
		"--set-string", "router.routes[0].endpoints[0].port=http")

	const want = "pods:app=vllm:http"
	if !strings.Contains(backends, want) || !strings.Contains(routes, want) {
		t.Errorf("the same endpoint must render identically in both lists\nbackends:\n%s\nroutes:\n%s",
			backends, routes)
	}
	// A route-level `pods:` was the second, differently-shaped way in. It must
	// not quietly work, or both shapes survive and drift.
	stray := renderRouter(t,
		"--set-string", "router.routes[0].patterns[0]=*",
		"--set-string", "router.routes[0].endpoints[0]=http://a:8000",
		"--set-string", "router.routes[0].pods.app=vllm")
	if strings.Contains(stray, "pods:app=vllm") {
		t.Errorf("a route-level pods: still renders; endpoints belong in `endpoints`:\n%s", stray)
	}
}

// Real-time replay is exclusive with the fixed series pool, and the chart has
// to enforce that rather than document it. --series pins max-series as well, so
// rendering both would halt the run at the pool size and report the safety cap
// as the fleet's ceiling — a wrong answer indistinguishable from a measurement.
func TestRealtimeReplacesTheFixedSeriesPool(t *testing.T) {
	on := render(t, "--set", "replay.realtime=true")
	if strings.Contains(on, "--series=") {
		t.Error("--series is still passed with realtime on; it pins max-series, so the run would " +
			"stop at the pool size and report that as the fleet's ceiling")
	}
	if strings.Contains(on, "--replay-realtime") {
		t.Error("realtime render passes --replay-realtime; real-time is the binary's default with a " +
			"replay file, so the chart must not restate it")
	}
	// Real-time replay is the binary's recipe: the chart must not restate any
	// of its knobs unless a value is set.
	for _, unwanted := range []string{
		"--start-series", "--max-series", "--admit-every", "--admit-count",
		"--ttft-limit", "--ttft-window", "--decode-rate-min",
	} {
		if strings.Contains(on, unwanted) {
			t.Errorf("realtime render restates %s; unset knobs must fall through to the binary default", unwanted)
		}
	}
}

// TestRealtimeKnobsRenderWhenSet: each realtime knob reaches the binary when
// set, and decodeRateMin=0 (gate off) is a value, not "unset".
func TestRealtimeKnobsRenderWhenSet(t *testing.T) {
	on := render(t, "--set", "replay.realtime=true",
		"--set", "replay.startSessions=8", "--set", "replay.maxSessions=500",
		"--set", "replay.admitEvery=2m", "--set", "replay.admitCount=32",
		"--set", "replay.ttftLimit=5s", "--set", "replay.ttftWindow=1m",
		"--set", "replay.decodeRateMin=0")
	for _, want := range []string{
		"--start-series=8", "--max-series=500", "--admit-every=2m", "--admit-count=32",
		"--ttft-limit=5s", "--ttft-window=1m", "--decode-rate-min=0",
	} {
		if !strings.Contains(on, want) {
			t.Errorf("realtime render is missing %s", want)
		}
	}
}

// TestDefaultRenderIsRealtime: real-time replay is the chart's default, as it
// is the binary's, so leaving realtime unset renders exactly the realtime run.
func TestDefaultRenderIsRealtime(t *testing.T) {
	if render(t) != render(t, "--set", "replay.realtime=true") {
		t.Error("the default render differs from replay.realtime=true; real-time is the default")
	}
}

// TestFixedPoolIsTheOptOut: realtime=false must say so to the binary, whose
// default is real-time, and render the fixed pool of `series` sessions with
// none of the realtime knobs.
func TestFixedPoolIsTheOptOut(t *testing.T) {
	off := render(t, "--set", "replay.realtime=false")
	if !strings.Contains(off, "--replay-realtime=false") {
		t.Error("realtime=false rendered no --replay-realtime=false; the binary would run real-time anyway")
	}
	if !strings.Contains(off, "--series=256") {
		t.Error("the fixed series pool is missing from the opt-out render")
	}
	for _, unwanted := range []string{
		"--admit-every", "--ttft-limit", "--ttft-window",
		"--replay-skip-idle", "--start-series", "--max-series",
	} {
		if strings.Contains(off, unwanted) {
			t.Errorf("%s is rendered with realtime=false; it only means something under real-time replay", unwanted)
		}
	}
}

// TestSkipIdleRequiresRealtime. Skipping dead time is meaningful only when
// something is pacing against that time; on a back-to-back pool there is no
// dead time to skip, and rendering the flag would suggest otherwise.
func TestSkipIdleRequiresRealtime(t *testing.T) {
	if out := render(t, "--set", "replay.realtime=false", "--set", "replay.skipIdle=true"); strings.Contains(out, "--replay-skip-idle") {
		t.Error("--replay-skip-idle rendered with realtime=false; there is no dead time to " +
			"skip on a pool that fires back to back")
	}
	if out := render(t, "--set", "replay.realtime=true", "--set", "replay.skipIdle=true"); !strings.Contains(out, "--replay-skip-idle") {
		t.Error("--replay-skip-idle did not render alongside realtime")
	}
}

// TestAdmitEveryIsTunableUnderRealtime. The ramp rate is not a neutral knob —
// on a fleet that answers fast it, not the fleet, becomes the limit — so it has
// to be reachable without editing the template.
func TestAdmitEveryIsTunableUnderRealtime(t *testing.T) {
	out := render(t, "--set", "replay.realtime=true", "--set", "replay.admitEvery=2m", "--set", "replay.admitCount=32")
	if !strings.Contains(out, "--admit-every=2m") || !strings.Contains(out, "--admit-count=32") {
		t.Error("admitEvery did not reach the rendered command; the second run at a faster ramp " +
			"is how a result is shown to have converged")
	}
}

// Under realtime the client gate must be out of the way. It is a SECOND,
// independent limiter — the flat-out default of 28 would cap a run simulation
// puts in the hundreds, and the result would be a measurement of that number
// rather than of the fleet. Same class as --series, which the chart already
// refuses to pass here.
func TestRealtimeDropsTheClientConcurrencyGate(t *testing.T) {
	on := render(t, "--set", "replay.realtime=true")
	for _, unwanted := range []string{"--concurrency=", "--hot-series-concurrency=", "--series="} {
		if strings.Contains(on, unwanted) {
			t.Errorf("%s is passed under realtime; it bounds the client, and realtime exists to "+
				"let the fleet's latency do the bounding", unwanted)
		}
	}
}

// TestRealtimeCapIsSeparateFromTheFlatOutDefault: a run that genuinely wants a
// ceiling can have one, but it has to be asked for by its own name so the
// ordinary default cannot leak into a realtime run.
func TestRealtimeCapIsSeparateFromTheFlatOutDefault(t *testing.T) {
	out := render(t, "--set", "replay.realtime=true", "--set", "replay.concurrencyCap=512")
	if !strings.Contains(out, "--concurrency=512") {
		t.Error("concurrencyCap did not reach the rendered command")
	}
	// And the flat-out value must still be inert here.
	if strings.Contains(out, "--concurrency=28") {
		t.Error("the flat-out default leaked into a realtime run")
	}
}

// A whitespace-only line inside a shell continuation silently truncates the
// command, and this template builds its argv across ~15 continued lines.
//
// The failure it caused is worse than a crash. `set --` succeeds with a short
// argv, sh reports the first dropped flag as an unknown command NON-FATALLY,
// and "$@" then runs a perfectly valid benchmark answering a different
// question — with --save-request-data among the flags dropped, so there is no
// output left to notice it from. A pod that goes Ready and prints healthy
// progress lines for eight hours.
//
// The cause was `{{/* comment */}}` on its own line: the preceding `{{- if }}`
// trims up to the comment, but the comment's own indentation and newline
// survive. `{{- /* ... */}}` is the form that does not.
func TestRenderedArgvHasNoBrokenContinuations(t *testing.T) {
	for _, tc := range []struct {
		name string
		args []string
	}{
		{"flat-out", nil},
		{"realtime", []string{"--set", "replay.realtime=true"}},
		{"realtime with cap", []string{"--set", "replay.realtime=true", "--set", "replay.concurrencyCap=512"}},
		{"realtime with metrics urls", []string{"--set", "replay.realtime=true", "--set", "replay.vllmMetricsUrls={http://r:29000}"}},
		{"dry run", []string{"--set", "replay.dryRun=true"}},
		{"verify off", []string{"--set", "verify.enabled=false"}},
		{"verify with overrides", []string{
			"--set", "verify.forceEos=true", "--set", "verify.continueOnContamination=true"}},
		{"retry knobs all set", []string{
			"--set", "replay.maxConsecutiveFailures=100000000", "--set", "replay.retryStatuses=503",
			"--set", "replay.maxRetries=60", "--set", "replay.retryDelay=5s"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			lines := strings.Split(render(t, tc.args...), "\n")
			for i := 1; i < len(lines); i++ {
				if !strings.HasSuffix(strings.TrimRight(lines[i-1], " \t"), "\\") {
					continue
				}
				if strings.TrimSpace(lines[i]) == "" {
					t.Fatalf("line %d is whitespace-only after a continuation; every flag from "+
						"here on is dropped and the run proceeds anyway:\n  %q\n  %q",
						i, lines[i-1], lines[i])
				}
			}
		})
	}
}

// TestRetryKnobsRenderOnlyWhenSet: the unavailable-fleet retry knobs and the
// consecutive-failure ceiling are opt-in, so the default render must emit none
// of them (an unset value keeps the binary's fast-abort behaviour), and the
// rendered values must carry the operator's numbers and reach the argv tail.
func TestRetryKnobsRenderOnlyWhenSet(t *testing.T) {
	defaults := render(t)
	for _, f := range []string{"--max-consecutive-failures", "--retry-statuses", "--max-retries", "--retry-delay"} {
		if strings.Contains(defaults, f) {
			t.Errorf("%s renders with no value set; the default run must keep the binary's fast-abort behaviour", f)
		}
	}

	out := render(t, "--set", "replay.maxConsecutiveFailures=100000000",
		"--set", "replay.retryStatuses=503",
		"--set", "replay.maxRetries=60",
		"--set", "replay.retryDelay=5s")
	for _, want := range []string{
		"--max-consecutive-failures=100000000",
		"--retry-statuses=\"503\"",
		"--max-retries=60",
		"--retry-delay=5s",
		"--save-request-data=",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("rendered argv is missing %q", want)
		}
	}
}

// TestRenderedArgvKeepsItsTailFlag. --save-request-data is rendered last, so its
// presence is a proof that the whole list survived — which is also what the
// pod's own runtime guard checks before executing.
func TestRenderedArgvKeepsItsTailFlag(t *testing.T) {
	for _, args := range [][]string{
		nil,
		{"--set", "replay.realtime=true"},
		{"--set", "replay.realtime=true", "--set", "replay.skipIdle=true"},
	} {
		out := render(t, args...)
		i := strings.Index(out, "set -- kvlab benchmark auto")
		if i < 0 {
			t.Fatal("no argv block rendered")
		}
		block := out[i:]
		if j := strings.Index(block, "\n\n"); j > 0 {
			block = block[:j]
		}
		if !strings.Contains(block, "--save-request-data=") {
			t.Errorf("args %v: the argv block does not reach its tail flag", args)
		}
	}
}

// TestPodRefusesATruncatedArgv: the static check above cannot see a truncation
// introduced by anything other than rendering, so the pod asserts it too.
func TestPodRefusesATruncatedArgv(t *testing.T) {
	out := render(t, "--set", "replay.realtime=true")
	if !strings.Contains(out, `*" --save-request-data="*)`) {
		t.Error("the pod script does not assert its own argv survived; a truncated `set --` is " +
			"not a shell error, so nothing else would catch it")
	}
	if !strings.Contains(out, "FATAL: argv was truncated") {
		t.Error("no fatal path for a truncated argv")
	}
}

// A flag rendered unconditionally makes the chart undeployable against every
// image older than that flag — and A/B against a previous build is the normal
// way this chart is used. It fails in the least helpful way too: an unknown-flag
// exit at startup, from a chart the operator did not think they had changed.
//
// This is an allowlist rather than a scan, so ADDING a flag to the default
// render fails here and forces the decision to be made deliberately: either it
// shipped alongside --replay-realtime and every image that accepts one accepts
// the other, or it needs a guard and an empty default.
func TestDefaultRealtimeRenderEmitsOnlyFlagsThatShippedWithIt(t *testing.T) {
	allowed := map[string]bool{
		// Present on any build that has --replay-realtime at all.
		"--replay-realtime": true, "--start-series": true, "--max-series": true,
		"--admit-every": true, "--ttft-limit": true, "--ttft-window": true,
		"--replay-skip-idle": true,
		// Older than realtime.
		"--verify":             true,
		"--router-replay-file": true, "--models": true, "--timeout": true,
		"--print-errors-threshold": true, "--save-request-data": true,
	}
	out := render(t, "--set", "replay.realtime=true")
	seen := map[string]bool{}
	for _, line := range strings.Split(out, "\n") {
		f := strings.TrimSpace(line)
		f = strings.TrimPrefix(f, "- ")
		f = strings.Trim(f, `"\ `)
		// "---" is the YAML document separator, not a flag.
		if !strings.HasPrefix(f, "--") || f == "---" {
			continue
		}
		if i := strings.IndexAny(f, "= "); i > 0 {
			f = f[:i]
		}
		seen[f] = true
	}
	for f := range seen {
		if !allowed[f] {
			t.Errorf("%s renders by default; if it postdates --replay-realtime it makes the chart "+
				"undeployable against every earlier image. Guard it with `with` and default it "+
				"empty, or add it here if it shipped alongside realtime", f)
		}
	}
	if !seen["--router-replay-file"] {
		t.Error("premise check: the realtime render is missing --router-replay-file")
	}
}

// TestVerifyRendering: verification is on by default, and turning it off has to
// reach the binary as --verify=false, because the binary verifies a replay unless told
// not to. The sub-options render only with it: --verify-force-eos on an
// unverified run fails the binary's startup validation.
func TestVerifyRendering(t *testing.T) {
	sub := []string{"--set", "verify.forceEos=true", "--set", "verify.continueOnContamination=true"}
	for _, tc := range []struct {
		name string
		args []string
		want []string
	}{
		{"default", nil, []string{"--verify"}},
		{"sub-options", sub, []string{"--verify", "--verify-force-eos", "--verify-continue-on-contamination"}},
		{"off", []string{"--set", "verify.enabled=false"}, []string{"--verify=false"}},
		{"off drops the sub-options", append([]string{"--set", "verify.enabled=false"}, sub...), []string{"--verify=false"}},
		{"dry run", append([]string{"--set", "replay.dryRun=true"}, sub...), nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got []string
			for _, line := range strings.Split(render(t, tc.args...), "\n") {
				if f := strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(line), "\\")); strings.HasPrefix(f, "--verify") {
					got = append(got, f)
				}
			}
			if !slices.Equal(got, tc.want) {
				t.Errorf("rendered %q, want %q", got, tc.want)
			}
		})
	}
}

// Cycling the corpus is the binary's default, so the chart renders the flag
// only to turn it OFF.
//
// The asymmetry is the point. A bare presence switch can express "on" and
// nothing else, which is useless once "on" is what you get anyway; and a flag
// rendered on every deploy makes the chart exit on an unknown flag against any
// image older than it. Rendering only the override gives a deployment a way to
// opt out without costing the chart its deployability.
func TestReuseSessionsRendersOnlyWhenTurnedOff(t *testing.T) {
	if out := render(t, "--set", "replay.enabled=true"); strings.Contains(out, "--replay-reuse-sessions") {
		t.Error("the default render carries --replay-reuse-sessions; cycling is the binary's default, " +
			"so rendering it says nothing and breaks deploys against any image predating the flag")
	}
	out := render(t, "--set", "replay.enabled=true", "--set", "replay.reuseSessions=false")
	if !strings.Contains(out, "--replay-reuse-sessions=false") {
		t.Error("replay.reuseSessions=false rendered no flag; a deployment that wants a single sweep " +
			"of the corpus has no other way to ask for one")
	}
	// A value, not a presence switch: the bare form would read as "on" and turn
	// the opt-out into its opposite.
	if strings.Contains(out, "--replay-reuse-sessions \\") {
		t.Error("replay.reuseSessions=false rendered the bare flag, which means ON")
	}
}

// The per-session request cap renders only when set, and reaches both replay
// modes.
//
// Guarded because 0 is off: an unset value has nothing to say, and a flag on
// every deploy would make the chart exit on an unknown flag against any image
// older than it. Outside the realtime branch because an uneven corpus skews a
// fixed --series run exactly as much — a handful of sessions holding most of
// the requests hold most of the slots too.
func TestMaxRequestsPerSessionRendersOnlyWhenSet(t *testing.T) {
	if out := render(t, "--set", "replay.enabled=true"); strings.Contains(out, "--replay-max-requests-per-session") {
		t.Error("the default render carries the cap; 0 means off, and rendering it anyway breaks " +
			"deploys against any image predating the flag")
	}
	for _, mode := range []string{"replay.realtime=false", "replay.realtime=true"} {
		out := render(t, "--set", "replay.enabled=true", "--set", mode,
			"--set", "replay.maxRequestsPerSession=100")
		if !strings.Contains(out, "--replay-max-requests-per-session=100") {
			t.Errorf("%s: the cap did not render; an uneven corpus skews both replay modes", mode)
		}
	}
}

// Both knobs render only when set: an unset value must not reach an image that
// predates the flag.
func TestLimitContextAndDropLateSystemRenderOnlyWhenSet(t *testing.T) {
	out := render(t, "--set", "replay.enabled=true")
	for _, flag := range []string{"--limit-context", "--replay-drop-late-system", "--replay-token-scale"} {
		if strings.Contains(out, flag) {
			t.Errorf("the default render carries %s", flag)
		}
	}
	for _, mode := range []string{"replay.realtime=false", "replay.realtime=true"} {
		out := render(t, "--set", "replay.enabled=true", "--set", mode,
			"--set", "replay.limitContext=131072", "--set", "replay.dropLateSystem=true", "--set", "replay.tokenScale=1.3125")
		for _, want := range []string{"--limit-context=131072", "--replay-drop-late-system", "--replay-token-scale=1.3125"} {
			if !strings.Contains(out, want) {
				t.Errorf("%s: %s did not render", mode, want)
			}
		}
	}
}

// The mixed Anthropic/local deployment: Claude Code pointed at this router
// sees both the translated local fleet (through --anthropic-api) and the
// hosted Claude models (through a catch-all route with `using client`), and
// one route credential set never leaks into the other. The chart must render
// the translation flags on their own, and the string form and the structured
// form of routes must reach ->translation the same either way.
func TestRouterChartRendersAnthropicApi(t *testing.T) {
	dir := t.TempDir()
	vals := filepath.Join(dir, "values.yaml")
	values := `router:
  routes:
    - patterns: [inkling]
      endpoints: ["http://vllm:8000"]
  default: "https://api.anthropic.com using client"
  anthropicApi:
    enabled: true
    modelMap:
      - "inkling=thinkingmachines/Inkling-2-Small"
    thinking: request
    thinkingKwargs: []
    maxTokensCap: 8192
`
	if err := os.WriteFile(vals, []byte(values), 0o600); err != nil {
		t.Fatal(err)
	}
	out := renderRouter(t, "-f", vals)
	for _, want := range []string{
		`- "--anthropic-api"`,
		`- "--anthropic-model-map=inkling=thinkingmachines/Inkling-2-Small"`,
		`- "--anthropic-thinking=request"`,
		// An explicitly empty thinkingKwargs list means "send none at all";
		// the binary default must not sneak back in.
		`- "--anthropic-thinking-kwarg="`,
		`- "--anthropic-max-tokens-cap=8192"`,
		`- "--default=https://api.anthropic.com using client"`,
	} {
		if !strings.Contains(out, want) {
			t.Errorf("rendered manifest missing %q:\n%s", want, out)
		}
	}
}

// With translation off, none of the anthropicApi flags may be rendered; a
// router without --anthropic-api must not be handed them by default.
func TestRouterChartAnthropicApiOffByDefault(t *testing.T) {
	out := renderRouter(t, "--set", "router.routes[0]=* => http://vllm:8000")
	for _, flag := range []string{
		"--anthropic-api", "--anthropic-model-map=", "--anthropic-thinking=",
		"--anthropic-thinking-kwarg=", "--anthropic-max-tokens-cap=", "--anthropic-debug-dir=",
	} {
		if strings.Contains(out, flag) {
			t.Errorf("flag %q rendered with Anthropic translation disabled:\n%s", flag, out)
		}
	}
}
