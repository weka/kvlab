package benchmark

import (
	"encoding/json"
	"os/exec"
	"strings"
	"testing"
	"time"
)

// tierWant is what one arm's band must draw as.
type tierWant struct {
	Tier  string `json:"tier"`
	Label string `json:"label"`
	Color string `json:"color"`
}

// derivedBand returns the canonical band an engine books one raw source
// label under, so the pins below start from the engine's own metric labels.
func derivedBand(t *testing.T, e cacheEngine, source string) string {
	t.Helper()
	for band, v := range e.Derive(map[string]float64{source: 1, sglangPromptTokensKey: 1}) {
		if v == 1 && band != "compute" {
			return band
		}
	}
	t.Fatalf("%s: no band carries source %q", e.Name, source)
	return ""
}

// TestCacheTierPins pins source -> tier -> label/colour for every engine and
// connector the reports compare.
func TestCacheTierPins(t *testing.T) {
	cases := []struct {
		name   string
		engine cacheEngine
		source string // the engine's own metric label
		arm    string
		want   tierWant
	}{
		{"vLLM compute", vllmEngine, "local_compute", "pd-weka", tierWant{"compute", "compute", "#c0504d"}},
		{"vLLM GPU prefix cache", vllmEngine, "local_cache_hit", "pd-weka", tierWant{"gpu", "hbm", "#756a99"}},
		{"vLLM GPU prefix cache, mooncake arm", vllmEngine, "local_cache_hit", "agg-mooncake", tierWant{"gpu", "hbm", "#756a99"}},
		{"vLLM weka", vllmEngine, "external_kv_transfer", "pd-weka", tierWant{"weka", "weka", "#7C03EC"}},
		{"vLLM weka, campaign alias", vllmEngine, "external_kv_transfer", "v41flash-h200-2xtp4-weka-rdma", tierWant{"weka", "weka", "#7C03EC"}},
		{"vLLM weka, file name", vllmEngine, "external_kv_transfer", "dynamic_http___h_8000_v1_type_openai_vllm_alias_agg-weka", tierWant{"weka", "weka", "#7C03EC"}},
		{"vLLM Mooncake", vllmEngine, "external_kv_transfer", "agg-mooncake", tierWant{"mooncake", "Mooncake", "#8ad6de"}},
		{"vLLM Mooncake, P/D", vllmEngine, "external_kv_transfer", "pd-mooncake", tierWant{"mooncake", "Mooncake", "#8ad6de"}},
		{"vLLM DRAM offload", vllmEngine, "external_kv_transfer", "vllm-dram", tierWant{"dram", "DRAM", "#4fb3bf"}},
		{"vLLM unnamed connector", vllmEngine, "external_kv_transfer", "baseline", tierWant{"external", "external connector", "#E8A33D"}},
		{"vLLM spec host is not the connector", vllmEngine, "external_kv_transfer", "dynamic_http___weka-router_8000_v1_alias_baseline", tierWant{"external", "external connector", "#E8A33D"}},
		{"sglang device", sglangEngine, "device", "sglang-kimi-k3-weka", tierWant{"gpu", "hbm", "#756a99"}},
		{"sglang host", sglangEngine, "host", "sglang-kimi-k3-weka", tierWant{"dram", "DRAM", "#4fb3bf"}},
		{"sglang storage", sglangEngine, "storage", "sglang-kimi-k3-weka", tierWant{"storage", "storage", "#7C03EC"}},
	}
	for _, c := range cases {
		band := "compute"
		if c.source != "local_compute" {
			band = derivedBand(t, c.engine, c.source)
		}
		tier := seriesBandTiers(c.arm, []string{band})[band]
		style := cacheTiers[tier]
		if got := (tierWant{tier, style.Label, style.Color}); got != c.want {
			t.Errorf("%s: band %q of arm %q draws as %+v, want %+v", c.name, band, c.arm, got, c.want)
		}
	}
	for _, k := range cacheTierOrder {
		if _, ok := cacheTiers[k]; !ok {
			t.Errorf("tier %q is ordered but has no style", k)
		}
	}
	if len(cacheTierOrder) != len(cacheTiers) {
		t.Errorf("%d tiers styled, %d ordered", len(cacheTiers), len(cacheTierOrder))
	}
}

// TestVLLMLocalHitsReadAsGPU: a vLLM sample on disk that books local cache
// hits under host (and the legacy per-engine shape) reads back as gpu; an
// sglang host band stays host.
func TestVLLMLocalHitsReadAsGPU(t *testing.T) {
	v := cacheMetricsSample{Engine: "vllm", Bands: map[string]int64{"compute": 1, "host": 7, "external": 2}}
	v.canonicalizeVLLMLocal()
	if v.Bands["gpu"] != 7 || len(v.Bands) != 3 {
		t.Errorf("vllm bands = %v, want host moved to gpu", v.Bands)
	}
	s := cacheMetricsSample{Engine: "sglang", Bands: map[string]int64{"gpu": 1, "host": 7}}
	s.canonicalizeVLLMLocal()
	if s.Bands["host"] != 7 || s.Bands["gpu"] != 1 {
		t.Errorf("sglang bands changed: %v", s.Bands)
	}
	if got := (legacyVLLMMetricsSample{Sources: legacyVLLMSourceCounters{LocalCache: 5}}).toUnified().Bands["gpu"]; got != 5 {
		t.Errorf("legacy vllm local_cache -> gpu = %d, want 5", got)
	}
}

// TestTemplatesDrawTiersThroughOneLookup: every chart that draws a band
// resolves its style through bandStyle / bandTierKey, in both templates, and
// nothing else names a band colour.
func TestTemplatesDrawTiersThroughOneLookup(t *testing.T) {
	viz := vizTemplate.Tree.Root.String()
	for _, src := range []struct{ name, body string }{{"report", viz}, {"public export", publicReportTemplateHTML}} {
		if !strings.Contains(src.body, "const CACHE_TIERS = ") {
			t.Errorf("%s: no CACHE_TIERS table", src.name)
		}
		for _, stale := range []string{"MIX_BAND_STYLE", "MIX_LEGEND_ORDER", "hostEngine", "MIX_EXTERNAL_COLOR", "MIX_HOST_COLOR"} {
			if strings.Contains(src.body, stale) {
				t.Errorf("%s still uses %s", src.name, stale)
			}
		}
	}
	for _, want := range []string{
		"const style = bandStyle(s, b.n);",    // Metrics band and tooltip
		"seriesTiers(DATA).forEach(",          // Metrics legend
		"mixTok[mixCat(s, bd.n)][b]",          // 3D fill
		"MIX_CAT_COLOR[c] = CACHE_TIERS[c].",  // 3D fill colours and labels
		"per[i].color = rgb(seriesColors[i])", // 3D lines use the series colours
		"[CACHE_TIERS.weka.color, ",           // series ramps lead with the tier colour
	} {
		if !strings.Contains(viz, want) {
			t.Errorf("report template missing %q", want)
		}
	}
	for _, want := range []string{"const style = bandStyle(s, b.n);", "const style = bandStyle(mixHover.band.s, b.n);"} {
		if !strings.Contains(publicReportTemplateHTML, want) {
			t.Errorf("public template missing %q", want)
		}
	}
}

// TestReportChartsDrawTiersJS renders a five-arm report (vLLM weka, Mooncake,
// DRAM offload and unnamed connector, plus sglang) under node and checks, per
// arm, the colours the Metrics band fills, the tooltip labels, the legend and
// the 3D fill's tier lookup; then that the public export carries the same
// tiers.
func TestReportChartsDrawTiersJS(t *testing.T) {
	nodeBin, err := exec.LookPath("node")
	if err != nil {
		t.Skip("node not installed")
	}
	dir := t.TempDir()
	base := time.Date(2026, 11, 30, 9, 0, 0, 0, time.UTC)
	for _, alias := range []string{"pd-weka", "agg-mooncake", "vllm-dram", "baseline", "hbm"} {
		rec, smp := benchFixtureData(alias, base) // vLLM, local hits on disk as "host"
		writeMixedJSONL(t, dir, alias, rec, smp)
	}
	rec, smp := sglangBenchFixtureData("sglang-k3-weka", base)
	writeMixedJSONL(t, dir, "sglang-k3-weka", rec, smp)
	script := generateInteractiveScript(t, dir, 4)

	want := map[string]map[string]tierWant{
		"pd-weka":        {"compute": {"compute", "compute", "#c0504d"}, "gpu": {"gpu", "hbm", "#756a99"}, "external": {"weka", "weka", "#7C03EC"}},
		"agg-mooncake":   {"compute": {"compute", "compute", "#c0504d"}, "gpu": {"gpu", "hbm", "#756a99"}, "external": {"mooncake", "Mooncake", "#8ad6de"}},
		"vllm-dram":      {"compute": {"compute", "compute", "#c0504d"}, "gpu": {"gpu", "hbm", "#756a99"}, "external": {"dram", "DRAM", "#4fb3bf"}},
		"baseline":       {"compute": {"compute", "compute", "#c0504d"}, "gpu": {"gpu", "hbm", "#756a99"}, "external": {"external", "external connector", "#E8A33D"}},
		"hbm":            {"compute": {"compute", "compute", "#c0504d"}, "gpu": {"gpu", "hbm", "#756a99"}, "external": {"external", "external connector", "#E8A33D"}},
		"sglang-k3-weka": {"compute": {"compute", "compute", "#c0504d"}, "gpu": {"gpu", "hbm", "#756a99"}, "host": {"dram", "DRAM", "#4fb3bf"}, "storage": {"storage", "storage", "#7C03EC"}},
	}
	wantJSON, err := json.Marshal(want)
	if err != nil {
		t.Fatal(err)
	}
	// The chart canvas records the colour of every rect it fills.
	prelude := `
let __fills = [];
__el("chart").getContext = () => {
  const st = {};
  return new Proxy(st, {
    get(t, prop) {
      if (prop === "fillRect") return () => { __fills.push(st.fillStyle); };
      if (prop === "measureText") return () => ({ width: 10 });
      if (prop in st) return st[prop];
      if (typeof prop === "string") return () => undefined;
      return undefined;
    },
    set(t, prop, v) { st[prop] = v; return true; }
  });
};
`
	probe := `
function assert(ok, msg) { if (!ok) throw new Error(msg); }
const WANT = ` + string(wantJSON) + `;
assert(DATA.length === 6, "six arms, got " + DATA.length);
// Series colours, shared by the Metrics lines, the 3D lines and the public
// export: the first arm of a tier class is drawn in its tier's colour.
const ARM_COLOR = { "pd-weka": "#7C03EC", "agg-mooncake": "#8ad6de", "vllm-dram": "#4fb3bf", "hbm": "#756a99" };
Object.keys(ARM_COLOR).forEach(n => {
  const i = DATA.findIndex(s => s.name === n);
  assert(i >= 0 && seriesColors[i] === ARM_COLOR[n], n + ": series colour " + seriesColors[i] + ", want " + ARM_COLOR[n]);
});
assert(seriesColors[DATA.findIndex(s => s.name === "sglang-k3-weka")] !== "#7C03EC", "a second weka arm takes the next tint");
document.getElementById("showCacheMix").checked = true;
viewTMin = -1e9; viewTMax = 1e9;
DATA.forEach((s, si) => {
  const w = WANT[s.name];
  assert(w, "unexpected arm " + s.name);
  assert(JSON.stringify(Object.keys(w).sort()) === JSON.stringify((s.bandOrder || []).slice().sort()),
    s.name + ": bands " + JSON.stringify(s.bandOrder));
  // Metrics band: only this arm visible, the fills are its tiers' colours.
  hiddenSeries = new Set(DATA.map((_, i) => i).filter(i => i !== si));
  __fills = []; draw();
  Object.keys(w).forEach(n => {
    assert(__fills.includes(w[n].color), s.name + ": band " + n + " never filled " + w[n].color + " (fills " + JSON.stringify([...new Set(__fills)]) + ")");
    // Tooltip names the tier.
    assert(bandStyle(s, n).label === w[n].label && bandStyle(s, n).color === w[n].color,
      s.name + ": " + n + " styled " + JSON.stringify(bandStyle(s, n)));
    // 3D fill: same tier, colour and label.
    const k = V3.tiers.of(s, n);
    assert(k === w[n].tier, s.name + ": 3D puts " + n + " in " + k);
    assert(V3.tiers.color[k] === w[n].color && V3.tiers.label[k] === w[n].label, s.name + ": 3D style of " + k);
  });
  const tip = mixTooltipHTML(s, s.mix[s.mix.length - 1].t0);
  Object.keys(w).forEach(n => { if (n !== "compute") assert(tip.includes(w[n].label + ":"), s.name + ": tooltip lacks " + w[n].label + ": " + tip); });
  ["external connector:", "host:"].forEach(bad => {
    if (!Object.values(w).some(x => x.label + ":" === bad)) assert(!tip.includes(bad), s.name + ": tooltip says " + bad);
  });
});
hiddenSeries = new Set();
const legend = Object.values(__elements).map(e => e.innerHTML || "").find(h => h.includes("Cache Mix")) || "";
["hbm", "weka", "Mooncake", "DRAM", "storage", "external connector", "compute"].forEach(l =>
  assert(legend.includes("</span>" + l + " "), "legend lacks " + l + ": " + legend));
assert(!legend.includes("</span>host "), "legend says host: " + legend);
assert(JSON.stringify(V3.tiers.cats) === JSON.stringify(["compute", "gpu", "dram", "mooncake", "storage", "weka", "external"]),
  "3D tiers " + JSON.stringify(V3.tiers.cats));
console.log("ALL_OK");
`
	runNodeProbe(t, nodeBin, dir, "cache_tiers", prelude+script, probe)

	// The public export ships each arm's tiers with its bands.
	pub := buildPublicExport(t, script, 60000)
	for arm, bands := range want {
		tiers := map[string]string{}
		for n, w := range bands {
			tiers[n] = w.Tier
		}
		b, _ := json.Marshal(tiers)
		if !strings.Contains(pub, `"name":"`+arm+`"`) || !strings.Contains(pub, `"bandTiers":`+string(b)) {
			t.Errorf("public export lacks %s's bandTiers %s", arm, b)
		}
	}
}
