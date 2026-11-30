package benchmark

// Cache tiers: what the report draws for a cache-source band.
//
// A band (canonicalBandOrder) says which counter a token was booked under;
// a tier says where the token actually came from, and so which colour and
// label it gets. The two differ only for the connector band: vLLM books every
// KV-connector hit as external_kv_transfer whether the connector is weka,
// Mooncake or the CPU offload connector, and nothing in the engine's metrics
// or the request data names the connector. The arm's name is the one place
// it is recorded (an arm is named for what it runs: "pd-weka",
// "agg-mooncake", "vllm-dram"), the same signal the report already colours
// series by (classifyAlias in the report template). A name that names no
// known connector keeps the generic "external connector" tier rather than a
// guess.
//
// Every chart that draws tiers — the Metrics cache-mix band, its tooltip and
// legend, the public export's band and tooltip, and the 3D fill — looks a
// band up through the series' bandTiers and this one table (cacheTierStyleJS),
// so the charts cannot disagree about a tier's colour or name.

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
)

// cacheTier is one tier's report style.
type cacheTier struct {
	Label string  `json:"label"`
	Color string  `json:"color"`
	Alpha float64 `json:"alpha"`
}

// Fill alphas: the muted tiers stay translucent so the latency lines read
// first; the connector/storage tiers are each arm's one vivid class and render
// near-opaque.
const (
	tierAlphaMuted = 0.78
	tierAlphaVivid = 0.95
)

// cacheTierOrder is the stacking and legend order, cheapest source last.
var cacheTierOrder = []string{"compute", "gpu", "dram", "mooncake", "storage", "weka", "external"}

// cacheTiers styles every tier. Colours follow the arm palette of the tier's
// class: weka the brand purple, DRAM the dram arm's muted cyan; compute is the
// report's muted red (not the #FF6B6B error red). sglang's storage tier
// shares weka's purple, being the weka L3 in our deployments; Mooncake, a
// DRAM pool of its own, takes a lighter cyan so it never reads as weka nor as
// a node's own DRAM. The generic connector tier is amber: an unattributed
// connector must not borrow any known tier's colour.
var cacheTiers = map[string]cacheTier{
	"compute":  {Label: "compute", Color: "#c0504d", Alpha: tierAlphaMuted},
	"gpu":      {Label: "GPU memory", Color: "#756a99", Alpha: tierAlphaMuted},
	"dram":     {Label: "DRAM", Color: "#4fb3bf", Alpha: tierAlphaMuted},
	"mooncake": {Label: "Mooncake", Color: "#8ad6de", Alpha: tierAlphaVivid},
	"storage":  {Label: "storage", Color: "#7C03EC", Alpha: tierAlphaVivid},
	"weka":     {Label: "weka", Color: "#7C03EC", Alpha: tierAlphaVivid},
	"external": {Label: "external connector", Color: "#E8A33D", Alpha: tierAlphaVivid},
}

// Connector classes an arm name can carry. Tokens are matched the way the
// report's classifyAlias matches them, anywhere in a campaign alias
// ("v41flash-h200-2xtp4-weka-rdma-...").
var (
	armMooncakeRe = regexp.MustCompile(`mooncake`)
	armWekaRe     = regexp.MustCompile(`^weka|(?:^|[-_])(?:weka|gds)(?:$|[-_])`)
	armDRAMRe     = regexp.MustCompile(`(?:^|[-_])(?:simple|s)?dram\d*(?:$|[-_])`)
	armAliasRe    = regexp.MustCompile(`(?i)alias[_=]([a-zA-Z0-9_-]+)`)
)

// armConnector names the KV connector an arm ran, from its series name:
// "weka", "mooncake", "dram" (the CPU offload connector), or "" when the name
// names none. A file-derived series name is reduced to its alias= value
// first, as the report's getAlias does, so a host name in the model spec can
// never pass for the connector.
func armConnector(name string) string {
	a := strings.ToLower(name)
	if m := armAliasRe.FindStringSubmatch(name); m != nil {
		a = strings.ToLower(m[1])
	}
	switch {
	case armMooncakeRe.MatchString(a):
		return "mooncake"
	case armWekaRe.MatchString(a):
		return "weka"
	case armDRAMRe.MatchString(a):
		return "dram"
	}
	return ""
}

// bandTier maps a canonical band of an arm running connector onto its tier:
// gpu is the GPU prefix/radix cache (vLLM's local cache hits, sglang's
// device), host is sglang's HiCache L2 in CPU DRAM, storage is sglang's L3,
// and external is whichever connector the arm ran.
func bandTier(band, connector string) string {
	switch band {
	case "compute", "gpu", "storage":
		return band
	case "host":
		return "dram"
	case "external":
		if connector != "" {
			return connector
		}
		return "external"
	}
	return "compute"
}

// seriesBandTiers resolves each of a series' bands to its tier, for the
// report's per-series bandTiers. nil when the series has no bands.
func seriesBandTiers(name string, bandOrder []string) map[string]string {
	if len(bandOrder) == 0 {
		return nil
	}
	conn := armConnector(name)
	out := make(map[string]string, len(bandOrder))
	for _, b := range bandOrder {
		out[b] = bandTier(b, conn)
	}
	return out
}

// mixBandStyleJS is the cache-tier style block both report templates embed
// (visualize.go's vizTemplate and visualize_public.go's public export),
// generated from cacheTiers so neither can carry its own copy.
//
// bandStyle(s, n) is the one lookup every tier-drawing chart uses: series s's
// band n through s.bandTiers to its CACHE_TIERS entry. A band a series has no
// tier for draws as compute under its own name, visibly unattributed.
var mixBandStyleJS = func() string {
	tiers, err := json.Marshal(cacheTiers)
	if err != nil {
		panic(err)
	}
	order, err := json.Marshal(cacheTierOrder)
	if err != nil {
		panic(err)
	}
	return fmt.Sprintf(`const CACHE_TIERS = %s;
const CACHE_TIER_ORDER = %s;
const MIX_COMPUTE_COLOR = CACHE_TIERS.compute.color;
const MIX_FILL_ALPHA = CACHE_TIERS.compute.alpha;
const ADT_LINE_COLOR = "#F2F2EB";
const MIX_BAND_H = 64;
function bandTierKey(s, n) {
  return (s && s.bandTiers && s.bandTiers[n]) || "";
}
function bandStyle(s, n) {
  return CACHE_TIERS[bandTierKey(s, n)] || { color: MIX_COMPUTE_COLOR, label: n, alpha: MIX_FILL_ALPHA };
}
// seriesTiers lists, in CACHE_TIER_ORDER, the tiers any of the given series
// draws: what a legend shows.
function seriesTiers(series) {
  const present = new Set();
  (series || []).forEach(s => (s.bandOrder || []).forEach(n => { const k = bandTierKey(s, n); if (k) present.add(k); }));
  return CACHE_TIER_ORDER.filter(k => present.has(k));
}
`, tiers, order)
}()
