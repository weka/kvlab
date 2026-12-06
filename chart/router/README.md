# kvlab-router

Helm chart that deploys `kvlab router serve` — the model-aware HTTP reverse
proxy for LLM traffic. Uses the replay-less `kvlab-router` image: the same
binary as `kvlab`, built without the embedded replay corpora, which keeps a
router pull small. `chart_test.go` guards that — pointing this chart back at the
benchmark image adds gigabytes to every pull.

## Quick install

```bash
helm upgrade --install kvlab-router ./chart/router \
  -n default \
  --set ingress.enabled=true \
  --set domain=kvlab-router.example.com \
  --set 'router.default=https://api.anthropic.com using client'
```

`using client` forwards the CALLER's key to Anthropic. Without it the router
sends no credential at all — the safe default, since a route that says nothing
must not leak a user's key to an internal backend — and every request comes back
401. A pool the ROUTER authenticates to says `using /path/to/mounted/secret`
instead; see `secretMounts` in `values.yaml`.

`ingress.className` defaults to empty so the cluster's default IngressClass
picks up the resource. Set it explicitly if you need a non-default controller:

```bash
  --set ingress.className=nginx
```

## Anthropic Messages clients (Claude Code) with a local model

The chart renders the binary's `--anthropic-api` translation mode, which makes
POST /v1/messages and /v1/messages/count_tokens translate to the fleet's
/v1/chat/completions and back — so Claude Code uses an OpenAI-only fleet,
streaming and tools included.

A Messages request whose model matches NO `modelMap` rule is a native Anthropic
model: it is forwarded UNTRANSLATED to its route, with the caller's key if
its route says `using client`. So one router serves both a translated local
model and the hosted Claude models, and /v1/models merges the two.

```yaml
router:
  anthropicApi:
    enabled: true
    modelMap:
      - "inkling=thinkingmachines/Inkling-2-Small"
    thinkingKwargs: ["thinking"]   # [] sends nothing at all
    thinking: request
    maxTokensCap: 0
  routes:
    - patterns: [inkling]
      endpoints: ["http://vllm:8000"]
  default: "https://api.anthropic.com using client"
```

Every `claude-*` model then goes to Anthropic on the CALLER's key, `inkling`
goes to the local fleet translated, and `GET /v1/models` lists both. A caller
with no key of their own pointed at this router can use the local model by
naming it; they need an Anthropic key for anything else. The merged listing
follows Anthropic's `has_more`/`last_id` pagination.

## Multi-route example

Routes use the syntax `<pattern> => <upstream>[ as <model>]`. Pattern is
comma-separated case-insensitive substrings of the model name, or `*` for
catch-all. First matching rule wins.

```bash
helm upgrade --install kvlab-router ./chart/router \
  -n default \
  --set ingress.enabled=true \
  --set domain=kvlab-router.example.com \
  --set 'router.routes[0]=claude => https://api.anthropic.com using client' \
  --set 'router.routes[1]=gpt,openai => https://api.openai.com using client' \
  --set 'router.default=https://api.anthropic.com using client'
```

When the `--set` form gets unwieldy, write a values file and pass `-f`:

```bash
helm upgrade --install kvlab-router ./chart/router \
  -n default \
  -f my-router-values.yaml
```

## Capture to PVC

```bash
helm upgrade --install kvlab-router ./chart/router \
  -n default \
  --set router.capture=redacted \
  --set datastore.sharedPvc.enabled=true
```

Captures land in `/data/router/capture/<mode>/` on the PVC and survive pod
restarts. Pair with `kvlab router analyze` for offline analytics.

## Values

Key values (see `values.yaml` for the full list):

| Key | Default | Purpose |
|---|---|---|
| `imageRepository` | `quay.io/weka.io/kvlab-router` | Replay-less router image |
| `imageTag` | `""` (falls back to `.Chart.AppVersion`) | Pin to a specific build |
| `replicaCount` | `1` | Cache-affinity state is per-pod and unshared; see `values.yaml` before scaling |
| `resources.requests` | `cpu: 4`, `memory: 8Gi` | Scheduling floor — lower it for a small or test cluster |
| `resources.limits` | `{}` (unset) | Deliberately empty; a default limit breaks requests-only overrides |
| `service.targetPort` | `25201` | Container listen port (`--listen`) |
| `router.noCostRouting` | `false` | Route with the affinity ladder instead of the default cost routing. Required by `router.prefillSplit.enabled`, `router.signals.softNodeConcurrency`, `router.signals.transientFallbackThreshold` and a non-default `router.signals.splitGuard`; without it the router refuses to start |
| `router.routes` | `[]` | Repeated `--route` flags |
| `router.default` | `""` | Catch-all `--default` flag |
| `router.anthropicApi.enabled` | `false` | Serve the Messages API by translating to chat completions (`--anthropic-api`) |
| `router.anthropicApi.modelMap` | `[]` | `'<pattern>=<model>'` rules to translate; everything else is forwarded untranslated |
| `router.capture` | `""` | `""`, `"raw"`, or `"redacted"` |
| `ingress.enabled` | `false` | Expose externally |
| `ingress.className` | `""` | Leave empty to use the cluster default |
| `domain` | `""` | Ingress hostname (required when `ingress.enabled`) |
| `datastore.sharedPvc.enabled` | `false` | Mount a PVC at `/data` for capture output |
