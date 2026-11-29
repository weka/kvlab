# Dead-series capture and repro

A `--verify` verdict says a response was corrupt. It does not say where the
fault is. If the KV the server read is bad, the fault comes back when the same
prompt is sent again to the same warm cache, and it goes away on a fresh cache.
If the fault is in the model, it comes back on any cache, an HBM-only server
included. To tell the two apart you need the exact request bytes, the backend
that served the request, and the bad response. kvlab keeps all three and can
send the request again.

## Capture

Capture is on whenever a request dump is on: `--dump-garbage` (the default
under `--verify`), `--dump-dir` or `--dump-miss-dir`. Without a dump it does
nothing. It covers router replay and keeps:

- **every CROSS_CONTAMINATION hit**, at the moment it happens;
- with `--repro-capture=garbage` (the default), **every garbage-flagged
  response**, at the moment it happens, whether or not its instance recovers
  afterwards. One U+FFFD anywhere in the response is enough:
  `classifyGarbage` counts U+FFFD runes, and a response is garbage when its
  U+FFFD, NUL or C0-control count is above zero. The exception is a prompt
  that itself carries U+FFFD. Then a U+FFFD in the response may be the model
  echoing its input, so it is not counted as garbage. kvlab's own content
  builders cut the corpus on rune boundaries and load it as valid UTF-8, so
  their prompts never carry U+FFFD; the rule is a safety net for prompts that
  do. The summary counts these requests
  on its own line ("U+FFFD echoed from the prompt"), and the repro signature
  marks such a response `echoed_replacement`. NUL and control runes still
  count either way. A lone U+FFFD at character 0
  followed by normal text gets the `mid_response` verdict; a response that is
  nothing but U+FFFD gets `tail_babble`;
- **every dead instance**, in either mode, using the two shapes the verify
  summary already counts. For back-to-back garbage, both corrupt responses are
  kept, plus later consecutive ones. For a presence miss with no correct recite
  to the end of the session ("never recovering a miss"), the first and last
  responses of that tail are kept. `--repro-capture=dead` keeps only these, plus
  contamination.

Each kept request is written to `<dump dir>/repro/s<series>-<instance>-t<turn>/`:

| file | content |
|---|---|
| `request.json` | the request body bytes exactly as sent |
| `response.raw` | the response bytes as received (SSE framing included) |
| `response.merged.txt` | the readable merge the verdict was scored on |
| `meta.json` | series, session, instance, turn, `x_request_id`, reason, method, URL, path and non-secret headers, `backend_url`, timestamps, TTFT, status, the classifier signature and verdict, the reference markers, usage (prompt, cached, output tokens, vLLM KV details), and the first 3 content deltas with their raw event line and text bytes in hex |

`backend_url` is the upstream the kvlab router reports in `X-Kvlab-Backend`. It
is empty when the request went straight to a server. When the run ends,
`meta.json` gains `recovered` and `later_classified_turns`. `recovered` is true
when a clean, garbage-checked response of the same instance came later;
`recovered=false` with `later_classified_turns` 0 means the instance had no
later response.

A candidate is a garbage or missed response that may yet belong to a dead
instance. Candidates are spooled to a private temporary directory and deleted
as soon as their instance recovers. In dead mode, a run with only transient
faults leaves no `repro/`. At most `--repro-max` (50) requests are kept per run,
and at most 3 per instance (contamination is exempt from the per-instance
limit).

## Auto-repro

After the load ends, and before the summary, every kept request is sent again
`--repro-repeat` times (3). The requests go one at a time, to `backend_url`
when the router reported one whose path matches what was sent, otherwise to
the URL the request was first sent to. None of this counts against `--timeout`.
Each repeat is classified by the benchmark's own classifier:

- `reproduces`: the same signature. For garbage, the same verdict class
  (`mid_response`, `tail_babble`, ...). For a miss, the same markers missing.
  For contamination, the same foreign markers again.
- `clean`: no fault.
- `differs`: some other fault.

Each repeat records its cached tokens, so you can see whether it really hit the
cache. It also records the first 3 content deltas. On OpenAI-compatible servers
each repeat asks for `logprobs` with `return_tokens_as_token_ids`, and records
the token ids and token bytes. If the server rejects those fields with a 4xx,
the request is sent again without them; `--repro-token-ids=false` turns them
off. The per-attempt files are `repro-<k>.json`, `repro-<k>.response.raw` and
`repro-<k>.response.merged.txt` in the entry directory. `repro.json` holds the
entry's result and `repro/summary.json` the run's. The summary prints:

```
 Dead-series repro  : 3 captured, 3 reproducible (same signature >=1/3), 0 clean on all 3, cross-contamination 0
                      0 of the 3 recovered later in the run
   s001-i1-t001  garbage      garbage  died  same=3 clean=0 differs=0 err=0  cached 1200/1500 1200/1500 1200/1500
   ...
   summary          : <dump dir>/repro/summary.json
```

`--repro-repeat=0` keeps the requests but does not send them again.

## `kvlab debug resend`

Sends requests again by hand, outside the benchmark machinery, strictly one
request at a time:

```
kvlab debug resend [--url <endpoint>] [--repeat N] [--salt] [--out dir] \
    [--api-key K] [--api-type T] [--timeout 10m] [--token-ids=false] \
    <repro entry dirs | request files>...
```

- Inputs are repro entry directories, or request body files. A `--dump-dir`
  style `<base>.request.json` is read together with its `<base>.meta.json`
  when that file exists.
- `--url` takes a full URL, or a bare `http://host:port` to which the recorded
  path is appended. Without it, a repro entry goes to its recorded backend
  (or URL). Point `--url` at the same server, at a fresh deployment, or at an
  HBM-only server.
- The recorded body is sent unchanged, sampling parameters included.
- `--salt` adds a fresh nonce line at the start of the first text the server
  tokenizes (OpenAI: the first message; Anthropic: the system prompt, or else
  the first message). The nonce differs on every attempt, so no cache on the
  server can serve the prompt. The cached-token column shows whether that held.
- Each attempt writes `attempt-<k>.json`, `attempt-<k>.response.raw` and
  `attempt-<k>.response.merged.txt` to `--out/<input>/`, or by default to
  `resend-<UTC stamp>` beside the input.
- It prints a verdict table (`INPUT`, `#`, `VERDICT`, `KIND`, `GARBAGE`,
  `FIRST_BAD` rune offset, `CACHED/PROMPT`, `TTFT_MS`, `FIRST_DELTA_HEX`,
  `SALT`), then one `reproduces | clean | differs` line per input.

For the GLM-5.3-Flash pattern (a single U+FFFD at character 0 on warm
140-230k prompts), read `FIRST_DELTA_HEX`. `efbfbd` means the first token
decoded to U+FFFD. The token bytes in `attempt-<k>.json` show what the server
actually produced.
