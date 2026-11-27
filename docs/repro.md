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
- **every dead instance**, using the two shapes the verify summary already
  counts. For back-to-back garbage, both corrupt responses are kept, plus later
  consecutive ones. For a presence miss with no correct recite to the end of
  the session ("never recovering a miss"), the first and last responses of
  that tail are kept.

Each kept request is written to `<dump dir>/repro/s<series>-<instance>-t<turn>/`:

| file | content |
|---|---|
| `request.json` | the request body bytes exactly as sent |
| `response.raw` | the response bytes as received (SSE framing included) |
| `response.merged.txt` | the readable merge the verdict was scored on |
| `meta.json` | series, session, instance, turn, `x_request_id`, reason, method, URL, path and non-secret headers, `backend_url`, timestamps, TTFT, status, the classifier signature and verdict, the reference markers, usage (prompt, cached, output tokens, vLLM KV details), and the first 3 content deltas with their raw event line and text bytes in hex |

`backend_url` is the upstream the kvlab router reports in `X-Kvlab-Backend`. It
is empty when the request went straight to a server.

A candidate is a garbage or missed response that may yet belong to a dead
instance. Candidates are spooled to a private temporary directory and deleted
as soon as their instance recovers, so a run with only transient faults leaves
no `repro/`. At most `--repro-max` (20) requests are kept per run, and at most
3 per instance (contamination is exempt from the per-instance limit).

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
   s001-i1-t001  garbage_run  garbage  same=3 clean=0 differs=0 err=0  cached 1200/1500 1200/1500 1200/1500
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
