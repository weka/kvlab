package benchmark

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/weka/kvlab/config"
)

// ResendConfig is `kvlab debug resend`: kept requests sent again by hand,
// strictly one at a time, outside the benchmark machinery.
type ResendConfig struct {
	// URL is the endpoint. A bare base (no path) gets the recorded path, or
	// the API's default one; empty means the recorded backend (else URL) of a
	// repro entry.
	URL string
	// Repeat is how many times each input is sent (default 1).
	Repeat int
	// Salt prepends a fresh nonce line to the first tokenized text of every
	// attempt, so no cache on the server can serve any of the prompt.
	Salt bool
	// OutDir receives one directory per input; default beside each input.
	OutDir string
	// APIKey overrides the configured provider key.
	APIKey string
	// APIType (anthropic | openai | ...) is needed only for a bare request
	// file whose URL does not say: a path ending in /messages is Anthropic.
	APIType  string
	Timeout  time.Duration
	TokenIDs bool
	Inputs   []string
	Out      io.Writer
}

// resendInput is one loaded input.
type resendInput struct {
	name    string
	srcDir  string
	body    []byte
	meta    reproMeta
	hasMeta bool
	orig    reproSignature
}

// loadResendInput reads a repro entry directory (request.json + meta.json),
// or a request body file, with the --dump-dir style "<base>.meta.json"
// beside it when there is one.
func loadResendInput(path string) (resendInput, error) {
	in := resendInput{name: filepath.Base(path), orig: reproSignature{FirstBadRune: -1}}
	fi, err := os.Stat(path)
	if err != nil {
		return in, err
	}
	reqPath := path
	if fi.IsDir() {
		in.srcDir = path
		reqPath = filepath.Join(path, "request.json")
	} else {
		in.srcDir = filepath.Dir(path)
		if filepath.Base(path) == "request.json" {
			in.name = filepath.Base(in.srcDir)
		}
	}
	if in.body, err = os.ReadFile(reqPath); err != nil {
		return in, err
	}
	if b, err := os.ReadFile(filepath.Join(filepath.Dir(reqPath), "meta.json")); err == nil && filepath.Base(reqPath) == "request.json" {
		if err := json.Unmarshal(b, &in.meta); err != nil {
			return in, fmt.Errorf("%s: meta.json: %w", path, err)
		}
		in.hasMeta, in.orig = true, in.meta.Signature
		return in, nil
	}
	if base, ok := strings.CutSuffix(reqPath, ".request.json"); ok {
		if b, err := os.ReadFile(base + ".meta.json"); err == nil {
			var dm dumpMeta
			if json.Unmarshal(b, &dm) == nil {
				in.name = filepath.Base(base)
				in.meta.URL, in.meta.Series, in.meta.Instance, in.meta.Turn = dm.URL, dm.Series, dm.Instance, dm.Turn
				in.meta.Ref = reproRef{Expected: dm.Expected}
				for _, l := range dm.Leaked {
					in.meta.Ref.Leaked = append(in.meta.Ref.Leaked, leakedMarker(l))
				}
				in.orig = dumpMetaSignature(dm)
				in.hasMeta = true
			}
		}
	}
	var probe struct {
		Stream bool `json:"stream"`
	}
	if json.Unmarshal(in.body, &probe) == nil {
		in.meta.Stream = probe.Stream
	}
	return in, nil
}

// dumpMetaSignature is a --dump-dir exchange's verdict, as recorded.
func dumpMetaSignature(dm dumpMeta) reproSignature {
	s := reproSignature{Kind: reproKindClean, FirstBadRune: -1, GarbageVerdict: dm.GarbageVerdict}
	for i, u := range dm.Expected {
		if i < len(dm.Found) && !dm.Found[i] {
			s.Missing = append(s.Missing, u)
		}
	}
	for _, l := range dm.Leaked {
		s.Leaked = append(s.Leaked, leakedMarker(l))
	}
	switch {
	case len(s.Leaked) > 0:
		s.Kind = reproKindContamination
	case dm.Garbage:
		s.Kind = reproKindGarbage
	case len(s.Missing) > 0:
		s.Kind = reproKindMiss
	}
	return s
}

// resolveResendTarget picks the URL and API type for one input.
func resolveResendTarget(cfg ResendConfig, in resendInput) (target, apiType string, err error) {
	apiType = cfg.APIType
	if apiType == "" {
		apiType = in.meta.APIType
	}
	target = cfg.URL
	if target == "" {
		if !in.hasMeta || (in.meta.URL == "" && in.meta.Backend == "") {
			return "", "", fmt.Errorf("%s: no --url and no recorded endpoint", in.name)
		}
		target = reproTarget(in.meta)
	}
	u, err := url.Parse(target)
	if err != nil || u.Host == "" {
		return "", "", fmt.Errorf("--url %q: not an absolute URL", target)
	}
	if apiType == "" {
		apiType = "openai"
		if strings.HasSuffix(u.Path, "/messages") || strings.HasSuffix(in.meta.Path, "/messages") {
			apiType = "anthropic"
		}
	}
	if u.Path == "" || u.Path == "/" {
		p := in.meta.Path
		if p == "" {
			p = "/v1/chat/completions"
			if apiType == "anthropic" {
				p = "/v1/messages"
			}
		}
		u.Path = p
	}
	return u.String(), apiType, nil
}

// RunResend sends every input cfg.Repeat times, one request at a time, saves
// each attempt's raw and merged response, and prints a verdict table.
func RunResend(ctx context.Context, cfg ResendConfig) error {
	if len(cfg.Inputs) == 0 {
		return fmt.Errorf("no inputs: pass repro entry directories or request files")
	}
	if cfg.Repeat <= 0 {
		cfg.Repeat = 1
	}
	if cfg.Out == nil {
		cfg.Out = os.Stdout
	}
	key := cfg.APIKey
	inputs := make([]resendInput, 0, len(cfg.Inputs))
	for _, p := range cfg.Inputs {
		in, err := loadResendInput(p)
		if err != nil {
			return err
		}
		inputs = append(inputs, in)
	}
	stamp := time.Now().UTC().Format("20060102T150405Z")
	tw := tabwriter.NewWriter(cfg.Out, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "INPUT\t#\tVERDICT\tKIND\tGARBAGE\tFIRST_BAD\tCACHED/PROMPT\tTTFT_MS\tFIRST_DELTA_HEX\tSALT")
	type tally struct{ same, clean, differs, errs int }
	totals := make([]tally, len(inputs))
	for i, in := range inputs {
		target, apiType, err := resolveResendTarget(cfg, in)
		if err != nil {
			return err
		}
		if key == "" {
			keys := config.GetAPIKeys()
			key = keys.OpenAI
			if apiType == "anthropic" {
				key = keys.Anthropic
			}
			if key == "" {
				key = "dummy-key"
			}
		}
		out := filepath.Join(in.srcDir, "resend-"+stamp)
		if in.srcDir != "" && !strings.EqualFold(filepath.Base(in.srcDir), in.name) {
			out = filepath.Join(in.srcDir, in.name+".resend-"+stamp)
		}
		if cfg.OutDir != "" {
			out = filepath.Join(cfg.OutDir, in.name)
		}
		rs := newResender(key, cfg.Timeout, cfg.TokenIDs)
		origLabel := in.orig.Kind
		if !in.hasMeta {
			origLabel = "unknown"
		}
		fmt.Fprintf(cfg.Out, "[resend] %s -> %s (%s, stream=%v, original %s)\n", in.name, target, apiType, in.meta.Stream, origLabel)
		for k := 1; k <= cfg.Repeat; k++ {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			body, salt := in.body, ""
			if cfg.Salt {
				salt = resendNonce()
				if body, err = saltBody(in.body, apiType, salt); err != nil {
					return fmt.Errorf("%s: %w", in.name, err)
				}
			}
			a := rs.send(ctx, target, apiType, in.meta.Headers, body, in.meta.Stream)
			a.N, a.Salt = k, salt
			ref := in.meta.Ref
			ref.PromptReplacement = ref.PromptReplacement || promptHasReplacement(body)
			a.judge(in.orig, ref)
			if !in.hasMeta && a.Verdict == reproDiffers {
				// No original to compare with: say what came back.
				a.Verdict = a.Signature.Kind
			}
			a.save(out, fmt.Sprintf("attempt-%d", k))
			switch a.Verdict {
			case reproReproduces:
				totals[i].same++
			case reproClean:
				totals[i].clean++
			case reproError:
				totals[i].errs++
			default:
				totals[i].differs++
			}
			firstHex := ""
			if len(a.FirstDeltas) > 0 {
				firstHex = a.FirstDeltas[0].TextHex
				if len(firstHex) > 24 {
					firstHex = firstHex[:24] + "…"
				}
			}
			fb := "-"
			if a.Signature.FirstBadRune >= 0 {
				fb = fmt.Sprintf("%d", a.Signature.FirstBadRune)
			}
			saltCol := "-"
			if salt != "" {
				saltCol = "yes"
			}
			fmt.Fprintf(tw, "%s\t%d\t%s\t%s\t%s\t%s\t%d/%d\t%d\t%s\t%s\n", in.name, k, a.Verdict, a.Signature.Kind,
				orDash(a.Signature.GarbageVerdict), fb, a.Usage.CachedTokens, a.Usage.PromptTokens, a.TTFTMillis, orDash(firstHex), saltCol)
		}
		fmt.Fprintf(cfg.Out, "[resend] %s: attempts saved in %s\n", in.name, out)
	}
	tw.Flush()
	fmt.Fprintln(cfg.Out)
	for i, in := range inputs {
		t := totals[i]
		v := reproClean
		switch {
		case t.same > 0:
			v = reproReproduces
		case t.differs > 0:
			v = reproDiffers
		case t.errs == cfg.Repeat:
			v = reproError
		}
		fmt.Fprintf(cfg.Out, "%-40s %-10s same=%d clean=%d differs=%d err=%d of %d\n", in.name, v, t.same, t.clean, t.differs, t.errs, cfg.Repeat)
	}
	return nil
}

func orDash(s string) string {
	if s == "" {
		return "-"
	}
	return s
}
