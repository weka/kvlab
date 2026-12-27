package benchmark

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"sync"
)

const (
	// modelFactorSessions is how many sessions, spread evenly over the file,
	// bytes per token are measured on.
	modelFactorSessions = 200
	// modelFactorMinTokens leaves out prompts whose fixed parts weigh much, and
	// modelFactorMinInstances models seen too rarely to tell.
	modelFactorMinTokens    = 20_000
	modelFactorMinInstances = 10
	// modelFactorTolerance is how far from the others a model has to be to get
	// a factor. Equal sizes let sessions of different models share a system
	// prompt, and content varies by about this much within one model.
	modelFactorTolerance = 0.10
	modelFactorReaders   = 4
)

// replayModelFactors measures how the captured models of a replay file differ
// in bytes per token, and returns the content scale of each that stands out,
// relative to the rest: a tokenizer that packs more bytes into a token makes a
// prompt of the same tokens larger in bytes, and one scale for all would send
// it with too many tokens.
//
// It depends on the file alone, so a seed and a scale still reproduce a run. A
// file without an index has no factors.
func replayModelFactors(path string) (map[string]float64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	idx, err := readReplayIndex(f)
	if err != nil || idx == nil {
		return nil, err
	}
	n := len(idx.Sessions)
	picks := min(n, modelFactorSessions)
	density := map[string][]float64{}
	var mu sync.Mutex
	var wg sync.WaitGroup
	var firstErr error
	for w := range modelFactorReaders {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := w; i < picks; i += modelFactorReaders {
				e := idx.Sessions[i*n/picks]
				var sess RouterReplaySession
				err := json.NewDecoder(io.NewSectionReader(f, e.Offset, e.Length)).Decode(&sess)
				mu.Lock()
				if err != nil && firstErr == nil {
					firstErr = fmt.Errorf("session %s: %w", e.SessionID, err)
				}
				for _, inst := range sess.Instances {
					if model, d, ok := capturedDensity(inst.Requests); ok {
						density[model] = append(density[model], d)
					}
				}
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}
	return modelFactors(density), nil
}

// capturedDensity is what an instance's largest prompt gives for the model the
// instance is sized for.
func capturedDensity(reqs []RouterReplayRequest) (model string, density float64, ok bool) {
	if len(reqs) == 0 {
		return "", 0, false
	}
	r := slices.MaxFunc(reqs, func(a, b RouterReplayRequest) int { return a.InputTokens - b.InputTokens })
	if r.InputTokens < modelFactorMinTokens || r.Model != reqs[0].Model {
		return "", 0, false
	}
	var size int
	for _, b := range effectiveSystemBlocks(r.SystemBlocks) {
		size += b.Bytes
	}
	if r.Tools != nil {
		size += r.Tools.Bytes
	}
	for _, m := range r.Messages {
		size += messageBudget(m, replaySizing{})
	}
	return r.Model, float64(size) / float64(r.InputTokens), size > 0
}

// modelFactors compares each model's median density with the median of them
// all. Medians, because a few prompts hold content no text size accounts for,
// such as images.
func modelFactors(density map[string][]float64) map[string]float64 {
	median := func(v []float64) float64 {
		slices.Sort(v)
		return v[len(v)/2]
	}
	var all []float64
	for _, v := range density {
		all = append(all, v...)
	}
	out := map[string]float64{}
	for model, v := range density {
		if len(v) < modelFactorMinInstances {
			continue
		}
		if f := math.Round(100*median(all)/median(v)) / 100; math.Abs(f-1) > modelFactorTolerance {
			out[model] = f
		}
	}
	return out
}

// sizeByFirstModel has every request of an instance sized for the model of its
// first one. The capture can switch models in mid-conversation, and the prefix
// has to keep its size when it does.
func sizeByFirstModel(sess *RouterReplaySession) {
	for i := range sess.Instances {
		reqs := sess.Instances[i].Requests
		for j := range reqs {
			reqs[j].sizeModel = reqs[0].Model
		}
	}
}

// forModel is z with the factor of the model req is sized for.
func (z replaySizing) forModel(req RouterReplayRequest, factors map[string]float64) replaySizing {
	model := req.sizeModel
	if model == "" {
		model = req.Model
	}
	if f := factors[model]; f > 0 && z.Scale > 0 {
		z.Scale, z.ModelFactor = z.Scale*f, f
	}
	return z
}
