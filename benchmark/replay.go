package benchmark

import (
	"fmt"
	"os"
	"time"
)

// recordReplayRequest records one finished request of any mode: cold-start tracking, implicit cache detection, per-request JSONL write,
// completion stream update, and atomic counter bumps.
func recordReplayRequest(
	cfg AutoBenchmarkConfig,
	st *autoState,
	rdw *requestDataWriter,
	metrics RequestMetrics,
	isCold bool,
	coldStartTTFT *time.Duration,
) {
	// Feed the admission governor. TimeToFirstToken already includes backoff —
	// see RequestMetrics — so nothing is added here; doing so would count the
	// wait twice.
	//
	// A request that never produced a token still waited, and the gate has to
	// see that wait.
	//
	// Skipping it was wrong in the direction that matters: --ttft-limit is an
	// SLO, and a caller who waited 40s — ten in the router, thirty backing off —
	// and then got a 429 has had the SLO violated more thoroughly than one served
	// slowly. Excluding those made the gate blindest to the worst outcomes and
	// admit hardest exactly as the fleet stopped answering. On the arm that
	// exposed this, 76% of failures were 429s after 210s, and the gate saw none
	// of them.
	//
	// Observing zero would be the opposite error, dragging the mean down. What
	// the caller actually experienced is the elapsed time, so that is what goes
	// in.
	if st.ttft != nil {
		switch {
		case metrics.TimeToFirstToken > 0:
			st.ttft.Observe(time.Now(), metrics.TimeToFirstToken)
		case metrics.Error != nil && metrics.TotalResponseTime > 0:
			st.ttft.Observe(time.Now(), metrics.TotalResponseTime)
		}
	}

	if cfg.PrintResponses {
		st.printMu.Lock()
		ttftStr := formatDur(metrics.TimeToFirstToken)
		if metrics.Error != nil {
			fmt.Printf("\n\u2501\u2501\u2501 [%s] s%d t%d TTFT:%s ERROR: %v \u2501\u2501\u2501\n",
				shortModelName(cfg.Model), metrics.SeriesNum, metrics.CycleNum, ttftStr, metrics.Error)
		} else {
			fmt.Printf("\n\u2501\u2501\u2501 [%s] s%d t%d TTFT:%s total:%s in:%d out:%d \u2501\u2501\u2501\n%s\n",
				shortModelName(cfg.Model), metrics.SeriesNum, metrics.CycleNum, ttftStr,
				formatDur(metrics.TotalResponseTime),
				metrics.UsageData.InputTokens.Count, metrics.UsageData.OutputTokens.Count,
				metrics.Response)
		}
		st.printMu.Unlock()
	}

	if isCold && metrics.Error == nil {
		st.coldStartTTFTCount.Add(1)
		if metrics.TimeToFirstToken > 0 {
			*coldStartTTFT = metrics.TimeToFirstToken
			st.earlyColdMu.Lock()
			if len(st.earlyColdTTFTs) < maxEarlyCold {
				st.earlyColdTTFTs = append(st.earlyColdTTFTs, metrics.TimeToFirstToken)
			}
			st.earlyColdMu.Unlock()
		}
	}

	isErr := metrics.Error != nil
	explicitCache := metrics.UsageData.CachedTokens.Count > 0

	// See autoState.sawResponseEver/sawUsageEver's doc: only a request that
	// actually completed counts as evidence either way — a run that got no
	// responses at all has a different, already-surfaced problem.
	if !isErr && !metrics.Skipped {
		st.sawResponseEver.Store(true)
		if metrics.UsageObserved {
			st.sawUsageEver.Store(true)
		}
	}

	// UUID validation tallies (--verify only). metrics.ExpectedUUIDs
	// is nil/empty for every request when the feature is off (default), so this
	// block — and the val* counters it touches — is fully inert then.
	uuidExpectedCount := len(metrics.ExpectedUUIDs)
	uuidFoundCount := 0
	for _, found := range metrics.UUIDFound {
		if found {
			uuidFoundCount++
		}
	}
	uuidLeakedCount := len(metrics.LeakedUUIDs)
	if metrics.ReciteBudgetShort {
		st.valBudgetShortReqs.Add(1)
	}
	st.volume.observe(&metrics)
	if metrics.EchoedReplacement > 0 {
		st.valEchoedReplacementReqs.Add(1)
	}
	if metrics.ResponseGarbage {
		st.valGarbageReqs.Add(1)
		switch metrics.GarbageVerdict {
		case "post_eos":
			st.valGarbagePostEOS.Add(1)
		case "tail_babble":
			st.valGarbageTail.Add(1)
		case "guid_babble":
			st.valGarbageGuidBabble.Add(1)
		default:
			st.valGarbageMidResponse.Add(1)
		}
	}
	// The same two facts, kept in this series' own order rather than summed
	// into the run's totals: corruption twice in a row, and a miss nothing
	// after it recovers from, are shapes a per-request count cannot hold.
	// This runs on the series' goroutine, which issues its turns in sequence,
	// so the order observed here is the order they were served in.
	st.valInstances.observe(metrics.SeriesGUID, metrics.SeriesNum, metrics.CycleNum,
		metrics.GarbageChecked, metrics.ResponseGarbage,
		uuidExpectedCount > 0, uuidFoundCount < uuidExpectedCount)
	st.repro.observe(&metrics, uuidExpectedCount > 0, uuidFoundCount < uuidExpectedCount)
	if metrics.ReplyCorrected {
		st.repliesCorrected.Add(1)
	}
	if metrics.LeakChecked {
		// Counted separately from valReqs: every completed response is scanned
		// for leaks, but ids are due only where the budget has room for one.
		st.valLeakCheckedReqs.Add(1)
		if uuidLeakedCount > 0 {
			st.valCrossContamUUIDs.Add(int64(uuidLeakedCount))
			st.valCrossContamReqs.Add(1)
		}
	}
	if uuidExpectedCount > 0 {
		st.valByContext.observe(&metrics)
		st.valReqs.Add(1)
		st.valUUIDChecks.Add(int64(uuidExpectedCount))
		st.valUUIDFound.Add(int64(uuidFoundCount))
		if metrics.ExactMatch {
			st.valExactMatchReqs.Add(1)
		}
		if missCount := uuidExpectedCount - uuidFoundCount; missCount > 0 {
			st.valPresenceMissUUIDs.Add(int64(missCount))
			st.valPresenceMissReqs.Add(1)
			st.valMissSubstituted.Add(int64(metrics.MissSubstituted))
			st.valMissAbsent.Add(int64(metrics.MissAbsent))
		}
	}

	earlyColdBaseline := st.earlyColdStartTTFT()

	st.mu.Lock()
	curConc := st.concurrency
	st.mu.Unlock()
	if curConc < 1 {
		curConc = 1
	}
	recentColdBaseline := st.stream.RecentColdTTFT(curConc)
	if recentColdBaseline == 0 {
		recentColdBaseline = *coldStartTTFT
	}

	// What `cache=%` in the progress line is, and what it is NOT.
	//
	// This infers a cache hit from a first token arriving faster than the recent
	// cold baseline. It is a CALLER-EXPERIENCE heuristic and not a cache
	// measurement, and the two diverge badly on agentic traffic: sampled against
	// the servers' own usage on a live arm, 55% of requests it called misses had
	// a non-zero cached_tokens. Partial prefix hits are the reason — a request
	// that reuses 90k of a 100k prompt still pays real prefill, so it is slow by
	// this test and cached by the server's.
	//
	// Since TTFT now includes 429 backoff, it reads stricter still on a
	// saturated fleet. That is intended: a fleet that made the caller queue did
	// not serve them from cache in any sense they experienced.
	//
	// The cache MEASUREMENTS are token-denominated and untouched by any of this:
	// `scached`/`in` from the servers' reported cached_tokens, and the router's
	// aggregated vllm:prompt_tokens_by_source_total. Quote those. A reader
	// seeing both will assume they measure the same thing; they do not.
	var implicitCache bool
	if recentColdBaseline > 0 {
		hitThresh := time.Duration(float64(recentColdBaseline) * cfg.TTFTHitThreshold)
		implicitCache = !isCold && metrics.TimeToFirstToken > 0 &&
			metrics.TimeToFirstToken <= hitThresh
	}

	ttftDegraded := earlyColdBaseline > 0 && metrics.TimeToFirstToken > 0 &&
		metrics.TimeToFirstToken >= earlyColdBaseline*time.Duration(cfg.TTFTDegradationFactor)
	if ttftDegraded {
		st.ttftDegradedCount.Add(1)
	}

	// The SERVER'S OWN ANSWER WINS wherever it exists.
	//
	// It did not. cacheHit was the TTFT heuristic alone, and explicitCache was
	// recorded in a separate column that nothing consulted — so a request the
	// server said reused 90k of a 100k prompt was written down as a miss because
	// its first token was not fast. Sampled on a live arm, 55% of the requests
	// called misses had a non-zero cached_tokens. The heuristic exists for
	// servers that report no usage at all; where usage exists it is a guess
	// standing in front of a fact.
	//
	// And a hit is not really a boolean. The server reports HOW MANY tokens it
	// reused, and a partial prefix hit — the normal case on agentic traffic — is
	// neither a hit nor a miss. cacheHitRatio carries that; the boolean is kept
	// only because the progress line and the report have always had one. Where
	// the heuristic is all there is, a hit implies the whole prompt, so the ratio
	// is 1.
	usageReported := metrics.UsageData.InputTokens.Count+metrics.UsageData.CachedTokens.Count > 0
	cacheHitRatio := 0.0
	if usageReported {
		cacheHitRatio = float64(metrics.UsageData.CachedTokens.Count) /
			float64(metrics.UsageData.InputTokens.Count+metrics.UsageData.CachedTokens.Count)
	}
	cacheHit := explicitCache
	if !usageReported {
		cacheHit = !isCold && !ttftDegraded && implicitCache
		if cacheHit {
			cacheHitRatio = 1
		}
	}
	if cacheHit && metrics.TimeToFirstToken > 0 {
		st.earlyHitMu.Lock()
		if len(st.earlyHitTTFTs) < maxEarlyHit {
			st.earlyHitTTFTs = append(st.earlyHitTTFTs, metrics.TimeToFirstToken)
		}
		st.earlyHitMu.Unlock()
	}
	serverCacheConfirmed := explicitCache

	if !isErr {
		st.sglangTiers.add(metrics.CachedDetails, metrics.UsageData.InputTokens.Count)
	}

	if rdw != nil || st.live != nil {
		reqEnd := time.Now()
		reqStart := reqEnd.Add(-metrics.TotalResponseTime)
		errMsg := ""
		if metrics.Error != nil {
			errMsg = metrics.Error.Error()
		}
		rec := requestDataRecord{
			StartTime:            reqStart,
			EndTime:              reqEnd,
			TTFT:                 float64(metrics.TimeToFirstToken.Milliseconds()),
			ResponseMs:           float64(metrics.TotalResponseTime.Milliseconds()),
			Model:                cfg.Model,
			SeriesGUID:           metrics.SeriesGUID,
			XRequestID:           metrics.XRequestID,
			SeriesNum:            metrics.SeriesNum,
			RequestNum:           metrics.RequestNum,
			Slot:                 slotNum(metrics.Slot),
			SessionRun:           sessionRun(metrics.Slot),
			ThinkPauseMs:         metrics.ThinkPause.Milliseconds(),
			Retries429:           metrics.Retries429,
			RetryWaitMs:          metrics.RetryWait.Milliseconds(),
			RetriesStatus:        metrics.RetriesStatus,
			RetryStatusWaitMs:    metrics.RetryStatusWait.Milliseconds(),
			ReadyMs:              unixMilliOrZero(metrics.ReadyAt),
			SentMs:               unixMilliOrZero(metrics.SentAt),
			SlotHot:              metrics.Slot.Hot,
			Turn:                 metrics.CycleNum,
			CacheHit:             cacheHit,
			CacheHitRatio:        cacheHitRatio,
			ServerCacheConfirmed: serverCacheConfirmed,
			IsColdStart:          isCold,
			InputTokens:          metrics.UsageData.InputTokens.Count,
			OutputTokens:         metrics.UsageData.OutputTokens.Count,
			CachedTokens:         metrics.UsageData.CachedTokens.Count,
			IsError:              isErr,
			ErrorMessage:         errMsg,
			ErrorKind:            errorKindOf(metrics.Error),
			IsEmpty:              metrics.IsEmpty,
			LocalCacheRatio:      metrics.LocalCacheRatio,
			UUIDExpected:         uuidExpectedCount,
			UUIDFound:            uuidFoundCount,
			UUIDLeaked:           uuidLeakedCount,
			UUIDExactMatch:       metrics.ExactMatch,
			ReplyCorrected:       metrics.ReplyCorrected,
		}
		rec.applyVolume(&metrics)
		rec.applyKV(&metrics)
		// Raw detail lists only on a miss or a leak: every row would carry data
		// that matters only when something's wrong.
		if uuidFoundCount < uuidExpectedCount || uuidLeakedCount > 0 {
			rec.ExpectedUUIDsRaw = metrics.ExpectedUUIDs
			rec.FoundMask = metrics.UUIDFound
			rec.LeakedUUIDsRaw = metrics.LeakedUUIDs
			rec.MissSubstituted, rec.MissAbsent = metrics.MissSubstituted, metrics.MissAbsent
			rec.StrayMarkers = metrics.MissStrays
		}
		if rdw != nil {
			if writeErr := rdw.write(rec); writeErr != nil {
				fmt.Fprintf(os.Stderr, "warning: failed to write request data: %v\n", writeErr)
			}
		}
		st.live.complete(metrics.live, rec)
	}

	st.stream.Add(completionRecord{
		completedAt:          time.Now(),
		ttft:                 metrics.TimeToFirstToken,
		isError:              isErr,
		isColdStart:          isCold,
		cacheHit:             cacheHit,
		serverCacheConfirmed: serverCacheConfirmed,
		inputTokens:          metrics.UsageData.InputTokens.Count,
		outputTokens:         metrics.UsageData.OutputTokens.Count,
		cachedTokens:         metrics.UsageData.CachedTokens.Count,
		localCacheRatio:      metrics.LocalCacheRatio,
	})

	if !isErr {
		st.datasetTracker.Update(metrics.SeriesNum,
			int64(metrics.UsageData.InputTokens.Count+metrics.UsageData.CachedTokens.Count))
	}

	st.totalCompleted.Add(1)
	st.totalRetries429.Add(int64(metrics.Retries429))
	st.totalRetryWaitNs.Add(int64(metrics.RetryWait))
	st.totalRetriesStatus.Add(int64(metrics.RetriesStatus))
	st.totalRetryStatusWaitNs.Add(int64(metrics.RetryStatusWait))
	if isErr {
		st.totalErrors.Add(1)
		st.errorKinds.add(errorKindOf(metrics.Error))
		st.consecutiveFailures.Add(1)
		if cfg.PrintErrorsThreshold > 0 {
			nowNs := time.Now().UnixNano()
			last := st.lastErrorPrintNs.Load()
			if nowNs-last >= int64(cfg.PrintErrorsThreshold) &&
				st.lastErrorPrintNs.CompareAndSwap(last, nowNs) {
				fmt.Fprintf(os.Stderr, "[%s] s%d t%d error: %v\n",
					shortModelName(cfg.Model), metrics.SeriesNum, metrics.CycleNum, metrics.Error)
			}
		}
	} else {
		st.consecutiveFailures.Store(0)
	}
}

// unixMilliOrZero is t in unix milliseconds, or 0 for the zero time.
func unixMilliOrZero(t time.Time) int64 {
	if t.IsZero() {
		return 0
	}
	return t.UnixMilli()
}
