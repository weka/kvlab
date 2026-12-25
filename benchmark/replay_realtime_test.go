package benchmark

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
)

func TestAdmissionAddsBatchesOnlyAtTicksAndClampsToCap(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		cfg := AutoBenchmarkConfig{StartSeries: 1, MaxSeries: 70, AdmitCount: 32, AdmitEvery: 2 * time.Minute}
		var admitted atomic.Int64
		var capped atomic.Bool
		go admitSeries(ctx, cfg, newTTFTWindow(0), nil, func(n int) {
			if want := int(admitted.Add(1)) + 1; n != want {
				t.Errorf("series index = %d, want %d", n, want)
			}
		}, func() { capped.Store(true) }, nil)
		synctest.Wait()
		time.Sleep(2*time.Minute - time.Nanosecond)
		synctest.Wait()
		if int(admitted.Load()) != 0 {
			t.Fatal("series admitted before the first interval elapsed")
		}
		time.Sleep(time.Nanosecond)
		synctest.Wait()
		for tick, want := range []int{32, 64, 69} {
			if tick > 0 {
				time.Sleep(2 * time.Minute)
				synctest.Wait()
			}
			if int(admitted.Load()) != want {
				t.Fatalf("tick %d: admitted %d, want %d", tick+1, int(admitted.Load()), want)
			}
		}
		time.Sleep(2 * time.Minute)
		synctest.Wait()
		if !capped.Load() || int(admitted.Load()) != 69 {
			t.Fatal("admission did not stop at the series cap")
		}
	})
}

func TestAdmissionDefaultAddsOnePerTick(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		cfg := AutoBenchmarkConfig{StartSeries: 1, AdmitEvery: time.Second}
		var count atomic.Int64
		go admitSeries(ctx, cfg, newTTFTWindow(0), nil, func(int) { count.Add(1) }, func() {}, nil)
		synctest.Wait()
		time.Sleep(3 * time.Second)
		synctest.Wait()
		if count.Load() != 3 {
			t.Fatalf("admitted %d series over three ticks, want 3", count.Load())
		}
	})
}

func TestAdmissionWithoutRealtimeIgnoresTTFTAndHasNoDefaultCap(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		cfg := AutoBenchmarkConfig{StartSeries: 32, AdmitCount: 32, AdmitEvery: 2 * time.Minute, TTFTLimit: time.Second}
		cfg.setSeriesDefaults()
		window := newTTFTWindow(time.Hour)
		window.Observe(time.Now(), time.Minute)
		var last atomic.Int64
		go admitSeries(ctx, cfg, window, nil, func(n int) { last.Store(int64(n)) }, func() { t.Error("unexpected series cap") }, nil)
		synctest.Wait()
		time.Sleep(6 * time.Minute)
		synctest.Wait()
		if last.Load() != 128 {
			t.Fatalf("series=%d, want 128 despite high TTFT and the legacy 64-series default", last.Load())
		}
	})
}

func TestSeriesDefaultsPreserveLegacyCapAndExplicitCaps(t *testing.T) {
	legacy := AutoBenchmarkConfig{}
	legacy.setSeriesDefaults()
	if legacy.StartSeries != 1 || legacy.MaxSeries != 64 {
		t.Fatalf("legacy defaults: start=%d max=%d", legacy.StartSeries, legacy.MaxSeries)
	}
	capped := AutoBenchmarkConfig{StartSeries: 128, MaxSeries: 64, AdmitEvery: time.Second}
	capped.setSeriesDefaults()
	if capped.StartSeries != 64 || capped.MaxSeries != 64 {
		t.Fatalf("explicit cap: start=%d max=%d", capped.StartSeries, capped.MaxSeries)
	}
}

func TestAdmissionPausesWithoutAccumulatingMissedBatches(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		cfg := AutoBenchmarkConfig{StartSeries: 1, AdmitCount: 32, AdmitEvery: time.Second, TTFTLimit: time.Second, ReplayRealtime: true}
		window := newTTFTWindow(1500 * time.Millisecond)
		window.Observe(time.Now(), 2*time.Second)
		var count atomic.Int64
		go admitSeries(ctx, cfg, window, nil, func(int) { count.Add(1) }, func() {}, nil)
		synctest.Wait()
		time.Sleep(time.Second)
		synctest.Wait()
		if count.Load() != 0 {
			t.Fatal("admitted a batch while TTFT gate was closed")
		}
		time.Sleep(2 * time.Second) // two open intervals after the block: not yet
		synctest.Wait()
		if count.Load() != 0 {
			t.Fatalf("admitted %d within 2 open intervals of a block", count.Load())
		}
		time.Sleep(time.Second) // the third
		synctest.Wait()
		if count.Load() != 32 {
			t.Fatalf("reopened gate admitted %d, want one batch of 32", count.Load())
		}
		cancel()
		synctest.Wait()
		time.Sleep(time.Second)
		if count.Load() != 32 {
			t.Fatal("admission continued after cancellation")
		}
	})
}

// The governor's two moving parts, tested where they can be wrong: the window
// the gate reads, and the pacing that makes a replayed session keep its own
// think time.

func TestTTFTWindowIsTrailingWallTimeNotACount(t *testing.T) {
	base := time.Date(2026, 8, 14, 12, 0, 0, 0, time.UTC)
	w := newTTFTWindow(30 * time.Second)

	// Ten slow samples, then thirty seconds later ten fast ones. A count window
	// of 32 would still be carrying all twenty; the trailing window must have
	// dropped the first ten entirely.
	for i := range 10 {
		w.Observe(base.Add(time.Duration(i)*time.Second), 9*time.Second)
	}
	if mean, n := w.Mean(base.Add(9 * time.Second)); n != 10 || mean != 9*time.Second {
		t.Fatalf("mean=%v n=%d, want 9s over 10", mean, n)
	}

	later := base.Add(60 * time.Second)
	for i := range 10 {
		w.Observe(later.Add(time.Duration(i)*time.Millisecond), 100*time.Millisecond)
	}
	mean, n := w.Mean(later.Add(10 * time.Millisecond))
	if n != 10 {
		t.Errorf("window holds %d samples, want 10: the slow batch is older than the window and "+
			"must not still be counted", n)
	}
	if mean > 200*time.Millisecond {
		t.Errorf("mean=%v: stale samples are holding the gate shut after the fleet recovered", mean)
	}
}

// TestGateReopensWhenLatencyRecovers is the behaviour Anton specified: the gate
// stops admission above the limit and resumes below it, rather than latching.
func TestGateReopensWhenLatencyRecovers(t *testing.T) {
	base := time.Date(2026, 8, 14, 12, 0, 0, 0, time.UTC)
	w := newTTFTWindow(30 * time.Second)
	const limit = 5 * time.Second

	if !w.Open(base, limit, "mean") {
		t.Error("an empty window must open the gate; a run has to be able to start")
	}
	for i := range 20 {
		w.Observe(base.Add(time.Duration(i)*time.Second), 8*time.Second)
	}
	if w.Open(base.Add(20*time.Second), limit, "mean") {
		t.Error("gate open with a windowed mean of 8s against a 5s limit")
	}
	// Recovery: the slow samples age out and fast ones replace them.
	recov := base.Add(90 * time.Second)
	for i := range 20 {
		w.Observe(recov.Add(time.Duration(i)*time.Millisecond), 200*time.Millisecond)
	}
	if !w.Open(recov.Add(20*time.Millisecond), limit, "mean") {
		t.Error("gate still shut after latency recovered; it must resume admitting, not latch")
	}
}

// TestZeroTTFTIsNotASample. A request that never produced a first token — an
// error, a timeout — reports 0, and averaging that in would drag the mean down
// and hold the gate OPEN on a fleet that had stopped answering. The failure
// mode is admitting harder the worse things get.
func TestZeroTTFTIsNotASample(t *testing.T) {
	base := time.Date(2026, 8, 14, 12, 0, 0, 0, time.UTC)
	w := newTTFTWindow(30 * time.Second)
	for range 10 {
		w.Observe(base, 8*time.Second)
	}
	for range 90 {
		w.Observe(base, 0)
	}
	mean, n := w.Mean(base)
	if n != 10 {
		t.Errorf("window holds %d samples, want 10: a request with no first token is not evidence "+
			"about how long a first token takes", n)
	}
	if mean != 8*time.Second {
		t.Errorf("mean=%v, want 8s", mean)
	}
	if w.Open(base, 5*time.Second, "mean") {
		t.Error("failures pulled the mean under the limit and reopened the gate — the governor " +
			"would admit hardest exactly when the fleet is worst")
	}
}

func TestPacerKeepsTheCapturedGaps(t *testing.T) {
	origin := time.Date(2026, 8, 14, 12, 0, 0, 0, time.UTC)
	p := newSessionPacer("2026-05-12T08:50:06Z", origin, true, nil)

	for _, tc := range []struct {
		ts   string
		want time.Duration
	}{
		{"2026-05-12T08:50:06Z", 0},
		{"2026-05-12T08:50:13.5Z", 7500 * time.Millisecond},
		{"2026-05-12T08:55:06Z", 5 * time.Minute},
	} {
		got, ok := p.dueAt(tc.ts)
		if !ok {
			t.Fatalf("%s: not schedulable", tc.ts)
		}
		if d := got.Sub(origin); d != tc.want {
			t.Errorf("%s scheduled at +%v, want +%v", tc.ts, d, tc.want)
		}
	}
}

// TestPacerNeverSchedulesBackwards: a capture whose instances interleave can
// present a timestamp before the session's own start. Sending "in the past" is
// the right answer — send it now — and a negative offset would otherwise put it
// before the run began.
func TestPacerNeverSchedulesBackwards(t *testing.T) {
	origin := time.Date(2026, 8, 14, 12, 0, 0, 0, time.UTC)
	p := newSessionPacer("2026-05-12T08:50:06Z", origin, true, nil)
	got, ok := p.dueAt("2026-05-12T08:00:00Z")
	if !ok {
		t.Fatal("not schedulable")
	}
	if got.Before(origin) {
		t.Errorf("scheduled %v before the session started", origin.Sub(got))
	}
}

func TestPacerDisabledIsAPassthrough(t *testing.T) {
	p := newSessionPacer("2026-05-12T08:50:06Z", time.Now(), false, nil)
	if _, ok := p.dueAt("2026-05-12T09:50:06Z"); ok {
		t.Error("pacing is opt-in; with it off nothing may be scheduled into the future")
	}
	// And Wait must not block.
	done := make(chan struct{})
	go func() { p.Wait(context.Background(), "2026-05-12T09:50:06Z"); close(done) }()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("Wait blocked with pacing disabled")
	}
}

// TestPacerUnparseableTimestampDoesNotStall. A capture with a malformed or
// absent ts must degrade to back-to-back, not to a session that never sends.
func TestPacerUnparseableTimestampDoesNotStall(t *testing.T) {
	p := newSessionPacer("2026-05-12T08:50:06Z", time.Now(), true, nil)
	if _, ok := p.dueAt("not-a-timestamp"); ok {
		t.Error("an unparseable timestamp was treated as schedulable")
	}
	if p2 := newSessionPacer("also-not-a-timestamp", time.Now(), true, nil); p2.enabled {
		t.Error("a session with no parseable start must fall back to unpaced rather than pinning " +
			"every request to a zero origin")
	}
}

// TestSkipClockOnlyJumpsWhenEverythingIsIdle. The skip exists so a replay does
// not spend its wall-clock budget on think time, and it is only safe because
// the condition requires an idle fleet: with nothing in flight, no request's
// timing can be distorted by moving the clock.
func TestSkipClockOnlyJumpsWhenEverythingIsIdle(t *testing.T) {
	c := newSkipClock(true)
	c.AddSession(2)

	future := c.Now().Add(time.Hour)
	c.enterWait(future)
	if got := c.Skew(); got != 0 {
		t.Errorf("skew moved to %v with one of two sessions still working", got)
	}

	// The second session parks too, but a request is still in flight.
	c.AddInflight(1)
	c.enterWait(future)
	if got := c.Skew(); got != 0 {
		t.Errorf("skew moved to %v with a request in flight; that request's latency would be "+
			"measured against a clock that jumped underneath it", got)
	}

	// The request completes: now everything is idle and the jump is safe.
	c.AddInflight(-1)
	if got := c.Skew(); got < 59*time.Minute {
		t.Errorf("skew=%v, want ~1h once the fleet is idle and both sessions are parked", got)
	}
}

func TestSkipClockDisabledNeverJumps(t *testing.T) {
	c := newSkipClock(false)
	c.AddSession(1)
	c.enterWait(c.Now().Add(time.Hour))
	if got := c.Skew(); got != 0 {
		t.Errorf("skew=%v with skipping disabled", got)
	}
}

// TestAdmitEveryOwnsSeriesScaling. Both the cache-target scaler and the
// admission governor call spawnSeries. With both live the run would ramp on two
// unrelated triggers at once — cache hit rate and TTFT — and its session count
// would be neither one's answer. Asserted against the source because the
// alternative is a full benchmark run to observe a double ramp.
func TestAdmitEveryOwnsSeriesScaling(t *testing.T) {
	src, err := os.ReadFile("auto.go")
	if err != nil {
		t.Fatalf("read auto.go: %v", err)
	}
	if !strings.Contains(string(src), "if !seriesDone && cfg.AdmitEvery <= 0 {") {
		t.Error("the cache-target series scaler is not gated on --admit-every being off; with " +
			"--admit-every set, two independent ramps would spawn series against the same run")
	}
}

// TestGovernorDefaultsAreOffAndUnsurprising: a run that does not ask for the
// governor must behave exactly as it did before it existed.
func TestGovernorDefaultsAreOff(t *testing.T) {
	var cfg AutoBenchmarkConfig
	if cfg.AdmitEvery != 0 {
		t.Errorf("AdmitEvery defaults to %v, want 0 (fixed series pool)", cfg.AdmitEvery)
	}
	if cfg.ReplayRealtime {
		t.Error("ReplayRealtime defaults on; pacing must be opt-in")
	}
	if cfg.ReplaySkipIdle {
		t.Error("ReplaySkipIdle defaults on")
	}
	// A zero window must still produce a usable gate rather than dividing by
	// nothing or holding shut forever.
	w := newTTFTWindow(cfg.TTFTWindow)
	if w.window != 30*time.Second {
		t.Errorf("zero window resolved to %v, want the 30s default", w.window)
	}
	if !w.Open(time.Now(), 5*time.Second, "mean") {
		t.Error("a fresh window must open the gate so a run can start")
	}
}

// Lateness is what says whether a real-time replay was real-time. A run whose
// sessions all fell an hour behind produces the same request count, token
// totals and cache curve as one that kept up, and differs only in how much
// captured conversation it actually covered — which nothing else records.
func TestPacerReportsHowLateItWas(t *testing.T) {
	origin := time.Date(2026, 8, 17, 12, 0, 0, 0, time.UTC)
	// Origin an hour in the past: every turn is already overdue.
	p := newSessionPacer("2026-05-12T08:50:06Z", origin.Add(-time.Hour), true, newSkipClock(false))
	p.origin = time.Now().Add(-time.Hour)

	late := p.Wait(context.Background(), "2026-05-12T08:50:06Z")
	if late < 50*time.Minute {
		t.Errorf("reported %v late on a turn due an hour ago; a fleet slower than the capture "+
			"makes every session fall behind and this is the only thing that says so", late)
	}
}

func TestPacerReportsZeroWhenItActuallyWaited(t *testing.T) {
	p := newSessionPacer("2026-05-12T08:50:06Z", time.Now(), true, newSkipClock(false))
	// Due 50ms out: Wait blocks and is therefore not late.
	if late := p.Wait(context.Background(), "2026-05-12T08:50:06.05Z"); late != 0 {
		t.Errorf("reported %v late on a turn it waited for", late)
	}
}

func TestPacingLagSummarySeparatesLateFromOnTime(t *testing.T) {
	var l pacingLag
	for range 7 {
		l.observe(0) // on time
	}
	l.observe(2 * time.Second)
	l.observe(30 * time.Second)
	l.observe(20 * time.Minute)

	s := l.summary(time.Now())
	for _, want := range []string{"paced=10", "late=3", ">1s=3", ">10s=2", ">1m=1", ">10m=1"} {
		if !strings.Contains(s, want) {
			t.Errorf("summary %q is missing %q", s, want)
		}
	}
	// The mean must be over LATE requests only — (2s + 30s + 20m) / 3 — not over
	// all ten. Averaging in the on-time zeros would report this run as 2m03s
	// behind when the requests that were late averaged 6m51s, which flatters
	// exactly the runs worth catching.
	if !strings.Contains(s, "mean_late=6m50.667s") {
		t.Errorf("summary %q: mean_late must average the late requests only, giving 6m50.667s", s)
	}
}

// TestPacingLagSaysNothingWhenNothingWasPaced: a flat-out run must not emit a
// line implying it was paced.
func TestPacingLagSaysNothingWhenNothingWasPaced(t *testing.T) {
	var l pacingLag
	if s := l.summary(time.Now()); s != "" {
		t.Errorf("summary = %q on a run that paced nothing", s)
	}
}

// TestFanOutSharesTheSessionTimeline is the defect this pins.
//
// A sub-agent does not start when its session does — it blocks on the turn that
// spawned it — but its request offsets are still measured from the session's own
// beginning. An origin taken when the INSTANCE starts therefore adds the elapsed
// time twice and schedules the branch about as far into the future as it already
// was into the past.
//
// It hides as fidelity rather than lateness: the branch simply waits, so nothing
// is reported late while the replay runs slower than the capture it reproduces.
func TestFanOutSharesTheSessionTimeline(t *testing.T) {
	const start = "2026-05-12T08:50:06Z"
	sessionOrigin := time.Date(2026, 8, 17, 12, 0, 0, 0, time.UTC)

	// A sub-agent unblocks five minutes in, and its first turn was captured five
	// minutes into the session. Anchored on the session it is due NOW; anchored
	// on the instance it is due five minutes from now.
	root := newSessionPacer(start, sessionOrigin, true, nil)
	branch := newSessionPacer(start, sessionOrigin, true, nil) // same origin: the fix

	const turn = "2026-05-12T08:55:06Z" // +5m
	rootDue, _ := root.dueAt(turn)
	branchDue, _ := branch.dueAt(turn)
	if !rootDue.Equal(branchDue) {
		t.Errorf("root and branch disagree on when a turn is due (%v vs %v); every instance of a "+
			"session shares one timeline or the fan-out drifts", rootDue, branchDue)
	}
	if got := branchDue.Sub(sessionOrigin); got != 5*time.Minute {
		t.Errorf("turn due at +%v, want +5m: the offset is measured from the session's start, so "+
			"anchoring anywhere later counts the elapsed time twice", got)
	}

	// And the instance-anchored form is what was wrong: five minutes of double count.
	instanceAnchored := newSessionPacer(start, sessionOrigin.Add(5*time.Minute), true, nil)
	wrongDue, _ := instanceAnchored.dueAt(turn)
	if wrongDue.Sub(sessionOrigin) != 10*time.Minute {
		t.Fatalf("premise check failed: instance-anchored due is +%v", wrongDue.Sub(sessionOrigin))
	}
}

// TestCoverageIsCapturedTimeOverWallTime. A run that fell behind covers less
// recorded conversation than its duration implies, and the request totals look
// identical either way — this ratio is what separates them.
func TestCoverageIsCapturedTimeOverWallTime(t *testing.T) {
	var l pacingLag
	l.observe(0)
	l.observeSession(l.beginSession(&atomic.Int64{}, time.Now()), 30*time.Minute, time.Hour) // half fidelity
	l.observeSession(l.beginSession(&atomic.Int64{}, time.Now()), time.Hour, time.Hour)      // faithful

	s := l.summary(time.Now())
	for _, want := range []string{"sessions=2(2 done)", "covered=1h30m0s", "of 2h0m0s alive", "fidelity 0.75"} {
		if !strings.Contains(s, want) {
			t.Errorf("summary %q is missing %q", s, want)
		}
	}
}

func TestCoverageAbsentUntilThereIsASession(t *testing.T) {
	var l pacingLag
	l.observe(0)
	if strings.Contains(l.summary(time.Now()), "fidelity") {
		t.Error("fidelity reported with no sessions at all; it would be a ratio of nothing")
	}
}

// TestFidelityCountsRunningSessions is the bias this exists to remove.
//
// Computed over FINISHED sessions only, the ratio is a statement about which
// sessions happened to be short — and on this workload that is severe rather
// than subtle, because the long conversations carrying the four-minute think
// gaps are exactly the ones still running. It then moves with the retiring mix
// rather than with the fleet, and can fall by a third between two samples while
// nothing about the fleet has changed.
func TestFidelityCountsRunningSessions(t *testing.T) {
	now := time.Date(2026, 8, 17, 12, 0, 0, 0, time.UTC)
	var l pacingLag
	l.observe(0)

	// One short session finished, perfectly faithful.
	l.observeSession(l.beginSession(&atomic.Int64{}, now), time.Minute, time.Minute)
	if got := l.summary(now); !strings.Contains(got, "fidelity 1.00") {
		t.Fatalf("premise: %q", got)
	}

	// A long one is still running and badly behind: an hour alive, ten minutes
	// of capture covered. Reporting only the retired session would still say
	// 1.00 while the run is plainly not keeping up.
	var covered atomic.Int64
	covered.Store(int64(10 * time.Minute))
	l.beginSession(&covered, now.Add(-time.Hour))

	got := l.summary(now)
	if strings.Contains(got, "fidelity 1.00") {
		t.Errorf("summary %q ignores a running session an hour old that has covered ten minutes; "+
			"survivorship over retired sessions is what made this number drift with composition", got)
	}
	// (1m + 10m) / (1m + 60m) = 0.18
	if !strings.Contains(got, "fidelity 0.18") {
		t.Errorf("summary %q: want the ratio over all sessions, live and done", got)
	}
	if !strings.Contains(got, "sessions=2(1 done)") {
		t.Errorf("summary %q must say how many of the sessions have finished, since the two "+
			"populations answer different questions", got)
	}
}

// The admission gate must read the CALLER's time to first token, not the
// attempt's.
//
// TimeToFirstToken is per-attempt by design — timed from the attempt the server
// actually ran, so backoff cannot make a healthy fleet look slow — and that is
// the right number to report. It is the wrong number to gate on: --ttft-limit
// decides whether to admit another session, and a gate blind to backoff reads
// the fleet's speed on the requests that got through while callers wait far
// longer. Observed on hardware: requests spending 30s across 17 attempts while
// the reported per-attempt p50 was 1.7s.
func TestGateSeesBackoffWait(t *testing.T) {
	base := time.Date(2026, 8, 17, 12, 0, 0, 0, time.UTC)
	const limit = 5 * time.Second

	// Per-attempt latency well under the limit, but each request also waited out
	// eight seconds of 429 backoff before the attempt that worked.
	perAttempt := 2 * time.Second
	backoff := 8 * time.Second

	attemptOnly := newTTFTWindow(30 * time.Second)
	callerSees := newTTFTWindow(30 * time.Second)
	for i := range 20 {
		at := base.Add(time.Duration(i) * time.Second)
		attemptOnly.Observe(at, perAttempt)
		callerSees.Observe(at, perAttempt+backoff)
	}
	now := base.Add(20 * time.Second)

	if !attemptOnly.Open(now, limit, "mean") {
		t.Fatal("premise: per-attempt latency alone is under the limit")
	}
	if callerSees.Open(now, limit, "mean") {
		t.Error("a gate reading attempt-plus-backoff still admits at 10s against a 5s limit; the " +
			"governor would keep adding sessions past what the fleet sustains and report a " +
			"plateau above the honest one")
	}
}

// TestFidelityCannotExceedOne. A turn cannot fire before its captured offset,
// so covered can never outrun alive — a ratio above 1.0 is not a bad estimate,
// it is arithmetic from two different clocks.
//
// That is exactly what happened: sessions are stamped with the skip clock,
// which runs ahead of the wall by the idle time compressed so far, and the
// summary was handed wall time. Every session admitted after a skip looked as
// though it started in the future, so it was dropped from the denominator while
// its coverage still counted in the numerator. Reported 3.83.
func TestFidelityCannotExceedOne(t *testing.T) {
	clk := newSkipClock(true)
	var l pacingLag
	l.observe(0)

	// A session stamped on the skip clock, which is four minutes ahead of the
	// wall because that much dead time was compressed.
	clk.mu.Lock()
	clk.skew = 4 * time.Minute
	clk.mu.Unlock()
	origin := clk.Now()

	var covered atomic.Int64
	covered.Store(int64(30 * time.Second))
	l.beginSession(&covered, origin)

	// Reported against the SAME clock the origin came from, a minute later.
	got := l.summary(origin.Add(time.Minute))
	if strings.Contains(got, "fidelity 3.") || strings.Contains(got, "fidelity 2.") {
		t.Fatalf("summary %q: the denominator is dropping sessions", got)
	}
	if !strings.Contains(got, "fidelity 0.50") {
		t.Errorf("summary %q, want fidelity 0.50 (30s covered in 60s alive)", got)
	}

	// And the failure mode itself: wall time against a skewed origin.
	wallNow := origin.Add(-3 * time.Minute) // wall lags the skip clock
	if bad := l.summary(wallNow); strings.Contains(bad, "fidelity 0.50") {
		t.Error("premise check: a mismatched clock should NOT produce the right answer")
	}
}

// The gate's statistic is selectable, and the choice moves the answer by about
// a factor of two on a distribution this skewed. All four are computed whichever
// one gates, so a single run says what its plateau would have been under each —
// the alternative is one eight-hour arm per statistic.
func TestGateStatisticSelectsWhatCloses(t *testing.T) {
	base := time.Date(2026, 8, 17, 12, 0, 0, 0, time.UTC)
	w := newTTFTWindow(30 * time.Second)

	// 90 fast requests and 10 very slow ones: mean 5.6s, p50 1s, p95/p99 far above.
	for i := range 90 {
		w.Observe(base.Add(time.Duration(i)*time.Millisecond), time.Second)
	}
	for i := range 10 {
		w.Observe(base.Add(time.Duration(90+i)*time.Millisecond), 47*time.Second)
	}
	now := base.Add(time.Second)

	s := w.Stats(now)
	if s.N != 100 {
		t.Fatalf("n = %d, want 100", s.N)
	}
	if s.P50 != time.Second {
		t.Errorf("p50 = %v, want 1s", s.P50)
	}
	if s.Mean < 5*time.Second || s.Mean > 6*time.Second {
		t.Errorf("mean = %v, want ~5.6s", s.Mean)
	}
	if s.P95 != 47*time.Second || s.P99 != 47*time.Second {
		t.Errorf("p95/p99 = %v/%v, want 47s", s.P95, s.P99)
	}

	// The same window against the same 5s limit closes or opens depending only
	// on which statistic is asked for. That is the whole point of the flag, and
	// the reason it has to be named in the log line.
	const limit = 5 * time.Second
	if w.Open(now, limit, "p50") != true {
		t.Error("a p50 gate should still admit: half the callers are served in 1s")
	}
	if w.Open(now, limit, "mean") != false {
		t.Error("a mean gate should hold: the tail drags the average over the limit")
	}
	if w.Open(now, limit, "p95") != false || w.Open(now, limit, "p99") != false {
		t.Error("a tail gate should hold")
	}
	// An unrecognised name must behave as the documented default rather than
	// silently admitting everything.
	if w.Open(now, limit, "") != w.Open(now, limit, "mean") {
		t.Error("the empty statistic must mean the default, not something else")
	}
}

// TestGateStatsAreNamedInTheLine: "ttft_win=6.8s" does not say what it is, and
// under a selectable gate that is genuinely ambiguous. This campaign has lost
// arms to numbers that did not say what they were.
func TestGateStatsAreNamedInTheLine(t *testing.T) {
	base := time.Date(2026, 8, 17, 12, 0, 0, 0, time.UTC)
	w := newTTFTWindow(30 * time.Second)
	for i := range 10 {
		w.Observe(base.Add(time.Duration(i)*time.Millisecond), 2*time.Second)
	}
	line := w.Stats(base.Add(time.Second)).String("p95")
	for _, want := range []string{"ttft_win(p95)=", "mean=", "p50=", "p95=", "p99=", "n=10"} {
		if !strings.Contains(line, want) {
			t.Errorf("line %q is missing %q — all four are reported so one run answers what the "+
				"plateau would have been under each", line, want)
		}
	}
	if got := w.Stats(base).String("mean"); !strings.Contains(got, "ttft_win(mean)") {
		t.Errorf("line %q does not name the gating statistic", got)
	}
}

// TestGateSeesFailedWaits. --ttft-limit is an SLO, and a caller who waited 40s
// and then got a 429 has had it violated more thoroughly than one served slowly.
//
// Those requests carry no first token, so a gate that only observes TTFT saw
// none of them — blindest to the worst outcomes, admitting hardest exactly as
// the fleet stopped answering. On the arm that exposed this, 76% of failures
// were 429s arriving after 210s and the gate never saw one.
func TestGateSeesFailedWaits(t *testing.T) {
	base := time.Date(2026, 8, 17, 12, 0, 0, 0, time.UTC)
	const limit = 5 * time.Second

	servedOnly := newTTFTWindow(30 * time.Second)
	withFailures := newTTFTWindow(30 * time.Second)

	// Ten requests served in 1s, and ten that waited 40s and got a 429.
	for i := range 10 {
		at := base.Add(time.Duration(i) * time.Second)
		servedOnly.Observe(at, time.Second)
		withFailures.Observe(at, time.Second)
	}
	for i := range 10 {
		at := base.Add(time.Duration(10+i) * time.Second)
		// The old behaviour: nothing observed at all.
		withFailures.Observe(at, 40*time.Second)
	}
	now := base.Add(20 * time.Second)

	if !servedOnly.Open(now, limit, "mean") {
		t.Fatal("premise: served requests alone leave the gate open")
	}
	if withFailures.Open(now, limit, "mean") {
		t.Error("the gate still admits with half its traffic failing after 40s; a request that " +
			"waited and got nothing is an SLO violation, not an absence")
	}
}

// TestThinkScheduleFollowsOurCompletion is the contract of think mode: the pause
// the user left after an answer is kept whether our answer comes sooner or later
// than the original. Original: request 1 starts T0 and ends T10, request 2
// starts T20, so think is 10s.
func TestThinkScheduleFollowsOurCompletion(t *testing.T) {
	t0 := time.Date(2026, 8, 14, 12, 0, 0, 0, time.UTC)
	think := int64(10_000)
	req2 := RouterReplayRequest{Ts: "2026-05-12T08:50:26Z", ThinkMs: &think, ThinkRef: ThinkRefPrev}
	p := newSessionPacer("2026-05-12T08:50:06Z", t0, true, nil)
	p.think = true

	for _, tc := range []struct {
		name string
		end  time.Duration
		want time.Duration
	}{
		{"slower than the original (T15)", 15 * time.Second, 25 * time.Second},
		{"faster than the original (T5)", 5 * time.Second, 15 * time.Second},
		{"exactly the original (T10)", 10 * time.Second, 20 * time.Second},
	} {
		due, ok := p.thinkDue(req2, t0.Add(tc.end))
		if !ok {
			t.Fatalf("%s: not think-paced", tc.name)
		}
		if got := due.Sub(t0); got != tc.want {
			t.Errorf("%s: due at T+%v, want T+%v", tc.name, got, tc.want)
		}
	}
}

// TestThinkScheduleFallsBackToAbsolute: no think_ms (a replay-v3 file), no
// reference, or think mode off all leave the request on the absolute schedule.
func TestThinkScheduleFallsBackToAbsolute(t *testing.T) {
	t0 := time.Date(2026, 8, 14, 12, 0, 0, 0, time.UTC)
	think := int64(10_000)
	with := RouterReplayRequest{Ts: "2026-05-12T08:50:26Z", ThinkMs: &think}
	without := RouterReplayRequest{Ts: "2026-05-12T08:50:26Z"}

	p := newSessionPacer("2026-05-12T08:50:06Z", t0, true, nil)
	p.think = true
	if _, ok := p.thinkDue(without, t0); ok {
		t.Error("a request with no think_ms was think-paced")
	}
	if _, ok := p.thinkDue(with, time.Time{}); ok {
		t.Error("a request with no reference end was think-paced")
	}
	p.think = false
	if _, ok := p.thinkDue(with, t0); ok {
		t.Error("think scheduling happened with think mode off")
	}
	// The absolute schedule is untouched by any of it.
	if due, _ := p.dueAt(with.Ts); due.Sub(t0) != 20*time.Second {
		t.Errorf("absolute due = T+%v, want T+20s", due.Sub(t0))
	}
}

func TestResolveReplayTiming(t *testing.T) {
	v4 := RouterReplayHeader{Schema: "replay-v4", Summary: RouterReplaySummary{Timing: &RouterReplayTiming{RequestsWithThink: 5}}}
	v3 := RouterReplayHeader{Schema: "replay-v3"}
	for _, tc := range []struct {
		mode    string
		hdr     RouterReplayHeader
		want    bool
		wantErr bool
	}{
		{"", v4, true, false},
		{"", v3, false, false},
		{"absolute", v4, false, false},
		{"think", v4, true, false},
		{"think", v3, false, true},
		{"bogus", v4, false, true},
	} {
		got, err := resolveReplayTiming(tc.mode, tc.hdr)
		if (err != nil) != tc.wantErr || got != tc.want {
			t.Errorf("mode=%q schema=%s: got (%v, %v), want (%v, err=%v)", tc.mode, tc.hdr.Schema, got, err, tc.want, tc.wantErr)
		}
	}
}

func TestReadHeaderAcceptsV3AndV4(t *testing.T) {
	dir := t.TempDir()
	for _, schema := range []string{"replay-v3", "replay-v4"} {
		path := filepath.Join(dir, schema+".jsonl")
		if err := os.WriteFile(path, []byte(`{"_schema":"`+schema+`","name":"t","summary":{}}`+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := readRouterReplayHeader(path); err != nil {
			t.Errorf("%s rejected: %v", schema, err)
		}
	}
	bad := filepath.Join(dir, "bad.jsonl")
	_ = os.WriteFile(bad, []byte(`{"_schema":"replay-v9"}`+"\n"), 0o644)
	if _, err := readRouterReplayHeader(bad); err == nil {
		t.Error("an unknown schema was accepted")
	}
}

// thinkSessionTimes replays a two-request instance against a server that takes
// respond to answer, and returns the gap between the two requests' arrivals.
// The capture: request 1 took 50ms, then 200ms of think, so request 2 started
// 250ms after request 1.
func thinkSessionTimes(t *testing.T, think bool, respond time.Duration) time.Duration {
	t.Helper()
	var mu sync.Mutex
	var arrivals []time.Time
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		arrivals = append(arrivals, time.Now())
		mu.Unlock()
		time.Sleep(respond)
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11}}`)
	}))
	defer ts.Close()

	cfg := AutoBenchmarkConfig{
		Model:          fmt.Sprintf("dynamic/%s,type=openai,model=test-model", ts.URL),
		ReplayNoStamp:  true,
		ReplayRealtime: true,
		replayThink:    think,
	}
	th := int64(200)
	sess := RouterReplaySession{
		SessionID: "s",
		StartTs:   "2026-05-12T08:50:06Z",
		Instances: []RouterReplayInstance{{
			InstanceID: "i1", Role: "main",
			Requests: []RouterReplayRequest{
				{RequestID: 1, Ts: "2026-05-12T08:50:06Z", TotalMs: 50, OutputTokens: 10,
					Messages: []RouterReplayMessage{userText("a", 40)}},
				{RequestID: 2, Ts: "2026-05-12T08:50:06.250Z", TotalMs: 50, OutputTokens: 10,
					ThinkMs: &th, ThinkRef: ThinkRefPrev,
					Messages: []RouterReplayMessage{userText("a", 40), userText("b", 40)}},
			},
		}},
	}
	st := newTestAutoState(4)
	runRouterReplaySession(context.Background(), cfg, st, nil, sess, 1,
		endpointPicker{}, 30*time.Second, newConcurrencyGate(4, false))
	mu.Lock()
	defer mu.Unlock()
	if len(arrivals) != 2 {
		t.Fatalf("server saw %d requests, want 2", len(arrivals))
	}
	return arrivals[1].Sub(arrivals[0])
}

// TestRealtimeThinkModeEndToEnd: with a slow fleet (400ms answers against a
// captured 50ms) the second request must start one think (200ms) after OUR first
// answer, ~600ms, where the absolute schedule fires it as soon as the first
// returns (its 250ms target has passed), ~400ms.
func TestRealtimeThinkModeEndToEnd(t *testing.T) {
	slow := 400 * time.Millisecond
	got := thinkSessionTimes(t, true, slow)
	if got < slow+180*time.Millisecond {
		t.Errorf("think mode: second request arrived %v after the first, want >= %v (our answer + 200ms think)", got, slow+200*time.Millisecond)
	}
	abs := thinkSessionTimes(t, false, slow)
	if abs > slow+120*time.Millisecond {
		t.Errorf("absolute mode: second request arrived %v after the first, want ~%v (already late, sent at once)", abs, slow)
	}
	// A fast fleet (10ms): think keeps the 200ms pause after the answer.
	fast := thinkSessionTimes(t, true, 10*time.Millisecond)
	if fast < 190*time.Millisecond+10*time.Millisecond-20*time.Millisecond {
		t.Errorf("think mode, fast fleet: gap %v, want >= ~210ms", fast)
	}
}

// TestRealtimeThinkSpawnReference: a sub-agent's first turn is due one think
// after OUR completion of the parent request that spawned it.
func TestRealtimeThinkSpawnReference(t *testing.T) {
	var mu sync.Mutex
	arrivals := map[string]time.Time{}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		key := "child"
		if strings.Contains(string(body), "parent-msg") {
			key = "parent"
		}
		mu.Lock()
		arrivals[key] = time.Now()
		mu.Unlock()
		if key == "parent" {
			time.Sleep(300 * time.Millisecond)
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11}}`)
	}))
	defer ts.Close()
	cfg := AutoBenchmarkConfig{
		Model:          fmt.Sprintf("dynamic/%s,type=openai,model=test-model", ts.URL),
		ReplayNoStamp:  true,
		ReplayRealtime: true,
		replayThink:    true,
	}
	th := int64(200)
	sess := RouterReplaySession{
		SessionID: "s", StartTs: "2026-05-12T08:50:06Z",
		Instances: []RouterReplayInstance{
			{InstanceID: "p", Role: "main", Requests: []RouterReplayRequest{
				{RequestID: 1, Ts: "2026-05-12T08:50:06Z", TotalMs: 50, OutputTokens: 10,
					Messages: []RouterReplayMessage{userText("parent-msg", 40)}}}},
			{InstanceID: "c", Role: "sub-agent", ParentSpawnRequestID: 1, Requests: []RouterReplayRequest{
				{RequestID: 2, Ts: "2026-05-12T08:50:06.250Z", TotalMs: 50, OutputTokens: 10,
					ThinkMs: &th, ThinkRef: ThinkRefSpawn,
					Messages: []RouterReplayMessage{userText("child-msg", 40)}}}},
		},
	}
	st := newTestAutoState(4)
	runRouterReplaySession(context.Background(), cfg, st, nil, sess, 1,
		endpointPicker{}, 30*time.Second, newConcurrencyGate(4, false))
	mu.Lock()
	defer mu.Unlock()
	gap := arrivals["child"].Sub(arrivals["parent"])
	if gap < 300*time.Millisecond+180*time.Millisecond {
		t.Errorf("child arrived %v after the parent, want >= ~500ms (our 300ms answer + 200ms think)", gap)
	}
}

func TestV3RequestLoadsWithoutThink(t *testing.T) {
	var r RouterReplayRequest
	if err := json.Unmarshal([]byte(`{"request_id":1,"ts":"2026-05-12T08:50:06Z","upstream_latency_ms":0,"total_ms":0}`), &r); err != nil {
		t.Fatal(err)
	}
	if r.ThinkMs != nil || r.ThinkRef != "" {
		t.Errorf("a v3 request loaded with think %v/%q", r.ThinkMs, r.ThinkRef)
	}
}

// TestOpenRouterReplayStreamAcceptsV4 opens a v4 file through the stream opener
// that `benchmark auto` uses and reads a session carrying think_ms back out.
func TestOpenRouterReplayStreamAcceptsV4(t *testing.T) {
	think := int64(1234)
	path := filepath.Join(t.TempDir(), "v4.jsonl")
	hdr := RouterReplayHeader{Schema: "replay-v4", Summary: RouterReplaySummary{Sessions: 1,
		Timing: &RouterReplayTiming{RequestsWithThink: 1}}}
	sess := RouterReplaySession{SessionID: "s", StartTs: "2026-05-12T08:50:06Z",
		Instances: []RouterReplayInstance{{InstanceID: "i", Role: "main", Requests: []RouterReplayRequest{
			{RequestID: 1, Ts: "2026-05-12T08:50:06Z", ThinkMs: &think, ThinkRef: ThinkRefSessionStart}}}}}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	enc := json.NewEncoder(f)
	_ = enc.Encode(hdr)
	_ = enc.Encode(sess)
	f.Close()

	st, err := openRouterReplayStream(path, routerReplayStreamOpts{})
	if err != nil {
		t.Fatalf("v4 file rejected by the stream opener: %v", err)
	}
	defer st.Close()
	got, _, ok := st.Pull(context.Background())
	if !ok || got.Instances[0].Requests[0].ThinkMs == nil || *got.Instances[0].Requests[0].ThinkMs != 1234 {
		t.Fatalf("session did not round-trip think_ms: %+v ok=%v", got, ok)
	}
}

// A turn released by a timer is a millisecond or two past its due time every
// time; that jitter is not lateness. Only turns more than lateTolerance late
// count.
func TestLateToleranceIgnoresSchedulingJitter(t *testing.T) {
	l := &pacingLag{}
	for _, d := range []time.Duration{0, time.Millisecond, 11 * time.Millisecond, lateTolerance, lateTolerance + time.Millisecond, 2 * time.Second} {
		l.observeThink(d, time.Second, time.Second)
		l.observe(d)
	}
	if l.thinkLate != 2 || l.late != 2 {
		t.Errorf("late counts = think %d / abs %d, want 2 / 2", l.thinkLate, l.late)
	}
	if s := l.summary(time.Now()); !strings.Contains(s, ">50ms") {
		t.Errorf("summary does not state the tolerance: %s", s)
	}
}

func TestAdmissionGateState(t *testing.T) {
	cfg := AutoBenchmarkConfig{ReplayRealtime: true, AdmitEvery: time.Minute, AdmitCount: 16, TTFTLimit: 10 * time.Second, MaxSeries: 100}
	st := newTestAutoState(8)
	st.ttft = newTTFTWindow(30 * time.Second)
	st.series = 32
	start := time.Now().Add(-70 * time.Second)
	g := admissionGate(cfg, st, start)
	if !g.Open || g.N != 0 || g.Stat != "mean" || g.AdmitCount != 16 || g.NextInS < 45 || g.NextInS > 55 {
		t.Errorf("empty window gate = %+v (70s in, 60s ticks: next in ~50s)", g)
	}
	now := time.Now()
	for i := 0; i < 5; i++ {
		st.ttft.Observe(now, 14*time.Second)
	}
	if g = admissionGate(cfg, st, start); g.Open || g.N != 5 || g.ValueMs < 13000 || g.LimitMs != 10000 {
		t.Errorf("slow window gate = %+v, want closed at ~14s over a 10s limit", g)
	}
	st.series = 100
	if g = admissionGate(cfg, st, start); !g.Capped {
		t.Error("gate at max-series must report capped")
	}
	cfg.AdmitEvery = 0
	if g = admissionGate(cfg, st, start); g == nil || g.EveryS != 0 || g.NextInS != 0 || g.P95Ms < 13000 {
		t.Errorf("realtime without a governor still reports the TTFT window: %+v", g)
	}
	cfg.ReplayRealtime = false
	if admissionGate(cfg, st, start) != nil {
		t.Error("neither realtime nor a governor: no gate state")
	}
}

func TestShouldRetireSlotOnlyAboveLimitPlusMargin(t *testing.T) {
	now := time.Now()
	cfg := AutoBenchmarkConfig{ReplayRealtime: true, TTFTRetire: true, TTFTRetireMargin: 0.15, TTFTLimit: 10 * time.Second}
	at := func(d time.Duration) *ttftWindow {
		w := newTTFTWindow(time.Minute)
		w.Observe(now, d)
		return w
	}
	for _, c := range []struct {
		name   string
		cfg    AutoBenchmarkConfig
		window *ttftWindow
		want   bool
	}{
		{"below limit: replace", cfg, at(9 * time.Second), false},
		{"inside margin band: replace", cfg, at(11 * time.Second), false},
		{"at threshold: replace", cfg, at(11500 * time.Millisecond), false},
		{"above limit+15%: retire", cfg, at(12 * time.Second), true},
		{"empty window: replace", cfg, newTTFTWindow(time.Minute), false},
		{"opt-in off: replace", AutoBenchmarkConfig{ReplayRealtime: true, TTFTLimit: 10 * time.Second}, at(time.Minute), false},
		{"not realtime: replace", AutoBenchmarkConfig{TTFTRetire: true, TTFTRetireMargin: 0.15, TTFTLimit: 10 * time.Second}, at(time.Minute), false},
	} {
		if got := shouldRetireSlot(c.cfg, c.window, nil, now); got != c.want {
			t.Errorf("%s: shouldRetireSlot = %v, want %v", c.name, got, c.want)
		}
	}
}

func TestShouldRetireSlotOnSlowDecode(t *testing.T) {
	now := time.Now()
	cfg := AutoBenchmarkConfig{ReplayRealtime: true, TTFTRetire: true, TTFTRetireMargin: 0.15,
		TTFTLimit: 10 * time.Second, DecodeRateMin: 20}
	fastTTFT := newTTFTWindow(time.Minute)
	fastTTFT.Observe(now, time.Second)
	slow := newDecodeRate(30 * time.Second)
	slow.begin(prog(20*time.Second, now, 100)) // 5 tok/s over 20 request-seconds
	if !shouldRetireSlot(cfg, fastTTFT, slow, now) {
		t.Error("decode below --decode-rate-min must retire even with TTFT under the limit")
	}
	fast := newDecodeRate(30 * time.Second)
	fast.begin(prog(20*time.Second, now, 1000)) // 50 tok/s
	if shouldRetireSlot(cfg, fastTTFT, fast, now) {
		t.Error("decode above the floor and TTFT under the limit: replace")
	}
	off := cfg
	off.DecodeRateMin = 0
	if shouldRetireSlot(off, fastTTFT, slow, now) {
		t.Error("--decode-rate-min=0 must not retire on decode")
	}
}

func TestTTFTWindowEmptyButStalledStaysClosed(t *testing.T) {
	now := time.Now()
	w := newTTFTWindow(30 * time.Second)
	if !w.Open(now, 10*time.Second, "mean") {
		t.Fatal("empty window with nothing waiting must open")
	}
	waiting := &liveProgress{}
	w.wait(waiting, now.Add(-5*time.Second))
	if !w.Open(now, 10*time.Second, "mean") {
		t.Fatal("a request waiting under the limit must not close an empty window")
	}
	stuck := &liveProgress{}
	w.wait(stuck, now.Add(-2*time.Minute))
	if w.Open(now, 10*time.Second, "mean") {
		t.Fatal("a request waiting 2m for its first token must close an empty window")
	}
	stuck.markFirst()
	if !w.Open(now, 10*time.Second, "mean") {
		t.Fatal("once it streams it is no longer waiting for a first token")
	}
	w.wait(stuck, now.Add(-2*time.Minute))
	stuck.firstNs.Store(0)
	w.settle(stuck)
	if !w.Open(now, 10*time.Second, "mean") {
		t.Fatal("a settled request no longer counts")
	}
	w.Observe(now, time.Second)
	w.wait(stuck, now.Add(-2*time.Minute))
	if !w.Open(now, 10*time.Second, "mean") {
		t.Fatal("with samples in the window the statistic decides, not one slow request")
	}
}

func TestAdmissionStopsWhileDecodeIsSlow(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		cfg := AutoBenchmarkConfig{StartSeries: 1, MaxSeries: 100, AdmitCount: 1, AdmitEvery: time.Minute,
			TTFTLimit: 10 * time.Second, ReplayRealtime: true, DecodeRateMin: 20}
		d := newDecodeRate(30 * time.Minute)
		p := &liveProgress{}
		p.firstNs.Store(time.Now().UnixNano())
		d.begin(p)
		var last atomic.Int64
		go admitSeries(ctx, cfg, newTTFTWindow(0), d, func(n int) { last.Store(int64(n)) }, func() {}, nil)
		time.Sleep(time.Minute + time.Second)
		synctest.Wait()
		// a minute of decoding at 1 tok/s
		p.out.Store(60)
		time.Sleep(time.Minute)
		synctest.Wait()
		if last.Load() != 0 {
			t.Fatalf("admitted slot %d while decoding at ~1 tok/s", last.Load())
		}
		d.end(p, time.Now(), 60*100) // the same span at 100 tok/s
		time.Sleep(4 * time.Minute)  // three full open intervals after the block admit
		synctest.Wait()
		if last.Load() < 2 {
			t.Fatalf("decode recovered: last=%d, want slot 2 admitted", last.Load())
		}
	})
}

func TestAdmissionNeedsTheGateOpenForTheWholeInterval(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		cfg := AutoBenchmarkConfig{StartSeries: 1, MaxSeries: 100, AdmitCount: 1, AdmitEvery: time.Minute,
			TTFTLimit: 10 * time.Second, ReplayRealtime: true}
		w := newTTFTWindow(10 * time.Second)
		var last atomic.Int64
		go admitSeries(ctx, cfg, w, nil, func(n int) { last.Store(int64(n)) }, func() {}, nil)
		// A 10s dip above the limit in the middle of the first interval.
		time.Sleep(20 * time.Second)
		w.Observe(time.Now(), time.Minute)
		time.Sleep(41 * time.Second) // the sample has aged out by the tick at 60s
		synctest.Wait()
		if last.Load() != 0 {
			t.Fatalf("admitted slot %d after a dip inside the interval", last.Load())
		}
		time.Sleep(2 * time.Minute) // two open intervals: not yet
		synctest.Wait()
		if last.Load() != 0 {
			t.Fatalf("admitted slot %d within 2 open intervals of a block", last.Load())
		}
		time.Sleep(time.Minute) // the third
		synctest.Wait()
		if last.Load() != 2 {
			t.Fatalf("last=%d, want slot 2 after three sustained intervals", last.Load())
		}
	})
}

func TestAdmissionAfterABlockNeedsThreeOpenIntervals(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		cfg := AutoBenchmarkConfig{StartSeries: 1, MaxSeries: 100, AdmitCount: 1, AdmitEvery: time.Minute,
			TTFTLimit: 10 * time.Second, ReplayRealtime: true}
		w := newTTFTWindow(10 * time.Second)
		var last atomic.Int64
		go admitSeries(ctx, cfg, w, nil, func(n int) { last.Store(int64(n)) }, func() {}, nil)
		step := func() { time.Sleep(time.Minute); synctest.Wait() }
		step() // 1m: open -> slot 2
		step() // 2m: open -> slot 3
		if last.Load() != 3 {
			t.Fatalf("before any block: last=%d, want one slot per open interval (3)", last.Load())
		}
		time.Sleep(20 * time.Second)
		w.Observe(time.Now(), time.Minute) // blocks the third interval
		time.Sleep(40 * time.Second)
		synctest.Wait()
		step() // 4m: 1st open interval after the block
		step() // 5m: 2nd
		if last.Load() != 3 {
			t.Fatalf("admitted slot %d within 2 open intervals of a block", last.Load())
		}
		step() // 6m: 3rd -> admit
		if last.Load() != 4 {
			t.Fatalf("after 3 open intervals: last=%d, want 4", last.Load())
		}
		step() // 7m: unblocked again, one interval per batch
		if last.Load() != 5 {
			t.Fatalf("after unblocking: last=%d, want 5", last.Load())
		}
	})
}

func TestAdmissionWithRetireCapsActiveSlotsAndRegrows(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		cfg := AutoBenchmarkConfig{StartSeries: 4, MaxSeries: 4, AdmitCount: 2, AdmitEvery: time.Minute,
			TTFTLimit: time.Second, ReplayRealtime: true, TTFTRetire: true, TTFTRetireMargin: 0.15}
		var active, last atomic.Int64
		active.Store(4)
		go admitSeries(ctx, cfg, newTTFTWindow(0), nil, func(n int) { active.Add(1); last.Store(int64(n)) },
			func() { t.Error("--ttft-retire must not end admission at the cap") }, func() int { return int(active.Load()) })
		synctest.Wait()
		time.Sleep(time.Minute)
		synctest.Wait()
		if last.Load() != 0 {
			t.Fatalf("admitted slot %d while 4/4 slots were active", last.Load())
		}
		active.Store(1) // three slots retired
		time.Sleep(time.Minute)
		synctest.Wait()
		if active.Load() != 3 || last.Load() != 6 {
			t.Fatalf("after retirement: active=%d last=%d, want one batch of 2 (active 3, slots 5..6)", active.Load(), last.Load())
		}
		time.Sleep(time.Minute)
		synctest.Wait()
		if active.Load() != 4 || last.Load() != 7 {
			t.Fatalf("regrow: active=%d last=%d, want clamped to the cap (active 4, slot 7)", active.Load(), last.Load())
		}
		cancel()
	})
}
