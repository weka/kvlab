package llm

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"
)

func TestIsRetriable(t *testing.T) {
	cases := []struct {
		err  error
		want bool
	}{
		{&APIError{StatusCode: 429}, true},
		{&APIError{StatusCode: 503}, true},
		{&APIError{StatusCode: 529}, true},
		{&APIError{StatusCode: 400, Body: `{"type":"overloaded_error"}`}, true},
		{&APIError{StatusCode: 400, Body: `bad request`}, false},
		{&APIError{StatusCode: 401}, false},
		{fmt.Errorf("read: connection reset by peer"), true},
		{fmt.Errorf("unexpected EOF"), true},
		{fmt.Errorf("Client.Timeout exceeded"), true},
		{ErrIncompleteStream, false},
		{fmt.Errorf("%w: response.incomplete", ErrIncompleteStream), false},
		{context.Canceled, false},
		{fmt.Errorf("invalid model"), false},
	}
	for _, c := range cases {
		if got := IsRetriable(c.err); got != c.want {
			t.Errorf("IsRetriable(%v) = %v, want %v", c.err, got, c.want)
		}
	}
}

func fastPolicy(attempts int) RetryPolicy {
	return RetryPolicy{MaxAttempts: attempts, BaseDelay: time.Millisecond, MaxDelay: 2 * time.Millisecond, Retriable: IsRetriable}
}

func TestCallWithRetry_RetriesUntilSuccess(t *testing.T) {
	calls, observed := 0, 0
	p := fastPolicy(5)
	p.OnAttempt = func(*Response, error, time.Duration) { observed++ }
	resp, err := CallWithRetry(context.Background(), p, func() (*Response, error) {
		calls++
		if calls < 3 {
			return nil, &APIError{StatusCode: 503}
		}
		return &Response{Content: "ok"}, nil
	})
	if err != nil || resp.Content != "ok" || calls != 3 || observed != 3 {
		t.Fatalf("resp=%v err=%v calls=%d observed=%d, want ok after 3 calls, each observed", resp, err, calls, observed)
	}
}

func TestCallWithRetry_StopsOnNonRetriable(t *testing.T) {
	calls := 0
	_, err := CallWithRetry(context.Background(), fastPolicy(5), func() (*Response, error) {
		calls++
		return nil, ErrIncompleteStream
	})
	if !errors.Is(err, ErrIncompleteStream) || calls != 1 {
		t.Fatalf("err=%v calls=%d, want ErrIncompleteStream after 1 call", err, calls)
	}
}

func TestCallWithRetry_GivesUpAfterMaxAttempts(t *testing.T) {
	calls := 0
	_, err := CallWithRetry(context.Background(), fastPolicy(4), func() (*Response, error) {
		calls++
		return nil, &APIError{StatusCode: 500}
	})
	var apiErr *APIError
	if calls != 4 || !errors.As(err, &apiErr) {
		t.Fatalf("err=%v calls=%d, want the last APIError after 4 calls", err, calls)
	}
}

func TestCallWithRetry_StopsWaitingWhenContextEnds(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	p := RetryPolicy{MaxAttempts: 10, BaseDelay: time.Hour, MaxDelay: time.Hour}
	go func() { time.Sleep(20 * time.Millisecond); cancel() }()
	start := time.Now()
	_, err := CallWithRetry(ctx, p, func() (*Response, error) { return nil, &APIError{StatusCode: 503} })
	if !errors.Is(err, context.Canceled) || time.Since(start) > 5*time.Second {
		t.Fatalf("err=%v after %v, want context.Canceled promptly", err, time.Since(start))
	}
}
