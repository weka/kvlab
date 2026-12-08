package llm

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"
)

// RetryPolicy says how CallWithRetry retries a failed LLM call. A Chat call is
// safe to retry: a failed call leaves the conversation unchanged, so the retry
// sends the same request again.
type RetryPolicy struct {
	MaxAttempts int
	// BaseDelay doubles after every failed attempt, up to MaxDelay.
	BaseDelay time.Duration
	MaxDelay  time.Duration
	// Retriable says whether an error is worth another attempt.
	Retriable func(error) bool
	// OnAttempt, if set, observes every attempt: its response (nil on
	// failure), its error and how long it took.
	OnAttempt func(resp *Response, err error, elapsed time.Duration)
}

// DefaultRetryPolicy: 10 attempts, backoff from 1s doubling to a 1-minute cap,
// retrying what IsRetriable accepts.
var DefaultRetryPolicy = RetryPolicy{
	MaxAttempts: 10,
	BaseDelay:   time.Second,
	MaxDelay:    time.Minute,
	Retriable:   IsRetriable,
}

// CallWithRetry runs call until it succeeds, fails with an error the policy
// does not retry, runs out of attempts, or ctx is done while waiting.
func CallWithRetry(ctx context.Context, policy RetryPolicy, call func() (*Response, error)) (*Response, error) {
	retriable := policy.Retriable
	if retriable == nil {
		retriable = IsRetriable
	}
	var lastErr error
	for attempt := 0; attempt < policy.MaxAttempts; attempt++ {
		start := time.Now()
		resp, err := call()
		if policy.OnAttempt != nil {
			policy.OnAttempt(resp, err, time.Since(start))
		}
		if err == nil {
			return resp, nil
		}
		lastErr = err
		if !retriable(err) {
			return nil, err
		}
		delay := policy.BaseDelay * time.Duration(1<<attempt)
		if delay > policy.MaxDelay || delay <= 0 {
			delay = policy.MaxDelay
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(delay):
		}
	}
	return nil, fmt.Errorf("failed after %d retries: %w", policy.MaxAttempts, lastErr)
}

// IsRetriable accepts rate limiting, server errors and overload (by HTTP status,
// or an error body that says so), and connection-level failures (by message).
// A stream cut off before completion (ErrIncompleteStream) is not retried: the
// caller surfaces it.
func IsRetriable(err error) bool {
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		switch apiErr.StatusCode {
		case 429, 500, 502, 503, 504, 529:
			return true
		}
		body := strings.ToLower(apiErr.Body)
		return strings.Contains(body, "overloaded") || strings.Contains(body, "internal_error")
	}
	if errors.Is(err, ErrIncompleteStream) {
		return false
	}
	msg := strings.ToLower(err.Error())
	for _, s := range []string{
		"connection reset", "connection termination", "connection refused", "connection closed",
		"upstream connect error", "disconnect/reset", "broken pipe", "eof",
		"timeout", "timed out", "overloaded",
	} {
		if strings.Contains(msg, s) {
			return true
		}
	}
	return false
}
