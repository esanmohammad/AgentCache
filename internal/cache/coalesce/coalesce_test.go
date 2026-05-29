package coalesce

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"agentcache/internal/provider"
)

// TestDoCoalescesConcurrentSameKey launches many goroutines that all call Do
// with the same key. fn blocks until a gate channel is closed, guaranteeing
// every goroutine is parked inside the single-flight call before it returns.
// We assert fn ran exactly once and every caller observed the same non-nil
// response.
func TestDoCoalescesConcurrentSameKey(t *testing.T) {
	const callers = 50

	g := New()

	var calls atomic.Int64
	gate := make(chan struct{})

	// The one canonical response every caller should observe.
	want := &provider.CanonicalResponse{
		Model:      "test-model",
		Content:    []provider.Block{{Kind: provider.BlockText, Text: "hello"}},
		StopReason: "stop",
	}

	fn := func() (*provider.CanonicalResponse, error) {
		calls.Add(1)
		<-gate // block until released so all callers pile onto this in-flight call
		return want, nil
	}

	type result struct {
		resp   *provider.CanonicalResponse
		shared bool
		err    error
	}
	results := make([]result, callers)

	var started sync.WaitGroup
	var done sync.WaitGroup
	started.Add(callers)
	done.Add(callers)

	for i := 0; i < callers; i++ {
		go func(idx int) {
			started.Done()
			resp, shared, err := g.Do("same-key", fn)
			results[idx] = result{resp: resp, shared: shared, err: err}
			done.Done()
		}(i)
	}

	// Wait until all goroutines have been scheduled, then give them a moment to
	// reach the single-flight call before releasing the gate. This maximizes the
	// chance of true coalescing; correctness does not depend on the sleep.
	started.Wait()
	time.Sleep(50 * time.Millisecond)
	close(gate)
	done.Wait()

	if got := calls.Load(); got != 1 {
		t.Fatalf("fn call count = %d, want 1 (request coalescing failed)", got)
	}

	for i, r := range results {
		if r.err != nil {
			t.Errorf("caller %d: unexpected error: %v", i, r.err)
			continue
		}
		if r.resp == nil {
			t.Errorf("caller %d: got nil response, want non-nil", i)
			continue
		}
		if r.resp != want {
			t.Errorf("caller %d: got response %p, want shared response %p", i, r.resp, want)
		}
	}
}

// TestDoDistinctKeysRunEach verifies that distinct keys are NOT coalesced: each
// of 50 unique keys triggers its own execution of fn.
func TestDoDistinctKeysRunEach(t *testing.T) {
	const keys = 50

	g := New()

	var calls atomic.Int64

	var wg sync.WaitGroup
	wg.Add(keys)

	for i := 0; i < keys; i++ {
		go func(idx int) {
			defer wg.Done()
			key := fmt.Sprintf("key-%d", idx)
			resp, _, err := g.Do(key, func() (*provider.CanonicalResponse, error) {
				calls.Add(1)
				return &provider.CanonicalResponse{Model: key}, nil
			})
			if err != nil {
				t.Errorf("key %s: unexpected error: %v", key, err)
				return
			}
			if resp == nil {
				t.Errorf("key %s: got nil response, want non-nil", key)
				return
			}
			if resp.Model != key {
				t.Errorf("key %s: got model %q, want %q", key, resp.Model, key)
			}
		}(i)
	}

	wg.Wait()

	if got := calls.Load(); got != keys {
		t.Fatalf("fn call count = %d, want %d (distinct keys must each run)", got, keys)
	}
}

// TestDoSharedFlag confirms the shared return mirrors singleflight: when callers
// pile onto one in-flight call, at least one of them sees shared == true. (The
// caller that actually executed fn may or may not see shared; singleflight sets
// shared == true on every result once duplication occurs.)
func TestDoSharedFlag(t *testing.T) {
	const callers = 50

	g := New()
	gate := make(chan struct{})

	fn := func() (*provider.CanonicalResponse, error) {
		<-gate
		return &provider.CanonicalResponse{Model: "m"}, nil
	}

	shared := make([]bool, callers)

	var started sync.WaitGroup
	var done sync.WaitGroup
	started.Add(callers)
	done.Add(callers)

	for i := 0; i < callers; i++ {
		go func(idx int) {
			started.Done()
			_, sh, _ := g.Do("shared-key", fn)
			shared[idx] = sh
			done.Done()
		}(i)
	}

	started.Wait()
	time.Sleep(50 * time.Millisecond)
	close(gate)
	done.Wait()

	anyShared := false
	for _, sh := range shared {
		if sh {
			anyShared = true
			break
		}
	}
	if !anyShared {
		t.Fatal("no caller observed shared == true despite 50 concurrent callers on one key")
	}
}

// TestDoPropagatesError checks that an error from fn is returned to the caller
// and that a nil response (the common error case) does not panic.
func TestDoPropagatesError(t *testing.T) {
	g := New()
	wantErr := errors.New("upstream boom")

	resp, _, err := g.Do("err-key", func() (*provider.CanonicalResponse, error) {
		return nil, wantErr
	})
	if !errors.Is(err, wantErr) {
		t.Fatalf("got err %v, want %v", err, wantErr)
	}
	if resp != nil {
		t.Fatalf("got resp %v, want nil on error", resp)
	}
}

// TestForgetAllowsReexecution verifies Forget drops the in-flight entry so a
// subsequent Do re-runs fn rather than chaining onto a wedged call.
func TestForgetAllowsReexecution(t *testing.T) {
	g := New()

	var calls atomic.Int64
	firstStarted := make(chan struct{})
	releaseFirst := make(chan struct{})

	// First caller: blocks, so the key stays in-flight.
	go func() {
		_, _, _ = g.Do("forget-key", func() (*provider.CanonicalResponse, error) {
			calls.Add(1)
			close(firstStarted)
			<-releaseFirst
			return &provider.CanonicalResponse{Model: "first"}, nil
		})
	}()

	<-firstStarted         // ensure the first call is in-flight
	g.Forget("forget-key") // drop it so the next caller does not chain onto it

	// Second caller: should run fn again because the key was forgotten.
	resp, _, err := g.Do("forget-key", func() (*provider.CanonicalResponse, error) {
		calls.Add(1)
		return &provider.CanonicalResponse{Model: "second"}, nil
	})
	if err != nil {
		t.Fatalf("second Do: unexpected error: %v", err)
	}
	if resp == nil || resp.Model != "second" {
		t.Fatalf("second Do: got %v, want response with Model=second", resp)
	}

	close(releaseFirst)

	if got := calls.Load(); got != 2 {
		t.Fatalf("fn call count = %d, want 2 (Forget should allow re-execution)", got)
	}
}
