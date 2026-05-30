package cost

import (
	"context"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"agentcache/internal/provider"
)

func writePrices(t *testing.T, path, inputCostPerToken string) {
	t.Helper()
	body := `{"test-model":{"input_cost_per_token":` + inputCostPerToken + `,"output_cost_per_token":0.0}}`
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
}

// TestRefreshLoopReloadsAndIsFailSafe proves the ticker reloads prices and that a
// bad reload keeps the last-good prices (parse into a temp map, overlay only on
// success) — the core anti-staleness + safety behavior.
func TestRefreshLoopReloadsAndIsFailSafe(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "prices.json")
	writePrices(t, path, "0.000001") // 1e-6 per input token

	e := NewEngine()
	if err := e.LoadFile(path); err != nil {
		t.Fatalf("initial load: %v", err)
	}
	if p, _ := e.Price("test-model"); p.InputPerToken != 0.000001 {
		t.Fatalf("initial price = %v, want 1e-6", p.InputPerToken)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var okN, errN int64
	e.RefreshLoop(ctx, path, 20*time.Millisecond,
		func(error) { atomic.AddInt64(&errN, 1) },
		func() { atomic.AddInt64(&okN, 1) })

	// Update the file; Price must reflect the new value within a deadline.
	writePrices(t, path, "0.000002")
	if !eventually(t, time.Second, func() bool {
		p, _ := e.Price("test-model")
		return p.InputPerToken == 0.000002
	}) {
		t.Fatal("price did not refresh to 2e-6")
	}

	// Replace with garbage: Price must keep the last-good value and onErr fires.
	if err := os.WriteFile(path, []byte("{not json"), 0o600); err != nil {
		t.Fatal(err)
	}
	if !eventually(t, time.Second, func() bool { return atomic.LoadInt64(&errN) > 0 }) {
		t.Fatal("onErr never fired on a bad reload")
	}
	if p, _ := e.Price("test-model"); p.InputPerToken != 0.000002 {
		t.Errorf("after bad reload price = %v, want last-good 2e-6 (fail-safe)", p.InputPerToken)
	}
	// Sanity: SavedUSD uses the live (last-good) price.
	if got := e.SavedUSD("test-model", provider.Usage{InputTokens: 1_000_000}); got != 2.0 {
		t.Errorf("SavedUSD = %v, want 2.0 (1e6 tokens * 2e-6)", got)
	}
}

// TestRefreshLoopNoOpWhenDisabled confirms a non-positive interval or empty path
// starts no goroutine (ctx cancel returns cleanly, no panic).
func TestRefreshLoopNoOpWhenDisabled(t *testing.T) {
	e := NewEngine()
	ctx, cancel := context.WithCancel(context.Background())
	e.RefreshLoop(ctx, "", time.Second, nil, nil)  // empty path
	e.RefreshLoop(ctx, "/tmp/x.json", 0, nil, nil) // non-positive interval
	e.RefreshLoop(ctx, "/tmp/x.json", -time.Second, nil, nil)
	cancel() // must not panic; nothing to stop
}

func eventually(t *testing.T, within time.Duration, cond func() bool) bool {
	t.Helper()
	deadline := time.Now().Add(within)
	for time.Now().Before(deadline) {
		if cond() {
			return true
		}
		time.Sleep(5 * time.Millisecond)
	}
	return cond()
}
