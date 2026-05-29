package cost

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"agentcache/internal/provider"
)

func approx(a, b float64) bool { return math.Abs(a-b) < 1e-12 }

func TestSeedPricesAndSavedUSD(t *testing.T) {
	e := NewEngine()

	// Seed table present (PLAN §0a): Opus 4.8 = $5/$25 per million.
	p, ok := e.Price("claude-opus-4-8")
	if !ok {
		t.Fatal("seed missing claude-opus-4-8")
	}
	if !approx(p.InputPerToken, 5.0/1e6) || !approx(p.OutputPerToken, 25.0/1e6) {
		t.Fatalf("opus price = %+v", p)
	}

	// SavedUSD = in*inputCost + out*outputCost.
	u := provider.Usage{InputTokens: 1_000_000, OutputTokens: 1_000_000}
	if got := e.SavedUSD("claude-opus-4-8", u); !approx(got, 30.0) { // 5 + 25
		t.Fatalf("SavedUSD = %v, want 30", got)
	}

	// Unknown model -> 0 (no estimate rather than a wrong one).
	if got := e.SavedUSD("totally-unknown-model", u); got != 0 {
		t.Fatalf("unknown model SavedUSD = %v, want 0", got)
	}

	if SavedTokens(u) != 2_000_000 {
		t.Fatalf("SavedTokens = %d", SavedTokens(u))
	}
}

// TestPriceNormalizesVersionedIDs is the regression for the M10 review finding:
// providers return dated/versioned model ids that must still price via their base
// alias rather than reporting $0.
func TestPriceNormalizesVersionedIDs(t *testing.T) {
	e := NewEngine()
	cases := []string{
		"gpt-4o-2024-08-06",        // -YYYY-MM-DD
		"claude-opus-4-8-20260101", // -YYYYMMDD
		"gemini-3-flash-preview",   // -preview
	}
	for _, m := range cases {
		if _, ok := e.Price(m); !ok {
			t.Errorf("versioned id %q should price via its base alias", m)
		}
	}
	// SavedUSD on a dated id matches the base alias.
	if got := e.SavedUSD("gpt-4o-2024-08-06", provider.Usage{InputTokens: 1_000_000}); !approx(got, 2.5) {
		t.Fatalf("dated-id SavedUSD = %v, want 2.5 (gpt-4o base)", got)
	}
	// A genuinely unknown base stays unknown (no false price).
	if _, ok := e.Price("mystery-model-2024-01-01"); ok {
		t.Fatal("unknown base must stay unknown after suffix strip")
	}
}

func TestLoadFileOverlaysSeed(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "prices.json")
	// LiteLLM format: per-token costs, plus a sample_spec that must be ignored.
	body := `{
	  "sample_spec": {"input_cost_per_token": 999, "output_cost_per_token": 999},
	  "gpt-4o": {"input_cost_per_token": 0.000003, "output_cost_per_token": 0.000012, "cache_read_input_token_cost": 0.0000003},
	  "brand-new-model": {"input_cost_per_token": 0.000001, "output_cost_per_token": 0.000002},
	  "no-input-cost": {"output_cost_per_token": 0.5}
	}`
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}

	e := NewEngine()
	if err := e.LoadFile(path); err != nil {
		t.Fatal(err)
	}

	// File entry wins over the seed for gpt-4o.
	p, _ := e.Price("gpt-4o")
	if !approx(p.InputPerToken, 0.000003) || !approx(p.OutputPerToken, 0.000012) || !approx(p.CacheReadPerToken, 0.0000003) {
		t.Fatalf("gpt-4o after load = %+v", p)
	}
	// New model added.
	if _, ok := e.Price("brand-new-model"); !ok {
		t.Fatal("brand-new-model not loaded")
	}
	// sample_spec ignored.
	if _, ok := e.Price("sample_spec"); ok {
		t.Fatal("sample_spec must be skipped")
	}
	// Entry without input cost skipped.
	if _, ok := e.Price("no-input-cost"); ok {
		t.Fatal("entry without input_cost_per_token must be skipped")
	}
	// Seed-only model retained.
	if _, ok := e.Price("claude-haiku-4-5"); !ok {
		t.Fatal("seed-only model dropped after overlay")
	}
}
