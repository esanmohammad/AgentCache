package main

import (
	"io"
	"log/slog"
	"testing"

	"agentcache/internal/cache"
	"agentcache/internal/embed"
)

// fakeReal is a non-bag embedder (reports KindONNX) for the guard test.
type fakeReal struct{}

func (fakeReal) Embed(string) ([]float32, error) { return []float32{1}, nil }
func (fakeReal) Dim() int                        { return 1 }
func (fakeReal) Kind() embed.Kind                { return embed.KindONNX }

func newModes(def cache.Mode) *cache.Modes {
	return cache.NewModes(map[cache.Name]cache.Mode{cache.PathSemantic: def})
}

func TestEnforceEmbedderSafety(t *testing.T) {
	log := slog.New(slog.NewTextHandler(io.Discard, nil))

	// bag + semantic live + !allow -> demote to shadow, and warn.
	t.Run("bag live demotes", func(t *testing.T) {
		m := newModes(cache.ModeLive)
		if !enforceEmbedderSafety(embed.NewBag(8), m, false, log) {
			t.Error("want warned=true")
		}
		if got := m.Default(cache.PathSemantic); got != cache.ModeShadow {
			t.Errorf("semantic default = %q, want shadow (demoted)", got)
		}
	})

	// bag + live + allow -> stays live, but warns.
	t.Run("bag live allowed stays live", func(t *testing.T) {
		m := newModes(cache.ModeLive)
		if !enforceEmbedderSafety(embed.NewBag(8), m, true, log) {
			t.Error("want warned=true")
		}
		if got := m.Default(cache.PathSemantic); got != cache.ModeLive {
			t.Errorf("semantic default = %q, want live (allow_bag_live)", got)
		}
	})

	// bag + shadow default -> nothing to do (no warn, no change).
	t.Run("bag shadow untouched", func(t *testing.T) {
		m := newModes(cache.ModeShadow)
		if enforceEmbedderSafety(embed.NewBag(8), m, false, log) {
			t.Error("want warned=false for a non-live default")
		}
		if got := m.Default(cache.PathSemantic); got != cache.ModeShadow {
			t.Errorf("semantic default = %q, want shadow (unchanged)", got)
		}
	})

	// real embedder + live -> no demotion, no warn.
	t.Run("real embedder stays live", func(t *testing.T) {
		m := newModes(cache.ModeLive)
		if enforceEmbedderSafety(fakeReal{}, m, false, log) {
			t.Error("want warned=false for a real embedder")
		}
		if got := m.Default(cache.PathSemantic); got != cache.ModeLive {
			t.Errorf("semantic default = %q, want live (real embedder)", got)
		}
	})
}
