package config

import (
	"testing"
	"time"
)

func TestDefaultIsRunnable(t *testing.T) {
	c, err := Load("")
	if err != nil {
		t.Fatalf("Load(\"\"): %v", err)
	}
	if c.Server.Addr != ":8080" {
		t.Errorf("Server.Addr = %q, want :8080", c.Server.Addr)
	}
	if c.Routes.Tool.Mode != ModeLive {
		t.Errorf("tool mode = %q, want live", c.Routes.Tool.Mode)
	}
	if c.Routes.Tool.TTL.D() != 5*time.Minute {
		t.Errorf("tool ttl = %v, want 5m", c.Routes.Tool.TTL.D())
	}
}

// TestLoadExampleConfig parses the shipped configs/agentcache.yaml. It guards
// two footguns: human-friendly durations ("5m"/"24h") must parse via the custom
// Duration type, and YAML's bare `off` must stay a string (not coerce to bool).
func TestLoadExampleConfig(t *testing.T) {
	c, err := Load("../../configs/agentcache.yaml")
	if err != nil {
		t.Fatalf("example config must load: %v", err)
	}
	if c.Routes.Tool.TTL.D() != 5*time.Minute {
		t.Errorf("tool ttl = %v, want 5m", c.Routes.Tool.TTL.D())
	}
	if c.Routes.Semantic.TTL.D() != 30*time.Minute {
		t.Errorf("semantic ttl = %v, want 30m", c.Routes.Semantic.TTL.D())
	}
	if c.Cost.Refresh.D() != 24*time.Hour {
		t.Errorf("cost refresh = %v, want 24h", c.Cost.Refresh.D())
	}
	if c.Patterns.FailureCache.Mode != ModeOff {
		t.Errorf("failure_cache.mode = %q, want off (YAML 'off' must stay a string)", c.Patterns.FailureCache.Mode)
	}
	if c.Routes.Semantic.Threshold != 0.95 {
		t.Errorf("semantic threshold = %v, want 0.95", c.Routes.Semantic.Threshold)
	}
	if !c.Routes.Semantic.Hybrid.BM25 || !c.Routes.Semantic.Hybrid.RRF {
		t.Errorf("semantic hybrid = %+v, want bm25+rrf enabled", c.Routes.Semantic.Hybrid)
	}
}
