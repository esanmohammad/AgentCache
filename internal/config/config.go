// Package config loads and defaults AgentCache configuration. See PLAN.md §16.
package config

import (
	"fmt"
	"os"
	"time"

	"gopkg.in/yaml.v3"
)

// Config is the root configuration tree.
type Config struct {
	Server    Server              `yaml:"server"`
	Storage   Storage             `yaml:"storage"`
	Embedder  Embedder            `yaml:"embedder"`
	Cost      Cost                `yaml:"cost"`
	Providers map[string]Provider `yaml:"providers"`
	Routes    Routes              `yaml:"routes"`
	Patterns  Patterns            `yaml:"patterns"`
	Auth      Auth                `yaml:"auth"`
	Tenancy   Tenancy             `yaml:"tenancy"`
	Dashboard Dashboard           `yaml:"dashboard"`
}

type Server struct {
	Addr string `yaml:"addr"`
}

type Storage struct {
	L2    L2    `yaml:"l2"`
	Redis Redis `yaml:"redis"`
}

type L2 struct {
	Driver string `yaml:"driver"` // bbolt | redis
	Path   string `yaml:"path"`
}

type Redis struct {
	Addr        string `yaml:"addr"`
	Distributed bool   `yaml:"distributed"`
}

type Embedder struct {
	Model string `yaml:"model"`
	Path  string `yaml:"path"`
	Dim   int    `yaml:"dim"`
}

type Cost struct {
	PricesPath string   `yaml:"prices_path"`
	Refresh    Duration `yaml:"refresh"`
}

type Provider struct {
	Upstream   string `yaml:"upstream"`
	APIVersion string `yaml:"api_version,omitempty"`
}

type Routes struct {
	Coalesce RouteCfg `yaml:"coalesce"`
	Tool     RouteCfg `yaml:"tool"`
	Prefix   RouteCfg `yaml:"prefix"`
	Semantic RouteCfg `yaml:"semantic"`
}

// RouteCfg is the union of per-path tunables; only the fields relevant to a
// given path are read.
type RouteCfg struct {
	Mode              Mode     `yaml:"mode"`
	TTL               Duration `yaml:"ttl,omitempty"`
	Strict            bool     `yaml:"strict,omitempty"`
	MinPrefixBytes    int      `yaml:"min_prefix_bytes,omitempty"`
	Confirmations     int      `yaml:"confirmations,omitempty"`
	AnthropicTTL      string   `yaml:"anthropic_ttl,omitempty"`
	GeminiMinExplicit int      `yaml:"gemini_min_explicit_tokens,omitempty"`
	Threshold         float64  `yaml:"threshold,omitempty"`
	Hybrid            Hybrid   `yaml:"hybrid,omitempty"`
}

type Hybrid struct {
	BM25     bool   `yaml:"bm25"`
	RRF      bool   `yaml:"rrf"`
	Reranker string `yaml:"reranker"`
}

// Mode mirrors cache.Mode at the config layer (off|shadow|live).
type Mode string

const (
	ModeOff    Mode = "off"
	ModeShadow Mode = "shadow"
	ModeLive   Mode = "live"
)

type Patterns struct {
	ReasoningNormalize bool          `yaml:"reasoning_normalize"`
	ToolSelection      ToolSelection `yaml:"tool_selection"`
	FailureCache       FailureCache  `yaml:"failure_cache"`
}

type ToolSelection struct {
	Mode         Mode    `yaml:"mode"`
	Threshold    string  `yaml:"threshold"` // "learned" or a float as string
	ShadowSample float64 `yaml:"shadow_sample"`
}

type FailureCache struct {
	Mode   Mode     `yaml:"mode"`
	TTL    Duration `yaml:"ttl"`
	Jitter bool     `yaml:"jitter"`
}

// Duration is a time.Duration that (un)marshals from human-friendly strings
// such as "5m" or "24h" in YAML, falling back to a bare integer interpreted as
// nanoseconds. yaml.v3 has no native duration-string support, so this type
// makes the documented config format (PLAN.md §16) actually loadable.
type Duration time.Duration

// D returns the underlying time.Duration.
func (d Duration) D() time.Duration { return time.Duration(d) }

// UnmarshalYAML parses a duration string ("5m") or an integer (nanoseconds).
func (d *Duration) UnmarshalYAML(value *yaml.Node) error {
	var s string
	if err := value.Decode(&s); err == nil {
		parsed, perr := time.ParseDuration(s)
		if perr != nil {
			return fmt.Errorf("config: invalid duration %q: %w", s, perr)
		}
		*d = Duration(parsed)
		return nil
	}
	var n int64
	if err := value.Decode(&n); err != nil {
		return fmt.Errorf("config: duration must be a string like \"5m\" or integer nanoseconds: %w", err)
	}
	*d = Duration(n)
	return nil
}

// MarshalYAML emits the duration in its human-friendly string form.
func (d Duration) MarshalYAML() (any, error) { return time.Duration(d).String(), nil }

type Auth struct {
	Mode string `yaml:"mode"` // proxy_keys | passthrough
}

type Tenancy struct {
	NamespaceCache bool `yaml:"namespace_cache"`
}

type Dashboard struct {
	Enabled bool   `yaml:"enabled"`
	Path    string `yaml:"path"`
	Auth    bool   `yaml:"auth"`
}

// Default returns a runnable single-binary configuration (PLAN.md §16 defaults).
func Default() Config {
	return Config{
		Server:   Server{Addr: ":8080"},
		Storage:  Storage{L2: L2{Driver: "bbolt", Path: "./agentcache.db"}, Redis: Redis{Distributed: false}},
		Embedder: Embedder{Model: "all-MiniLM-L6-v2", Path: "./models/minilm.onnx", Dim: 384},
		Cost:     Cost{PricesPath: "./model_prices.json", Refresh: Duration(24 * time.Hour)},
		Providers: map[string]Provider{
			"openai-chat":      {Upstream: "https://api.openai.com"},
			"openai-responses": {Upstream: "https://api.openai.com"},
			"anthropic":        {Upstream: "https://api.anthropic.com"},
			"gemini":           {Upstream: "https://generativelanguage.googleapis.com", APIVersion: "v1beta"},
		},
		Routes: Routes{
			Coalesce: RouteCfg{Mode: ModeLive},
			Tool:     RouteCfg{Mode: ModeLive, TTL: Duration(5 * time.Minute), Strict: true},
			Prefix: RouteCfg{Mode: ModeLive, MinPrefixBytes: 1024, Confirmations: 3,
				AnthropicTTL: "1h", GeminiMinExplicit: 2048},
			Semantic: RouteCfg{Mode: ModeShadow, Threshold: 0.95, TTL: Duration(30 * time.Minute),
				Hybrid: Hybrid{BM25: true, RRF: true, Reranker: "feature"}},
		},
		Patterns: Patterns{
			ReasoningNormalize: true,
			ToolSelection:      ToolSelection{Mode: ModeLive, Threshold: "learned", ShadowSample: 0.05},
			FailureCache:       FailureCache{Mode: ModeOff, TTL: Duration(2 * time.Second), Jitter: true},
		},
		Auth:      Auth{Mode: "passthrough"},
		Tenancy:   Tenancy{NamespaceCache: true},
		Dashboard: Dashboard{Enabled: true, Path: "/_ac", Auth: true},
	}
}

// Load reads YAML from path, overlaying onto Default. An empty path returns
// Default unchanged.
func Load(path string) (Config, error) {
	cfg := Default()
	if path == "" {
		return cfg, nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return cfg, fmt.Errorf("read config %q: %w", path, err)
	}
	if err := yaml.Unmarshal(b, &cfg); err != nil {
		return cfg, fmt.Errorf("parse config %q: %w", path, err)
	}
	return cfg, nil
}
