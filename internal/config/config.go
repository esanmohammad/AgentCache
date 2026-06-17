// Package config loads and defaults AgentCache configuration. See PLAN.md §16.
package config

import (
	"bytes"
	"fmt"
	"os"
	"time"

	"gopkg.in/yaml.v3"
)

// Config is the root configuration tree.
type Config struct {
	// SchemaVersion lets a future loader migrate or reject an incompatible config
	// (currently advisory; 0 = unset). See Load's strict unknown-key rejection.
	SchemaVersion int                 `yaml:"schema_version,omitempty"`
	Server        Server              `yaml:"server"`
	Storage       Storage             `yaml:"storage"`
	Embedder      Embedder            `yaml:"embedder"`
	Cost          Cost                `yaml:"cost"`
	Providers     map[string]Provider `yaml:"providers"`
	Routes        Routes              `yaml:"routes"`
	Patterns      Patterns            `yaml:"patterns"`
	Learning      Learning            `yaml:"learning"`
	Auth          Auth                `yaml:"auth"`
	Tenancy       Tenancy             `yaml:"tenancy"`
	Dashboard     Dashboard           `yaml:"dashboard"`
	Validity      Validity            `yaml:"validity"`
	ControlPlane  ControlPlane        `yaml:"control_plane"`
	Security      Security            `yaml:"security"`
	Admin         Admin               `yaml:"admin"`
	Obs           Obs                 `yaml:"obs"`
}

// Obs configures observability (M19): request-id forwarding, OpenTelemetry
// tracing (built only with -tags otel; the no-op default ignores it), and the
// structured audit log. Correlation + audit are ON by default (chi + slog, no
// added dependency); tracing needs -tags otel + a configured endpoint.
type Obs struct {
	// ForwardRequestID copies the correlation id into an outbound
	// X-AgentCache-Request-Id header on upstream requests. It carries neither the
	// tenant nor any credential. Default ON.
	ForwardRequestID bool    `yaml:"forward_request_id"`
	Tracing          Tracing `yaml:"tracing,omitempty"`
	Audit            Audit   `yaml:"audit,omitempty"`
}

// Tracing configures OpenTelemetry spans. Effective ONLY in a binary built with
// -tags otel; the default build's NewTracer ignores it (no-op). Even under -tags
// otel, Enabled=false keeps tracing off.
type Tracing struct {
	Enabled     bool    `yaml:"enabled"`
	Endpoint    string  `yaml:"endpoint,omitempty"`     // OTLP collector (otel build); empty => spans to the logger
	ServiceName string  `yaml:"service_name,omitempty"` // resource service.name (default "agentcache")
	SampleRatio float64 `yaml:"sample_ratio,omitempty"` // (0,1) head ratio; <=0 or >=1 => always sample
}

// Audit toggles the structured audit log (mode changes, key mint/revoke, auth
// denials, purges). Records go to slog (and an optional sink wired in code).
// Default ON; it never carries a credential (auth denials log a key fingerprint).
type Audit struct {
	Enabled bool `yaml:"enabled"`
}

// Security configures M18's default-off encryption-at-rest and PII redaction.
// Both are zero/false in Default(); enabling either is an explicit opt-in that
// preserves isolation and the static binary.
type Security struct {
	Encryption Encryption `yaml:"encryption"`
	Redaction  Redaction  `yaml:"redaction"`
}

// Encryption wraps the durable cache tier (bbolt / shared Redis) with AES-256-GCM
// at rest. The key is 64 hex chars or base64 (32 bytes); set exactly one of Key /
// KeyFile. Enabling encryption invalidates a pre-existing plaintext DB (old values
// read as clean misses and re-populate sealed) — point it at a fresh path.
type Encryption struct {
	Enabled bool   `yaml:"enabled"`
	Key     string `yaml:"key,omitempty"`      // inline 64-hex or base64 (never logged)
	KeyFile string `yaml:"key_file,omitempty"` // path to a file holding the key
}

// Redaction scrubs PII at the cache Store boundary: the request is scrubbed before
// keying and the response is stored as a scrubbed copy (the client still gets the
// true upstream bytes). Deterministic and LOSSY (changes the keyspace), so off by
// default.
type Redaction struct {
	Enabled     bool     `yaml:"enabled"`
	Emails      bool     `yaml:"emails,omitempty"`
	Phones      bool     `yaml:"phones,omitempty"`
	CreditCards bool     `yaml:"credit_cards,omitempty"`
	IPs         bool     `yaml:"ips,omitempty"`
	Patterns    []string `yaml:"patterns,omitempty"`    // extra custom regexes
	Placeholder string   `yaml:"placeholder,omitempty"` // default "[REDACTED]"
}

// Admin configures the token-gated operations API (M18): tenant-scoped purge and
// runtime proxy-key management. Mounted ONLY when Enabled && Token != "" (fail
// closed). Purge gates the /admin/purge routes specifically.
type Admin struct {
	Enabled bool   `yaml:"enabled"`
	Token   string `yaml:"token,omitempty"`
	Purge   bool   `yaml:"purge,omitempty"`
}

// ControlPlane configures the durable + cluster-global mode control plane (M17),
// with per-route versioned convergence (M24): whether per-route mode overrides and
// per-path defaults survive restarts (and, when storage.redis.distributed is also
// on, propagate across the cluster, converging via last-writer-wins by version).
// Default ON: drift demotions and dashboard kill-switches persist and replay at
// boot. NOTE: with durable state, the persisted state — not the config file — is
// authoritative for modes; clear the control-plane keys (the "acmode:r:"/"acmode:d:"
// prefixes, e.g. a fresh bbolt path or FLUSH of those Redis keys) to make the config
// authoritative again. Set durable:false for a purely in-memory registry.
type ControlPlane struct {
	// Durable persists the mode registry (drift demotions, dashboard kill-switches)
	// to the configured L2 and replays it at boot. With storage.redis.distributed
	// it also broadcasts changes over the agentcache.modes bus channel. Without
	// distributed it is restart-durability on bbolt with no cross-instance leg.
	Durable bool `yaml:"durable"`
}

// Validity configures the cacheability gate (M15): which successful upstream
// responses are unsafe to cache and must be forwarded uncached. Defaults are all
// on — they reject responses that are demonstrably wrong to replay, and the
// failure mode is forward-uncached (safe).
type Validity struct {
	Enabled            bool `yaml:"enabled"`
	RejectEmptyContent bool `yaml:"reject_empty_content"`
	RejectTruncated    bool `yaml:"reject_truncated"`
	RejectSafety       bool `yaml:"reject_safety"`
	RejectSoftError    bool `yaml:"reject_soft_error"`
}

type Server struct {
	Addr string `yaml:"addr"`
	// ReadHeaderTimeout / ReadTimeout / IdleTimeout bound the inbound connection
	// against slow clients (Slowloris) and leaked keep-alives. There is
	// deliberately NO WriteTimeout: a global write deadline would truncate long
	// SSE streams (the streaming feature). Per-stream deadlines are opt-in via
	// StreamWriteTimeout (0 = none).
	ReadHeaderTimeout  Duration `yaml:"read_header_timeout,omitempty"`
	ReadTimeout        Duration `yaml:"read_timeout,omitempty"`
	IdleTimeout        Duration `yaml:"idle_timeout,omitempty"`
	ShutdownGrace      Duration `yaml:"shutdown_grace,omitempty"`
	StreamWriteTimeout Duration `yaml:"stream_write_timeout,omitempty"`
	// MaxBodyBytes caps the request body (http.MaxBytesReader); oversized bodies
	// get 413. 0 disables the cap.
	MaxBodyBytes int64 `yaml:"max_body_bytes,omitempty"`
	// MaxInFlight bounds concurrently-handled provider requests; over the cap the
	// request is shed with 503 (never a cached body). 0 = unlimited. Health and
	// metrics endpoints are never subject to this.
	MaxInFlight int `yaml:"max_in_flight,omitempty"`
	// MaxUpstreamConcurrency bounds concurrent upstream round-trips. 0 = unlimited.
	MaxUpstreamConcurrency int `yaml:"max_upstream_concurrency,omitempty"`
	// TLS enables in-binary TLS/mTLS termination (M18). Default off (plain HTTP).
	TLS TLS `yaml:"tls,omitempty"`
}

// TLS configures in-binary TLS (and optional mTLS) for the proxy listener (M18).
// When Enabled, the server serves HTTPS using CertFile/KeyFile; a non-empty
// ClientCAFile additionally requires and verifies a client certificate (mTLS).
type TLS struct {
	Enabled      bool   `yaml:"enabled"`
	CertFile     string `yaml:"cert_file,omitempty"`
	KeyFile      string `yaml:"key_file,omitempty"`
	ClientCAFile string `yaml:"client_ca_file,omitempty"` // set => require+verify client certs (mTLS)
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
	// InvalidateOnOverwrite broadcasts an invalidation when a Set rewrites an
	// existing key with different bytes, so peers drop their stale L1 (M15).
	// Default off — cache keys are content-deterministic, so this only matters for
	// a deliberate same-key content change.
	InvalidateOnOverwrite bool `yaml:"invalidate_on_overwrite,omitempty"`
	// Password / DB / TLS harden the Redis connection (M18). Password is the AUTH
	// secret (never logged); DB is the logical database index; TLS dials over TLS
	// (system root CAs). All default to off/empty/0.
	Password string `yaml:"password,omitempty"`
	DB       int    `yaml:"db,omitempty"`
	TLS      bool   `yaml:"tls,omitempty"`
}

// EmbedderRemote is the provider value selecting the OpenAI-compatible HTTP
// embeddings backend (internal/embed/remote.go).
const EmbedderRemote = "remote"

type Embedder struct {
	// Provider selects the backend: "bag" (default, dependency-free lexical
	// baseline — captures token overlap, NOT meaning), "onnx" (real MiniLM,
	// requires building with -tags onnx), or "remote" (an OpenAI-compatible
	// /v1/embeddings HTTP backend — pure-Go, on-when-configured, billable). An
	// unknown provider fails at boot.
	Provider string `yaml:"provider,omitempty"`
	Model    string `yaml:"model"`
	Path     string `yaml:"path"`
	Dim      int    `yaml:"dim"`
	// AllowBagLive must be explicitly true to run the semantic lane LIVE on the
	// bag baseline. Otherwise a live semantic default is demoted to shadow at boot
	// (paraphrases miss and lexical negations can false-hit on the baseline).
	AllowBagLive bool `yaml:"allow_bag_live,omitempty"`
	// Remote backend (provider: remote) settings. Endpoint is the OpenAI-compatible
	// /v1/embeddings URL (e.g. OpenAI, or a local Ollama/vLLM/TEI server) and Dim
	// must match the model's output size. APIKeyEnv names the env var holding the key
	// (never the key itself; empty => no auth header, for a local server). Timeout
	// bounds each embed (default 10s). Normalize is advisory — remote always
	// L2-normalizes (the vector index requires unit vectors).
	Endpoint  string   `yaml:"endpoint,omitempty"`
	APIKeyEnv string   `yaml:"api_key_env,omitempty"`
	Timeout   Duration `yaml:"timeout,omitempty"`
	Normalize bool     `yaml:"normalize,omitempty"`
	// MaxInputChars caps the input the remote embedder sends, keeping the TAIL when
	// over the cap (0 = no cap, the default). Small local embedders have a hard
	// context window (≈2k tokens for nomic-embed-text); an over-long agent prompt
	// makes the endpoint reject the whole call (HTTP 400) and the semantic lane
	// caches nothing. Set this to roughly the model's window in characters
	// (≈4 chars/token, so ~6000 for a 2k-token model) so big prompts still embed.
	MaxInputChars int `yaml:"max_input_chars,omitempty"`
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
	Mode           Mode     `yaml:"mode"`
	TTL            Duration `yaml:"ttl,omitempty"`
	Strict         bool     `yaml:"strict,omitempty"`
	MinPrefixBytes int      `yaml:"min_prefix_bytes,omitempty"`
	Confirmations  int      `yaml:"confirmations,omitempty"`
	// Window is the prefix detector's rolling per-(tenant,caller) body window
	// (M16); a stable common prefix must persist across Confirmations of these.
	// Read by routes.prefix only (default 8).
	Window            int    `yaml:"window,omitempty"`
	AnthropicTTL      string `yaml:"anthropic_ttl,omitempty"`
	GeminiMinExplicit int    `yaml:"gemini_min_explicit_tokens,omitempty"`
	// GeminiExplicitCache enables the Gemini EXPLICIT cachedContents lane (M23) on
	// the prefix route: on a confirmed stable prefix the proxy asynchronously creates
	// a cachedContents resource for the request's systemInstruction+tools and
	// references it on later requests (stripping those fields from the outbound body).
	// Default OFF — it is BILLABLE (Gemini charges for cached-content storage) and
	// makes outbound API calls, so it is on-when-configured, not a hidden flag. Read
	// by routes.prefix only; requires mode: live and is fail-open (never serves from
	// cache, never affects the cache key).
	GeminiExplicitCache bool `yaml:"gemini_explicit_cache,omitempty"`
	// GeminiCacheTTL is the lifetime of a created cachedContents resource (M23). The
	// manager recreates a resource before this elapses. Default 1h when unset.
	GeminiCacheTTL Duration `yaml:"gemini_cache_ttl,omitempty"`
	Threshold      float64  `yaml:"threshold,omitempty"`
	Hybrid         Hybrid   `yaml:"hybrid,omitempty"`
	// NegationGuard enables the antonym/negation serve veto on the semantic lane
	// (turns a hit into a miss when query and candidate differ in a negation/antonym
	// token). Default ON (a safety veto). Read by routes.semantic only.
	NegationGuard bool `yaml:"negation_guard"`
	// MaxVectors caps the per-namespace brute vector index (M22.8); when a new
	// entry would exceed it the least-recently-written vector is evicted, bounding
	// memory/latency as a real embedder grows the corpus. Default 50000; 0 =
	// unbounded. Read by routes.semantic only.
	MaxVectors int `yaml:"max_vectors,omitempty"`
	// Index selects the per-namespace vector-index backend (Tier-2). "" or "brute"
	// (default) uses the exact O(n) brute-force cosine scan; "hnsw" (alias "nsw") uses
	// the in-process single-layer Navigable Small World ANN index (store.NSW), whose
	// search cost stays near-constant as a namespace's corpus grows — opt-in for large
	// corpora. The ANN index is APPROXIMATE: a recall miss only yields a cache miss
	// (never a wrong/cross-tenant serve), and it is built per-namespace exactly like
	// brute, so tenant isolation is unchanged. MaxVectors applies to both. Read by
	// routes.semantic only.
	Index string `yaml:"index,omitempty"`
	// ServeVerifier configures the second-stage content-aware serve gate (Tier-0
	// #1): an LLM judge that, on a would-be live hit, decides whether the cached
	// answer actually applies and VETOES (forwards) on a no — what lets the lane
	// serve live safely despite cosine being unable to separate entity swaps.
	// Default off. Read by routes.semantic only.
	ServeVerifier ServeVerifier `yaml:"serve_verifier,omitempty"`
}

// ServeVerifier configures the semantic lane's second-stage LLM-judge veto. It
// calls an OpenAI-compatible /v1/chat/completions endpoint (a local Ollama/vLLM
// server or a cloud model). Billable + adds latency to a hit, so it is default-off /
// on-when-configured. The key (api_key_env) is never logged; the verifier fails
// toward forwarding (a judge error/timeout vetoes the serve, never 5xxs or serves
// stale).
type ServeVerifier struct {
	Enabled   bool     `yaml:"enabled"`
	Endpoint  string   `yaml:"endpoint,omitempty"`    // OpenAI-compatible /v1/chat/completions URL
	Model     string   `yaml:"model,omitempty"`       // judge model (a small instruct model is enough, e.g. gemma3:4b)
	APIKeyEnv string   `yaml:"api_key_env,omitempty"` // env var holding the key; empty => no auth (local server)
	Timeout   Duration `yaml:"timeout,omitempty"`     // per-verdict timeout (default 5s)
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

// Learning configures the shadow/learning & safety layer (PLAN.md §10): the
// threshold learner, adaptive TTL, drift auto-demote, and the permanent shadow
// sampling on live routes.
type Learning struct {
	// TargetMatchRate is the precision the threshold learner calibrates to: it
	// picks the lowest similarity whose match-rate clears this bar (default 0.995).
	TargetMatchRate float64 `yaml:"target_match_rate"`
	// MinSupport is the minimum number of samples on a route before a learned
	// threshold or a drift demotion is acted on (default 50).
	MinSupport int `yaml:"min_support"`
	// FPBudget is the projected false-positive ceiling the adaptive-TTL controller
	// keeps under when sizing TTLs (default 0.01).
	FPBudget float64 `yaml:"fp_budget"`
	// DriftBar is the live match-rate below which a route is auto-demoted to
	// shadow (default 0.98).
	DriftBar float64 `yaml:"drift_bar"`
	// LiveSampleRate is the fraction of live hits re-checked against upstream to
	// feed drift detection — the permanent shadow sample (default 0.05).
	LiveSampleRate float64 `yaml:"live_sample_rate"`
	// Window is the per-route rolling sample capacity (default 500).
	Window int `yaml:"window"`
	// TTLMin / TTLMax bound the adaptive TTL (defaults 1m / 1h).
	TTLMin Duration `yaml:"ttl_min"`
	TTLMax Duration `yaml:"ttl_max"`
	// AdaptiveTTL, when true, sizes tool & semantic store TTLs from the live
	// shadow match-rate (shrinking under fp_budget) instead of the static
	// configured TTL. Default ON, and fail-safe: it returns the base TTL until a
	// route reaches min_support shadow samples, so it never shortens a TTL without
	// evidence.
	AdaptiveTTL bool `yaml:"adaptive_ttl"`
	// SampleRoutePerMin caps the permanent live shadow sampling rate per route
	// (samples/min); SampleUSDPerMin caps the global estimated USD/min spent on the
	// billable sample re-calls. Both 0 = unlimited (today's behavior — sampling is
	// gated only by live_sample_rate). The ceiling is soft (checked before each
	// sample's actual spend is known). See shadow.samplingGovernor (M20).
	SampleRoutePerMin int     `yaml:"sample_route_per_min"`
	SampleUSDPerMin   float64 `yaml:"sample_usd_per_min"`
	// EnablePromotion turns on shadow→live AUTO-PROMOTION (the symmetric half of
	// drift demote): a shadow route whose production false-positive signal proves it
	// is safe to serve is automatically flipped to live. Default OFF — promoting a
	// route to live serving is the highest-consequence automated action, so it is
	// strictly opt-in. Requires LiveSampleRate>0 (a route that cannot be re-checked
	// must not be auto-promoted) and PromoteBar>DriftBar (the anti-flap dead-band),
	// or it stays disabled.
	EnablePromotion bool `yaml:"enable_promotion"`
	// PromoteBar is the SrcShadow match-rate a route must reach to be auto-promoted.
	// It MUST exceed DriftBar (the dead-band that prevents live↔shadow flapping).
	// Default 0.99 (vs DriftBar 0.98). Only deterministic routes (tool-selection,
	// structured/low-temp outputs) reach it — free-form chat never promotes, by design.
	PromoteBar float64 `yaml:"promote_bar"`
	// MinPromoteSupport is the minimum shadow sample count a model needs before its
	// rate is trusted for promotion. Default 100 — larger than MinSupport (50) so
	// promotion is slower/more-evidenced than demotion.
	MinPromoteSupport int `yaml:"min_promote_support"`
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
	// Keys seeds the proxy-key store at boot (proxy_keys mode). Each entry maps a
	// minted proxy key to a tenant, the real upstream provider credential to
	// forward, and an optional per-minute request quota. The dashboard can mint or
	// revoke keys at runtime on top of these.
	Keys  []KeyEntry `yaml:"keys,omitempty"`
	Quota Quota      `yaml:"quota,omitempty"`
}

// Quota configures the per-tenant request limiter (M20). The default is a
// per-instance token bucket with a reaper that evicts idle tenants. Distributed
// turns on a Redis-backed limiter (requires storage.redis.distributed) that
// fails OPEN to the in-process limiter on a Redis error. PassthroughPerMin, when
// >0, applies a quota in passthrough mode too (0 = unlimited, today's default).
type Quota struct {
	Window            Duration `yaml:"window,omitempty"`              // bucket window (default 1m)
	IdleTTL           Duration `yaml:"idle_ttl,omitempty"`            // evict a tenant bucket idle this long (default 10m)
	Distributed       bool     `yaml:"distributed,omitempty"`         // Redis-backed (needs storage.redis.distributed); fail-open
	PassthroughPerMin int      `yaml:"passthrough_per_min,omitempty"` // per-tenant req/min in passthrough mode (0 = unlimited)
}

// KeyEntry is a seeded proxy-key record (see Auth.Keys).
type KeyEntry struct {
	Key         string `yaml:"key"`
	Tenant      string `yaml:"tenant"`
	UpstreamKey string `yaml:"upstream_key"`
	QuotaPerMin int    `yaml:"quota_per_min,omitempty"`
}

type Tenancy struct {
	NamespaceCache bool `yaml:"namespace_cache"`
}

type Dashboard struct {
	Enabled bool   `yaml:"enabled"`
	Path    string `yaml:"path"`
	Auth    bool   `yaml:"auth"`
	// Token is the shared secret required to reach the dashboard when Auth is true
	// (presented as `Authorization: Bearer <token>`, `X-Dashboard-Token`, or
	// `?token=`). When Auth is true and Token is empty the dashboard is NOT mounted
	// (fail closed — never expose the control plane unauthenticated).
	Token string `yaml:"token,omitempty"`
}

// Default returns a runnable single-binary configuration (PLAN.md §16 defaults).
func Default() Config {
	return Config{
		Server: Server{
			Addr:                   ":8080",
			ReadHeaderTimeout:      Duration(10 * time.Second),
			ReadTimeout:            Duration(60 * time.Second),
			IdleTimeout:            Duration(120 * time.Second),
			ShutdownGrace:          Duration(25 * time.Second),
			StreamWriteTimeout:     0, // none — never truncate SSE
			MaxBodyBytes:           32 << 20,
			MaxInFlight:            0, // unlimited
			MaxUpstreamConcurrency: 0, // unlimited
		},
		Storage:  Storage{L2: L2{Driver: "bbolt", Path: "./agentcache.db"}, Redis: Redis{Distributed: false}},
		Embedder: Embedder{Provider: "bag", Model: "all-MiniLM-L6-v2", Path: "./models/minilm.onnx", Dim: 384},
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
			Prefix: RouteCfg{Mode: ModeLive, MinPrefixBytes: 1024, Confirmations: 3, Window: 8,
				AnthropicTTL: "1h", GeminiMinExplicit: 2048},
			Semantic: RouteCfg{Mode: ModeShadow, Threshold: 0.95, TTL: Duration(30 * time.Minute),
				NegationGuard: true, MaxVectors: 50000,
				Hybrid: Hybrid{BM25: true, RRF: true, Reranker: "feature"}},
		},
		Patterns: Patterns{
			ReasoningNormalize: true,
			ToolSelection:      ToolSelection{Mode: ModeLive, Threshold: "learned", ShadowSample: 0.05},
			FailureCache:       FailureCache{Mode: ModeOff, TTL: Duration(2 * time.Second), Jitter: true},
		},
		Learning: Learning{
			TargetMatchRate: 0.995,
			MinSupport:      50,
			FPBudget:        0.01,
			DriftBar:        0.98,
			LiveSampleRate:  0.05,
			Window:          500,
			TTLMin:          Duration(time.Minute),
			TTLMax:          Duration(time.Hour),
			AdaptiveTTL:     true,
			// Auto-promotion is OFF by default (the one safe-default exception: flipping a
			// route to live serving is too consequential to default on). These are the
			// values used WHEN an operator sets enable_promotion: true.
			EnablePromotion:   false,
			PromoteBar:        0.99,
			MinPromoteSupport: 100,
		},
		Auth:      Auth{Mode: "passthrough", Quota: Quota{Window: Duration(time.Minute), IdleTTL: Duration(10 * time.Minute)}},
		Tenancy:   Tenancy{NamespaceCache: true},
		Dashboard: Dashboard{Enabled: true, Path: "/_ac", Auth: true},
		Validity: Validity{
			Enabled: true, RejectEmptyContent: true, RejectTruncated: true,
			RejectSafety: true, RejectSoftError: true,
		},
		ControlPlane: ControlPlane{Durable: true},
		Obs: Obs{
			ForwardRequestID: true,
			Tracing:          Tracing{ServiceName: "agentcache"},
			Audit:            Audit{Enabled: true},
		},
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
	// Strict decoding (M22.5): reject unknown keys so a fat-fingered field (e.g. a
	// mistyped security toggle) fails loudly at boot instead of silently leaving a
	// feature off. Decodes onto the already-defaulted cfg, overlaying present keys.
	dec := yaml.NewDecoder(bytes.NewReader(b))
	dec.KnownFields(true)
	if err := dec.Decode(&cfg); err != nil {
		return cfg, fmt.Errorf("parse config %q: %w", path, err)
	}
	return cfg, nil
}
