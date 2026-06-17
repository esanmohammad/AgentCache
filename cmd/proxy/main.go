// Command proxy is the AgentCache single-binary entrypoint.
package main

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"

	"agentcache/internal/admin"
	"agentcache/internal/auth"
	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/prefix"
	"agentcache/internal/cache/semantic"
	"agentcache/internal/cache/tool"
	"agentcache/internal/cache/validity"
	"agentcache/internal/classifier"
	"agentcache/internal/config"
	"agentcache/internal/controlplane"
	"agentcache/internal/cost"
	"agentcache/internal/dashboard"
	"agentcache/internal/embed"
	"agentcache/internal/gemcache"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
	"agentcache/internal/proxy"
	"agentcache/internal/redact"
	"agentcache/internal/shadow"
	"agentcache/internal/store"
	"agentcache/internal/verify"
)

func main() {
	cfgPath := flag.String("config", "", "path to agentcache.yaml (optional; defaults apply)")
	flag.Parse()

	log := obs.NewLogger()

	cfg, err := config.Load(*cfgPath)
	if err != nil {
		log.Error("load config", "err", err)
		os.Exit(1)
	}
	// Boot capability self-check (M13): warn loudly when config advertises a
	// capability the binary does not provide (e.g. an ONNX model path while the
	// bag baseline is in use). The effective embedder defaults to "bag"; a
	// provider=onnx that the build can't satisfy fails hard in buildServer below.
	embedderName := cfg.Embedder.Provider
	if embedderName == "" {
		embedderName = "bag"
	}
	for _, msg := range config.Warnings(cfg, embedderName) {
		log.Warn("config capability check", "warning", msg)
	}

	srv, _, shutdown, err := buildServer(cfg, log)
	if err != nil {
		log.Error("build server", "err", err)
		os.Exit(1)
	}
	run(srv, shutdown, cfg, log)
}

// buildServer wires the entire proxy and returns the configured *http.Server, a
// readiness probe (pings the live L2), and a shutdown closure that releases every
// resource in reverse construction order. It is extracted from main so the server
// lifecycle is testable without flag parsing or signal handling.
func buildServer(cfg config.Config, log *slog.Logger) (*http.Server, func(context.Context) error, func(), error) {
	metrics := obs.NewMetrics()

	// Cancelable context for distributed pub/sub subscriptions; cancelled first on
	// shutdown so the Listen goroutines stop before their backends close.
	ctx, cancelDist := context.WithCancel(context.Background())

	// Observability (M19): the structured audit log (default off) and the tracer.
	// The tracer is the zero-cost no-op unless the binary is built with -tags otel
	// AND obs.tracing.enabled; neither adds a dependency to the default build. Built
	// early so the shutdown closure (below) can flush the tracer and so eng/handler/
	// dashboard can be wired with them.
	var audit *obs.AuditLog
	if cfg.Obs.Audit.Enabled {
		audit = obs.NewAuditLog(log, nil)
		log.Info("audit log enabled")
	}
	tracer, terr := obs.NewTracer(obs.TracerConfig{
		Enabled:     cfg.Obs.Tracing.Enabled,
		Endpoint:    cfg.Obs.Tracing.Endpoint,
		ServiceName: cfg.Obs.Tracing.ServiceName,
		SampleRatio: cfg.Obs.Tracing.SampleRatio,
	})
	if terr != nil {
		cancelDist()
		return nil, nil, nil, fmt.Errorf("init tracer: %w", terr)
	}

	// Storage: L1 ristretto over an L2 that is either local bbolt (single-binary
	// default) or a shared Redis (opt-in distributed mode, PLAN.md §8). In
	// distributed mode a coordination bus keeps each instance's L1 coherent and
	// hydrates the semantic vector index across instances.
	l1, err := store.NewRistretto(1 << 28) // ~256MB cost budget
	if err != nil {
		cancelDist()
		return nil, nil, nil, fmt.Errorf("init L1: %w", err)
	}

	var kv store.KV
	var rkv *store.Redis
	var bus store.Bus
	var l2 *store.Bbolt
	var ready func(context.Context) error
	// cpDurable is the RAW durable backend handed to the control plane (M24): the
	// shared Redis in distributed mode (a store.VersionedKV, so the per-route CAS is
	// atomic cluster-wide) or the local bbolt otherwise. Deliberately NOT the
	// encrypted/tiered cache wrapper — mode flags are not user data, and a raw handle
	// keeps the version header visible to the CAS and reads fresh (no L1 staleness).
	var cpDurable store.KV

	// Encryption-at-rest (M18, default off): seal the DURABLE tier (bbolt / shared
	// Redis) with AES-256-GCM. L1 (RAM) stays plaintext — encryption protects data
	// at rest, and sealing in-memory would only burn CPU. The key is loaded once and
	// never logged. sealDurable wraps a durable KV, or returns it unchanged when off.
	var encKey []byte
	if cfg.Security.Encryption.Enabled {
		encKey, err = store.LoadEncryptionKey(cfg.Security.Encryption.Key, cfg.Security.Encryption.KeyFile)
		if err != nil {
			cancelDist()
			l1.Close()
			return nil, nil, nil, fmt.Errorf("encryption: %w", err)
		}
	}
	sealDurable := func(inner store.KV) (store.KV, error) {
		if encKey == nil {
			return inner, nil
		}
		return store.NewEncrypted(inner, encKey)
	}

	if cfg.Storage.Redis.Distributed && cfg.Storage.Redis.Addr != "" {
		var redisTLS *tls.Config
		if cfg.Storage.Redis.TLS {
			redisTLS = &tls.Config{MinVersion: tls.VersionTLS12}
		}
		rkv, err = store.NewRedisWithOptions(cfg.Storage.Redis.Addr, cfg.Storage.Redis.Password, cfg.Storage.Redis.DB, redisTLS)
		if err != nil {
			cancelDist()
			l1.Close()
			return nil, nil, nil, fmt.Errorf("init redis L2: %w", err)
		}
		bus = store.NewRedisBus(rkv.Client())
		sharedL2, serr := sealDurable(rkv)
		if serr != nil {
			cancelDist()
			_ = rkv.Close()
			l1.Close()
			return nil, nil, nil, fmt.Errorf("encrypt redis L2: %w", serr)
		}
		dist := store.NewDistributed(l1, sharedL2, bus)
		dist.SetInvalidateOnOverwrite(cfg.Storage.Redis.InvalidateOnOverwrite)
		if lerr := dist.Listen(ctx); lerr != nil {
			cancelDist()
			_ = bus.Close()
			_ = rkv.Close()
			l1.Close()
			return nil, nil, nil, fmt.Errorf("listen invalidations: %w", lerr)
		}
		kv = dist
		cpDurable = rkv // raw shared Redis: atomic VersionedKV CAS + Scanner, unencrypted
		rc := rkv
		ready = func(c context.Context) error { return rc.Client().Ping(c).Err() }
		log.Info("distributed mode", "redis", cfg.Storage.Redis.Addr, "tls", cfg.Storage.Redis.TLS)
	} else {
		l2b, oerr := store.OpenBbolt(cfg.Storage.L2.Path)
		if oerr != nil {
			cancelDist()
			l1.Close()
			return nil, nil, nil, fmt.Errorf("init L2: %w", oerr)
		}
		l2 = l2b
		sealedL2, serr := sealDurable(l2)
		if serr != nil {
			cancelDist()
			_ = l2.Close()
			l1.Close()
			return nil, nil, nil, fmt.Errorf("encrypt L2: %w", serr)
		}
		kv = store.NewTiered(l1, sealedL2)
		cpDurable = l2 // raw bbolt: Scanner; the control plane versions via cp.mu RCW (single writer)
		bdb := l2
		// A Get on a missing key returns ok=false,err=nil, so a nil error means the
		// DB file is open and reachable. The probe uses the RAW bbolt (the "_readyz"
		// key is never an encrypted value), so it works regardless of encryption.
		ready = func(c context.Context) error { _, _, e := bdb.Get(c, "_readyz"); return e }
	}
	if encKey != nil {
		log.Info("encryption-at-rest enabled (AES-256-GCM, durable tier)")
	}

	// quotaClose stops the in-process quota limiter's reaper goroutine (M20). It is
	// assigned when the limiter is built (below) and is a no-op until then, so the
	// shutdown closure — defined here, before the limiter — can call it safely.
	quotaClose := func() {}

	// shutdown releases resources in reverse construction order: stop pub/sub
	// first (cancel ctx), then close the bus, Redis, bbolt, and finally L1.
	shutdown := func() {
		cancelDist()
		quotaClose()
		// Flush any buffered trace spans before releasing backends (no-op in the
		// default build). Bounded so a stuck exporter can't hang shutdown.
		tctx, tcancel := context.WithTimeout(context.Background(), 2*time.Second)
		_ = tracer.Shutdown(tctx)
		tcancel()
		if bus != nil {
			_ = bus.Close()
		}
		if rkv != nil {
			_ = rkv.Close()
		}
		if l2 != nil {
			_ = l2.Close()
		}
		l1.Close()
	}

	// Cache paths: exact tool lane (M2) + confidence-gated semantic lane (M4).
	// The semantic embedder is swappable; M4 ships the dependency-free
	// feature-hashing baseline (ONNX MiniLM is the production upgrade — see
	// internal/embed/SPIKE.md for the spike verdict).
	dim := cfg.Embedder.Dim
	if dim <= 0 {
		dim = 384
	}
	emb, eerr := embed.New(embed.Config{
		Provider:      embed.Kind(cfg.Embedder.Provider),
		Model:         cfg.Embedder.Model,
		Path:          cfg.Embedder.Path,
		Dim:           dim,
		Endpoint:      cfg.Embedder.Endpoint,
		APIKeyEnv:     cfg.Embedder.APIKeyEnv,
		Timeout:       cfg.Embedder.Timeout.D(),
		Normalize:     cfg.Embedder.Normalize,
		MaxInputChars: cfg.Embedder.MaxInputChars,
	})
	if eerr != nil {
		// A misconfigured embedder must not boot a silently-broken cache. shutdown()
		// is defined above and closes the durable tier + bus + L1 (each nil-guarded),
		// so use it rather than a partial unwind that would leak l2/rkv/bus.
		shutdown()
		return nil, nil, nil, fmt.Errorf("init embedder: %w", eerr)
	}
	// Size the vector index from the embedder's TRUE dim, not the config, so a
	// backend whose dimensionality differs from cfg.Embedder.Dim can't silently
	// drop every vector (store.Brute drops wrong-length vectors).
	idxDim := emb.Dim()
	if cfg.Embedder.Dim > 0 && idxDim != cfg.Embedder.Dim {
		log.Warn("embedder dim differs from config; using the embedder's", "embedder_dim", idxDim, "config_dim", cfg.Embedder.Dim)
	}
	// Per-namespace vector index, optionally capped with LRU eviction (M22.8) so a
	// real embedder driving corpus growth can't make the index a memory/latency DoS.
	// 0 = unbounded. The backend is selected by routes.semantic.index (Tier-2): the
	// default exact brute-force scan, or the opt-in single-layer NSW ANN index whose
	// search stays near-constant as the corpus grows. Both are built PER-NAMESPACE, so
	// the choice never touches tenant isolation; NSW is approximate (a recall miss is a
	// cache miss, never a wrong serve). An unrecognized value fails loudly at boot.
	maxVec := cfg.Routes.Semantic.MaxVectors
	var newIndex func() store.VectorIndex
	switch strings.ToLower(strings.TrimSpace(cfg.Routes.Semantic.Index)) {
	case "", "brute":
		newIndex = func() store.VectorIndex { return store.NewBruteCapped(idxDim, maxVec) }
	case "hnsw", "nsw":
		log.Info("semantic vector index: single-layer NSW (ANN, approximate)", "max_vectors", maxVec)
		newIndex = func() store.VectorIndex { return store.NewNSWCapped(idxDim, maxVec) }
	default:
		shutdown()
		return nil, nil, nil, fmt.Errorf("routes.semantic.index: unknown value %q (want brute|hnsw)", cfg.Routes.Semantic.Index)
	}
	// embedderIdentity stamps the embedder kind+dim so a distributed peer running a
	// different embedder refuses to hydrate incompatible vectors (M22.9).
	embKind := "bag"
	if d, ok := emb.(embed.Described); ok {
		embKind = string(d.Kind())
	}
	embedderIdentity := embKind + ":" + strconv.Itoa(idxDim)
	semThreshold := cfg.Routes.Semantic.Threshold
	semTTL := cfg.Routes.Semantic.TTL.D()

	var semanticPath cache.Path
	if cfg.Routes.Semantic.Hybrid.BM25 {
		// Hybrid (M5): cosine + BM25 fused by RRF, reranked.
		semanticPath = semantic.NewHybrid(emb, newIndex, kv, semThreshold, semTTL, semantic.DefaultReranker(), 0)
	} else {
		semanticPath = semantic.New(emb, newIndex, kv, semThreshold, semTTL)
	}
	paths := map[cache.Name]cache.Path{
		cache.PathTool:     tool.New(kv, cfg.Routes.Tool.TTL.D()),
		cache.PathSemantic: semanticPath,
	}
	// Runtime-mutable mode registry: the classifier reads it per request and the
	// shadow drift detector can demote a live route to shadow through it.
	modesReg := cache.NewModes(map[cache.Name]cache.Mode{
		cache.PathTool: cache.Mode(string(cfg.Routes.Tool.Mode)),
		// PathPrefix is an assist lane (Pattern 1), not a serve-from-cache lane: the
		// classifier never selects it, but registering it here lets the dashboard
		// flip its mode and gates native-cache injection (off|shadow|live).
		cache.PathPrefix:   cache.Mode(string(cfg.Routes.Prefix.Mode)),
		cache.PathSemantic: cache.Mode(string(cfg.Routes.Semantic.Mode)),
	})
	// Stamp this process's origin id BEFORE any mutation (M24), so every versioned
	// mode event — including the embedder-safety demotion below — carries it. Harmless
	// without a control plane (no peer to tiebreak against).
	modesReg.SetNodeID(controlPlaneNodeID())
	// Refuse to serve the semantic lane LIVE on the lexical bag baseline unless
	// explicitly allowed (M14): paraphrases miss and a one-token negation can
	// false-hit, so a live serve off the baseline is unsafe. Demotes to shadow.
	enforceEmbedderSafety(emb, modesReg, cfg.Embedder.AllowBagLive, log)
	// Serve-TIME enforcement of the same invariant (M22.6): on the bag baseline
	// without allow_bag_live, the semantic lane must NEVER serve a live hit, even if
	// a config edit, a dashboard toggle, or a hydrated/broadcast control-plane
	// override (M17) flips the route to live. The boot demotion above is a UX signal;
	// this is the durable guarantee (it survives any later mode change). Shadow
	// observation is unaffected.
	if !cfg.Embedder.AllowBagLive {
		if d, ok := emb.(embed.Described); !ok || d.Kind() == embed.KindBag {
			if sp, ok := semanticPath.(*semantic.Path); ok {
				sp.SetRefuseLiveServe(true)
			}
		}
	}
	// Optional negation/antonym serve veto (M14, default off).
	if cfg.Routes.Semantic.NegationGuard {
		if sp, ok := semanticPath.(*semantic.Path); ok {
			sp.SetNegationGuard(true)
		}
	}
	// Optional second-stage LLM-judge serve verifier (Tier-0 #1, default off): a
	// content-aware gate that lets the lane serve live safely despite cosine being
	// unable to separate entity-swap near-duplicates. On-when-configured (billable +
	// adds hit latency); the judge credential is read from api_key_env, never logged.
	if cfg.Routes.Semantic.ServeVerifier.Enabled {
		if sp, ok := semanticPath.(*semantic.Path); ok {
			sv := cfg.Routes.Semantic.ServeVerifier
			judge, jerr := verify.New(verify.Config{
				Endpoint: sv.Endpoint, Model: sv.Model, APIKeyEnv: sv.APIKeyEnv, Timeout: sv.Timeout.D(),
			})
			if jerr != nil {
				shutdown()
				return nil, nil, nil, fmt.Errorf("init serve verifier: %w", jerr)
			}
			sp.SetServeVerifier(judge)
			log.Info("semantic serve verifier enabled", "endpoint", sv.Endpoint, "model", sv.Model)
		}
	}

	// Durable + cluster-global control plane (M17, default off). Installed AFTER
	// enforceEmbedderSafety so that guard's per-instance semantic demotion is local
	// (cp is still nil) and never broadcast cluster-wide. Hydrate runs here (before
	// serving) since run() has no post-Listen hook: it replays persisted overrides
	// ON TOP of the config-seeded defaults, so a persisted drift demotion / kill
	// switch wins over a config-live default while untouched routes keep theirs.
	// kv is the durable store (shared Redis in distributed mode, local bbolt
	// otherwise); bus is non-nil only in distributed mode (the cross-instance leg).
	// All failures fall back to the in-memory registry — never fatal.
	if cfg.ControlPlane.Durable {
		// The control plane uses the RAW durable backend (cpDurable), not the
		// encrypted/tiered cache kv: mode flags are not user data, and a raw handle
		// keeps the per-route version CAS atomic + the version header readable. The
		// node id (the M24 version tiebreak) was already set right after NewModes.
		cp := controlplane.New(cpDurable, bus, modesReg, log)
		modesReg.SetControlPlane(cp)
		// Bounded retry: a persisted kill-switch/demotion is a SAFETY override, so a
		// transient L2 blip at restart must not silently drop it and fall back to the
		// (possibly live) config defaults. Retry a few times before giving up. A fresh
		// store (no state) returns nil immediately, so this only loops on a real
		// backend read error. Note: live cross-instance propagation is best-effort
		// (see internal/controlplane docs) — durable state is authoritative on restart.
		var herr error
		for attempt := 1; attempt <= 3; attempt++ {
			if herr = modesReg.Hydrate(); herr == nil {
				break
			}
			log.Warn("control-plane hydrate attempt failed", "attempt", attempt, "err", herr)
			time.Sleep(time.Duration(attempt) * 200 * time.Millisecond)
		}
		if herr != nil {
			log.Warn("control-plane hydrate failed after retries; using config-seeded defaults", "err", herr)
		}
		if bus != nil {
			if lerr := cp.Listen(ctx); lerr != nil {
				log.Warn("control-plane listen failed; degrading to local-only durability", "err", lerr)
			}
		}
		log.Info("durable control plane enabled", "distributed", bus != nil)
	}

	cls := classifier.New(modesReg)
	group := coalesce.New()

	// Provider registry: all four wire protocols. Every ADK agent is cached for
	// free once its client base-URL points here (LiteLlm->openai-chat,
	// native->gemini, Claude->anthropic). See PLAN.md §0.
	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(cfg.Providers["openai-chat"].Upstream))
	reg.Register(provider.NewOpenAIResponses(cfg.Providers["openai-responses"].Upstream))
	anthropicAd := provider.NewAnthropic(cfg.Providers["anthropic"].Upstream)
	// Native prefix-cache ttl for the Anthropic cache_control marker spliced on a
	// confirmed prefix (M16). Set once here, before serving, so InjectPrefixCache
	// reads it lock-free.
	anthropicAd.SetCacheControlTTL(cfg.Routes.Prefix.AnthropicTTL)
	reg.Register(anthropicAd)
	reg.Register(provider.NewGemini(cfg.Providers["gemini"].Upstream))

	// Shadow/learning & safety layer (PLAN.md §10): divergence logging, threshold
	// learner, adaptive TTL, and drift auto-demote (demotes through modesReg).
	eng := shadow.NewEngine(shadow.Config{
		TargetMatchRate: cfg.Learning.TargetMatchRate,
		MinSupport:      cfg.Learning.MinSupport,
		FPBudget:        cfg.Learning.FPBudget,
		DriftBar:        cfg.Learning.DriftBar,
		LiveSampleRate:  cfg.Learning.LiveSampleRate,
		Window:          cfg.Learning.Window,
		TTLMin:          cfg.Learning.TTLMin.D(),
		TTLMax:          cfg.Learning.TTLMax.D(),
		// M20 sampling cost ceiling (default 0/0 = unlimited).
		SampleRoutePerMin: cfg.Learning.SampleRoutePerMin,
		SampleUSDPerMin:   cfg.Learning.SampleUSDPerMin,
	}, modesReg, metrics, log)
	// Drift auto-demotions are recorded as attributed audit events (M19).
	eng.SetAudit(audit)

	// Auto-promotion (default OFF): flip a shadow route to live once its production
	// false-positive signal proves it is safe. The promotability guard is the lane's
	// OWN authority — a semantic route may auto-promote only with a real embedder (never
	// the bag baseline) and the lane's serve veto off; the exact tool lane is always
	// safe to serve. Stays disabled unless promote_bar>drift_bar and live_sample_rate>0.
	if cfg.Learning.EnablePromotion {
		canServeLiveSemantic := embKind != "bag"
		if sp, ok := semanticPath.(*semantic.Path); ok {
			canServeLiveSemantic = canServeLiveSemantic && sp.CanServeLive()
		}
		promotable := func(route shadow.Route) bool {
			switch route.Path {
			case cache.PathSemantic:
				return canServeLiveSemantic
			case cache.PathTool:
				return true // exact lane: a hit is byte-identical, always safe to serve live
			default:
				return false
			}
		}
		if eng.EnablePromotion(cfg.Learning.PromoteBar, cfg.Learning.MinPromoteSupport, promotable) {
			log.Info("auto-promotion enabled (shadow->live)",
				"promote_bar", cfg.Learning.PromoteBar, "min_promote_support", cfg.Learning.MinPromoteSupport)
		} else {
			log.Warn("auto-promotion requested but stayed disabled",
				"reason", "require promote_bar>drift_bar and live_sample_rate>0",
				"promote_bar", cfg.Learning.PromoteBar, "drift_bar", cfg.Learning.DriftBar,
				"live_sample_rate", cfg.Learning.LiveSampleRate)
		}
	}

	// Pattern 5: gate the semantic serve threshold on the learned threshold when
	// configured (tool_selection.threshold: learned). Falls back to the static
	// route threshold until a route accumulates enough shadow evidence.
	if cfg.Patterns.ToolSelection.Threshold == "learned" {
		if sp, ok := semanticPath.(*semantic.Path); ok {
			sp.SetThresholdFunc(eng.ThresholdForReq)
		}
	}

	// Distributed mode (PLAN.md §8): replicate the semantic vector index across
	// instances via the shared Redis + bus. Each instance hydrates a namespace on
	// first lookup and applies peers' subsequent writes through Inject.
	if rkv != nil && bus != nil {
		if sp, ok := semanticPath.(*semantic.Path); ok {
			repl := store.NewRedisVectorReplicator(rkv.Client(), bus)
			// Refuse to hydrate vectors from a peer running a different embedder
			// (different dim, or same dim but a different model) — incompatible cosine
			// would silently corrupt retrieval (M22.9). Fail toward an empty namespace.
			repl.SetEmbedderIdentity(embedderIdentity, idxDim)
			sp.SetDistributor(repl)
			if lerr := repl.Listen(ctx, sp.Inject); lerr != nil {
				log.Warn("listen vector updates", "err", lerr)
			}
		}
	}

	// Adaptive TTL (M12, off by default): size tool & semantic store TTLs from the
	// live shadow match-rate under the FP budget. Fail-safe — the controller returns
	// the static base TTL until a route accumulates enough shadow evidence.
	if cfg.Learning.AdaptiveTTL {
		if tp, ok := paths[cache.PathTool].(*tool.Path); ok {
			tp.SetTTLController(eng)
		}
		if sp, ok := semanticPath.(*semantic.Path); ok {
			sp.SetTTLController(eng)
		}
		log.Info("adaptive TTL enabled",
			"ttl_min", cfg.Learning.TTLMin.D(), "ttl_max", cfg.Learning.TTLMax.D(), "fp_budget", cfg.Learning.FPBudget)
	}

	h := proxy.New(reg, cls, paths, group, metrics, log, eng)

	// Pattern 1 prefix-cache assist (M16): meter a stable per-(tenant, caller)
	// request prefix and, when routes.prefix is live, let the adapter splice the
	// provider's native-cache marker into the outbound body (real for Anthropic;
	// OpenAI/Gemini cache prefixes automatically, so their adapters inject nothing).
	// Never serves from cache and never affects the cache key.
	h.SetPrefixDetector(prefix.New(
		cfg.Routes.Prefix.MinPrefixBytes, cfg.Routes.Prefix.Confirmations, cfg.Routes.Prefix.Window))

	// Gemini explicit cachedContents lane (M23, default off — billable + outbound
	// calls, so on-when-configured). Active only when routes.prefix.mode is live AND
	// gemini_explicit_cache is set; the manager creates resources off the hot path,
	// authenticated per-tenant, and fails open. ctx cancels in-flight creates on
	// shutdown.
	if cfg.Routes.Prefix.GeminiExplicitCache && cfg.Routes.Prefix.Mode == config.ModeLive {
		gcTTL := cfg.Routes.Prefix.GeminiCacheTTL.D()
		gm := gemcache.New(ctx, gcTTL, 0, log)
		h.SetGeminiCache(gm)
		log.Info("gemini explicit cachedContent lane enabled", "ttl", gm.TTLString())
	}

	// Observability wiring (M19): the tracer (no-op default) brackets classify/
	// lookup/upstream/store; the audit log records auth denials; the correlation id
	// is forwarded upstream only when opted in (never tenant/credential).
	h.SetObservability(tracer, audit)
	h.SetForwardRequestID(cfg.Obs.ForwardRequestID)

	// Auth & tenancy (PLAN.md §12). Passthrough is the single-tenant default
	// (tenant derived from the client's own provider key, forwarded verbatim). In
	// proxy_keys mode the proxy resolves a minted key to a tenant + the real
	// upstream credential (substituted before forwarding) and enforces a per-tenant
	// request quota.
	// Per-tenant quota limiter (M20). Built once and shared. The in-process token
	// bucket (with a reaper bounding the tenant map) is the standalone limiter and
	// the fail-open fallback for the distributed (Redis) variant. It is only built
	// when quota is actually used — proxy_keys mode (per-key budgets) or passthrough
	// with a configured per-minute cap — so the default single-tenant build starts
	// no reaper goroutine. Closed on shutdown.
	qcfg := cfg.Auth.Quota
	needQuota := cfg.Auth.Mode == "proxy_keys" || qcfg.PassthroughPerMin > 0
	var lim auth.Limiter
	if needQuota {
		inProc := auth.NewQuotaLimiterWithReaper(qcfg.Window.D(), qcfg.IdleTTL.D(), qcfg.IdleTTL.D())
		quotaClose = inProc.Close
		lim = inProc
		if qcfg.Distributed && rkv != nil {
			// Cluster-global counter, fail-open to the in-process bucket on Redis error.
			lim = auth.NewRedisLimiter(rkv.Client(), qcfg.Window.D(), inProc)
			log.Info("distributed quota enabled (Redis, fail-open)")
		} else if qcfg.Distributed {
			log.Warn("auth.quota.distributed set but storage.redis.distributed is off; using in-process quota")
		}
	}

	var keyAdmin dashboard.KeyAdmin // non-nil only in proxy_keys mode (enables /api/keys)
	switch {
	case cfg.Auth.Mode == "proxy_keys":
		ks := auth.NewKeyStore(kv)
		for _, k := range cfg.Auth.Keys {
			if perr := ks.Put(ctx, k.Key, auth.Record{Tenant: k.Tenant, UpstreamKey: k.UpstreamKey, QuotaPerMin: k.QuotaPerMin}); perr != nil {
				log.Warn("seed proxy key", "tenant", k.Tenant, "err", perr)
				continue
			}
			// Audit each seeded mint (M19) — tenant + quota only, never the key bytes.
			audit.Record(obs.AuditEvent{
				Actor:  "boot-seed",
				Action: obs.ActionKeyMint,
				Tenant: k.Tenant,
				Detail: fmt.Sprintf("quota_per_min=%d", k.QuotaPerMin),
			})
		}
		h.SetAuth(auth.NewProxyKeyAuth(ks), lim)
		keyAdmin = ks
		log.Info("proxy-key auth enabled", "seeded_keys", len(cfg.Auth.Keys))
	case qcfg.PassthroughPerMin > 0:
		// Passthrough with a per-tenant request budget (M20). The tenant is the hash
		// of the client's own provider key.
		h.SetAuth(auth.PassthroughAuthWithQuota{PerMin: qcfg.PassthroughPerMin}, lim)
		log.Info("passthrough quota enabled", "per_min", qcfg.PassthroughPerMin)
	}

	// Pattern 6 (off by default): per-route opt-in failure caching + circuit
	// breaker. Enabled when patterns.failure_cache.mode != off.
	if cfg.Patterns.FailureCache.Mode != config.ModeOff {
		fc := shadow.NewFailureCache(kv, cfg.Patterns.FailureCache.TTL.D(), cfg.Patterns.FailureCache.Jitter)
		cb := shadow.NewCircuitBreaker(5, 5*time.Second)
		h.EnableFailureCache(fc, cb)
		log.Info("failure cache enabled", "ttl", cfg.Patterns.FailureCache.TTL.D(), "jitter", cfg.Patterns.FailureCache.Jitter)
	}

	// Cost engine (PLAN.md §15): seeded with the §0a price table, optionally
	// overlaid from a LiteLLM model_prices JSON. Powers tokens/usd-saved on hits.
	costEngine := cost.NewEngine()
	// Price live shadow samples against the M20 USD/min ceiling (no-op unless a
	// sample budget is configured; *cost.Engine satisfies shadow.CostEstimator).
	eng.SetSamplingCost(costEngine)
	if cfg.Cost.PricesPath != "" {
		if cerr := costEngine.LoadFile(cfg.Cost.PricesPath); cerr != nil {
			log.Warn("load model prices (using seed table)", "path", cfg.Cost.PricesPath, "err", cerr)
		} else {
			log.Info("model prices loaded", "path", cfg.Cost.PricesPath)
		}
		// Reload prices on the configured interval (M13) so $-saved stays current
		// without a restart. Fail-safe: a bad reload keeps the prior prices.
		costEngine.RefreshLoop(ctx, cfg.Cost.PricesPath, cfg.Cost.Refresh.D(),
			func(rerr error) {
				log.Warn("refresh model prices (keeping previous)", "err", rerr)
				metrics.PriceReloads.WithLabelValues("error").Inc()
			},
			func() {
				log.Info("model prices refreshed", "path", cfg.Cost.PricesPath)
				metrics.PriceReloads.WithLabelValues("ok").Inc()
			})
	}
	// Cacheability gate (M15): forward-but-don't-cache truncated/refused/empty/
	// soft-error-as-200 responses so one bad answer can't poison the cache.
	// Default-on; nil gate (validity.enabled=false) = pre-M15 behavior.
	if cfg.Validity.Enabled {
		h.SetCacheGate(validity.New(
			cfg.Validity.RejectEmptyContent, cfg.Validity.RejectTruncated,
			cfg.Validity.RejectSafety, cfg.Validity.RejectSoftError))
	}
	// PII redaction (M18, default off): scrub the request before keying and store a
	// scrubbed response copy, so the cache never persists PII. Lossy + deterministic;
	// the client still gets the true upstream bytes on a miss.
	if cfg.Security.Redaction.Enabled {
		red, rerr := redact.New(
			cfg.Security.Redaction.Emails, cfg.Security.Redaction.Phones,
			cfg.Security.Redaction.CreditCards, cfg.Security.Redaction.IPs,
			cfg.Security.Redaction.Patterns, cfg.Security.Redaction.Placeholder)
		if rerr != nil {
			shutdown() // releases the durable tier + bus + L1 (each nil-guarded)
			return nil, nil, nil, fmt.Errorf("redaction: %w", rerr)
		}
		h.SetRedactor(red)
		log.Info("PII redaction enabled (scrub-before-key, store-only copy)")
	}

	// Dashboard stats collector (PLAN.md §13): in-memory hit-rate/$-saved aggregate.
	stats := dashboard.NewStats(200)
	h.SetObservers(stats, costEngine)

	// Production hardening (M11): request-body cap, per-stream write deadline,
	// in-flight + upstream concurrency limits. All default to off/unlimited.
	h.SetLimits(cfg.Server.MaxBodyBytes, cfg.Server.StreamWriteTimeout.D())
	h.SetInFlight(cfg.Server.MaxInFlight)
	h.SetUpstreamConcurrency(cfg.Server.MaxUpstreamConcurrency)

	r := chi.NewRouter()
	// Middleware order (M19): RequestID assigns/honors the correlation id (it reads
	// an inbound X-Request-Id), RequestLogger installs the request-scoped logger +
	// echoes X-AgentCache-Request-Id, and Recoverer (kept last so panics in the
	// handler are caught while the id/logger are already in context) converts a panic
	// into a 500 instead of crashing the server.
	r.Use(middleware.RequestID)
	r.Use(obs.RequestLogger(log))
	r.Use(middleware.Recoverer)
	// Liveness, readiness, and metrics are registered directly on the root router
	// (outside the Handler), so the in-flight limiter never sheds a probe.
	r.Get("/healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	})
	r.Get("/readyz", func(w http.ResponseWriter, req *http.Request) {
		c, cancel := context.WithTimeout(req.Context(), 2*time.Second)
		defer cancel()
		if rerr := ready(c); rerr != nil {
			http.Error(w, "not ready", http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ready"))
	})
	r.Handle("/metrics", metrics.Handler())
	h.Mount(r)

	// Embedded control dashboard (PLAN.md §13): live per-route mode control + stats.
	// Auth-gated by a shared token; when auth is on but no token is configured the
	// dashboard is NOT mounted (fail closed — never expose the control plane open).
	if cfg.Dashboard.Enabled {
		base := cfg.Dashboard.Path
		if base == "" {
			base = "/_ac"
		}
		switch {
		case cfg.Dashboard.Auth && cfg.Dashboard.Token == "":
			log.Warn("dashboard auth enabled but no token set; dashboard NOT mounted", "path", base)
		default:
			authz := dashboard.OpenAuthorizer
			if cfg.Dashboard.Auth {
				authz = dashboard.TokenAuthorizer(cfg.Dashboard.Token)
			}
			ds := dashboard.NewServer(stats, modesReg, authz)
			// Dashboard mode changes are recorded as attributed audit events (M19).
			ds.SetAudit(audit)
			// Runtime proxy-key mint/revoke (M13) is available only in proxy_keys
			// mode; in passthrough keyAdmin is nil so /api/keys returns 404.
			if keyAdmin != nil {
				ds.SetKeyAdmin(keyAdmin)
			}
			// chi.Mount does not rewrite the path for a plain http.Handler, so strip
			// the base prefix ourselves before the dashboard's internal ServeMux. A
			// bare base (no trailing slash) is redirected to base+"/" so the SPA
			// always loads at a stable URL and its relative API calls resolve.
			r.Get(base, func(w http.ResponseWriter, req *http.Request) {
				http.Redirect(w, req, base+"/", http.StatusMovedPermanently)
			})
			r.Handle(base+"/*", http.StripPrefix(base, ds.Handler()))
			log.Info("dashboard mounted", "path", base, "auth", cfg.Dashboard.Auth)
		}
	}

	// Admin operations API (M18): tenant-scoped purge + runtime proxy-key
	// management, mounted ONLY when admin.enabled && admin.token != "" (fail closed).
	if cfg.Admin.Enabled {
		switch {
		case cfg.Admin.Token == "":
			log.Warn("admin.enabled but no token set; admin API NOT mounted (fail closed)")
		default:
			var purger admin.Purger
			if cfg.Admin.Purge {
				var semHook store.SemanticPurgeHook
				if sp, ok := semanticPath.(*semantic.Path); ok {
					semHook = sp
				}
				purger = store.NewKVPurger(kv, semHook)
			}
			var km admin.KeyManager
			if keyAdmin != nil {
				km = keyAdmin
			}
			as := admin.New(purger, km, dashboard.TokenAuthorizer(cfg.Admin.Token), log)
			as.SetAudit(audit) // record purge/mint/revoke as attributed audit events (M19)
			r.Handle("/admin/*", http.StripPrefix("/admin", as.Handler()))
			log.Info("admin API mounted", "path", "/admin", "purge", cfg.Admin.Purge, "keys", km != nil)
		}
	}

	log.Info("agentcache configured",
		"addr", cfg.Server.Addr,
		"l2", cfg.Storage.L2.Path,
		"tool_mode", cfg.Routes.Tool.Mode,
		"semantic_mode", cfg.Routes.Semantic.Mode,
		"semantic_hybrid", cfg.Routes.Semantic.Hybrid.BM25,
		"drift_bar", cfg.Learning.DriftBar,
		"live_sample_rate", cfg.Learning.LiveSampleRate,
		"max_body_bytes", cfg.Server.MaxBodyBytes,
		"max_in_flight", cfg.Server.MaxInFlight,
		slog.String("version", "m11"),
	)

	// No WriteTimeout on purpose: a global write deadline would truncate long SSE
	// streams. Slow-client protection comes from ReadHeaderTimeout/IdleTimeout and
	// the opt-in per-stream StreamWriteTimeout.
	srv := &http.Server{
		Addr:              cfg.Server.Addr,
		Handler:           r,
		ReadHeaderTimeout: cfg.Server.ReadHeaderTimeout.D(),
		ReadTimeout:       cfg.Server.ReadTimeout.D(),
		IdleTimeout:       cfg.Server.IdleTimeout.D(),
	}
	// TLS requires a cert + key. Fail FAST at boot (consistent with the client-CA
	// check below) rather than only at ListenAndServeTLS time.
	if cfg.Server.TLS.Enabled && (cfg.Server.TLS.CertFile == "" || cfg.Server.TLS.KeyFile == "") {
		shutdown()
		return nil, nil, nil, fmt.Errorf("tls: enabled but cert_file/key_file is empty")
	}
	// mTLS (M18): a client-CA file turns on RequireAndVerifyClientCert, so only
	// clients presenting a cert signed by that CA may connect. Loaded at boot so a
	// bad CA file fails fast. Plain TLS (no client CA) needs no TLSConfig here — the
	// cert/key are passed to ListenAndServeTLS in run().
	if cfg.Server.TLS.Enabled && cfg.Server.TLS.ClientCAFile != "" {
		caPEM, rerr := os.ReadFile(cfg.Server.TLS.ClientCAFile)
		if rerr != nil {
			shutdown()
			return nil, nil, nil, fmt.Errorf("tls: read client CA: %w", rerr)
		}
		pool := x509.NewCertPool()
		if !pool.AppendCertsFromPEM(caPEM) {
			shutdown()
			return nil, nil, nil, fmt.Errorf("tls: client CA %q contained no usable certificates", cfg.Server.TLS.ClientCAFile)
		}
		srv.TLSConfig = &tls.Config{
			MinVersion: tls.VersionTLS12,
			ClientCAs:  pool,
			ClientAuth: tls.RequireAndVerifyClientCert,
		}
		log.Info("mTLS enabled (client certificate required)")
	} else if cfg.Server.TLS.Enabled {
		srv.TLSConfig = &tls.Config{MinVersion: tls.VersionTLS12}
	}
	return srv, ready, shutdown, nil
}

// run serves srv until a SIGINT/SIGTERM (or a fatal listen error), then gracefully
// drains in-flight requests within ShutdownGrace and releases resources.
func run(srv *http.Server, shutdown func(), cfg config.Config, log *slog.Logger) {
	sigCtx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	errCh := make(chan error, 1)
	// TLS (M18): serve HTTPS when configured, else plain HTTP (the default). The cert
	// and key are read by ListenAndServeTLS; mTLS (client-cert verification) is set
	// via srv.TLSConfig in buildServer.
	serve := srv.ListenAndServe
	if cfg.Server.TLS.Enabled {
		cert, key := cfg.Server.TLS.CertFile, cfg.Server.TLS.KeyFile
		serve = func() error { return srv.ListenAndServeTLS(cert, key) }
	}
	go func() {
		log.Info("agentcache listening", "addr", cfg.Server.Addr, "tls", cfg.Server.TLS.Enabled)
		if err := serve(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
	}()

	select {
	case <-sigCtx.Done():
		log.Info("signal received; shutting down", "grace", cfg.Server.ShutdownGrace.D())
	case err := <-errCh:
		log.Error("server stopped", "err", err)
		shutdown()
		os.Exit(1)
	}

	shutCtx, cancel := context.WithTimeout(context.Background(), cfg.Server.ShutdownGrace.D())
	defer cancel()
	if err := srv.Shutdown(shutCtx); err != nil {
		log.Warn("graceful shutdown incomplete", "err", err)
	}
	shutdown()
	log.Info("stopped")
}

// controlPlaneNodeID returns a stable, unique-per-process origin id (hostname:pid)
// used as the deterministic version tiebreak in the M24 control plane when two
// nodes version the same route with the same Lamport counter. A failed hostname
// lookup degrades to "node" — the pid still distinguishes processes on a host, and
// the id only ever breaks ties between otherwise-equal versions.
func controlPlaneNodeID() string {
	host, err := os.Hostname()
	if err != nil || host == "" {
		host = "node"
	}
	return host + ":" + strconv.Itoa(os.Getpid())
}
