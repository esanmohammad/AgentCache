// Command proxy is the AgentCache single-binary entrypoint.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"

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
	"agentcache/internal/obs"
	"agentcache/internal/provider"
	"agentcache/internal/proxy"
	"agentcache/internal/shadow"
	"agentcache/internal/store"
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

	if cfg.Storage.Redis.Distributed && cfg.Storage.Redis.Addr != "" {
		rkv, err = store.NewRedis(cfg.Storage.Redis.Addr)
		if err != nil {
			cancelDist()
			l1.Close()
			return nil, nil, nil, fmt.Errorf("init redis L2: %w", err)
		}
		bus = store.NewRedisBus(rkv.Client())
		dist := store.NewDistributed(l1, rkv, bus)
		dist.SetInvalidateOnOverwrite(cfg.Storage.Redis.InvalidateOnOverwrite)
		if lerr := dist.Listen(ctx); lerr != nil {
			cancelDist()
			_ = bus.Close()
			_ = rkv.Close()
			l1.Close()
			return nil, nil, nil, fmt.Errorf("listen invalidations: %w", lerr)
		}
		kv = dist
		rc := rkv
		ready = func(c context.Context) error { return rc.Client().Ping(c).Err() }
		log.Info("distributed mode", "redis", cfg.Storage.Redis.Addr)
	} else {
		l2b, oerr := store.OpenBbolt(cfg.Storage.L2.Path)
		if oerr != nil {
			cancelDist()
			l1.Close()
			return nil, nil, nil, fmt.Errorf("init L2: %w", oerr)
		}
		l2 = l2b
		kv = store.NewTiered(l1, l2)
		bdb := l2
		// A Get on a missing key returns ok=false,err=nil, so a nil error means the
		// DB file is open and reachable.
		ready = func(c context.Context) error { _, _, e := bdb.Get(c, "_readyz"); return e }
	}

	// shutdown releases resources in reverse construction order: stop pub/sub
	// first (cancel ctx), then close the bus, Redis, bbolt, and finally L1.
	shutdown := func() {
		cancelDist()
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
		Provider:  embed.Kind(cfg.Embedder.Provider),
		Model:     cfg.Embedder.Model,
		Path:      cfg.Embedder.Path,
		Dim:       dim,
		Endpoint:  cfg.Embedder.Endpoint,
		APIKeyEnv: cfg.Embedder.APIKeyEnv,
		Timeout:   cfg.Embedder.Timeout.D(),
		Normalize: cfg.Embedder.Normalize,
	})
	if eerr != nil {
		// A misconfigured embedder must not boot a silently-broken cache.
		cancelDist()
		l1.Close()
		return nil, nil, nil, fmt.Errorf("init embedder: %w", eerr)
	}
	// Size the vector index from the embedder's TRUE dim, not the config, so a
	// backend whose dimensionality differs from cfg.Embedder.Dim can't silently
	// drop every vector (store.Brute drops wrong-length vectors).
	idxDim := emb.Dim()
	if cfg.Embedder.Dim > 0 && idxDim != cfg.Embedder.Dim {
		log.Warn("embedder dim differs from config; using the embedder's", "embedder_dim", idxDim, "config_dim", cfg.Embedder.Dim)
	}
	newIndex := func() store.VectorIndex { return store.NewBrute(idxDim) }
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
		cp := controlplane.New(kv, bus, modesReg, log)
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
	}, modesReg, metrics, log)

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

	// Auth & tenancy (PLAN.md §12). Passthrough is the single-tenant default
	// (tenant derived from the client's own provider key, forwarded verbatim). In
	// proxy_keys mode the proxy resolves a minted key to a tenant + the real
	// upstream credential (substituted before forwarding) and enforces a per-tenant
	// request quota.
	var keyAdmin dashboard.KeyAdmin // non-nil only in proxy_keys mode (enables /api/keys)
	if cfg.Auth.Mode == "proxy_keys" {
		ks := auth.NewKeyStore(kv)
		for _, k := range cfg.Auth.Keys {
			if perr := ks.Put(ctx, k.Key, auth.Record{Tenant: k.Tenant, UpstreamKey: k.UpstreamKey, QuotaPerMin: k.QuotaPerMin}); perr != nil {
				log.Warn("seed proxy key", "tenant", k.Tenant, "err", perr)
			}
		}
		h.SetAuth(auth.NewProxyKeyAuth(ks), auth.NewQuotaLimiter(time.Minute))
		keyAdmin = ks
		log.Info("proxy-key auth enabled", "seeded_keys", len(cfg.Auth.Keys))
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

	// Dashboard stats collector (PLAN.md §13): in-memory hit-rate/$-saved aggregate.
	stats := dashboard.NewStats(200)
	h.SetObservers(stats, costEngine)

	// Production hardening (M11): request-body cap, per-stream write deadline,
	// in-flight + upstream concurrency limits. All default to off/unlimited.
	h.SetLimits(cfg.Server.MaxBodyBytes, cfg.Server.StreamWriteTimeout.D())
	h.SetInFlight(cfg.Server.MaxInFlight)
	h.SetUpstreamConcurrency(cfg.Server.MaxUpstreamConcurrency)

	r := chi.NewRouter()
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
	return srv, ready, shutdown, nil
}

// run serves srv until a SIGINT/SIGTERM (or a fatal listen error), then gracefully
// drains in-flight requests within ShutdownGrace and releases resources.
func run(srv *http.Server, shutdown func(), cfg config.Config, log *slog.Logger) {
	sigCtx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	errCh := make(chan error, 1)
	go func() {
		log.Info("agentcache listening", "addr", cfg.Server.Addr)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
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
