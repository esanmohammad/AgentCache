// Command proxy is the AgentCache single-binary entrypoint.
package main

import (
	"context"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"

	"agentcache/internal/auth"
	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/semantic"
	"agentcache/internal/cache/tool"
	"agentcache/internal/classifier"
	"agentcache/internal/config"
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

	metrics := obs.NewMetrics()

	// Long-lived context for distributed pub/sub subscriptions (process lifetime).
	ctx := context.Background()

	// Storage: L1 ristretto over an L2 that is either local bbolt (single-binary
	// default) or a shared Redis (opt-in distributed mode, PLAN.md §8). In
	// distributed mode a coordination bus keeps each instance's L1 coherent and
	// hydrates the semantic vector index across instances.
	l1, err := store.NewRistretto(1 << 28) // ~256MB cost budget
	if err != nil {
		log.Error("init L1", "err", err)
		os.Exit(1)
	}
	var kv store.KV
	var rkv *store.Redis
	var bus store.Bus
	if cfg.Storage.Redis.Distributed && cfg.Storage.Redis.Addr != "" {
		rkv, err = store.NewRedis(cfg.Storage.Redis.Addr)
		if err != nil {
			log.Error("init redis L2", "err", err)
			os.Exit(1)
		}
		bus = store.NewRedisBus(rkv.Client())
		dist := store.NewDistributed(l1, rkv, bus)
		if lerr := dist.Listen(ctx); lerr != nil {
			log.Error("listen invalidations", "err", lerr)
			os.Exit(1)
		}
		kv = dist
		log.Info("distributed mode", "redis", cfg.Storage.Redis.Addr)
	} else {
		l2, oerr := store.OpenBbolt(cfg.Storage.L2.Path)
		if oerr != nil {
			log.Error("init L2", "err", oerr)
			os.Exit(1)
		}
		kv = store.NewTiered(l1, l2)
	}

	// Cache paths: exact tool lane (M2) + confidence-gated semantic lane (M4).
	// The semantic embedder is swappable; M4 ships the dependency-free
	// feature-hashing baseline (ONNX MiniLM is the production upgrade — see
	// internal/embed/SPIKE.md for the spike verdict).
	dim := cfg.Embedder.Dim
	if dim <= 0 {
		dim = 384
	}
	emb := embed.NewBag(dim)
	newIndex := func() store.VectorIndex { return store.NewBrute(dim) }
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
		cache.PathTool:     cache.Mode(string(cfg.Routes.Tool.Mode)),
		cache.PathSemantic: cache.Mode(string(cfg.Routes.Semantic.Mode)),
	})
	cls := classifier.New(modesReg)
	group := coalesce.New()

	// Provider registry: all four wire protocols. Every ADK agent is cached for
	// free once its client base-URL points here (LiteLlm->openai-chat,
	// native->gemini, Claude->anthropic). See PLAN.md §0.
	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(cfg.Providers["openai-chat"].Upstream))
	reg.Register(provider.NewOpenAIResponses(cfg.Providers["openai-responses"].Upstream))
	reg.Register(provider.NewAnthropic(cfg.Providers["anthropic"].Upstream))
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

	h := proxy.New(reg, cls, paths, group, metrics, log, eng)

	// Auth & tenancy (PLAN.md §12). Passthrough is the single-tenant default
	// (tenant derived from the client's own provider key, forwarded verbatim). In
	// proxy_keys mode the proxy resolves a minted key to a tenant + the real
	// upstream credential (substituted before forwarding) and enforces a per-tenant
	// request quota.
	if cfg.Auth.Mode == "proxy_keys" {
		ks := auth.NewKeyStore(kv)
		for _, k := range cfg.Auth.Keys {
			if perr := ks.Put(ctx, k.Key, auth.Record{Tenant: k.Tenant, UpstreamKey: k.UpstreamKey, QuotaPerMin: k.QuotaPerMin}); perr != nil {
				log.Warn("seed proxy key", "tenant", k.Tenant, "err", perr)
			}
		}
		h.SetAuth(auth.NewProxyKeyAuth(ks), auth.NewQuotaLimiter(time.Minute))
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
	}
	// Dashboard stats collector (PLAN.md §13): in-memory hit-rate/$-saved aggregate.
	stats := dashboard.NewStats(200)
	h.SetObservers(stats, costEngine)

	r := chi.NewRouter()
	r.Use(middleware.Recoverer)
	r.Get("/healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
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

	log.Info("agentcache listening",
		"addr", cfg.Server.Addr,
		"l2", cfg.Storage.L2.Path,
		"tool_mode", cfg.Routes.Tool.Mode,
		"semantic_mode", cfg.Routes.Semantic.Mode,
		"semantic_hybrid", cfg.Routes.Semantic.Hybrid.BM25,
		"drift_bar", cfg.Learning.DriftBar,
		"live_sample_rate", cfg.Learning.LiveSampleRate,
		slog.String("version", "m10"),
	)
	if err := http.ListenAndServe(cfg.Server.Addr, r); err != nil {
		log.Error("server stopped", "err", err)
		os.Exit(1)
	}
}
