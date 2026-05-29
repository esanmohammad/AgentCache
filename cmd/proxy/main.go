// Command proxy is the AgentCache single-binary entrypoint.
package main

import (
	"flag"
	"log/slog"
	"net/http"
	"os"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"

	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/semantic"
	"agentcache/internal/cache/tool"
	"agentcache/internal/classifier"
	"agentcache/internal/config"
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

	// Storage: L1 ristretto over L2 bbolt.
	l1, err := store.NewRistretto(1 << 28) // ~256MB cost budget
	if err != nil {
		log.Error("init L1", "err", err)
		os.Exit(1)
	}
	l2, err := store.OpenBbolt(cfg.Storage.L2.Path)
	if err != nil {
		log.Error("init L2", "err", err)
		os.Exit(1)
	}
	kv := store.NewTiered(l1, l2)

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

	h := proxy.New(reg, cls, paths, group, metrics, log, eng)

	// Pattern 6 (off by default): per-route opt-in failure caching + circuit
	// breaker. Enabled when patterns.failure_cache.mode != off.
	if cfg.Patterns.FailureCache.Mode != config.ModeOff {
		fc := shadow.NewFailureCache(kv, cfg.Patterns.FailureCache.TTL.D(), cfg.Patterns.FailureCache.Jitter)
		cb := shadow.NewCircuitBreaker(5, 5*time.Second)
		h.EnableFailureCache(fc, cb)
		log.Info("failure cache enabled", "ttl", cfg.Patterns.FailureCache.TTL.D(), "jitter", cfg.Patterns.FailureCache.Jitter)
	}

	r := chi.NewRouter()
	r.Use(middleware.Recoverer)
	r.Get("/healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	})
	r.Handle("/metrics", metrics.Handler())
	h.Mount(r)

	log.Info("agentcache listening",
		"addr", cfg.Server.Addr,
		"l2", cfg.Storage.L2.Path,
		"tool_mode", cfg.Routes.Tool.Mode,
		"semantic_mode", cfg.Routes.Semantic.Mode,
		"semantic_hybrid", cfg.Routes.Semantic.Hybrid.BM25,
		"drift_bar", cfg.Learning.DriftBar,
		"live_sample_rate", cfg.Learning.LiveSampleRate,
		slog.String("version", "m6"),
	)
	if err := http.ListenAndServe(cfg.Server.Addr, r); err != nil {
		log.Error("server stopped", "err", err)
		os.Exit(1)
	}
}
