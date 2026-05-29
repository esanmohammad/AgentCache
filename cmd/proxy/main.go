// Command proxy is the AgentCache single-binary entrypoint.
package main

import (
	"flag"
	"log/slog"
	"net/http"
	"os"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"

	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/tool"
	"agentcache/internal/classifier"
	"agentcache/internal/config"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
	"agentcache/internal/proxy"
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

	// Cache paths (M0+M2: exact tool path).
	toolPath := tool.New(kv, cfg.Routes.Tool.TTL.D())
	paths := map[cache.Name]cache.Path{
		cache.PathTool: toolPath,
	}
	modes := map[cache.Name]cache.Mode{
		cache.PathTool:     cache.Mode(string(cfg.Routes.Tool.Mode)),
		cache.PathSemantic: cache.Mode(string(cfg.Routes.Semantic.Mode)),
	}
	cls := classifier.New(modes)
	group := coalesce.New()

	// Provider registry: all four wire protocols. Every ADK agent is cached for
	// free once its client base-URL points here (LiteLlm->openai-chat,
	// native->gemini, Claude->anthropic). See PLAN.md §0.
	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(cfg.Providers["openai-chat"].Upstream))
	reg.Register(provider.NewOpenAIResponses(cfg.Providers["openai-responses"].Upstream))
	reg.Register(provider.NewAnthropic(cfg.Providers["anthropic"].Upstream))
	reg.Register(provider.NewGemini(cfg.Providers["gemini"].Upstream))

	h := proxy.New(reg, cls, paths, group, metrics, log)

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
		slog.String("version", "m0"),
	)
	if err := http.ListenAndServe(cfg.Server.Addr, r); err != nil {
		log.Error("server stopped", "err", err)
		os.Exit(1)
	}
}
