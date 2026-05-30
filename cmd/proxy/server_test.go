package main

import (
	"context"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"

	"agentcache/internal/config"
	"agentcache/internal/store"
)

// testConfig is a minimal, runnable config pointed at a temp bbolt path with the
// dashboard off (no token plumbing needed for a lifecycle test).
func testConfig(t *testing.T) config.Config {
	t.Helper()
	cfg := config.Default()
	cfg.Server.Addr = "127.0.0.1:0"
	cfg.Storage.L2.Path = filepath.Join(t.TempDir(), "agentcache.db")
	cfg.Cost.PricesPath = "" // don't try to load a non-existent prices file
	cfg.Dashboard.Enabled = false
	return cfg
}

// TestBuildServerReadyzAndLockRelease proves /readyz reports the live L2 and that
// the shutdown closure releases the bbolt file lock (a fresh OpenBbolt succeeds).
func TestBuildServerReadyzAndLockRelease(t *testing.T) {
	cfg := testConfig(t)
	log := slog.New(slog.NewTextHandler(io.Discard, nil))

	srv, ready, shutdown, err := buildServer(cfg, log)
	if err != nil {
		t.Fatalf("buildServer: %v", err)
	}
	if srv.ReadHeaderTimeout != 10*time.Second {
		t.Errorf("ReadHeaderTimeout = %v, want 10s", srv.ReadHeaderTimeout)
	}
	if srv.WriteTimeout != 0 {
		t.Errorf("WriteTimeout = %v, want 0 (a global write deadline truncates SSE)", srv.WriteTimeout)
	}

	// /readyz pings the live bbolt and should report healthy while open.
	if rerr := ready(context.Background()); rerr != nil {
		t.Errorf("ready() = %v, want nil while bbolt is open", rerr)
	}

	// Serve /readyz over the actual handler to confirm the 200 path.
	rr := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/readyz", nil)
	srv.Handler.ServeHTTP(rr, req)
	if rr.Code != http.StatusOK {
		t.Errorf("/readyz = %d, want 200", rr.Code)
	}

	// Shutdown must release the bbolt lock: a fresh OpenBbolt on the same path
	// must succeed (bbolt takes an exclusive file lock while open).
	shutdown()
	db2, oerr := store.OpenBbolt(cfg.Storage.L2.Path)
	if oerr != nil {
		t.Fatalf("OpenBbolt after shutdown: %v (lock not released?)", oerr)
	}
	_ = db2.Close()
}

// TestBuildServerHealthzAlwaysOK confirms /healthz is a static liveness 200,
// independent of dependency health.
func TestBuildServerHealthzAlwaysOK(t *testing.T) {
	cfg := testConfig(t)
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	srv, _, shutdown, err := buildServer(cfg, log)
	if err != nil {
		t.Fatalf("buildServer: %v", err)
	}
	defer shutdown()

	rr := httptest.NewRecorder()
	srv.Handler.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rr.Code != http.StatusOK {
		t.Errorf("/healthz = %d, want 200", rr.Code)
	}
}
