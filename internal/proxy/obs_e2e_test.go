package proxy

import (
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"

	"agentcache/internal/auth"
	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/tool"
	"agentcache/internal/classifier"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
)

// obsRouter builds the production-shaped chi chain (RequestID -> RequestLogger ->
// Recoverer) around the proxy handler, mirroring main.go so the response header
// and forwarding behaviour are exercised exactly as shipped.
func obsRouter(h *Handler, log *slog.Logger) http.Handler {
	r := chi.NewRouter()
	r.Use(middleware.RequestID)
	r.Use(obs.RequestLogger(log))
	r.Use(middleware.Recoverer)
	h.Mount(r)
	return r
}

func newObsHandler(t *testing.T, upURL string) *Handler {
	t.Helper()
	reg := provider.NewRegistry()
	reg.Register(provider.NewOpenAIChat(upURL))
	paths := map[cache.Name]cache.Path{cache.PathTool: tool.New(newMemKV(), time.Minute)}
	modes := cache.NewModes(map[cache.Name]cache.Mode{cache.PathTool: cache.ModeLive, cache.PathSemantic: cache.ModeShadow})
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	return New(reg, classifier.New(modes), paths, coalesce.New(), obs.NewMetrics(), log, nil)
}

// TestRequestIDEchoedAndForwarded proves the M19 correlation wiring:
//   - every response carries X-AgentCache-Request-Id;
//   - with forward_request_id on, the upstream receives the SAME id;
//   - that forwarded header carries neither the tenant nor the credential.
func TestRequestIDEchoedAndForwarded(t *testing.T) {
	var upHdr atomic.Value // http.Header
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upHdr.Store(r.Header.Clone())
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, upstreamBody)
	}))
	t.Cleanup(up.Close)

	h := newObsHandler(t, up.URL)
	h.SetForwardRequestID(true)
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	srv := httptest.NewServer(obsRouter(h, log))
	t.Cleanup(srv.Close)

	const cred = "sk-test-secret"
	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(plainRequest))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+cred)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	_, _ = io.ReadAll(resp.Body)

	respID := resp.Header.Get(obs.RequestIDHeader)
	if respID == "" {
		t.Fatal("response missing X-AgentCache-Request-Id")
	}
	hdr, _ := upHdr.Load().(http.Header)
	if hdr == nil {
		t.Fatal("upstream received no request")
	}
	fwd := hdr.Get(obs.RequestIDHeader)
	if fwd != respID {
		t.Errorf("upstream X-AgentCache-Request-Id = %q, want the response id %q", fwd, respID)
	}
	// Isolation: the correlation header carries ONLY the opaque id — never the
	// tenant id nor the credential.
	tenant := auth.TenantFromKey(cred)
	if strings.Contains(fwd, cred) || fwd == tenant || strings.Contains(fwd, tenant) {
		t.Errorf("forwarded request id leaked tenant/credential: id=%q tenant=%q", fwd, tenant)
	}
}

// TestRequestIDNotForwardedByDefault: with forwarding off (the default), the
// upstream must NOT receive the correlation header, but the response still does.
func TestRequestIDNotForwardedByDefault(t *testing.T) {
	var upHdr atomic.Value
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upHdr.Store(r.Header.Clone())
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, upstreamBody)
	}))
	t.Cleanup(up.Close)

	h := newObsHandler(t, up.URL) // forwardReqID stays false
	srv := httptest.NewServer(obsRouter(h, slog.New(slog.NewTextHandler(io.Discard, nil))))
	t.Cleanup(srv.Close)

	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(plainRequest))
	req.Header.Set("Authorization", "Bearer sk-x")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	_, _ = io.ReadAll(resp.Body)

	if resp.Header.Get(obs.RequestIDHeader) == "" {
		t.Error("response should still carry the correlation id")
	}
	hdr, _ := upHdr.Load().(http.Header)
	if got := hdr.Get(obs.RequestIDHeader); got != "" {
		t.Errorf("upstream must NOT receive the correlation header by default, got %q", got)
	}
}

// TestAuthDeniedAudited: a rejected proxy key produces exactly one
// ActionAuthDenied audit event whose detail carries a fingerprint, never the raw
// key.
func TestAuthDeniedAudited(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, upstreamBody)
	}))
	t.Cleanup(up.Close)

	h := newObsHandler(t, up.URL)
	// Proxy-key auth with an empty store => any presented key is unknown => denial.
	ks := auth.NewKeyStore(newMemKV())
	h.SetAuth(auth.NewProxyKeyAuth(ks), nil)
	sink := &recordingSink{}
	h.SetObservability(nil, obs.NewAuditLog(slog.New(slog.NewTextHandler(io.Discard, nil)), sink))

	srv := httptest.NewServer(obsRouter(h, slog.New(slog.NewTextHandler(io.Discard, nil))))
	t.Cleanup(srv.Close)

	const badKey = "pxk-DOES-NOT-EXIST-SECRET"
	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(plainRequest))
	req.Header.Set("Authorization", "Bearer "+badKey)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("status = %d, want 401", resp.StatusCode)
	}

	events := sink.all()
	denied := 0
	for _, e := range events {
		if e.Action != obs.ActionAuthDenied {
			continue
		}
		denied++
		if strings.Contains(e.Detail, badKey) {
			t.Errorf("auth-denied audit leaked the raw key: %q", e.Detail)
		}
		if !strings.Contains(e.Detail, "key=") {
			t.Errorf("auth-denied audit should carry a key fingerprint, got %q", e.Detail)
		}
	}
	if denied != 1 {
		t.Errorf("got %d ActionAuthDenied events, want 1", denied)
	}
}

// recordingSink is a thread-safe obs.AuditSink for assertions.
type recordingSink struct {
	mu     sync.Mutex
	events []obs.AuditEvent
}

func (s *recordingSink) Write(e obs.AuditEvent) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.events = append(s.events, e)
}

func (s *recordingSink) all() []obs.AuditEvent {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]obs.AuditEvent(nil), s.events...)
}
