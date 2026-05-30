// Package admin exposes a token-gated operations API (M18): tenant-scoped cache
// purge (right-to-be-forgotten / invalidation) and runtime proxy-key management.
// It is mounted ONLY when admin.enabled && admin.token != "" (fail closed — never
// expose purge/keys unauthenticated), reuses the dashboard's constant-time token
// check, and logs only the tenant and affected count, never request/response
// bodies.
package admin

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"

	"agentcache/internal/obs"
)

// Purger performs tenant-/route-/key-scoped invalidation. Satisfied by
// store.KVPurger. Every method is tenant-scoped or an exact key, and the
// implementation must never cross tenants.
type Purger interface {
	PurgeTenant(ctx context.Context, tenant string) (int, error)
	PurgeRoute(ctx context.Context, tenant, provider, model string) (int, error)
	PurgeKey(ctx context.Context, key string) error
}

// KeyManager mints and revokes proxy keys at runtime. Satisfied by auth.KeyStore.
type KeyManager interface {
	Mint(ctx context.Context, key, tenant, upstreamKey string, quotaPerMin int) error
	Revoke(ctx context.Context, key string) error
}

// Server is the admin HTTP surface. A nil Purger disables the purge routes; a nil
// KeyManager disables the key routes (each returns 404 — fail closed).
type Server struct {
	purger     Purger
	keys       KeyManager
	authorized func(*http.Request) bool // constant-time token check (fail-closed)
	log        *slog.Logger
	audit      *obs.AuditLog // M19 audit trail; nil = no audit (Record is nil-safe)
}

// New builds the admin server. authorized must be a fail-closed check (it returns
// false when no token is configured); callers should only construct a Server when
// a token is set.
func New(purger Purger, keys KeyManager, authorized func(*http.Request) bool, log *slog.Logger) *Server {
	return &Server{purger: purger, keys: keys, authorized: authorized, log: log}
}

// SetAudit installs the audit log so purge/mint/revoke are recorded as attributed
// events (M19). nil leaves auditing off (Record is nil-safe). Wiring-time only.
func (s *Server) SetAudit(a *obs.AuditLog) { s.audit = a }

// Handler returns the admin routes as an http.Handler (method+path patterns,
// Go 1.22+ ServeMux). Mount it under a base path (e.g. /admin) with
// http.StripPrefix so the patterns resolve.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /purge", s.guard(s.handlePurge))
	mux.HandleFunc("POST /keys", s.guard(s.handleMintKey))
	mux.HandleFunc("DELETE /keys", s.guard(s.handleRevokeKey))
	return mux
}

// guard wraps a handler with the constant-time auth check, failing closed.
func (s *Server) guard(h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if s.authorized == nil || !s.authorized(r) {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		h(w, r)
	}
}

type purgeRequest struct {
	Tenant   string `json:"tenant"`
	Provider string `json:"provider,omitempty"`
	Model    string `json:"model,omitempty"`
	Key      string `json:"key,omitempty"` // exact key purge (no tenant required)
}

func (s *Server) handlePurge(w http.ResponseWriter, r *http.Request) {
	if s.purger == nil {
		http.Error(w, "purge not enabled", http.StatusNotFound)
		return
	}
	var req purgeRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req); err != nil {
		http.Error(w, "bad request", http.StatusBadRequest)
		return
	}
	reqID := obs.ReqIDFrom(r.Context())
	switch {
	case req.Key != "":
		if err := s.purger.PurgeKey(r.Context(), req.Key); err != nil {
			s.fail(w, "purge key", err)
			return
		}
		s.log.Info("admin purge key")
		// Exact-key purge carries no tenant attribution and the key itself must not
		// be logged, so the audit record notes only the scope.
		s.audit.Record(obs.AuditEvent{ReqID: reqID, Actor: "admin:" + reqID, Action: obs.ActionPurge, Detail: "scope=key purged=1"})
		writeJSON(w, map[string]any{"purged": 1})
	case req.Tenant == "":
		http.Error(w, "tenant required (or provide an exact key)", http.StatusBadRequest)
	case req.Provider != "" && req.Model != "":
		n, err := s.purger.PurgeRoute(r.Context(), req.Tenant, req.Provider, req.Model)
		if err != nil {
			s.fail(w, "purge route", err)
			return
		}
		s.log.Info("admin purge route", "tenant", req.Tenant, "provider", req.Provider, "model", req.Model, "purged", n)
		s.audit.Record(obs.AuditEvent{ReqID: reqID, Actor: "admin:" + reqID, Action: obs.ActionPurge, Tenant: req.Tenant, Provider: req.Provider, Detail: fmt.Sprintf("scope=route model=%s purged=%d", req.Model, n)})
		writeJSON(w, map[string]any{"purged": n})
	default:
		n, err := s.purger.PurgeTenant(r.Context(), req.Tenant)
		if err != nil {
			s.fail(w, "purge tenant", err)
			return
		}
		s.log.Info("admin purge tenant", "tenant", req.Tenant, "purged", n)
		s.audit.Record(obs.AuditEvent{ReqID: reqID, Actor: "admin:" + reqID, Action: obs.ActionPurge, Tenant: req.Tenant, Detail: fmt.Sprintf("scope=tenant purged=%d", n)})
		writeJSON(w, map[string]any{"purged": n})
	}
}

type keyRequest struct {
	Key         string `json:"key"`
	Tenant      string `json:"tenant,omitempty"`
	UpstreamKey string `json:"upstream_key,omitempty"`
	QuotaPerMin int    `json:"quota_per_min,omitempty"`
}

func (s *Server) handleMintKey(w http.ResponseWriter, r *http.Request) {
	if s.keys == nil {
		http.Error(w, "key management not enabled", http.StatusNotFound)
		return
	}
	var req keyRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req); err != nil {
		http.Error(w, "bad request", http.StatusBadRequest)
		return
	}
	if req.Key == "" || req.Tenant == "" {
		http.Error(w, "key and tenant required", http.StatusBadRequest)
		return
	}
	if err := s.keys.Mint(r.Context(), req.Key, req.Tenant, req.UpstreamKey, req.QuotaPerMin); err != nil {
		// Never echo the key/upstream credential — surface a generic 400.
		s.log.Warn("admin mint key failed", "tenant", req.Tenant, "err", err)
		http.Error(w, "mint failed", http.StatusBadRequest)
		return
	}
	s.log.Info("admin minted key", "tenant", req.Tenant)
	reqID := obs.ReqIDFrom(r.Context())
	s.audit.Record(obs.AuditEvent{ReqID: reqID, Actor: "admin:" + reqID, Action: obs.ActionKeyMint, Tenant: req.Tenant, Detail: fmt.Sprintf("quota_per_min=%d", req.QuotaPerMin)})
	writeJSON(w, map[string]any{"ok": true})
}

func (s *Server) handleRevokeKey(w http.ResponseWriter, r *http.Request) {
	if s.keys == nil {
		http.Error(w, "key management not enabled", http.StatusNotFound)
		return
	}
	var req keyRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req); err != nil {
		http.Error(w, "bad request", http.StatusBadRequest)
		return
	}
	if req.Key == "" {
		http.Error(w, "key required", http.StatusBadRequest)
		return
	}
	if err := s.keys.Revoke(r.Context(), req.Key); err != nil {
		s.fail(w, "revoke key", err)
		return
	}
	s.log.Info("admin revoked key")
	reqID := obs.ReqIDFrom(r.Context())
	// The raw key is never logged; the revoke event carries only the scope/reqID.
	s.audit.Record(obs.AuditEvent{ReqID: reqID, Actor: "admin:" + reqID, Action: obs.ActionKeyRevoke})
	writeJSON(w, map[string]any{"ok": true})
}

func (s *Server) fail(w http.ResponseWriter, what string, err error) {
	s.log.Warn("admin "+what+" failed", "err", err)
	http.Error(w, what+" failed", http.StatusBadGateway)
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}
