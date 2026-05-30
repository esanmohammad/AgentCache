package dashboard

import (
	"context"
	"crypto/subtle"
	_ "embed"
	"encoding/json"
	"net/http"
	"strings"

	"agentcache/internal/cache"
	"agentcache/internal/obs"
)

// KeyAdmin is the runtime proxy-key management seam (M13), satisfied by
// auth.KeyStore. It is defined here (not imported from auth) so the dashboard
// stays decoupled from the auth package's Record type. nil = key admin disabled.
type KeyAdmin interface {
	Mint(ctx context.Context, key, tenant, upstreamKey string, quotaPerMin int) error
	Revoke(ctx context.Context, key string) error
}

//go:embed index.html
var indexHTML []byte

// Server is the dashboard's HTTP surface: a static SPA plus a small JSON API
// over the live stats and the runtime mode registry. Mount its Handler under the
// configured base path.
type Server struct {
	stats     *Stats
	modes     *cache.Modes
	authorize func(*http.Request) bool
	keys      KeyAdmin      // nil = /api/keys returns 404 (proxy_keys mode only)
	audit     *obs.AuditLog // M19 audit trail; nil = no audit (Record is nil-safe)
	mux       *http.ServeMux
}

// NewServer builds a dashboard over the given stats collector and mode registry.
// authorize gates every request (SPA and API); pass OpenAuthorizer for an
// unauthenticated dashboard (development only) or TokenAuthorizer for a shared
// secret.
func NewServer(stats *Stats, modes *cache.Modes, authorize func(*http.Request) bool) *Server {
	if authorize == nil {
		authorize = OpenAuthorizer
	}
	s := &Server{stats: stats, modes: modes, authorize: authorize, mux: http.NewServeMux()}
	s.mux.HandleFunc("/api/stats", s.guard(s.handleStats))
	s.mux.HandleFunc("/api/modes", s.guard(s.handleModes))
	s.mux.HandleFunc("/api/keys", s.guard(s.handleKeys))
	s.mux.HandleFunc("/", s.guard(s.handleIndex))
	return s
}

// SetKeyAdmin enables the runtime proxy-key API (M13). It is wired only in
// proxy_keys mode; left unset, /api/keys returns 404 (fail closed). Wiring-time.
func (s *Server) SetKeyAdmin(k KeyAdmin) { s.keys = k }

// SetAudit installs the audit log so a dashboard mode change is recorded as an
// attributed ActionModeChange (actor "dashboard:<reqID>"). nil leaves auditing
// off (Record is nil-safe). Wiring-time only (M19).
func (s *Server) SetAudit(a *obs.AuditLog) { s.audit = a }

// Handler returns the dashboard's router, intended to be mounted under the base
// path (e.g. chi r.Mount("/_ac", srv.Handler())), which strips the prefix so the
// internal routes ("/", "/api/...") resolve.
func (s *Server) Handler() http.Handler { return s.mux }

// guard wraps a handler with the authorizer, returning 401 when it rejects.
func (s *Server) guard(h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !s.authorize(r) {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		h(w, r)
	}
}

func (s *Server) handleIndex(w http.ResponseWriter, r *http.Request) {
	// Only the root path serves the SPA; anything else under the mount is 404.
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	// The SPA may be bootstrapped via ?token=; keep that secret out of caches and
	// off the Referer of any outbound navigation. The SPA itself strips the token
	// from the visible URL on load.
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Referrer-Policy", "no-referrer")
	_, _ = w.Write(indexHTML)
}

func (s *Server) handleStats(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.stats.Snapshot())
}

// modeChange is the POST /api/modes body. An empty provider AND tenant changes
// the path's default mode; otherwise it installs a per-route override.
type modeChange struct {
	Path     string `json:"path"`
	Provider string `json:"provider"`
	Tenant   string `json:"tenant"`
	Mode     string `json:"mode"`
}

func (s *Server) handleModes(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, http.StatusOK, s.modes.Snapshot())
	case http.MethodPost:
		var ch modeChange
		if err := json.NewDecoder(r.Body).Decode(&ch); err != nil {
			http.Error(w, "bad request: "+err.Error(), http.StatusBadRequest)
			return
		}
		if !validMode(ch.Mode) {
			http.Error(w, "invalid mode (want off|shadow|live)", http.StatusBadRequest)
			return
		}
		if !validPath(ch.Path) {
			http.Error(w, "unknown path (want coalesce|tool|prefix|semantic)", http.StatusBadRequest)
			return
		}
		mode := cache.Mode(ch.Mode)
		// Capture the prior value BEFORE mutating so the audit record shows the real
		// transition. A default change reads the path default; an override reads the
		// resolved route mode.
		var before cache.Mode
		if ch.Provider == "" && ch.Tenant == "" {
			before = s.modes.Default(cache.Name(ch.Path))
			s.modes.SetDefault(cache.Name(ch.Path), mode)
		} else {
			before = s.modes.Mode(cache.Name(ch.Path), ch.Provider, ch.Tenant)
			s.modes.Set(cache.Name(ch.Path), ch.Provider, ch.Tenant, mode)
		}
		// Attributed audit record (M19): exactly one ActionModeChange per change,
		// actor "dashboard:<reqID>". The reqID is the correlation id chi installed.
		reqID := obs.ReqIDFrom(r.Context())
		s.audit.Record(obs.AuditEvent{
			ReqID:    reqID,
			Actor:    "dashboard:" + reqID,
			Action:   obs.ActionModeChange,
			Path:     ch.Path,
			Provider: ch.Provider,
			Tenant:   ch.Tenant,
			Before:   string(before),
			After:    string(mode),
		})
		writeJSON(w, http.StatusOK, s.modes.Snapshot())
	default:
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
	}
}

// keyReq is the POST /api/keys body (mint) and DELETE /api/keys body (revoke).
type keyReq struct {
	Key         string `json:"key"`
	Tenant      string `json:"tenant"`
	UpstreamKey string `json:"upstream_key"`
	QuotaPerMin int    `json:"quota_per_min"`
}

// handleKeys mints (POST) and revokes (DELETE) proxy keys. It is gated by the
// same token authorizer as the rest of the dashboard and is only reachable when
// a KeyAdmin is wired (proxy_keys mode); otherwise it is 404 (fail closed). A
// mint with an empty key/tenant/upstream_key is rejected (a record without an
// upstream key could only ever forward the client's proxy key upstream).
func (s *Server) handleKeys(w http.ResponseWriter, r *http.Request) {
	if s.keys == nil {
		http.Error(w, "key admin disabled (proxy_keys mode only)", http.StatusNotFound)
		return
	}
	switch r.Method {
	case http.MethodPost:
		var k keyReq
		if err := json.NewDecoder(r.Body).Decode(&k); err != nil {
			http.Error(w, "bad request: "+err.Error(), http.StatusBadRequest)
			return
		}
		if k.Key == "" || k.Tenant == "" || k.UpstreamKey == "" {
			http.Error(w, "key, tenant, and upstream_key are required", http.StatusBadRequest)
			return
		}
		if err := s.keys.Mint(r.Context(), k.Key, k.Tenant, k.UpstreamKey, k.QuotaPerMin); err != nil {
			http.Error(w, "mint failed: "+err.Error(), http.StatusBadGateway)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "tenant": k.Tenant})
	case http.MethodDelete:
		key := r.URL.Query().Get("key")
		if key == "" {
			var k keyReq
			if err := json.NewDecoder(r.Body).Decode(&k); err == nil {
				key = k.Key
			}
		}
		if key == "" {
			http.Error(w, "key is required (?key= or JSON body)", http.StatusBadRequest)
			return
		}
		if err := s.keys.Revoke(r.Context(), key); err != nil {
			http.Error(w, "revoke failed: "+err.Error(), http.StatusBadGateway)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true})
	default:
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
	}
}

func validMode(m string) bool {
	switch cache.Mode(m) {
	case cache.ModeOff, cache.ModeShadow, cache.ModeLive:
		return true
	}
	return false
}

func validPath(p string) bool {
	switch cache.Name(p) {
	case cache.PathCoalesce, cache.PathTool, cache.PathPrefix, cache.PathSemantic:
		return true
	}
	return false
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

// ---- authorizers ----

// OpenAuthorizer permits every request (use only when dashboard auth is disabled).
func OpenAuthorizer(*http.Request) bool { return true }

// TokenAuthorizer accepts a request iff it presents the shared token via
// `Authorization: Bearer <token>`, the `X-Dashboard-Token` header, or a `?token=`
// query parameter. The comparison is constant-time. An empty token rejects all
// requests (fail closed) so an auth-enabled dashboard is never inadvertently open.
func TokenAuthorizer(token string) func(*http.Request) bool {
	want := []byte(token)
	return func(r *http.Request) bool {
		if token == "" {
			return false
		}
		got := dashboardToken(r)
		return subtle.ConstantTimeCompare([]byte(got), want) == 1
	}
}

func dashboardToken(r *http.Request) string {
	if h := r.Header.Get("Authorization"); h != "" {
		if t := strings.TrimSpace(strings.TrimPrefix(h, "Bearer ")); t != "" && t != h {
			return t
		}
	}
	if t := strings.TrimSpace(r.Header.Get("X-Dashboard-Token")); t != "" {
		return t
	}
	if r.URL != nil {
		return strings.TrimSpace(r.URL.Query().Get("token"))
	}
	return ""
}
