// Package proxy is the HTTP front door: it wires auth, classification, cache
// paths, in-flight coalescing and upstream forwarding. See PLAN.md §3.
package proxy

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/go-chi/chi/v5"

	"agentcache/internal/auth"
	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/keying"
	"agentcache/internal/cache/prefix"
	"agentcache/internal/cache/validity"
	"agentcache/internal/classifier"
	"agentcache/internal/cost"
	"agentcache/internal/dashboard"
	"agentcache/internal/gemcache"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
	"agentcache/internal/redact"
	"agentcache/internal/shadow"
)

// Handler serves provider routes through the cache. The tenant is derived from
// the inbound provider credential (passthrough auth), which is then forwarded
// upstream verbatim.
type Handler struct {
	reg     *provider.Registry
	cls     *classifier.Classifier
	paths   map[cache.Name]cache.Path
	group   *coalesce.Group
	metrics *obs.Metrics
	log     *slog.Logger
	shadow  *shadow.Engine         // learning & safety layer; nil disables shadow processing
	failure *shadow.FailureCache   // Pattern 6 negative cache; nil = off (default)
	breaker *shadow.CircuitBreaker // Pattern 6 circuit breaker; nil = off
	auth    auth.Authenticator     // identity/tenant resolution; defaults to passthrough
	quota   auth.Limiter           // per-tenant request budget; nil = unlimited (M20: any Limiter)
	// quotaMode labels QuotaDenied (passthrough|proxy_keys); set by SetAuth.
	quotaMode string
	stats     *dashboard.Stats // dashboard aggregator; nil = no dashboard stats
	cost      *cost.Engine     // cost engine for $-saved; nil = no $ estimate
	client    *http.Client
	// maxBody caps the request body via http.MaxBytesReader (0 = no cap).
	maxBody int64
	// streamWrite, when > 0, sets a per-chunk write deadline on SSE replays/forwards
	// (0 = none, the safe default — a global WriteTimeout would truncate streams).
	streamWrite time.Duration
	// inFlightSem bounds concurrently-handled provider requests (nil = unlimited).
	// Health/metrics routes are registered outside the Handler, so they bypass it.
	inFlightSem chan struct{}
	// upstreamSem bounds concurrent upstream round-trips (nil = unlimited).
	upstreamSem chan struct{}
	// gate, when set, rejects unsafe-to-cache responses before Store (M15). nil =
	// no gating (everything parseable is cached, the pre-M15 behavior).
	gate *validity.Gate
	// prefix, when set, meters a stable per-(tenant, caller) request prefix and,
	// when the prefix route is live, lets the adapter splice the provider's native
	// prefix-cache marker into the OUTBOUND body (M16). nil = off (the default;
	// detection-only/no injection). It never serves from cache and never affects
	// the cache key.
	prefix *prefix.Detector
	// redactor, when set, scrubs PII from the request BEFORE keying and from a
	// store-only copy of the response (M18). nil = off (default). The client still
	// receives the true upstream bytes; only the cache key and the stored copy are
	// scrubbed. Redaction is applied consistently to both sides of every shadow/
	// drift comparison (M22.10) so it cannot bias the divergence measurement.
	redactor redact.Redactor
	// tracer brackets classify/lookup/upstream/store with spans (M19). Never nil:
	// it defaults to obs.NopTracer() (zero-cost) and is replaced by SetObservability.
	tracer obs.Tracer
	// audit records control-plane actions (auth denials here; mode changes / key
	// mint / purge elsewhere) to slog + an optional sink (M19). nil = off; Record is
	// nil-safe. It NEVER carries a credential — auth denials log a key fingerprint.
	audit *obs.AuditLog
	// forwardReqID, when true, copies the correlation id into an outbound
	// X-AgentCache-Request-Id header on the upstream request (M19). It NEVER carries
	// the tenant or any credential. Default off.
	forwardReqID bool
	// gemCache, when set, manages Gemini EXPLICIT cachedContents resources off the
	// hot path (M23): on a confirmed stable prefix it asynchronously creates a
	// cachedContent for the request's systemInstruction+tools and, once ready,
	// references it in the OUTBOUND body (stripping those fields). nil = off (the
	// default; it is billable + makes outbound calls, so it is on-when-configured).
	// Like the prefix lane it never serves from cache and never affects the key.
	gemCache *gemcache.Manager
}

// SetObservability installs the tracer and audit log (M19). Both are nil-safe: a
// nil tracer leaves the zero-cost no-op in place, and a nil audit disables
// auditing (Record no-ops). Wiring-time only.
func (h *Handler) SetObservability(tracer obs.Tracer, audit *obs.AuditLog) {
	if tracer != nil {
		h.tracer = tracer
	}
	h.audit = audit
}

// SetForwardRequestID controls whether the correlation id is forwarded upstream
// in the X-AgentCache-Request-Id header (M19). Default off. Wiring-time only.
func (h *Handler) SetForwardRequestID(v bool) { h.forwardReqID = v }

// SetGeminiCache installs the Gemini explicit cachedContents manager (M23). nil
// leaves the lane off (the default). Wiring-time only — h.gemCache is then read
// without synchronization on the hot path.
func (h *Handler) SetGeminiCache(m *gemcache.Manager) { h.gemCache = m }

// SetObservers wires the dashboard stats collector and cost engine (M10). Both
// are optional: with neither set, the handler records nothing beyond the base
// Prometheus counters. The cost engine is what populates tokens_saved/usd_saved
// (Prometheus and dashboard) on cache hits.
func (h *Handler) SetObservers(stats *dashboard.Stats, costEngine *cost.Engine) {
	h.stats = stats
	h.cost = costEngine
}

// account records a request outcome to the dashboard stats and, on a hit, the
// tokens/$ saved (Prometheus + stats). It is the single place cache-hit value is
// tallied. resp is the served response on a hit (nil otherwise).
func (h *Handler) account(tenant, path, prov, decision string, resp *provider.CanonicalResponse) {
	var tokensSaved int
	var usdSaved float64
	if decision == "hit" && resp != nil {
		tokensSaved = cost.SavedTokens(resp.Usage)
		if h.cost != nil {
			usdSaved = h.cost.SavedUSD(resp.Model, resp.Usage)
		}
		h.metrics.TokensSaved.Add(float64(tokensSaved))
		h.metrics.USDSaved.Add(usdSaved)
	}
	if h.stats != nil {
		h.stats.Record(dashboard.Event{
			Path: path, Provider: prov, Tenant: tenant, Decision: decision,
			TokensSaved: tokensSaved, USDSaved: usdSaved, UnixNano: time.Now().UnixNano(),
		})
	}
}

// SetAuth installs a non-default Authenticator and an optional per-tenant quota
// limiter (M9/M20, PLAN.md §12). When unset the handler uses passthrough auth
// (tenant derived from the client's provider key, forwarded verbatim) with no
// quota, preserving the single-tenant default. A nil limiter disables quota
// enforcement. The limiter is an auth.Limiter interface (R8 — the one sanctioned
// widening), so the in-process token bucket or the Redis-backed limiter drops in
// without changing call sites.
func (h *Handler) SetAuth(a auth.Authenticator, lim auth.Limiter) {
	if a != nil {
		h.auth = a
	}
	h.quota = lim
	// Label quota denials by auth mode (low cardinality) for the QuotaDenied metric.
	if _, ok := a.(*auth.ProxyKeyAuth); ok {
		h.quotaMode = "proxy_keys"
	} else {
		h.quotaMode = "passthrough"
	}
}

// EnableFailureCache turns on Pattern 6 (failure caching + circuit breaker). It
// is off unless wired here, matching the per-route opt-in default. fc and cb may
// be set independently, though they are normally used together.
func (h *Handler) EnableFailureCache(fc *shadow.FailureCache, cb *shadow.CircuitBreaker) {
	h.failure = fc
	h.breaker = cb
}

// SetLimits installs the request-body cap (bytes; 0 = unlimited) and an optional
// per-stream write deadline (0 = none, the safe SSE default). Wiring-time only.
func (h *Handler) SetLimits(maxBodyBytes int64, streamWriteTimeout time.Duration) {
	h.maxBody = maxBodyBytes
	h.streamWrite = streamWriteTimeout
}

// SetInFlight installs an in-flight request semaphore (0 = unlimited). When the
// cap is reached a request is shed with 503 and never served a cached body.
// Wiring-time only.
func (h *Handler) SetInFlight(n int) {
	if n > 0 {
		h.inFlightSem = make(chan struct{}, n)
	}
}

// SetUpstreamConcurrency bounds concurrent upstream round-trips (0 = unlimited).
// Wiring-time only.
func (h *Handler) SetUpstreamConcurrency(n int) {
	if n > 0 {
		h.upstreamSem = make(chan struct{}, n)
	}
}

// acquireUpstream reserves an upstream-concurrency slot, returning a release func
// the caller must invoke when the round-trip (and, for streams, the body read) is
// done. When no cap is set it is a no-op. It respects ctx cancellation so a
// blocked acquire never outlives the request.
func (h *Handler) acquireUpstream(ctx context.Context) (func(), error) {
	if h.upstreamSem == nil {
		return func() {}, nil
	}
	select {
	case h.upstreamSem <- struct{}{}:
		var once sync.Once
		return func() { once.Do(func() { <-h.upstreamSem }) }, nil
	case <-ctx.Done():
		return func() {}, ctx.Err()
	}
}

// releaseOnClose releases an upstream-concurrency slot when the streamed response
// body is closed, so a stream holds its slot for its whole lifetime (not just the
// dial). Close is idempotent.
type releaseOnClose struct {
	io.ReadCloser
	release func()
	once    sync.Once
}

func (r *releaseOnClose) Close() error {
	r.once.Do(r.release)
	return r.ReadCloser.Close()
}

// SetCacheGate installs the cacheability gate (M15). With it set, a response the
// gate rejects (truncated, refused, empty, or a soft-error-as-200) is forwarded
// to the client but NOT stored — so a bad answer can't poison the cache. nil (the
// default) caches every parseable 2xx, preserving pre-M15 behavior. Wiring-time.
func (h *Handler) SetCacheGate(g *validity.Gate) { h.gate = g }

// SetPrefixDetector installs the Pattern 1 prefix-cache detector (M16). With it
// set, the non-stream parseable path meters a stable common request prefix per
// (tenant, caller); when the prefix route is live the matching adapter splices a
// native-cache marker into the OUTBOUND body only. nil (the default) disables
// prefix detection entirely (detection-only / no injection).
//
// CONTRACT: wiring-time only — call once before serving (h.prefix is then read
// lock-free per request, like the other Set* setters).
func (h *Handler) SetPrefixDetector(d *prefix.Detector) { h.prefix = d }

// SetRedactor installs the PII redactor (M18). With it set, the request is
// scrubbed before keying and the response is stored as a scrubbed copy, so the
// cache never persists PII; the client still gets the true upstream bytes on a
// miss. nil (the default) disables redaction. Wiring-time only.
func (h *Handler) SetRedactor(r redact.Redactor) { h.redactor = r }

// prefixAPIKey returns a non-reversible 16-hex-char fingerprint of a client
// credential, used to sub-partition the prefix detector per caller WITHOUT ever
// storing the raw key. Distinct callers under one tenant get distinct windows so
// one caller's prompt prefix never influences another's confirmed boundary; the
// tenant is always the outer partition, preserving isolation. An empty credential
// yields a stable fingerprint (all keyless callers of a tenant share one window).
func prefixAPIKey(cred string) string {
	sum := sha256.Sum256([]byte(cred))
	return hex.EncodeToString(sum[:])[:16]
}

// keyFingerprint returns a short, non-reversible identifier for a credential,
// safe to put in an audit record (M19). It is the SHA-256 hex prefix — never any
// byte of the raw key. An empty credential yields "(none)".
func keyFingerprint(cred string) string {
	if cred == "" {
		return "(none)"
	}
	sum := sha256.Sum256([]byte(cred))
	return hex.EncodeToString(sum[:])[:12]
}

// geminiCacheKey builds the tenant-isolated key under which a Gemini cachedContents
// resource is tracked (M23). It is tenant-FIRST and length-prefixed so one tenant's
// resource can never be referenced for another, sub-partitioned by the (already
// non-reversible) caller fingerprint and model, and salted with a hash of the
// create body so a changed system/tools prefix maps to a distinct resource. It is
// an in-process map key (never sent upstream), but follows the same injective
// discipline as every other isolation key in the system.
func geminiCacheKey(tenant, callerFp, model string, createBody []byte) string {
	sum := sha256.Sum256(createBody)
	return fmt.Sprintf("%d:%s%d:%s%d:%s%s",
		len(tenant), tenant, len(callerFp), callerFp, len(model), model,
		hex.EncodeToString(sum[:12]))
}

// New builds a Handler. eng may be nil to disable the shadow/learning layer.
func New(reg *provider.Registry, cls *classifier.Classifier,
	paths map[cache.Name]cache.Path, group *coalesce.Group, metrics *obs.Metrics, log *slog.Logger, eng *shadow.Engine) *Handler {
	return &Handler{
		reg:     reg,
		cls:     cls,
		paths:   paths,
		group:   group,
		metrics: metrics,
		log:     log,
		shadow:  eng,
		auth:    auth.PassthroughAuth{},
		client:  &http.Client{Timeout: 5 * time.Minute},
		tracer:  obs.NopTracer(),
	}
}

// Mount registers every adapter's routes on r.
func (h *Handler) Mount(r chi.Router) {
	for _, ad := range h.reg.All() {
		adapter := ad
		for _, route := range adapter.Routes() {
			r.MethodFunc(route.Method, route.Path, h.handle(adapter))
		}
	}
}

// upstreamReq is the immutable data needed to replay a request upstream. It is
// snapshotted from the inbound *http.Request so an asynchronous shadow sample can
// fetch after the handler has returned — at which point the original request (and
// its context) is no longer safe to read.
type upstreamReq struct {
	method   string
	path     string
	rawQuery string
	header   http.Header // cloned, owned by this value
	body     []byte
	// upstreamKey, when non-empty, is the real provider credential to substitute
	// into the forwarded request (proxy-keys mode). Empty means forward the
	// client's credential verbatim (passthrough).
	upstreamKey string
	// reqID is the request correlation id (M19), captured from the inbound context
	// so an async drift sample can still forward it. It is forwarded upstream only
	// when forwardReqID is set; it carries no tenant or credential.
	reqID string
}

func snapshotReq(r *http.Request, body []byte) upstreamReq {
	return upstreamReq{
		method:   r.Method,
		path:     r.URL.Path,
		rawQuery: r.URL.RawQuery,
		header:   r.Header.Clone(),
		body:     body,
		reqID:    obs.ReqIDFrom(r.Context()),
	}
}

// rawPassthrough carries an upstream response that should be streamed back to
// the client verbatim and not cached (non-2xx, or 2xx we could not parse). It
// implements error so it can ride the singleflight return channel, letting all
// coalesced callers share one upstream round-trip.
type rawPassthrough struct {
	status int
	body   []byte
	ctype  string
}

func (e *rawPassthrough) Error() string { return fmt.Sprintf("passthrough status %d", e.status) }

func (h *Handler) handle(ad provider.Adapter) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		provLabel := string(ad.Name())

		// In-flight limiter (overload protection). Acquired before any work so a
		// shed request costs nothing; released on return. Non-blocking: over the cap
		// the request is shed with 503 and NEVER a cached body. handleStream is only
		// reached from here, so this single gate covers streams too. Health/metrics
		// routes are registered outside the Handler, so they are never shed.
		if h.inFlightSem != nil {
			select {
			case h.inFlightSem <- struct{}{}:
				h.metrics.InFlight.Inc()
				defer func() { <-h.inFlightSem; h.metrics.InFlight.Dec() }()
			default:
				h.metrics.RejectedInFlight.Inc()
				http.Error(w, "server busy", http.StatusServiceUnavailable)
				h.observe(start, "limit", provLabel, "rejected")
				return
			}
		}

		// Cap the request body before reading it all into memory (OOM guard).
		if h.maxBody > 0 {
			r.Body = http.MaxBytesReader(w, r.Body, h.maxBody)
		}
		body, err := io.ReadAll(r.Body)
		if err != nil {
			var mbe *http.MaxBytesError
			if errors.As(err, &mbe) {
				http.Error(w, "request body too large", http.StatusRequestEntityTooLarge)
				h.observe(start, "body", provLabel, "too_large")
				return
			}
			http.Error(w, "read body: "+err.Error(), http.StatusBadRequest)
			return
		}
		_ = r.Body.Close()
		ur := snapshotReq(r, body)

		// Resolve identity (tenant + upstream credential + quota). Passthrough
		// derives the tenant from the client's own provider key; proxy-keys mode
		// resolves a minted key to a tenant and the real upstream key.
		id, aerr := h.auth.Authenticate(r)
		if aerr != nil {
			status := http.StatusUnauthorized
			if !errors.Is(aerr, auth.ErrNoCredentials) && !errors.Is(aerr, auth.ErrUnknownKey) {
				status = http.StatusBadGateway // key-store backend failure, not a bad credential
			}
			// Audit the denial (M19) with a NON-reversible key fingerprint only — never
			// the raw credential. Empty credential => "(none)".
			h.audit.Record(obs.AuditEvent{
				ReqID:    obs.ReqIDFrom(r.Context()),
				Actor:    "client",
				Action:   obs.ActionAuthDenied,
				Provider: provLabel,
				Detail:   "key=" + keyFingerprint(auth.CredentialFromRequest(r)) + " reason=" + aerr.Error(),
			})
			http.Error(w, "unauthorized", status)
			h.observe(start, "auth", provLabel, "unauthorized")
			return
		}
		tenant := id.Tenant
		// Enrich the request-scoped logger with the (opaque, safe-to-log) tenant id
		// so every downstream log line — non-stream and stream — carries it (M19).
		r = r.WithContext(obs.WithLogger(r.Context(), obs.LoggerFrom(r.Context()).With("tenant", tenant)))
		// The client credential is read once: it gates the credential rewrite below
		// and (fingerprinted) sub-partitions the prefix detector per caller. The raw
		// value is never stored or logged.
		clientCred := auth.CredentialFromRequest(r)
		// Per-tenant quota (proxy-keys mode may set a budget; passthrough leaves it
		// 0 = unlimited). Enforced before any upstream work so a throttled tenant
		// costs nothing.
		if h.quota != nil && !h.quota.Allow(tenant, id.QuotaPerMin) {
			h.metrics.QuotaDenied.WithLabelValues(h.quotaMode).Inc()
			http.Error(w, "quota exceeded", http.StatusTooManyRequests)
			h.observe(start, "quota", provLabel, "quota_exceeded")
			h.account(tenant, "quota", provLabel, "quota_exceeded", nil)
			return
		}
		// Rewrite the forwarded credential only when it differs from what the client
		// sent (proxy-keys mode); passthrough forwards the client's own key verbatim.
		if id.UpstreamKey != "" && id.UpstreamKey != clientCred {
			ur.upstreamKey = id.UpstreamKey
		}

		req, err := ad.ParseRequest(body)
		if err != nil {
			// Unparseable request: pure passthrough, no caching.
			h.forwardAndCopy(w, r.Context(), ad, ur)
			h.observe(start, "parse", provLabel, "passthrough")
			return
		}
		req.Tenant = tenant
		// Providers that encode the model in the URL (Gemini) fill it here.
		if m := ad.ModelFromPath(r.URL.Path); m != "" {
			req.Model = m
		}

		_, clsSpan := h.tracer.StartSpan(r.Context(), "classify")
		dec := h.cls.Classify(req)
		p := h.paths[dec.Path]
		clsSpan.SetAttr("path", string(dec.Path))
		clsSpan.SetAttr("mode", string(dec.Mode))
		clsSpan.End()
		route := shadow.Route{Path: dec.Path, Provider: string(req.Provider), Model: req.Model, Tenant: tenant}

		// Streaming (M8): capture-on-miss / replay-on-hit through the same lane the
		// classifier picked. Handled in stream.go so the SSE I/O stays isolated from
		// the non-stream JSON path. Most providers carry a "stream" body flag
		// (req.Params.Stream); Gemini signals streaming via the URL action and
		// classifies it through the provider.StreamPath optional interface.
		isStream, isSSE := false, false
		if sp, ok := ad.(provider.StreamPath); ok {
			isStream, isSSE = sp.StreamKind(r.URL.Path, r.URL.RawQuery)
		}
		if req.Params.Stream || isSSE {
			// Record the stream intent on the canonical request so it is truthful for
			// Gemini (whose body carries no stream flag). Note: for Gemini this does
			// NOT separate the cache key from the unary endpoint — the request body
			// (hence RawHash) is identical — so a Gemini :generateContent entry and a
			// :streamGenerateContent?alt=sse entry intentionally share one corpus. That
			// is correct: the body is identical so the model's answer is the same; the
			// proxy re-frames per the requesting client's transport (EncodeResponse for
			// unary, EncodeStream for SSE).
			req.Params.Stream = true
			// Redaction (M18): scrub before the stream lane keys/stores. The upstream
			// fetch uses ur (the original snapshot), so the provider still gets the true
			// request; streams do no prefix injection, so there is no ur.body to protect.
			if h.redactor != nil {
				h.redactor.ScrubRequest(req)
			}
			h.handleStream(w, r, ad, req, ur, dec, p, route, start, provLabel)
			return
		}
		if isStream {
			// A URL-signalled stream in a NON-SSE framing (Gemini's default
			// :streamGenerateContent JSON array). AgentCache's capture/replay lane only
			// reproduces SSE, so serving this from cache could mis-frame the reply.
			// Pass it straight through, uncached, streaming the upstream bytes verbatim.
			h.forwardAndCopy(w, r.Context(), ad, ur)
			h.observe(start, string(dec.Path), provLabel, "passthrough")
			h.account(tenant, string(dec.Path), provLabel, "passthrough", nil)
			return
		}

		// Pattern 1 prefix-cache assist (M16), non-stream path only. Feed the
		// per-(tenant, caller) window so a stable shared prefix can be confirmed,
		// and — when the prefix route is live — let the adapter splice a native
		// prefix-cache marker into the UPSTREAM body. Two invariants hold this safe:
		//   * Keying is untouched. The cache key (RawHash/ExactKey, the coalKey
		//     below) is derived from req, never from ur.body, so two requests that
		//     differ only by an injected breakpoint still share a key and coalesce.
		//   * Serving is untouched. Injection only changes what we send upstream on a
		//     miss; it never changes which response we serve, so it is safe even on a
		//     live hit (which short-circuits before any upstream call). Off/shadow
		//     modes meter confirmations without rewriting the body.
		// gemInjectedKey is the gemcache key whose resource was referenced in this
		// request's OUTBOUND body (M23), or "" if none. If the upstream then rejects the
		// request, the handler invalidates this key so a server-side resource drop
		// self-heals (recreated on the next Reference) instead of failing every matching
		// miss until local expiry.
		var gemInjectedKey string
		if h.prefix != nil {
			if pmode := h.cls.PathMode(cache.PathPrefix, req); pmode != cache.ModeOff {
				if boundary, stable := h.prefix.Observe(tenant, prefixAPIKey(clientCred), req.Raw); stable && boundary > 0 {
					h.metrics.PrefixConfirmed.WithLabelValues(provLabel).Inc()
					if pmode == cache.ModeLive {
						if injected := ad.InjectPrefixCache(req, boundary); len(injected) > 0 && !bytes.Equal(injected, req.Raw) {
							ur.body = injected
							h.metrics.PrefixInjected.WithLabelValues(provLabel).Inc()
						}
						// Gemini explicit cachedContent (M23): on the same confirmed-prefix
						// signal, reference a ready cachedContents resource (created off the
						// hot path) and strip the system+tools it now provides. Only mutates
						// the OUTBOUND body; keying is from req, never ur.body. The effective
						// upstream credential (proxy-keys substitute, else the client's own)
						// authenticates the async create — tenant-isolated by the key below.
						if h.gemCache != nil {
							if ga, ok := ad.(*provider.GeminiAdapter); ok {
								if createBody, ok := ga.BuildCachedContent(req.Raw, req.Model, h.gemCache.TTLString()); ok {
									cred := clientCred
									if ur.upstreamKey != "" {
										cred = ur.upstreamKey
									}
									key := geminiCacheKey(tenant, prefixAPIKey(clientCred), req.Model, createBody)
									if name := h.gemCache.Reference(ga.CachedContentsURL(), key, createBody, cred); name != "" {
										if rewritten, ierr := ga.InjectCachedContent(ur.body, name); ierr == nil && len(rewritten) > 0 {
											ur.body = rewritten
											gemInjectedKey = key
											h.metrics.PrefixInjected.WithLabelValues(provLabel).Inc()
										}
									}
								}
							}
						}
					}
				}
			}
		}

		// PII redaction (M18): scrub the request HERE — after prefix injection has
		// captured the true outbound body into ur.body (so the upstream still gets the
		// real request), but BEFORE any keying below — so the cache key reflects the
		// scrubbed form and two requests differing only in PII share an entry. Mutates
		// req in place; ur.body is untouched.
		if h.redactor != nil {
			h.redactor.ScrubRequest(req)
		}

		// Live hit?
		if p != nil && dec.Mode == cache.ModeLive {
			lkCtx, lkSpan := h.tracer.StartSpan(r.Context(), "lookup")
			resp, hit, lerr := p.Lookup(lkCtx, req)
			if hit {
				lkSpan.SetAttr("result", "hit")
			} else {
				lkSpan.SetAttr("result", "miss")
			}
			lkSpan.End()
			if lerr == nil && hit {
				// Replay the original upstream bytes verbatim for a byte-perfect
				// hit; only re-encode from the canonical form if Raw is absent.
				out := resp.Raw
				if len(out) == 0 {
					out, _ = ad.EncodeResponse(resp)
				}
				if len(out) > 0 {
					w.Header().Set("Content-Type", "application/json")
					w.Header().Set("X-AgentCache", "hit")
					_, _ = w.Write(out)
					h.observe(start, string(dec.Path), provLabel, "hit")
					h.account(tenant, string(dec.Path), provLabel, "hit", resp)
					// Permanent shadow sample: re-check a fraction of live hits on
					// approximate routes against upstream to detect drift (PLAN.md
					// §10). Exact lanes (not cache.Scored) are correct by
					// construction and are never sampled. The sample is a billable
					// upstream re-call, so it is additionally gated by the M20 cost
					// ceiling: estUSD prices this route's re-call against the per-route
					// rate + global USD/min budget.
					if h.shadow != nil && isScored(p) {
						estUSD := h.shadow.SampleCostUSD(resp.Model, resp.Usage)
						if h.shadow.ShouldSampleLive(route, estUSD) {
							hash, _ := keying.RawHash(req)
							go h.driftSample(route, hash, resp, ad, ur)
						}
					}
					return
				}
			}
		}

		// Miss: coalesce the upstream fetch. The coalescing key is the
		// isolation-salted exact key (tenant+provider+model+body), NOT the bare
		// body hash — otherwise two tenants (or two URL-path models) with identical
		// bodies would share a single in-flight upstream call, leaking one tenant's
		// credentialed response to another. hash (body-only) is still used as the
		// reqHash log/sample id and as the body component of the failure key.
		hash, herr := keying.RawHash(req)
		if herr != nil {
			hash = "nohash:" + provLabel
		}
		coalKey, ckErr := keying.ExactKey(req)
		if ckErr != nil {
			coalKey = "nokey:" + tenant + ":" + provLabel + ":" + req.Model
		}

		// Pattern 6 (off by default): short-circuit a retry storm against a
		// failing upstream. Order matters: the negative cache is consulted FIRST
		// (replay a recent retryable error without any breaker/upstream
		// interaction), then the breaker gates the actual upstream call. This
		// ordering guarantees that a half-open probe is only admitted when we will
		// truly reach upstream, so the probe always resolves and the breaker can
		// never wedge half-open. Both keys are tenant- and model-scoped, so one
		// tenant's (or model's) failures never affect another.
		failKey := shadow.FailureKey(tenant, provLabel, req.Model, hash)
		breakerKey := breakerKeyFor(tenant, provLabel)
		if h.failure != nil {
			if e, ok, _ := h.failure.Get(r.Context(), failKey); ok {
				writeRaw(w, &rawPassthrough{status: e.Status, body: e.Body, ctype: e.CType})
				h.observe(start, string(dec.Path), provLabel, "failure_cache")
				h.account(tenant, string(dec.Path), provLabel, "failure_cache", nil)
				return
			}
		}
		if h.breaker != nil && !h.breaker.Allow(breakerKey) {
			http.Error(w, "upstream circuit open", http.StatusServiceUnavailable)
			h.observe(start, string(dec.Path), provLabel, "circuit_open")
			h.account(tenant, string(dec.Path), provLabel, "circuit_open", nil)
			return
		}

		// All side-effect accounting (breaker, negative cache, upstream-error
		// metric) happens INSIDE the singleflight function so it runs exactly once
		// per real upstream call — never once per coalesced caller, which would
		// over-trip the breaker under concurrent identical load.
		fetchStart := time.Now()
		fetchCtx, fetchSpan := h.tracer.StartSpan(r.Context(), "upstream.fetch")
		fetchSpan.SetAttr("provider", provLabel)
		resp, _, derr := h.group.Do(coalKey, func() (*provider.CanonicalResponse, error) {
			fresp, ferr := h.fetch(fetchCtx, ad, ur)
			if ferr != nil {
				var rp *rawPassthrough
				if errors.As(ferr, &rp) {
					if shadow.IsRetryable(rp.status, rp.body) {
						if h.failure != nil {
							_ = h.failure.Put(r.Context(), failKey, &shadow.FailureEntry{Status: rp.status, Body: rp.body, CType: rp.ctype})
						}
						h.breakerFailure(breakerKey)
					} else {
						// A non-retryable response (e.g. 400/401/404) means the
						// upstream is healthy — it just rejected this request. Resolve
						// the probe as a success so a client error never trips the
						// breaker.
						h.breakerSuccess(breakerKey)
					}
					return fresp, ferr
				}
				// Transport-level failure (no HTTP response): retryable (status 0).
				h.metrics.UpstreamErrors.Inc()
				h.breakerFailure(breakerKey)
				if h.failure != nil {
					_ = h.failure.Put(r.Context(), failKey, &shadow.FailureEntry{
						Status: http.StatusBadGateway,
						Body:   []byte(`{"error":"upstream unreachable"}`),
						CType:  "application/json",
					})
				}
				return fresp, ferr
			}
			h.breakerSuccess(breakerKey)
			return fresp, ferr
		})
		if derr != nil {
			fetchSpan.RecordError(derr)
		}
		fetchSpan.End()
		if derr != nil {
			var rp *rawPassthrough
			if errors.As(derr, &rp) {
				// Reference-side fail-open (M23): the upstream rejected a request whose
				// body referenced an injected cachedContents resource. Drop the tracked
				// resource so the next Reference recreates it — this self-heals a
				// server-side resource drop (eviction/delete/quota) instead of re-failing
				// every matching miss until local expiry. Invalidating on any rejection is
				// safe (a recreate is at worst one wasted, fail-open create).
				if gemInjectedKey != "" && h.gemCache != nil {
					h.gemCache.Invalidate(gemInjectedKey)
				}
				writeRaw(w, rp)
				h.observe(start, string(dec.Path), provLabel, "passthrough")
				h.account(tenant, string(dec.Path), provLabel, "passthrough", nil)
				return
			}
			// Transport error. When Pattern 6 is on it was negative-cached above; we
			// serve the same synthetic gateway error to every coalesced caller.
			if h.failure != nil {
				writeRaw(w, &rawPassthrough{status: http.StatusBadGateway, body: []byte(`{"error":"upstream unreachable"}`), ctype: "application/json"})
				h.observe(start, string(dec.Path), provLabel, "passthrough")
				h.account(tenant, string(dec.Path), provLabel, "passthrough", nil)
				return
			}
			http.Error(w, "upstream error: "+derr.Error(), http.StatusBadGateway)
			h.observe(start, string(dec.Path), provLabel, "error")
			h.account(tenant, string(dec.Path), provLabel, "error", nil)
			return
		}
		upstreamLatency := time.Since(fetchStart)

		// Shadow mode on an approximate route: compare what the lane WOULD have
		// served against the real response and record the divergence so the
		// threshold learner can calibrate. Done before Store so the candidate
		// reflects the pre-store corpus.
		if h.shadow != nil && dec.Mode == cache.ModeShadow {
			if sc, ok := p.(cache.Scored); ok {
				cand, sim, had, lerr := sc.LookupScored(r.Context(), req)
				if lerr == nil {
					// M22.10: the candidate came from the cache (a scrubbed copy under
					// redaction); compare it against a SCRUBBED view of the fresh upstream
					// response so redaction is consistent on both sides and cannot inflate
					// the measured divergence.
					h.shadow.RecordDivergence(route, hash, cand, sim, had, h.storeView(resp), upstreamLatency)
				}
			}
		}

		// Cacheability gate (M15): a truncated / refused / empty / soft-error-as-200
		// response is unsafe to replay for a full TTL. When the gate rejects it, the
		// client still receives this fresh upstream answer, but it is NOT stored.
		cacheable, reason := true, ""
		if h.gate != nil {
			cacheable, reason = h.gate.Cacheable(resp)
		}
		// Populate the cache on any non-off lane (shadow included, so a lane can
		// build its corpus before being promoted to live). Serving is still
		// gated to live mode by the lookup block above.
		if cacheable && p != nil && dec.Mode != cache.ModeOff {
			// Store a redaction-scrubbed COPY (M18) — never the bytes we return to the
			// client. storeView is the identity when redaction is off.
			stCtx, stSpan := h.tracer.StartSpan(r.Context(), "store")
			stSpan.SetAttr("path", string(dec.Path))
			serr := p.Store(stCtx, req, h.storeView(resp))
			if serr != nil {
				stSpan.RecordError(serr)
				obs.LoggerFrom(r.Context()).Warn("cache store failed", "path", dec.Path, "err", serr)
			}
			stSpan.End()
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-AgentCache", "miss")
		_, _ = w.Write(resp.Raw)
		if cacheable {
			h.observe(start, string(dec.Path), provLabel, "miss")
			h.account(tenant, string(dec.Path), provLabel, "miss", nil)
		} else {
			h.metrics.Uncacheable.WithLabelValues(reason).Inc()
			h.observe(start, string(dec.Path), provLabel, "uncacheable")
			h.account(tenant, string(dec.Path), provLabel, "uncacheable", nil)
		}
	}
}

// driftSample fetches a fresh upstream response (bypassing the in-flight cache)
// and feeds the served-vs-real comparison to the drift detector. It runs after
// the client has been served, on a background context, from a request snapshot.
func (h *Handler) driftSample(route shadow.Route, hash string, served *provider.CanonicalResponse, ad provider.Adapter, ur upstreamReq) {
	ctx, cancel := context.WithTimeout(context.Background(), h.client.Timeout)
	defer cancel()
	fetchStart := time.Now()
	real, err := h.fetch(ctx, ad, ur)
	if err != nil {
		return // upstream error / passthrough: no usable comparison
	}
	// Record the actual cost of this billable sample against the M20 ceiling (and
	// the SampleSpendUSD meter). Done before the comparison so spend is accounted
	// even if the observation below is a no-op.
	h.shadow.RecordSampleSpend(h.shadow.SampleCostUSD(real.Model, real.Usage))
	// Similarity is not used by drift detection (it watches match-rate); a live
	// hit already cleared the serve threshold, so record it as fully confident.
	// M22.10: `served` came from the cache (scrubbed under redaction), so compare it
	// against a scrubbed view of the fresh upstream response — consistent redaction
	// on both sides, never a biased divergence.
	h.shadow.ObserveLiveSample(route, hash, served, 1.0, h.storeView(real), time.Since(fetchStart))
}

// storeView returns the response as it is persisted to / compared against the
// cache: a redaction-scrubbed copy when a redactor is set, else resp unchanged.
// It is the single place the "cache holds the scrubbed view" rule is applied, so
// Store and every shadow/drift comparison stay consistent (M18/M22.10).
func (h *Handler) storeView(resp *provider.CanonicalResponse) *provider.CanonicalResponse {
	if h.redactor == nil {
		return resp
	}
	return h.redactor.ScrubResponse(resp)
}

// isScored reports whether p exposes a retrieval score (approximate lane).
func isScored(p cache.Path) bool {
	_, ok := p.(cache.Scored)
	return ok
}

// breakerKeyFor builds the circuit-breaker key for a (tenant, provider) pair with
// a length-prefixed encoding, so injectivity does not depend on any out-of-package
// invariant about which bytes a tenant id may contain.
func breakerKeyFor(tenant, provider string) string {
	return fmt.Sprintf("%d:%s%d:%s", len(tenant), tenant, len(provider), provider)
}

// breakerSuccess / breakerFailure resolve a circuit-breaker outcome, no-op when
// the breaker is disabled. Every admitted request must call exactly one of these
// so a half-open probe always resolves.
func (h *Handler) breakerSuccess(key string) {
	if h.breaker != nil {
		h.breaker.OnSuccess(key)
	}
}

func (h *Handler) breakerFailure(key string) {
	if h.breaker != nil {
		h.breaker.OnFailure(key)
	}
}

// fetch forwards to upstream and returns the parsed canonical response with its
// original wire bytes in .Raw. Non-2xx or unparseable bodies are returned as a
// *rawPassthrough error so they flow back to the client untouched.
func (h *Handler) fetch(ctx context.Context, ad provider.Adapter, ur upstreamReq) (*provider.CanonicalResponse, error) {
	status, raw, ctype, err := h.doUpstream(ctx, ad, ur)
	if err != nil {
		return nil, err
	}
	if status < 200 || status >= 300 {
		return nil, &rawPassthrough{status: status, body: raw, ctype: ctype}
	}
	resp, perr := ad.ParseResponse(raw)
	if perr != nil {
		return nil, &rawPassthrough{status: status, body: raw, ctype: ctype}
	}
	resp.Raw = raw
	resp.CreatedUnix = time.Now().Unix()
	return resp, nil
}

// forwardAndCopy proxies the request and copies the upstream response straight
// to the client (used for streaming and unparseable requests).
func (h *Handler) forwardAndCopy(w http.ResponseWriter, ctx context.Context, ad provider.Adapter, ur upstreamReq) {
	up, err := h.buildUpstream(ctx, ad, ur)
	if err != nil {
		http.Error(w, "upstream build: "+err.Error(), http.StatusBadGateway)
		return
	}
	release, aerr := h.acquireUpstream(ctx)
	if aerr != nil {
		http.Error(w, "upstream: "+aerr.Error(), http.StatusBadGateway)
		return
	}
	defer release()
	resp, err := h.client.Do(up)
	if err != nil {
		h.metrics.UpstreamErrors.Inc()
		http.Error(w, "upstream: "+err.Error(), http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()
	for k, vs := range resp.Header {
		for _, v := range vs {
			w.Header().Add(k, v)
		}
	}
	w.Header().Set("X-AgentCache", "passthrough")
	w.WriteHeader(resp.StatusCode)
	flusher, _ := w.(http.Flusher)
	buf := make([]byte, 32*1024)
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			_, _ = w.Write(buf[:n])
			if flusher != nil {
				flusher.Flush()
			}
		}
		if rerr != nil {
			break
		}
	}
}

func (h *Handler) doUpstream(ctx context.Context, ad provider.Adapter, ur upstreamReq) (int, []byte, string, error) {
	up, err := h.buildUpstream(ctx, ad, ur)
	if err != nil {
		return 0, nil, "", err
	}
	release, aerr := h.acquireUpstream(ctx)
	if aerr != nil {
		return 0, nil, "", aerr
	}
	defer release()
	resp, err := h.client.Do(up)
	if err != nil {
		return 0, nil, "", err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return 0, nil, "", err
	}
	return resp.StatusCode, raw, resp.Header.Get("Content-Type"), nil
}

func (h *Handler) buildUpstream(ctx context.Context, ad provider.Adapter, ur upstreamReq) (*http.Request, error) {
	// Clone the forwarded headers (minus hop-by-hop) into a fresh map so a
	// credential rewrite never mutates the request snapshot (which a concurrent
	// shadow/drift fetch may also read).
	//
	// Accept-Encoding is dropped deliberately: AgentCache parses, caches, and
	// re-encodes response bodies, so it must work on plaintext. Forwarding the
	// client's Accept-Encoding (Go's own transport adds "gzip") would make the
	// upstream return a compressed body that the Go transport then declines to
	// auto-decompress (it only decompresses gzip it requested itself), leaving the
	// adapter to parse gzip bytes — which fails, forcing every response to
	// passthrough and NEVER cache. By omitting it, this transport negotiates and
	// transparently decompresses, so the adapter always sees JSON.
	hdr := make(http.Header, len(ur.header))
	for k, vs := range ur.header {
		if isHopByHop(k) || http.CanonicalHeaderKey(k) == "Accept-Encoding" {
			continue
		}
		for _, v := range vs {
			hdr.Add(k, v)
		}
	}

	// Correlation id forwarding (M19), opt-in. Carries ONLY the opaque request id —
	// never the tenant or any credential — so an upstream/provider log can be joined
	// to ours. Off by default.
	if h.forwardReqID && ur.reqID != "" {
		hdr.Set(obs.RequestIDHeader, ur.reqID)
	}

	rawQuery := ur.rawQuery
	// Proxy-keys mode: substitute the real upstream credential wherever the client
	// placed it (header or ?key= query). Passthrough leaves upstreamKey empty and
	// forwards the client's own credential verbatim.
	if ur.upstreamKey != "" {
		q, _ := url.ParseQuery(rawQuery)
		if auth.InjectCredential(hdr, q, ur.upstreamKey) {
			rawQuery = q.Encode()
		}
	}

	target := strings.TrimRight(ad.Upstream(), "/") + ur.path
	if rawQuery != "" {
		target += "?" + rawQuery
	}
	up, err := http.NewRequestWithContext(ctx, ur.method, target, strings.NewReader(string(ur.body)))
	if err != nil {
		return nil, err
	}
	up.Header = hdr
	up.Host = ""
	return up, nil
}

func isHopByHop(h string) bool {
	switch http.CanonicalHeaderKey(h) {
	case "Connection", "Keep-Alive", "Proxy-Authenticate", "Proxy-Authorization",
		"Te", "Trailer", "Transfer-Encoding", "Upgrade", "Host", "Content-Length":
		return true
	}
	return false
}

func writeRaw(w http.ResponseWriter, rp *rawPassthrough) {
	if rp.ctype != "" {
		w.Header().Set("Content-Type", rp.ctype)
	}
	w.Header().Set("X-AgentCache", "passthrough")
	w.WriteHeader(rp.status)
	_, _ = w.Write(rp.body)
}

func (h *Handler) observe(start time.Time, path, prov, decision string) {
	h.metrics.Requests.WithLabelValues(path, prov, decision).Inc()
	h.metrics.Latency.Observe(time.Since(start).Seconds())
}
