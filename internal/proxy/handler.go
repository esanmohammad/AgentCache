// Package proxy is the HTTP front door: it wires auth, classification, cache
// paths, in-flight coalescing and upstream forwarding. See PLAN.md §3.
package proxy

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"time"

	"github.com/go-chi/chi/v5"

	"agentcache/internal/auth"
	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/keying"
	"agentcache/internal/classifier"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
)

// Handler serves provider routes through the cache.
type Handler struct {
	reg     *provider.Registry
	auth    auth.Resolver
	cls     *classifier.Classifier
	paths   map[cache.Name]cache.Path
	group   *coalesce.Group
	metrics *obs.Metrics
	log     *slog.Logger
	client  *http.Client
}

// New builds a Handler.
func New(reg *provider.Registry, a auth.Resolver, cls *classifier.Classifier,
	paths map[cache.Name]cache.Path, group *coalesce.Group, metrics *obs.Metrics, log *slog.Logger) *Handler {
	return &Handler{
		reg:     reg,
		auth:    a,
		cls:     cls,
		paths:   paths,
		group:   group,
		metrics: metrics,
		log:     log,
		client:  &http.Client{Timeout: 5 * time.Minute},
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

		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, "read body: "+err.Error(), http.StatusBadRequest)
			return
		}
		_ = r.Body.Close()

		ident, err := h.auth.Resolve(r.Header.Get("Authorization"))
		if err != nil {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}

		req, err := ad.ParseRequest(body)
		if err != nil {
			// Unparseable request: pure passthrough, no caching.
			h.forwardAndCopy(w, r, ad, body, ident)
			h.observe(start, "parse", provLabel, "passthrough")
			return
		}
		req.Tenant = ident.Tenant

		// Streaming is handled in M8; for now bypass the cache and proxy raw.
		if req.Params.Stream {
			h.forwardAndCopy(w, r, ad, body, ident)
			h.observe(start, "stream", provLabel, "passthrough")
			return
		}

		dec := h.cls.Classify(req)
		p := h.paths[dec.Path]

		// Live hit?
		if p != nil && dec.Mode == cache.ModeLive {
			if resp, hit, lerr := p.Lookup(r.Context(), req); lerr == nil && hit {
				if out, eerr := ad.EncodeResponse(resp); eerr == nil {
					w.Header().Set("Content-Type", "application/json")
					w.Header().Set("X-AgentCache", "hit")
					_, _ = w.Write(out)
					h.observe(start, string(dec.Path), provLabel, "hit")
					return
				}
			}
		}

		// Miss: coalesce the upstream fetch on the canonical hash.
		hash, herr := keying.CanonicalHash(req)
		if herr != nil {
			hash = "nohash:" + provLabel
		}
		resp, _, derr := h.group.Do(hash, func() (*provider.CanonicalResponse, error) {
			return h.fetch(r, ad, body, ident)
		})
		if derr != nil {
			var rp *rawPassthrough
			if errors.As(derr, &rp) {
				writeRaw(w, rp)
				h.observe(start, string(dec.Path), provLabel, "passthrough")
				return
			}
			h.metrics.UpstreamErrors.Inc()
			http.Error(w, "upstream error: "+derr.Error(), http.StatusBadGateway)
			h.observe(start, string(dec.Path), provLabel, "error")
			return
		}

		// Store on a parseable success when the path is live.
		if p != nil && dec.Mode == cache.ModeLive {
			if serr := p.Store(r.Context(), req, resp); serr != nil {
				h.log.Warn("cache store failed", "path", dec.Path, "err", serr)
			}
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-AgentCache", "miss")
		_, _ = w.Write(resp.Raw)
		h.observe(start, string(dec.Path), provLabel, "miss")
	}
}

// fetch forwards to upstream and returns the parsed canonical response with its
// original wire bytes in .Raw. Non-2xx or unparseable bodies are returned as a
// *rawPassthrough error so they flow back to the client untouched.
func (h *Handler) fetch(r *http.Request, ad provider.Adapter, body []byte, ident auth.Identity) (*provider.CanonicalResponse, error) {
	status, raw, ctype, err := h.doUpstream(r.Context(), r, ad, body, ident)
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
func (h *Handler) forwardAndCopy(w http.ResponseWriter, r *http.Request, ad provider.Adapter, body []byte, ident auth.Identity) {
	up, err := h.buildUpstream(r.Context(), r, ad, body, ident)
	if err != nil {
		http.Error(w, "upstream build: "+err.Error(), http.StatusBadGateway)
		return
	}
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

func (h *Handler) doUpstream(ctx context.Context, r *http.Request, ad provider.Adapter, body []byte, ident auth.Identity) (int, []byte, string, error) {
	up, err := h.buildUpstream(ctx, r, ad, body, ident)
	if err != nil {
		return 0, nil, "", err
	}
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

func (h *Handler) buildUpstream(ctx context.Context, r *http.Request, ad provider.Adapter, body []byte, ident auth.Identity) (*http.Request, error) {
	target := strings.TrimRight(ad.Upstream(), "/") + r.URL.Path
	if r.URL.RawQuery != "" {
		target += "?" + r.URL.RawQuery
	}
	up, err := http.NewRequestWithContext(ctx, r.Method, target, strings.NewReader(string(body)))
	if err != nil {
		return nil, err
	}
	for k, vs := range r.Header {
		if isHopByHop(k) {
			continue
		}
		for _, v := range vs {
			up.Header.Add(k, v)
		}
	}
	up.Header.Set("Authorization", "Bearer "+ident.UpstreamKey)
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
