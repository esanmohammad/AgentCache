package proxy

// Streaming support (PLAN.md §11). The four adapters already implement the wire
// halves — DecodeStream accumulates an upstream SSE/JSON stream into a
// CanonicalResponse, and EncodeStream replays a CanonicalResponse as a
// provider-correct synthetic SSE stream. This file wires both into the proxy:
//
//   - Stream MISS: open the upstream stream and TEE it — every byte is forwarded
//     to the client verbatim (so the client sees the real, live stream) while the
//     same bytes are fed to DecodeStream, which assembles the CanonicalResponse.
//     On clean end, the response is stored on the chosen lane (shadow or live) so
//     a future identical request can be served from cache.
//
//   - Stream HIT (live): load the CanonicalResponse and replay it via EncodeStream
//     as synthetic, provider-correct SSE. The client-visible *content* (assembled
//     text, tool calls, finish reason, usage) is byte-equivalent to the original
//     stream because DecodeStream/EncodeStream round-trip (proven by the adapter
//     round-trip tests).
//
// Streams are intentionally NOT coalesced: a single live upstream stream cannot
// be fanned out to N clients without buffering it whole, which would defeat
// streaming. Each stream miss therefore performs its own upstream call.

import (
	"context"
	"io"
	"net/http"
	"time"

	"agentcache/internal/cache"
	"agentcache/internal/cache/keying"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
	"agentcache/internal/shadow"
)

// streamContentType is the media type used when replaying a cached stream. All
// four adapters' EncodeStream implementations emit SSE `data:` framing, so the
// synthetic replay is always served as an event stream regardless of the exact
// framing the original upstream used.
const streamContentType = "text/event-stream"

// flushWriter wraps an http.ResponseWriter so each Write is flushed to the
// client immediately, which is what makes a streamed response actually stream
// (rather than buffering until the handler returns). When d > 0 it resets a
// per-chunk write deadline before each Write (opt-in StreamWriteTimeout) so a
// stalled client cannot hold a streaming connection forever — without imposing a
// global server WriteTimeout that would truncate healthy long streams. d == 0
// means no deadline (the default). Deadline errors are ignored so a transport
// that doesn't support deadlines (e.g. httptest) degrades to no-deadline.
type flushWriter struct {
	w  io.Writer
	f  http.Flusher
	rc *http.ResponseController
	d  time.Duration
}

func (fw *flushWriter) Write(p []byte) (int, error) {
	if fw.rc != nil && fw.d > 0 {
		_ = fw.rc.SetWriteDeadline(time.Now().Add(fw.d))
	}
	n, err := fw.w.Write(p)
	if fw.f != nil {
		fw.f.Flush()
	}
	return n, err
}

// newFlushWriter builds a flushWriter for w, attaching a per-chunk write deadline
// only when the handler has a positive StreamWriteTimeout configured.
func (h *Handler) newFlushWriter(w http.ResponseWriter) *flushWriter {
	flusher, _ := w.(http.Flusher)
	fw := &flushWriter{w: w, f: flusher}
	if h.streamWrite > 0 {
		fw.rc = http.NewResponseController(w)
		fw.d = h.streamWrite
	}
	return fw
}

// handleStream serves a streaming request through the cache. It mirrors the
// non-stream flow in handle(): a live lookup may replay a cached stream, and a
// miss forwards-and-captures from upstream. dec/p/route are already computed by
// the caller.
func (h *Handler) handleStream(
	w http.ResponseWriter, r *http.Request, ad provider.Adapter,
	req *provider.CanonicalRequest, ur upstreamReq, dec cache.Decision,
	p cache.Path, route shadow.Route, start time.Time, provLabel string,
) {
	// Live hit: replay the cached stream as synthetic SSE.
	if p != nil && dec.Mode == cache.ModeLive {
		lkCtx, lkSpan := h.tracer.StartSpan(r.Context(), "lookup")
		resp, hit, lerr := p.Lookup(lkCtx, req)
		lkSpan.End()
		if lerr == nil && hit {
			if err := h.replayStream(w, ad, resp, "hit"); err != nil {
				obs.LoggerFrom(r.Context()).Warn("stream replay failed", "path", dec.Path, "err", err)
			}
			h.observe(start, string(dec.Path), provLabel, "hit")
			h.account(req.Tenant, string(dec.Path), provLabel, "hit", resp)
			return
		}
	}

	// Miss. Pattern 6 (off by default) short-circuits a retry storm against a
	// failing upstream, with the SAME ordering as the non-stream path: the
	// negative cache is consulted first, then the breaker gates the real call.
	// Both keys are tenant- and model-scoped. Streams are not coalesced, so each
	// admitted request makes exactly one upstream call and resolves the breaker
	// exactly once.
	hash, herr := keying.RawHash(req)
	if herr != nil {
		hash = "nohash:" + provLabel
	}
	failKey := shadow.FailureKey(req.Tenant, provLabel, req.Model, hash)
	breakerKey := breakerKeyFor(req.Tenant, provLabel)
	if h.failure != nil {
		if e, ok, _ := h.failure.Get(r.Context(), failKey); ok {
			writeRaw(w, &rawPassthrough{status: e.Status, body: e.Body, ctype: e.CType})
			h.observe(start, string(dec.Path), provLabel, "failure_cache")
			h.account(req.Tenant, string(dec.Path), provLabel, "failure_cache", nil)
			return
		}
	}
	if h.breaker != nil && !h.breaker.Allow(breakerKey) {
		http.Error(w, "upstream circuit open", http.StatusServiceUnavailable)
		h.observe(start, string(dec.Path), provLabel, "circuit_open")
		h.account(req.Tenant, string(dec.Path), provLabel, "circuit_open", nil)
		return
	}

	upCtx, upSpan := h.tracer.StartSpan(r.Context(), "upstream.open")
	upSpan.SetAttr("provider", provLabel)
	up, err := h.openUpstream(upCtx, ad, ur)
	if err != nil {
		upSpan.RecordError(err)
	}
	upSpan.End()
	if err != nil {
		// Transport-level failure (no HTTP response): retryable (status 0).
		h.metrics.UpstreamErrors.Inc()
		h.breakerFailure(breakerKey)
		if h.failure != nil {
			_ = h.failure.Put(r.Context(), failKey, &shadow.FailureEntry{
				Status: http.StatusBadGateway,
				Body:   []byte(`{"error":"upstream unreachable"}`),
				CType:  "application/json",
			})
			writeRaw(w, &rawPassthrough{status: http.StatusBadGateway, body: []byte(`{"error":"upstream unreachable"}`), ctype: "application/json"})
		} else {
			http.Error(w, "upstream error: "+err.Error(), http.StatusBadGateway)
		}
		h.observe(start, string(dec.Path), provLabel, "error")
		h.account(req.Tenant, string(dec.Path), provLabel, "error", nil)
		return
	}
	defer up.Body.Close()

	// Non-2xx: stream nothing; copy the error body back verbatim and account for
	// it (negative-cache + breaker) exactly like the non-stream path.
	if up.StatusCode < 200 || up.StatusCode >= 300 {
		raw, _ := io.ReadAll(up.Body)
		ctype := up.Header.Get("Content-Type")
		if shadow.IsRetryable(up.StatusCode, raw) {
			if h.failure != nil {
				_ = h.failure.Put(r.Context(), failKey, &shadow.FailureEntry{Status: up.StatusCode, Body: raw, CType: ctype})
			}
			h.breakerFailure(breakerKey)
		} else {
			// A non-retryable response means the upstream is healthy — it just
			// rejected this request. Resolve the probe as success.
			h.breakerSuccess(breakerKey)
		}
		writeRaw(w, &rawPassthrough{status: up.StatusCode, body: raw, ctype: ctype})
		h.observe(start, string(dec.Path), provLabel, "passthrough")
		h.account(req.Tenant, string(dec.Path), provLabel, "passthrough", nil)
		return
	}
	h.breakerSuccess(breakerKey)

	// 2xx stream. Forward bytes to the client as they arrive while teeing them
	// into DecodeStream for canonical accumulation. Headers are written before
	// the first byte so the client begins receiving the live stream immediately.
	// The upstream Content-Type is preserved verbatim (charset and all) and
	// captured on the canonical response so replay-on-hit reproduces it.
	upstreamCT := up.Header.Get("Content-Type")
	if upstreamCT != "" {
		w.Header().Set("Content-Type", upstreamCT)
	} else {
		w.Header().Set("Content-Type", streamContentType)
	}
	w.Header().Set("X-AgentCache", "miss")
	w.WriteHeader(http.StatusOK)

	fw := h.newFlushWriter(w)
	tee := io.TeeReader(up.Body, fw)
	cr, derr := ad.DecodeStream(tee, func(provider.Delta) {})
	// Always forward any bytes the decoder did not itself consume. Some decoders
	// stop reading before EOF (openai-chat breaks at `data: [DONE]`), leaving
	// later upstream frames unread in up.Body; without this drain the client would
	// receive a truncated stream. For decoders that read to EOF this is a no-op.
	_, _ = io.Copy(fw, up.Body)
	if derr != nil {
		// Decode failed: the client still got the full raw stream (teed + drained),
		// but we have no trustworthy canonical form to cache.
		obs.LoggerFrom(r.Context()).Warn("stream decode failed; forwarded raw, not cached", "path", dec.Path, "err", derr)
		h.observe(start, string(dec.Path), provLabel, "miss")
		return
	}

	// Stamp the store time if the adapter did not derive one from the stream.
	if cr.CreatedUnix == 0 {
		cr.CreatedUnix = time.Now().Unix()
	}
	cr.StreamMediaType = upstreamCT
	// Cacheability gate (M15): the client already received the full live stream via
	// the tee; only the decision to STORE is gated. A truncated/refused/empty/
	// soft-error stream is forwarded but not cached.
	cacheable, reason := true, ""
	if h.gate != nil {
		cacheable, reason = h.gate.Cacheable(cr)
	}
	// Populate the cache on any non-off lane (shadow included). Serving is gated
	// to live mode by the lookup block above. The replay path reconstructs the
	// stream from the canonical form via EncodeStream, so the original wire chunks
	// need not be retained.
	if cacheable && p != nil && dec.Mode != cache.ModeOff {
		// Store a redaction-scrubbed copy (M18); the client already got the true live
		// stream via the tee above. storeView is the identity when redaction is off.
		stCtx, stSpan := h.tracer.StartSpan(r.Context(), "store")
		stSpan.SetAttr("path", string(dec.Path))
		if serr := p.Store(stCtx, req, h.storeView(cr)); serr != nil {
			stSpan.RecordError(serr)
			obs.LoggerFrom(r.Context()).Warn("cache store failed", "path", dec.Path, "err", serr)
		}
		stSpan.End()
	}
	if cacheable {
		h.observe(start, string(dec.Path), provLabel, "miss")
		h.account(req.Tenant, string(dec.Path), provLabel, "miss", nil)
	} else {
		h.metrics.Uncacheable.WithLabelValues(reason).Inc()
		h.observe(start, string(dec.Path), provLabel, "uncacheable")
		h.account(req.Tenant, string(dec.Path), provLabel, "uncacheable", nil)
	}
}

// replayStream writes resp to the client as a synthetic, provider-correct SSE
// stream. The Content-Type captured at stream time is reproduced so a hit's
// response headers match the original miss (falling back to text/event-stream
// for entries cached on the non-stream path). Replay is always instant (no
// artificial pacing); a PacePolicy with a per-chunk delay can be plumbed through
// later for demos.
func (h *Handler) replayStream(w http.ResponseWriter, ad provider.Adapter, resp *provider.CanonicalResponse, cacheState string) error {
	ct := resp.StreamMediaType
	if ct == "" {
		ct = streamContentType
	}
	w.Header().Set("Content-Type", ct)
	w.Header().Set("X-AgentCache", cacheState)
	w.WriteHeader(http.StatusOK)
	return ad.EncodeStream(resp, h.newFlushWriter(w), provider.PacePolicy{Instant: true})
}

// openUpstream builds and issues the upstream request, returning the live
// response so the caller can stream its body. The caller owns Body.Close. When an
// upstream-concurrency cap is set, the slot is held for the whole stream lifetime:
// it is released when the caller closes the response body.
func (h *Handler) openUpstream(ctx context.Context, ad provider.Adapter, ur upstreamReq) (*http.Response, error) {
	upReq, err := h.buildUpstream(ctx, ad, ur)
	if err != nil {
		return nil, err
	}
	release, aerr := h.acquireUpstream(ctx)
	if aerr != nil {
		return nil, aerr
	}
	resp, err := h.client.Do(upReq)
	if err != nil {
		release()
		return nil, err
	}
	resp.Body = &releaseOnClose{ReadCloser: resp.Body, release: release}
	return resp, nil
}
