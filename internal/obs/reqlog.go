package obs

// Request correlation (M19). A per-request id flows from the chi RequestID
// middleware into (1) a context-scoped child logger, (2) the
// X-AgentCache-Request-Id response header, and — when the operator opts in —
// (3) the upstream request (handled in the proxy, never carrying tenant or
// credential). This adds NO dependency beyond chi (already linked) and slog, so
// it ships in the default build.

import (
	"context"
	"log/slog"
	"net/http"

	"github.com/go-chi/chi/v5/middleware"
)

// RequestIDHeader is the response header AgentCache sets to echo the correlation
// id back to the caller. It is distinct from chi's inbound X-Request-Id so a
// client can tell its own id from the one the proxy used.
const RequestIDHeader = "X-AgentCache-Request-Id"

type ctxKey int

const loggerKey ctxKey = iota

// WithLogger returns a context carrying l, retrievable via LoggerFrom.
func WithLogger(ctx context.Context, l *slog.Logger) context.Context {
	if l == nil {
		return ctx
	}
	return context.WithValue(ctx, loggerKey, l)
}

// LoggerFrom returns the request-scoped logger stored in ctx, or slog.Default()
// when none is present (e.g. an async drift sample running on a background
// context). It never returns nil.
func LoggerFrom(ctx context.Context) *slog.Logger {
	if l, ok := ctx.Value(loggerKey).(*slog.Logger); ok && l != nil {
		return l
	}
	return slog.Default()
}

// ReqIDFrom returns the correlation id chi's RequestID middleware stored in ctx,
// or "" if none. Wrapping middleware.GetReqID here keeps the proxy package from
// importing chi's middleware package directly.
func ReqIDFrom(ctx context.Context) string { return middleware.GetReqID(ctx) }

// RequestLogger is chi middleware that, for each request, reads the correlation
// id (set by middleware.RequestID, which must run BEFORE this), echoes it in the
// X-AgentCache-Request-Id response header, and installs a base.With("request_id",
// id) child logger into the request context for downstream handlers. The header
// is set before next runs, so it is present even if the handler writes
// immediately. base nil falls back to slog.Default().
func RequestLogger(base *slog.Logger) func(http.Handler) http.Handler {
	if base == nil {
		base = slog.Default()
	}
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			id := middleware.GetReqID(r.Context())
			l := base
			if id != "" {
				w.Header().Set(RequestIDHeader, id)
				l = base.With("request_id", id)
			}
			next.ServeHTTP(w, r.WithContext(WithLogger(r.Context(), l)))
		})
	}
}
