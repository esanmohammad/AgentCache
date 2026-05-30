package obs

import (
	"bytes"
	"context"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/go-chi/chi/v5/middleware"
)

// TestRequestLoggerSetsHeaderAndLogger: with chi's RequestID running first,
// RequestLogger echoes the id in X-AgentCache-Request-Id and installs a
// request-scoped logger that tags every line with the id.
func TestRequestLoggerSetsHeaderAndLogger(t *testing.T) {
	var buf bytes.Buffer
	base := slog.New(slog.NewJSONHandler(&buf, nil))

	var sawID string
	final := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		LoggerFrom(r.Context()).Info("handling")
		sawID = ReqIDFrom(r.Context())
		w.WriteHeader(http.StatusOK)
	})
	h := middleware.RequestID(RequestLogger(base)(final))

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/x", nil)
	h.ServeHTTP(rec, req)

	if sawID == "" {
		t.Fatal("no request id in context")
	}
	if got := rec.Header().Get(RequestIDHeader); got != sawID {
		t.Errorf("response %s = %q, want %q", RequestIDHeader, got, sawID)
	}
	if !strings.Contains(buf.String(), sawID) {
		t.Errorf("request-scoped log line missing the id %q: %s", sawID, buf.String())
	}
}

// TestRequestIDHonorsInbound: an inbound X-Request-Id is propagated (chi honors
// it) and echoed back, so a caller can correlate with an id it chose.
func TestRequestIDHonorsInbound(t *testing.T) {
	const want = "client-chosen-123"
	var echoed string
	final := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		echoed = w.Header().Get(RequestIDHeader)
		w.WriteHeader(http.StatusOK)
	})
	h := middleware.RequestID(RequestLogger(slog.New(slog.NewJSONHandler(&bytes.Buffer{}, nil)))(final))

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/", nil)
	req.Header.Set(middleware.RequestIDHeader, want) // X-Request-Id
	h.ServeHTTP(rec, req)

	if echoed != want {
		t.Errorf("inbound X-Request-Id not honored: response id = %q, want %q", echoed, want)
	}
}

// TestLoggerFromDefaults: LoggerFrom on a bare context returns a usable (non-nil)
// logger so async paths (drift sample) never nil-panic.
func TestLoggerFromDefaults(t *testing.T) {
	if l := LoggerFrom(context.Background()); l == nil {
		t.Fatal("LoggerFrom must never return nil")
	}
	// WithLogger(nil) leaves the context unchanged.
	ctx := WithLogger(context.Background(), nil)
	if l := LoggerFrom(ctx); l == nil {
		t.Fatal("WithLogger(nil) then LoggerFrom must still return a default")
	}
}
