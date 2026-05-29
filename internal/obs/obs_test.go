package obs

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// TestNewLoggerNotNil verifies NewLogger returns a usable logger.
func TestNewLoggerNotNil(t *testing.T) {
	if NewLogger() == nil {
		t.Fatal("NewLogger returned nil")
	}
}

// TestNewMetricsTwiceNoPanic verifies that two Metrics instances use separate
// private registries and that constructing them does not panic on duplicate
// collector registration.
func TestNewMetricsTwiceNoPanic(t *testing.T) {
	m1 := NewMetrics()
	m2 := NewMetrics()

	if m1 == nil || m2 == nil {
		t.Fatal("NewMetrics returned nil")
	}
	if m1.reg == m2.reg {
		t.Fatal("expected separate registries for independent Metrics instances")
	}
}

// TestHandlerExposesRequests increments a labelled Requests counter, scrapes the
// Handler, and asserts a 200 with the metric name present in the body.
func TestHandlerExposesRequests(t *testing.T) {
	m := NewMetrics()
	m.Requests.WithLabelValues("coalesce", "anthropic", "hit").Inc()

	srv := httptest.NewServer(m.Handler())
	defer srv.Close()

	resp, err := http.Get(srv.URL)
	if err != nil {
		t.Fatalf("GET handler: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status: got %d, want %d", resp.StatusCode, http.StatusOK)
	}

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	got := string(body)
	if !strings.Contains(got, "cache_requests_total") {
		t.Fatalf("body missing cache_requests_total:\n%s", got)
	}
}

// TestHandlerIsolatedPerMetrics verifies that each Metrics' Handler reports only
// its own registry: a counter incremented on one instance must not appear with a
// nonzero value via another instance's handler.
func TestHandlerIsolatedPerMetrics(t *testing.T) {
	m1 := NewMetrics()
	m2 := NewMetrics()

	m1.UpstreamErrors.Add(3)

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	m2.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status: got %d, want %d", rec.Code, http.StatusOK)
	}
	// m2 never touched UpstreamErrors, so its scrape must not show the value 3.
	if strings.Contains(rec.Body.String(), "upstream_errors_total 3") {
		t.Fatalf("m2 handler leaked m1 state:\n%s", rec.Body.String())
	}
}
