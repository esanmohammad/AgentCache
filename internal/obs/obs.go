// Package obs provides observability primitives for the AgentCache proxy: a
// structured JSON logger and a self-contained Prometheus metric set. All
// collectors are registered on a private registry so that constructing multiple
// Metrics values (for example, across tests) never collides with the global
// default registry. See PLAN.md §11.
package obs

import (
	"log/slog"
	"net/http"
	"os"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
)

// NewLogger returns a slog.Logger that emits structured JSON records to stderr.
// stderr is used so that log output stays separate from any stdout payloads the
// proxy might emit.
func NewLogger() *slog.Logger {
	return slog.New(slog.NewJSONHandler(os.Stderr, nil))
}

// Metrics is the AgentCache Prometheus metric set. Each Metrics owns a private
// *prometheus.Registry; collectors are registered there rather than on the
// global default registry, which keeps independent instances isolated.
type Metrics struct {
	// Requests counts proxied requests, labelled by cache path, provider, and
	// the routing decision (for example hit, miss, or forward).
	Requests *prometheus.CounterVec
	// HitRatio is the current cache hit ratio in [0, 1].
	HitRatio prometheus.Gauge
	// FPRate is the current semantic-cache false-positive rate in [0, 1].
	FPRate prometheus.Gauge
	// TokensSaved is the cumulative number of tokens served from cache.
	TokensSaved prometheus.Counter
	// USDSaved is the cumulative estimated cost saved, in US dollars.
	USDSaved prometheus.Counter
	// Latency observes end-to-end proxy handling latency in seconds.
	Latency prometheus.Histogram
	// UpstreamErrors counts failed calls to provider upstreams.
	UpstreamErrors prometheus.Counter
	// ShadowDivergence counts shadow-mode lookups whose cached answer diverged
	// from the live upstream response.
	ShadowDivergence prometheus.Counter
	// InFlight is the number of provider requests currently being handled.
	InFlight prometheus.Gauge
	// RejectedInFlight counts requests shed by the in-flight concurrency limiter.
	RejectedInFlight prometheus.Counter
	// PriceReloads counts model-price reloads by result (ok|error); a signal that
	// the cost-refresh ticker is alive and whether reloads succeed.
	PriceReloads *prometheus.CounterVec
	// Uncacheable counts responses forwarded-but-not-stored by the validity gate,
	// labelled by reason (empty_content|truncated|safety|soft_error).
	Uncacheable *prometheus.CounterVec
	// PrefixConfirmed counts requests where the prefix detector confirmed a stable
	// common prefix (Pattern 1), labelled by provider.
	PrefixConfirmed *prometheus.CounterVec
	// PrefixInjected counts requests where a native prefix-cache marker was actually
	// spliced into the outbound body, labelled by provider. PrefixInjected stays far
	// below PrefixConfirmed for OpenAI/Gemini by design — their prefix caching is
	// automatic, so the adapter injects nothing and only Anthropic is rewritten.
	PrefixInjected *prometheus.CounterVec
	// QuotaDenied counts requests rejected by the per-tenant quota limiter (M20),
	// labelled by auth mode (passthrough|proxy_keys).
	QuotaDenied *prometheus.CounterVec
	// SampleSpendUSD is the cumulative estimated USD spent on permanent live shadow
	// sampling (billable upstream re-calls) — the meter the sampling cost ceiling
	// caps (M20).
	SampleSpendUSD prometheus.Counter
	// SampleDenied counts live shadow samples the sampling governor declined for
	// exceeding the per-route rate or the global USD/min budget (M20).
	SampleDenied prometheus.Counter

	reg *prometheus.Registry
}

// NewMetrics constructs a Metrics with a fresh private registry and registers
// every collector on it. Calling NewMetrics more than once is safe: each call
// uses an independent registry, so duplicate-registration panics from the
// global default registry cannot occur.
func NewMetrics() *Metrics {
	reg := prometheus.NewRegistry()

	m := &Metrics{
		Requests: prometheus.NewCounterVec(
			prometheus.CounterOpts{
				Name: "cache_requests_total",
				Help: "Total proxied requests, labelled by path, provider, and decision.",
			},
			[]string{"path", "provider", "decision"},
		),
		HitRatio: prometheus.NewGauge(prometheus.GaugeOpts{
			Name: "cache_hit_ratio",
			Help: "Current cache hit ratio in [0, 1].",
		}),
		FPRate: prometheus.NewGauge(prometheus.GaugeOpts{
			Name: "fp_rate",
			Help: "Current semantic-cache false-positive rate in [0, 1].",
		}),
		TokensSaved: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "tokens_saved_total",
			Help: "Cumulative number of tokens served from cache.",
		}),
		USDSaved: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "usd_saved_total",
			Help: "Cumulative estimated cost saved, in US dollars.",
		}),
		Latency: prometheus.NewHistogram(prometheus.HistogramOpts{
			Name:    "proxy_latency_seconds",
			Help:    "End-to-end proxy handling latency in seconds.",
			Buckets: prometheus.DefBuckets,
		}),
		UpstreamErrors: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "upstream_errors_total",
			Help: "Total failed calls to provider upstreams.",
		}),
		ShadowDivergence: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "shadow_divergence_total",
			Help: "Total shadow-mode lookups whose cached answer diverged from upstream.",
		}),
		InFlight: prometheus.NewGauge(prometheus.GaugeOpts{
			Name: "in_flight_requests",
			Help: "Provider requests currently being handled.",
		}),
		RejectedInFlight: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "rejected_in_flight_total",
			Help: "Requests shed by the in-flight concurrency limiter.",
		}),
		PriceReloads: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "price_reloads_total",
			Help: "Model price reloads, labelled by result (ok|error).",
		}, []string{"result"}),
		Uncacheable: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "uncacheable_total",
			Help: "Responses forwarded but not cached by the validity gate, by reason.",
		}, []string{"reason"}),
		PrefixConfirmed: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "prefix_confirmed_total",
			Help: "Requests where a stable common prefix was confirmed (Pattern 1), by provider.",
		}, []string{"provider"}),
		PrefixInjected: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "prefix_injected_total",
			Help: "Requests where a native prefix-cache marker was spliced into the outbound body, by provider.",
		}, []string{"provider"}),
		QuotaDenied: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "quota_denied_total",
			Help: "Requests rejected by the per-tenant quota limiter, by auth mode.",
		}, []string{"mode"}),
		SampleSpendUSD: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "sample_spend_usd_total",
			Help: "Cumulative estimated USD spent on permanent live shadow sampling.",
		}),
		SampleDenied: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "sample_denied_total",
			Help: "Live shadow samples declined by the sampling governor (route rate or USD/min ceiling).",
		}),
		reg: reg,
	}

	reg.MustRegister(
		m.Requests,
		m.HitRatio,
		m.FPRate,
		m.TokensSaved,
		m.USDSaved,
		m.Latency,
		m.UpstreamErrors,
		m.ShadowDivergence,
		m.InFlight,
		m.RejectedInFlight,
		m.PriceReloads,
		m.Uncacheable,
		m.PrefixConfirmed,
		m.PrefixInjected,
		m.QuotaDenied,
		m.SampleSpendUSD,
		m.SampleDenied,
	)

	return m
}

// Handler returns an http.Handler that exposes this Metrics' private registry in
// the Prometheus text exposition format, suitable for mounting at /metrics.
func (m *Metrics) Handler() http.Handler {
	return promhttp.HandlerFor(m.reg, promhttp.HandlerOpts{})
}
