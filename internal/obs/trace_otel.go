//go:build otel

package obs

// OpenTelemetry-backed tracer (M19, R7). This is the ONLY file in the tree that
// imports go.opentelemetry.io/*, and it compiles ONLY under -tags otel, so the
// default build (and its dependency graph) stays free of otel. Validate the
// pinned SDK API on the first tagged build — like the onnx backend, this twin is
// not compiled by the default dev/CI gate.
//
// The exporter is a small slog-backed SpanExporter (below) rather than a linked
// OTLP/gRPC exporter: it keeps the tagged build's dependency surface to the otel
// core + sdk + trace modules (no gRPC/protobuf pull-in) while still exercising the
// real SDK TracerProvider, sampler, resource, batching, and shutdown-flush. When
// an OTLP Endpoint is configured we log that wiring an OTLP exporter is a build
// follow-on; spans still emit to the logger so tracing is never silently dark.

import (
	"context"
	"log/slog"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/sdk/resource"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	oteltrace "go.opentelemetry.io/otel/trace"
)

// NewTracer (otel build) returns a real OpenTelemetry tracer when cfg.Enabled,
// else the no-op (so -tags otel without config is identical to the default).
func NewTracer(cfg TracerConfig) (Tracer, error) {
	if !cfg.Enabled {
		return nopTracer{}, nil
	}
	name := cfg.ServiceName
	if name == "" {
		name = "agentcache"
	}
	log := slog.Default()
	if cfg.Endpoint != "" {
		log.Warn("otel: an OTLP endpoint is configured but no OTLP exporter is linked in this build; spans emit to the logger",
			"endpoint", cfg.Endpoint)
	}
	res := resource.NewSchemaless(attribute.String("service.name", name))
	tp := sdktrace.NewTracerProvider(
		sdktrace.WithSampler(sampler(cfg.SampleRatio)),
		sdktrace.WithResource(res),
		sdktrace.WithBatcher(slogExporter{log: log}),
	)
	return &otelTracer{tp: tp, tr: tp.Tracer(name)}, nil
}

// sampler maps the config ratio to a head sampler. A ratio in (0,1) is a
// TraceID-ratio sampler wrapped in ParentBased (honor an upstream sampling
// decision); <=0 or >=1 means always sample (the natural "enabled => trace all"
// default for a config that turned tracing on without setting a ratio).
func sampler(ratio float64) sdktrace.Sampler {
	if ratio <= 0 || ratio >= 1 {
		return sdktrace.AlwaysSample()
	}
	return sdktrace.ParentBased(sdktrace.TraceIDRatioBased(ratio))
}

type otelTracer struct {
	tp *sdktrace.TracerProvider
	tr oteltrace.Tracer
}

func (t *otelTracer) StartSpan(ctx context.Context, name string) (context.Context, Span) {
	ctx, s := t.tr.Start(ctx, name)
	return ctx, otelSpan{s: s}
}

// Shutdown flushes batched spans and releases the provider (the shutdown-flush
// the M19 DoD calls for).
func (t *otelTracer) Shutdown(ctx context.Context) error { return t.tp.Shutdown(ctx) }

type otelSpan struct{ s oteltrace.Span }

func (o otelSpan) End() { o.s.End() }
func (o otelSpan) SetAttr(key, value string) {
	o.s.SetAttributes(attribute.String(key, value))
}
func (o otelSpan) RecordError(err error) {
	if err != nil {
		o.s.RecordError(err)
	}
}

// slogExporter is a minimal SpanExporter that writes finished spans to a slog
// logger. It carries NO request/response payloads and NO credentials — only span
// metadata (name, ids, timing) — so it cannot leak tenant data.
type slogExporter struct{ log *slog.Logger }

func (e slogExporter) ExportSpans(_ context.Context, spans []sdktrace.ReadOnlySpan) error {
	for _, s := range spans {
		sc := s.SpanContext()
		e.log.Info("trace span",
			"name", s.Name(),
			"trace_id", sc.TraceID().String(),
			"span_id", sc.SpanID().String(),
			"duration_ms", s.EndTime().Sub(s.StartTime()).Milliseconds(),
			"status", s.Status().Code.String(),
		)
	}
	return nil
}

func (slogExporter) Shutdown(context.Context) error { return nil }

// compile-time check that the exporter satisfies the SDK seam.
var _ sdktrace.SpanExporter = slogExporter{}
