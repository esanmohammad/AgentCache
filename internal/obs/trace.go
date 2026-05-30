package obs

// Tracing seam (M19, R7). The Tracer/Span interfaces and the zero-dependency
// no-op implementation live here, in a NON-tagged file, so BOTH builds see the
// same types (the handler holds an obs.Tracer field regardless of build). The
// constructor is split across two tagged twins:
//
//   - trace_noop.go (//go:build !otel) — NewTracer returns the no-op tracer.
//   - trace_otel.go (//go:build otel)  — NewTracer builds a real OpenTelemetry
//     SDK tracer; this is the ONLY file that imports go.opentelemetry.io/*.
//
// The default build therefore imports no otel packages at all (verified by the
// deps-purity check), keeping the single static binary pure-Go. A build with
// -tags otel links the SDK; even then, tracing stays OFF until the config
// enables it (NewTracer returns the no-op when TracerConfig.Enabled is false).

import "context"

// TracerConfig configures the tracer. It is defined in the shared file so the
// composition root can build it in either build. In the default (no-op) build
// every field is ignored.
type TracerConfig struct {
	Enabled     bool    // master switch; false => no-op tracer even under -tags otel
	Endpoint    string  // OTLP collector endpoint (otel build); empty => spans go to the logger
	ServiceName string  // resource service.name (default "agentcache")
	SampleRatio float64 // (0,1) head sampling ratio; <=0 or >=1 => always sample when enabled
}

// Tracer starts spans around units of proxy work. Implementations must be safe
// for concurrent use and nil-free (callers never nil-check a Tracer; the no-op
// stands in when tracing is off).
type Tracer interface {
	// StartSpan begins a span named name as a child of any span already in ctx.
	// It returns a context carrying the new span and the Span handle to End.
	StartSpan(ctx context.Context, name string) (context.Context, Span)
	// Shutdown flushes any buffered spans and releases exporter resources. The
	// no-op returns nil immediately.
	Shutdown(ctx context.Context) error
}

// Span is one unit of traced work.
type Span interface {
	End()                      // finalize the span (records its duration)
	SetAttr(key, value string) // attach a string attribute
	RecordError(err error)     // note an error on the span (nil is ignored)
}

// nopTracer / nopSpan are the zero-dependency default. StartSpan returns ctx
// unchanged so there is no allocation or context churn on the hot path.
type nopTracer struct{}
type nopSpan struct{}

// NopTracer returns the no-op tracer. The handler uses it as its default field
// value so the Tracer is never nil before SetObservability runs.
func NopTracer() Tracer { return nopTracer{} }

func (nopTracer) StartSpan(ctx context.Context, _ string) (context.Context, Span) {
	return ctx, nopSpan{}
}
func (nopTracer) Shutdown(context.Context) error { return nil }

func (nopSpan) End()                {}
func (nopSpan) SetAttr(_, _ string) {}
func (nopSpan) RecordError(_ error) {}
