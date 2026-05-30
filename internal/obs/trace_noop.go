//go:build !otel

package obs

// NewTracer (default build) returns the zero-dependency no-op tracer regardless
// of cfg. The real OpenTelemetry-backed constructor lives in trace_otel.go
// behind //go:build otel; this twin keeps the default binary free of any otel
// import. See trace.go for the shared seam and R7.
func NewTracer(TracerConfig) (Tracer, error) { return nopTracer{}, nil }
