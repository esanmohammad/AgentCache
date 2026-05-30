//go:build otel

package obs

import (
	"bytes"
	"context"
	"log/slog"
	"strings"
	"testing"
)

// TestOtelTracerEmitsSpan validates the real OpenTelemetry SDK wiring under
// -tags otel: an enabled tracer starts a span, and Shutdown flushes it through
// the slog exporter (so a "trace span" line appears with the span name). This is
// the first-tagged-build validation of the pinned SDK API.
func TestOtelTracerEmitsSpan(t *testing.T) {
	var buf bytes.Buffer
	// The exporter captures slog.Default() at construction time; set it first.
	prev := slog.Default()
	slog.SetDefault(slog.New(slog.NewJSONHandler(&buf, nil)))
	t.Cleanup(func() { slog.SetDefault(prev) })

	tr, err := NewTracer(TracerConfig{Enabled: true, ServiceName: "test-svc", SampleRatio: 1})
	if err != nil {
		t.Fatalf("NewTracer(otel): %v", err)
	}
	ctx, span := tr.StartSpan(context.Background(), "upstream.fetch")
	span.SetAttr("provider", "anthropic")
	_ = ctx
	span.End()
	if err := tr.Shutdown(context.Background()); err != nil {
		t.Fatalf("Shutdown: %v", err)
	}
	if !strings.Contains(buf.String(), "upstream.fetch") {
		t.Errorf("expected a flushed span named upstream.fetch, got: %s", buf.String())
	}
	if !strings.Contains(buf.String(), "trace span") {
		t.Errorf("expected the slog exporter to emit a trace-span record, got: %s", buf.String())
	}
}

// TestOtelDisabledIsNoop: even under -tags otel, Enabled=false yields the no-op
// (no spans, same context), so the build tag alone never turns tracing on.
func TestOtelDisabledIsNoop(t *testing.T) {
	tr, err := NewTracer(TracerConfig{Enabled: false})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	got, span := tr.StartSpan(ctx, "x")
	if got != ctx {
		t.Error("disabled otel tracer should return the same context (no-op)")
	}
	span.End()
	if err := tr.Shutdown(ctx); err != nil {
		t.Errorf("Shutdown = %v, want nil", err)
	}
}
