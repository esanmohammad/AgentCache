package obs

import (
	"context"
	"errors"
	"testing"
)

// TestNopTracerSafe: the default (no-op) tracer never panics, returns the same
// context (no churn on the hot path), and Shutdown is nil. This holds in the
// default build (NewTracer returns the no-op) and under -tags otel with tracing
// disabled.
func TestNopTracerSafe(t *testing.T) {
	tr, err := NewTracer(TracerConfig{}) // Enabled=false
	if err != nil {
		t.Fatalf("NewTracer: %v", err)
	}
	if tr == nil {
		t.Fatal("NewTracer returned nil tracer")
	}
	ctx := context.Background()
	got, span := tr.StartSpan(ctx, "classify")
	if got != ctx {
		t.Error("no-op StartSpan should return the same context (no allocation/churn)")
	}
	// None of these may panic.
	span.SetAttr("path", "tool")
	span.RecordError(errors.New("boom"))
	span.RecordError(nil)
	span.End()
	if err := tr.Shutdown(ctx); err != nil {
		t.Errorf("no-op Shutdown should be nil, got %v", err)
	}
}

// TestNopTracerDirect exercises NopTracer() directly (the handler's default field
// value) so it is covered regardless of build tags.
func TestNopTracerDirect(t *testing.T) {
	tr := NopTracer()
	ctx := context.Background()
	_, span := tr.StartSpan(ctx, "x")
	span.End()
	if err := tr.Shutdown(ctx); err != nil {
		t.Errorf("Shutdown = %v, want nil", err)
	}
}
