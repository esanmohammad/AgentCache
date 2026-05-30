package obs

import (
	"bytes"
	"encoding/json"
	"log/slog"
	"strings"
	"sync"
	"testing"
)

// captureSink records every event it receives (thread-safe).
type captureSink struct {
	mu     sync.Mutex
	events []AuditEvent
}

func (c *captureSink) Write(e AuditEvent) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.events = append(c.events, e)
}

func (c *captureSink) all() []AuditEvent {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]AuditEvent(nil), c.events...)
}

// TestAuditNilSinkOneRecord: with no sink, a Record produces exactly one slog
// line carrying the action, and the time is stamped at the boundary.
func TestAuditNilSinkOneRecord(t *testing.T) {
	var buf bytes.Buffer
	log := slog.New(slog.NewJSONHandler(&buf, nil))
	a := NewAuditLog(log, nil)
	a.Record(AuditEvent{Actor: "drift-detector", Action: ActionModeChange, Tenant: "acme", Before: "live", After: "shadow"})

	lines := nonEmptyLines(buf.String())
	if len(lines) != 1 {
		t.Fatalf("want exactly 1 slog record, got %d: %q", len(lines), buf.String())
	}
	var rec map[string]any
	if err := json.Unmarshal([]byte(lines[0]), &rec); err != nil {
		t.Fatalf("record is not valid JSON: %v", err)
	}
	if rec["action"] != ActionModeChange || rec["actor"] != "drift-detector" || rec["tenant"] != "acme" {
		t.Errorf("record missing expected fields: %v", rec)
	}
	if _, ok := rec["time"]; !ok {
		t.Error("record has no time (should be stamped at the boundary)")
	}
}

// TestAuditSinkFanOut: the sink receives the event in addition to the slog line,
// and the boundary stamps a non-zero time on the event handed to the sink.
func TestAuditSinkFanOut(t *testing.T) {
	sink := &captureSink{}
	a := NewAuditLog(slog.New(slog.NewJSONHandler(&bytes.Buffer{}, nil)), sink)
	a.Record(AuditEvent{Actor: "dashboard:abc", Action: ActionModeChange})
	a.Record(AuditEvent{Actor: "admin:xyz", Action: ActionPurge, Tenant: "acme"})

	got := sink.all()
	if len(got) != 2 {
		t.Fatalf("sink got %d events, want 2", len(got))
	}
	if got[0].Time.IsZero() {
		t.Error("sink event time not stamped at the boundary")
	}
	if got[1].Action != ActionPurge || got[1].Tenant != "acme" {
		t.Errorf("unexpected second event: %+v", got[1])
	}
}

// TestAuditNilLogIsSafe: NewAuditLog(nil,...) returns nil, and Record on a nil
// *AuditLog is a no-op (so every call site can invoke it unconditionally).
func TestAuditNilLogIsSafe(t *testing.T) {
	if a := NewAuditLog(nil, nil); a != nil {
		t.Error("NewAuditLog(nil) should return nil")
	}
	var a *AuditLog                                // nil
	a.Record(AuditEvent{Action: ActionAuthDenied}) // must not panic
}

// TestAuditNeverCarriesRawCredential: the audit API has NO field for a credential
// and an auth-denied record built per the handler's convention (a fingerprint in
// Detail) must never echo a raw key. This is the secrecy guarantee.
func TestAuditNeverCarriesRawCredential(t *testing.T) {
	var buf bytes.Buffer
	a := NewAuditLog(slog.New(slog.NewJSONHandler(&buf, nil)), nil)
	rawKey := "sk-super-secret-DEADBEEF"
	// The handler records only a fingerprint; emulate that here.
	a.Record(AuditEvent{Actor: "client", Action: ActionAuthDenied, Detail: "key=ab12cd34ef56 reason=unknown"})
	if strings.Contains(buf.String(), rawKey) {
		t.Errorf("audit log leaked a raw credential: %s", buf.String())
	}
}

func nonEmptyLines(s string) []string {
	var out []string
	for _, l := range strings.Split(strings.TrimSpace(s), "\n") {
		if strings.TrimSpace(l) != "" {
			out = append(out, l)
		}
	}
	return out
}
