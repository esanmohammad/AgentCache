package obs

// Structured audit log (M19). It records WHO did WHAT, WHEN, to which route/key
// — for the security- and safety-relevant control actions: cache-mode changes
// (drift auto-demote + dashboard), proxy-key mint/revoke, auth denials, and
// tenant purges. Records go to slog and, optionally, a pluggable AuditSink.
//
// Cardinal rule: an audit record NEVER carries a credential or request/response
// payload. The Tenant is the opaque tenant id (safe to log); a key-related event
// carries only a non-reversible fingerprint/prefix, never the raw key. This is
// asserted by a secrecy test.
//
// All of this is pure slog + an interface, so it adds NO dependency and ships in
// the default build. It is wired only when obs.audit.enabled (default off): a nil
// *AuditLog makes Record a no-op, so call sites need no guard.

import (
	"log/slog"
	"time"
)

// Audit action constants. Stable strings so a sink can switch on them.
const (
	ActionModeChange = "mode_change"
	ActionKeyMint    = "key_mint"
	ActionKeyRevoke  = "key_revoke"
	ActionAuthDenied = "auth_denied"
	ActionPurge      = "purge"
)

// AuditEvent is one control-plane action. Before/After capture the value
// transition for a mode change ("live" -> "shadow"); Detail is a free-form
// annotation (e.g. "match_rate=0.91 samples=120"). Time is stamped at Record if
// left zero, so callers never reach for the clock.
type AuditEvent struct {
	Time     time.Time
	ReqID    string
	Actor    string // e.g. "drift-detector", "dashboard:<reqID>", "boot-seed"
	Action   string // one of the Action* constants
	Path     string // cache lane (mode change) — optional
	Provider string // optional
	Tenant   string // opaque tenant id — never a credential
	Before   string // prior value (mode change) — optional
	After    string // new value — optional
	Detail   string // free-form context — never a credential or payload
}

// AuditSink is an optional fan-out target for audit events (a file, a Kafka
// topic, an external SIEM). Implementations must be safe for concurrent use and
// must not block the request path; a slow sink should buffer internally.
type AuditSink interface{ Write(AuditEvent) }

// NopAuditSink discards events. Used when only the slog channel is wanted.
type NopAuditSink struct{}

func (NopAuditSink) Write(AuditEvent) {}

// AuditLog records events to a slog logger and an optional sink.
type AuditLog struct {
	log  *slog.Logger
	sink AuditSink
}

// NewAuditLog builds an audit log over log (required) and sink (optional, may be
// nil). Returns nil only if log is nil, in which case Record is still safe (a nil
// *AuditLog no-ops).
func NewAuditLog(log *slog.Logger, sink AuditSink) *AuditLog {
	if log == nil {
		return nil
	}
	return &AuditLog{log: log, sink: sink}
}

// Record emits the event to slog (under a stable "audit" message with the action
// as a field) and to the sink if one is set. A nil *AuditLog is a no-op so every
// call site can invoke it unconditionally. Time is stamped here (the boundary) if
// the caller left it zero.
func (a *AuditLog) Record(e AuditEvent) {
	if a == nil {
		return
	}
	if e.Time.IsZero() {
		e.Time = time.Now()
	}
	a.log.Info("audit",
		"action", e.Action,
		"actor", e.Actor,
		"request_id", e.ReqID,
		"path", e.Path,
		"provider", e.Provider,
		"tenant", e.Tenant,
		"before", e.Before,
		"after", e.After,
		"detail", e.Detail,
	)
	if a.sink != nil {
		a.sink.Write(e)
	}
}
