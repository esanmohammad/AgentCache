package gemcache

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

// fakeUpstream records the credentials + bodies it receives on the cachedContents
// create endpoint and replies with a resource name. status controls the reply code.
type fakeUpstream struct {
	mu      sync.Mutex
	creds   []string
	bodies  []string
	calls   int
	status  int
	nameSeq int
}

func (f *fakeUpstream) handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		f.mu.Lock()
		f.calls++
		f.creds = append(f.creds, r.Header.Get("x-goog-api-key"))
		f.bodies = append(f.bodies, string(body))
		st := f.status
		f.nameSeq++
		seq := f.nameSeq
		f.mu.Unlock()
		if st == 0 {
			st = http.StatusOK
		}
		w.WriteHeader(st)
		if st == http.StatusOK {
			_ = json.NewEncoder(w).Encode(map[string]string{"name": "cachedContents/res", "expireTime": "2099-01-01T00:00:00Z"})
			_ = seq
		}
	})
}

func (f *fakeUpstream) snapshot() (calls int, creds, bodies []string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.calls, append([]string(nil), f.creds...), append([]string(nil), f.bodies...)
}

func bufLogger() (*slog.Logger, *syncBuf) {
	b := &syncBuf{}
	return slog.New(slog.NewTextHandler(b, nil)), b
}

type syncBuf struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (s *syncBuf) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.buf.Write(p)
}
func (s *syncBuf) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.buf.String()
}

// referenceUntil polls Reference until it returns a non-empty name or times out.
func referenceUntil(t *testing.T, m *Manager, url, key string, body []byte, cred string) string {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if name := m.Reference(url, key, body, cred); name != "" {
			return name
		}
		time.Sleep(5 * time.Millisecond)
	}
	return ""
}

func TestReferenceCreatesThenServes(t *testing.T) {
	up := &fakeUpstream{}
	srv := httptest.NewServer(up.handler())
	defer srv.Close()
	log, _ := bufLogger()
	m := New(context.Background(), time.Hour, 16, log)

	body := []byte(`{"model":"models/gemini-3-flash","systemInstruction":{"parts":[{"text":"sys"}]}}`)
	name := referenceUntil(t, m, srv.URL, "acme-key", body, "tenant-A-cred")
	if name != "cachedContents/res" {
		t.Fatalf("Reference never returned a ready resource name, got %q", name)
	}
	// Subsequent references are served from memory with NO new create call.
	callsBefore, _, _ := up.snapshot()
	for i := 0; i < 5; i++ {
		if got := m.Reference(srv.URL, "acme-key", body, "tenant-A-cred"); got != name {
			t.Fatalf("cached reference = %q, want %q", got, name)
		}
	}
	callsAfter, creds, bodies := up.snapshot()
	if callsAfter != callsBefore {
		t.Errorf("served-from-memory references triggered %d extra create calls", callsAfter-callsBefore)
	}
	// The create authenticated with the caller's credential and cached only the
	// stable prefix (system present, no per-request contents).
	if len(creds) == 0 || creds[0] != "tenant-A-cred" {
		t.Errorf("create used cred %v, want tenant-A-cred", creds)
	}
	if strings.Contains(bodies[0], "\"contents\"") {
		t.Errorf("create body must not contain per-request contents: %s", bodies[0])
	}
}

// TestPerTenantIsolation: two different keys (e.g. two tenants) each create their
// OWN resource with their OWN credential — one tenant's reference is never served
// from another's create.
func TestPerTenantIsolation(t *testing.T) {
	up := &fakeUpstream{}
	srv := httptest.NewServer(up.handler())
	defer srv.Close()
	log, _ := bufLogger()
	m := New(context.Background(), time.Hour, 16, log)

	body := []byte(`{"systemInstruction":{"parts":[{"text":"sys"}]}}`)
	referenceUntil(t, m, srv.URL, "tenantA\x00key", body, "credA")
	referenceUntil(t, m, srv.URL, "tenantB\x00key", body, "credB")

	_, creds, _ := up.snapshot()
	var sawA, sawB bool
	for _, c := range creds {
		sawA = sawA || c == "credA"
		sawB = sawB || c == "credB"
	}
	if !sawA || !sawB {
		t.Errorf("each tenant must create with its OWN credential; saw creds=%v", creds)
	}
}

// TestFailOpenAndNoCredInLogs: a create rejection leaves the resource absent
// (Reference keeps returning "") and the credential is NEVER written to logs.
func TestFailOpenAndNoCredInLogs(t *testing.T) {
	up := &fakeUpstream{status: http.StatusInternalServerError}
	srv := httptest.NewServer(up.handler())
	defer srv.Close()
	log, buf := bufLogger()
	m := New(context.Background(), time.Hour, 16, log)

	const secret = "super-secret-tenant-credential"
	body := []byte(`{"tools":[{"functionDeclarations":[{"name":"f"}]}]}`)
	// Drive several attempts; all fail-open to "".
	deadline := time.Now().Add(500 * time.Millisecond)
	for time.Now().Before(deadline) {
		if m.Reference(srv.URL, "k", body, secret) != "" {
			t.Fatal("Reference must stay empty when create is rejected (fail-open)")
		}
		time.Sleep(5 * time.Millisecond)
	}
	if _, failed, _, _ := m.Stats(); failed == 0 {
		t.Error("expected at least one recorded create failure")
	}
	if strings.Contains(buf.String(), secret) {
		t.Fatal("SECURITY: the credential leaked into the logs")
	}
}

// TestInvalidateForcesRecreate: after a resource is invalidated (the handler's
// reference-side fail-open on an upstream rejection), the next Reference no longer
// serves the dead name and recreates it — self-healing a server-side resource drop.
func TestInvalidateForcesRecreate(t *testing.T) {
	up := &fakeUpstream{}
	srv := httptest.NewServer(up.handler())
	defer srv.Close()
	log, _ := bufLogger()
	m := New(context.Background(), time.Hour, 16, log)

	body := []byte(`{"systemInstruction":{"parts":[{"text":"sys"}]}}`)
	name := referenceUntil(t, m, srv.URL, "k", body, "cred")
	if name == "" {
		t.Fatal("setup: resource never became ready")
	}
	callsBefore, _, _ := up.snapshot()

	// Simulate the handler invalidating after an upstream rejection of the reference.
	m.Invalidate("k")
	if _, _, _, inv := m.Stats(); inv == 0 {
		t.Error("Invalidate did not record")
	}
	// The very next Reference must NOT serve the dropped name (it schedules a recreate).
	if got := m.Reference(srv.URL, "k", body, "cred"); got != "" {
		t.Errorf("Reference after Invalidate served %q; want \"\" (must recreate)", got)
	}
	// And it recreates (a fresh create call lands, name becomes available again).
	if again := referenceUntil(t, m, srv.URL, "k", body, "cred"); again == "" {
		t.Fatal("resource did not recreate after invalidation")
	}
	if callsAfter, _, _ := up.snapshot(); callsAfter <= callsBefore {
		t.Errorf("expected a recreate call after invalidation (before=%d after=%d)", callsBefore, callsAfter)
	}
}

// TestEvictionBound: the entry map never exceeds max.
func TestEvictionBound(t *testing.T) {
	up := &fakeUpstream{}
	srv := httptest.NewServer(up.handler())
	defer srv.Close()
	log, _ := bufLogger()
	const max = 4
	m := New(context.Background(), time.Hour, max, log)

	body := []byte(`{"systemInstruction":{"parts":[{"text":"sys"}]}}`)
	for i := 0; i < max+6; i++ {
		referenceUntil(t, m, srv.URL, "key-"+string(rune('A'+i)), body, "cred")
	}
	m.mu.Lock()
	n := len(m.entries)
	m.mu.Unlock()
	if n > max {
		t.Errorf("entry map grew past cap: %d > %d", n, max)
	}
}
