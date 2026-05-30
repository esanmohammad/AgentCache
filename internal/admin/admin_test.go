package admin

import (
	"context"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"agentcache/internal/dashboard"
)

type fakePurger struct {
	tenant string
	route  [3]string
	key    string
}

func (f *fakePurger) PurgeTenant(_ context.Context, t string) (int, error) {
	f.tenant = t
	return 5, nil
}
func (f *fakePurger) PurgeRoute(_ context.Context, t, p, m string) (int, error) {
	f.route = [3]string{t, p, m}
	return 3, nil
}
func (f *fakePurger) PurgeKey(_ context.Context, k string) error { f.key = k; return nil }

type fakeKM struct{ minted, revoked string }

func (f *fakeKM) Mint(_ context.Context, key, tenant, up string, q int) error {
	f.minted = key
	return nil
}
func (f *fakeKM) Revoke(_ context.Context, key string) error { f.revoked = key; return nil }

func testLog() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

func req(method, path, token, body string) *http.Request {
	r := httptest.NewRequest(method, path, strings.NewReader(body))
	if token != "" {
		r.Header.Set("X-Dashboard-Token", token)
	}
	return r
}

func TestAdminFailsClosedWithoutToken(t *testing.T) {
	p := &fakePurger{}
	h := New(p, nil, dashboard.TokenAuthorizer("s3cret"), testLog()).Handler()

	// No token → 401, and the purger is never touched.
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req(http.MethodPost, "/purge", "", `{"tenant":"acme"}`))
	if w.Code != http.StatusUnauthorized {
		t.Errorf("no token: status = %d, want 401", w.Code)
	}
	if p.tenant != "" {
		t.Error("purger invoked despite failed auth")
	}
	// Wrong token → 401.
	w = httptest.NewRecorder()
	h.ServeHTTP(w, req(http.MethodPost, "/purge", "wrong", `{"tenant":"acme"}`))
	if w.Code != http.StatusUnauthorized {
		t.Errorf("wrong token: status = %d, want 401", w.Code)
	}
}

func TestAdminEmptyTokenRejectsAll(t *testing.T) {
	// An empty configured token must reject everything (fail closed), even a request
	// that presents an empty token.
	h := New(&fakePurger{}, nil, dashboard.TokenAuthorizer(""), testLog()).Handler()
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req(http.MethodPost, "/purge", "", `{"tenant":"acme"}`))
	if w.Code != http.StatusUnauthorized {
		t.Errorf("empty token must reject: status = %d, want 401", w.Code)
	}
}

func TestAdminPurgeDispatch(t *testing.T) {
	const tok = "s3cret"
	for _, tc := range []struct {
		name string
		body string
		want func(*fakePurger) bool
	}{
		{"tenant", `{"tenant":"acme"}`, func(p *fakePurger) bool { return p.tenant == "acme" }},
		{"route", `{"tenant":"acme","provider":"anthropic","model":"m"}`, func(p *fakePurger) bool {
			return p.route == [3]string{"acme", "anthropic", "m"}
		}},
		{"key", `{"key":"acme:tool:anthropic:m:h"}`, func(p *fakePurger) bool { return p.key == "acme:tool:anthropic:m:h" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := &fakePurger{}
			h := New(p, nil, dashboard.TokenAuthorizer(tok), testLog()).Handler()
			w := httptest.NewRecorder()
			h.ServeHTTP(w, req(http.MethodPost, "/purge", tok, tc.body))
			if w.Code != http.StatusOK {
				t.Fatalf("status = %d, want 200; body=%s", w.Code, w.Body.String())
			}
			if !tc.want(p) {
				t.Errorf("purger not invoked as expected: %+v", p)
			}
		})
	}
}

func TestAdminPurgeRequiresTenantOrKey(t *testing.T) {
	const tok = "s3cret"
	h := New(&fakePurger{}, nil, dashboard.TokenAuthorizer(tok), testLog()).Handler()
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req(http.MethodPost, "/purge", tok, `{}`))
	if w.Code != http.StatusBadRequest {
		t.Errorf("empty purge body: status = %d, want 400", w.Code)
	}
}

func TestAdminPurgeDisabledIs404(t *testing.T) {
	const tok = "s3cret"
	// nil purger (admin.purge=false) → 404 even with a valid token.
	h := New(nil, &fakeKM{}, dashboard.TokenAuthorizer(tok), testLog()).Handler()
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req(http.MethodPost, "/purge", tok, `{"tenant":"acme"}`))
	if w.Code != http.StatusNotFound {
		t.Errorf("purge disabled: status = %d, want 404", w.Code)
	}
}

func TestAdminKeysMintRevoke(t *testing.T) {
	const tok = "s3cret"
	km := &fakeKM{}
	h := New(&fakePurger{}, km, dashboard.TokenAuthorizer(tok), testLog()).Handler()

	w := httptest.NewRecorder()
	h.ServeHTTP(w, req(http.MethodPost, "/keys", tok, `{"key":"pxk-1","tenant":"acme","upstream_key":"sk-real"}`))
	if w.Code != http.StatusOK || km.minted != "pxk-1" {
		t.Errorf("mint: status=%d minted=%q", w.Code, km.minted)
	}
	w = httptest.NewRecorder()
	h.ServeHTTP(w, req(http.MethodDelete, "/keys", tok, `{"key":"pxk-1"}`))
	if w.Code != http.StatusOK || km.revoked != "pxk-1" {
		t.Errorf("revoke: status=%d revoked=%q", w.Code, km.revoked)
	}
	// Mint without tenant → 400.
	w = httptest.NewRecorder()
	h.ServeHTTP(w, req(http.MethodPost, "/keys", tok, `{"key":"pxk-2"}`))
	if w.Code != http.StatusBadRequest {
		t.Errorf("mint without tenant: status = %d, want 400", w.Code)
	}
}

func TestAdminKeysDisabledIs404(t *testing.T) {
	const tok = "s3cret"
	h := New(&fakePurger{}, nil, dashboard.TokenAuthorizer(tok), testLog()).Handler()
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req(http.MethodPost, "/keys", tok, `{"key":"x","tenant":"t"}`))
	if w.Code != http.StatusNotFound {
		t.Errorf("keys disabled: status = %d, want 404", w.Code)
	}
}

func TestAdminMethodNotAllowed(t *testing.T) {
	const tok = "s3cret"
	h := New(&fakePurger{}, &fakeKM{}, dashboard.TokenAuthorizer(tok), testLog()).Handler()
	// GET /purge is not registered (only POST) → ServeMux 405.
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req(http.MethodGet, "/purge", tok, ""))
	if w.Code != http.StatusMethodNotAllowed {
		t.Errorf("GET /purge: status = %d, want 405", w.Code)
	}
}
