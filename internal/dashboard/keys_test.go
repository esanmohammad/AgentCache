package dashboard

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

// fakeKeyAdmin records Mint/Revoke calls.
type fakeKeyAdmin struct {
	mu      sync.Mutex
	minted  []string // "key|tenant|upstream|quota"
	revoked []string
}

func (f *fakeKeyAdmin) Mint(_ context.Context, key, tenant, upstreamKey string, quota int) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.minted = append(f.minted, key+"|"+tenant+"|"+upstreamKey)
	_ = quota
	return nil
}

func (f *fakeKeyAdmin) Revoke(_ context.Context, key string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.revoked = append(f.revoked, key)
	return nil
}

func TestKeysAPI_DisabledByDefault(t *testing.T) {
	srv, _ := newTestServer(OpenAuthorizer)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	// No SetKeyAdmin -> /api/keys is 404 (fail closed; proxy_keys mode only).
	for _, m := range []string{http.MethodPost, http.MethodDelete} {
		req, _ := http.NewRequest(m, ts.URL+"/api/keys", strings.NewReader(`{"key":"k"}`))
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusNotFound {
			t.Errorf("%s /api/keys (disabled) = %d, want 404", m, resp.StatusCode)
		}
	}
}

func TestKeysAPI_TokenGated(t *testing.T) {
	srv, _ := newTestServer(TokenAuthorizer("s3cret"))
	ka := &fakeKeyAdmin{}
	srv.SetKeyAdmin(ka)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// No token -> 401, and the admin is never invoked.
	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/keys",
		strings.NewReader(`{"key":"k","tenant":"t","upstream_key":"sk"}`))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("no token = %d, want 401", resp.StatusCode)
	}
	if len(ka.minted) != 0 {
		t.Fatalf("admin invoked without auth: %v", ka.minted)
	}
}

func TestKeysAPI_MintRevokeValidate(t *testing.T) {
	srv, _ := newTestServer(TokenAuthorizer("s3cret"))
	ka := &fakeKeyAdmin{}
	srv.SetKeyAdmin(ka)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	withTok := func(m, body, query string) *http.Response {
		req, _ := http.NewRequest(m, ts.URL+"/api/keys"+query, strings.NewReader(body))
		req.Header.Set("X-Dashboard-Token", "s3cret")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		return resp
	}

	// Missing upstream_key -> 400, not minted (a record without it could only
	// forward the client's proxy key upstream).
	r := withTok(http.MethodPost, `{"key":"k","tenant":"t"}`, "")
	_ = r.Body.Close()
	if r.StatusCode != http.StatusBadRequest {
		t.Errorf("mint without upstream_key = %d, want 400", r.StatusCode)
	}
	if len(ka.minted) != 0 {
		t.Errorf("invalid mint reached the store: %v", ka.minted)
	}

	// Valid mint -> 200, admin invoked with the full record.
	r = withTok(http.MethodPost, `{"key":"pk_1","tenant":"acme","upstream_key":"sk-real","quota_per_min":60}`, "")
	_ = r.Body.Close()
	if r.StatusCode != http.StatusOK {
		t.Fatalf("valid mint = %d, want 200", r.StatusCode)
	}
	if len(ka.minted) != 1 || ka.minted[0] != "pk_1|acme|sk-real" {
		t.Errorf("minted = %v, want [pk_1|acme|sk-real]", ka.minted)
	}

	// Revoke via ?key= -> 200, admin invoked.
	r = withTok(http.MethodDelete, "", "?key=pk_1")
	_ = r.Body.Close()
	if r.StatusCode != http.StatusOK {
		t.Fatalf("revoke = %d, want 200", r.StatusCode)
	}
	if len(ka.revoked) != 1 || ka.revoked[0] != "pk_1" {
		t.Errorf("revoked = %v, want [pk_1]", ka.revoked)
	}

	// Wrong method -> 405.
	r = withTok(http.MethodGet, "", "")
	_ = r.Body.Close()
	if r.StatusCode != http.StatusMethodNotAllowed {
		t.Errorf("GET /api/keys = %d, want 405", r.StatusCode)
	}
}
