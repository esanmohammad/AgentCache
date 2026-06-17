package embed

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// fakeEmbed is a configurable OpenAI-compatible /v1/embeddings server for tests.
type fakeEmbed struct {
	srv *httptest.Server
	// captured from the last request:
	gotAuth  string
	gotBody  []byte
	gotInput remoteReq
}

// newFakeEmbed builds a server whose handler is `h`. The handler may inspect the
// request and write whatever response the test needs.
func newFakeEmbed(t *testing.T, h func(f *fakeEmbed, w http.ResponseWriter, r *http.Request)) *fakeEmbed {
	t.Helper()
	f := &fakeEmbed{}
	f.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.gotAuth = r.Header.Get("Authorization")
		f.gotBody, _ = io.ReadAll(r.Body)
		_ = json.Unmarshal(f.gotBody, &f.gotInput)
		h(f, w, r)
	}))
	t.Cleanup(f.srv.Close)
	return f
}

// okEmbedding writes a 200 with a Dim-length embedding (deliberately NOT unit-norm
// so the test can assert the backend normalizes).
func okEmbedding(dim int) func(*fakeEmbed, http.ResponseWriter, *http.Request) {
	return func(_ *fakeEmbed, w http.ResponseWriter, _ *http.Request) {
		vec := make([]float32, dim)
		for i := range vec {
			vec[i] = float32(i + 1) // 1,2,3,... clearly not unit length
		}
		writeEmbedding(w, vec)
	}
}

func writeEmbedding(w http.ResponseWriter, vec []float32) {
	w.Header().Set("Content-Type", "application/json")
	resp := remoteResp{Data: []struct {
		Embedding []float32 `json:"embedding"`
	}{{Embedding: vec}}}
	_ = json.NewEncoder(w).Encode(resp)
}

func l2(vec []float32) float64 {
	var s float64
	for _, v := range vec {
		s += float64(v) * float64(v)
	}
	return math.Sqrt(s)
}

func TestRemoteEmbedSuccessAndNormalized(t *testing.T) {
	const dim = 8
	f := newFakeEmbed(t, okEmbedding(dim))
	emb, err := New(Config{Provider: KindRemote, Endpoint: f.srv.URL, Model: "test-embed", Dim: dim})
	if err != nil {
		t.Fatal(err)
	}
	if emb.Dim() != dim {
		t.Fatalf("Dim()=%d want %d", emb.Dim(), dim)
	}
	if d, ok := emb.(Described); !ok || d.Kind() != KindRemote {
		t.Fatalf("Kind() != remote (Described=%v)", ok)
	}
	vec, err := emb.Embed("hello world")
	if err != nil {
		t.Fatal(err)
	}
	if len(vec) != dim {
		t.Fatalf("vec len=%d want %d", len(vec), dim)
	}
	if n := l2(vec); math.Abs(n-1.0) > 1e-5 {
		t.Errorf("returned vector not L2-normalized: |v|=%.6f, want 1.0", n)
	}
	// The request must carry the model + input + float encoding.
	if f.gotInput.Model != "test-embed" || f.gotInput.Input != "hello world" || f.gotInput.EncodingFormat != "float" {
		t.Errorf("request body unexpected: %+v (%s)", f.gotInput, f.gotBody)
	}
}

func TestRemoteAuthHeaderSentAndKeyNeverLeaks(t *testing.T) {
	const dim = 4
	const secret = "sk-super-secret-embedding-key-99"
	t.Setenv("AC_TEST_EMBED_KEY", secret)

	// First: a success call, so we can assert the Authorization header was sent.
	okF := newFakeEmbed(t, okEmbedding(dim))
	emb, err := New(Config{Provider: KindRemote, Endpoint: okF.srv.URL, Dim: dim, APIKeyEnv: "AC_TEST_EMBED_KEY"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := emb.Embed("x"); err != nil {
		t.Fatal(err)
	}
	if okF.gotAuth != "Bearer "+secret {
		t.Errorf("Authorization header = %q, want %q", okF.gotAuth, "Bearer "+secret)
	}

	// Second: a 401 whose body does NOT echo the key. The returned error must never
	// contain the credential (we only ever put it in the header).
	badF := newFakeEmbed(t, func(_ *fakeEmbed, w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = io.WriteString(w, `{"error":{"message":"invalid api key"}}`)
	})
	emb2, err := New(Config{Provider: KindRemote, Endpoint: badF.srv.URL, Dim: dim, APIKeyEnv: "AC_TEST_EMBED_KEY"})
	if err != nil {
		t.Fatal(err)
	}
	_, err = emb2.Embed("x")
	if err == nil {
		t.Fatal("expected an error on 401")
	}
	if strings.Contains(err.Error(), secret) {
		t.Errorf("CREDENTIAL LEAK: error contains the API key: %v", err)
	}
}

func TestRemoteNoKeyNoAuthHeader(t *testing.T) {
	const dim = 4
	var sawAuth string
	f := newFakeEmbed(t, func(ff *fakeEmbed, w http.ResponseWriter, _ *http.Request) {
		sawAuth = ff.gotAuth
		okEmbedding(dim)(ff, w, nil)
	})
	emb, err := New(Config{Provider: KindRemote, Endpoint: f.srv.URL, Dim: dim}) // no APIKeyEnv
	if err != nil {
		t.Fatal(err)
	}
	if _, err := emb.Embed("x"); err != nil {
		t.Fatal(err)
	}
	if sawAuth != "" {
		t.Errorf("keyless config sent an Authorization header: %q", sawAuth)
	}
}

func TestRemoteEmptyEnvVarErrors(t *testing.T) {
	t.Setenv("AC_TEST_EMBED_KEY_EMPTY", "")
	_, err := New(Config{Provider: KindRemote, Endpoint: "http://x", Dim: 4, APIKeyEnv: "AC_TEST_EMBED_KEY_EMPTY"})
	if err == nil {
		t.Fatal("expected an error when api_key_env names an empty variable")
	}
	if !strings.Contains(err.Error(), "AC_TEST_EMBED_KEY_EMPTY") {
		t.Errorf("error should name the env var: %v", err)
	}
}

func TestRemoteConstructionValidation(t *testing.T) {
	if _, err := New(Config{Provider: KindRemote, Dim: 4}); err == nil {
		t.Error("expected error for missing endpoint")
	}
	if _, err := New(Config{Provider: KindRemote, Endpoint: "http://x"}); err == nil {
		t.Error("expected error for missing/zero dim")
	}
}

func TestRemoteDimMismatchFailsLoud(t *testing.T) {
	f := newFakeEmbed(t, okEmbedding(16))                                      // server returns 16-dim
	emb, err := New(Config{Provider: KindRemote, Endpoint: f.srv.URL, Dim: 8}) // configured 8
	if err != nil {
		t.Fatal(err)
	}
	_, err = emb.Embed("x")
	if err == nil || !strings.Contains(err.Error(), "dim") {
		t.Fatalf("expected a loud dim-mismatch error, got %v", err)
	}
}

func TestRemoteNon200Errors(t *testing.T) {
	huge := strings.Repeat("E", 5000)
	f := newFakeEmbed(t, func(_ *fakeEmbed, w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = io.WriteString(w, huge)
	})
	emb, _ := New(Config{Provider: KindRemote, Endpoint: f.srv.URL, Dim: 4})
	_, err := emb.Embed("x")
	if err == nil || !strings.Contains(err.Error(), "500") {
		t.Fatalf("expected a 500 error, got %v", err)
	}
	// The echoed snippet must be bounded (not the full 5000-byte body).
	if len(err.Error()) > maxRemoteErrSnippet+128 {
		t.Errorf("error body snippet not bounded: %d chars", len(err.Error()))
	}
}

func TestRemoteAPIErrorAndEmptyData(t *testing.T) {
	// 200 with an error field.
	f1 := newFakeEmbed(t, func(_ *fakeEmbed, w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"error":{"message":"model not found","type":"invalid_request"}}`)
	})
	e1, _ := New(Config{Provider: KindRemote, Endpoint: f1.srv.URL, Dim: 4})
	if _, err := e1.Embed("x"); err == nil || !strings.Contains(err.Error(), "model not found") {
		t.Fatalf("expected api error surfaced, got %v", err)
	}
	// 200 with empty data.
	f2 := newFakeEmbed(t, func(_ *fakeEmbed, w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"data":[]}`)
	})
	e2, _ := New(Config{Provider: KindRemote, Endpoint: f2.srv.URL, Dim: 4})
	if _, err := e2.Embed("x"); err == nil || !strings.Contains(err.Error(), "no embedding") {
		t.Fatalf("expected no-embedding error, got %v", err)
	}
}

func TestRemoteMaxInputCharsTailKeep(t *testing.T) {
	const dim = 4
	f := newFakeEmbed(t, okEmbedding(dim))
	// Cap at 10 chars. The distinguishing content is the TAIL, so the tail is kept.
	emb, err := New(Config{Provider: KindRemote, Endpoint: f.srv.URL, Dim: dim, MaxInputChars: 10})
	if err != nil {
		t.Fatal(err)
	}

	// Over-cap input: only the trailing 10 runes reach the endpoint.
	in := "HEAD-the-distinguishing-TAIL0123456789"
	wantTail := string([]rune(in)[len([]rune(in))-10:])
	if _, err := emb.Embed(in); err != nil {
		t.Fatal(err)
	}
	if f.gotInput.Input != wantTail {
		t.Fatalf("over-cap input not tail-truncated: got %q want %q", f.gotInput.Input, wantTail)
	}

	// Under-cap input passes through unchanged (no truncation).
	if _, err := emb.Embed("short"); err != nil {
		t.Fatal(err)
	}
	if f.gotInput.Input != "short" {
		t.Fatalf("under-cap input was altered: %q", f.gotInput.Input)
	}

	// Multi-byte safety: a rune must never be split. Cap 3, input of 5 emoji.
	embU, _ := New(Config{Provider: KindRemote, Endpoint: f.srv.URL, Dim: dim, MaxInputChars: 3})
	if _, err := embU.Embed("😀😁😂🤣😎"); err != nil {
		t.Fatal(err)
	}
	if got := []rune(f.gotInput.Input); len(got) != 3 || string(got) != "😂🤣😎" {
		t.Fatalf("rune-unsafe truncation: got %q (%d runes)", f.gotInput.Input, len(got))
	}
}

func TestRemoteDeterministic(t *testing.T) {
	const dim = 8
	f := newFakeEmbed(t, okEmbedding(dim))
	emb, _ := New(Config{Provider: KindRemote, Endpoint: f.srv.URL, Dim: dim})
	a, err := emb.Embed("same text")
	if err != nil {
		t.Fatal(err)
	}
	b, _ := emb.Embed("same text")
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("non-deterministic at %d: %v vs %v", i, a[i], b[i])
		}
	}
}

func TestRemoteTimeout(t *testing.T) {
	f := newFakeEmbed(t, func(ff *fakeEmbed, w http.ResponseWriter, _ *http.Request) {
		time.Sleep(300 * time.Millisecond)
		okEmbedding(4)(ff, w, nil)
	})
	emb, _ := New(Config{Provider: KindRemote, Endpoint: f.srv.URL, Dim: 4, Timeout: 40 * time.Millisecond})
	_, err := emb.Embed("x")
	if err == nil {
		t.Fatal("expected a timeout error")
	}
}

// TestRemoteRefusesRedirect: the embeddings client must NOT follow a 3xx redirect
// (a credential-bearing client should never forward Authorization to a redirect
// target). A 302 is surfaced as a clean non-200 error and the target is never hit.
func TestRemoteRefusesRedirect(t *testing.T) {
	targetHit := false
	target := newFakeEmbed(t, func(ff *fakeEmbed, w http.ResponseWriter, _ *http.Request) {
		targetHit = true
		okEmbedding(4)(ff, w, nil)
	})
	redir := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.srv.URL, http.StatusFound) // 302 -> another host
	}))
	t.Cleanup(redir.Close)

	emb, err := New(Config{Provider: KindRemote, Endpoint: redir.URL, Dim: 4})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := emb.Embed("x"); err == nil {
		t.Fatal("expected an error: the client must not follow the redirect")
	}
	if targetHit {
		t.Error("client followed the redirect to another host (Authorization could leak)")
	}
}

// TestRemoteOpenAICompatShape documents that the OpenAI/Ollama/-TEI wire (a top
// level {"data":[{"embedding":[...]}]}) is what the backend parses — the same shape
// Ollama's /v1/embeddings serves, so an Ollama endpoint works unchanged.
func TestRemoteOpenAICompatShape(t *testing.T) {
	const dim = 3
	f := newFakeEmbed(t, func(_ *fakeEmbed, w http.ResponseWriter, _ *http.Request) {
		// Exactly an OpenAI-style payload with extra fields Ollama also returns.
		_, _ = io.WriteString(w, fmt.Sprintf(
			`{"object":"list","model":"nomic-embed-text","data":[{"object":"embedding","index":0,"embedding":[%s]}],"usage":{"prompt_tokens":2}}`,
			"0.1,0.2,0.3"))
	})
	emb, _ := New(Config{Provider: KindRemote, Endpoint: f.srv.URL, Dim: dim, Model: "nomic-embed-text"})
	vec, err := emb.Embed("hello")
	if err != nil {
		t.Fatal(err)
	}
	if len(vec) != dim || math.Abs(l2(vec)-1.0) > 1e-5 {
		t.Errorf("unexpected vector %v (|v|=%.4f)", vec, l2(vec))
	}
}
