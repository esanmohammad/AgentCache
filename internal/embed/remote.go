package embed

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

// remote.go is the HTTP embedding backend (PLAN_V2 M14 / SPIKE.md "sidecar"
// fallback): it calls an OpenAI-compatible POST /v1/embeddings endpoint so a real
// sentence embedder can be used WITHOUT cgo + a bundled onnxruntime — the default
// `go build ./...` stays pure-Go (net/http is stdlib; no new dependency). Any
// service speaking that wire works: OpenAI, Cohere/Voyage gateways, or a local
// text-embeddings-inference / Ollama / vLLM server.
//
// It is on-when-configured (set `embedder.provider: remote`): it is billable and
// makes a network call per embed, so it is never the default. Like the onnx
// backend it is a REAL semantic embedder (Kind()==KindRemote, not KindBag), so the
// boot bag-live veto does not fire — but the same residual the measured ONNX run
// found applies (cosine alone cannot separate entity-swap near-duplicates), so the
// lane still ships in shadow behind the threshold learner + drift demote.
//
// SAFETY: the API key is read once from the named env var at construction and is
// NEVER logged and NEVER placed in any returned error (it only ever rides the
// Authorization header). A network/timeout/non-200 error returns cleanly so the
// semantic lane fails toward FORWARDING — proxy/handler.go treats a Lookup embed
// error as a miss and a Store embed error as "logged, response already sent",
// never a 5xx or a stale serve.

const (
	// defaultRemoteTimeout bounds a single embed call when embedder.timeout is unset.
	defaultRemoteTimeout = 10 * time.Second
	// maxRemoteErrSnippet bounds how much of an upstream error body we echo in our
	// error (for diagnosis). The snippet is the provider's RESPONSE body, which never
	// contains our Authorization header.
	maxRemoteErrSnippet = 256
	// maxRemoteRespBytes caps the response read so a misbehaving endpoint can't make
	// one embed allocate unbounded memory.
	maxRemoteRespBytes = 1 << 20
)

// remoteEmbedder calls an OpenAI-compatible embeddings endpoint. It is immutable
// after construction and safe for concurrent use (http.Client is concurrency-safe).
type remoteEmbedder struct {
	client   *http.Client
	endpoint string
	model    string
	apiKey   string // resolved from APIKeyEnv at construction; NEVER logged or returned in an error
	dim      int
	maxChars int // 0 = no cap; otherwise keep the trailing maxChars runes of the input
}

var (
	_ Embedder  = (*remoteEmbedder)(nil)
	_ Described = (*remoteEmbedder)(nil)
)

// newRemote builds the remote backend from Config. Endpoint and Dim are required:
// the vector index is sized from Dim() at boot, so the output dimensionality must
// be known up front and must match what the model actually returns (a per-call
// mismatch fails loud rather than silently feeding the index wrong-length vectors).
func newRemote(c Config) (Embedder, error) {
	if strings.TrimSpace(c.Endpoint) == "" {
		return nil, fmt.Errorf("embed(remote): embedder.endpoint is required (an OpenAI-compatible /v1/embeddings URL)")
	}
	if c.Dim <= 0 {
		return nil, fmt.Errorf("embed(remote): embedder.dim must be set to the model's output dimensionality (e.g. 1536 for text-embedding-3-small, 384 for a served MiniLM)")
	}
	var key string
	if c.APIKeyEnv != "" {
		key = strings.TrimSpace(os.Getenv(c.APIKeyEnv))
		if key == "" {
			// Fail loud on a misconfiguration rather than silently calling an
			// authenticated endpoint with no credential (which would 401 every embed
			// and degrade the whole lane to forwarding). The env var NAME is safe to
			// log; its value is never read into an error.
			return nil, fmt.Errorf("embed(remote): embedder.api_key_env=%q is set but that environment variable is empty", c.APIKeyEnv)
		}
	}
	timeout := c.Timeout
	if timeout <= 0 {
		timeout = defaultRemoteTimeout
	}
	return &remoteEmbedder{
		client: &http.Client{
			Timeout: timeout,
			// Refuse redirects (fail-closed for the credential). A legitimate
			// /v1/embeddings endpoint never 3xx-redirects; following one could forward
			// the Authorization header to another host/port (Go's default client only
			// strips it across HOSTS, not same-host different-port / subdomain).
			// ErrUseLastResponse returns the 3xx as-is, which then fails the non-200
			// parse below and the lane fails open to forwarding.
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
		endpoint: c.Endpoint,
		model:    c.Model,
		apiKey:   key,
		dim:      c.Dim,
		maxChars: c.MaxInputChars,
	}, nil
}

// capInput keeps the trailing maxChars runes of text (rune-safe, so it never
// splits a multi-byte rune). Returns text unchanged when maxChars <= 0 or text
// already fits. The tail is kept deliberately: the distinguishing content of an
// agent request (its latest turn / task) trails the shared persona/system header,
// so the tail discriminates better under a small embedder's context window.
func capInput(text string, maxChars int) string {
	if maxChars <= 0 {
		return text
	}
	// Fast path: a string of N bytes has at most N runes, so when the byte length
	// already fits the cap no rune scan is needed (the common case once tuned).
	if len(text) <= maxChars {
		return text
	}
	r := []rune(text)
	if len(r) <= maxChars {
		return text
	}
	return string(r[len(r)-maxChars:])
}

// Kind reports the remote backend (a REAL semantic embedder for the boot guard).
func (r *remoteEmbedder) Kind() Kind { return KindRemote }

// Dim returns the configured output dimensionality.
func (r *remoteEmbedder) Dim() int { return r.dim }

// remoteReq/remoteResp are the OpenAI-compatible /v1/embeddings shapes.
type remoteReq struct {
	Model          string `json:"model,omitempty"`
	Input          string `json:"input"`
	EncodingFormat string `json:"encoding_format"`
}

type remoteResp struct {
	Data []struct {
		Embedding []float32 `json:"embedding"`
	} `json:"data"`
	Error *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
	} `json:"error,omitempty"`
}

// Embed POSTs text to the embeddings endpoint and returns the L2-normalized
// embedding. It always normalizes (idempotent if the API already returns unit
// vectors) because store.Brute's cosine==dot-product assumption requires unit-norm
// vectors — a non-normalized backend would silently break nearest-neighbour search.
func (r *remoteEmbedder) Embed(text string) ([]float32, error) {
	body, err := json.Marshal(remoteReq{Model: r.model, Input: capInput(text, r.maxChars), EncodingFormat: "float"})
	if err != nil {
		return nil, fmt.Errorf("embed(remote): marshal: %w", err)
	}
	// The http.Client.Timeout bounds the whole call; a context with the same deadline
	// makes the cancellation explicit. The Embedder interface carries no caller ctx.
	ctx, cancel := context.WithTimeout(context.Background(), r.client.Timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, r.endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("embed(remote): new request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	if r.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+r.apiKey)
	}
	resp, err := r.client.Do(req)
	if err != nil {
		// Network/timeout error. net/http error text contains the URL but never a
		// header, so the credential cannot leak here. Caller fails open (miss/no-store).
		return nil, fmt.Errorf("embed(remote): request: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxRemoteRespBytes))
	if resp.StatusCode != http.StatusOK {
		// Echo a BOUNDED snippet of the provider's response body for diagnosis; it is
		// their bytes, not our request headers, so the API key is never in it.
		return nil, fmt.Errorf("embed(remote): endpoint returned status %d: %s", resp.StatusCode, errSnippet(raw))
	}
	var out remoteResp
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("embed(remote): decode response: %w", err)
	}
	if out.Error != nil && out.Error.Message != "" {
		return nil, fmt.Errorf("embed(remote): api error: %s", out.Error.Message)
	}
	if len(out.Data) == 0 || len(out.Data[0].Embedding) == 0 {
		return nil, fmt.Errorf("embed(remote): response carried no embedding")
	}
	vec := out.Data[0].Embedding
	if len(vec) != r.dim {
		// A dim mismatch would otherwise be silently dropped by the wrong-length guard
		// in store.Brute, blinding the lane. Fail loud so the operator fixes embedder.dim.
		return nil, fmt.Errorf("embed(remote): model returned dim %d but embedder.dim is %d (set embedder.dim to the model's true output size)", len(vec), r.dim)
	}
	normalize(vec)
	return vec, nil
}

// errSnippet trims and bounds an upstream error body for inclusion in an error.
func errSnippet(b []byte) string {
	s := strings.TrimSpace(string(b))
	if len(s) > maxRemoteErrSnippet {
		return s[:maxRemoteErrSnippet] + "…"
	}
	return s
}
