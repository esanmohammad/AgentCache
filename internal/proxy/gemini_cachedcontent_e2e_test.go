package proxy

import (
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

	"github.com/go-chi/chi/v5"

	"agentcache/internal/cache"
	"agentcache/internal/cache/coalesce"
	"agentcache/internal/cache/prefix"
	"agentcache/internal/classifier"
	"agentcache/internal/gemcache"
	"agentcache/internal/obs"
	"agentcache/internal/provider"
)

// A long stable Gemini system preamble so two requests differing only in the user
// turn share a long common byte prefix the detector can confirm quickly.
const gemSharedSystem = "You are a meticulous coding assistant. Follow the team's style guide exactly. " +
	"Prefer small functions, table-driven tests, and clear error messages. Never speculate. "

func gemCacheBody(user string) string {
	return `{"systemInstruction":{"parts":[{"text":"` + gemSharedSystem + `"}]},` +
		`"tools":[{"functionDeclarations":[{"name":"lookup","description":"look up a fact"}]}],` +
		`"contents":[{"role":"user","parts":[{"text":"` + user + `"}]}]}`
}

// gemRecorder is the thread-safe record of what the fake upstream observed: every
// generateContent body, and the credential + body of every cachedContents create.
type gemRecorder struct {
	mu       sync.Mutex
	gen      []string
	ccCreds  []string
	ccBodies []string
}

func (g *gemRecorder) genLastContaining(sub string) string {
	g.mu.Lock()
	defer g.mu.Unlock()
	for i := len(g.gen) - 1; i >= 0; i-- {
		if strings.Contains(g.gen[i], sub) {
			return g.gen[i]
		}
	}
	return ""
}
func (g *gemRecorder) firstGen() string     { return first(&g.mu, g.genSlice()) }
func (g *gemRecorder) firstCred() string    { return first(&g.mu, g.credSlice()) }
func (g *gemRecorder) firstCreate() string  { return first(&g.mu, g.bodySlice()) }
func (g *gemRecorder) genSlice() *[]string  { return &g.gen }
func (g *gemRecorder) credSlice() *[]string { return &g.ccCreds }
func (g *gemRecorder) bodySlice() *[]string { return &g.ccBodies }

func first(mu *sync.Mutex, s *[]string) string {
	mu.Lock()
	defer mu.Unlock()
	if len(*s) == 0 {
		return ""
	}
	return (*s)[0]
}

// geminiCacheHarness builds a proxy with the prefix lane live + the explicit
// cachedContents manager, in front of a fake Gemini upstream that serves BOTH the
// cachedContents create endpoint and generateContent. When rejectReferenced is set,
// the upstream returns 400 for any generateContent that references a cachedContent —
// simulating a server-side resource drop, to exercise the reference-side fail-open.
func geminiCacheHarness(t *testing.T, det *prefix.Detector, rejectReferenced bool) (string, *gemRecorder, *gemcache.Manager) {
	t.Helper()
	rec := &gemRecorder{}

	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if strings.Contains(r.URL.Path, "/cachedContents") {
			rec.mu.Lock()
			rec.ccCreds = append(rec.ccCreds, r.Header.Get("x-goog-api-key"))
			rec.ccBodies = append(rec.ccBodies, string(b))
			rec.mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]string{"name": "cachedContents/abc123", "expireTime": "2099-01-01T00:00:00Z"})
			return
		}
		rec.mu.Lock()
		rec.gen = append(rec.gen, string(b))
		rec.mu.Unlock()
		if rejectReferenced && strings.Contains(string(b), "cachedContent") {
			// The referenced resource is gone server-side: reject like Gemini would.
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = io.WriteString(w, `{"error":{"code":400,"message":"CachedContent not found"}}`)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, gemResp)
	}))
	t.Cleanup(up.Close)

	reg := provider.NewRegistry()
	reg.Register(provider.NewGemini(up.URL))

	// No PathSemantic path => every request reaches upstream, so the test sees the
	// exact generateContent bytes for each call. Prefix live so the lane can fire.
	paths := map[cache.Name]cache.Path{}
	modes := map[cache.Name]cache.Mode{cache.PathPrefix: cache.ModeLive, cache.PathSemantic: cache.ModeShadow}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	mgr := gemcache.New(context.Background(), time.Hour, 64, log)
	h := New(reg, classifier.New(cache.NewModes(modes)), paths, coalesce.New(), obs.NewMetrics(), log, nil)
	h.SetPrefixDetector(det)
	h.SetGeminiCache(mgr)

	router := chi.NewRouter()
	h.Mount(router)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)
	return srv.URL, rec, mgr
}

func postGemini(t *testing.T, url, apiKey, user string) {
	t.Helper()
	req, _ := http.NewRequest(http.MethodPost,
		url+"/v1beta/models/gemini-3-flash:generateContent", strings.NewReader(gemCacheBody(user)))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-goog-api-key", apiKey)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
}

// TestGeminiCachedContentEndToEnd: after the prefix confirms, the manager creates a
// cachedContents resource off the hot path (authenticated with the caller's own
// credential, caching only system+tools), and a later generateContent reaches
// upstream referencing that resource with system+tools stripped. The first
// (pre-creation) request is NOT rewritten — proving the lane is fail-open and the
// resource is referenced only once ready.
func TestGeminiCachedContentEndToEnd(t *testing.T) {
	det := prefix.New(40, 2, 8) // confirm after 2 same-prefix observations
	url, rec, _ := geminiCacheHarness(t, det, false)

	var referenced string
	deadline := time.Now().Add(3 * time.Second)
	for i := 0; i < 200 && time.Now().Before(deadline); i++ {
		postGemini(t, url, "AIza-tenantA-key", "question number "+string(rune('A'+i%26)))
		if referenced = rec.genLastContaining("cachedContent"); referenced != "" {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}

	if referenced == "" {
		t.Fatalf("no generateContent request ever referenced the cachedContents resource (lane did not engage)")
	}
	if !strings.Contains(referenced, `"cachedContent":"cachedContents/abc123"`) {
		t.Errorf("referencing body missing the resource name:\n%s", referenced)
	}
	if strings.Contains(referenced, "systemInstruction") {
		t.Errorf("referencing body must STRIP systemInstruction (now from the resource):\n%s", referenced)
	}
	if strings.Contains(referenced, "functionDeclarations") {
		t.Errorf("referencing body must STRIP tools (now from the resource):\n%s", referenced)
	}
	if first := rec.firstGen(); strings.Contains(first, "cachedContent") {
		t.Errorf("the first (pre-creation) request must not reference a resource:\n%s", first)
	}
	if c := rec.firstCred(); c != "AIza-tenantA-key" {
		t.Errorf("create used credential %q, want the caller's own key", c)
	}
	if cb := rec.firstCreate(); strings.Contains(cb, `"contents"`) {
		t.Errorf("create body must cache only system+tools, never contents:\n%s", cb)
	}
}

// TestGeminiCachedContentReferenceSideFailOpen: when the upstream rejects a request
// that referenced a (server-dropped) cachedContents resource, the handler
// invalidates the tracked resource so it is recreated — instead of re-failing every
// matching miss until local expiry. We assert at least one invalidation is recorded.
func TestGeminiCachedContentReferenceSideFailOpen(t *testing.T) {
	det := prefix.New(40, 2, 8)
	url, _, mgr := geminiCacheHarness(t, det, true /* reject referenced requests */)

	// Drive requests; once the lane references the resource the upstream 400s it, and
	// the handler must Invalidate. Wait until an invalidation is recorded.
	deadline := time.Now().Add(3 * time.Second)
	var invalidations int64
	for i := 0; i < 200 && time.Now().Before(deadline); i++ {
		postGemini(t, url, "AIza-tenantA-key", "novel turn "+string(rune('A'+i%26)))
		if _, _, _, inv := mgr.Stats(); inv > 0 {
			invalidations = inv
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if invalidations == 0 {
		t.Fatal("upstream rejected a referenced request but the handler never invalidated the resource (reference-side fail-open missing)")
	}
}
