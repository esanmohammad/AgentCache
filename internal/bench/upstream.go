package bench

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"time"
)

// Upstream is a deterministic fake provider that doubles as the FP ground truth:
// the answer it returns for a request is fixed by that request's intent (built
// from the workload), so a cache hit serving a different intent's answer is a
// provable false positive. It counts real calls and tokens served and can inject
// a fixed per-call latency to model a real upstream so cache hits show their
// latency win.
type Upstream struct {
	srv        *httptest.Server
	bodyIntent map[string]int // sha256(body) -> intent
	answers    map[int]string // intent -> answer text
	latency    time.Duration

	calls  int64
	tokens int64
}

// NewUpstream starts a fake upstream for w with the given per-call latency.
func NewUpstream(w Workload, latency time.Duration) *Upstream {
	u := &Upstream{
		bodyIntent: make(map[string]int, len(w.Samples)),
		answers:    w.Answers,
		latency:    latency,
	}
	for _, s := range w.Samples {
		u.bodyIntent[bodyHash(s.Body)] = s.Intent
	}
	u.srv = httptest.NewServer(http.HandlerFunc(u.serve))
	return u
}

func (u *Upstream) URL() string { return u.srv.URL }
func (u *Upstream) Close()      { u.srv.Close() }
func (u *Upstream) Calls() int  { return int(atomic.LoadInt64(&u.calls)) }
func (u *Upstream) Tokens() int { return int(atomic.LoadInt64(&u.tokens)) }

func bodyHash(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// IntentAnswer is the ground-truth answer text for a sample's intent.
func (u *Upstream) IntentAnswer(intent int) string { return u.answers[intent] }

func (u *Upstream) serve(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	_ = r.Body.Close()
	intent, ok := u.bodyIntent[bodyHash(body)]
	answer := "unknown"
	if ok {
		answer = u.answers[intent]
	}
	if u.latency > 0 {
		time.Sleep(u.latency)
	}
	inTok := countTokens(body)
	outTok := len(strings.Fields(answer)) + 8
	atomic.AddInt64(&u.calls, 1)
	atomic.AddInt64(&u.tokens, int64(inTok+outTok))

	resp := map[string]any{
		"id": "chatcmpl-bench", "object": "chat.completion", "created": 1, "model": "gpt-4o",
		"choices": []map[string]any{{
			"index":         0,
			"message":       map[string]string{"role": "assistant", "content": answer},
			"finish_reason": "stop",
		}},
		"usage": map[string]int{"prompt_tokens": inTok, "completion_tokens": outTok, "total_tokens": inTok + outTok},
	}
	b, _ := json.Marshal(resp)
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(b)
}

// countTokens is a cheap, deterministic token estimate for a request body.
func countTokens(body []byte) int {
	n := len(strings.Fields(string(body)))
	if n < 1 {
		n = 1
	}
	return n
}

// answerOf parses the assistant content out of an openai-chat response body.
func answerOf(respBody []byte) string {
	var r struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(respBody, &r); err != nil || len(r.Choices) == 0 {
		return fmt.Sprintf("<unparseable:%d bytes>", len(respBody))
	}
	return r.Choices[0].Message.Content
}

// reset zeroes the counters (a fresh cold run per runner).
func (u *Upstream) reset() {
	atomic.StoreInt64(&u.calls, 0)
	atomic.StoreInt64(&u.tokens, 0)
}
