package semantic

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"agentcache/internal/embed"
	"agentcache/internal/store"
)

// stubVerifier records the (query, answer) it is asked about and returns a fixed
// verdict, so a test can assert the serve veto fires and is fed the right text.
type stubVerifier struct {
	mu        sync.Mutex
	serve     bool
	err       error
	calls     int
	lastQuery string
	lastAns   string
}

func (s *stubVerifier) Verify(_ context.Context, query, answer string) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.calls++
	s.lastQuery, s.lastAns = query, answer
	return s.serve, s.err
}

func (s *stubVerifier) snapshot() (int, string, string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.calls, s.lastQuery, s.lastAns
}

func newVerifierPath(v ServeVerifier) *Path {
	p := New(embed.NewBag(384), func() store.VectorIndex { return store.NewBrute(384) }, newMemKV(), 0.5, time.Minute)
	p.SetServeVerifier(v)
	return p
}

// TestServeVerifier_VetoesAndServes: a stored entry that an exact repeat would hit
// is SERVED when the verifier approves and VETOED (miss) when it rejects or errors —
// proving the second-stage gate can only ever turn a hit into a forward.
func TestServeVerifier_VetoesAndServes(t *testing.T) {
	ctx := context.Background()
	text := "what is the capital of france"

	// Approve => hit, and the verifier sees the query + the cached answer text.
	v := &stubVerifier{serve: true}
	p := newVerifierPath(v)
	if err := p.Store(ctx, req("t1", "gpt-4o", text), resp("Paris")); err != nil {
		t.Fatal(err)
	}
	r, hit, err := p.Lookup(ctx, req("t1", "gpt-4o", text))
	if err != nil || !hit {
		t.Fatalf("verifier approved => expected hit, got hit=%v err=%v", hit, err)
	}
	if r == nil {
		t.Fatal("hit returned nil response")
	}
	calls, q, a := v.snapshot()
	if calls != 1 || a != "Paris" || !strings.Contains(q, text) {
		t.Errorf("verifier got calls=%d query=%q answer=%q; want 1 call, query contains the text, answer=Paris", calls, q, a)
	}

	// Reject => the same exact repeat MISSES (veto), even though cosine is ~1.0.
	vNo := &stubVerifier{serve: false}
	pNo := newVerifierPath(vNo)
	_ = pNo.Store(ctx, req("t1", "gpt-4o", text), resp("Paris"))
	if _, hit, _ := pNo.Lookup(ctx, req("t1", "gpt-4o", text)); hit {
		t.Error("verifier rejected but the lane still served (veto failed)")
	}

	// Verifier error => veto (fail toward forwarding), never a propagated error.
	vErr := &stubVerifier{serve: true, err: errors.New("judge down")}
	pErr := newVerifierPath(vErr)
	_ = pErr.Store(ctx, req("t1", "gpt-4o", text), resp("Paris"))
	if _, hit, err := pErr.Lookup(ctx, req("t1", "gpt-4o", text)); hit || err != nil {
		t.Errorf("verifier error => clean miss expected, got hit=%v err=%v", hit, err)
	}
}

// TestServeVerifier_NotRunInShadow: LookupScored (the shadow path) must NOT invoke
// the verifier — shadow keeps observing raw cosine and the judge cost is bounded to
// live serves.
func TestServeVerifier_NotRunInShadow(t *testing.T) {
	ctx := context.Background()
	text := "how do i reset my password"
	v := &stubVerifier{serve: false} // would veto if consulted
	p := newVerifierPath(v)
	_ = p.Store(ctx, req("t1", "gpt-4o", text), resp("click reset"))

	// LookupScored is cache.Scored (shadow): it must surface the candidate + score
	// WITHOUT consulting the verifier.
	_, score, had, err := p.LookupScored(ctx, req("t1", "gpt-4o", text))
	if err != nil || !had {
		t.Fatalf("shadow LookupScored should find the candidate, got had=%v err=%v", had, err)
	}
	if score <= 0 {
		t.Errorf("expected a positive cosine score in shadow, got %v", score)
	}
	if calls, _, _ := v.snapshot(); calls != 0 {
		t.Errorf("verifier was consulted %d times in shadow; must be 0 (serve-path only)", calls)
	}
}
