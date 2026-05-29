// Package coalesce implements Pattern 3: in-flight request de-duplication.
//
// When many identical requests arrive concurrently before any of them has a
// cached result, AgentCache should hit the upstream provider exactly once and
// fan the single response out to every waiting caller. This is request
// coalescing (a.k.a. single-flight), and it is distinct from the persistent
// cache.Path implementations: a Group holds nothing once the in-flight call
// completes — it only collapses overlapping work, it does not remember it.
//
// Group is therefore intentionally NOT a cache.Path. It wraps
// golang.org/x/sync/singleflight, specializing it to the AgentCache response
// type and exposing whether a given caller's result was shared with peers (the
// upstream call was made by someone else) so callers can attribute cost and
// metrics correctly.
//
// A Group is safe for concurrent use by multiple goroutines.
package coalesce

import (
	"golang.org/x/sync/singleflight"

	"agentcache/internal/provider"
)

// Group de-duplicates concurrent calls keyed by string. Concurrent callers that
// present the same key while a call is in flight all block on, and receive, the
// result of that single call.
//
// The zero value is not usable; obtain a Group from New.
type Group struct {
	sf singleflight.Group
}

// New returns a ready-to-use Group.
func New() *Group {
	return &Group{}
}

// Do executes fn, but ensures that for a given key only one execution is
// in-flight at a time. Duplicate concurrent callers with the same key wait for
// the original to complete and then receive the same response and error.
//
// The returned shared reports whether the result was shared among multiple
// callers (i.e. more than one caller was waiting on the same in-flight call);
// it mirrors the shared return of singleflight.Group.Do. A caller that observes
// shared == true did not itself trigger the upstream work — another caller did,
// and this caller piggybacked on that result.
//
// Because the *provider.CanonicalResponse is shared verbatim across all callers
// of an in-flight key, fn must not return a response that callers will mutate;
// treat the returned response as read-only (it is owned by the cache layer).
//
// If fn panics or calls runtime.Goexit, that condition is propagated to all
// shared callers, consistent with singleflight semantics.
func (g *Group) Do(key string, fn func() (*provider.CanonicalResponse, error)) (resp *provider.CanonicalResponse, shared bool, err error) {
	v, doErr, shrd := g.sf.Do(key, func() (interface{}, error) {
		return fn()
	})
	shared = shrd
	err = doErr
	// v is the interface{}-boxed *provider.CanonicalResponse returned by fn.
	// On error fn may still return a nil response; the type assertion below
	// yields a nil *provider.CanonicalResponse in that case, which is correct.
	if v != nil {
		resp, _ = v.(*provider.CanonicalResponse)
	}
	return resp, shared, err
}

// Forget tells the Group to forget about an in-flight key. Future calls for the
// key will execute fn again rather than waiting for an earlier (still running)
// call to complete. It is used to bound the blast radius of a slow or wedged
// upstream call so a new caller is not chained to it.
func (g *Group) Forget(key string) {
	g.sf.Forget(key)
}
