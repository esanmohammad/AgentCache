package provider

import "io"

// Route is an HTTP method+path that an adapter claims.
type Route struct {
	Method string
	Path   string
}

// Delta is a single streaming fragment surfaced by DecodeStream's sink.
type Delta struct {
	Kind     BlockKind
	Text     string // text/reasoning fragment
	ToolID   string
	ToolName string
	ArgsJSON string // partial tool-args JSON fragment
	Index    int    // block/tool index for out-of-order assembly
}

// PacePolicy controls synthetic SSE replay timing.
type PacePolicy struct {
	Instant    bool
	PerChunkMS int
}

// Adapter translates one provider wire protocol to/from the canonical model.
// See PLAN.md §5. Streaming and native-cache injection are part of the contract
// but may be implemented incrementally per milestone.
type Adapter interface {
	Name() Provider
	Routes() []Route
	Upstream() string
	// ModelFromPath extracts the model from the request URL path for providers
	// that encode it there (e.g. Gemini's /v1beta/models/{model}:action).
	// Returns "" for providers that carry the model in the request body.
	ModelFromPath(path string) string

	ParseRequest(body []byte) (*CanonicalRequest, error)
	ParseResponse(body []byte) (*CanonicalResponse, error)
	EncodeResponse(*CanonicalResponse) ([]byte, error) // canonical -> wire (non-stream)

	// Streaming.
	DecodeStream(r io.Reader, sink func(Delta)) (*CanonicalResponse, error)   // accumulate -> full
	EncodeStream(resp *CanonicalResponse, w io.Writer, pace PacePolicy) error // replay synthetic SSE

	// Native-cache control (Pattern 1).
	InjectPrefixCache(req *CanonicalRequest, boundary int) []byte // provider-specific

	// Pricing returns per-1M-token costs; ok=false when unknown.
	Pricing(model string) (inPerM, outPerM, cacheReadPerM, cacheWritePerM float64, ok bool)
}

// Registry maps providers to their adapters.
type Registry struct {
	adapters map[Provider]Adapter
}

// NewRegistry returns an empty Registry.
func NewRegistry() *Registry {
	return &Registry{adapters: make(map[Provider]Adapter)}
}

// Register adds (or replaces) an adapter, keyed by its Name.
func (r *Registry) Register(a Adapter) {
	r.adapters[a.Name()] = a
}

// Get returns the adapter for p.
func (r *Registry) Get(p Provider) (Adapter, bool) {
	a, ok := r.adapters[p]
	return a, ok
}

// All returns every registered adapter.
func (r *Registry) All() []Adapter {
	out := make([]Adapter, 0, len(r.adapters))
	for _, a := range r.adapters {
		out = append(out, a)
	}
	return out
}
