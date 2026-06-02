package store

import (
	"fmt"
	"math"
	"math/rand/v2"
	"sync"
	"testing"
)

// --- helpers -----------------------------------------------------------------

func normalize(v []float32) []float32 {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	if s == 0 {
		return v
	}
	inv := float32(1 / math.Sqrt(s))
	for i := range v {
		v[i] *= inv
	}
	return v
}

func randUnit(r *rand.Rand, dim int) []float32 {
	v := make([]float32, dim)
	for i := range v {
		v[i] = float32(r.NormFloat64())
	}
	return normalize(v)
}

// clusteredUnit draws a unit vector near one of nClusters fixed centroids — the
// distribution where naive nearest-M pruning (the rejected design) would orphan bridge
// edges, so it is the harder recall case the heuristic selection must handle.
func clusteredUnit(r *rand.Rand, centroids [][]float32, dim int) []float32 {
	c := centroids[r.IntN(len(centroids))]
	v := make([]float32, dim)
	for i := range v {
		v[i] = c[i] + float32(r.NormFloat64())*0.15
	}
	return normalize(v)
}

func newSeededRand(seed uint64) *rand.Rand { return rand.New(rand.NewPCG(seed, seed^0x9e3779b9)) }

// recallTopK measures, over many queries, the fraction for which the EXACT nearest
// neighbour (per Brute ground truth) appears in the index's top-k. It is the honest
// quality metric for an approximate index.
func recallTopK(t *testing.T, idx VectorIndex, truth *Brute, queries [][]float32, k int) float64 {
	t.Helper()
	hit := 0
	for _, q := range queries {
		exact := truth.Search(q, 1)
		if len(exact) == 0 {
			continue
		}
		want := exact[0].ID
		got := idx.Search(q, k)
		for _, h := range got {
			if h.ID == want {
				hit++
				break
			}
		}
	}
	return float64(hit) / float64(len(queries))
}

// --- behavioural parity with Brute ------------------------------------------

func TestNSW_SearchRanksByCosineLikeBrute(t *testing.T) {
	idx := NewNSW(2)
	idx.Add("a", []float32{1, 0}, map[string]string{"k": "a"})
	idx.Add("b", []float32{0, 1}, nil)
	idx.Add("c", normalize([]float32{1, 1}), nil)

	hits := idx.Search([]float32{1, 0}, 3)
	if len(hits) != 3 {
		t.Fatalf("got %d hits, want 3", len(hits))
	}
	if hits[0].ID != "a" {
		t.Fatalf("nearest = %q, want a", hits[0].ID)
	}
	if hits[0].Score < hits[1].Score || hits[1].Score < hits[2].Score {
		t.Fatalf("hits not sorted by descending score: %+v", hits)
	}
	if hits[0].Meta["k"] != "a" {
		t.Fatalf("meta not returned: %+v", hits[0].Meta)
	}
}

func TestNSW_TopKLimitAndEdges(t *testing.T) {
	idx := NewNSW(2)
	for _, id := range []string{"a", "b", "c", "d"} {
		idx.Add(id, []float32{1, 0}, nil)
	}
	if got := len(idx.Search([]float32{1, 0}, 2)); got != 2 {
		t.Fatalf("top-2 returned %d", got)
	}
	if got := idx.Search([]float32{1, 0}, 0); got != nil {
		t.Fatalf("k<=0 should return nil, got %v", got)
	}
	// k > n returns all.
	if got := len(idx.Search([]float32{1, 0}, 100)); got != 4 {
		t.Fatalf("k>n returned %d, want 4", got)
	}
	// empty index.
	if got := NewNSW(2).Search([]float32{1, 0}, 3); got != nil {
		t.Fatalf("empty index search returned %v", got)
	}
}

func TestNSW_AddReplacesAndRemove(t *testing.T) {
	idx := NewNSW(2)
	idx.Add("x", []float32{1, 0}, nil)
	idx.Add("x", []float32{0, 1}, nil) // replace
	if idx.Len() != 1 {
		t.Fatalf("Len = %d, want 1 after replace", idx.Len())
	}
	if h := idx.Search([]float32{0, 1}, 1); len(h) != 1 || h[0].Score < 0.99 {
		t.Fatalf("replace did not take effect: %+v", h)
	}
	idx.Remove("x")
	if idx.Len() != 0 {
		t.Fatalf("Len = %d, want 0 after remove", idx.Len())
	}
	if h := idx.Search([]float32{0, 1}, 1); len(h) != 0 {
		t.Fatalf("search after remove returned %d", len(h))
	}
	idx.Remove("x") // idempotent
}

func TestNSW_DimMismatchAndNonFiniteIgnored(t *testing.T) {
	idx := NewNSW(3)
	idx.Add("short", []float32{1, 0}, nil)                     // wrong dim
	idx.Add("nan", []float32{1, float32(math.NaN()), 0}, nil)  // NaN
	idx.Add("inf", []float32{1, float32(math.Inf(1)), 0}, nil) // Inf
	if idx.Len() != 0 {
		t.Fatalf("bad vectors should be dropped, Len = %d", idx.Len())
	}
	idx.Add("ok", normalize([]float32{1, 1, 1}), nil)
	if idx.Len() != 1 {
		t.Fatalf("good vector should be indexed, Len = %d", idx.Len())
	}
	// a mismatched QUERY must miss, not panic.
	if got := idx.Search([]float32{1, 0}, 1); got != nil {
		t.Fatalf("mismatched-dim query should return nil, got %v", got)
	}
}

// --- measured recall (the headline quality test) -----------------------------

func TestNSW_RecallVsBrute_RandomAndClustered(t *testing.T) {
	const dim, n, nq, k = 64, 3000, 400, 10
	r := newSeededRand(1)

	cases := []struct {
		name    string
		gen     func() []float32
		minTop1 float64 // floor for recall@1
		minTopK float64 // floor for recall@k
	}{
		{"random", func() []float32 { return randUnit(r, dim) }, 0.80, 0.92},
	}
	// clustered centroids (the bridge-pruning stress case)
	centroids := make([][]float32, 12)
	for i := range centroids {
		centroids[i] = randUnit(r, dim)
	}
	cases = append(cases, struct {
		name    string
		gen     func() []float32
		minTop1 float64
		minTopK float64
	}{"clustered", func() []float32 { return clusteredUnit(r, centroids, dim) }, 0.80, 0.92})

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			nsw := NewNSW(dim)
			brute := NewBrute(dim)
			for i := 0; i < n; i++ {
				v := tc.gen()
				id := fmt.Sprintf("v%d", i)
				nsw.Add(id, v, nil)
				brute.Add(id, v, nil)
			}
			queries := make([][]float32, nq)
			for i := range queries {
				queries[i] = tc.gen()
			}
			r1 := recallTopK(t, nsw, brute, queries, 1)
			rk := recallTopK(t, nsw, brute, queries, k)
			t.Logf("%s n=%d dim=%d: recall@1=%.3f recall@%d=%.3f", tc.name, n, dim, r1, k, rk)
			if r1 < tc.minTop1 {
				t.Errorf("%s recall@1=%.3f below floor %.2f", tc.name, r1, tc.minTop1)
			}
			if rk < tc.minTopK {
				t.Errorf("%s recall@%d=%.3f below floor %.2f", tc.name, k, rk, tc.minTopK)
			}
		})
	}
}

// TestNSW_RecallSurvivesTombstones is the Bug-A regression: with ~25% of nodes deleted
// but BELOW the 30% rebuild threshold (so the tombstones stay physically in the graph),
// recall must remain high — which is only true if the beam search TRAVERSES dead nodes as
// routing waypoints rather than refusing to follow their edges. If search skipped dead
// nodes' edges, the live graph would fragment and recall would collapse here.
func TestNSW_RecallSurvivesTombstones(t *testing.T) {
	const dim, n, nq, k = 48, 1000, 300, 10
	r := newSeededRand(7)
	nsw := NewNSW(dim)
	vecs := make(map[string][]float32, n)
	for i := 0; i < n; i++ {
		v := randUnit(r, dim)
		id := fmt.Sprintf("v%d", i)
		vecs[id] = v
		nsw.Add(id, v, nil)
	}
	// Delete 250/1000 = 25% (< rebuildAt 0.30 → no rebuild fires; verify that).
	for i := 0; i < 250; i++ {
		id := fmt.Sprintf("v%d", i)
		nsw.Remove(id)
		delete(vecs, id)
	}
	if nsw.dead == 0 {
		t.Fatal("expected live tombstones to remain (rebuild must NOT have fired)")
	}
	if nsw.live != 750 {
		t.Fatalf("live = %d, want 750", nsw.live)
	}
	// Ground truth = Brute over the survivors only.
	brute := NewBrute(dim)
	for id, v := range vecs {
		brute.Add(id, v, nil)
	}
	queries := make([][]float32, nq)
	for i := range queries {
		queries[i] = randUnit(r, dim)
	}
	rk := recallTopK(t, nsw, brute, queries, k)
	t.Logf("recall@%d with 25%% tombstones in-graph = %.3f", k, rk)
	if rk < 0.90 {
		t.Errorf("recall@%d=%.3f collapsed under tombstones — search likely not traversing dead waypoints", k, rk)
	}
	// And a deleted id is never returned.
	for _, q := range queries[:20] {
		for _, h := range nsw.Search(q, k) {
			if _, alive := vecs[h.ID]; !alive {
				t.Fatalf("search returned tombstoned id %q", h.ID)
			}
		}
	}
}

// --- rebuild ------------------------------------------------------------------

func TestNSW_RebuildReclaimsAndPreservesRecall(t *testing.T) {
	const dim, n = 32, 800
	r := newSeededRand(3)
	nsw := NewNSW(dim)
	vecs := make(map[string][]float32, n)
	order := make([]string, 0, n)
	for i := 0; i < n; i++ {
		v := randUnit(r, dim)
		id := fmt.Sprintf("v%d", i)
		vecs[id] = v
		order = append(order, id)
		nsw.Add(id, v, nil)
	}
	physBefore := len(nsw.nodes)
	// Remove 40% — crosses the 0.30 rebuild threshold, so a rebuild must compact the arena.
	// A rebuild resets dead→0 only at the moment it fires (the 30% mark); the removals after
	// that re-accumulate tombstones, but always BELOW threshold — so the steady-state
	// invariant is dead/(live+dead) < rebuildAt, not dead==0.
	for i := 0; i < 320; i++ {
		nsw.Remove(order[i])
		delete(vecs, order[i])
	}
	if len(nsw.nodes) >= physBefore {
		t.Fatalf("rebuild did not reclaim slots: physical %d -> %d", physBefore, len(nsw.nodes))
	}
	if nsw.live != len(vecs) {
		t.Fatalf("live = %d, want %d", nsw.live, len(vecs))
	}
	if frac := float64(nsw.dead) / float64(nsw.live+nsw.dead); frac >= nswRebuildAt {
		t.Fatalf("tombstone fraction %.3f at/above rebuild threshold %.2f — rebuild should have fired", frac, nswRebuildAt)
	}
	// Entry must be live (or -1 if empty).
	if nsw.entry < 0 || nsw.nodes[nsw.entry].dead {
		t.Fatalf("entry %d is not a live node after rebuild", nsw.entry)
	}
	// Every survivor is still findable by its own vector.
	miss := 0
	for id, v := range vecs {
		found := false
		for _, h := range nsw.Search(v, 5) {
			if h.ID == id {
				found = true
				break
			}
		}
		if !found {
			miss++
		}
	}
	if frac := float64(miss) / float64(len(vecs)); frac > 0.05 {
		t.Errorf("%.1f%% of survivors not self-findable after rebuild", frac*100)
	}
}

// --- cap / LRU parity with Brute ---------------------------------------------

func nswHas(n *NSW, id string) bool {
	n.mu.RLock()
	defer n.mu.RUnlock()
	_, ok := n.pos[id]
	return ok
}

func TestNSWCapEvictsLRU(t *testing.T) {
	n := NewNSWCapped(4, 2)
	n.Add("a", unit(1), nil)
	n.Add("b", unit(1), nil)
	if n.Len() != 2 {
		t.Fatalf("len = %d, want 2", n.Len())
	}
	n.Add("c", unit(1), nil) // over cap: evict the LRU (a)
	if n.Len() != 2 {
		t.Fatalf("len after eviction = %d, want 2 (cap)", n.Len())
	}
	if nswHas(n, "a") {
		t.Error("a (least-recently-written) should have been evicted")
	}
	if !nswHas(n, "b") || !nswHas(n, "c") {
		t.Error("b and c should remain live")
	}
}

func TestNSWCapRefreshOnReStore(t *testing.T) {
	n := NewNSWCapped(4, 2)
	n.Add("a", unit(1), nil)
	n.Add("b", unit(1), nil)
	n.Add("a", unit(2), nil) // refresh a (b is now LRU)
	n.Add("c", unit(1), nil) // evicts b, not a
	if !nswHas(n, "a") {
		t.Error("a was refreshed and must survive")
	}
	if nswHas(n, "b") {
		t.Error("b (now LRU) should have been evicted")
	}
	if !nswHas(n, "c") {
		t.Error("c should be present")
	}
	if n.Len() != 2 {
		t.Fatalf("len = %d, want 2", n.Len())
	}
}

func TestNSWUncappedNeverEvicts(t *testing.T) {
	n := NewNSW(4)
	for i := 0; i < 100; i++ {
		n.Add(fmt.Sprintf("k%d", i), unit(1), nil)
	}
	if n.Len() != 100 {
		t.Errorf("uncapped index len = %d, want 100", n.Len())
	}
}

// --- determinism --------------------------------------------------------------

func TestNSW_DeterministicGivenInsertOrder(t *testing.T) {
	const dim, n = 32, 500
	build := func() *NSW {
		r := newSeededRand(42)
		idx := NewNSW(dim)
		for i := 0; i < n; i++ {
			idx.Add(fmt.Sprintf("v%d", i), randUnit(r, dim), nil)
		}
		return idx
	}
	a, b := build(), build()
	rq := newSeededRand(99)
	for i := 0; i < 50; i++ {
		q := randUnit(rq, dim)
		ha, hb := a.Search(q, 10), b.Search(q, 10)
		if len(ha) != len(hb) {
			t.Fatalf("query %d: result lengths differ %d vs %d", i, len(ha), len(hb))
		}
		for j := range ha {
			if ha[j].ID != hb[j].ID || ha[j].Score != hb[j].Score {
				t.Fatalf("query %d pos %d: %v != %v (NSW not deterministic given insert order)", i, j, ha[j], hb[j])
			}
		}
	}
}

// --- concurrency (-race) ------------------------------------------------------

func TestNSW_ConcurrentAddSearchRemove(t *testing.T) {
	const dim = 32
	idx := NewNSWCapped(dim, 2000)
	r := newSeededRand(5)
	// seed
	for i := 0; i < 500; i++ {
		idx.Add(fmt.Sprintf("s%d", i), randUnit(r, dim), nil)
	}
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			lr := newSeededRand(uint64(100 + g))
			for i := 0; i < 300; i++ {
				switch i % 4 {
				case 0, 1:
					idx.Search(randUnit(lr, dim), 10)
				case 2:
					idx.Add(fmt.Sprintf("g%d-%d", g, i), randUnit(lr, dim), map[string]string{"g": fmt.Sprint(g)})
				case 3:
					idx.Remove(fmt.Sprintf("g%d-%d", g, i-1))
				}
			}
		}(g)
	}
	wg.Wait()
	// must not have exceeded the cap and must still answer.
	if idx.Len() > 2000 {
		t.Fatalf("live %d exceeded cap 2000", idx.Len())
	}
	_ = idx.Search(randUnit(r, dim), 10)
}

func TestNSW_ImplementsVectorIndex(t *testing.T) {
	var _ VectorIndex = NewNSW(8)
	var _ VectorIndex = NewNSWCapped(8, 10)
}
