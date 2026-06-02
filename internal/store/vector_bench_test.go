package store

import (
	"fmt"
	"testing"
)

// BenchmarkVectorSearch measures Search latency for Brute (O(n) scan) vs NSW (O(ef·deg)
// graph walk) across corpus sizes, at a realistic embedding dimension. It is how the
// Tier-2 crossover — the corpus size beyond which NSW's near-constant search beats Brute's
// linear scan — is MEASURED rather than asserted. Run:
//
//	go test ./internal/store/ -run='^$' -bench=BenchmarkVectorSearch -benchmem
//
// Brute parallelizes across cores (RLock), so the crossover is in aggregate throughput,
// not just single-query latency; NSW also searches under RLock, so this is apples-to-apples.
func BenchmarkVectorSearch(b *testing.B) {
	const dim, k = 384, 10
	sizes := []int{1000, 5000, 20000, 100000}

	for _, n := range sizes {
		r := newSeededRand(uint64(n))
		vecs := make([][]float32, n)
		for i := range vecs {
			vecs[i] = randUnit(r, dim)
		}
		// shared queries so both indexes are measured on the same inputs
		qs := make([][]float32, 256)
		for i := range qs {
			qs[i] = randUnit(r, dim)
		}

		build := func(idx VectorIndex) VectorIndex {
			for i, v := range vecs {
				idx.Add(fmt.Sprintf("v%d", i), v, nil)
			}
			return idx
		}

		brute := build(NewBrute(dim))
		nsw := build(NewNSW(dim))

		b.Run(fmt.Sprintf("brute/n=%d", n), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				_ = brute.Search(qs[i%len(qs)], k)
			}
		})
		b.Run(fmt.Sprintf("nsw/n=%d", n), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				_ = nsw.Search(qs[i%len(qs)], k)
			}
		})
	}
}

// BenchmarkVectorAdd measures insert cost (NSW pays graph-construction cost Brute does not).
func BenchmarkVectorAdd(b *testing.B) {
	const dim = 384
	r := newSeededRand(1)
	vecs := make([][]float32, 20000)
	for i := range vecs {
		vecs[i] = randUnit(r, dim)
	}
	b.Run("brute", func(b *testing.B) {
		idx := NewBrute(dim)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			idx.Add(fmt.Sprintf("v%d", i%len(vecs)), vecs[i%len(vecs)], nil)
		}
	})
	b.Run("nsw", func(b *testing.B) {
		idx := NewNSW(dim)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			idx.Add(fmt.Sprintf("v%d", i%len(vecs)), vecs[i%len(vecs)], nil)
		}
	})
}
