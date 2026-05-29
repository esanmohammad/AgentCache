package shadow

import (
	"math"
	"math/rand"
	"sort"
	"testing"
)

func zzBruteForce(samples []Sample, target float64, minSupport int) (float64, bool) {
	if minSupport <= 0 {
		minSupport = 1
	}
	if len(samples) == 0 {
		return 1.0, false
	}
	seen := map[float64]bool{}
	var cs []float64
	for _, s := range samples {
		if !seen[s.Similarity] {
			seen[s.Similarity] = true
			cs = append(cs, s.Similarity)
		}
	}
	sort.Float64s(cs)
	for _, c := range cs {
		n, m := 0, 0
		for _, s := range samples {
			if s.Similarity >= c {
				n++
				if s.Match {
					m++
				}
			}
		}
		if n < minSupport {
			continue
		}
		var rate float64
		if n > 0 {
			rate = float64(m) / float64(n)
		}
		if rate >= target {
			return c, true
		}
	}
	return 1.0, false
}

func TestZZOracleFuzz(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	for iter := 0; iter < 300000; iter++ {
		n := rng.Intn(12)
		samples := make([]Sample, n)
		for i := range samples {
			samples[i] = Sample{
				Similarity: float64(rng.Intn(5)) / 4.0,
				Match:      rng.Intn(2) == 0,
			}
		}
		target := []float64{-1, 0, 0.3, 0.5, 0.75, 0.995, 1.0}[rng.Intn(7)]
		ms := rng.Intn(6) - 1
		gT, gOK := LearnThreshold(samples, target, ms)
		wT, wOK := zzBruteForce(samples, target, ms)
		if gOK != wOK || (gOK && math.Abs(gT-wT) > 1e-12) {
			t.Fatalf("iter %d mismatch: samples=%v target=%v ms=%d => got(%v,%v) want(%v,%v)",
				iter, samples, target, ms, gT, gOK, wT, wOK)
		}
	}
}
