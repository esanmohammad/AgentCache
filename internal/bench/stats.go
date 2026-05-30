package bench

import "math"

// WilsonInterval returns the Wilson score confidence interval [lo, hi] for a
// binomial proportion: successes out of n trials at confidence level z (z=1.96
// for 95%). It is the honest way to report a rate from a SMALL sample — e.g. a
// live false-positive rate of 0/12 is not "0% FP" but [0%, 24.7%] at 95%. The
// Wilson interval stays within [0,1] and behaves well at the boundaries (0 and n
// successes), unlike the normal approximation.
//
// n<=0 returns [0,1] (no evidence). Returned bounds are clamped to [0,1].
func WilsonInterval(successes, n int, z float64) (lo, hi float64) {
	if n <= 0 {
		return 0, 1
	}
	if z <= 0 {
		z = 1.96
	}
	nf := float64(n)
	phat := float64(successes) / nf
	z2 := z * z
	denom := 1 + z2/nf
	center := (phat + z2/(2*nf)) / denom
	margin := (z * math.Sqrt(phat*(1-phat)/nf+z2/(4*nf*nf))) / denom
	lo, hi = center-margin, center+margin
	if lo < 0 {
		lo = 0
	}
	if hi > 1 {
		hi = 1
	}
	return lo, hi
}
