package semantic

// negation.go is a default-off SAFETY veto for the semantic serve gate (PLAN_V2
// M14). A lexical embedder treats an inserted "not" as near-zero distance, so a
// high-cosine match can be the semantic OPPOSITE of the query ("approve" vs
// "deny", "safe" vs "not safe"). When enabled, the guard turns such a hit into a
// MISS — it can only ever forward, never serve more, so it preserves
// fail-toward-forwarding.
//
// It compares the polarity tokens (negation words + antonym words) present on
// each side: if those sets differ, the requests disagree on polarity and the
// cached answer must not be served. The bag/BM25 tokenizer lowercases and splits
// on non-alphanumerics, so these tokens match the same stream.

// polarityVocab is the set of tokens whose presence/absence flips meaning.
var polarityVocab = func() map[string]bool {
	words := []string{
		// negation / scope
		"not", "no", "never", "without", "cannot", "none", "nor", "neither", "nothing",
		// common antonym pairs (each word listed independently; a set difference
		// across the pair signals an inverted request)
		"enable", "disable",
		"allow", "deny",
		"approve", "reject",
		"accept", "refuse",
		"grant", "revoke",
		"include", "exclude",
		"start", "stop",
		"open", "close",
		"true", "false",
		"valid", "invalid",
		"safe", "unsafe",
		"on", "off",
		"add", "remove",
		"increase", "decrease",
	}
	m := make(map[string]bool, len(words))
	for _, w := range words {
		m[w] = true
	}
	return m
}()

// polaritySet returns the subset of toks that are polarity tokens.
func polaritySet(toks []string) map[string]bool {
	out := map[string]bool{}
	for _, t := range toks {
		if polarityVocab[t] {
			out[t] = true
		}
	}
	return out
}

// negationMismatch reports whether the query and candidate token streams differ
// in their polarity tokens (an inverted request). True => do NOT serve.
func negationMismatch(query, candidate []string) bool {
	q := polaritySet(query)
	c := polaritySet(candidate)
	if len(q) != len(c) {
		return true
	}
	for k := range q {
		if !c[k] {
			return true
		}
	}
	return false
}
