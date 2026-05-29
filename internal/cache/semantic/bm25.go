package semantic

import (
	"math"
	"sort"
	"sync"
)

// BM25 is an in-process Okapi BM25 lexical index (PLAN.md §7.4 step 2). It is
// the lexical complement to the embedding index: where embeddings capture rough
// meaning, BM25's IDF weighting and length normalization reward rare,
// discriminating terms that a bag-of-words embedding can miss. Tokens are
// supplied by the caller (tokenizer-agnostic). Safe for concurrent use.
type BM25 struct {
	mu       sync.RWMutex
	k1, b    float64
	postings map[string]map[string]int // term -> docID -> term frequency
	docLen   map[string]int            // docID -> token count
	totalLen int
}

// NewBM25 returns an index with the standard k1=1.2, b=0.75 parameters.
func NewBM25() *BM25 {
	return &BM25{
		k1:       1.2,
		b:        0.75,
		postings: make(map[string]map[string]int),
		docLen:   make(map[string]int),
	}
}

// Add indexes (or replaces) the document id with the given tokens.
func (m *BM25) Add(id string, tokens []string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.docLen[id]; ok {
		m.removeLocked(id)
	}
	tf := make(map[string]int, len(tokens))
	for _, t := range tokens {
		tf[t]++
	}
	for t, f := range tf {
		p := m.postings[t]
		if p == nil {
			p = make(map[string]int)
			m.postings[t] = p
		}
		p[id] = f
	}
	m.docLen[id] = len(tokens)
	m.totalLen += len(tokens)
}

// Remove deletes id from the index.
func (m *BM25) Remove(id string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.removeLocked(id)
}

func (m *BM25) removeLocked(id string) {
	l, ok := m.docLen[id]
	if !ok {
		return
	}
	m.totalLen -= l
	delete(m.docLen, id)
	for t, p := range m.postings {
		if _, ok := p[id]; ok {
			delete(p, id)
			if len(p) == 0 {
				delete(m.postings, t)
			}
		}
	}
}

// Len reports the number of indexed documents.
func (m *BM25) Len() int {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return len(m.docLen)
}

// Search returns the top-k documents by BM25 score for the query tokens,
// highest first. Duplicate query terms are scored once (the query is treated as
// a set, appropriate for short prompts).
func (m *BM25) Search(query []string, k int) []Scored {
	m.mu.RLock()
	defer m.mu.RUnlock()

	n := len(m.docLen)
	if n == 0 || k <= 0 {
		return nil
	}
	avgdl := float64(m.totalLen) / float64(n)

	scores := make(map[string]float64)
	seen := make(map[string]bool, len(query))
	for _, t := range query {
		if seen[t] {
			continue
		}
		seen[t] = true
		p := m.postings[t]
		if p == nil {
			continue
		}
		df := len(p)
		// Lucene-style BM25 IDF: always >= 0.
		idf := math.Log(1 + (float64(n)-float64(df)+0.5)/(float64(df)+0.5))
		for id, f := range p {
			ff := float64(f)
			denom := ff + m.k1*(1-m.b+m.b*float64(m.docLen[id])/avgdl)
			scores[id] += idf * (ff * (m.k1 + 1)) / denom
		}
	}

	out := make([]Scored, 0, len(scores))
	for id, s := range scores {
		out = append(out, Scored{ID: id, Score: s})
	}
	sortScored(out)
	if len(out) > k {
		out = out[:k]
	}
	return out
}

// sortScored orders by score desc, then id asc (deterministic tie-break).
func sortScored(s []Scored) {
	sort.Slice(s, func(i, j int) bool {
		if s[i].Score != s[j].Score {
			return s[i].Score > s[j].Score
		}
		return s[i].ID < s[j].ID
	})
}
