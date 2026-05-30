package bench

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

// gold.go provides a human-gold false-positive path for the live benchmark (M21).
// The live "0% FP" headline is otherwise an LLM judge's verdict on token-shuffle
// "paraphrases" that are exact dupes in disguise — circular. The gold path breaks
// that circularity: an operator exports the cache HITS a live run served, a HUMAN
// labels each (was serving this cached answer correct for this query? yes/no), and
// ScoreGold reports the false-positive rate straight from those human labels with
// a Wilson 95% CI — zero LLM judge calls, no tautology.
//
// The file is JSONL: one GoldLabel per line.

// GoldLabel is one human-judged cache hit: for Query, the cache served Served,
// and a human decided whether that was Correct (an acceptable answer for the
// query). Correct=false is a false positive.
type GoldLabel struct {
	Query   string `json:"query"`
	Served  string `json:"served"`
	Correct bool   `json:"correct"`
}

// LoadGold reads a JSONL gold file (one GoldLabel per line; blank lines and lines
// beginning with '#' are ignored). It errors on a malformed line so a typo in the
// gold set can't silently understate the FP rate.
func LoadGold(path string) ([]GoldLabel, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("bench: open gold file: %w", err)
	}
	defer f.Close()
	var labels []GoldLabel
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	line := 0
	for sc.Scan() {
		line++
		text := strings.TrimSpace(sc.Text())
		if text == "" || strings.HasPrefix(text, "#") {
			continue
		}
		var g GoldLabel
		if err := json.Unmarshal([]byte(text), &g); err != nil {
			return nil, fmt.Errorf("bench: gold line %d: %w", line, err)
		}
		labels = append(labels, g)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("bench: read gold file: %w", err)
	}
	return labels, nil
}

// GoldScore is the human-gold false-positive result with a Wilson 95% CI.
type GoldScore struct {
	N          int     // number of human-judged hits
	FalsePos   int     // hits a human marked incorrect
	FPRate     float64 // FalsePos / N
	FPLo, FPHi float64 // Wilson 95% CI bounds on the FP rate
}

// ScoreGold tallies the false-positive rate from human labels with a Wilson 95%
// CI. With no labels it reports N=0 and the vacuous [0,1] interval.
func ScoreGold(labels []GoldLabel) GoldScore {
	s := GoldScore{N: len(labels)}
	for _, g := range labels {
		if !g.Correct {
			s.FalsePos++
		}
	}
	if s.N > 0 {
		s.FPRate = float64(s.FalsePos) / float64(s.N)
	}
	s.FPLo, s.FPHi = WilsonInterval(s.FalsePos, s.N, 1.96)
	return s
}
