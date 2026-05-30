//go:build onnx

package embed

import (
	"bufio"
	"fmt"
	"os"
	"strings"
	"unicode"
)

// wordPiece is a minimal BERT WordPiece tokenizer (uncased) for MiniLM. It reads
// a vocab.txt (one token per line, line number = id) and produces the int64
// input_ids / attention_mask / token_type_ids tensors MiniLM expects, wrapped in
// [CLS] ... [SEP]. The algorithm is the standard one: lowercase + basic
// whitespace/punctuation split, then greedy longest-match-first subword lookup
// with "##" continuation, emitting [UNK] for an unmatchable token.
type wordPiece struct {
	vocab  map[string]int64
	cls    int64
	sep    int64
	unk    int64
	maxLen int
}

func loadWordPiece(path string, maxLen int) (*wordPiece, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	vocab := make(map[string]int64, 30522)
	sc := bufio.NewScanner(f)
	var i int64
	for sc.Scan() {
		vocab[strings.TrimSpace(sc.Text())] = i
		i++
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	lookup := func(tok string) (int64, error) {
		id, ok := vocab[tok]
		if !ok {
			return 0, fmt.Errorf("vocab missing required token %q", tok)
		}
		return id, nil
	}
	cls, err := lookup("[CLS]")
	if err != nil {
		return nil, err
	}
	sep, err := lookup("[SEP]")
	if err != nil {
		return nil, err
	}
	unk, err := lookup("[UNK]")
	if err != nil {
		return nil, err
	}
	if maxLen <= 0 {
		maxLen = 256
	}
	return &wordPiece{vocab: vocab, cls: cls, sep: sep, unk: unk, maxLen: maxLen}, nil
}

// encode returns input_ids, attention_mask, token_type_ids for text, truncated
// to maxLen (including the [CLS]/[SEP] markers).
func (w *wordPiece) encode(text string) (ids, mask, types []int64) {
	ids = append(ids, w.cls)
	for _, basic := range basicTokenize(text) {
		for _, piece := range w.wordpiece(basic) {
			if len(ids) >= w.maxLen-1 {
				break
			}
			ids = append(ids, piece)
		}
	}
	ids = append(ids, w.sep)
	mask = make([]int64, len(ids))
	types = make([]int64, len(ids))
	for i := range mask {
		mask[i] = 1
	}
	return ids, mask, types
}

// basicTokenize lowercases, splits on whitespace, and isolates punctuation runes
// into their own tokens (BERT BasicTokenizer behaviour, minus accent stripping).
func basicTokenize(text string) []string {
	var out []string
	var cur strings.Builder
	flush := func() {
		if cur.Len() > 0 {
			out = append(out, cur.String())
			cur.Reset()
		}
	}
	for _, r := range strings.ToLower(text) {
		switch {
		case unicode.IsSpace(r):
			flush()
		case unicode.IsPunct(r) || unicode.IsSymbol(r):
			flush()
			out = append(out, string(r))
		default:
			cur.WriteRune(r)
		}
	}
	flush()
	return out
}

// wordpiece greedily splits one basic token into the longest matching subwords,
// returning [UNK]'s id if no split is possible.
func (w *wordPiece) wordpiece(token string) []int64 {
	runes := []rune(token)
	var ids []int64
	start := 0
	for start < len(runes) {
		end := len(runes)
		var curID int64 = -1
		for end > start {
			sub := string(runes[start:end])
			if start > 0 {
				sub = "##" + sub
			}
			if id, ok := w.vocab[sub]; ok {
				curID = id
				break
			}
			end--
		}
		if curID < 0 {
			return []int64{w.unk}
		}
		ids = append(ids, curID)
		start = end
	}
	return ids
}
