//go:build onnx

package embed

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

// These tests exercise the deterministic, library-free core of the ONNX backend —
// the WordPiece tokenizer and the masked-mean-pool — so the tagged path has real
// unit coverage even where libonnxruntime + a model are not provisioned (CI, this
// dev box). The model Run itself is the only step that needs the native library;
// everything tested here is pure Go. See R1/R4 and onnx.go.

// writeVocab writes a minimal BERT vocab.txt (line number = token id) and returns
// its path. Ids: [PAD]=0 [UNK]=1 [CLS]=2 [SEP]=3 hello=4 world=5 play=6 ##ing=7.
func writeVocab(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "vocab.txt")
	const vocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\nworld\nplay\n##ing\n"
	if err := os.WriteFile(path, []byte(vocab), 0o600); err != nil {
		t.Fatalf("write vocab: %v", err)
	}
	return path
}

func eqIDs(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestWordPieceEncode(t *testing.T) {
	tok, err := loadWordPiece(writeVocab(t), 256)
	if err != nil {
		t.Fatalf("loadWordPiece: %v", err)
	}

	cases := []struct {
		name string
		in   string
		want []int64 // [CLS]=2 ... [SEP]=3
	}{
		{"two known words", "hello world", []int64{2, 4, 5, 3}},
		{"case-insensitive", "HELLO World", []int64{2, 4, 5, 3}},
		{"greedy subword", "playing", []int64{2, 6, 7, 3}}, // play + ##ing
		{"unknown -> [UNK]", "zzz", []int64{2, 1, 3}},      // [UNK]=1
		// basicTokenize splits "hello, world" into ["hello", ",", "world"]; "," is
		// not in the vocab -> [UNK]=1. Token order is preserved.
		{"punctuation isolated", "hello, world", []int64{2, 4, 1, 5, 3}},
	}

	for _, c := range cases {
		ids, mask, types := tok.encode(c.in)
		if !eqIDs(ids, c.want) {
			t.Errorf("%s: encode(%q) ids = %v, want %v", c.name, c.in, ids, c.want)
		}
		if len(mask) != len(ids) || len(types) != len(ids) {
			t.Errorf("%s: mask/types length %d/%d != ids length %d", c.name, len(mask), len(types), len(ids))
		}
		for i := range mask {
			if mask[i] != 1 {
				t.Errorf("%s: attention_mask[%d] = %d, want 1 (no padding inside encode)", c.name, i, mask[i])
			}
			if types[i] != 0 {
				t.Errorf("%s: token_type_ids[%d] = %d, want 0 (single segment)", c.name, i, types[i])
			}
		}
	}
}

// TestWordPieceTruncation: encode must respect maxLen including the [CLS]/[SEP]
// markers, so a long input cannot blow past the model's max sequence length.
func TestWordPieceTruncation(t *testing.T) {
	tok, err := loadWordPiece(writeVocab(t), 3) // room for [CLS] + 1 token + [SEP]
	if err != nil {
		t.Fatalf("loadWordPiece: %v", err)
	}
	ids, _, _ := tok.encode("hello world play")
	want := []int64{2, 4, 3} // [CLS] hello [SEP]
	if !eqIDs(ids, want) {
		t.Errorf("truncated encode = %v, want %v (maxLen=3)", ids, want)
	}
}

// TestLoadWordPieceMissingMarker: a vocab without a required special token fails
// loud rather than producing a tokenizer that silently mis-ids [CLS]/[SEP]/[UNK].
func TestLoadWordPieceMissingMarker(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "vocab.txt")
	if err := os.WriteFile(path, []byte("hello\nworld\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := loadWordPiece(path, 16); err == nil {
		t.Error("loadWordPiece on a vocab missing [CLS]/[SEP]/[UNK]: want an error, got nil")
	}
}

func TestMaskedMeanPool(t *testing.T) {
	// seq=3, hidden=2; the middle token is masked out (mask=0) so it must NOT
	// contribute. Mean of rows 0 and 2 = ([1,1]+[5,5])/2 = [3,3]; after L2-normalize
	// that is [1/√2, 1/√2].
	data := []float32{
		1, 1, // t0 (mask 1)
		9, 9, // t1 (mask 0 -> excluded)
		5, 5, // t2 (mask 1)
	}
	mask := []int64{1, 0, 1}
	got, err := maskedMeanPool(data, mask, 3, 2)
	if err != nil {
		t.Fatalf("maskedMeanPool: %v", err)
	}
	inv := float32(1.0 / math.Sqrt2)
	for i, want := range []float32{inv, inv} {
		if d := got[i] - want; d < -1e-6 || d > 1e-6 {
			t.Errorf("pooled[%d] = %v, want %v (masked token must be excluded)", i, got[i], want)
		}
	}
	// Result is unit-norm (cosine==dot-product index assumption).
	var n float64
	for _, x := range got {
		n += float64(x) * float64(x)
	}
	if d := n - 1.0; d < -1e-6 || d > 1e-6 {
		t.Errorf("pooled |v|^2 = %v, want 1", n)
	}
}

// TestMaskedMeanPoolShortOutput: a model output shorter than seq*hidden is a hard
// error, never a silently truncated vector.
func TestMaskedMeanPoolShortOutput(t *testing.T) {
	if _, err := maskedMeanPool([]float32{1, 2, 3}, []int64{1, 1}, 2, 2); err == nil {
		t.Error("maskedMeanPool with short data: want an error, got nil")
	}
}
