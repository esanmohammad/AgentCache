//go:build onnx

// ONNX MiniLM embedder (PLAN_V2 M14, ruling R1). Compiled ONLY with -tags onnx:
// it needs cgo, the onnxruntime shared library (set ORT_DYLIB_PATH or rely on the
// platform default), and a sentence-transformers all-MiniLM-L6-v2 ONNX model with
// a sibling vocab.txt. The default `go build ./...` excludes this file and ships
// the lexical bag baseline, so the single static binary is preserved.
//
// VALIDATED 2026-06-02 against onnxruntime_go v1.30.1 + a real all-MiniLM-L6-v2
// model on arm64 macOS: the structure (tokenize -> int64 tensors -> session.Run ->
// masked mean-pool -> L2-normalize) runs end-to-end and the embeddings recall the
// reworded gold corpus's disjoint-vocab paraphrases (see internal/bench
// TestRewordedMeasuredRecall and bench/README.md §"Measured ONNX run"). CI still
// compiles this tag but does not run inference (no native lib/model provisioned
// there), so re-validate the model's input/output names if you swap the model.
//
//	go get github.com/yalue/onnxruntime_go
//	# install libonnxruntime; export ORT_DYLIB_PATH=/path/to/libonnxruntime.{so,dylib}
//	# fetch a MiniLM model.onnx + sibling vocab.txt; point embedder.path at it
//	go build -tags onnx ./...

package embed

import (
	"fmt"
	"os"
	"path/filepath"
	"sync"

	ort "github.com/yalue/onnxruntime_go"
)

// onnxInitOnce guards one-time onnxruntime environment initialisation per process.
var onnxInitOnce sync.Once
var onnxInitErr error

func onnxInit() error {
	onnxInitOnce.Do(func() {
		if p := os.Getenv("ORT_DYLIB_PATH"); p != "" {
			ort.SetSharedLibraryPath(p)
		}
		onnxInitErr = ort.InitializeEnvironment()
	})
	return onnxInitErr
}

// ONNXEmbedder runs all-MiniLM-L6-v2 and mean-pools the token embeddings into a
// 384-dim L2-normalized sentence vector. The ONNX session is not goroutine-safe,
// so Embed serialises calls under mu.
type ONNXEmbedder struct {
	mu      sync.Mutex
	session *ort.DynamicAdvancedSession
	tok     *wordPiece
	dim     int
	maxLen  int
}

var _ Embedder = (*ONNXEmbedder)(nil)

// newONNX builds the ONNX backend from Config. c.Path is the model file; the
// tokenizer vocab (vocab.txt) is read from the model's directory.
func newONNX(c Config) (Embedder, error) {
	if c.Path == "" {
		return nil, fmt.Errorf("embed(onnx): embedder.path (model file) is required")
	}
	if err := onnxInit(); err != nil {
		return nil, fmt.Errorf("embed(onnx): init onnxruntime: %w", err)
	}
	vocabPath := filepath.Join(filepath.Dir(c.Path), "vocab.txt")
	tok, err := loadWordPiece(vocabPath, 256)
	if err != nil {
		return nil, fmt.Errorf("embed(onnx): load tokenizer %q: %w", vocabPath, err)
	}
	// MiniLM inputs are int64 [batch, seq]; output last_hidden_state [batch, seq, 384].
	session, err := ort.NewDynamicAdvancedSession(
		c.Path,
		[]string{"input_ids", "attention_mask", "token_type_ids"},
		[]string{"last_hidden_state"},
		nil,
	)
	if err != nil {
		return nil, fmt.Errorf("embed(onnx): new session: %w", err)
	}
	dim := c.Dim
	if dim <= 0 {
		dim = 384
	}
	return &ONNXEmbedder{session: session, tok: tok, dim: dim, maxLen: 256}, nil
}

// Kind reports the ONNX backend.
func (e *ONNXEmbedder) Kind() Kind { return KindONNX }

// Dim returns the embedding dimensionality (384 for MiniLM-L6).
func (e *ONNXEmbedder) Dim() int { return e.dim }

// Embed tokenizes text, runs the model, masked-mean-pools the last hidden state,
// and L2-normalizes the result so it satisfies the cosine==dot-product index
// assumption.
func (e *ONNXEmbedder) Embed(text string) ([]float32, error) {
	ids, mask, types := e.tok.encode(text)
	seq := int64(len(ids))
	shape := ort.NewShape(1, seq)

	idsT, err := ort.NewTensor(shape, ids)
	if err != nil {
		return nil, fmt.Errorf("embed(onnx): ids tensor: %w", err)
	}
	defer idsT.Destroy()
	maskT, err := ort.NewTensor(shape, mask)
	if err != nil {
		return nil, fmt.Errorf("embed(onnx): mask tensor: %w", err)
	}
	defer maskT.Destroy()
	typesT, err := ort.NewTensor(shape, types)
	if err != nil {
		return nil, fmt.Errorf("embed(onnx): types tensor: %w", err)
	}
	defer typesT.Destroy()

	outputs := []ort.Value{nil}
	e.mu.Lock()
	err = e.session.Run([]ort.Value{idsT, maskT, typesT}, outputs)
	e.mu.Unlock()
	if err != nil {
		return nil, fmt.Errorf("embed(onnx): run: %w", err)
	}
	out, ok := outputs[0].(*ort.Tensor[float32])
	if !ok {
		return nil, fmt.Errorf("embed(onnx): unexpected output type %T", outputs[0])
	}
	defer out.Destroy()

	// last_hidden_state is [1, seq, hidden]; masked mean-pool over the seq axis,
	// then L2-normalize. The pooling is factored into a pure helper so it (the
	// deterministic core) is unit-tested without a live session — the model Run
	// above is the only step that needs the native onnxruntime library.
	return maskedMeanPool(out.GetData(), mask, int(seq), e.dim)
}

// maskedMeanPool averages the per-token hidden vectors in data (a [seq, hidden]
// row-major matrix) over the positions whose attention mask is non-zero, then
// L2-normalizes the mean so it satisfies the cosine==dot-product index
// assumption. It returns an error if data is shorter than seq*hidden. This is the
// deterministic, library-free core of Embed; keep it pure so onnx_unit_test.go
// can exercise the pooling math under -tags onnx without provisioning a model.
func maskedMeanPool(data []float32, mask []int64, seq, hidden int) ([]float32, error) {
	if len(data) < seq*hidden {
		return nil, fmt.Errorf("embed(onnx): short output %d, want >= %d", len(data), seq*hidden)
	}
	pooled := make([]float32, hidden)
	var count float32
	for t := 0; t < seq; t++ {
		if t < len(mask) && mask[t] == 0 {
			continue
		}
		count++
		base := t * hidden
		for h := 0; h < hidden; h++ {
			pooled[h] += data[base+h]
		}
	}
	if count > 0 {
		for h := range pooled {
			pooled[h] /= count
		}
	}
	normalize(pooled)
	return pooled, nil
}
