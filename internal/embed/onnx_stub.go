//go:build !onnx

package embed

import "fmt"

// newONNX is the default-build stub: the ONNX backend is compiled only under
// -tags onnx (cgo + the onnxruntime shared library + a MiniLM model file). When
// a config selects provider=onnx without that build, fail loud rather than
// silently falling back to the lexical bag baseline.
func newONNX(_ Config) (Embedder, error) {
	return nil, fmt.Errorf("embed: provider=onnx requires building with -tags onnx " +
		"(cgo + onnxruntime shared lib + a MiniLM model); the default static binary " +
		"ships the lexical bag baseline — see internal/embed/SPIKE.md")
}
