
# Embedder spike verdict — ONNX MiniLM (PLAN.md §9, risk #1)

**Question (deferred from M0):** can we run `all-MiniLM-L6-v2` for embeddings
inside a single static Go binary, or do we need a sidecar?

**Verdict: feasible in-process, but NOT as a pure-static binary.** A real
MiniLM embedder in Go requires:

1. **ONNX runtime** via cgo bindings (`github.com/yalue/onnxruntime_go`), which
   loads a platform-specific `onnxruntime` shared library at runtime. This means
   `CGO_ENABLED=1` and shipping/locating `libonnxruntime.{so,dylib,dll}` — so the
   artifact is a single *process*, but not a single self-contained static file.
2. A **WordPiece/BERT tokenizer** (e.g. `daulet/tokenizers`, also cgo) — MiniLM
   needs the same tokenization as training; a naive whitespace split degrades
   quality.
3. The **model file** (`model.onnx`, ~80–90 MB) + `tokenizer.json`, fetched out
   of band and pointed at via `embedder.path` in config.

**Decision:**
- Keep the `Embedder` interface as the seam. Default build stays **dependency-
  free** using `BagEmbedder` (feature-hashing baseline; real lexical-similarity
  gradient, good enough to build and gate the semantic tier).
- The ONNX backend is an **opt-in** that adds cgo + a bundled runtime + model.
  When added it should live behind a build tag (e.g. `//go:build onnx`) so the
  default `go build ./...` stays pure-Go and portable.
- **Sidecar is the fallback** if cgo/runtime distribution proves painful in the
  target deployment: a tiny embedding microservice over HTTP/gRPC, with an
  `Embedder` impl that calls it. This trades the single-process story for
  zero-cgo portability.

**Recommendation:** ship BagEmbedder now; add the ONNX backend behind a build
tag when a deployment actually needs semantic (not lexical) matching, and only
reach for the sidecar if static-binary portability is a hard requirement on a
platform where the runtime can't be bundled.

The rest of the semantic tier (vector index, namespacing, confidence gating)
is embedder-agnostic and already complete, so swapping `BagEmbedder` for an
ONNX-backed `Embedder` is a one-line change in `cmd/proxy/main.go`.
