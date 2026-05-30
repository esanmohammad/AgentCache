package provider

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// defaultGeminiUpstream is the Google Generative Language API base URL used when
// NewGemini is given an empty upstream.
const defaultGeminiUpstream = "https://generativelanguage.googleapis.com"

// GeminiAdapter is an Adapter for the Google Gemini wire protocol
// (POST /v1beta/models/{model}:generateContent and :streamGenerateContent). It
// translates the Gemini GenerateContent JSON schema to and from the canonical
// model. See PLAN.md §5.4.
type GeminiAdapter struct {
	upstream string
}

// NewGemini returns a Gemini adapter targeting upstream. An empty upstream
// defaults to https://generativelanguage.googleapis.com.
func NewGemini(upstream string) *GeminiAdapter {
	if upstream == "" {
		upstream = defaultGeminiUpstream
	}
	return &GeminiAdapter{upstream: upstream}
}

var _ Adapter = (*GeminiAdapter)(nil)

// Name returns the Gemini provider constant.
func (a *GeminiAdapter) Name() Provider { return Gemini }

// Routes returns the single wildcard route this adapter claims. Gemini encodes
// the model and the streaming action in the URL path, so the proxy forwards the
// full path verbatim and disambiguates via ModelFromPath and the ":action"
// suffix. The "*" is a chi catch-all.
func (a *GeminiAdapter) Routes() []Route {
	return []Route{{Method: "POST", Path: "/v1beta/models/*"}}
}

// Upstream returns the configured upstream base URL.
func (a *GeminiAdapter) Upstream() string { return a.upstream }

// CachedContentsURL is the explicit-cache resource endpoint for this upstream
// (M23): the /v1beta/cachedContents collection the manager POSTs to.
func (a *GeminiAdapter) CachedContentsURL() string {
	return strings.TrimRight(a.upstream, "/") + "/v1beta/cachedContents"
}

// ModelFromPath extracts the model name from a Gemini request URL path. The
// model is the segment after the final "/models/", with everything from the
// first ":" (the action, e.g. ":generateContent") onward stripped. This is
// critical for cache-key correctness: two different models must never share a
// key. Returns "" when the path is not parseable.
//
// Examples:
//
//	/v1beta/models/gemini-3-flash:generateContent       -> "gemini-3-flash"
//	/v1beta/models/gemini-3.1-pro:streamGenerateContent -> "gemini-3.1-pro"
//	/v1beta/models/gemini-3-flash                        -> "gemini-3-flash"
func (a *GeminiAdapter) ModelFromPath(path string) string {
	const marker = "/models/"
	i := strings.LastIndex(path, marker)
	if i < 0 {
		return ""
	}
	seg := path[i+len(marker):]
	// Strip the action suffix (":generateContent", ":streamGenerateContent", ...).
	if c := strings.IndexByte(seg, ':'); c >= 0 {
		seg = seg[:c]
	}
	// A trailing slash or query is not expected on this segment, but guard anyway.
	if s := strings.IndexAny(seg, "/?"); s >= 0 {
		seg = seg[:s]
	}
	return seg
}

// StreamKind classifies a Gemini request URL (provider.StreamPath). Gemini,
// unlike the OpenAI/Anthropic wires, signals streaming via the URL action rather
// than a "stream" body field. The :streamGenerateContent action streams; it
// emits Server-Sent Events only when ?alt=sse is set and otherwise returns a
// top-level JSON array. AgentCache's capture/replay lane reproduces SSE, so a
// non-SSE (array) stream reports isStream=true, isSSE=false and the proxy passes
// it through uncached rather than replay it with the wrong framing. The match is
// on the action segment after the model, so a model literally containing
// "streamGenerateContent" elsewhere cannot trigger a false positive.
func (a *GeminiAdapter) StreamKind(path, rawQuery string) (isStream, isSSE bool) {
	const marker = "/models/"
	i := strings.LastIndex(path, marker)
	if i < 0 {
		return false, false
	}
	seg := path[i+len(marker):]
	// Defensive: a query may ride on the path segment; strip it before the action.
	if q := strings.IndexByte(seg, '?'); q >= 0 {
		seg = seg[:q]
	}
	c := strings.IndexByte(seg, ':')
	if c < 0 || seg[c+1:] != "streamGenerateContent" {
		return false, false
	}
	if v, err := url.ParseQuery(rawQuery); err == nil && v.Get("alt") == "sse" {
		return true, true
	}
	return true, false
}

// ---- wire types (shared parts) ----

type gemFunctionCall struct {
	Name string          `json:"name"`
	Args json.RawMessage `json:"args,omitempty"`
}

type gemFunctionResponse struct {
	Name     string          `json:"name"`
	Response json.RawMessage `json:"response,omitempty"`
}

// gemPart is a single content part. Only one of the fields is populated per part
// in well-formed Gemini payloads.
type gemPart struct {
	Text             string               `json:"text,omitempty"`
	FunctionCall     *gemFunctionCall     `json:"functionCall,omitempty"`
	FunctionResponse *gemFunctionResponse `json:"functionResponse,omitempty"`
	Thought          bool                 `json:"thought,omitempty"`
}

type gemContent struct {
	Role  string    `json:"role,omitempty"`
	Parts []gemPart `json:"parts,omitempty"`
}

// ---- wire types (request) ----

type gemFunctionDeclaration struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

type gemReqTool struct {
	FunctionDeclarations []gemFunctionDeclaration `json:"functionDeclarations,omitempty"`
}

type gemGenerationConfig struct {
	Temperature     *float64 `json:"temperature,omitempty"`
	TopP            *float64 `json:"topP,omitempty"`
	MaxOutputTokens *int     `json:"maxOutputTokens,omitempty"`
	StopSequences   []string `json:"stopSequences,omitempty"`
}

type gemRequest struct {
	Contents          []gemContent         `json:"contents,omitempty"`
	SystemInstruction *gemContent          `json:"systemInstruction,omitempty"`
	Tools             []gemReqTool         `json:"tools,omitempty"`
	GenerationConfig  *gemGenerationConfig `json:"generationConfig,omitempty"`
	// CachedContent references an explicit cachedContents resource (M23). When set,
	// the server prepends the cached systemInstruction/tools/contents, so the request
	// must NOT also resend them. Round-tripped so a client that already uses explicit
	// caching is passed through untouched.
	CachedContent string `json:"cachedContent,omitempty"`
}

// The body POSTed to /v1beta/cachedContents to create an explicit cache resource
// (M23) is built field-by-field as a map in BuildCachedContent (so the cached
// systemInstruction/tools are carried VERBATIM, never re-serialized through a
// lossy struct). Its shape is {model, systemInstruction?, tools?, ttl}: the proxy
// caches only the stable, high-value prefix — system instruction + tool
// declarations — never the per-request contents.

// ParseRequest decodes a Gemini generateContent request body into a
// CanonicalRequest. systemInstruction.parts text becomes System; contents[]
// become Messages (role "model" -> assistant, "user" -> user); functionCall and
// functionResponse parts become tool_use / tool_result blocks; tools'
// functionDeclarations become Tools; generationConfig maps to Params.
//
// The model is NOT in the body (it lives in the URL); Model is left empty for
// the proxy to set via ModelFromPath. Params.Stream is left false: streaming is
// signaled by the URL action (:streamGenerateContent), not the body. The
// original body is preserved in Raw.
func (a *GeminiAdapter) ParseRequest(body []byte) (*CanonicalRequest, error) {
	var wire gemRequest
	if err := json.Unmarshal(body, &wire); err != nil {
		return nil, fmt.Errorf("gemini: decode request: %w", err)
	}

	out := &CanonicalRequest{
		Provider: Gemini,
		Raw:      body,
	}

	if wire.SystemInstruction != nil {
		out.System = blocksFromParts(wire.SystemInstruction.Parts)
	}

	for _, c := range wire.Contents {
		out.Messages = append(out.Messages, Message{
			Role:    geminiRoleToCanonical(c.Role),
			Content: blocksFromParts(c.Parts),
		})
	}

	for _, t := range wire.Tools {
		for _, fd := range t.FunctionDeclarations {
			out.Tools = append(out.Tools, Tool{
				Name:        fd.Name,
				Description: fd.Description,
				Schema:      json.RawMessage(fd.Parameters),
			})
		}
	}

	if gc := wire.GenerationConfig; gc != nil {
		out.Params = Params{
			Temperature: gc.Temperature,
			TopP:        gc.TopP,
			Stop:        gc.StopSequences,
		}
		if gc.MaxOutputTokens != nil {
			out.Params.MaxTokens = *gc.MaxOutputTokens
		}
	}

	return out, nil
}

// blocksFromParts converts Gemini content parts into canonical blocks. text ->
// BlockText; functionCall -> BlockToolUse (Input = raw args); functionResponse
// -> BlockToolResult (Content = stringified response). Thought-only parts are
// surfaced as reasoning blocks so they are not lost.
func blocksFromParts(parts []gemPart) []Block {
	var blocks []Block
	for _, p := range parts {
		switch {
		case p.FunctionCall != nil:
			blocks = append(blocks, Block{
				Kind:     BlockToolUse,
				ToolName: p.FunctionCall.Name,
				Input:    compactArgs(p.FunctionCall.Args),
			})
		case p.FunctionResponse != nil:
			blocks = append(blocks, Block{
				Kind:     BlockToolResult,
				ToolName: p.FunctionResponse.Name,
				Content:  stringifyResponse(p.FunctionResponse.Response),
			})
		case p.Text != "":
			kind := BlockText
			if p.Thought {
				kind = BlockReasoning
			}
			blocks = append(blocks, Block{Kind: kind, Text: p.Text})
		}
	}
	return blocks
}

// compactArgs normalizes a functionCall.args value into compact JSON for
// deterministic keying, defaulting an empty/absent value to "{}".
func compactArgs(raw json.RawMessage) json.RawMessage {
	if len(bytes.TrimSpace(raw)) == 0 {
		return json.RawMessage("{}")
	}
	var buf bytes.Buffer
	if err := json.Compact(&buf, raw); err != nil {
		return json.RawMessage(raw)
	}
	return json.RawMessage(buf.Bytes())
}

// stringifyResponse renders a functionResponse.response value as a string. A
// JSON object/array/value is returned as its compact JSON encoding (whitespace
// removed for deterministic keying); a JSON string is unwrapped to its inner
// value.
func stringifyResponse(raw json.RawMessage) string {
	s := strings.TrimSpace(string(raw))
	if s == "" || s == "null" {
		return ""
	}
	if s[0] == '"' {
		var str string
		if err := json.Unmarshal(raw, &str); err == nil {
			return str
		}
	}
	var buf bytes.Buffer
	if err := json.Compact(&buf, raw); err == nil {
		return buf.String()
	}
	return s
}

// geminiRoleToCanonical maps a Gemini content role to the canonical Role.
func geminiRoleToCanonical(role string) Role {
	switch role {
	case "model":
		return RoleAssistant
	case "user":
		return RoleUser
	default:
		// Gemini only uses "user"/"model"; default unknowns to user to avoid loss.
		return RoleUser
	}
}

// ---- wire types (response) ----

type gemUsageMetadata struct {
	PromptTokenCount        int `json:"promptTokenCount"`
	CandidatesTokenCount    int `json:"candidatesTokenCount"`
	CachedContentTokenCount int `json:"cachedContentTokenCount"`
	ThoughtsTokenCount      int `json:"thoughtsTokenCount"`
	TotalTokenCount         int `json:"totalTokenCount,omitempty"`
}

type gemCandidate struct {
	Content      gemContent `json:"content"`
	FinishReason string     `json:"finishReason,omitempty"`
	Index        int        `json:"index,omitempty"`
}

type gemResponse struct {
	Candidates    []gemCandidate    `json:"candidates,omitempty"`
	UsageMetadata *gemUsageMetadata `json:"usageMetadata,omitempty"`
	ModelVersion  string            `json:"modelVersion,omitempty"`
}

// ParseResponse decodes a single Gemini GenerateContentResponse body into a
// CanonicalResponse. candidates[0].content.parts map to Content; finishReason is
// normalized; usageMetadata maps to Usage; Model is taken from modelVersion when
// present. The original body is preserved in Raw.
//
// If the body is not a single JSON object (e.g. it is a JSON array of streamed
// chunks or SSE "data:" text), an error is returned so the proxy falls back to
// verbatim passthrough rather than caching a malformed canonical response.
func (a *GeminiAdapter) ParseResponse(body []byte) (*CanonicalResponse, error) {
	trimmed := bytes.TrimSpace(body)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return nil, fmt.Errorf("gemini: response is not a single JSON object (got streaming/array form); passthrough")
	}

	var wire gemResponse
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	if err := dec.Decode(&wire); err != nil {
		return nil, fmt.Errorf("gemini: decode response: %w", err)
	}

	out := &CanonicalResponse{
		Model: wire.ModelVersion,
		Raw:   body,
	}

	if len(wire.Candidates) > 0 {
		c := wire.Candidates[0]
		out.Content = blocksFromParts(c.Content.Parts)
		out.StopReason = normalizeGeminiFinishReason(c.FinishReason, out.Content)
	}

	if u := wire.UsageMetadata; u != nil {
		out.Usage = usageFromGemini(u)
	}

	return out, nil
}

// usageFromGemini maps Gemini usageMetadata onto the canonical Usage struct.
func usageFromGemini(u *gemUsageMetadata) Usage {
	return Usage{
		InputTokens:     u.PromptTokenCount,
		OutputTokens:    u.CandidatesTokenCount,
		CacheReadTokens: u.CachedContentTokenCount,
		ReasoningTokens: u.ThoughtsTokenCount,
	}
}

// normalizeGeminiFinishReason maps a Gemini finishReason to the canonical
// stop-reason vocabulary (stop|tool_use|length|safety). A present tool_use
// block forces "tool_use" because Gemini reports STOP even when the turn ends in
// a functionCall. Unknown values pass through unchanged.
func normalizeGeminiFinishReason(r string, content []Block) string {
	for _, b := range content {
		if b.Kind == BlockToolUse {
			return "tool_use"
		}
	}
	switch r {
	case "STOP":
		return "stop"
	case "MAX_TOKENS":
		return "length"
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII":
		return "safety"
	case "":
		return ""
	default:
		return r
	}
}

// denormalizeGeminiFinishReason maps a canonical stop reason back to the Gemini
// finishReason vocabulary for response encoding.
func denormalizeGeminiFinishReason(r string) string {
	switch r {
	case "stop", "tool_use":
		return "STOP"
	case "length":
		return "MAX_TOKENS"
	case "safety":
		return "SAFETY"
	case "":
		return "STOP"
	default:
		return r
	}
}

// partsFromBlocks renders canonical blocks back into Gemini content parts. The
// inverse of blocksFromParts.
func partsFromBlocks(blocks []Block) []gemPart {
	var parts []gemPart
	for _, b := range blocks {
		switch b.Kind {
		case BlockText:
			parts = append(parts, gemPart{Text: b.Text})
		case BlockReasoning:
			parts = append(parts, gemPart{Text: b.Text, Thought: true})
		case BlockToolUse:
			args := json.RawMessage(b.Input)
			if len(args) == 0 {
				args = json.RawMessage("{}")
			}
			parts = append(parts, gemPart{
				FunctionCall: &gemFunctionCall{Name: b.ToolName, Args: args},
			})
		case BlockToolResult:
			parts = append(parts, gemPart{
				FunctionResponse: &gemFunctionResponse{
					Name:     b.ToolName,
					Response: responseFromString(b.Content),
				},
			})
		}
	}
	return parts
}

// responseFromString re-wraps a tool-result string into a functionResponse
// value: if it already parses as JSON it is passed through; otherwise it is
// encoded as a JSON string.
func responseFromString(s string) json.RawMessage {
	if s == "" {
		return nil
	}
	if json.Valid([]byte(s)) {
		return json.RawMessage(s)
	}
	b, err := json.Marshal(s)
	if err != nil {
		return nil
	}
	return json.RawMessage(b)
}

// EncodeResponse renders a CanonicalResponse as a single valid Gemini
// GenerateContentResponse JSON document suitable for serving from cache.
func (a *GeminiAdapter) EncodeResponse(resp *CanonicalResponse) ([]byte, error) {
	wire := gemResponse{
		ModelVersion: resp.Model,
		Candidates: []gemCandidate{{
			Index: 0,
			Content: gemContent{
				Role:  "model",
				Parts: partsFromBlocks(resp.Content),
			},
			FinishReason: denormalizeGeminiFinishReason(resp.StopReason),
		}},
	}
	if hasUsage(resp.Usage) {
		wire.UsageMetadata = &gemUsageMetadata{
			PromptTokenCount:        resp.Usage.InputTokens,
			CandidatesTokenCount:    resp.Usage.OutputTokens,
			CachedContentTokenCount: resp.Usage.CacheReadTokens,
			ThoughtsTokenCount:      resp.Usage.ReasoningTokens,
			TotalTokenCount:         resp.Usage.InputTokens + resp.Usage.OutputTokens,
		}
	}

	out, err := json.Marshal(&wire)
	if err != nil {
		return nil, fmt.Errorf("gemini: encode response: %w", err)
	}
	return out, nil
}

// ---- streaming ----

// DecodeStream reads a Gemini streamGenerateContent stream and assembles a
// CanonicalResponse. The stream may arrive in two common forms:
//
//   - SSE: a sequence of "data: {GenerateContentResponse}" lines separated by
//     blank lines (handling the "data: {json}\r\n\r\n" framing);
//   - a single top-level JSON array of GenerateContentResponse objects.
//
// Text fragments across chunks (candidates[0].content.parts[].text) are
// concatenated; the LAST usageMetadata seen wins; modelVersion and any
// functionCall parts are captured. sink is invoked per text fragment (and per
// functionCall). The fully assembled response is returned.
func (a *GeminiAdapter) DecodeStream(r io.Reader, sink func(Delta)) (*CanonicalResponse, error) {
	chunks, err := readGeminiStreamChunks(r)
	if err != nil {
		return nil, err
	}

	out := &CanonicalResponse{}
	var text strings.Builder
	var finish string
	var lastUsage *gemUsageMetadata
	var toolBlocks []Block

	for _, raw := range chunks {
		var chunk gemResponse
		if err := json.Unmarshal(raw, &chunk); err != nil {
			return nil, fmt.Errorf("gemini: decode stream chunk: %w", err)
		}
		if chunk.ModelVersion != "" {
			out.Model = chunk.ModelVersion
		}
		if chunk.UsageMetadata != nil {
			lastUsage = chunk.UsageMetadata
		}
		if len(chunk.Candidates) == 0 {
			continue
		}
		cand := chunk.Candidates[0]
		if cand.FinishReason != "" {
			finish = cand.FinishReason
		}
		for _, p := range cand.Content.Parts {
			switch {
			case p.FunctionCall != nil:
				input := compactArgs(p.FunctionCall.Args)
				toolBlocks = append(toolBlocks, Block{
					Kind:     BlockToolUse,
					ToolName: p.FunctionCall.Name,
					Input:    input,
				})
				sink(Delta{
					Kind:     BlockToolUse,
					ToolName: p.FunctionCall.Name,
					ArgsJSON: string(input),
				})
			case p.Text != "":
				if p.Thought {
					// Reasoning fragments are surfaced but not concatenated into
					// the primary text body.
					sink(Delta{Kind: BlockReasoning, Text: p.Text})
					continue
				}
				text.WriteString(p.Text)
				sink(Delta{Kind: BlockText, Text: p.Text})
			}
		}
	}

	if text.Len() > 0 {
		out.Content = append(out.Content, Block{Kind: BlockText, Text: text.String()})
	}
	out.Content = append(out.Content, toolBlocks...)
	out.StopReason = normalizeGeminiFinishReason(finish, out.Content)
	if lastUsage != nil {
		out.Usage = usageFromGemini(lastUsage)
	}

	return out, nil
}

// readGeminiStreamChunks extracts the per-chunk GenerateContentResponse JSON
// objects from a Gemini stream, transparently handling both the SSE "data:"
// framing and a single top-level JSON array.
func readGeminiStreamChunks(r io.Reader) ([][]byte, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("gemini: read stream: %w", err)
	}
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 {
		return nil, nil
	}

	// Top-level JSON array form: [ {...}, {...} ].
	if trimmed[0] == '[' {
		var arr []json.RawMessage
		if err := json.Unmarshal(trimmed, &arr); err != nil {
			return nil, fmt.Errorf("gemini: decode stream array: %w", err)
		}
		out := make([][]byte, 0, len(arr))
		for _, m := range arr {
			out = append(out, []byte(m))
		}
		return out, nil
	}

	// SSE / newline-framed form: a series of "data: {json}" lines.
	var chunks [][]byte
	sc := bufio.NewScanner(bytes.NewReader(trimmed))
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	sawData := false
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "data:") {
			sawData = true
			payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
			if payload == "" || payload == "[DONE]" {
				continue
			}
			chunks = append(chunks, []byte(payload))
			continue
		}
		// Non-SSE: a bare JSON object per line (some clients emit this).
		if !sawData && line[0] == '{' {
			chunks = append(chunks, []byte(line))
		}
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("gemini: scan stream: %w", err)
	}
	return chunks, nil
}

// EncodeStream emits a synthetic Gemini stream that reproduces resp as one or
// more "data: {GenerateContentResponse}\r\n\r\n" SSE chunks. A single cumulative
// chunk carrying all content and usage is emitted. When pace is not Instant it
// sleeps pace.PerChunkMS after the chunk. If w implements http.Flusher it is
// flushed after the chunk.
func (a *GeminiAdapter) EncodeStream(resp *CanonicalResponse, w io.Writer, pace PacePolicy) error {
	flusher, _ := w.(http.Flusher)

	wire := gemResponse{
		ModelVersion: resp.Model,
		Candidates: []gemCandidate{{
			Index: 0,
			Content: gemContent{
				Role:  "model",
				Parts: partsFromBlocks(resp.Content),
			},
			FinishReason: denormalizeGeminiFinishReason(resp.StopReason),
		}},
	}
	if hasUsage(resp.Usage) {
		wire.UsageMetadata = &gemUsageMetadata{
			PromptTokenCount:        resp.Usage.InputTokens,
			CandidatesTokenCount:    resp.Usage.OutputTokens,
			CachedContentTokenCount: resp.Usage.CacheReadTokens,
			ThoughtsTokenCount:      resp.Usage.ReasoningTokens,
			TotalTokenCount:         resp.Usage.InputTokens + resp.Usage.OutputTokens,
		}
	}

	b, err := json.Marshal(&wire)
	if err != nil {
		return fmt.Errorf("gemini: encode stream chunk: %w", err)
	}
	if _, err := fmt.Fprintf(w, "data: %s\r\n\r\n", b); err != nil {
		return err
	}
	if flusher != nil {
		flusher.Flush()
	}
	if !pace.Instant && pace.PerChunkMS > 0 {
		time.Sleep(time.Duration(pace.PerChunkMS) * time.Millisecond)
	}
	return nil
}

// InjectPrefixCache returns the request body unchanged. Gemini's IMPLICIT prefix
// caching applies automatically (so byte-boundary splicing à la Anthropic
// cache_control is a no-op here), and EXPLICIT cachedContent is handled out-of-band
// by the off-hot-path manager via BuildCachedContent / InjectCachedContent (M23),
// not in this synchronous, network-free method. The boundary argument is accepted
// for interface symmetry and is not used.
func (a *GeminiAdapter) InjectPrefixCache(req *CanonicalRequest, boundary int) []byte {
	_ = boundary
	if req == nil {
		return nil
	}
	return req.Raw
}

// BuildCachedContent (M23) returns the JSON body to POST to /v1beta/cachedContents
// for raw's stable prefix — the systemInstruction + tool declarations only, never
// the per-request contents. ok is false when there is nothing worth caching (no
// system instruction and no tools) or when the request ALREADY references a
// cachedContent resource (so the proxy never re-caches a client's own explicit
// cache). model is the resolved model id (the resource is project- and
// model-scoped); ttl is a Go-style duration rendered as seconds (e.g. "3600s").
//
// The returned body is independent of any per-request turn, so the resource it
// creates is reusable for every request that shares this system+tools prefix —
// which is exactly what makes it safe to reference later without re-sending them.
func (a *GeminiAdapter) BuildCachedContent(raw []byte, model, ttl string) ([]byte, bool) {
	// Operate on a field map (not the typed gemRequest) so the cached systemInstruction
	// and tools are carried VERBATIM — any sub-field the typed struct does not model
	// (e.g. inline data, future part kinds) is preserved exactly, so the cached prefix
	// is byte-faithful to what the client sent.
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil {
		return nil, false
	}
	if _, already := obj["cachedContent"]; already {
		return nil, false // client already uses explicit caching; do not double-cache
	}
	si, hasSI := obj["systemInstruction"]
	tools, hasTools := obj["tools"]
	hasSI = hasSI && !isEmptyJSON(si)
	hasTools = hasTools && !isEmptyJSON(tools)
	if !hasSI && !hasTools {
		return nil, false // nothing stable to cache
	}
	out := map[string]json.RawMessage{}
	out["model"], _ = json.Marshal(geminiModelResourceName(model))
	if hasSI {
		out["systemInstruction"] = si
	}
	if hasTools {
		out["tools"] = tools
	}
	out["ttl"], _ = json.Marshal(ttl)
	b, err := json.Marshal(out)
	if err != nil {
		return nil, false
	}
	return b, true
}

// InjectCachedContent (M23) rewrites raw to reference an already-created
// cachedContents resource: it sets the top-level cachedContent field and STRIPS the
// systemInstruction + tools that the resource now provides (the server prepends
// them), preserving EVERY OTHER field verbatim (contents, generationConfig,
// safetySettings, toolConfig, …). It edits a field map rather than round-tripping
// the typed gemRequest, so a request field the struct does not model is never
// silently dropped from the OUTBOUND body. It mutates only the body sent upstream on
// a miss — never the keying request — so the cache key is unchanged (see the
// handler's prefix-assist invariants).
func (a *GeminiAdapter) InjectCachedContent(raw []byte, resourceName string) ([]byte, error) {
	if resourceName == "" {
		return raw, nil
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil {
		return nil, fmt.Errorf("gemini: inject cachedContent: %w", err)
	}
	delete(obj, "systemInstruction") // now supplied by the cached resource
	delete(obj, "tools")             // now supplied by the cached resource
	ref, _ := json.Marshal(resourceName)
	obj["cachedContent"] = ref
	return json.Marshal(obj)
}

// isEmptyJSON reports whether a JSON value is absent for caching purposes: null, an
// empty object, or an empty array. It COMPACTS first (json.Compact removes
// insignificant whitespace) so a padded empty like "[ ]", "{ }", or "[\n]" — which
// json.RawMessage preserves byte-for-byte — is correctly classified as empty and
// does not trigger a pointless (and server-rejected) cache create. An unparseable
// value is treated as empty (nothing safe to cache).
func isEmptyJSON(b json.RawMessage) bool {
	var buf bytes.Buffer
	if err := json.Compact(&buf, b); err != nil {
		return true
	}
	switch buf.String() {
	case "", "null", "{}", "[]":
		return true
	default:
		return false
	}
}

// geminiModelResourceName normalizes a model id to the "models/<id>" resource form
// the cachedContents API expects, leaving an already-qualified name untouched.
func geminiModelResourceName(model string) string {
	if model == "" || strings.HasPrefix(model, "models/") {
		return model
	}
	return "models/" + model
}

// Pricing reports per-1M-token costs. The cost engine is deferred, so this
// always returns ok=false.
func (a *GeminiAdapter) Pricing(model string) (inPerM, outPerM, cacheReadPerM, cacheWritePerM float64, ok bool) {
	_ = model
	return 0, 0, 0, 0, false
}
