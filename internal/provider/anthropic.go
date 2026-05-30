package provider

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// defaultAnthropicUpstream is the Anthropic API base URL used when NewAnthropic
// is given an empty upstream.
const defaultAnthropicUpstream = "https://api.anthropic.com"

// AnthropicAdapter is an Adapter for the Anthropic Messages wire protocol
// (POST /v1/messages). It translates the Anthropic JSON schema to and from the
// canonical model. See PLAN.md §5.
type AnthropicAdapter struct {
	upstream string
	// cacheControlTTL is the ttl emitted in injected cache_control markers:
	// "" (the provider's default 5-minute ephemeral cache, emitted as a bare
	// {"type":"ephemeral"}), "5m", or "1h". Set once at the composition root via
	// SetCacheControlTTL before serving, so InjectPrefixCache reads it without a
	// lock.
	cacheControlTTL string
}

// NewAnthropic returns an Anthropic adapter targeting upstream. An empty
// upstream defaults to https://api.anthropic.com.
func NewAnthropic(upstream string) *AnthropicAdapter {
	if upstream == "" {
		upstream = defaultAnthropicUpstream
	}
	return &AnthropicAdapter{upstream: upstream}
}

// SetCacheControlTTL sets the ttl injected with the Anthropic cache_control
// marker. Valid values are "" (default 5-minute ephemeral, a bare
// {"type":"ephemeral"}), "5m", or "1h". This is a wiring-time setter (not a
// NewAnthropic parameter, per the no-constructor-widening convention).
//
// CONTRACT: call this exactly once at the composition root BEFORE the server
// starts serving. The field is then read lock-free by InjectPrefixCache on every
// request goroutine; a runtime caller would introduce a data race. Do not add a
// dashboard/API path that mutates it without first converting it to an atomic.
func (a *AnthropicAdapter) SetCacheControlTTL(ttl string) { a.cacheControlTTL = ttl }

var _ Adapter = (*AnthropicAdapter)(nil)

// Name returns the Anthropic provider constant.
func (a *AnthropicAdapter) Name() Provider { return Anthropic }

// Routes returns the single messages route this adapter claims.
func (a *AnthropicAdapter) Routes() []Route {
	return []Route{{Method: "POST", Path: "/v1/messages"}}
}

// Upstream returns the configured upstream base URL.
func (a *AnthropicAdapter) Upstream() string { return a.upstream }

// ModelFromPath returns "" — anthropic carries the model in the request body.
func (a *AnthropicAdapter) ModelFromPath(string) string { return "" }

// ---- wire types (request) ----

// anContentBlock is a single block in an Anthropic message "content" array. It
// covers the request-side block shapes: text, tool_use, and tool_result.
type anContentBlock struct {
	Type string `json:"type"`
	// text
	Text string `json:"text"`
	// tool_use
	ID    string          `json:"id"`
	Name  string          `json:"name"`
	Input json.RawMessage `json:"input"`
	// tool_result
	ToolUseID string          `json:"tool_use_id"`
	Content   json.RawMessage `json:"content"`
	IsError   bool            `json:"is_error"`
}

type anReqMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type anReqTool struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	InputSchema json.RawMessage `json:"input_schema"`
}

type anRequest struct {
	Model         string          `json:"model"`
	System        json.RawMessage `json:"system"`
	Messages      []anReqMessage  `json:"messages"`
	Tools         []anReqTool     `json:"tools"`
	MaxTokens     int             `json:"max_tokens"`
	Temperature   *float64        `json:"temperature"`
	TopP          *float64        `json:"top_p"`
	StopSequences []string        `json:"stop_sequences"`
	Stream        bool            `json:"stream"`
}

// ParseRequest decodes an Anthropic messages request body into a
// CanonicalRequest. The system field (a string or a content-block array) becomes
// System text blocks; messages become canonical Messages with text/tool_use/
// tool_result blocks; tools become canonical Tools. The original body is
// preserved in Raw.
func (a *AnthropicAdapter) ParseRequest(body []byte) (*CanonicalRequest, error) {
	var wire anRequest
	if err := json.Unmarshal(body, &wire); err != nil {
		return nil, fmt.Errorf("anthropic: decode request: %w", err)
	}

	out := &CanonicalRequest{
		Provider: Anthropic,
		Model:    wire.Model,
		Raw:      body,
	}

	out.System = anSystemBlocks(wire.System)

	for _, m := range wire.Messages {
		role := RoleUser
		switch m.Role {
		case "user":
			role = RoleUser
		case "assistant":
			role = RoleAssistant
		default:
			role = Role(m.Role)
		}
		out.Messages = append(out.Messages, Message{
			Role:    role,
			Content: anBlocksFromContent(m.Content),
		})
	}

	for _, t := range wire.Tools {
		out.Tools = append(out.Tools, Tool{
			Name:        t.Name,
			Description: t.Description,
			Schema:      json.RawMessage(t.InputSchema),
		})
	}

	out.Params = Params{
		Temperature: wire.Temperature,
		TopP:        wire.TopP,
		MaxTokens:   wire.MaxTokens,
		Stream:      wire.Stream,
		Stop:        wire.StopSequences,
	}

	return out, nil
}

// anSystemBlocks converts the Anthropic "system" field into text blocks. The
// field may be a plain JSON string or an array of content blocks; only text is
// surfaced. A nil/null system yields no blocks.
func anSystemBlocks(raw json.RawMessage) []Block {
	s := strings.TrimSpace(string(raw))
	if s == "" || s == "null" {
		return nil
	}

	// String form.
	if s[0] == '"' {
		var str string
		if err := json.Unmarshal(raw, &str); err == nil {
			if str == "" {
				return nil
			}
			return []Block{{Kind: BlockText, Text: str}}
		}
		return nil
	}

	// Array-of-blocks form.
	if s[0] == '[' {
		var parts []anContentBlock
		if err := json.Unmarshal(raw, &parts); err == nil {
			var blocks []Block
			for _, p := range parts {
				if p.Type == "text" || (p.Type == "" && p.Text != "") {
					blocks = append(blocks, Block{Kind: BlockText, Text: p.Text})
				}
			}
			return blocks
		}
	}

	return nil
}

// anBlocksFromContent converts an Anthropic message "content" field into
// canonical blocks. content may be a plain string (treated as a single text
// block) or an array of typed blocks (text, tool_use, tool_result).
func anBlocksFromContent(raw json.RawMessage) []Block {
	s := strings.TrimSpace(string(raw))
	if s == "" || s == "null" {
		return nil
	}

	// String form -> single text block.
	if s[0] == '"' {
		var str string
		if err := json.Unmarshal(raw, &str); err == nil {
			if str == "" {
				return nil
			}
			return []Block{{Kind: BlockText, Text: str}}
		}
		return nil
	}

	// Array-of-blocks form.
	if s[0] != '[' {
		return nil
	}
	var parts []anContentBlock
	if err := json.Unmarshal(raw, &parts); err != nil {
		return nil
	}

	var blocks []Block
	for _, p := range parts {
		switch p.Type {
		case "text":
			blocks = append(blocks, Block{Kind: BlockText, Text: p.Text})
		case "thinking", "redacted_thinking":
			// Extended-thinking blocks echoed back in multi-turn requests. We
			// model them as reasoning so the keying canonical form can strip them
			// (Pattern 4): reasoning content is nondeterministic and must not bust
			// the cache. The full request is still replayed verbatim from Raw.
			blocks = append(blocks, Block{Kind: BlockReasoning, Text: p.Text})
		case "tool_use":
			blocks = append(blocks, Block{
				Kind:     BlockToolUse,
				ToolID:   p.ID,
				ToolName: p.Name,
				Input:    json.RawMessage(p.Input),
			})
		case "tool_result":
			blocks = append(blocks, Block{
				Kind:    BlockToolResult,
				ToolID:  p.ToolUseID,
				Content: anStringifyContent(p.Content),
				IsError: p.IsError,
			})
		}
	}
	return blocks
}

// anStringifyContent flattens an Anthropic tool_result "content" field into a
// string. The field may be a plain string or an array of blocks (each of which
// may carry a "text" field); text fragments are concatenated. Non-text content
// is preserved as its raw JSON to avoid data loss.
func anStringifyContent(raw json.RawMessage) string {
	s := strings.TrimSpace(string(raw))
	if s == "" || s == "null" {
		return ""
	}

	// String form.
	if s[0] == '"' {
		var str string
		if err := json.Unmarshal(raw, &str); err == nil {
			return str
		}
		return ""
	}

	// Array-of-blocks form.
	if s[0] == '[' {
		var parts []anContentBlock
		if err := json.Unmarshal(raw, &parts); err == nil {
			var sb strings.Builder
			for _, p := range parts {
				if p.Type == "text" || p.Text != "" {
					sb.WriteString(p.Text)
				}
			}
			return sb.String()
		}
	}

	// Object or other form: keep the raw JSON.
	return s
}

// ---- wire types (response) ----

// anRespContentBlock is a block in an Anthropic message response "content"
// array (text or tool_use).
type anRespContentBlock struct {
	Type  string          `json:"type"`
	Text  string          `json:"text,omitempty"`
	ID    string          `json:"id,omitempty"`
	Name  string          `json:"name,omitempty"`
	Input json.RawMessage `json:"input,omitempty"`
}

type anUsage struct {
	InputTokens              int `json:"input_tokens"`
	OutputTokens             int `json:"output_tokens"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
}

type anResponse struct {
	ID         string               `json:"id"`
	Type       string               `json:"type"`
	Role       string               `json:"role"`
	Model      string               `json:"model"`
	Content    []anRespContentBlock `json:"content"`
	StopReason string               `json:"stop_reason"`
	Usage      *anUsage             `json:"usage"`
}

// ParseResponse decodes an Anthropic message response body into a
// CanonicalResponse. Content blocks are mapped to text/tool_use; stop_reason and
// usage are normalized. The original body is preserved in Raw.
func (a *AnthropicAdapter) ParseResponse(body []byte) (*CanonicalResponse, error) {
	var wire anResponse
	if err := json.Unmarshal(body, &wire); err != nil {
		return nil, fmt.Errorf("anthropic: decode response: %w", err)
	}

	out := &CanonicalResponse{
		Model: wire.Model,
		Raw:   body,
	}

	for _, b := range wire.Content {
		switch b.Type {
		case "text":
			out.Content = append(out.Content, Block{Kind: BlockText, Text: b.Text})
		case "tool_use":
			input := json.RawMessage(b.Input)
			if len(strings.TrimSpace(string(input))) == 0 {
				input = json.RawMessage("{}")
			}
			out.Content = append(out.Content, Block{
				Kind:     BlockToolUse,
				ToolID:   b.ID,
				ToolName: b.Name,
				Input:    input,
			})
		}
	}

	out.StopReason = anNormalizeStopReason(wire.StopReason)

	if wire.Usage != nil {
		out.Usage = Usage{
			InputTokens:      wire.Usage.InputTokens,
			OutputTokens:     wire.Usage.OutputTokens,
			CacheReadTokens:  wire.Usage.CacheReadInputTokens,
			CacheWriteTokens: wire.Usage.CacheCreationInputTokens,
		}
	}

	return out, nil
}

// anNormalizeStopReason maps an Anthropic stop_reason to the canonical
// stop-reason vocabulary (stop|tool_use|length). Unknown values pass through.
func anNormalizeStopReason(r string) string {
	switch r {
	case "end_turn":
		return "stop"
	case "stop_sequence":
		return "stop"
	case "max_tokens":
		return "length"
	case "tool_use":
		return "tool_use"
	default:
		return r
	}
}

// anDenormalizeStopReason maps a canonical stop reason back to the Anthropic
// stop_reason vocabulary for response encoding.
func anDenormalizeStopReason(r string) string {
	switch r {
	case "stop":
		return "end_turn"
	case "length":
		return "max_tokens"
	case "tool_use":
		return "tool_use"
	case "":
		return "end_turn"
	default:
		return r
	}
}

// EncodeResponse renders a CanonicalResponse as a valid Anthropic message JSON
// document suitable for serving from cache.
func (a *AnthropicAdapter) EncodeResponse(resp *CanonicalResponse) ([]byte, error) {
	content := make([]anRespContentBlock, 0, len(resp.Content))
	for _, b := range resp.Content {
		switch b.Kind {
		case BlockText:
			content = append(content, anRespContentBlock{Type: "text", Text: b.Text})
		case BlockToolUse:
			input := json.RawMessage(b.Input)
			if len(strings.TrimSpace(string(input))) == 0 {
				input = json.RawMessage("{}")
			}
			content = append(content, anRespContentBlock{
				Type:  "tool_use",
				ID:    b.ToolID,
				Name:  b.ToolName,
				Input: input,
			})
		}
	}

	wire := anResponse{
		ID:         "msg_cache",
		Type:       "message",
		Role:       "assistant",
		Model:      resp.Model,
		Content:    content,
		StopReason: anDenormalizeStopReason(resp.StopReason),
		Usage: &anUsage{
			InputTokens:              resp.Usage.InputTokens,
			OutputTokens:             resp.Usage.OutputTokens,
			CacheReadInputTokens:     resp.Usage.CacheReadTokens,
			CacheCreationInputTokens: resp.Usage.CacheWriteTokens,
		},
	}

	out, err := json.Marshal(&wire)
	if err != nil {
		return nil, fmt.Errorf("anthropic: encode response: %w", err)
	}
	return out, nil
}

// ---- streaming ----

// anStreamMessage is the message envelope carried by a message_start event.
type anStreamMessage struct {
	ID    string   `json:"id"`
	Model string   `json:"model"`
	Usage *anUsage `json:"usage"`
}

// anStreamBlock is the content_block payload on a content_block_start event.
type anStreamBlock struct {
	Type  string          `json:"type"`
	Text  string          `json:"text"`
	ID    string          `json:"id"`
	Name  string          `json:"name"`
	Input json.RawMessage `json:"input"`
}

// anStreamDelta is the delta payload on content_block_delta / message_delta.
type anStreamDelta struct {
	Type        string `json:"type"`
	Text        string `json:"text"`
	PartialJSON string `json:"partial_json"`
	StopReason  string `json:"stop_reason"`
}

// anStreamEvent is the union of all SSE event "data" payloads.
type anStreamEvent struct {
	Type         string           `json:"type"`
	Index        int              `json:"index"`
	Message      *anStreamMessage `json:"message"`
	ContentBlock *anStreamBlock   `json:"content_block"`
	Delta        *anStreamDelta   `json:"delta"`
	Usage        *anUsage         `json:"usage"`
}

// anAccBlock accumulates a streamed content block across deltas.
type anAccBlock struct {
	kind    BlockKind
	text    strings.Builder
	id      string
	name    string
	partial strings.Builder // accumulated tool input partial_json
}

// DecodeStream reads an Anthropic SSE stream (events of the form
// "event: <name>\ndata: <json>\n\n"), invoking sink for each text or
// tool-argument fragment, and returns the fully assembled CanonicalResponse.
// Content blocks are accumulated by index; usage is summed across message_start
// and message_delta. The leading "event:" line is informational — events are
// dispatched on the "type" field of the data JSON.
func (a *AnthropicAdapter) DecodeStream(r io.Reader, sink func(Delta)) (*CanonicalResponse, error) {
	out := &CanonicalResponse{}

	order := make([]int, 0, 4)
	blocks := make(map[int]*anAccBlock)
	var stopReason string

	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || !strings.HasPrefix(line, "data:") {
			// "event:" lines and blank separators are ignored; dispatch is by type.
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "" {
			continue
		}

		var ev anStreamEvent
		if err := json.Unmarshal([]byte(payload), &ev); err != nil {
			return nil, fmt.Errorf("anthropic: decode stream event: %w", err)
		}

		switch ev.Type {
		case "message_start":
			if ev.Message != nil {
				if ev.Message.Model != "" {
					out.Model = ev.Message.Model
				}
				if ev.Message.Usage != nil {
					out.Usage.InputTokens += ev.Message.Usage.InputTokens
					out.Usage.OutputTokens += ev.Message.Usage.OutputTokens
					out.Usage.CacheReadTokens += ev.Message.Usage.CacheReadInputTokens
					out.Usage.CacheWriteTokens += ev.Message.Usage.CacheCreationInputTokens
				}
			}

		case "content_block_start":
			acc, ok := blocks[ev.Index]
			if !ok {
				acc = &anAccBlock{}
				blocks[ev.Index] = acc
				order = append(order, ev.Index)
			}
			if ev.ContentBlock != nil {
				switch ev.ContentBlock.Type {
				case "tool_use":
					acc.kind = BlockToolUse
					acc.id = ev.ContentBlock.ID
					acc.name = ev.ContentBlock.Name
				default:
					acc.kind = BlockText
					if ev.ContentBlock.Text != "" {
						acc.text.WriteString(ev.ContentBlock.Text)
					}
				}
			}

		case "content_block_delta":
			acc, ok := blocks[ev.Index]
			if !ok {
				acc = &anAccBlock{kind: BlockText}
				blocks[ev.Index] = acc
				order = append(order, ev.Index)
			}
			if ev.Delta == nil {
				continue
			}
			switch ev.Delta.Type {
			case "text_delta":
				acc.text.WriteString(ev.Delta.Text)
				sink(Delta{Kind: BlockText, Text: ev.Delta.Text, Index: ev.Index})
			case "input_json_delta":
				acc.partial.WriteString(ev.Delta.PartialJSON)
				sink(Delta{
					Kind:     BlockToolUse,
					ToolID:   acc.id,
					ToolName: acc.name,
					ArgsJSON: ev.Delta.PartialJSON,
					Index:    ev.Index,
				})
			default:
				if ev.Delta.Text != "" {
					acc.text.WriteString(ev.Delta.Text)
					sink(Delta{Kind: BlockText, Text: ev.Delta.Text, Index: ev.Index})
				}
				if ev.Delta.PartialJSON != "" {
					acc.partial.WriteString(ev.Delta.PartialJSON)
					sink(Delta{
						Kind:     BlockToolUse,
						ToolID:   acc.id,
						ToolName: acc.name,
						ArgsJSON: ev.Delta.PartialJSON,
						Index:    ev.Index,
					})
				}
			}

		case "content_block_stop":
			// Tool input was streamed as partial_json fragments; nothing further
			// to do here — assembly happens after the loop.

		case "message_delta":
			if ev.Delta != nil && ev.Delta.StopReason != "" {
				stopReason = ev.Delta.StopReason
			}
			if ev.Usage != nil {
				out.Usage.OutputTokens += ev.Usage.OutputTokens
				out.Usage.InputTokens += ev.Usage.InputTokens
				out.Usage.CacheReadTokens += ev.Usage.CacheReadInputTokens
				out.Usage.CacheWriteTokens += ev.Usage.CacheCreationInputTokens
			}

		case "message_stop":
			// Terminal event; nothing to accumulate.
		}
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("anthropic: read stream: %w", err)
	}

	for _, idx := range order {
		acc := blocks[idx]
		switch acc.kind {
		case BlockToolUse:
			input := strings.TrimSpace(acc.partial.String())
			if input == "" {
				input = "{}"
			}
			out.Content = append(out.Content, Block{
				Kind:     BlockToolUse,
				ToolID:   acc.id,
				ToolName: acc.name,
				Input:    json.RawMessage(input),
			})
		default:
			out.Content = append(out.Content, Block{Kind: BlockText, Text: acc.text.String()})
		}
	}

	out.StopReason = anNormalizeStopReason(stopReason)

	return out, nil
}

// EncodeStream emits a synthetic Anthropic SSE stream that reproduces resp:
// message_start, then a content_block_start/delta/stop trio per content block,
// a message_delta carrying the stop_reason and output usage, and a final
// message_stop. When pace is not Instant it sleeps pace.PerChunkMS between
// events. If w implements http.Flusher it is flushed after every event.
func (a *AnthropicAdapter) EncodeStream(resp *CanonicalResponse, w io.Writer, pace PacePolicy) error {
	flusher, _ := w.(http.Flusher)

	emit := func(event string, data any) error {
		b, err := json.Marshal(data)
		if err != nil {
			return fmt.Errorf("anthropic: encode stream event: %w", err)
		}
		if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, b); err != nil {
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

	// message_start: carries the message envelope with input-side usage.
	start := map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id":            "msg_cache",
			"type":          "message",
			"role":          "assistant",
			"model":         resp.Model,
			"content":       []any{},
			"stop_reason":   nil,
			"stop_sequence": nil,
			"usage": map[string]any{
				"input_tokens":                resp.Usage.InputTokens,
				"output_tokens":               0,
				"cache_read_input_tokens":     resp.Usage.CacheReadTokens,
				"cache_creation_input_tokens": resp.Usage.CacheWriteTokens,
			},
		},
	}
	if err := emit("message_start", start); err != nil {
		return err
	}

	for i, blk := range resp.Content {
		switch blk.Kind {
		case BlockText:
			if err := emit("content_block_start", map[string]any{
				"type":          "content_block_start",
				"index":         i,
				"content_block": map[string]any{"type": "text", "text": ""},
			}); err != nil {
				return err
			}
			if err := emit("content_block_delta", map[string]any{
				"type":  "content_block_delta",
				"index": i,
				"delta": map[string]any{"type": "text_delta", "text": blk.Text},
			}); err != nil {
				return err
			}
			if err := emit("content_block_stop", map[string]any{
				"type":  "content_block_stop",
				"index": i,
			}); err != nil {
				return err
			}

		case BlockToolUse:
			input := strings.TrimSpace(string(blk.Input))
			if input == "" {
				input = "{}"
			}
			if err := emit("content_block_start", map[string]any{
				"type":  "content_block_start",
				"index": i,
				"content_block": map[string]any{
					"type":  "tool_use",
					"id":    blk.ToolID,
					"name":  blk.ToolName,
					"input": map[string]any{},
				},
			}); err != nil {
				return err
			}
			if err := emit("content_block_delta", map[string]any{
				"type":  "content_block_delta",
				"index": i,
				"delta": map[string]any{"type": "input_json_delta", "partial_json": input},
			}); err != nil {
				return err
			}
			if err := emit("content_block_stop", map[string]any{
				"type":  "content_block_stop",
				"index": i,
			}); err != nil {
				return err
			}
		}
	}

	// message_delta: stop_reason plus output-side usage.
	if err := emit("message_delta", map[string]any{
		"type": "message_delta",
		"delta": map[string]any{
			"type":          "message_delta",
			"stop_reason":   anDenormalizeStopReason(resp.StopReason),
			"stop_sequence": nil,
		},
		"usage": map[string]any{
			"output_tokens": resp.Usage.OutputTokens,
		},
	}); err != nil {
		return err
	}

	// message_stop: terminal event.
	if err := emit("message_stop", map[string]any{"type": "message_stop"}); err != nil {
		return err
	}

	return nil
}

// InjectPrefixCache splices an Anthropic cache_control breakpoint into the
// OUTBOUND request body so the provider caches the stable prefix natively
// (Pattern 1). boundary is the prefix.Detector's confirmed common-prefix length
// in bytes; a non-positive boundary is an explicit no-op (no stable prefix yet).
//
// The marker is placed at a structurally valid prefix tail — the last block of
// the system field if present, else the last content block of the first
// message — which conservatively caches everything up to and including that
// block (system, or system+first turn). The byte boundary is used only as a
// gate (there IS a long stable shared prefix worth caching); the splice point is
// chosen structurally because a byte offset can land mid-token/mid-JSON, which
// would be invalid.
//
// Injection operates on the RAW JSON (not the lossy anRequest struct, which has
// no cache_control field and would silently drop it plus any other unmodeled
// fields). It is fail-safe: on any decode/encode problem it returns req.Raw
// unchanged, never a corrupted body. The result is used only upstream; the cache
// key is derived from req (pre-injection), so injection never changes keying.
func (a *AnthropicAdapter) InjectPrefixCache(req *CanonicalRequest, boundary int) []byte {
	if req == nil {
		return nil
	}
	if boundary <= 0 || len(req.Raw) == 0 {
		return req.Raw
	}
	out, err := injectAnthropicCacheControl(req.Raw, a.cacheControlTTL)
	if err != nil {
		return req.Raw // fail toward the unmodified body — never corrupt the request
	}
	return out
}

// anCacheControlMarker is the cache_control value spliced onto the prefix block.
// ttl is omitted for the provider's default 5-minute ephemeral cache and emitted
// only when explicitly "5m"/"1h".
type anCacheControlMarker struct {
	Type string `json:"type"`
	TTL  string `json:"ttl,omitempty"`
}

// anTextBlockCC is a freshly-minted text block carrying a cache_control marker,
// used when converting a string system/content field into a one-element block
// array (a plain string has nowhere to hang the per-block cache_control).
type anTextBlockCC struct {
	Type         string          `json:"type"`
	Text         string          `json:"text"`
	CacheControl json.RawMessage `json:"cache_control"`
}

// maxAnthropicBreakpoints is the Anthropic Messages API limit on explicit
// cache_control breakpoints per request; a 5th is a 400. If the client already
// declared this many, injection no-ops rather than push the request over.
const maxAnthropicBreakpoints = 4

// cacheableAnthropicBlockTypes are the content-block types that may carry a
// cache_control marker. thinking / redacted_thinking (and any unknown future
// type) may NOT — the API rejects a marker on them — so injection skips them.
var cacheableAnthropicBlockTypes = map[string]bool{
	"text": true, "image": true, "document": true, "tool_use": true, "tool_result": true,
}

// injectAnthropicCacheControl decodes raw into a generic map (preserving every
// unmodeled field byte-for-byte as json.RawMessage), attaches a cache_control
// marker to the last block of the system field — or, failing that, the last
// content block of the first message — and re-marshals. It returns (raw, nil)
// when there is no suitable place to mark (so the caller forwards the original
// unchanged), and a non-nil error only on a genuine decode/encode failure.
//
// It never pushes the request past the provider's breakpoint limit, never
// overwrites a client's existing cache_control, and never marks a block type the
// API forbids — each of those cases falls through to the next candidate or to an
// unchanged body.
func injectAnthropicCacheControl(raw []byte, ttl string) ([]byte, error) {
	var root map[string]json.RawMessage
	if err := json.Unmarshal(raw, &root); err != nil {
		return nil, err
	}
	// The client may already be at the breakpoint cap; adding one more would 400.
	if countAnthropicBreakpoints(root) >= maxAnthropicBreakpoints {
		return raw, nil
	}
	markerBytes, err := json.Marshal(anCacheControlMarker{Type: "ephemeral", TTL: ttl})
	if err != nil {
		return nil, err
	}
	marker := json.RawMessage(markerBytes)

	// Prefer the system field: the most common stable prefix across callers.
	if sys, ok := root["system"]; ok {
		if newSys, serr := attachAnthropicCacheControl(sys, marker); serr == nil && newSys != nil {
			root["system"] = newSys
			return json.Marshal(root)
		}
		// Unmarkable system (already-marked tail, forbidden type, null, …) falls
		// through to the first message below.
	}

	// Fall back to the first message's content.
	if msgsRaw, ok := root["messages"]; ok {
		var msgs []json.RawMessage
		if json.Unmarshal(msgsRaw, &msgs) == nil && len(msgs) > 0 {
			var m0 map[string]json.RawMessage
			if json.Unmarshal(msgs[0], &m0) == nil {
				if content, ok := m0["content"]; ok {
					if newContent, cerr := attachAnthropicCacheControl(content, marker); cerr == nil && newContent != nil {
						m0["content"] = newContent
						if nm, merr := json.Marshal(m0); merr == nil {
							msgs[0] = nm
							if nmsgs, msgErr := json.Marshal(msgs); msgErr == nil {
								root["messages"] = nmsgs
								return json.Marshal(root)
							}
						}
					}
				}
			}
		}
	}

	// Nothing suitable to mark; forward the body unchanged.
	return raw, nil
}

// countAnthropicBreakpoints counts the cache_control markers the client already
// placed across the cache-eligible locations: system blocks, tool definitions,
// and every message's content blocks. Used to avoid creating a 5th breakpoint.
func countAnthropicBreakpoints(root map[string]json.RawMessage) int {
	n := countCacheControlInBlocks(root["system"]) + countCacheControlInBlocks(root["tools"])
	if msgsRaw, ok := root["messages"]; ok {
		var msgs []json.RawMessage
		if json.Unmarshal(msgsRaw, &msgs) == nil {
			for _, m := range msgs {
				var mm map[string]json.RawMessage
				if json.Unmarshal(m, &mm) == nil {
					n += countCacheControlInBlocks(mm["content"])
				}
			}
		}
	}
	return n
}

// countCacheControlInBlocks counts array elements that carry a non-null
// cache_control key. A non-array (string / absent) field has none. A null array
// element decodes to a nil map and is safely skipped.
func countCacheControlInBlocks(field json.RawMessage) int {
	s := strings.TrimSpace(string(field))
	if s == "" || s[0] != '[' {
		return 0
	}
	var arr []map[string]json.RawMessage
	if json.Unmarshal(field, &arr) != nil {
		return 0
	}
	n := 0
	for _, b := range arr {
		if cc, ok := b["cache_control"]; ok && strings.TrimSpace(string(cc)) != "null" {
			n++
		}
	}
	return n
}

// attachAnthropicCacheControl returns field with a cache_control marker attached
// to its last block. field may be a JSON string (wrapped into a one-element text
// block array) or a JSON array of block objects (marker added to the last
// element). It returns (nil, nil) — so the caller can fall through to the next
// candidate — for an empty/null field, a last element that is null or not an
// object, a last block that ALREADY carries cache_control (never clobber a
// client's breakpoint or its ttl), or a block whose type cannot be cached
// (thinking/redacted_thinking/unknown). It returns (nil, err) only on malformed
// JSON.
func attachAnthropicCacheControl(field, marker json.RawMessage) (json.RawMessage, error) {
	s := strings.TrimSpace(string(field))
	if s == "" || s == "null" {
		return nil, nil
	}
	switch s[0] {
	case '"':
		var str string
		if err := json.Unmarshal(field, &str); err != nil {
			return nil, err
		}
		if str == "" {
			return nil, nil
		}
		// A bare string is implicitly a text block — always cacheable.
		return json.Marshal([]anTextBlockCC{{Type: "text", Text: str, CacheControl: marker}})
	case '[':
		var arr []json.RawMessage
		if err := json.Unmarshal(field, &arr); err != nil {
			return nil, err
		}
		if len(arr) == 0 {
			return nil, nil
		}
		var last map[string]json.RawMessage
		if err := json.Unmarshal(arr[len(arr)-1], &last); err != nil {
			return nil, err // last element is not an object; do not touch it
		}
		if last == nil {
			return nil, nil // a JSON null element — unmarkable, fall through
		}
		if _, exists := last["cache_control"]; exists {
			return nil, nil // client already declared a breakpoint here — never clobber it
		}
		if !anthropicBlockTypeCacheable(last["type"]) {
			return nil, nil // thinking/redacted_thinking/unknown — cannot carry cache_control
		}
		last["cache_control"] = marker
		nb, err := json.Marshal(last)
		if err != nil {
			return nil, err
		}
		arr[len(arr)-1] = nb
		return json.Marshal(arr)
	default:
		return nil, nil // numeric/object shape we don't expect — leave untouched
	}
}

// anthropicBlockTypeCacheable reports whether a content block's "type" value may
// carry a cache_control marker. A missing or non-string type is treated as not
// cacheable (conservative: never mark a block we can't classify).
func anthropicBlockTypeCacheable(typeField json.RawMessage) bool {
	var t string
	if json.Unmarshal(typeField, &t) != nil {
		return false
	}
	return cacheableAnthropicBlockTypes[t]
}

// Pricing reports per-1M-token costs. The cost engine is deferred, so this
// always returns ok=false.
func (a *AnthropicAdapter) Pricing(model string) (inPerM, outPerM, cacheReadPerM, cacheWritePerM float64, ok bool) {
	_ = model
	return 0, 0, 0, 0, false
}
