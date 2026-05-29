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

// defaultOpenAIUpstream is the OpenAI API base URL used when NewOpenAIChat is
// given an empty upstream.
const defaultOpenAIUpstream = "https://api.openai.com"

// OpenAIChat is an Adapter for the OpenAI Chat Completions wire protocol
// (POST /v1/chat/completions). It translates the OpenAI chat JSON schema to and
// from the canonical model. See PLAN.md §5.
type OpenAIChatAdapter struct {
	upstream string
}

// NewOpenAIChat returns an OpenAIChat adapter targeting upstream. An empty
// upstream defaults to https://api.openai.com.
func NewOpenAIChat(upstream string) *OpenAIChatAdapter {
	if upstream == "" {
		upstream = defaultOpenAIUpstream
	}
	return &OpenAIChatAdapter{upstream: upstream}
}

var _ Adapter = (*OpenAIChatAdapter)(nil)

// Name returns the OpenAIChat provider constant.
func (a *OpenAIChatAdapter) Name() Provider { return OpenAIChat }

// Routes returns the single chat-completions route this adapter claims.
func (a *OpenAIChatAdapter) Routes() []Route {
	return []Route{{Method: "POST", Path: "/v1/chat/completions"}}
}

// Upstream returns the configured upstream base URL.
func (a *OpenAIChatAdapter) Upstream() string { return a.upstream }

// ModelFromPath returns "" — openai-chat carries the model in the request body.
func (a *OpenAIChatAdapter) ModelFromPath(string) string { return "" }

// ---- wire types (request) ----

type ocReqToolCallFunc struct {
	Name string `json:"name"`
	// Arguments is a JSON-encoded string per the OpenAI chat API (e.g.
	// "{\"city\":\"Paris\"}"), so decoding it as a Go string yields the inner
	// JSON object, which becomes the canonical Block.Input.
	Arguments string `json:"arguments"`
}

type ocReqToolCall struct {
	ID       string            `json:"id"`
	Type     string            `json:"type"`
	Function ocReqToolCallFunc `json:"function"`
}

type ocReqMessage struct {
	Role       string          `json:"role"`
	Content    json.RawMessage `json:"content"`
	ToolCalls  []ocReqToolCall `json:"tool_calls"`
	ToolCallID string          `json:"tool_call_id"`
}

type ocReqToolFunc struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
}

type ocReqTool struct {
	Type     string        `json:"type"`
	Function ocReqToolFunc `json:"function"`
}

type ocRequest struct {
	Model               string          `json:"model"`
	Messages            []ocReqMessage  `json:"messages"`
	Tools               []ocReqTool     `json:"tools"`
	Temperature         *float64        `json:"temperature"`
	TopP                *float64        `json:"top_p"`
	MaxTokens           *int            `json:"max_tokens"`
	MaxCompletionTokens *int            `json:"max_completion_tokens"`
	Stream              bool            `json:"stream"`
	Stop                json.RawMessage `json:"stop"`
}

// ParseRequest decodes an OpenAI chat-completions request body into a
// CanonicalRequest. System messages are collected into System; user/assistant
// content and tool messages become Messages; tools[].function entries become
// Tools. The original body is preserved in Raw.
func (a *OpenAIChatAdapter) ParseRequest(body []byte) (*CanonicalRequest, error) {
	var wire ocRequest
	if err := json.Unmarshal(body, &wire); err != nil {
		return nil, fmt.Errorf("openai-chat: decode request: %w", err)
	}

	out := &CanonicalRequest{
		Provider: OpenAIChat,
		Model:    wire.Model,
		Raw:      body,
	}

	for _, m := range wire.Messages {
		switch m.Role {
		case "system":
			out.System = append(out.System, textBlocksFromContent(m.Content)...)
		case "user":
			out.Messages = append(out.Messages, Message{
				Role:    RoleUser,
				Content: textBlocksFromContent(m.Content),
			})
		case "assistant":
			blocks := textBlocksFromContent(m.Content)
			for _, tc := range m.ToolCalls {
				blocks = append(blocks, Block{
					Kind:     BlockToolUse,
					ToolID:   tc.ID,
					ToolName: tc.Function.Name,
					Input:    json.RawMessage(tc.Function.Arguments),
				})
			}
			out.Messages = append(out.Messages, Message{
				Role:    RoleAssistant,
				Content: blocks,
			})
		case "tool":
			out.Messages = append(out.Messages, Message{
				Role: RoleTool,
				Content: []Block{{
					Kind:    BlockToolResult,
					ToolID:  m.ToolCallID,
					Content: stringFromContent(m.Content),
				}},
			})
		default:
			// Unknown roles are passed through as user text to avoid data loss.
			out.Messages = append(out.Messages, Message{
				Role:    Role(m.Role),
				Content: textBlocksFromContent(m.Content),
			})
		}
	}

	for _, t := range wire.Tools {
		out.Tools = append(out.Tools, Tool{
			Name:        t.Function.Name,
			Description: t.Function.Description,
			Schema:      json.RawMessage(t.Function.Parameters),
		})
	}

	out.Params = Params{
		Temperature: wire.Temperature,
		TopP:        wire.TopP,
		Stream:      wire.Stream,
		Stop:        parseStop(wire.Stop),
	}
	switch {
	case wire.MaxTokens != nil:
		out.Params.MaxTokens = *wire.MaxTokens
	case wire.MaxCompletionTokens != nil:
		out.Params.MaxTokens = *wire.MaxCompletionTokens
	}

	return out, nil
}

// textBlocksFromContent converts an OpenAI message "content" field into text
// blocks. content may be a JSON string or an array of content parts; only text
// parts are surfaced. A nil/null content yields no blocks.
func textBlocksFromContent(raw json.RawMessage) []Block {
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

	// Array-of-parts form.
	if s[0] == '[' {
		var parts []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		}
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

// stringFromContent extracts a plain string from an OpenAI content field,
// flattening text parts when content is an array.
func stringFromContent(raw json.RawMessage) string {
	blocks := textBlocksFromContent(raw)
	if len(blocks) == 0 {
		return ""
	}
	var sb strings.Builder
	for _, b := range blocks {
		sb.WriteString(b.Text)
	}
	return sb.String()
}

// parseStop normalizes the OpenAI "stop" field, which may be a single string or
// an array of strings, into a []string.
func parseStop(raw json.RawMessage) []string {
	s := strings.TrimSpace(string(raw))
	if s == "" || s == "null" {
		return nil
	}
	if s[0] == '"' {
		var one string
		if err := json.Unmarshal(raw, &one); err == nil {
			return []string{one}
		}
		return nil
	}
	if s[0] == '[' {
		var many []string
		if err := json.Unmarshal(raw, &many); err == nil {
			return many
		}
	}
	return nil
}

// ---- wire types (response) ----

type ocRespToolCallFunc struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type ocRespToolCall struct {
	ID       string             `json:"id"`
	Type     string             `json:"type"`
	Function ocRespToolCallFunc `json:"function"`
}

type ocRespMessage struct {
	Role      string           `json:"role"`
	Content   string           `json:"content"`
	ToolCalls []ocRespToolCall `json:"tool_calls"`
}

type ocRespChoice struct {
	Index        int           `json:"index"`
	Message      ocRespMessage `json:"message"`
	FinishReason string        `json:"finish_reason"`
}

type ocUsage struct {
	PromptTokens        int `json:"prompt_tokens"`
	CompletionTokens    int `json:"completion_tokens"`
	TotalTokens         int `json:"total_tokens"`
	PromptTokensDetails struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
}

type ocResponse struct {
	ID      string         `json:"id"`
	Object  string         `json:"object"`
	Created int64          `json:"created"`
	Model   string         `json:"model"`
	Choices []ocRespChoice `json:"choices"`
	Usage   *ocUsage       `json:"usage"`
}

// ParseResponse decodes an OpenAI chat.completion response body into a
// CanonicalResponse. The first choice's message is mapped to Content (text plus
// tool_use blocks); finish_reason and usage are normalized.
func (a *OpenAIChatAdapter) ParseResponse(body []byte) (*CanonicalResponse, error) {
	var wire ocResponse
	if err := json.Unmarshal(body, &wire); err != nil {
		return nil, fmt.Errorf("openai-chat: decode response: %w", err)
	}

	out := &CanonicalResponse{
		Model:       wire.Model,
		CreatedUnix: wire.Created,
		Raw:         body,
	}

	if len(wire.Choices) > 0 {
		c := wire.Choices[0]
		if c.Message.Content != "" {
			out.Content = append(out.Content, Block{Kind: BlockText, Text: c.Message.Content})
		}
		for _, tc := range c.Message.ToolCalls {
			out.Content = append(out.Content, Block{
				Kind:     BlockToolUse,
				ToolID:   tc.ID,
				ToolName: tc.Function.Name,
				Input:    json.RawMessage(tc.Function.Arguments),
			})
		}
		out.StopReason = normalizeFinishReason(c.FinishReason)
	}

	if wire.Usage != nil {
		out.Usage = Usage{
			InputTokens:     wire.Usage.PromptTokens,
			OutputTokens:    wire.Usage.CompletionTokens,
			CacheReadTokens: wire.Usage.PromptTokensDetails.CachedTokens,
			ReasoningTokens: wire.Usage.CompletionTokensDetails.ReasoningTokens,
		}
	}

	return out, nil
}

// normalizeFinishReason maps an OpenAI finish_reason to the canonical
// stop-reason vocabulary (stop|tool_use|length|safety). Unknown values pass
// through unchanged.
func normalizeFinishReason(r string) string {
	switch r {
	case "stop":
		return "stop"
	case "length":
		return "length"
	case "tool_calls", "function_call":
		return "tool_use"
	case "content_filter":
		return "safety"
	default:
		return r
	}
}

// denormalizeFinishReason maps a canonical stop reason back to the OpenAI
// finish_reason vocabulary for response encoding.
func denormalizeFinishReason(r string) string {
	switch r {
	case "stop":
		return "stop"
	case "length":
		return "length"
	case "tool_use":
		return "tool_calls"
	case "safety":
		return "content_filter"
	case "":
		return "stop"
	default:
		return r
	}
}

// EncodeResponse renders a CanonicalResponse as a minimal but valid OpenAI
// chat.completion JSON document suitable for serving from cache.
func (a *OpenAIChatAdapter) EncodeResponse(resp *CanonicalResponse) ([]byte, error) {
	msg := ocRespMessage{Role: "assistant"}

	var text strings.Builder
	for _, b := range resp.Content {
		switch b.Kind {
		case BlockText:
			text.WriteString(b.Text)
		case BlockToolUse:
			args := string(b.Input)
			if args == "" {
				args = "{}"
			}
			msg.ToolCalls = append(msg.ToolCalls, ocRespToolCall{
				ID:   b.ToolID,
				Type: "function",
				Function: ocRespToolCallFunc{
					Name:      b.ToolName,
					Arguments: args,
				},
			})
		}
	}
	msg.Content = text.String()

	wire := ocResponse{
		ID:      "chatcmpl-cache",
		Object:  "chat.completion",
		Created: resp.CreatedUnix,
		Model:   resp.Model,
		Choices: []ocRespChoice{{
			Index:        0,
			Message:      msg,
			FinishReason: denormalizeFinishReason(resp.StopReason),
		}},
		Usage: &ocUsage{
			PromptTokens:     resp.Usage.InputTokens,
			CompletionTokens: resp.Usage.OutputTokens,
			TotalTokens:      resp.Usage.InputTokens + resp.Usage.OutputTokens,
		},
	}
	wire.Usage.PromptTokensDetails.CachedTokens = resp.Usage.CacheReadTokens
	wire.Usage.CompletionTokensDetails.ReasoningTokens = resp.Usage.ReasoningTokens

	out, err := json.Marshal(&wire)
	if err != nil {
		return nil, fmt.Errorf("openai-chat: encode response: %w", err)
	}
	return out, nil
}

// ---- streaming ----

type ocStreamToolCall struct {
	Index    int    `json:"index"`
	ID       string `json:"id,omitempty"`
	Type     string `json:"type,omitempty"`
	Function struct {
		Name      string `json:"name,omitempty"`
		Arguments string `json:"arguments,omitempty"`
	} `json:"function"`
}

type ocStreamDelta struct {
	Role      string             `json:"role,omitempty"`
	Content   string             `json:"content,omitempty"`
	ToolCalls []ocStreamToolCall `json:"tool_calls,omitempty"`
}

type ocStreamChoice struct {
	Index        int           `json:"index"`
	Delta        ocStreamDelta `json:"delta"`
	FinishReason *string       `json:"finish_reason"`
}

type ocStreamChunk struct {
	ID      string           `json:"id,omitempty"`
	Object  string           `json:"object,omitempty"`
	Created int64            `json:"created,omitempty"`
	Model   string           `json:"model,omitempty"`
	Choices []ocStreamChoice `json:"choices"`
	Usage   *ocUsage         `json:"usage,omitempty"`
}

// accToolCall accumulates a streamed tool call across deltas.
type accToolCall struct {
	id   string
	name string
	args strings.Builder
}

// DecodeStream reads an OpenAI SSE stream (lines of "data: {json}" terminated by
// "data: [DONE]"), invoking sink for each text or tool-argument fragment, and
// returns the fully assembled CanonicalResponse. Tool calls are accumulated by
// index (name arrives first, arguments are appended). Usage, if present in a
// final chunk, is captured.
func (a *OpenAIChatAdapter) DecodeStream(r io.Reader, sink func(Delta)) (*CanonicalResponse, error) {
	out := &CanonicalResponse{}

	var text strings.Builder
	// Preserve first-seen order of tool-call indices for deterministic output.
	toolOrder := make([]int, 0, 4)
	tools := make(map[int]*accToolCall)
	var finish string

	sc := bufio.NewScanner(r)
	// Allow generous line sizes for large tool-argument fragments.
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "[DONE]" {
			break
		}

		var chunk ocStreamChunk
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			return nil, fmt.Errorf("openai-chat: decode stream chunk: %w", err)
		}

		if chunk.Model != "" {
			out.Model = chunk.Model
		}
		if chunk.Created != 0 {
			out.CreatedUnix = chunk.Created
		}
		if chunk.Usage != nil {
			out.Usage = Usage{
				InputTokens:     chunk.Usage.PromptTokens,
				OutputTokens:    chunk.Usage.CompletionTokens,
				CacheReadTokens: chunk.Usage.PromptTokensDetails.CachedTokens,
				ReasoningTokens: chunk.Usage.CompletionTokensDetails.ReasoningTokens,
			}
		}

		if len(chunk.Choices) == 0 {
			continue
		}
		choice := chunk.Choices[0]

		if choice.Delta.Content != "" {
			text.WriteString(choice.Delta.Content)
			sink(Delta{Kind: BlockText, Text: choice.Delta.Content})
		}

		for _, tc := range choice.Delta.ToolCalls {
			acc, ok := tools[tc.Index]
			if !ok {
				acc = &accToolCall{}
				tools[tc.Index] = acc
				toolOrder = append(toolOrder, tc.Index)
			}
			if tc.ID != "" {
				acc.id = tc.ID
			}
			if tc.Function.Name != "" {
				acc.name = tc.Function.Name
			}
			if tc.Function.Arguments != "" {
				acc.args.WriteString(tc.Function.Arguments)
			}
			sink(Delta{
				Kind:     BlockToolUse,
				ToolID:   acc.id,
				ToolName: acc.name,
				ArgsJSON: tc.Function.Arguments,
				Index:    tc.Index,
			})
		}

		if choice.FinishReason != nil && *choice.FinishReason != "" {
			finish = *choice.FinishReason
		}
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("openai-chat: read stream: %w", err)
	}

	if text.Len() > 0 {
		out.Content = append(out.Content, Block{Kind: BlockText, Text: text.String()})
	}
	for _, idx := range toolOrder {
		acc := tools[idx]
		args := acc.args.String()
		if args == "" {
			args = "{}"
		}
		out.Content = append(out.Content, Block{
			Kind:     BlockToolUse,
			ToolID:   acc.id,
			ToolName: acc.name,
			Input:    json.RawMessage(args),
		})
	}
	out.StopReason = normalizeFinishReason(finish)

	return out, nil
}

// EncodeStream emits a synthetic OpenAI SSE stream that reproduces resp: an
// opening role chunk, one content chunk per text block, tool-call chunks, and a
// final chunk carrying finish_reason (and usage, when present), followed by
// "data: [DONE]". When pace is not Instant it sleeps pace.PerChunkMS between
// chunks. If w implements http.Flusher it is flushed after every chunk.
func (a *OpenAIChatAdapter) EncodeStream(resp *CanonicalResponse, w io.Writer, pace PacePolicy) error {
	flusher, _ := w.(http.Flusher)

	id := "chatcmpl-cache"
	created := resp.CreatedUnix
	model := resp.Model

	emit := func(chunk ocStreamChunk) error {
		b, err := json.Marshal(&chunk)
		if err != nil {
			return fmt.Errorf("openai-chat: encode stream chunk: %w", err)
		}
		if _, err := fmt.Fprintf(w, "data: %s\n\n", b); err != nil {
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

	base := func() ocStreamChunk {
		return ocStreamChunk{
			ID:      id,
			Object:  "chat.completion.chunk",
			Created: created,
			Model:   model,
		}
	}

	// Opening role chunk.
	open := base()
	open.Choices = []ocStreamChoice{{Index: 0, Delta: ocStreamDelta{Role: "assistant"}}}
	if err := emit(open); err != nil {
		return err
	}

	toolIdx := 0
	for _, blk := range resp.Content {
		switch blk.Kind {
		case BlockText:
			if blk.Text == "" {
				continue
			}
			c := base()
			c.Choices = []ocStreamChoice{{Index: 0, Delta: ocStreamDelta{Content: blk.Text}}}
			if err := emit(c); err != nil {
				return err
			}
		case BlockToolUse:
			args := string(blk.Input)
			if args == "" {
				args = "{}"
			}
			tc := ocStreamToolCall{
				Index: toolIdx,
				ID:    blk.ToolID,
				Type:  "function",
			}
			tc.Function.Name = blk.ToolName
			tc.Function.Arguments = args
			c := base()
			c.Choices = []ocStreamChoice{{
				Index: 0,
				Delta: ocStreamDelta{ToolCalls: []ocStreamToolCall{tc}},
			}}
			if err := emit(c); err != nil {
				return err
			}
			toolIdx++
		}
	}

	// Final chunk: empty delta, finish_reason, and usage if any was recorded.
	finish := denormalizeFinishReason(resp.StopReason)
	final := base()
	final.Choices = []ocStreamChoice{{Index: 0, Delta: ocStreamDelta{}, FinishReason: &finish}}
	if hasUsage(resp.Usage) {
		u := &ocUsage{
			PromptTokens:     resp.Usage.InputTokens,
			CompletionTokens: resp.Usage.OutputTokens,
			TotalTokens:      resp.Usage.InputTokens + resp.Usage.OutputTokens,
		}
		u.PromptTokensDetails.CachedTokens = resp.Usage.CacheReadTokens
		u.CompletionTokensDetails.ReasoningTokens = resp.Usage.ReasoningTokens
		final.Usage = u
	}
	if err := emit(final); err != nil {
		return err
	}

	if _, err := io.WriteString(w, "data: [DONE]\n\n"); err != nil {
		return err
	}
	if flusher != nil {
		flusher.Flush()
	}
	return nil
}

// hasUsage reports whether u carries any non-zero token counts.
func hasUsage(u Usage) bool {
	return u.InputTokens != 0 || u.OutputTokens != 0 ||
		u.CacheReadTokens != 0 || u.CacheWriteTokens != 0 || u.ReasoningTokens != 0
}

// InjectPrefixCache returns the request body unchanged. OpenAI performs prefix
// caching automatically for sufficiently long, stable prefixes, so the adapter
// only needs the canonicalized body (Pattern 1: normalize-only). The boundary
// argument is accepted for interface symmetry and is not used.
func (a *OpenAIChatAdapter) InjectPrefixCache(req *CanonicalRequest, boundary int) []byte {
	_ = boundary
	if req == nil {
		return nil
	}
	return req.Raw
}

// Pricing reports per-1M-token costs. The cost engine is deferred, so this
// always returns ok=false.
func (a *OpenAIChatAdapter) Pricing(model string) (inPerM, outPerM, cacheReadPerM, cacheWritePerM float64, ok bool) {
	_ = model
	return 0, 0, 0, 0, false
}
