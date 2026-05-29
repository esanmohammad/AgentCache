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

// defaultOpenAIResponsesUpstream is the OpenAI API base URL used when
// NewOpenAIResponses is given an empty upstream.
const defaultOpenAIResponsesUpstream = "https://api.openai.com"

// OpenAIResponsesAdapter is an Adapter for the OpenAI Responses wire protocol
// (POST /v1/responses), the agent-oriented primitive OpenAI now pushes over the
// Chat Completions API. It translates the Responses JSON schema to and from the
// canonical model. See PLAN.md §5.2.
type OpenAIResponsesAdapter struct {
	upstream string
}

// NewOpenAIResponses returns an openai-responses adapter targeting upstream. An
// empty upstream defaults to https://api.openai.com.
func NewOpenAIResponses(upstream string) *OpenAIResponsesAdapter {
	if upstream == "" {
		upstream = defaultOpenAIResponsesUpstream
	}
	return &OpenAIResponsesAdapter{upstream: upstream}
}

var _ Adapter = (*OpenAIResponsesAdapter)(nil)

// Name returns the OpenAIResponses provider constant.
func (a *OpenAIResponsesAdapter) Name() Provider { return OpenAIResponses }

// Routes returns the single /v1/responses route this adapter claims.
func (a *OpenAIResponsesAdapter) Routes() []Route {
	return []Route{{Method: "POST", Path: "/v1/responses"}}
}

// Upstream returns the configured upstream base URL.
func (a *OpenAIResponsesAdapter) Upstream() string { return a.upstream }

// ModelFromPath returns "" — openai-responses carries the model in the request
// body.
func (a *OpenAIResponsesAdapter) ModelFromPath(string) string { return "" }

// ---- wire types (request) ----

// orReqContentPart is a single content part inside a message input item. The
// Responses API uses "input_text" for user/system content and "output_text" for
// echoed assistant content; both carry the text in the Text field.
type orReqContentPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

// orReqInputItem is one element of the "input" array. Its meaningful shape
// depends on Type:
//   - "message":              Role + Content (parts)
//   - "function_call":        Name + Arguments (a JSON-encoded string) + CallID
//   - "function_call_output": CallID + Output
type orReqInputItem struct {
	Type    string          `json:"type"`
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
	// function_call fields.
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
	CallID    string `json:"call_id"`
	// function_call_output field.
	Output string `json:"output"`
}

// orReqTool is a tool definition. The Responses API accepts both a flat shape
// ({name,description,parameters}) and a Chat-style nested function shape; the
// flat fields are used directly here, with a "function" fallback for the nested
// form.
type orReqTool struct {
	Type        string          `json:"type"`
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
	Function    *struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
	} `json:"function"`
}

type orRequest struct {
	Model              string          `json:"model"`
	Instructions       string          `json:"instructions"`
	Input              json.RawMessage `json:"input"`
	Tools              []orReqTool     `json:"tools"`
	Temperature        *float64        `json:"temperature"`
	TopP               *float64        `json:"top_p"`
	MaxOutputTokens    *int            `json:"max_output_tokens"`
	Stream             bool            `json:"stream"`
	PreviousResponseID string          `json:"previous_response_id"`
}

// ParseRequest decodes an OpenAI Responses request body into a CanonicalRequest.
//
// "instructions" becomes a System text block. "input" may be either a plain
// string (one user text block) or an array of items: message items become
// Messages (with text blocks from input_text/output_text parts), function_call
// items become tool_use blocks (the arguments string is decoded to its inner
// JSON), and function_call_output items become tool_result blocks.
//
// KEYING SAFETY: previous_response_id chains on opaque server-side state. To
// stop a request that merely reuses a prior response id from colliding in the
// cache with a different server-side state, the id is folded into the cache key
// by prepending a System marker block "[previous_response_id:<id>]". See notes.
func (a *OpenAIResponsesAdapter) ParseRequest(body []byte) (*CanonicalRequest, error) {
	var wire orRequest
	if err := json.Unmarshal(body, &wire); err != nil {
		return nil, fmt.Errorf("openai-responses: decode request: %w", err)
	}

	out := &CanonicalRequest{
		Provider: OpenAIResponses,
		Model:    wire.Model,
		Raw:      body,
	}

	// previous_response_id participates in the cache key (see doc comment).
	if wire.PreviousResponseID != "" {
		out.System = append(out.System, Block{
			Kind: BlockText,
			Text: "[previous_response_id:" + wire.PreviousResponseID + "]",
		})
	}

	if wire.Instructions != "" {
		out.System = append(out.System, Block{Kind: BlockText, Text: wire.Instructions})
	}

	if err := a.parseInput(wire.Input, out); err != nil {
		return nil, err
	}

	for _, t := range wire.Tools {
		name, desc, params := t.Name, t.Description, t.Parameters
		if name == "" && t.Function != nil {
			name = t.Function.Name
			desc = t.Function.Description
			params = t.Function.Parameters
		}
		out.Tools = append(out.Tools, Tool{
			Name:        name,
			Description: desc,
			Schema:      params,
		})
	}

	out.Params = Params{
		Temperature: wire.Temperature,
		TopP:        wire.TopP,
		Stream:      wire.Stream,
	}
	if wire.MaxOutputTokens != nil {
		out.Params.MaxTokens = *wire.MaxOutputTokens
	}

	return out, nil
}

// parseInput handles the polymorphic "input" field: a bare JSON string yields a
// single user message; a JSON array is decoded item-by-item.
func (a *OpenAIResponsesAdapter) parseInput(raw json.RawMessage, out *CanonicalRequest) error {
	s := strings.TrimSpace(string(raw))
	if s == "" || s == "null" {
		return nil
	}

	// String form: one user text block.
	if s[0] == '"' {
		var str string
		if err := json.Unmarshal(raw, &str); err != nil {
			return fmt.Errorf("openai-responses: decode input string: %w", err)
		}
		if str != "" {
			out.Messages = append(out.Messages, Message{
				Role:    RoleUser,
				Content: []Block{{Kind: BlockText, Text: str}},
			})
		}
		return nil
	}

	// Array form.
	if s[0] == '[' {
		var items []orReqInputItem
		if err := json.Unmarshal(raw, &items); err != nil {
			return fmt.Errorf("openai-responses: decode input items: %w", err)
		}
		for _, it := range items {
			switch it.Type {
			case "function_call":
				out.Messages = append(out.Messages, Message{
					Role: RoleAssistant,
					Content: []Block{{
						Kind:     BlockToolUse,
						ToolID:   it.CallID,
						ToolName: it.Name,
						Input:    decodeArgsString(it.Arguments),
					}},
				})
			case "function_call_output":
				out.Messages = append(out.Messages, Message{
					Role: RoleTool,
					Content: []Block{{
						Kind:    BlockToolResult,
						ToolID:  it.CallID,
						Content: it.Output,
					}},
				})
			case "message", "":
				blocks := responsesTextBlocks(it.Content)
				out.Messages = append(out.Messages, Message{
					Role:    roleFromResponses(it.Role),
					Content: blocks,
				})
			default:
				// Unknown item types are surfaced as user text when they carry
				// content, to avoid silently dropping payload that affects keying.
				blocks := responsesTextBlocks(it.Content)
				if len(blocks) > 0 {
					out.Messages = append(out.Messages, Message{
						Role:    roleFromResponses(it.Role),
						Content: blocks,
					})
				}
			}
		}
	}
	return nil
}

// decodeArgsString turns the Responses function_call "arguments" JSON-encoded
// string into the inner JSON object used as Block.Input. An empty value yields
// nil so encoders can default it to "{}".
func decodeArgsString(args string) json.RawMessage {
	if args == "" {
		return nil
	}
	return json.RawMessage(args)
}

// responsesTextBlocks extracts text blocks from a message item's "content",
// which may be a plain string or an array of input_text/output_text parts.
func responsesTextBlocks(raw json.RawMessage) []Block {
	s := strings.TrimSpace(string(raw))
	if s == "" || s == "null" {
		return nil
	}

	if s[0] == '"' {
		var str string
		if err := json.Unmarshal(raw, &str); err == nil && str != "" {
			return []Block{{Kind: BlockText, Text: str}}
		}
		return nil
	}

	if s[0] == '[' {
		var parts []orReqContentPart
		if err := json.Unmarshal(raw, &parts); err == nil {
			var blocks []Block
			for _, p := range parts {
				switch p.Type {
				case "input_text", "output_text", "text", "":
					if p.Text != "" {
						blocks = append(blocks, Block{Kind: BlockText, Text: p.Text})
					}
				}
			}
			return blocks
		}
	}
	return nil
}

// roleFromResponses maps a Responses message role onto a canonical Role.
func roleFromResponses(role string) Role {
	switch role {
	case "system", "developer":
		return RoleSystem
	case "user":
		return RoleUser
	case "assistant":
		return RoleAssistant
	case "tool":
		return RoleTool
	default:
		if role == "" {
			return RoleUser
		}
		return Role(role)
	}
}

// ---- wire types (response) ----

type orRespContentPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

// orRespOutputItem is one element of the response "output" array: an assistant
// "message" (with output_text parts) or a "function_call".
type orRespOutputItem struct {
	Type    string              `json:"type"`
	Role    string              `json:"role"`
	Content []orRespContentPart `json:"content"`
	// function_call fields.
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
	CallID    string `json:"call_id"`
	ID        string `json:"id"`
}

type orUsage struct {
	InputTokens        int `json:"input_tokens"`
	OutputTokens       int `json:"output_tokens"`
	TotalTokens        int `json:"total_tokens"`
	InputTokensDetails struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"input_tokens_details"`
	OutputTokensDetails struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
}

type orResponse struct {
	ID     string             `json:"id"`
	Object string             `json:"object"`
	Model  string             `json:"model"`
	Status string             `json:"status"`
	Output []orRespOutputItem `json:"output"`
	Usage  *orUsage           `json:"usage"`
}

// ParseResponse decodes an OpenAI Responses Response object into a
// CanonicalResponse. output_text parts become text blocks, function_call items
// become tool_use blocks, and usage (including cached input and reasoning
// tokens) is normalized. StopReason is "tool_use" when any function_call is
// present, "length" when the response was truncated (status "incomplete"),
// otherwise "stop".
func (a *OpenAIResponsesAdapter) ParseResponse(body []byte) (*CanonicalResponse, error) {
	var wire orResponse
	if err := json.Unmarshal(body, &wire); err != nil {
		return nil, fmt.Errorf("openai-responses: decode response: %w", err)
	}

	out := &CanonicalResponse{
		Model: wire.Model,
		Raw:   body,
	}

	sawToolCall := false
	for _, item := range wire.Output {
		switch item.Type {
		case "message":
			for _, p := range item.Content {
				if p.Type == "output_text" || (p.Type == "" && p.Text != "") {
					if p.Text != "" {
						out.Content = append(out.Content, Block{Kind: BlockText, Text: p.Text})
					}
				}
			}
		case "function_call":
			sawToolCall = true
			out.Content = append(out.Content, Block{
				Kind:     BlockToolUse,
				ToolID:   item.CallID,
				ToolName: item.Name,
				Input:    decodeArgsString(item.Arguments),
			})
		}
	}

	out.StopReason = responsesStopReason(wire.Status, sawToolCall)

	if wire.Usage != nil {
		out.Usage = Usage{
			InputTokens:     wire.Usage.InputTokens,
			OutputTokens:    wire.Usage.OutputTokens,
			CacheReadTokens: wire.Usage.InputTokensDetails.CachedTokens,
			ReasoningTokens: wire.Usage.OutputTokensDetails.ReasoningTokens,
		}
	}

	return out, nil
}

// responsesStopReason derives the canonical stop reason from the response status
// and whether a tool call was emitted. A tool call dominates; an "incomplete"
// status (e.g. max_output_tokens reached) maps to "length"; everything else is
// "stop".
func responsesStopReason(status string, sawToolCall bool) string {
	if sawToolCall {
		return "tool_use"
	}
	switch status {
	case "incomplete":
		return "length"
	default:
		return "stop"
	}
}

// EncodeResponse renders a CanonicalResponse as a valid /v1/responses Response
// JSON document suitable for serving from cache. Text blocks are emitted as a
// single assistant message with output_text parts; tool_use blocks become
// function_call items.
func (a *OpenAIResponsesAdapter) EncodeResponse(resp *CanonicalResponse) ([]byte, error) {
	var output []orRespOutputItem

	var parts []orRespContentPart
	for _, b := range resp.Content {
		if b.Kind == BlockText && b.Text != "" {
			parts = append(parts, orRespContentPart{Type: "output_text", Text: b.Text})
		}
	}
	if len(parts) > 0 {
		output = append(output, orRespOutputItem{
			Type:    "message",
			Role:    "assistant",
			ID:      "msg_cache",
			Content: parts,
		})
	}

	for _, b := range resp.Content {
		if b.Kind != BlockToolUse {
			continue
		}
		args := string(b.Input)
		if args == "" {
			args = "{}"
		}
		output = append(output, orRespOutputItem{
			Type:      "function_call",
			ID:        "fc_cache",
			Name:      b.ToolName,
			Arguments: args,
			CallID:    b.ToolID,
		})
	}

	wire := orResponse{
		ID:     "resp_cache",
		Object: "response",
		Model:  resp.Model,
		Status: "completed",
		Output: output,
		Usage: &orUsage{
			InputTokens:  resp.Usage.InputTokens,
			OutputTokens: resp.Usage.OutputTokens,
			TotalTokens:  resp.Usage.InputTokens + resp.Usage.OutputTokens,
		},
	}
	wire.Usage.InputTokensDetails.CachedTokens = resp.Usage.CacheReadTokens
	wire.Usage.OutputTokensDetails.ReasoningTokens = resp.Usage.ReasoningTokens

	out, err := json.Marshal(&wire)
	if err != nil {
		return nil, fmt.Errorf("openai-responses: encode response: %w", err)
	}
	return out, nil
}

// ---- streaming ----

// orStreamEvent is the union of the Responses SSE event fields this adapter
// consumes. Events are ordered by sequence_number. Only the fields relevant to
// reconstructing content and usage are decoded.
type orStreamEvent struct {
	Type           string `json:"type"`
	SequenceNumber int    `json:"sequence_number"`
	OutputIndex    int    `json:"output_index"`
	ItemID         string `json:"item_id"`
	// Text/argument fragments.
	Delta string `json:"delta"`
	// output_item.added / .done carry the item itself.
	Item *orRespOutputItem `json:"item"`
	// response.created / .completed carry the response object.
	Response *orResponse `json:"response"`
}

// accOutput accumulates a single output item across streamed events, keyed by
// output index.
type accOutput struct {
	index    int
	kind     BlockKind
	text     strings.Builder
	args     strings.Builder
	toolID   string
	toolName string
}

// DecodeStream reads a Responses SSE stream and reconstructs the full
// CanonicalResponse. Events are processed in arrival order (which the API
// guarantees matches sequence_number):
//
//	response.created                       -> model/seed
//	response.output_item.added             -> open an output slot (message/fn call)
//	response.output_text.delta             -> append text (by output_index)
//	response.function_call_arguments.delta -> append tool args (by output_index)
//	response.output_item.done              -> finalize item metadata
//	response.completed                     -> final response + usage
//
// sink is invoked for each text or argument fragment.
func (a *OpenAIResponsesAdapter) DecodeStream(r io.Reader, sink func(Delta)) (*CanonicalResponse, error) {
	out := &CanonicalResponse{}

	order := make([]int, 0, 4)
	items := make(map[int]*accOutput)
	getItem := func(idx int) *accOutput {
		acc, ok := items[idx]
		if !ok {
			acc = &accOutput{index: idx}
			items[idx] = acc
			order = append(order, idx)
		}
		return acc
	}

	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		// Responses SSE interleaves "event:" and "data:" lines; only the JSON
		// payload on data lines is needed since each carries its own "type".
		if line == "" || !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "" || payload == "[DONE]" {
			continue
		}

		var ev orStreamEvent
		if err := json.Unmarshal([]byte(payload), &ev); err != nil {
			return nil, fmt.Errorf("openai-responses: decode stream event: %w", err)
		}

		switch ev.Type {
		case "response.created":
			if ev.Response != nil && ev.Response.Model != "" {
				out.Model = ev.Response.Model
			}

		case "response.output_item.added":
			acc := getItem(ev.OutputIndex)
			if ev.Item != nil {
				switch ev.Item.Type {
				case "function_call":
					acc.kind = BlockToolUse
					acc.toolID = ev.Item.CallID
					acc.toolName = ev.Item.Name
					if ev.Item.Arguments != "" {
						acc.args.WriteString(ev.Item.Arguments)
					}
				default:
					acc.kind = BlockText
				}
			}

		case "response.output_text.delta":
			acc := getItem(ev.OutputIndex)
			if acc.kind == "" {
				acc.kind = BlockText
			}
			if ev.Delta != "" {
				acc.text.WriteString(ev.Delta)
				sink(Delta{Kind: BlockText, Text: ev.Delta, Index: ev.OutputIndex})
			}

		case "response.function_call_arguments.delta":
			acc := getItem(ev.OutputIndex)
			acc.kind = BlockToolUse
			if ev.Delta != "" {
				acc.args.WriteString(ev.Delta)
				sink(Delta{
					Kind:     BlockToolUse,
					ToolID:   acc.toolID,
					ToolName: acc.toolName,
					ArgsJSON: ev.Delta,
					Index:    ev.OutputIndex,
				})
			}

		case "response.output_item.done":
			acc := getItem(ev.OutputIndex)
			if ev.Item != nil {
				switch ev.Item.Type {
				case "function_call":
					acc.kind = BlockToolUse
					if ev.Item.CallID != "" {
						acc.toolID = ev.Item.CallID
					}
					if ev.Item.Name != "" {
						acc.toolName = ev.Item.Name
					}
				case "message":
					if acc.kind == "" {
						acc.kind = BlockText
					}
				}
			}

		case "response.completed":
			if ev.Response != nil {
				if ev.Response.Model != "" {
					out.Model = ev.Response.Model
				}
				out.StopReason = responsesStopReason(ev.Response.Status, hasFunctionCall(ev.Response.Output))
				if ev.Response.Usage != nil {
					out.Usage = Usage{
						InputTokens:     ev.Response.Usage.InputTokens,
						OutputTokens:    ev.Response.Usage.OutputTokens,
						CacheReadTokens: ev.Response.Usage.InputTokensDetails.CachedTokens,
						ReasoningTokens: ev.Response.Usage.OutputTokensDetails.ReasoningTokens,
					}
				}
			}
		}
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("openai-responses: read stream: %w", err)
	}

	sawTool := false
	for _, idx := range order {
		acc := items[idx]
		switch acc.kind {
		case BlockToolUse:
			sawTool = true
			args := acc.args.String()
			if args == "" {
				args = "{}"
			}
			out.Content = append(out.Content, Block{
				Kind:     BlockToolUse,
				ToolID:   acc.toolID,
				ToolName: acc.toolName,
				Input:    json.RawMessage(args),
			})
		default:
			if acc.text.Len() > 0 {
				out.Content = append(out.Content, Block{Kind: BlockText, Text: acc.text.String()})
			}
		}
	}

	// If response.completed didn't set a stop reason, fall back to the assembled
	// content (a tool call implies tool_use, otherwise stop).
	if out.StopReason == "" {
		out.StopReason = responsesStopReason("", sawTool)
	}

	return out, nil
}

// hasFunctionCall reports whether any output item is a function_call.
func hasFunctionCall(items []orRespOutputItem) bool {
	for _, it := range items {
		if it.Type == "function_call" {
			return true
		}
	}
	return false
}

// EncodeStream emits a synthetic Responses SSE stream that reproduces resp by
// replaying the documented event sequence: response.created, then per output
// item response.output_item.added -> (output_text.delta |
// function_call_arguments.delta) -> output_item.done, then response.completed
// carrying the final response and usage. PacePolicy is honored and, if w
// implements http.Flusher, the writer is flushed after each event.
func (a *OpenAIResponsesAdapter) EncodeStream(resp *CanonicalResponse, w io.Writer, pace PacePolicy) error {
	flusher, _ := w.(http.Flusher)
	seq := 0

	emit := func(eventName string, payload any) error {
		b, err := json.Marshal(payload)
		if err != nil {
			return fmt.Errorf("openai-responses: encode stream event: %w", err)
		}
		if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", eventName, b); err != nil {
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
	nextSeq := func() int { s := seq; seq++; return s }

	// response.created
	created := orResponse{
		ID:     "resp_cache",
		Object: "response",
		Model:  resp.Model,
		Status: "in_progress",
	}
	if err := emit("response.created", map[string]any{
		"type":            "response.created",
		"sequence_number": nextSeq(),
		"response":        created,
	}); err != nil {
		return err
	}

	outputIdx := 0
	for _, blk := range resp.Content {
		switch blk.Kind {
		case BlockText:
			if blk.Text == "" {
				continue
			}
			itemID := "msg_cache"
			if err := emit("response.output_item.added", map[string]any{
				"type":            "response.output_item.added",
				"sequence_number": nextSeq(),
				"output_index":    outputIdx,
				"item": orRespOutputItem{
					Type: "message", Role: "assistant", ID: itemID,
				},
			}); err != nil {
				return err
			}
			if err := emit("response.output_text.delta", map[string]any{
				"type":            "response.output_text.delta",
				"sequence_number": nextSeq(),
				"output_index":    outputIdx,
				"item_id":         itemID,
				"delta":           blk.Text,
			}); err != nil {
				return err
			}
			if err := emit("response.output_item.done", map[string]any{
				"type":            "response.output_item.done",
				"sequence_number": nextSeq(),
				"output_index":    outputIdx,
				"item": orRespOutputItem{
					Type: "message", Role: "assistant", ID: itemID,
					Content: []orRespContentPart{{Type: "output_text", Text: blk.Text}},
				},
			}); err != nil {
				return err
			}
			outputIdx++

		case BlockToolUse:
			args := string(blk.Input)
			if args == "" {
				args = "{}"
			}
			itemID := "fc_cache"
			if err := emit("response.output_item.added", map[string]any{
				"type":            "response.output_item.added",
				"sequence_number": nextSeq(),
				"output_index":    outputIdx,
				"item": orRespOutputItem{
					Type: "function_call", ID: itemID,
					Name: blk.ToolName, CallID: blk.ToolID,
				},
			}); err != nil {
				return err
			}
			if err := emit("response.function_call_arguments.delta", map[string]any{
				"type":            "response.function_call_arguments.delta",
				"sequence_number": nextSeq(),
				"output_index":    outputIdx,
				"item_id":         itemID,
				"delta":           args,
			}); err != nil {
				return err
			}
			if err := emit("response.output_item.done", map[string]any{
				"type":            "response.output_item.done",
				"sequence_number": nextSeq(),
				"output_index":    outputIdx,
				"item": orRespOutputItem{
					Type: "function_call", ID: itemID,
					Name: blk.ToolName, Arguments: args, CallID: blk.ToolID,
				},
			}); err != nil {
				return err
			}
			outputIdx++
		}
	}

	// response.completed with the final response object and usage.
	final := orResponse{
		ID:     "resp_cache",
		Object: "response",
		Model:  resp.Model,
		Status: "completed",
		Output: encodeOutputItems(resp),
	}
	if hasUsage(resp.Usage) {
		u := &orUsage{
			InputTokens:  resp.Usage.InputTokens,
			OutputTokens: resp.Usage.OutputTokens,
			TotalTokens:  resp.Usage.InputTokens + resp.Usage.OutputTokens,
		}
		u.InputTokensDetails.CachedTokens = resp.Usage.CacheReadTokens
		u.OutputTokensDetails.ReasoningTokens = resp.Usage.ReasoningTokens
		final.Usage = u
	}
	if err := emit("response.completed", map[string]any{
		"type":            "response.completed",
		"sequence_number": nextSeq(),
		"response":        final,
	}); err != nil {
		return err
	}

	return nil
}

// encodeOutputItems builds the output array for the response.completed event
// from a CanonicalResponse: text blocks collapse into one assistant message,
// tool_use blocks become function_call items.
func encodeOutputItems(resp *CanonicalResponse) []orRespOutputItem {
	var output []orRespOutputItem

	var parts []orRespContentPart
	for _, b := range resp.Content {
		if b.Kind == BlockText && b.Text != "" {
			parts = append(parts, orRespContentPart{Type: "output_text", Text: b.Text})
		}
	}
	if len(parts) > 0 {
		output = append(output, orRespOutputItem{
			Type: "message", Role: "assistant", ID: "msg_cache", Content: parts,
		})
	}
	for _, b := range resp.Content {
		if b.Kind != BlockToolUse {
			continue
		}
		args := string(b.Input)
		if args == "" {
			args = "{}"
		}
		output = append(output, orRespOutputItem{
			Type: "function_call", ID: "fc_cache",
			Name: b.ToolName, Arguments: args, CallID: b.ToolID,
		})
	}
	return output
}

// InjectPrefixCache returns the request body unchanged. Like Chat Completions,
// the Responses API performs prefix caching automatically for sufficiently
// long, stable prefixes (Pattern 1: normalize-only). The boundary argument is
// accepted for interface symmetry and is not used.
func (a *OpenAIResponsesAdapter) InjectPrefixCache(req *CanonicalRequest, boundary int) []byte {
	_ = boundary
	if req == nil {
		return nil
	}
	return req.Raw
}

// Pricing reports per-1M-token costs. The cost engine is deferred, so this
// always returns ok=false.
func (a *OpenAIResponsesAdapter) Pricing(model string) (inPerM, outPerM, cacheReadPerM, cacheWritePerM float64, ok bool) {
	_ = model
	return 0, 0, 0, 0, false
}
