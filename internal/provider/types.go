// Package provider defines the canonical, provider-neutral data model that all
// wire adapters parse into and encode out of. See PLAN.md §4.
package provider

import "encoding/json"

// Provider identifies a wire protocol (not a framework). ADK is cached for free
// because it speaks one of these underneath. See PLAN.md §0.
type Provider string

const (
	OpenAIChat      Provider = "openai-chat"
	OpenAIResponses Provider = "openai-responses"
	Anthropic       Provider = "anthropic"
	Gemini          Provider = "gemini"
)

// Role is the speaker of a message.
type Role string

const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// BlockKind discriminates the content of a Block.
type BlockKind string

const (
	BlockText       BlockKind = "text"
	BlockToolUse    BlockKind = "tool_use"
	BlockToolResult BlockKind = "tool_result"
	BlockReasoning  BlockKind = "reasoning"
)

// Block is a single piece of message content. Only the fields relevant to Kind
// are populated.
type Block struct {
	Kind     BlockKind       `json:"kind"`
	Text     string          `json:"text,omitempty"`      // text / reasoning
	ToolID   string          `json:"tool_id,omitempty"`   // tool_use.id / tool_result.tool_use_id / openai tool_call_id
	ToolName string          `json:"tool_name,omitempty"` // tool_use.name
	Input    json.RawMessage `json:"input,omitempty"`     // tool_use args (canonicalized for keying)
	Content  string          `json:"content,omitempty"`   // tool_result content
	IsError  bool            `json:"is_error,omitempty"`  // tool_result error flag
}

// Message is a single conversational turn.
type Message struct {
	Role    Role    `json:"role"`
	Content []Block `json:"content"`
}

// Tool is a function/tool definition exposed to the model.
type Tool struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Schema      json.RawMessage `json:"schema,omitempty"` // JSON Schema; hashed -> tool_version
}

// Params holds generation parameters that participate in keying.
type Params struct {
	Temperature *float64 `json:"temperature,omitempty"`
	TopP        *float64 `json:"top_p,omitempty"`
	MaxTokens   int      `json:"max_tokens,omitempty"`
	Stream      bool     `json:"stream,omitempty"`
	Stop        []string `json:"stop,omitempty"`
}

// CanonicalRequest is the provider-neutral representation of an inbound request.
type CanonicalRequest struct {
	Provider Provider  `json:"provider"`
	Model    string    `json:"model"`
	System   []Block   `json:"system,omitempty"`
	Messages []Message `json:"messages"`
	Tools    []Tool    `json:"tools,omitempty"`
	Params   Params    `json:"params"`
	Tenant   string    `json:"tenant"` // from auth; salts every cache key
	Raw      []byte    `json:"-"`      // original body (passthrough fidelity / replay base)
}

// Usage captures token accounting, including provider native-cache fields.
type Usage struct {
	InputTokens      int `json:"input_tokens"`
	OutputTokens     int `json:"output_tokens"`
	CacheReadTokens  int `json:"cache_read_tokens"`
	CacheWriteTokens int `json:"cache_write_tokens"`
	ReasoningTokens  int `json:"reasoning_tokens"`
}

// CanonicalResponse is the provider-neutral representation of an upstream response.
type CanonicalResponse struct {
	Model        string   `json:"model"`
	Content      []Block  `json:"content"`     // assistant blocks (text/tool_use/reasoning)
	StopReason   string   `json:"stop_reason"` // normalized: stop|tool_use|length|safety
	Usage        Usage    `json:"usage"`
	Raw          []byte   `json:"raw,omitempty"`           // canonical full body for exact replay
	StreamChunks [][]byte `json:"stream_chunks,omitempty"` // optional: original wire chunks for byte-exact replay
	// StreamMediaType is the upstream Content-Type captured when a streamed
	// response was decoded (e.g. "text/event-stream; charset=utf-8"). Replay-on-hit
	// reuses it so the cached stream's response headers match the original; empty
	// for responses captured on the non-stream path.
	StreamMediaType string `json:"stream_media_type,omitempty"`
	CreatedUnix     int64  `json:"created_unix"` // set by caller at store time
}
