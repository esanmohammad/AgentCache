// Package verify provides a second-stage SERVE VERIFIER for the semantic cache
// lane (PLAN_V2 Tier-0 #1). The measured ONNX run proved that embedding cosine
// alone CANNOT separate entity-swap near-duplicates ("capital of Germany" outscores
// a genuine reword of "...France"), so a cosine-gated semantic lane cannot serve
// live without false positives. This package adds a content-aware second gate: on a
// would-be live hit that already cleared the cosine threshold, an LLM judge reads
// the NEW request and the CACHED ANSWER and decides whether the answer actually
// applies. It is a VETO — it can only turn a hit into a miss (fail toward
// forwarding) — so it can never CAUSE a false positive, only prevent one.
//
// LLMJudge calls any OpenAI-compatible POST /v1/chat/completions endpoint, so it is
// pure-Go (net/http; no new dependency) and works with a local Ollama / vLLM server
// (free, private, low-latency) or a cloud model. It mirrors the credential-safety of
// internal/embed/remote.go: the key is read once from an env var, NEVER logged and
// NEVER placed in an error, redirects are refused, and the response read is bounded.
package verify

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
	"unicode"
)

const (
	defaultJudgeTimeout = 5 * time.Second
	// maxJudgeInputChars bounds each of (query, answer) sent to the judge so one
	// pathological request can't blow up the prompt; an entity/topic mismatch is
	// almost always visible in the head of the text.
	maxJudgeInputChars = 4000
	maxJudgeRespBytes  = 1 << 20
	maxJudgeErrSnippet = 256
)

// judgeSystem instructs the model to validate cache applicability. The framing is
// ANSWER-GROUNDED ("does this cached answer answer the new request?") rather than
// abstract question-equivalence — measured to be both more accurate on entity swaps
// and more tolerant of genuine rewordings (a strict "same wording" framing
// false-vetoes real paraphrases).
const judgeSystem = "You validate a response cache, and serving a WRONG answer is costly — so when in " +
	"doubt, reject. A user sent a NEW request, and a CACHED ANSWER from an earlier, similar request is " +
	"provided. The new request often looks similar but differs in a crucial detail — a different entity, " +
	"place, person, number, field, metric, or sub-question. Answer YES only if you are CONFIDENT the cached " +
	"answer is a correct AND complete answer to THIS new request, addressing its specific details. If the " +
	"answer is wrong, incomplete, about a different specific, or you are at all unsure, answer NO. Reply " +
	"with exactly one word: YES or NO."

// LLMJudge is a ServeVerifier backed by an OpenAI-compatible chat endpoint. It is
// immutable after construction and safe for concurrent use.
type LLMJudge struct {
	client   *http.Client
	endpoint string
	model    string
	apiKey   string // from APIKeyEnv at construction; NEVER logged or returned in an error
}

// Config parameterises the judge. Endpoint and Model are required.
type Config struct {
	Endpoint  string
	Model     string
	APIKeyEnv string
	Timeout   time.Duration
}

// New builds the LLM judge. The API key (if APIKeyEnv is set) is read once here;
// an empty named variable fails loud rather than silently calling an authenticated
// endpoint with no credential.
func New(c Config) (*LLMJudge, error) {
	if strings.TrimSpace(c.Endpoint) == "" {
		return nil, fmt.Errorf("verify(llm): endpoint is required (an OpenAI-compatible /v1/chat/completions URL)")
	}
	if strings.TrimSpace(c.Model) == "" {
		return nil, fmt.Errorf("verify(llm): model is required")
	}
	var key string
	if c.APIKeyEnv != "" {
		key = strings.TrimSpace(os.Getenv(c.APIKeyEnv))
		if key == "" {
			return nil, fmt.Errorf("verify(llm): api_key_env=%q is set but that environment variable is empty", c.APIKeyEnv)
		}
	}
	timeout := c.Timeout
	if timeout <= 0 {
		timeout = defaultJudgeTimeout
	}
	return &LLMJudge{
		client: &http.Client{
			Timeout: timeout,
			// Refuse redirects (fail-closed for the credential): a chat endpoint never
			// 3xx-redirects, and following one could forward the Authorization header.
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
		endpoint: c.Endpoint,
		model:    c.Model,
		apiKey:   key,
	}, nil
}

type chatReq struct {
	Model       string    `json:"model"`
	Temperature float64   `json:"temperature"`
	Messages    []chatMsg `json:"messages"`
}
type chatMsg struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}
type chatResp struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error,omitempty"`
}

// Verify reports whether the cached answer correctly answers query (true => safe to
// serve). It is a veto: a NO, an unparseable verdict, or any error returns false so
// the semantic lane forwards instead of serving. ctx carries the caller's deadline.
func (j *LLMJudge) Verify(ctx context.Context, query, answer string) (bool, error) {
	body, err := json.Marshal(chatReq{
		Model:       j.model,
		Temperature: 0,
		Messages: []chatMsg{
			{Role: "system", Content: judgeSystem},
			{Role: "user", Content: fmt.Sprintf(
				"NEW request:\n%s\n\nCACHED ANSWER:\n%s\n\nDoes the cached answer correctly answer the NEW request? Reply YES or NO.",
				truncate(query), truncate(answer))},
		},
	})
	if err != nil {
		return false, fmt.Errorf("verify(llm): marshal: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, j.endpoint, bytes.NewReader(body))
	if err != nil {
		return false, fmt.Errorf("verify(llm): new request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	if j.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+j.apiKey)
	}
	resp, err := j.client.Do(req)
	if err != nil {
		return false, fmt.Errorf("verify(llm): request: %w", err) // url.Error carries no header → no key leak
	}
	defer func() { _ = resp.Body.Close() }()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxJudgeRespBytes))
	if resp.StatusCode != http.StatusOK {
		return false, fmt.Errorf("verify(llm): endpoint returned status %d: %s", resp.StatusCode, snippet(raw))
	}
	var out chatResp
	if err := json.Unmarshal(raw, &out); err != nil {
		return false, fmt.Errorf("verify(llm): decode: %w", err)
	}
	if out.Error != nil && out.Error.Message != "" {
		return false, fmt.Errorf("verify(llm): api error: %s", out.Error.Message)
	}
	if len(out.Choices) == 0 {
		return false, fmt.Errorf("verify(llm): response carried no choices")
	}
	serve, ok := parseVerdict(out.Choices[0].Message.Content)
	if !ok {
		return false, fmt.Errorf("verify(llm): unparseable verdict %q", snippet([]byte(out.Choices[0].Message.Content)))
	}
	return serve, nil
}

// parseVerdict extracts a YES/NO decision from the model's reply. It strips a
// reasoning model's <think>…</think> preamble, then tokenizes on word boundaries
// (so "no" is matched as a WORD, never as the substring inside "cannot"). A reply
// whose first word is yes/no wins (the prompt demands a one-word answer); a lone
// yes/no anywhere also decides. A reply containing BOTH standalone yes and no, or
// neither, is ambiguous → ok=false, so the caller vetoes (fail toward forwarding).
func parseVerdict(s string) (serve, ok bool) {
	if i := strings.LastIndex(s, "</think>"); i >= 0 {
		s = s[i+len("</think>"):]
	}
	toks := strings.FieldsFunc(strings.ToLower(s), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsNumber(r)
	})
	if len(toks) == 0 {
		return false, false
	}
	var hasYes, hasNo bool
	for _, t := range toks {
		switch t {
		case "yes":
			hasYes = true
		case "no":
			hasNo = true
		}
	}
	if hasYes && hasNo {
		return false, false // contradictory verdict → veto
	}
	if toks[0] == "yes" || hasYes {
		return true, true
	}
	if toks[0] == "no" || hasNo {
		return false, true
	}
	return false, false
}

func truncate(s string) string {
	if len(s) > maxJudgeInputChars {
		return s[:maxJudgeInputChars]
	}
	return s
}

func snippet(b []byte) string {
	s := strings.TrimSpace(string(b))
	if len(s) > maxJudgeErrSnippet {
		return s[:maxJudgeErrSnippet] + "…"
	}
	return s
}
