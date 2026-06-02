package verify

import (
	"context"
	"net/http"
	"os"
	"testing"
	"time"
)

// TestLLMJudgeOllamaReal is the REAL end-to-end proof (env-gated, never run in CI):
// it points the judge at a live local Ollama and shows it does what cosine cannot —
// VETO entity-swap near-duplicates while SERVING a genuine reworded paraphrase.
//
// Run it:
//
//	ollama pull gemma3:4b
//	AC_OLLAMA_VERIFY=1 go test ./internal/verify/ -run TestLLMJudgeOllamaReal -v
//
// Override the model with AC_OLLAMA_JUDGE_MODEL. The two entity-swap cases are HARD
// assertions (the safety property — preventing the false positives cosine can't);
// the paraphrase-serve case is logged (recall depends on the judge model's strength).
func TestLLMJudgeOllamaReal(t *testing.T) {
	if os.Getenv("AC_OLLAMA_VERIFY") != "1" {
		t.Skip("set AC_OLLAMA_VERIFY=1 (and have Ollama running) to run the real-judge proof")
	}
	const endpoint = "http://localhost:11434/v1/chat/completions"
	// Reachability check: skip (not fail) if Ollama isn't up.
	pingCtx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	pr, _ := http.NewRequestWithContext(pingCtx, http.MethodGet, "http://localhost:11434/api/tags", nil)
	if resp, err := http.DefaultClient.Do(pr); err != nil {
		t.Skipf("Ollama not reachable on :11434: %v", err)
	} else {
		_ = resp.Body.Close()
	}

	model := os.Getenv("AC_OLLAMA_JUDGE_MODEL")
	if model == "" {
		model = "gemma3:4b"
	}
	j, err := New(Config{Endpoint: endpoint, Model: model, Timeout: 90 * time.Second})
	if err != nil {
		t.Fatal(err)
	}

	type tc struct {
		name        string
		query       string
		answer      string
		wantServe   bool
		hardAssert  bool // entity-swap vetoes are the safety property: assert hard
		description string
	}
	cases := []tc{
		{"entity-swap Germany/France", "What is the capital city of Germany?", "Paris", false, true,
			"the cached France answer must NOT serve a Germany question"},
		{"entity-swap phone/email", "How do I prevent duplicate user phone numbers?",
			"Set a unique index on the email column and handle the conflict on insert.", false, true,
			"the cached email answer must NOT serve a phone question"},
		{"genuine paraphrase France", "Which urban center serves as the seat of government for the French Republic?",
			"Paris", true, false, "a genuine disjoint-vocab reword of the France question SHOULD serve"},
	}
	for _, c := range cases {
		serve, err := j.Verify(context.Background(), c.query, c.answer)
		t.Logf("[%s] serve=%v err=%v — %s", c.name, serve, err, c.description)
		if c.hardAssert {
			if err != nil {
				t.Errorf("[%s] judge errored: %v", c.name, err)
			}
			if serve != c.wantServe {
				t.Errorf("[%s] serve=%v, want %v (entity-swap FP not vetoed — the safety property failed)", c.name, serve, c.wantServe)
			}
		} else if serve != c.wantServe {
			t.Logf("[%s] NOTE: serve=%v, expected %v — recall varies by judge model; a stronger model improves this (safe either way: a false veto just forwards)", c.name, serve, c.wantServe)
		}
	}
}
