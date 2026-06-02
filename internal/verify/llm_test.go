package verify

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// fakeChat is a configurable OpenAI-compatible /v1/chat/completions server.
type fakeChat struct {
	srv     *httptest.Server
	gotAuth string
	gotBody string
}

func newFakeChat(t *testing.T, h func(f *fakeChat, w http.ResponseWriter, r *http.Request)) *fakeChat {
	t.Helper()
	f := &fakeChat{}
	f.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.gotAuth = r.Header.Get("Authorization")
		b, _ := io.ReadAll(r.Body)
		f.gotBody = string(b)
		h(f, w, r)
	}))
	t.Cleanup(f.srv.Close)
	return f
}

func reply(content string) func(*fakeChat, http.ResponseWriter, *http.Request) {
	return func(_ *fakeChat, w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		resp := chatResp{Choices: []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		}{{}}}
		resp.Choices[0].Message.Content = content
		_ = json.NewEncoder(w).Encode(resp)
	}
}

func newJudge(t *testing.T, url string) *LLMJudge {
	t.Helper()
	j, err := New(Config{Endpoint: url, Model: "test-judge"})
	if err != nil {
		t.Fatal(err)
	}
	return j
}

func TestJudgeYesServes(t *testing.T) {
	f := newFakeChat(t, reply("YES"))
	serve, err := newJudge(t, f.srv.URL).Verify(context.Background(), "q", "a")
	if err != nil || !serve {
		t.Fatalf("YES => serve, got serve=%v err=%v", serve, err)
	}
	// The judge must send model + temperature 0 + system & user messages carrying q and a.
	if !strings.Contains(f.gotBody, `"temperature":0`) || !strings.Contains(f.gotBody, "test-judge") {
		t.Errorf("request missing model/temperature: %s", f.gotBody)
	}
	if !strings.Contains(f.gotBody, "NEW request") || !strings.Contains(f.gotBody, "CACHED ANSWER") {
		t.Errorf("request missing framing: %s", f.gotBody)
	}
}

func TestJudgeNoVetoes(t *testing.T) {
	f := newFakeChat(t, reply("NO"))
	serve, err := newJudge(t, f.srv.URL).Verify(context.Background(), "q", "a")
	if err != nil || serve {
		t.Fatalf("NO => veto (serve=false, err=nil), got serve=%v err=%v", serve, err)
	}
}

func TestJudgeStripsThinkBlockAndNoise(t *testing.T) {
	cases := map[string]bool{
		"<think>the entities differ, France vs Germany</think>\nNO": false,
		"<think>same intent</think> YES":                            true,
		"**YES**":                                                   true,
		"  no.":                                                     false,
		"YES, it matches":                                           true,
	}
	for content, want := range cases {
		f := newFakeChat(t, reply(content))
		serve, err := newJudge(t, f.srv.URL).Verify(context.Background(), "q", "a")
		if err != nil || serve != want {
			t.Errorf("content %q => serve=%v err=%v, want serve=%v", content, serve, err, want)
		}
	}
}

func TestJudgeAmbiguousVetoes(t *testing.T) {
	for _, content := range []string{"maybe", "yes and no", "", "I cannot decide"} {
		f := newFakeChat(t, reply(content))
		serve, err := newJudge(t, f.srv.URL).Verify(context.Background(), "q", "a")
		if serve || err == nil {
			t.Errorf("ambiguous %q must veto with an error, got serve=%v err=%v", content, serve, err)
		}
	}
}

func TestJudgeNon200Vetoes(t *testing.T) {
	f := newFakeChat(t, func(_ *fakeChat, w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = io.WriteString(w, "boom")
	})
	serve, err := newJudge(t, f.srv.URL).Verify(context.Background(), "q", "a")
	if serve || err == nil {
		t.Fatalf("non-200 must veto with an error, got serve=%v err=%v", serve, err)
	}
}

func TestJudgeAuthHeaderAndNoLeak(t *testing.T) {
	const secret = "sk-judge-secret-key-77"
	t.Setenv("AC_TEST_JUDGE_KEY", secret)
	// success path: assert the bearer header is sent.
	okF := newFakeChat(t, reply("YES"))
	j, err := New(Config{Endpoint: okF.srv.URL, Model: "m", APIKeyEnv: "AC_TEST_JUDGE_KEY"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := j.Verify(context.Background(), "q", "a"); err != nil {
		t.Fatal(err)
	}
	if okF.gotAuth != "Bearer "+secret {
		t.Errorf("Authorization = %q, want Bearer+secret", okF.gotAuth)
	}
	// 401 whose body doesn't echo the key: the error must not contain it.
	badF := newFakeChat(t, func(_ *fakeChat, w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = io.WriteString(w, `{"error":{"message":"bad key"}}`)
	})
	j2, _ := New(Config{Endpoint: badF.srv.URL, Model: "m", APIKeyEnv: "AC_TEST_JUDGE_KEY"})
	_, err = j2.Verify(context.Background(), "q", "a")
	if err == nil || strings.Contains(err.Error(), secret) {
		t.Errorf("CREDENTIAL LEAK or missing error: %v", err)
	}
}

func TestJudgeConstructionValidation(t *testing.T) {
	if _, err := New(Config{Model: "m"}); err == nil {
		t.Error("missing endpoint should error")
	}
	if _, err := New(Config{Endpoint: "http://x"}); err == nil {
		t.Error("missing model should error")
	}
	t.Setenv("AC_TEST_EMPTY_JUDGE_KEY", "")
	if _, err := New(Config{Endpoint: "http://x", Model: "m", APIKeyEnv: "AC_TEST_EMPTY_JUDGE_KEY"}); err == nil {
		t.Error("empty api_key_env var should error")
	}
}

func TestJudgeRefusesRedirect(t *testing.T) {
	targetHit := false
	target := newFakeChat(t, func(_ *fakeChat, w http.ResponseWriter, _ *http.Request) {
		targetHit = true
		reply("YES")(nil, w, nil)
	})
	redir := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.srv.URL, http.StatusFound)
	}))
	t.Cleanup(redir.Close)
	serve, err := newJudge(t, redir.URL).Verify(context.Background(), "q", "a")
	if serve || err == nil {
		t.Fatalf("redirect must not be followed (veto), got serve=%v err=%v", serve, err)
	}
	if targetHit {
		t.Error("client followed redirect to another host (Authorization could leak)")
	}
}

func TestJudgeContextCancel(t *testing.T) {
	f := newFakeChat(t, func(ff *fakeChat, w http.ResponseWriter, _ *http.Request) {
		time.Sleep(200 * time.Millisecond)
		reply("YES")(ff, w, nil)
	})
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel()
	serve, err := newJudge(t, f.srv.URL).Verify(ctx, "q", "a")
	if serve || err == nil {
		t.Fatalf("a cancelled/timed-out judge call must veto, got serve=%v err=%v", serve, err)
	}
}

func TestParseVerdict(t *testing.T) {
	cases := []struct {
		in          string
		serve, okay bool
	}{
		{"YES", true, true},
		{"yes", true, true},
		{"NO", false, true},
		{"no.", false, true},
		{"**YES**", true, true},
		{"<think>reason</think>NO", false, true},
		{"<think>a</think>\n  yes", true, true},
		{"YES, the answer applies", true, true},
		{"maybe", false, false},
		{"yes and no", false, false},
		{"", false, false},
	}
	for _, c := range cases {
		serve, ok := parseVerdict(c.in)
		if serve != c.serve || ok != c.okay {
			t.Errorf("parseVerdict(%q) = (%v,%v), want (%v,%v)", c.in, serve, ok, c.serve, c.okay)
		}
	}
}
