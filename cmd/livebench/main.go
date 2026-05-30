// Command livebench runs the AgentCache benchmark against REAL provider APIs.
// Keys are read from an env file (default ~/.anvil/.env) and never logged; this
// command makes real, billable API calls, so keep the workload small.
//
//	go run ./cmd/livebench -provider anthropic -model claude-haiku-4-5
//	go run ./cmd/livebench -provider gemini -model gemini-3-flash -judge=false
//	go run ./cmd/livebench -provider anthropic -repeats 2 -variants 2 -out bench/LIVE_REPORT.md
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"agentcache/internal/bench"
)

func main() {
	envPath := flag.String("env", defaultEnv(), "path to the env file with provider keys")
	prov := flag.String("provider", "anthropic", "anthropic | gemini | opencode (comma-separated for multiple)")
	opencodeURL := flag.String("opencode-url", "https://opencode.ai/zen/go", "OpenCode base URL (OpenAI-compatible)")
	model := flag.String("model", "", "model id (defaults: claude-haiku-4-5 / gemini-3-flash)")
	threshold := flag.Float64("threshold", 0.95, "semantic serve threshold")
	bases := flag.Int("bases", 0, "cap number of base prompts (0 = all)")
	repeats := flag.Int("repeats", 2, "verbatim repeats per base prompt")
	variants := flag.Int("variants", 2, "surface variants per base prompt")
	debug := flag.Bool("debug", false, "print per-request decisions to stderr")
	judge := flag.Bool("judge", true, "LLM-judge a sample of hits for false positives (needs ANTHROPIC_API_KEY)")
	maxJudge := flag.Int("max-judge", 60, "max judge calls (bounds cost; billable)")
	judgeModel := flag.String("judge-model", "claude-haiku-4-5", "model used by the LLM judge")
	judge2 := flag.Bool("judge2", false, "also run a cross-family (Gemini) judge and report agreement (needs GEMINI_API_KEY)")
	judge2Model := flag.String("judge2-model", "gemini-2.5-flash", "model used by the cross-family judge")
	workload := flag.String("workload", "surface", "surface (token-shuffle variants) | reworded (disjoint-vocab paraphrases; MEASURED only under -tags onnx)")
	gold := flag.String("gold", "", "human-labeled gold JSONL; print the credible FP rate (Wilson CI) with zero judge calls, then exit")
	out := flag.String("out", "", "optional path to write the Markdown report")
	flag.Parse()

	// Gold path (M21): a human-labeled FP number with a Wilson CI and NO LLM judge
	// calls — the credible, non-tautological figure. Independent of a live run.
	if *gold != "" {
		labels, gerr := bench.LoadGold(*gold)
		if gerr != nil {
			die("load gold: " + gerr.Error())
		}
		s := bench.ScoreGold(labels)
		fmt.Printf("human-gold FP: %d/%d = %.1f%%  (Wilson 95%% CI [%.1f%%, %.1f%%]) — zero judge calls\n",
			s.FalsePos, s.N, s.FPRate*100, s.FPLo*100, s.FPHi*100)
		return
	}

	env, err := bench.LoadEnv(*envPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "load env %q: %v\n", *envPath, err)
		os.Exit(1)
	}

	var targets []bench.LiveTarget
	for _, p := range strings.Split(*prov, ",") {
		switch strings.ToLower(strings.TrimSpace(p)) {
		case "anthropic":
			key := env["ANTHROPIC_API_KEY"]
			if !looksValid(key, "sk-ant-") {
				die("ANTHROPIC_API_KEY missing/invalid in env")
			}
			targets = append(targets, bench.AnthropicTarget(key, orDefault(*model, "claude-haiku-4-5")))
		case "gemini":
			key := env["GEMINI_API_KEY"]
			if !looksValid(key, "AIza") {
				die("GEMINI_API_KEY missing/invalid in env")
			}
			targets = append(targets, bench.GeminiTarget(key, orDefault(*model, "gemini-2.5-flash")))
		case "opencode":
			key := env["OPENCODE_API_KEY"]
			if !looksValid(key, "sk-") {
				die("OPENCODE_API_KEY missing/invalid in env")
			}
			targets = append(targets, bench.OpenCodeTarget(key, orDefault(*model, "kimi-k2.6"), *opencodeURL))
		default:
			die("unknown -provider (want anthropic|gemini)")
		}
	}

	opts := bench.LiveOpts{Threshold: *threshold, MaxJudge: *maxJudge}
	if *judge {
		jk := env["ANTHROPIC_API_KEY"]
		if looksValid(jk, "sk-ant-") {
			opts.Judge = bench.NewAnthropicJudge(jk, *judgeModel)
		} else {
			fmt.Fprintln(os.Stderr, "judge disabled: no valid ANTHROPIC_API_KEY for the judge")
		}
	}
	if *judge2 {
		gk := env["GEMINI_API_KEY"]
		if looksValid(gk, "AIza") {
			opts.Judge2 = bench.NewGeminiJudge(gk, *judge2Model) // cross-family agreement
		} else {
			fmt.Fprintln(os.Stderr, "cross-family judge disabled: no valid GEMINI_API_KEY")
		}
	}

	var samples []bench.LiveSample
	switch strings.ToLower(*workload) {
	case "reworded":
		samples = bench.LiveRewordedWorkload()
		fmt.Fprintln(os.Stderr, "workload=reworded (disjoint-vocab paraphrases; MEASURED only under -tags onnx)")
	default:
		samples = bench.LiveWorkload(*bases, *repeats, *variants)
	}
	var results []bench.LiveResult
	for _, target := range targets {
		fmt.Fprintf(os.Stderr, "live run: provider=%s model=%s requests=%d judge=%v (real API calls)\n",
			target.Provider, target.Model, len(samples), opts.Judge != nil)
		res, outcomes := bench.RunLive(target, samples, opts)
		results = append(results, res)
		if *debug {
			for i, o := range outcomes {
				fmt.Fprintf(os.Stderr, "[%2d] cache=%-11s status=%d tok=%-4d q=%q\n     raw=%s\n",
					i, o.Cache, o.Status, o.Tokens, o.Sample.Query, o.RawHead)
			}
		}
	}
	md := bench.RenderLiveReport(results, "real provider APIs")

	fmt.Print(md)
	if *out != "" {
		if dir := filepath.Dir(*out); dir != "" && dir != "." {
			_ = os.MkdirAll(dir, 0o755)
		}
		if err := os.WriteFile(*out, []byte(md), 0o644); err != nil {
			fmt.Fprintln(os.Stderr, "write report:", err)
			os.Exit(1)
		}
		fmt.Fprintln(os.Stderr, "wrote", *out)
	}
}

func defaultEnv() string {
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".anvil", ".env")
}

func orDefault(v, d string) string {
	if v == "" {
		return d
	}
	return v
}

// looksValid checks a key is non-trivial and has the expected prefix, without
// logging it.
func looksValid(key, prefix string) bool {
	return len(key) >= 20 && strings.HasPrefix(key, prefix)
}

func die(msg string) {
	fmt.Fprintln(os.Stderr, "error:", msg)
	os.Exit(1)
}
