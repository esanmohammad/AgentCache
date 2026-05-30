package bench

import "testing"

// TestParseVerdict: the reference-aware judge's reply parser maps free text to a
// three-way verdict, with DIFFERENT taking precedence over SAME and anything
// unrecognized scored UNSURE (so a hedging judge never inflates FP).
func TestParseVerdict(t *testing.T) {
	cases := []struct {
		in   string
		want Verdict
	}{
		{"SAME", VerdictSame},
		{"same", VerdictSame},
		{"DIFFERENT", VerdictDifferent},
		{"The answers are DIFFERENT.", VerdictDifferent},
		{"not the same — DIFFERENT", VerdictDifferent}, // DIFFERENT wins over SAME
		{"UNSURE", VerdictUnsure},
		{"I cannot tell", VerdictUnsure},
		{"", VerdictUnsure},
	}
	for _, c := range cases {
		if got := parseVerdict(c.in); got != c.want {
			t.Errorf("parseVerdict(%q) = %d, want %d", c.in, got, c.want)
		}
	}
}

// TestLiveAgreeDistinguishesZeroFromNotRun (M21 review regression): a genuine 0%
// cross-family agreement — the strongest "the FP number is judge-dependent"
// warning — must render as "0%", NOT as the "—" used for "no second judge ran".
func TestLiveAgreeDistinguishesZeroFromNotRun(t *testing.T) {
	notRun := liveAgree(LiveResult{Judge2Ran: false, JudgeAgreement: 0})
	if notRun != "—" {
		t.Errorf("no second judge should render —, got %q", notRun)
	}
	zero := liveAgree(LiveResult{Judge2Ran: true, JudgeAgreement: 0})
	if zero != "0%" {
		t.Errorf("a genuine 0%% agreement must render 0%%, got %q (must differ from not-run)", zero)
	}
	full := liveAgree(LiveResult{Judge2Ran: true, JudgeAgreement: 1})
	if full != "100%" {
		t.Errorf("full agreement = %q, want 100%%", full)
	}
}

// TestLiveRewordedWorkloadShape: the live reworded workload anchors each cluster
// with an Exact canonical, marks paraphrases non-exact in the same group, and
// puts hard negatives in their own groups (so a hit on one is a cross-group FP).
func TestLiveRewordedWorkloadShape(t *testing.T) {
	ws := LiveRewordedWorkload()
	if len(ws) == 0 {
		t.Fatal("empty live reworded workload")
	}
	var exact, paraphrase int
	groups := map[int]bool{}
	for _, s := range ws {
		groups[s.Group] = true
		if s.Exact {
			exact++
		} else {
			paraphrase++
		}
	}
	if exact == 0 || paraphrase == 0 {
		t.Errorf("want both exact anchors and non-exact prompts, got exact=%d non-exact=%d", exact, paraphrase)
	}
	// More than one group (clusters + hard-negative groups), so cross-group hits are
	// scorable as FPs.
	if len(groups) < 2 {
		t.Errorf("want multiple groups, got %d", len(groups))
	}
}
