package semantic

import "testing"

func TestRRF_FusesAndRanks(t *testing.T) {
	// "a" is rank 1 in both lists -> must fuse to the top.
	a := []Scored{{ID: "a", Score: 0.9}, {ID: "b", Score: 0.8}, {ID: "c", Score: 0.7}}
	b := []Scored{{ID: "a", Score: 5}, {ID: "c", Score: 4}, {ID: "b", Score: 3}}
	f := RRF(60, a, b)
	if len(f) != 3 {
		t.Fatalf("got %d fused, want 3", len(f))
	}
	if f[0].ID != "a" {
		t.Fatalf("'a' (rank 1 in both) should fuse to top: %+v", f)
	}
	// "b": ranks 2 and 3; "c": ranks 3 and 2 -> equal RRF -> tie-break by id asc.
	if f[1].ID != "b" || f[2].ID != "c" {
		t.Fatalf("expected tie-break order b,c: %+v", f)
	}
}

func TestRRF_UnionAcrossLists(t *testing.T) {
	f := RRF(60, []Scored{{ID: "x", Score: 1}}, []Scored{{ID: "y", Score: 1}})
	if len(f) != 2 {
		t.Fatalf("fusion should union both lists, got %d", len(f))
	}
}

func TestRRF_DefaultConstant(t *testing.T) {
	// c<=0 falls back to the default constant; must still produce output.
	f := RRF(0, []Scored{{ID: "a", Score: 1}, {ID: "b", Score: 1}})
	if len(f) != 2 || f[0].ID != "a" {
		t.Fatalf("default-constant fusion wrong: %+v", f)
	}
}
