package jcs

import (
	"bytes"
	"testing"
)

// canon is a test helper that canonicalizes s and fails on error.
func canon(t *testing.T, s string) string {
	t.Helper()
	out, err := Canonicalize([]byte(s))
	if err != nil {
		t.Fatalf("Canonicalize(%q) returned error: %v", s, err)
	}
	return string(out)
}

func TestCanonicalize_KeyReorderingEquivalence(t *testing.T) {
	a := canon(t, `{"b":1,"a":2,"c":3}`)
	b := canon(t, `{"c":3,"a":2,"b":1}`)
	c := canon(t, `{"a":2,"b":1,"c":3}`)
	if a != b || b != c {
		t.Fatalf("key reordering not equivalent:\n a=%s\n b=%s\n c=%s", a, b, c)
	}
	const want = `{"a":2,"b":1,"c":3}`
	if a != want {
		t.Fatalf("unexpected canonical form: got %s want %s", a, want)
	}
}

func TestCanonicalize_NestedKeyReordering(t *testing.T) {
	a := canon(t, `{"outer":{"z":1,"a":{"y":2,"x":3}},"first":[3,{"d":4,"c":5}]}`)
	b := canon(t, `{"first":[3,{"c":5,"d":4}],"outer":{"a":{"x":3,"y":2},"z":1}}`)
	if a != b {
		t.Fatalf("nested reordering not equivalent:\n a=%s\n b=%s", a, b)
	}
	const want = `{"first":[3,{"c":5,"d":4}],"outer":{"a":{"x":3,"y":2},"z":1}}`
	if a != want {
		t.Fatalf("unexpected nested canonical form:\n got  %s\n want %s", a, want)
	}
}

func TestCanonicalize_WhitespaceInsensitivity(t *testing.T) {
	compact := canon(t, `{"a":1,"b":[2,3]}`)
	spaced := canon(t, "  {\n\t\"a\" : 1 ,\r\n  \"b\" : [ 2 , 3 ]  }  \n")
	if compact != spaced {
		t.Fatalf("whitespace changed output:\n compact=%s\n spaced =%s", compact, spaced)
	}
	if compact != `{"a":1,"b":[2,3]}` {
		t.Fatalf("unexpected compact form: %s", compact)
	}
}

func TestCanonicalize_ArrayOrderPreserved(t *testing.T) {
	got := canon(t, `[3, 1, 2, {"b":1,"a":2}]`)
	want := `[3,1,2,{"a":2,"b":1}]`
	if got != want {
		t.Fatalf("array order/canon mismatch: got %s want %s", got, want)
	}
}

func TestCanonicalize_Numbers(t *testing.T) {
	cases := []struct{ in, want string }{
		{`0`, `0`},
		{`-0`, `0`},
		{`1`, `1`},
		{`-1`, `-1`},
		{`1.0`, `1`},
		{`1.50`, `1.5`},
		{`100`, `100`},
		{`1000`, `1000`},
		{`-42`, `-42`},
		{`3.14`, `3.14`},
		{`0.1`, `0.1`},
		{`1e2`, `100`},
		{`1E2`, `100`},
		{`1.0e1`, `10`},
		{`123456789`, `123456789`},
		// Large integral value beyond int64 but below 1e21 stays exponent-free.
		{`1e20`, `100000000000000000000`},
		// At/above 1e21 ECMAScript switches to exponent form.
		{`1e21`, `1e+21`},
		{`1e-7`, `1e-7`},
		{`1.5e-8`, `1.5e-8`},
		// Leading-zero exponent normalization (Go would emit e-09).
		{`1e-9`, `1e-9`},
	}
	for _, c := range cases {
		got := canon(t, c.in)
		if got != c.want {
			t.Errorf("Canonicalize(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestCanonicalize_NumberEquivalence(t *testing.T) {
	// Different textual spellings of the same numeric value must converge.
	pairs := [][2]string{
		{`1`, `1.0`},
		{`1`, `1e0`},
		{`100`, `1e2`},
		{`100`, `1.0e2`},
		{`1.5`, `1.50`},
		{`0`, `-0`},
		{`0`, `0.0`},
	}
	for _, p := range pairs {
		a := canon(t, p[0])
		b := canon(t, p[1])
		if a != b {
			t.Errorf("number spellings %q and %q diverge: %q vs %q", p[0], p[1], a, b)
		}
	}
}

func TestCanonicalize_BoolAndNull(t *testing.T) {
	cases := []struct{ in, want string }{
		{`true`, `true`},
		{`false`, `false`},
		{`null`, `null`},
		{`{"t":true,"f":false,"n":null}`, `{"f":false,"n":null,"t":true}`},
		{`[true,false,null]`, `[true,false,null]`},
	}
	for _, c := range cases {
		got := canon(t, c.in)
		if got != c.want {
			t.Errorf("Canonicalize(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestCanonicalize_Strings(t *testing.T) {
	// Every control-character JSON input and its expected canonical output is
	// written as a Go interpreted string literal with DOUBLED backslashes
	// (e.g. "\"\\u0000\"") so the source file contains NO raw control bytes;
	// raw control bytes are invalid inside a JSON string.
	cases := []struct{ in, want string }{
		{`"hello"`, `"hello"`},
		{`"with \"quotes\""`, `"with \"quotes\""`},
		{`"back\\slash"`, `"back\\slash"`},
		// Forward slash is NOT escaped in canonical output.
		{`"slash\/here"`, `"slash/here"`},
		// Short escapes round-trip to their short form.
		{`"tab\there"`, `"tab\there"`},
		{`"new\nline"`, `"new\nline"`},
		{`"cr\rlf"`, `"cr\rlf"`},
		{`"bell\b"`, `"bell\b"`},
		{`"ff\f"`, `"ff\f"`},
		// \u escapes for controls that have short forms collapse to them.
		{"\"\\u0009\"", `"\t"`},
		{"\"\\u000a\"", `"\n"`},
		{"\"\\u000A\"", `"\n"`}, // uppercase hex in -> short escape out
		{"\"\\u000d\"", `"\r"`},
		{"\"\\u0008\"", `"\b"`},
		{"\"\\u000c\"", `"\f"`},
		// Controls with no short escape use lowercase \u00XX output; the
		// expected value is the literal 8-character text \u00XX.
		{"\"\\u0000\"", "\"\\u0000\""},
		{"\"\\u0001\"", "\"\\u0001\""},
		{"\"\\u001f\"", "\"\\u001f\""},
		{"\"\\u001F\"", "\"\\u001f\""}, // output hex is lowercase
		// DEL (U+007F) is >= 0x20, so it is NOT escaped; emitted as the raw
		// byte 0x7F (single-backslash \u in the want literal yields that byte).
		{"\"\\u007f\"", "\"\x7f\""},
		// \u escape for printable ASCII unescapes to the raw character.
		{"\"\\u0041\"", `"A"`},
	}
	for _, c := range cases {
		got := canon(t, c.in)
		if got != c.want {
			t.Errorf("Canonicalize(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestCanonicalize_Unicode(t *testing.T) {
	// Non-ASCII code points are emitted as raw UTF-8, not \u-escaped.
	got := canon(t, `"héllo wörld café 日本語 😀"`)
	want := `"héllo wörld café 日本語 😀"`
	if got != want {
		t.Fatalf("unicode mismatch:\n got  %q\n want %q", got, want)
	}
	if !bytes.Equal([]byte(got), []byte(want)) {
		t.Fatalf("unicode bytes differ")
	}
}

func TestCanonicalize_UnicodeEscapeToRaw(t *testing.T) {
	// A \u escape for a non-ASCII code point (U+00E9, 'é') is decoded and
	// re-emitted as raw UTF-8, so the escaped and literal spellings
	// canonicalize identically.
	escaped := canon(t, "\"caf\\u00e9\"")
	literal := canon(t, `"café"`)
	if escaped != literal {
		t.Fatalf("escaped vs literal diverge: %q vs %q", escaped, literal)
	}
	if escaped != `"café"` {
		t.Fatalf("unexpected: %q", escaped)
	}
}

func TestCanonicalize_SurrogatePairEscape(t *testing.T) {
	// A surrogate-pair \u escape (U+1F600) decodes to a single supplementary
	// code point emitted as raw UTF-8.
	got := canon(t, "\"\\ud83d\\ude00\"")
	want := "\"\U0001F600\""
	if got != want {
		t.Fatalf("surrogate pair decode:\n got  %q\n want %q", got, want)
	}
}

func TestCanonicalize_UnicodeKeySorting(t *testing.T) {
	// Keys must sort by UTF-16 code units. An ASCII key sorts before a
	// non-ASCII (higher code point) key regardless of input order.
	a := canon(t, `{"é":1,"a":2}`)
	b := canon(t, `{"a":2,"é":1}`)
	if a != b {
		t.Fatalf("unicode key sort not stable:\n a=%s\n b=%s", a, b)
	}
	want := `{"a":2,"é":1}`
	if a != want {
		t.Fatalf("unicode key sort order: got %s want %s", a, want)
	}
}

func TestCanonicalize_SupplementaryKeySorting(t *testing.T) {
	// A supplementary-plane character (encoded as a UTF-16 surrogate pair,
	// leading unit 0xD800-0xDBFF) must sort AFTER a BMP character such as
	// U+FFFD, because RFC 8785 compares UTF-16 code units, not code points.
	// 0x1F600 encodes to lead surrogate 0xD83D, which is < 0xFFFD, so the
	// emoji key sorts first.
	got := canon(t, `{"😀":1,"�":2}`)
	want := "{\"\U0001F600\":1,\"�\":2}"
	if got != want {
		t.Fatalf("supplementary key sort:\n got  %q\n want %q", got, want)
	}
}

func TestCanonicalize_DuplicateKeysLastWins(t *testing.T) {
	got := canon(t, `{"a":1,"a":2,"b":3}`)
	want := `{"a":2,"b":3}`
	if got != want {
		t.Fatalf("duplicate key handling: got %s want %s (expected last-wins)", got, want)
	}
}

func TestCanonicalize_EmptyContainers(t *testing.T) {
	if got := canon(t, `{}`); got != `{}` {
		t.Errorf("empty object: got %s", got)
	}
	if got := canon(t, `[]`); got != `[]` {
		t.Errorf("empty array: got %s", got)
	}
	if got := canon(t, `{"a":{},"b":[]}`); got != `{"a":{},"b":[]}` {
		t.Errorf("nested empty containers: got %s", got)
	}
}

func TestCanonicalize_Idempotency(t *testing.T) {
	inputs := []string{
		`{"b":1,"a":[2,3,{"z":1,"y":2}],"c":"héllo"}`,
		`[1,2.5,true,false,null,"x\n\t"]`,
		`{"num":1e2,"frac":1.50,"big":1e21}`,
		`"just a string"`,
		`{}`,
		`42`,
		`{"é":1,"a":2,"😀":3}`,
	}
	for _, in := range inputs {
		first, err := Canonicalize([]byte(in))
		if err != nil {
			t.Fatalf("first Canonicalize(%q) error: %v", in, err)
		}
		second, err := Canonicalize(first)
		if err != nil {
			t.Fatalf("second Canonicalize(%q) error: %v", first, err)
		}
		if !bytes.Equal(first, second) {
			t.Errorf("not idempotent for %q:\n first  = %s\n second = %s", in, first, second)
		}
	}
}

func TestCanonicalize_InvalidJSON(t *testing.T) {
	cases := []string{
		``,              // empty
		`   `,           // whitespace only
		`{`,             // truncated object
		`[1,2`,          // truncated array
		`{"a":}`,        // missing value
		`{"a" 1}`,       // missing colon
		`{a:1}`,         // unquoted key
		`'single'`,      // single quotes not valid JSON
		`undefined`,     // not a JSON literal
		`{} {}`,         // trailing data after value
		`1 2`,           // trailing data after scalar
		`[1,2,]`,        // trailing comma
		`{"a":1,}`,      // trailing comma in object
		`tru`,           // truncated literal
		`"unterminated`, // unterminated string
		`NaN`,           // not valid JSON
		`Infinity`,      // not valid JSON
		"\xff\xfe",      // invalid UTF-8 / not JSON
	}
	for _, c := range cases {
		out, err := Canonicalize([]byte(c))
		if err == nil {
			t.Errorf("Canonicalize(%q) = %q, want error", c, out)
		}
		if out != nil {
			t.Errorf("Canonicalize(%q) returned non-nil bytes %q alongside error", c, out)
		}
	}
}

func TestCanonicalize_RFC8785SampleStability(t *testing.T) {
	// Mixed types, reordered keys, and assorted whitespace must collapse to
	// one canonical form regardless of input ordering.
	in := `{
		"numbers": [333333333.33333329, 1E30, 4.50, 2e-3, 0.000000000000000000000000001],
		"string": "abcédef",
		"literals": [null, true, false]
	}`
	out, err := Canonicalize([]byte(in))
	if err != nil {
		t.Fatalf("Canonicalize error: %v", err)
	}
	shuffled := `{"literals":[null,true,false],"string":"abcédef","numbers":[333333333.33333329,1E30,4.50,2e-3,0.000000000000000000000000001]}`
	out2, err := Canonicalize([]byte(shuffled))
	if err != nil {
		t.Fatalf("Canonicalize(shuffled) error: %v", err)
	}
	if !bytes.Equal(out, out2) {
		t.Fatalf("RFC sample not stable across reordering:\n a=%s\n b=%s", out, out2)
	}
	// Keys must be sorted: literals < numbers < string.
	want := `{"literals":`
	if got := string(out[:len(want)]); got != want {
		t.Fatalf("RFC sample key order wrong: prefix %q", got)
	}
}

// TestNumberCanonicalForm exercises ECMAScript Number::toString end-to-end,
// including the counterexamples the adversarial review surfaced for the old
// int64 fast-path and the [1e-6, 1e-5] fixed-point band.
func TestNumberCanonicalForm(t *testing.T) {
	cases := []struct{ in, want string }{
		{`0`, `0`},
		{`-0`, `0`},
		{`1`, `1`},
		{`-42`, `-42`},
		{`1000`, `1000`},
		{`1.0`, `1`},
		{`1.5`, `1.5`},
		{`100`, `100`},
		{`0.00001`, `0.00001`},   // RFC 8785 fixed-point band (old impl: "1e-5")
		{`0.000001`, `0.000001`}, // old impl: "1e-6"
		{`0.00009`, `0.00009`},   // old impl: "9e-5"
		{`1e-7`, `1e-7`},         // boundary: exponent form below -6
		{`1e20`, `100000000000000000000`},
		{`1e21`, `1e+21`},
		{`9223372036854775808`, `9223372036854776000`}, // 2^63: no int64 hazard, shortest form
		{`9223372036854774784`, `9223372036854775000`}, // 2^63-1024: shortest, not exact
		{`-1.5e+30`, `-1.5e+30`},
	}
	for _, c := range cases {
		out, err := Canonicalize([]byte(c.in))
		if err != nil {
			t.Fatalf("Canonicalize(%q): %v", c.in, err)
		}
		if string(out) != c.want {
			t.Errorf("Canonicalize(%q) = %q, want %q", c.in, out, c.want)
		}
	}
}

func TestLessUTF16(t *testing.T) {
	enc := func(s string) []uint16 {
		var u []uint16
		for _, r := range s {
			if r < 0x10000 {
				u = append(u, uint16(r))
			} else {
				r -= 0x10000
				u = append(u, uint16(0xD800+(r>>10)), uint16(0xDC00+(r&0x3FF)))
			}
		}
		return u
	}
	if !lessUTF16(enc("a"), enc("b")) {
		t.Error("a should be < b")
	}
	if lessUTF16(enc("b"), enc("a")) {
		t.Error("b should not be < a")
	}
	if !lessUTF16(enc("a"), enc("aa")) {
		t.Error("prefix a should be < aa")
	}
	if lessUTF16(enc("a"), enc("a")) {
		t.Error("a should not be < a")
	}
	// BMP U+FFFD vs supplementary U+1F600: surrogate lead 0xD83D < 0xFFFD.
	if !lessUTF16(enc("\U0001F600"), enc("�")) {
		t.Error("supplementary char's leading surrogate (0xD83D) should be < 0xFFFD")
	}
}

func TestCanonicalize_DeterministicAcrossManyRuns(t *testing.T) {
	// Go randomizes map iteration order, so run repeatedly to catch any
	// accidental dependence on it.
	in := `{"m":1,"a":2,"z":3,"d":4,"k":5,"b":6,"q":7,"c":8}`
	first := canon(t, in)
	for i := 0; i < 100; i++ {
		if got := canon(t, in); got != first {
			t.Fatalf("nondeterministic output on run %d: %s vs %s", i, got, first)
		}
	}
	want := `{"a":2,"b":6,"c":8,"d":4,"k":5,"m":1,"q":7,"z":3}`
	if first != want {
		t.Fatalf("sorted output: got %s want %s", first, want)
	}
}
