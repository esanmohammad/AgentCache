// Package jcs implements the JSON Canonicalization Scheme (RFC 8785).
//
// Canonicalize transforms arbitrary JSON into a deterministic byte form so
// that two JSON documents that are semantically equal — differing only by
// object-key order or insignificant whitespace — produce byte-identical
// output. This is the property AgentCache relies on to build stable cache
// keys (see internal/cache/keying).
//
// Guarantees:
//   - Object keys are sorted lexicographically by UTF-16 code units, as
//     required by RFC 8785 §3.2.3.
//   - Output is compact: no insignificant whitespace.
//   - Array element order is preserved.
//   - Strings are escaped with RFC 8785 §3.2.2.2 minimal escaping.
//   - Numbers are normalized to a shortest deterministic form (see Number
//     formatting below).
//   - Literals are emitted as true, false, and null.
//   - Canonicalize is idempotent: Canonicalize(Canonicalize(x)) equals
//     Canonicalize(x) for any valid JSON x.
//
// Number formatting:
//
// RFC 8785 mandates the ECMAScript Number::toString algorithm (ECMA-262
// §7.1.12.1) on the IEEE-754 double-precision value. formatNumber implements
// that algorithm directly from the shortest round-tripping decimal:
//
//   - Every number is parsed to float64, then rendered via the spec's n/k
//     formulation (k significant digits, decimal point n places from the
//     start). Fixed notation is used when the decimal exponent is in [-6, 20],
//     exponent notation otherwise — matching ECMAScript exactly (e.g. 0.00001
//     stays "0.00001", 1e21 becomes "1e+21").
//   - No int64 conversion is performed. The output depends only on the float64
//     value, so it is byte-identical across architectures and compilers. (An
//     earlier int64 fast-path was removed: at f == 2^63 the conversion was
//     out-of-range and implementation-defined, a cross-arch determinism
//     hazard for distributed cache keys.)
//
// Note on precision: JSON numbers that exceed float64 precision (very long
// integer or high-precision decimal literals) are parsed into float64 and
// therefore rounded, matching RFC 8785's reliance on the I-JSON double model.
//
// Duplicate object keys:
//
// RFC 8785 / I-JSON disallows duplicate object keys, but Go's encoding/json
// decoder accepts them and applies last-wins semantics. Canonicalize inherits
// that behavior: if an object literal repeats a key, only the last occurrence
// is retained in the canonical output.
package jcs

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"sort"
	"strconv"
	"unicode/utf16"
)

// Canonicalize returns the RFC 8785 canonical byte form of raw.
//
// raw must be a single, complete, valid JSON value. Invalid JSON, empty
// input, or trailing data after the value yields an error and a nil slice.
func Canonicalize(raw []byte) ([]byte, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()

	v, err := decodeValue(dec)
	if err != nil {
		return nil, err
	}

	// Reject any trailing tokens after the first complete value so that, e.g.,
	// "{} {}" or "1 2" is treated as invalid rather than silently truncated.
	if _, err := dec.Token(); err != io.EOF {
		if err == nil {
			return nil, errors.New("jcs: unexpected trailing data after JSON value")
		}
		return nil, fmt.Errorf("jcs: %w", err)
	}

	var buf bytes.Buffer
	if err := writeValue(&buf, v); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// decodeValue reads exactly one JSON value from dec, recursing into objects
// and arrays. Objects are returned as map[string]any (last-wins on duplicate
// keys), arrays as []any, numbers as json.Number, and the remaining scalars
// as string, bool, or nil.
func decodeValue(dec *json.Decoder) (any, error) {
	tok, err := dec.Token()
	if err != nil {
		if err == io.EOF {
			return nil, errors.New("jcs: empty or truncated JSON input")
		}
		return nil, fmt.Errorf("jcs: %w", err)
	}

	switch t := tok.(type) {
	case json.Delim:
		switch t {
		case '{':
			return decodeObject(dec)
		case '[':
			return decodeArray(dec)
		default:
			// A bare '}' or ']' here means malformed input.
			return nil, fmt.Errorf("jcs: unexpected delimiter %q", t)
		}
	case string, bool, nil, json.Number:
		return t, nil
	default:
		return nil, fmt.Errorf("jcs: unexpected token of type %T", tok)
	}
}

// decodeObject consumes an object whose opening '{' was already read. Keys are
// stored last-wins so a repeated key keeps only its final value.
func decodeObject(dec *json.Decoder) (map[string]any, error) {
	obj := make(map[string]any)
	for dec.More() {
		keyTok, err := dec.Token()
		if err != nil {
			return nil, fmt.Errorf("jcs: %w", err)
		}
		key, ok := keyTok.(string)
		if !ok {
			return nil, fmt.Errorf("jcs: object key is not a string: %v", keyTok)
		}
		val, err := decodeValue(dec)
		if err != nil {
			return nil, err
		}
		obj[key] = val // last-wins on duplicates
	}
	// Consume the closing '}'.
	if _, err := dec.Token(); err != nil {
		return nil, fmt.Errorf("jcs: %w", err)
	}
	return obj, nil
}

// decodeArray consumes an array whose opening '[' was already read, preserving
// element order.
func decodeArray(dec *json.Decoder) ([]any, error) {
	arr := []any{}
	for dec.More() {
		val, err := decodeValue(dec)
		if err != nil {
			return nil, err
		}
		arr = append(arr, val)
	}
	// Consume the closing ']'.
	if _, err := dec.Token(); err != nil {
		return nil, fmt.Errorf("jcs: %w", err)
	}
	return arr, nil
}

// writeValue serializes a decoded value into its canonical form.
func writeValue(buf *bytes.Buffer, v any) error {
	switch t := v.(type) {
	case map[string]any:
		return writeObject(buf, t)
	case []any:
		return writeArray(buf, t)
	case string:
		writeString(buf, t)
		return nil
	case json.Number:
		return writeNumber(buf, t)
	case bool:
		if t {
			buf.WriteString("true")
		} else {
			buf.WriteString("false")
		}
		return nil
	case nil:
		buf.WriteString("null")
		return nil
	default:
		return fmt.Errorf("jcs: cannot serialize value of type %T", v)
	}
}

// objMember pairs a key with its precomputed UTF-16 sort representation so we
// sort once without recomputing the encoding per comparison.
type objMember struct {
	key   string
	u16   []uint16
	value any
}

// writeObject serializes an object with keys sorted by UTF-16 code units.
func writeObject(buf *bytes.Buffer, obj map[string]any) error {
	members := make([]objMember, 0, len(obj))
	for k, v := range obj {
		members = append(members, objMember{key: k, u16: utf16.Encode([]rune(k)), value: v})
	}
	sort.Slice(members, func(i, j int) bool {
		return lessUTF16(members[i].u16, members[j].u16)
	})

	buf.WriteByte('{')
	for i, m := range members {
		if i > 0 {
			buf.WriteByte(',')
		}
		writeString(buf, m.key)
		buf.WriteByte(':')
		if err := writeValue(buf, m.value); err != nil {
			return err
		}
	}
	buf.WriteByte('}')
	return nil
}

// writeArray serializes an array, preserving element order.
func writeArray(buf *bytes.Buffer, arr []any) error {
	buf.WriteByte('[')
	for i, v := range arr {
		if i > 0 {
			buf.WriteByte(',')
		}
		if err := writeValue(buf, v); err != nil {
			return err
		}
	}
	buf.WriteByte(']')
	return nil
}

// lessUTF16 reports whether a sorts before b when compared as sequences of
// UTF-16 code units, the ordering mandated by RFC 8785 §3.2.3.
func lessUTF16(a, b []uint16) bool {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	for i := 0; i < n; i++ {
		if a[i] != b[i] {
			return a[i] < b[i]
		}
	}
	return len(a) < len(b)
}

// writeString writes s as a canonical JSON string per RFC 8785 §3.2.2.2:
// only the mandatory escapes (", \, and the two-character forms for the
// control characters that have them) plus \u00XX for the remaining control
// characters are used; all other code points, including non-ASCII, are
// emitted as raw UTF-8.
func writeString(buf *bytes.Buffer, s string) {
	buf.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			buf.WriteString(`\"`)
		case '\\':
			buf.WriteString(`\\`)
		case '\b':
			buf.WriteString(`\b`)
		case '\f':
			buf.WriteString(`\f`)
		case '\n':
			buf.WriteString(`\n`)
		case '\r':
			buf.WriteString(`\r`)
		case '\t':
			buf.WriteString(`\t`)
		default:
			if r < 0x20 {
				// Other C0 control characters have no short escape: \u00XX.
				const hexdigits = "0123456789abcdef"
				buf.WriteString(`\u00`)
				buf.WriteByte(hexdigits[(r>>4)&0xF])
				buf.WriteByte(hexdigits[r&0xF])
			} else {
				buf.WriteRune(r)
			}
		}
	}
	buf.WriteByte('"')
}

// writeNumber serializes a JSON number into its canonical form. See the
// package documentation for the formatting rules and known deviations.
func writeNumber(buf *bytes.Buffer, n json.Number) error {
	s := n.String()

	// Fast path: an integer literal with no decimal point or exponent that
	// fits losslessly in float64 and within ECMAScript's no-exponent range is
	// emitted verbatim (after normalization of any leading sign/zeros via the
	// parsed value below). We always reparse to guarantee normalization.
	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return fmt.Errorf("jcs: invalid number %q: %w", s, err)
	}
	if math.IsInf(f, 0) || math.IsNaN(f) {
		// RFC 8785 / JSON cannot represent these; encoding/json would already
		// have rejected them, but guard anyway.
		return fmt.Errorf("jcs: non-finite number %q", s)
	}
	return writeFloat(buf, f)
}

// writeFloat renders a finite float64 in canonical form per RFC 8785 §3.2.2.3,
// which mandates the ECMAScript Number::toString algorithm (ECMA-262
// §7.1.12.1). The output is the shortest decimal that round-trips to f, using
// the spec's fixed/exponent boundary. The value is derived purely from f with
// no integer conversion, so the output is byte-identical on every architecture.
func writeFloat(buf *bytes.Buffer, f float64) error {
	if math.IsInf(f, 0) || math.IsNaN(f) {
		return fmt.Errorf("jcs: non-finite number")
	}
	buf.WriteString(formatNumber(f))
	return nil
}

// formatNumber implements ECMAScript Number::toString for a finite float64.
//
// It starts from the shortest round-tripping decimal (FormatFloat 'e', -1) and
// reassembles it with the spec's n/k formulation: k significant digits with the
// decimal point positioned n digits from the start. Fixed notation is used when
// the decimal exponent lies in [-6, 20]; exponent notation otherwise. There is
// no int64 conversion, so the result is deterministic across architectures
// (the cross-arch hazard the prior int64 fast-path had at f == 2^63).
func formatNumber(f float64) string {
	if f == 0 { // also normalizes -0 to "0"
		return "0"
	}

	// Shortest form in exponential notation: "d" or "d.ddd", optional leading
	// '-', then "e±dd".
	b := strconv.AppendFloat(nil, f, 'e', -1, 64)

	neg := false
	if b[0] == '-' {
		neg = true
		b = b[1:]
	}

	ei := bytes.IndexByte(b, 'e')
	exp, _ := strconv.Atoi(string(b[ei+1:]))
	mant := b[:ei]

	// Collect the significant digits, dropping the decimal point.
	var digits []byte
	if dot := bytes.IndexByte(mant, '.'); dot >= 0 {
		digits = append(digits, mant[:dot]...)
		digits = append(digits, mant[dot+1:]...)
	} else {
		digits = append(digits, mant...)
	}

	k := len(digits) // number of significant digits
	n := exp + 1     // digits to the left of the decimal point

	var out []byte
	switch {
	case k <= n && n <= 21:
		// Integer padded with trailing zeros.
		out = append(out, digits...)
		for i := 0; i < n-k; i++ {
			out = append(out, '0')
		}
	case 0 < n && n <= 21:
		// Decimal point inside the digit string.
		out = append(out, digits[:n]...)
		out = append(out, '.')
		out = append(out, digits[n:]...)
	case -6 < n && n <= 0:
		// Leading "0." then -n zeros then the digits.
		out = append(out, '0', '.')
		for i := 0; i < -n; i++ {
			out = append(out, '0')
		}
		out = append(out, digits...)
	default:
		// Exponential form d[.ddd]e±E with E = n-1.
		out = append(out, digits[0])
		if k > 1 {
			out = append(out, '.')
			out = append(out, digits[1:]...)
		}
		out = append(out, 'e')
		e := n - 1
		if e >= 0 {
			out = append(out, '+')
		} else {
			out = append(out, '-')
			e = -e
		}
		out = append(out, strconv.Itoa(e)...)
	}

	if neg {
		return "-" + string(out)
	}
	return string(out)
}
