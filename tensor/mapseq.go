package tensor

import (
	"fmt"
	"unsafe"
)

// MapSequence is the runtime value of an ONNX sequence<map<K, float>> produced by
// ai.onnx.ml::ZipMap: one map per row, all rows sharing the same key set.
// It is stored column-compactly (keys once, values as a flat [N*C] slice) and expands
// to Go maps on demand. It is not a Dense tensor (DType is undefined).
// ai.onnx.ml::ZipMap が生成する sequence<map<K,float>> のランタイム値。
// 全行が同一のキー集合を共有するため、キーは1回だけ保持し、値は [N*C] の
// フラット配列で保持する。Go の map へは必要時に展開する。Dense テンソルではない(DType は未定義)。
type MapSequence struct {
	intKeys []int64
	strKeys []string
	values  []float32
	rows    int
}

// NewMapSequenceInt64 creates a MapSequence with int64 keys. len(values) must be
// rows*len(keys). values is NOT copied.
// int64 キーの MapSequence を作成する。len(values) は rows*len(keys) でなければならない(values はコピーされない)。
func NewMapSequenceInt64(keys []int64, values []float32, rows int) *MapSequence {
	if len(values) != rows*len(keys) {
		panic(fmt.Sprintf("tensor: MapSequence values length %d != rows %d * keys %d", len(values), rows, len(keys)))
	}
	return &MapSequence{intKeys: keys, values: values, rows: rows}
}

// NewMapSequenceString creates a MapSequence with string keys (see NewMapSequenceInt64).
// string キーの MapSequence を作成する(NewMapSequenceInt64 と同様)。
func NewMapSequenceString(keys []string, values []float32, rows int) *MapSequence {
	if len(values) != rows*len(keys) {
		panic(fmt.Sprintf("tensor: MapSequence values length %d != rows %d * keys %d", len(values), rows, len(keys)))
	}
	return &MapSequence{strKeys: keys, values: values, rows: rows}
}

// DType is undefined: a MapSequence is not a tensor of numeric elements.
// 数値要素のテンソルではないため DType は未定義。
func (m *MapSequence) DType() DType { return DTypeUndefined }

// Shape returns [rows] (the sequence length).
// [rows](シーケンス長)を返す。
func (m *MapSequence) Shape() Shape { return Shape{m.rows} }

// Len returns the sequence length (number of maps).
// シーケンス長(map の数)を返す。
func (m *MapSequence) Len() int { return m.rows }

// KeysAreStrings reports whether the keys are strings (otherwise int64).
// キーが文字列かどうか(false なら int64)。
func (m *MapSequence) KeysAreStrings() bool { return m.strKeys != nil }

// NumKeys returns the number of keys per map.
// 1 つの map あたりのキー数を返す。
func (m *MapSequence) NumKeys() int {
	if m.strKeys != nil {
		return len(m.strKeys)
	}
	return len(m.intKeys)
}

// Clone returns a deep copy.
// ディープコピーを返す。
func (m *MapSequence) Clone() Tensor {
	c := &MapSequence{rows: m.rows, values: append([]float32(nil), m.values...)}
	if m.strKeys != nil {
		c.strKeys = append([]string(nil), m.strKeys...)
	} else {
		c.intKeys = append([]int64(nil), m.intKeys...)
	}
	return c
}

// DataPtr returns a pointer to the first value, or nil if empty.
// 先頭の値へのポインタ(空なら nil)を返す。
func (m *MapSequence) DataPtr() unsafe.Pointer {
	if len(m.values) == 0 {
		return nil
	}
	return unsafe.Pointer(&m.values[0])
}

// Int64Maps expands to one map[int64]float32 per row. It returns nil if keys are strings.
// 行ごとの map[int64]float32 に展開する。キーが文字列の場合は nil を返す。
func (m *MapSequence) Int64Maps() []map[int64]float32 {
	if m.strKeys != nil {
		return nil
	}
	c := len(m.intKeys)
	out := make([]map[int64]float32, m.rows)
	for i := range out {
		row := make(map[int64]float32, c)
		for j, k := range m.intKeys {
			row[k] = m.values[i*c+j]
		}
		out[i] = row
	}
	return out
}

// StringMaps expands to one map[string]float32 per row. It returns nil if keys are int64.
// 行ごとの map[string]float32 に展開する。キーが int64 の場合は nil を返す。
func (m *MapSequence) StringMaps() []map[string]float32 {
	if m.strKeys == nil {
		return nil
	}
	c := len(m.strKeys)
	out := make([]map[string]float32, m.rows)
	for i := range out {
		row := make(map[string]float32, c)
		for j, k := range m.strKeys {
			row[k] = m.values[i*c+j]
		}
		out[i] = row
	}
	return out
}

// String returns a summary.
func (m *MapSequence) String() string {
	return fmt.Sprintf("MapSequence(rows=%d, keys=%d)", m.rows, m.NumKeys())
}
