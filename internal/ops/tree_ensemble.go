package ops

import (
	"fmt"
	"math"
	"sync"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/internal/materialize"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// ai.onnx.ml::TreeEnsembleRegressor / TreeEnsembleClassifier (opset ai.onnx.ml v1).
// Both ops share the same tree representation and traversal; they differ only in
// how leaf weights are aggregated and post-processed.
// 両演算子は同一の木構造・走査ロジックを共有し、リーフ重みの集計と後処理のみが異なる。

const (
	treeModeLeq uint8 = iota
	treeModeLt
	treeModeGte
	treeModeGt
	treeModeEq
	treeModeNeq
	treeModeLeaf
)

type treeNode struct {
	mode      uint8
	tracks    bool    // missing value (NaN) follows the true branch
	feature   int32   // input feature index
	thr       float32 // branch threshold
	trueIdx   int32   // index into nodes of the true child (-1 for leaf)
	falseIdx  int32   // index into nodes of the false child
	leafStart int32   // [leafStart, leafEnd) range into leaves
	leafEnd   int32
}

type treeLeaf struct {
	target int32 // target index (regressor) or class index (classifier)
	weight float32
}

type treeEnsemble struct {
	nodes  []treeNode
	roots  []int32
	leaves []treeLeaf
}

// treeEnsembleCache avoids re-parsing the (large) attribute arrays on every Run.
// Run のたびに巨大な属性配列を再パースしないためのキャッシュ。
var treeEnsembleCache sync.Map // *ir.Node -> *treeEnsemble

func parseTreeMode(s string) (uint8, error) {
	switch s {
	case "BRANCH_LEQ":
		return treeModeLeq, nil
	case "BRANCH_LT":
		return treeModeLt, nil
	case "BRANCH_GTE":
		return treeModeGte, nil
	case "BRANCH_GT":
		return treeModeGt, nil
	case "BRANCH_EQ":
		return treeModeEq, nil
	case "BRANCH_NEQ":
		return treeModeNeq, nil
	case "LEAF":
		return treeModeLeaf, nil
	}
	return 0, fmt.Errorf("unsupported nodes_modes value %q", s)
}

// floatsAttr returns a float-list attribute, falling back to its "<name>_as_tensor"
// variant (ai.onnx.ml opset 3). Both being present is rejected as ambiguous.
// float 配列属性を返す。無ければ "<name>_as_tensor"(ai.onnx.ml opset 3)を参照する。
func floatsAttr(node *ir.Node, name string) ([]float32, error) {
	plain := node.GetAttrFloats(name, nil)
	ti := node.GetAttrTensor(name + "_as_tensor")
	if ti == nil {
		return plain, nil
	}
	if len(plain) != 0 {
		return nil, fmt.Errorf("both %s and %s_as_tensor are set", name, name)
	}
	data, err := materialize.Float32(ti)
	if err != nil {
		return nil, fmt.Errorf("%s_as_tensor: %w", name, err)
	}
	return data, nil
}

// loadTreeEnsemble builds the ensemble from node attributes. leafPrefix is "target"
// (regressor) or "class" (classifier).
func loadTreeEnsemble(node *ir.Node, leafPrefix string) (*treeEnsemble, error) {
	if v, ok := treeEnsembleCache.Load(node); ok {
		return v.(*treeEnsemble), nil
	}
	treeIDs := node.GetAttrInts("nodes_treeids", nil)
	nodeIDs := node.GetAttrInts("nodes_nodeids", nil)
	featIDs := node.GetAttrInts("nodes_featureids", nil)
	values, err := floatsAttr(node, "nodes_values")
	if err != nil {
		return nil, err
	}
	modes := node.GetAttrStrings("nodes_modes", nil)
	trueIDs := node.GetAttrInts("nodes_truenodeids", nil)
	falseIDs := node.GetAttrInts("nodes_falsenodeids", nil)
	tracks := node.GetAttrInts("nodes_missing_value_tracks_true", nil)

	n := len(nodeIDs)
	if n == 0 {
		return nil, fmt.Errorf("no tree nodes")
	}
	if len(treeIDs) != n || len(featIDs) != n || len(values) != n || len(modes) != n ||
		len(trueIDs) != n || len(falseIDs) != n || (len(tracks) != 0 && len(tracks) != n) {
		return nil, fmt.Errorf("inconsistent nodes_* attribute lengths")
	}

	type key struct{ tree, node int64 }
	index := make(map[key]int32, n)
	te := &treeEnsemble{nodes: make([]treeNode, n)}
	seenTree := map[int64]bool{}
	for i := 0; i < n; i++ {
		k := key{treeIDs[i], nodeIDs[i]}
		if _, dup := index[k]; dup {
			return nil, fmt.Errorf("duplicate node (tree %d, node %d)", k.tree, k.node)
		}
		index[k] = int32(i)
		if !seenTree[treeIDs[i]] {
			seenTree[treeIDs[i]] = true
			te.roots = append(te.roots, int32(i)) // first node of each tree is its root
		}
	}
	for i := 0; i < n; i++ {
		mode, err := parseTreeMode(modes[i])
		if err != nil {
			return nil, err
		}
		tn := &te.nodes[i]
		tn.mode = mode
		tn.feature = int32(featIDs[i])
		tn.thr = values[i]
		tn.tracks = len(tracks) != 0 && tracks[i] != 0
		tn.trueIdx, tn.falseIdx = -1, -1
		if mode != treeModeLeaf {
			t, ok1 := index[key{treeIDs[i], trueIDs[i]}]
			f, ok2 := index[key{treeIDs[i], falseIDs[i]}]
			if !ok1 || !ok2 {
				return nil, fmt.Errorf("node (tree %d, node %d) references a missing child", treeIDs[i], nodeIDs[i])
			}
			tn.trueIdx, tn.falseIdx = t, f
		}
	}

	// Leaf weights: group (tree,node) -> list of (target/class, weight), preserving order.
	// リーフ重み: (tree,node) 単位に (target/class, weight) をまとめる(順序保持)。
	lt := node.GetAttrInts(leafPrefix+"_treeids", nil)
	ln := node.GetAttrInts(leafPrefix+"_nodeids", nil)
	li := node.GetAttrInts(leafPrefix+"_ids", nil)
	lw, err := floatsAttr(node, leafPrefix+"_weights")
	if err != nil {
		return nil, err
	}
	if len(lt) != len(ln) || len(lt) != len(li) || len(lt) != len(lw) {
		return nil, fmt.Errorf("inconsistent %s_* attribute lengths", leafPrefix)
	}
	perNode := make([][]treeLeaf, n)
	for j := range lt {
		idx, ok := index[key{lt[j], ln[j]}]
		if !ok {
			return nil, fmt.Errorf("%s_* references missing node (tree %d, node %d)", leafPrefix, lt[j], ln[j])
		}
		perNode[idx] = append(perNode[idx], treeLeaf{target: int32(li[j]), weight: lw[j]})
	}
	for i := 0; i < n; i++ {
		te.nodes[i].leafStart = int32(len(te.leaves))
		te.leaves = append(te.leaves, perNode[i]...)
		te.nodes[i].leafEnd = int32(len(te.leaves))
	}
	treeEnsembleCache.Store(node, te)
	return te, nil
}

// leafFor walks one tree for a single sample and returns the leaf node.
func (te *treeEnsemble) leafFor(root int32, x []float32) *treeNode {
	cur := root
	for {
		nd := &te.nodes[cur]
		if nd.mode == treeModeLeaf {
			return nd
		}
		v := x[nd.feature]
		var cond bool
		switch nd.mode {
		case treeModeLeq:
			cond = v <= nd.thr
		case treeModeLt:
			cond = v < nd.thr
		case treeModeGte:
			cond = v >= nd.thr
		case treeModeGt:
			cond = v > nd.thr
		case treeModeEq:
			cond = v == nd.thr
		case treeModeNeq:
			cond = v != nd.thr
		}
		if !cond && nd.tracks && v != v { // NaN
			cond = true
		}
		if cond {
			cur = nd.trueIdx
		} else {
			cur = nd.falseIdx
		}
	}
}

// treeInput converts the input tensor to a row-major float32 matrix [N, F].
func treeInput(opName string, t tensor.Tensor) ([]float32, int, int, error) {
	shape := t.Shape()
	var n, f int
	switch len(shape) {
	case 1:
		n, f = 1, shape[0]
	case 2:
		n, f = shape[0], shape[1]
	default:
		return nil, 0, 0, fmt.Errorf("%s: input must be 1-D or 2-D, got shape %v", opName, shape)
	}
	switch x := t.(type) {
	case *tensor.Dense[float32]:
		return x.Data(), n, f, nil
	case *tensor.Dense[float64]:
		return convertToF32(x.Data()), n, f, nil
	case *tensor.Dense[int64]:
		return convertToF32(x.Data()), n, f, nil
	case *tensor.Dense[int32]:
		return convertToF32(x.Data()), n, f, nil
	}
	return nil, 0, 0, fmt.Errorf("%s: unsupported input type %T", opName, t)
}

func convertToF32[T float64 | int64 | int32](src []T) []float32 {
	out := make([]float32, len(src))
	for i, v := range src {
		out[i] = float32(v)
	}
	return out
}

func (te *treeEnsemble) checkFeatures(opName string, f int) error {
	for i := range te.nodes {
		if te.nodes[i].mode != treeModeLeaf && int(te.nodes[i].feature) >= f {
			return fmt.Errorf("%s: feature index %d out of range for %d input features", opName, te.nodes[i].feature, f)
		}
	}
	return nil
}

// applyPostTransform applies post_transform in place to one row of scores.
func applyPostTransform(kind string, s []float32) error {
	switch kind {
	case "", "NONE":
	case "LOGISTIC":
		for i, v := range s {
			s[i] = float32(1.0 / (1.0 + math.Exp(-float64(v))))
		}
	case "SOFTMAX", "SOFTMAX_ZERO":
		zero := kind == "SOFTMAX_ZERO"
		mx := float32(math.Inf(-1))
		for _, v := range s {
			if v > mx && !(zero && v == 0) {
				mx = v
			}
		}
		var sum float64
		for i, v := range s {
			if zero && v == 0 {
				continue
			}
			e := math.Exp(float64(v - mx))
			s[i] = float32(e)
			sum += e
		}
		for i, v := range s {
			if zero && v == 0 {
				continue
			}
			s[i] = float32(float64(v) / sum)
		}
	case "PROBIT":
		for i, v := range s {
			s[i] = float32(math.Sqrt2 * math.Erfinv(2*float64(v)-1))
		}
	default:
		return fmt.Errorf("unsupported post_transform %q", kind)
	}
	return nil
}

type treeAggregate int

const (
	aggSum treeAggregate = iota
	aggAverage
	aggMin
	aggMax
)

func parseAggregate(s string) (treeAggregate, error) {
	switch s {
	case "", "SUM":
		return aggSum, nil
	case "AVERAGE":
		return aggAverage, nil
	case "MIN":
		return aggMin, nil
	case "MAX":
		return aggMax, nil
	}
	return 0, fmt.Errorf("unsupported aggregate_function %q", s)
}

// accumulate evaluates every tree for one sample into scores (len = number of
// targets/classes). has marks the entries that received at least one leaf weight.
func (te *treeEnsemble) accumulate(agg treeAggregate, x []float32, scores []float32, has []bool) {
	for i := range scores {
		scores[i] = 0
		has[i] = false
	}
	for _, root := range te.roots {
		lf := te.leafFor(root, x)
		for _, l := range te.leaves[lf.leafStart:lf.leafEnd] {
			t := l.target
			switch agg {
			case aggMin:
				if !has[t] || l.weight < scores[t] {
					scores[t] = l.weight
				}
			case aggMax:
				if !has[t] || l.weight > scores[t] {
					scores[t] = l.weight
				}
			default:
				scores[t] += l.weight
			}
			has[t] = true
		}
	}
	if agg == aggAverage {
		inv := float32(len(te.roots))
		for i := range scores {
			scores[i] /= inv
		}
	}
}

func opTreeEnsembleRegressor(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	const name = "TreeEnsembleRegressor"
	if len(inputs) < 1 {
		return nil, fmt.Errorf("%s: missing input", name)
	}
	te, err := loadTreeEnsemble(node, "target")
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	x, n, f, err := treeInput(name, inputs[0])
	if err != nil {
		return nil, err
	}
	if err := te.checkFeatures(name, f); err != nil {
		return nil, err
	}
	agg, err := parseAggregate(node.GetAttrString("aggregate_function", "SUM"))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	nTargets := int(node.GetAttrInt("n_targets", 1))
	for _, l := range te.leaves {
		if int(l.target) < 0 || int(l.target) >= nTargets {
			return nil, fmt.Errorf("%s: target id %d out of range (n_targets=%d)", name, l.target, nTargets)
		}
	}
	base, err := floatsAttr(node, "base_values")
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	if len(base) != 0 && len(base) != nTargets {
		return nil, fmt.Errorf("%s: base_values length %d != n_targets %d", name, len(base), nTargets)
	}
	post := node.GetAttrString("post_transform", "NONE")

	out := make([]float32, n*nTargets)
	has := make([]bool, nTargets)
	for i := 0; i < n; i++ {
		row := out[i*nTargets : (i+1)*nTargets]
		te.accumulate(agg, x[i*f:(i+1)*f], row, has)
		for t := range row {
			if len(base) != 0 {
				row[t] += base[t]
			}
		}
		if err := applyPostTransform(post, row); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
	}
	return []tensor.Tensor{tensor.NewDense[float32](tensor.Shape{n, nTargets}, out)}, nil
}

func opTreeEnsembleClassifier(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	const name = "TreeEnsembleClassifier"
	if len(inputs) < 1 {
		return nil, fmt.Errorf("%s: missing input", name)
	}
	te, err := loadTreeEnsemble(node, "class")
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	x, n, f, err := treeInput(name, inputs[0])
	if err != nil {
		return nil, err
	}
	if err := te.checkFeatures(name, f); err != nil {
		return nil, err
	}
	labels := node.GetAttrInts("classlabels_int64s", nil)
	if len(labels) == 0 {
		if len(node.GetAttrStrings("classlabels_strings", nil)) != 0 {
			// The tensor package has no string dtype, so string labels cannot be produced.
			// tensor パッケージに string 型が無いため文字列ラベルは出力できない。
			return nil, fmt.Errorf("%s: classlabels_strings is not supported (no string tensor type); use classlabels_int64s", name)
		}
		return nil, fmt.Errorf("%s: classlabels_int64s is required", name)
	}
	nClasses := len(labels)
	distinct := map[int32]bool{}
	allPositive := true
	for _, l := range te.leaves {
		if int(l.target) < 0 || int(l.target) >= nClasses {
			return nil, fmt.Errorf("%s: class id %d out of range (%d classes)", name, l.target, nClasses)
		}
		distinct[l.target] = true
		if l.weight < 0 {
			allPositive = false
		}
	}
	base, err := floatsAttr(node, "base_values")
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	post := node.GetAttrString("post_transform", "NONE")

	// Binary special case: two classes but weights only for one of them
	// (e.g. LightGBM/XGBoost binary export). The second score is derived.
	// 2 クラスだが重みが片方のクラスにしか無い場合(LightGBM 等の二値出力)は2つ目のスコアを導出する。
	binary := nClasses == 2 && len(distinct) == 1 && len(base) <= 1

	nScores := nClasses
	scores := make([]float32, nClasses)
	has := make([]bool, nClasses)
	if binary {
		nScores = 2
	}
	z := make([]float32, n*nScores)
	y := make([]int64, n)
	for i := 0; i < n; i++ {
		te.accumulate(aggSum, x[i*f:(i+1)*f], scores, has)
		row := z[i*nScores : (i+1)*nScores]
		if binary {
			s := scores[0]
			if len(base) == 1 {
				s += base[0]
			}
			if allPositive {
				row[0], row[1] = 1-s, s
				if s > 0.5 {
					y[i] = labels[1]
				} else {
					y[i] = labels[0]
				}
			} else {
				row[0], row[1] = -s, s
				if s > 0 {
					y[i] = labels[1]
				} else {
					y[i] = labels[0]
				}
			}
		} else {
			if len(base) == nClasses {
				for c := range scores {
					scores[c] += base[c]
				}
			}
			best := 0
			for c := 0; c < nClasses; c++ {
				if scores[c] > scores[best] {
					best = c
				}
			}
			copy(row, scores)
			y[i] = labels[best]
		}
		if err := applyPostTransform(post, row); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
	}
	return []tensor.Tensor{
		tensor.NewDense[int64](tensor.Shape{n}, y),
		tensor.NewDense[float32](tensor.Shape{n, nScores}, z),
	}, nil
}

// opZipMap converts a float [N, C] score matrix into sequence<map<label, float>>
// (ai.onnx.ml::ZipMap, typically appended to classifiers such as CatBoost exports).
// float [N, C] のスコア行列を sequence<map<label, float>> に変換する
// (CatBoost 等の分類器エクスポートの末尾に付く ai.onnx.ml::ZipMap)。
func opZipMap(node *ir.Node, inputs []tensor.Tensor) ([]tensor.Tensor, error) {
	if len(inputs) < 1 {
		return nil, fmt.Errorf("ZipMap: missing input")
	}
	x, ok := inputs[0].(*tensor.Dense[float32])
	if !ok {
		return nil, fmt.Errorf("ZipMap: input must be float32, got %T", inputs[0])
	}
	shape := x.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("ZipMap: input must be 2-D [N, C], got shape %v", shape)
	}
	n, c := shape[0], shape[1]
	ints := node.GetAttrInts("classlabels_int64s", nil)
	strs := node.GetAttrStrings("classlabels_strings", nil)
	switch {
	case len(ints) != 0 && len(strs) != 0:
		return nil, fmt.Errorf("ZipMap: both classlabels_int64s and classlabels_strings are set")
	case len(ints) != 0:
		if len(ints) != c {
			return nil, fmt.Errorf("ZipMap: %d labels but input has %d columns", len(ints), c)
		}
		return []tensor.Tensor{tensor.NewMapSequenceInt64(ints, x.Data(), n)}, nil
	case len(strs) != 0:
		if len(strs) != c {
			return nil, fmt.Errorf("ZipMap: %d labels but input has %d columns", len(strs), c)
		}
		return []tensor.Tensor{tensor.NewMapSequenceString(strs, x.Data(), n)}, nil
	}
	return nil, fmt.Errorf("ZipMap: classlabels_int64s or classlabels_strings is required")
}
