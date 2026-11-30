package ops

import (
	"math"
	"testing"

	"github.com/Kazuhito00/onnx-purego-interpreter/internal/ir"
	"github.com/Kazuhito00/onnx-purego-interpreter/tensor"
)

// One tree: node0: x[0] <= 1 ? leaf1(weight 10) : leaf2(weight -4).
func treeAttrs(mode string, tracks int64) map[string]ir.AttrValue {
	return map[string]ir.AttrValue{
		"nodes_treeids":                   ir.AttrInts{Value: []int64{0, 0, 0}},
		"nodes_nodeids":                   ir.AttrInts{Value: []int64{0, 1, 2}},
		"nodes_featureids":                ir.AttrInts{Value: []int64{0, 0, 0}},
		"nodes_values":                    ir.AttrFloats{Value: []float32{1, 0, 0}},
		"nodes_modes":                     ir.AttrStrings{Value: []string{mode, "LEAF", "LEAF"}},
		"nodes_truenodeids":               ir.AttrInts{Value: []int64{1, 0, 0}},
		"nodes_falsenodeids":              ir.AttrInts{Value: []int64{2, 0, 0}},
		"nodes_missing_value_tracks_true": ir.AttrInts{Value: []int64{tracks, 0, 0}},
	}
}

func runRegressor(t *testing.T, attrs map[string]ir.AttrValue, x []float32) []float32 {
	t.Helper()
	attrs["target_treeids"] = ir.AttrInts{Value: []int64{0, 0}}
	attrs["target_nodeids"] = ir.AttrInts{Value: []int64{1, 2}}
	attrs["target_ids"] = ir.AttrInts{Value: []int64{0, 0}}
	attrs["target_weights"] = ir.AttrFloats{Value: []float32{10, -4}}
	in := tensor.NewDense[float32](tensor.Shape{len(x), 1}, x)
	out, err := opTreeEnsembleRegressor(makeNode("TreeEnsembleRegressor", attrs), []tensor.Tensor{in})
	if err != nil {
		t.Fatal(err)
	}
	return out[0].(*tensor.Dense[float32]).Data()
}

func TestTreeEnsembleRegressorModesAndNaN(t *testing.T) {
	nan := float32(math.NaN())
	cases := []struct {
		mode   string
		tracks int64
		x      []float32
		want   []float32
	}{
		{"BRANCH_LEQ", 0, []float32{1, 2, nan}, []float32{10, -4, -4}},
		{"BRANCH_LEQ", 1, []float32{nan}, []float32{10}},
		{"BRANCH_LT", 0, []float32{0, 1}, []float32{10, -4}},
		{"BRANCH_GTE", 0, []float32{1, 0}, []float32{10, -4}},
		{"BRANCH_GT", 0, []float32{2, 1}, []float32{10, -4}},
		{"BRANCH_EQ", 0, []float32{1, 2}, []float32{10, -4}},
		{"BRANCH_NEQ", 0, []float32{2, 1}, []float32{10, -4}},
	}
	for _, c := range cases {
		got := runRegressor(t, treeAttrs(c.mode, c.tracks), c.x)
		assertClose(t, c.mode, got, c.want, 0)
	}
}

func TestTreeEnsembleRegressorBaseAndPost(t *testing.T) {
	attrs := treeAttrs("BRANCH_LEQ", 0)
	attrs["base_values"] = ir.AttrFloats{Value: []float32{1}}
	attrs["post_transform"] = ir.AttrString{Value: "LOGISTIC"}
	got := runRegressor(t, attrs, []float32{0})
	want := float32(1 / (1 + math.Exp(-11)))
	assertClose(t, "logistic", got, []float32{want}, 1e-6)
}

func TestTreeEnsembleClassifierBinaryNegativeWeights(t *testing.T) {
	attrs := treeAttrs("BRANCH_LEQ", 0)
	attrs["class_treeids"] = ir.AttrInts{Value: []int64{0, 0}}
	attrs["class_nodeids"] = ir.AttrInts{Value: []int64{1, 2}}
	attrs["class_ids"] = ir.AttrInts{Value: []int64{0, 0}}
	attrs["class_weights"] = ir.AttrFloats{Value: []float32{2, -3}}
	attrs["classlabels_int64s"] = ir.AttrInts{Value: []int64{5, 7}}
	attrs["post_transform"] = ir.AttrString{Value: "LOGISTIC"}
	in := tensor.NewDense[float32](tensor.Shape{2, 1}, []float32{0, 5})
	out, err := opTreeEnsembleClassifier(makeNode("TreeEnsembleClassifier", attrs), []tensor.Tensor{in})
	if err != nil {
		t.Fatal(err)
	}
	labels := out[0].(*tensor.Dense[int64]).Data()
	if labels[0] != 7 || labels[1] != 5 { // score 2>0 -> label[1]; -3<=0 -> label[0]
		t.Fatalf("labels=%v", labels)
	}
	p0 := float32(1 / (1 + math.Exp(-2)))
	p1 := float32(1 / (1 + math.Exp(3)))
	assertClose(t, "probs", out[1].(*tensor.Dense[float32]).Data(), []float32{1 - p0, p0, 1 - p1, p1}, 1e-6)
}

func TestTreeEnsembleClassifierMulticlass(t *testing.T) {
	attrs := treeAttrs("BRANCH_LEQ", 0)
	attrs["class_treeids"] = ir.AttrInts{Value: []int64{0, 0, 0, 0}}
	attrs["class_nodeids"] = ir.AttrInts{Value: []int64{1, 1, 2, 2}}
	attrs["class_ids"] = ir.AttrInts{Value: []int64{0, 1, 1, 2}}
	attrs["class_weights"] = ir.AttrFloats{Value: []float32{1, 3, 2, 5}}
	attrs["classlabels_int64s"] = ir.AttrInts{Value: []int64{10, 20, 30}}
	in := tensor.NewDense[float32](tensor.Shape{2, 1}, []float32{0, 5})
	out, err := opTreeEnsembleClassifier(makeNode("TreeEnsembleClassifier", attrs), []tensor.Tensor{in})
	if err != nil {
		t.Fatal(err)
	}
	labels := out[0].(*tensor.Dense[int64]).Data()
	if labels[0] != 20 || labels[1] != 30 {
		t.Fatalf("labels=%v", labels)
	}
	assertClose(t, "scores", out[1].(*tensor.Dense[float32]).Data(), []float32{1, 3, 0, 0, 2, 5}, 0)
}

func TestTreeEnsembleRejectsBadFeatureIndex(t *testing.T) {
	attrs := treeAttrs("BRANCH_LEQ", 0)
	attrs["target_treeids"] = ir.AttrInts{Value: []int64{0}}
	attrs["target_nodeids"] = ir.AttrInts{Value: []int64{1}}
	attrs["target_ids"] = ir.AttrInts{Value: []int64{0}}
	attrs["target_weights"] = ir.AttrFloats{Value: []float32{1}}
	in := tensor.NewDense[float32](tensor.Shape{1, 0}, []float32{})
	if _, err := opTreeEnsembleRegressor(makeNode("TreeEnsembleRegressor", attrs), []tensor.Tensor{in}); err == nil {
		t.Fatal("expected error for out-of-range feature index")
	}
}

func treeFloatTensorAttr(vals ...float32) ir.AttrTensor {
	return ir.AttrTensor{Value: &ir.Initializer{DType: ir.DataTypeFloat, Shape: ir.Shape{int64(len(vals))}, FloatData: vals}}
}

func TestTreeEnsembleAsTensorAttrs(t *testing.T) {
	attrs := treeAttrs("BRANCH_LEQ", 0)
	attrs["nodes_values_as_tensor"] = treeFloatTensorAttr(1, 0, 0)
	delete(attrs, "nodes_values")
	attrs["target_treeids"] = ir.AttrInts{Value: []int64{0, 0}}
	attrs["target_nodeids"] = ir.AttrInts{Value: []int64{1, 2}}
	attrs["target_ids"] = ir.AttrInts{Value: []int64{0, 0}}
	attrs["target_weights_as_tensor"] = treeFloatTensorAttr(10, -4)
	attrs["base_values_as_tensor"] = treeFloatTensorAttr(1)
	in := tensor.NewDense[float32](tensor.Shape{2, 1}, []float32{0, 5})
	out, err := opTreeEnsembleRegressor(makeNode("TreeEnsembleRegressor", attrs), []tensor.Tensor{in})
	if err != nil {
		t.Fatal(err)
	}
	assertClose(t, "as_tensor", out[0].(*tensor.Dense[float32]).Data(), []float32{11, -3}, 0)
}

func TestTreeEnsembleRejectsAmbiguousAndStringLabels(t *testing.T) {
	attrs := treeAttrs("BRANCH_LEQ", 0)
	attrs["nodes_values_as_tensor"] = treeFloatTensorAttr(1, 0, 0) // nodes_values also set
	in := tensor.NewDense[float32](tensor.Shape{1, 1}, []float32{0})
	if _, err := opTreeEnsembleRegressor(makeNode("TreeEnsembleRegressor", attrs), []tensor.Tensor{in}); err == nil {
		t.Fatal("expected error when both nodes_values and nodes_values_as_tensor are set")
	}

	cls := treeAttrs("BRANCH_LEQ", 0)
	cls["class_treeids"] = ir.AttrInts{Value: []int64{0}}
	cls["class_nodeids"] = ir.AttrInts{Value: []int64{1}}
	cls["class_ids"] = ir.AttrInts{Value: []int64{0}}
	cls["class_weights"] = ir.AttrFloats{Value: []float32{1}}
	cls["classlabels_strings"] = ir.AttrStrings{Value: []string{"a", "b"}}
	if _, err := opTreeEnsembleClassifier(makeNode("TreeEnsembleClassifier", cls), []tensor.Tensor{in}); err == nil {
		t.Fatal("expected error for classlabels_strings")
	}
}

func TestZipMap(t *testing.T) {
	x := tensor.NewDense[float32](tensor.Shape{2, 3}, []float32{0.1, 0.2, 0.7, 0.5, 0.25, 0.25})

	out, err := opZipMap(makeNode("ZipMap", map[string]ir.AttrValue{
		"classlabels_int64s": ir.AttrInts{Value: []int64{4, 5, 6}},
	}), []tensor.Tensor{x})
	if err != nil {
		t.Fatal(err)
	}
	ms := out[0].(*tensor.MapSequence).Int64Maps()
	if len(ms) != 2 || ms[0][6] != 0.7 || ms[1][4] != 0.5 || ms[1][5] != 0.25 {
		t.Fatalf("int64 maps=%v", ms)
	}

	out, err = opZipMap(makeNode("ZipMap", map[string]ir.AttrValue{
		"classlabels_strings": ir.AttrStrings{Value: []string{"a", "b", "c"}},
	}), []tensor.Tensor{x})
	if err != nil {
		t.Fatal(err)
	}
	sm := out[0].(*tensor.MapSequence).StringMaps()
	if len(sm) != 2 || sm[0]["c"] != 0.7 || sm[1]["a"] != 0.5 {
		t.Fatalf("string maps=%v", sm)
	}

	bad := []map[string]ir.AttrValue{
		nil, // no labels
		{"classlabels_int64s": ir.AttrInts{Value: []int64{1, 2}}}, // wrong count
	}
	for _, a := range bad {
		if _, err := opZipMap(makeNode("ZipMap", a), []tensor.Tensor{x}); err == nil {
			t.Fatalf("expected error for attrs %v", a)
		}
	}
}
