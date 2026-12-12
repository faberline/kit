//! Coverage tests for the paths of generic `NdArray` methods.
//!
//! llvm-cov counts a generic function by its best instantiation, and each
//! test binary has its own instantiations. So each test here drives all
//! paths of one method with one element type: the error paths and the
//! normal paths. Expected values are computed by hand and agree with NumPy.

use arraykit::array::{ArrayError, AxisSlice, NdArray, SliceInfo};

fn f(data: Vec<f64>, shape: Vec<usize>) -> NdArray<f64> {
    NdArray::new(data, shape).unwrap()
}

fn i(data: Vec<i32>, shape: Vec<usize>) -> NdArray<i32> {
    NdArray::new(data, shape).unwrap()
}

// ============================================================================
// ndarray.rs
// ============================================================================

#[test]
fn new_bool_checks_the_data_length() {
    let r = NdArray::<bool>::new(vec![true], vec![2usize]);
    assert!(
        matches!(
            r,
            Err(ArrayError::DataLengthMismatch {
                len: 1,
                expected: 2,
                ..
            })
        ),
        "{r:?}"
    );
    let a = NdArray::<bool>::new(vec![true, false], vec![2usize]).unwrap();
    assert_eq!(a.data(), &[true, false]);
}

#[test]
fn arange_f64_rejects_a_zero_step_and_counts_the_values() {
    let r = NdArray::<f64>::arange(0.0, 1.0, 0.0);
    assert!(matches!(r, Err(ArrayError::InvalidOperation(_))), "{r:?}");
    // np.arange(0.0, 1.0, 0.25) -> [0.0, 0.25, 0.5, 0.75]
    let a = NdArray::<f64>::arange(0.0, 1.0, 0.25).unwrap();
    assert_eq!(a.data(), &[0.0, 0.25, 0.5, 0.75]);
}

#[test]
fn diag_f64_builds_extracts_and_rejects_3d() {
    // np.diag([1, 2]) -> [[1, 0], [0, 2]]
    let d = NdArray::diag(&f(vec![1.0, 2.0], vec![2])).unwrap();
    assert_eq!(d.dims(), &[2, 2]);
    assert_eq!(d.data(), &[1.0, 0.0, 0.0, 2.0]);
    // np.diag([[1, 2, 3], [4, 5, 6]]) -> [1, 5]
    let d = NdArray::diag(&f(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3])).unwrap();
    assert_eq!(d.data(), &[1.0, 5.0]);
    let r = NdArray::diag(&NdArray::<f64>::zeros(vec![2, 2, 2]));
    assert!(matches!(r, Err(ArrayError::ShapeMismatch { .. })), "{r:?}");
}

#[test]
fn reshape_f64_checks_the_size() {
    let a = f(vec![1.0, 2.0, 3.0, 4.0], vec![4]);
    let r = a.reshape(vec![3usize]);
    assert!(matches!(r, Err(ArrayError::ShapeMismatch { .. })), "{r:?}");
    let b = a.reshape(vec![2usize, 2]).unwrap();
    assert_eq!(b.dims(), &[2, 2]);
    assert_eq!(b.data(), &[1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn slice_f64_covers_index_positive_negative_and_implicit_full_axes() {
    let a = f(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let tail = AxisSlice::Slice {
        start: Some(1),
        stop: None,
        step: None,
    };
    // a[1:] -> [[4, 5, 6]]: the second axis is implicit and full.
    let s = a.slice(&SliceInfo::new(vec![tail])).unwrap();
    assert_eq!(s.dims(), &[1, 3]);
    assert_eq!(s.data(), &[4.0, 5.0, 6.0]);
    // a[1, ::-1] -> [6, 5, 4]
    let rev = AxisSlice::Slice {
        start: None,
        stop: None,
        step: Some(-1),
    };
    let s = a
        .slice(&SliceInfo::new(vec![AxisSlice::Index(1), rev]))
        .unwrap();
    assert_eq!(s.dims(), &[3]);
    assert_eq!(s.data(), &[6.0, 5.0, 4.0]);
}

#[test]
fn transpose_axes_f64_checks_the_permutation_and_permutes() {
    let a = f(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let r = a.transpose_axes(&[0]);
    assert!(matches!(r, Err(ArrayError::ShapeMismatch { .. })), "{r:?}");
    let r = a.transpose_axes(&[0, 0]);
    assert!(matches!(r, Err(ArrayError::ShapeMismatch { .. })), "{r:?}");
    // np.transpose(a, (1, 0)) -> [[1, 4], [2, 5], [3, 6]]
    let t = a.transpose_axes(&[1, 0]).unwrap();
    assert_eq!(t.dims(), &[3, 2]);
    assert_eq!(t.data(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

// ============================================================================
// indexing.rs
// ============================================================================

#[test]
fn fancy_index_i32_covers_0d_bounds_1d_and_2d() {
    let r = i(vec![7], vec![]).fancy_index(&[0]);
    assert!(matches!(r, Err(ArrayError::InvalidOperation(_))), "{r:?}");

    let v = i(vec![10, 20, 30], vec![3]);
    let r = v.fancy_index(&[3]);
    assert!(
        matches!(r, Err(ArrayError::IndexOutOfBounds { .. })),
        "{r:?}"
    );
    assert_eq!(v.fancy_index(&[2, 0]).unwrap().data(), &[30, 10]);

    // m[[1, 1, 0]] selects whole rows.
    let m = i(vec![1, 2, 3, 4], vec![2, 2]);
    let r = m.fancy_index(&[1, 1, 0]).unwrap();
    assert_eq!(r.dims(), &[3, 2]);
    assert_eq!(r.data(), &[3, 4, 3, 4, 1, 2]);
}

#[test]
fn bool_index_f64_checks_the_mask_and_selects() {
    let a = f(vec![1.0, 2.0, 3.0], vec![3]);
    let r = a.bool_index(&[true]);
    assert!(matches!(r, Err(ArrayError::ShapeMismatch { .. })), "{r:?}");
    let s = a.bool_index(&[true, false, true]).unwrap();
    assert_eq!(s.dims(), &[2]);
    assert_eq!(s.data(), &[1.0, 3.0]);
}

#[test]
fn bool_index_array_i32_checks_the_mask_and_selects() {
    let a = i(vec![1, 2, 3], vec![3]);
    let short = NdArray::new(vec![true, false], vec![2usize]).unwrap();
    let r = a.bool_index_array(&short);
    assert!(matches!(r, Err(ArrayError::ShapeMismatch { .. })), "{r:?}");
    let mask = NdArray::new(vec![false, true, true], vec![3usize]).unwrap();
    assert_eq!(a.bool_index_array(&mask).unwrap().data(), &[2, 3]);
}

#[test]
fn bool_set_f64_checks_the_mask_and_sets() {
    let mut a = f(vec![1.0, 2.0, 3.0], vec![3]);
    let r = a.bool_set(&[true], 0.0);
    assert!(matches!(r, Err(ArrayError::ShapeMismatch { .. })), "{r:?}");
    assert_eq!(a.data(), &[1.0, 2.0, 3.0]);
    a.bool_set(&[false, true, true], 9.0).unwrap();
    assert_eq!(a.data(), &[1.0, 9.0, 9.0]);
}

// ============================================================================
// linalg.rs
// ============================================================================

#[test]
fn dot_i32_covers_each_shape_pair() {
    let v = i(vec![5, 6], vec![2]);
    let m = i(vec![1, 2, 3, 4], vec![2, 2]);
    let bad = i(vec![1, 2, 3], vec![3]);

    // 1-D . 1-D: 5*5 + 6*6 = 61
    assert_eq!(v.dot(&v).unwrap().data(), &[61]);
    let r = v.dot(&bad);
    assert!(matches!(r, Err(ArrayError::ShapeMismatch { .. })), "{r:?}");

    // 2-D . 2-D: [[1, 2], [3, 4]] @ itself = [[7, 10], [15, 22]]
    assert_eq!(m.dot(&m).unwrap().data(), &[7, 10, 15, 22]);

    // 2-D . 1-D: [[1, 2], [3, 4]] @ [5, 6] = [17, 39]
    let r = m.dot(&v).unwrap();
    assert_eq!(r.dims(), &[2]);
    assert_eq!(r.data(), &[17, 39]);
    let r = m.dot(&bad);
    assert!(matches!(r, Err(ArrayError::ShapeMismatch { .. })), "{r:?}");

    // 1-D . 2-D is not supported.
    let r = v.dot(&m);
    assert!(matches!(r, Err(ArrayError::ShapeMismatch { .. })), "{r:?}");
}

#[test]
fn outer_f64_checks_ndim_and_multiplies() {
    let m = f(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
    let v = f(vec![1.0, 2.0], vec![2]);
    let r = m.outer(&v);
    assert!(matches!(r, Err(ArrayError::ShapeMismatch { .. })), "{r:?}");
    // np.outer([1, 2], [3, 4, 5]) -> [[3, 4, 5], [6, 8, 10]]
    let o = v.outer(&f(vec![3.0, 4.0, 5.0], vec![3])).unwrap();
    assert_eq!(o.dims(), &[2, 3]);
    assert_eq!(o.data(), &[3.0, 4.0, 5.0, 6.0, 8.0, 10.0]);
}

// ============================================================================
// manip.rs
// ============================================================================

#[test]
fn concatenate_i32_covers_each_check_and_both_layouts() {
    let none: &[&NdArray<i32>] = &[];
    let r = NdArray::concatenate(none, 0);
    assert!(matches!(r, Err(ArrayError::InvalidOperation(_))), "{r:?}");

    let a = i(vec![1, 2, 3, 4], vec![2, 2]);
    let r = NdArray::concatenate(&[&a, &a], 2);
    assert!(
        matches!(r, Err(ArrayError::IndexOutOfBounds { .. })),
        "{r:?}"
    );

    let flat = i(vec![1, 2], vec![2]);
    let r = NdArray::concatenate(&[&a, &flat], 0);
    assert!(matches!(r, Err(ArrayError::ShapeMismatch { .. })), "{r:?}");

    let wide = i(vec![1, 2, 3], vec![1, 3]);
    let r = NdArray::concatenate(&[&a, &wide], 0);
    assert!(matches!(r, Err(ArrayError::ShapeMismatch { .. })), "{r:?}");

    // 1-D: [1, 2] + [3] -> [1, 2, 3]
    let r = NdArray::concatenate(&[&flat, &i(vec![3], vec![1])], 0).unwrap();
    assert_eq!(r.data(), &[1, 2, 3]);

    let empty = i(vec![], vec![2, 0]);
    let r = NdArray::concatenate(&[&empty, &empty], 1).unwrap();
    assert_eq!(r.dims(), &[2, 0]);

    // 2-D, axis 1: [[1, 2], [3, 4]] + [[5], [6]] -> [[1, 2, 5], [3, 4, 6]]
    let col = i(vec![5, 6], vec![2, 1]);
    let r = NdArray::concatenate(&[&a, &col], 1).unwrap();
    assert_eq!(r.dims(), &[2, 3]);
    assert_eq!(r.data(), &[1, 2, 5, 3, 4, 6]);
}

#[test]
fn stack_f64_covers_each_check_and_each_axis() {
    let none: &[&NdArray<f64>] = &[];
    let r = NdArray::stack(none, 0);
    assert!(matches!(r, Err(ArrayError::InvalidOperation(_))), "{r:?}");

    let a = f(vec![1.0, 2.0], vec![2]);
    let b = f(vec![3.0, 4.0], vec![2]);
    let c = f(vec![1.0, 2.0, 3.0], vec![3]);
    let r = NdArray::stack(&[&a, &c], 0);
    assert!(matches!(r, Err(ArrayError::ShapeMismatch { .. })), "{r:?}");
    let r = NdArray::stack(&[&a, &b], 2);
    assert!(
        matches!(r, Err(ArrayError::InvalidAxis { axis: 2, ndim: 2 })),
        "{r:?}"
    );

    // np.stack([a, b], axis=0) -> [[1, 2], [3, 4]]
    let s = NdArray::stack(&[&a, &b], 0).unwrap();
    assert_eq!(s.dims(), &[2, 2]);
    assert_eq!(s.data(), &[1.0, 2.0, 3.0, 4.0]);
    // np.stack([a, b], axis=1) -> [[1, 3], [2, 4]]
    let s = NdArray::stack(&[&a, &b], 1).unwrap();
    assert_eq!(s.data(), &[1.0, 3.0, 2.0, 4.0]);
}

#[test]
fn vstack_f64_covers_empty_1d_and_2d_input() {
    let none: &[&NdArray<f64>] = &[];
    let r = NdArray::vstack(none);
    assert!(matches!(r, Err(ArrayError::InvalidOperation(_))), "{r:?}");

    // np.vstack([[1, 2], [3, 4]]) of two 1-D arrays -> shape (2, 2)
    let a = f(vec![1.0, 2.0], vec![2]);
    let b = f(vec![3.0, 4.0], vec![2]);
    let s = NdArray::vstack(&[&a, &b]).unwrap();
    assert_eq!(s.dims(), &[2, 2]);
    assert_eq!(s.data(), &[1.0, 2.0, 3.0, 4.0]);

    // Two (1, 2) arrays -> shape (2, 2)
    let r1 = f(vec![1.0, 2.0], vec![1, 2]);
    let r2 = f(vec![3.0, 4.0], vec![1, 2]);
    let s = NdArray::vstack(&[&r1, &r2]).unwrap();
    assert_eq!(s.dims(), &[2, 2]);
    assert_eq!(s.data(), &[1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn tile_f64_covers_no_reps_more_reps_and_equal_ndim() {
    let a = f(vec![1.0, 2.0], vec![2]);
    let t = a.tile(&[]).unwrap();
    assert_eq!(t.dims(), &[2]);
    assert_eq!(t.data(), &[1.0, 2.0]);

    // np.tile([1, 2], (2, 2)) -> [[1, 2, 1, 2], [1, 2, 1, 2]]
    let t = a.tile(&[2, 2]).unwrap();
    assert_eq!(t.dims(), &[2, 4]);
    assert_eq!(t.data(), &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);

    // np.tile([[1, 2], [3, 4]], (1, 2)) -> [[1, 2, 1, 2], [3, 4, 3, 4]]
    let m = f(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
    let t = m.tile(&[1, 2]).unwrap();
    assert_eq!(t.dims(), &[2, 4]);
    assert_eq!(t.data(), &[1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);
}

#[test]
fn argsort_f64_puts_each_nan_last_in_input_order() {
    // np.argsort([nan, 2.0, nan, 1.0], kind="stable") -> [3, 1, 0, 2]
    let a = f(vec![f64::NAN, 2.0, f64::NAN, 1.0], vec![4]);
    assert_eq!(a.argsort(), vec![3, 1, 0, 2]);
    // Both orders of one NaN and one number.
    assert_eq!(f(vec![f64::NAN, 1.0], vec![2]).argsort(), vec![1, 0]);
    assert_eq!(f(vec![1.0, f64::NAN], vec![2]).argsort(), vec![0, 1]);
}

// ============================================================================
// stats.rs
// ============================================================================

#[test]
fn mean_f64_of_f64_covers_empty_and_plain_input() {
    assert!(f(vec![], vec![0]).mean_f64().is_nan());
    assert_eq!(f(vec![1.0, 2.0], vec![2]).mean_f64(), 1.5);
    assert_eq!(f(vec![0.1; 3], vec![3]).mean_f64(), 0.1);
}

#[test]
fn max_axis_f64_covers_a_bad_axis_an_empty_output_and_each_axis() {
    let a = f(vec![1.0, 5.0, 3.0, 4.0, 2.0, 6.0], vec![2, 3]);
    let r = a.max_axis(2);
    assert!(
        matches!(r, Err(ArrayError::IndexOutOfBounds { .. })),
        "{r:?}"
    );

    // Shape (0, 3) reduced along axis 1 gives shape (0,).
    let m = NdArray::<f64>::zeros(vec![0, 3]).max_axis(1).unwrap();
    assert_eq!(m.dims(), &[0]);
    assert!(m.data().is_empty());

    // np.max([[1, 5, 3], [4, 2, 6]], axis=0) -> [4, 5, 6]; axis=1 -> [5, 6]
    assert_eq!(a.max_axis(0).unwrap().data(), &[4.0, 5.0, 6.0]);
    assert_eq!(a.max_axis(1).unwrap().data(), &[5.0, 6.0]);
}

#[test]
fn argmin_argmax_f64_cover_empty_nan_and_plain_input() {
    let e = f(vec![], vec![0]);
    assert_eq!(e.argmin(), None);
    assert_eq!(e.argmax(), None);

    // NumPy returns the index of the first NaN.
    let n = f(vec![1.0, f64::NAN, 0.0, f64::NAN], vec![4]);
    assert_eq!(n.argmin(), Some(1));
    assert_eq!(n.argmax(), Some(1));

    let p = f(vec![3.0, 1.0, 4.0, 1.0, 5.0], vec![5]);
    assert_eq!(p.argmin(), Some(1));
    assert_eq!(p.argmax(), Some(4));
}

// ============================================================================
// view.rs
// ============================================================================

#[test]
fn view_transpose_axes_f64_checks_the_permutation_and_permutes() {
    let a = f(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let v = a.view();
    let r = v.transpose_axes(&[0]);
    assert!(matches!(r, Err(ArrayError::ShapeMismatch { .. })), "{r:?}");
    let r = v.transpose_axes(&[0, 2]);
    assert!(
        matches!(r, Err(ArrayError::InvalidAxis { axis: 2, ndim: 2 })),
        "{r:?}"
    );
    let r = v.transpose_axes(&[1, 1]);
    assert!(matches!(r, Err(ArrayError::ShapeMismatch { .. })), "{r:?}");
    let t = v.transpose_axes(&[1, 0]).unwrap();
    assert_eq!(t.dims(), &[3, 2]);
    assert_eq!(t.to_owned().data(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

// ============================================================================
// window.rs
// ============================================================================

#[test]
fn roll_i32_covers_empty_and_both_directions() {
    let e = i(vec![], vec![0]).roll(3);
    assert_eq!(e.dims(), &[0]);
    assert!(e.data().is_empty());
    let a = i(vec![1, 2, 3, 4], vec![4]);
    // np.roll([1, 2, 3, 4], 1) -> [4, 1, 2, 3]; shift -1 -> [2, 3, 4, 1]
    assert_eq!(a.roll(1).data(), &[4, 1, 2, 3]);
    assert_eq!(a.roll(-1).data(), &[2, 3, 4, 1]);
}

#[test]
fn rot90_f64_covers_1d_a_full_turn_and_one_turn() {
    let r = f(vec![1.0, 2.0], vec![2]).rot90(1);
    assert!(matches!(r, Err(ArrayError::InvalidOperation(_))), "{r:?}");

    let a = f(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    assert_eq!(a.rot90(4).unwrap().data(), a.data());
    // np.rot90([[1, 2, 3], [4, 5, 6]]) -> [[3, 6], [2, 5], [1, 4]]
    let r = a.rot90(1).unwrap();
    assert_eq!(r.dims(), &[3, 2]);
    assert_eq!(r.data(), &[3.0, 6.0, 2.0, 5.0, 1.0, 4.0]);
}

#[test]
fn allclose_f64_covers_a_shape_difference_and_both_results() {
    let a = f(vec![1.0, 2.0], vec![2]);
    assert!(!a.allclose(&f(vec![1.0, 2.0], vec![1, 2]), 1e-5, 1e-8));
    assert!(a.allclose(&f(vec![1.0, 2.0 + 1e-9], vec![2]), 1e-5, 1e-8));
    assert!(!a.allclose(&f(vec![1.0, 2.1], vec![2]), 1e-5, 1e-8));
}

#[test]
fn allclose_treats_equal_infinities_as_close() {
    // np.allclose([inf, -inf, 1], [inf, -inf, 1]) -> True
    let a = f(vec![f64::INFINITY, f64::NEG_INFINITY, 1.0], vec![3]);
    assert!(a.allclose(&a.clone(), 1e-5, 1e-8));
    // np.allclose([inf], [-inf]) -> False
    let inf = f(vec![f64::INFINITY], vec![1]);
    assert!(!inf.allclose(&f(vec![f64::NEG_INFINITY], vec![1]), 1e-5, 1e-8));
    // np.allclose([inf], [1e308]) -> False
    assert!(!inf.allclose(&f(vec![1e308], vec![1]), 1e-5, 1e-8));
    // np.allclose([1.0], [inf]) -> False
    assert!(!f(vec![1.0], vec![1]).allclose(&inf, 1e-5, 1e-8));
    // np.allclose([nan], [nan]) -> False
    let nan = f(vec![f64::NAN], vec![1]);
    assert!(!nan.allclose(&nan.clone(), 1e-5, 1e-8));
}

#[test]
fn mean_axis_f64_covers_a_bad_axis_and_each_axis() {
    let a = f(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let r = a.mean_axis(2);
    assert!(
        matches!(r, Err(ArrayError::IndexOutOfBounds { .. })),
        "{r:?}"
    );
    // np.mean(a, axis=0) -> [2.5, 3.5, 4.5]; axis=1 -> [2, 5]
    assert_eq!(a.mean_axis(0).unwrap().data(), &[2.5, 3.5, 4.5]);
    assert_eq!(a.mean_axis(1).unwrap().data(), &[2.0, 5.0]);
}

#[test]
fn var_axis_f64_covers_a_bad_axis_one_sample_and_many_samples() {
    let a = f(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let r = a.var_axis(2);
    assert!(
        matches!(r, Err(ArrayError::IndexOutOfBounds { .. })),
        "{r:?}"
    );
    // np.var(a, axis=0, ddof=1) -> [4.5, 4.5, 4.5]; axis=1 -> [1, 1]
    assert_eq!(a.var_axis(0).unwrap().data(), &[4.5, 4.5, 4.5]);
    assert_eq!(a.var_axis(1).unwrap().data(), &[1.0, 1.0]);
    // One sample in each slice gives NaN, as `np.var(ddof=1)`.
    let row = f(vec![1.0, 2.0, 3.0], vec![1, 3]);
    assert!(row.var_axis(0).unwrap().data().iter().all(|v| v.is_nan()));
    assert!(row.std_axis(0).unwrap().data().iter().all(|v| v.is_nan()));
    // An empty axis gives NaN too.
    let empty = f(Vec::new(), vec![0, 3]);
    assert!(empty.var_axis(0).unwrap().data().iter().all(|v| v.is_nan()));
    assert_eq!(empty.var_axis(0).unwrap().data().len(), 3);
}

#[test]
fn view_data_ptr_f64_covers_empty_and_non_empty_views() {
    let a = f(vec![1.0, 2.0], vec![2]);
    assert_eq!(a.view().data_ptr(), a.data().as_ptr());
    let e = f(vec![], vec![0]);
    assert_eq!(e.view().data_ptr(), e.data().as_ptr());
}

// ============================================================================
// math.rs
// ============================================================================

#[test]
fn linspace_f64_covers_zero_one_and_many_values() {
    assert_eq!(NdArray::<f64>::linspace(0.0, 1.0, 0).dims(), &[0]);
    assert_eq!(NdArray::<f64>::linspace(3.0, 9.0, 1).data(), &[3.0]);
    assert_eq!(
        NdArray::<f64>::linspace(0.0, 1.0, 5).data(),
        &[0.0, 0.25, 0.5, 0.75, 1.0]
    );
}

#[test]
fn where_cond_f64_checks_the_sizes_and_selects() {
    let a = f(vec![1.0, 2.0, 3.0], vec![3]);
    let b = f(vec![10.0, 20.0, 30.0], vec![3]);
    assert!(matches!(
        a.where_cond(&[true], &b),
        Err(ArrayError::ShapeMismatch { .. })
    ));
    let short = f(vec![10.0], vec![1]);
    assert!(matches!(
        a.where_cond(&[true, false, true], &short),
        Err(ArrayError::ShapeMismatch { .. })
    ));
    let r = a.where_cond(&[true, false, true], &b).unwrap();
    assert_eq!(r.data(), &[1.0, 20.0, 3.0]);
}

#[test]
fn linspace_returns_stop_exactly_as_last_value() {
    let a = NdArray::<f64>::linspace(-3.66, 3.47, 50);
    assert_eq!(a.data()[0], -3.66);
    assert_eq!(a.data()[49], 3.47);
    let b = NdArray::<f64>::linspace(0.91, -3.98, 22);
    assert_eq!(b.data()[21], -3.98);
}

#[test]
fn vstack_f64_promotes_each_1d_input_on_its_own() {
    // np.vstack([[1, 2, 3], [[4, 5, 6], [7, 8, 9]]]) -> shape (3, 3)
    let v = f(vec![1.0, 2.0, 3.0], vec![3]);
    let m = f(vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0], vec![2, 3]);
    let s = NdArray::vstack(&[&v, &m]).unwrap();
    assert_eq!(s.dims(), &[3, 3]);
    assert_eq!(s.data(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    // np.vstack([[[4, 5, 6], [7, 8, 9]], [1, 2, 3]]) -> shape (3, 3)
    let s = NdArray::vstack(&[&m, &v]).unwrap();
    assert_eq!(s.dims(), &[3, 3]);
    assert_eq!(s.data(), &[4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1.0, 2.0, 3.0]);
    // np.vstack([[1, 2, 3, 4, 5, 6], [[4, 5, 6], [7, 8, 9]]]) raises ValueError
    let long = f(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![6]);
    assert!(NdArray::vstack(&[&long, &m]).is_err());
}
