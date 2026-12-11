//! `linspace` names its panic for a `num` that is too large.

use arraykit::NdArray;

#[test]
#[should_panic(expected = "linspace: ")]
fn linspace_with_a_huge_num_panics_with_a_clear_message() {
    let _ = NdArray::<f64>::linspace(0.0, 1.0, usize::MAX);
}
