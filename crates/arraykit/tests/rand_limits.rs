//! The `rand_*` constructors name their panic for a shape that is too large.

use arraykit::array::{KitRng, NdArray, RandomExt};

const HUGE: usize = usize::MAX;

#[test]
#[should_panic(expected = "rand_uniform: ")]
fn rand_uniform_with_a_huge_shape_panics_with_a_clear_message() {
    let _ = NdArray::rand_uniform(&mut KitRng::new(1), vec![HUGE]);
}

#[test]
#[should_panic(expected = "rand_normal: ")]
fn rand_normal_with_a_huge_shape_panics_with_a_clear_message() {
    let _ = NdArray::rand_normal(&mut KitRng::new(1), 0.0, 1.0, vec![HUGE]);
}

#[test]
#[should_panic(expected = "rand_int: ")]
fn rand_int_with_a_huge_shape_panics_with_a_clear_message() {
    let _ = NdArray::rand_int(&mut KitRng::new(1), 0, 5, vec![HUGE]);
}

#[test]
#[should_panic(expected = "rand_binomial: ")]
fn rand_binomial_with_a_huge_shape_panics_with_a_clear_message() {
    let _ = NdArray::rand_binomial(&mut KitRng::new(1), 5, 0.5, vec![HUGE]);
}

#[test]
#[should_panic(expected = "rand_poisson: ")]
fn rand_poisson_with_a_huge_shape_panics_with_a_clear_message() {
    let _ = NdArray::rand_poisson(&mut KitRng::new(1), 2.0, vec![HUGE]);
}
