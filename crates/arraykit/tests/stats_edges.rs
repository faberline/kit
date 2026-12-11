//! Edge cases of axis reductions and histogram.

use arraykit::NdArray;

macro_rules! empty_axis_tests {
    ($($name:ident: $t:ty),*) => {$(
        mod $name {
            use arraykit::NdArray;

            #[test]
            fn mean_axis_of_empty_axis_is_the_empty_mean() {
                let arr = NdArray::<$t>::new(vec![], vec![0, 2]).unwrap();
                let mean = arr.mean_axis(0).unwrap();
                assert_eq!(mean.dims(), &[2]);
                let empty = NdArray::<$t>::new(vec![], vec![0]).unwrap().mean();
                assert!(mean.data().iter().all(|&v| v == empty || (v != v && empty != empty)));
            }

            #[test]
            fn mean_axis_of_non_empty_axis_is_the_mean() {
                let arr = NdArray::<$t>::new(vec![2 as $t, 4 as $t], vec![2, 1]).unwrap();
                assert_eq!(arr.mean_axis(0).unwrap().data(), &[3 as $t]);
            }

            #[test]
            fn min_and_max_axis_of_empty_axis_return_an_error() {
                let arr = NdArray::<$t>::new(vec![], vec![2, 0]).unwrap();
                assert!(arr.min_axis(1).is_err());
                assert!(arr.max_axis(1).is_err());
                // No cell in the result: nothing to reduce, so no error.
                let none = NdArray::<$t>::new(vec![], vec![0, 0]).unwrap();
                assert_eq!(none.min_axis(0).unwrap().size(), 0);
                assert_eq!(none.max_axis(0).unwrap().size(), 0);
            }
        }
    )*};
}

empty_axis_tests!(f32_axis: f32, f64_axis: f64, i32_axis: i32, i64_axis: i64);

#[test]
fn mean_axis_of_empty_integer_axis_is_zero() {
    let arr = NdArray::<i32>::new(vec![], vec![0, 2]).unwrap();
    assert_eq!(arr.mean_axis(0).unwrap().data(), &[0, 0]);
}

#[test]
fn histogram_skips_nan() {
    let arr = NdArray::new(vec![0.0, f64::NAN, 1.0, f64::NAN], vec![4]).unwrap();
    let (counts, edges) = arr.histogram(2);
    assert_eq!(counts, vec![1, 1]);
    assert_eq!(edges, vec![0.0, 0.5, 1.0]);
}

#[test]
fn histogram_counts_infinity_in_the_outer_bins() {
    let arr = NdArray::new(vec![f64::NEG_INFINITY, 0.0, 1.0, f64::INFINITY], vec![4]).unwrap();
    let (counts, edges) = arr.histogram(2);
    assert_eq!(counts, vec![2, 2]);
    assert!(edges.iter().all(|e| e.is_finite()));
}

#[test]
fn histogram_without_finite_values_is_empty() {
    let arr = NdArray::new(vec![f64::NAN, f64::INFINITY], vec![2]).unwrap();
    assert_eq!(arr.histogram(3), (vec![], vec![]));
}

#[test]
fn histogram_of_one_finite_value_uses_the_widened_range() {
    let arr = NdArray::new(vec![2.0, 2.0, f64::NAN, f64::INFINITY], vec![4]).unwrap();
    let (counts, edges) = arr.histogram(3);
    assert_eq!(counts, vec![0, 2, 1]);
    assert_eq!(edges.len(), 4);
    assert_eq!((edges[0], edges[3]), (1.5, 2.5));
}

#[test]
fn histogram_with_zero_bins_is_empty() {
    let arr = NdArray::new(vec![1.0], vec![1]).unwrap();
    assert_eq!(arr.histogram(0), (vec![], vec![]));
}
