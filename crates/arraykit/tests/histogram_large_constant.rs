//! `histogram` of constant data keeps positive-width bins at any magnitude.

use arraykit::NdArray;

fn check(value: f64) {
    let arr = NdArray::new(vec![value; 3], vec![3]).unwrap();
    let (counts, edges) = arr.histogram(3);
    assert_eq!(counts.iter().sum::<usize>(), 3, "value {value}");
    assert_eq!(edges.len(), 4, "value {value}");
    assert!(edges.iter().all(|e| e.is_finite()), "value {value}");
    assert!(
        edges.windows(2).all(|w| w[0] < w[1]),
        "edges not increasing for {value}: {edges:?}"
    );
    assert!(edges[0] <= value && value <= edges[3], "value {value}");
}

#[test]
fn constant_data_above_2_pow_53_has_increasing_edges() {
    check(1e17);
    check(-1e17);
    check(9007199254740992.0);
}

#[test]
fn constant_data_near_f64_max_has_finite_edges() {
    check(f64::MAX);
    check(f64::MIN);
}

#[test]
fn constant_data_small_values_still_widen_by_half() {
    let arr = NdArray::new(vec![5.0; 3], vec![3]).unwrap();
    let (counts, edges) = arr.histogram(2);
    assert_eq!(counts, vec![0, 3]);
    assert_eq!(edges, vec![4.5, 5.0, 5.5]);
}

#[test]
#[should_panic(expected = "histogram: bins + 1 overflows usize")]
fn histogram_panics_with_a_message_when_bins_plus_one_overflows() {
    let _ = NdArray::new(vec![1.0, 2.0], vec![2])
        .unwrap()
        .histogram(usize::MAX);
}

#[test]
fn histogram_range_wider_than_f64_max_has_finite_edges_and_correct_counts() {
    let arr = NdArray::new(vec![-1e308, 1e308], vec![2]).unwrap();
    let (counts, edges) = arr.histogram(2);
    assert_eq!(counts, vec![1, 1]);
    assert_eq!(edges, vec![-1e308, 0.0, 1e308]);
}

#[test]
fn histogram_wide_range_counts_infinities_in_end_bins() {
    let arr = NdArray::new(
        vec![-1e308, 1e308, f64::NEG_INFINITY, f64::INFINITY],
        vec![4],
    )
    .unwrap();
    let (counts, edges) = arr.histogram(2);
    assert_eq!(counts, vec![2, 2]);
    assert!(edges.iter().all(|e| e.is_finite()));
}
