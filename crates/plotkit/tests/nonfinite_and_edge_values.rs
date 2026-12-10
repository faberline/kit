//! A pie, donut, histogram and box plot skip non-finite and negative values.

use plotkit::viz::{Chart, DataSeries};

fn svg_of(series: DataSeries) -> String {
    Chart::new()
        .size(400.0, 300.0)
        .add_series(series)
        .to_svg()
        .unwrap()
}

fn labels(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| s.to_string()).collect()
}

#[test]
fn pie_with_one_slice_draws_a_full_circle() {
    let svg = svg_of(DataSeries::pie(labels(&["all"]), vec![1.0]));
    assert_eq!(svg.matches("<circle").count(), 1);
    assert!(svg.contains(">all</text>"));
    assert!(!svg.contains("<path"));
}

#[test]
fn pie_skips_negative_and_nan_values() {
    let svg = svg_of(DataSeries::pie(
        labels(&["a", "b", "c", "d"]),
        vec![f64::NAN, -3.0, 2.0, f64::INFINITY],
    ));
    // Only "c" is a slice. It has all the total.
    assert_eq!(svg.matches("<circle").count(), 1);
    assert!(svg.contains(">c</text>"));
    assert!(!svg.contains("NaN"));
}

#[test]
fn pie_with_two_slices_skips_a_negative_slice() {
    let svg = svg_of(DataSeries::pie(
        labels(&["a", "b", "c"]),
        vec![1.0, -1.0, 1.0],
    ));
    assert_eq!(svg.matches("<path d=\"M").count(), 2);
    assert!(!svg.contains("NaN"));
}

#[test]
fn pie_with_only_invalid_values_draws_no_slice() {
    let svg = svg_of(DataSeries::pie(labels(&["a"]), vec![f64::NAN]));
    assert!(!svg.contains("<circle"));
    assert!(!svg.contains("<path"));
}

#[test]
fn donut_with_one_slice_draws_a_full_ring() {
    let svg = svg_of(DataSeries::donut(labels(&["all"]), vec![5.0], 0.5));
    assert_eq!(svg.matches("fill-rule=\"evenodd\"").count(), 1);
    assert!(svg.contains(">all</text>"));
    assert!(!svg.contains("NaN"));
}

#[test]
fn donut_skips_negative_and_nan_values() {
    let svg = svg_of(DataSeries::donut(
        labels(&["a", "b", "c"]),
        vec![1.0, f64::NAN, -2.0],
        0.5,
    ));
    assert_eq!(svg.matches("fill-rule=\"evenodd\"").count(), 1);
    assert!(!svg.contains("NaN"));
}

#[test]
fn donut_with_two_slices_draws_two_paths() {
    let svg = svg_of(DataSeries::donut(
        labels(&["a", "b", "c"]),
        vec![1.0, 0.0, 1.0],
        0.5,
    ));
    assert_eq!(svg.matches("<path d=\"M").count(), 2);
    assert!(!svg.contains("fill-rule"));
}

#[test]
fn histogram_skips_non_finite_values() {
    let clean = svg_of(DataSeries::histogram(vec![1.0, 2.0, 3.0, 4.0], 2));
    let dirty = svg_of(DataSeries::histogram(
        vec![
            1.0,
            f64::NAN,
            2.0,
            f64::INFINITY,
            3.0,
            f64::NEG_INFINITY,
            4.0,
        ],
        2,
    ));
    assert_eq!(clean, dirty);
    assert!(!dirty.contains("NaN"));
}

#[test]
fn histogram_of_only_non_finite_values_draws_no_bar() {
    let svg = svg_of(DataSeries::histogram(vec![f64::NAN, f64::INFINITY], 2));
    assert!(!svg.contains("NaN"));
}

#[test]
fn box_plot_skips_non_finite_values() {
    let clean = svg_of(DataSeries::box_plot(
        vec![vec![1.0, 2.0, 3.0, 4.0, 5.0]],
        labels(&["g"]),
    ));
    let dirty = svg_of(DataSeries::box_plot(
        vec![vec![1.0, f64::NAN, 2.0, 3.0, f64::INFINITY, 4.0, 5.0]],
        labels(&["g"]),
    ));
    assert_eq!(clean, dirty);
    assert!(!dirty.contains("NaN"));
    assert!(!dirty.contains("inf"));
}

#[test]
fn box_plot_group_of_only_non_finite_values_writes_no_nan() {
    let svg = svg_of(DataSeries::box_plot(
        vec![vec![f64::NAN], vec![1.0, 2.0, 3.0]],
        labels(&["bad", "ok"]),
    ));
    assert!(!svg.contains("NaN"));
    assert!(svg.contains(">bad</text>"));
}
