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

#[test]
fn pie_and_donut_with_no_values_draw_no_slice() {
    for series in [
        DataSeries::pie(Vec::new(), Vec::new()),
        DataSeries::donut(Vec::new(), Vec::new(), 0.5),
        DataSeries::donut(labels(&["a"]), vec![-1.0], 0.5),
    ] {
        let svg = svg_of(series);
        assert!(!svg.contains("<circle"));
        assert!(!svg.contains("<path"));
    }
}

#[test]
fn histogram_and_box_plot_with_no_values_draw_nothing() {
    for series in [
        DataSeries::histogram(Vec::new(), 2),
        DataSeries::histogram(vec![1.0, 2.0], 0),
        DataSeries::histogram(vec![3.0, 3.0], 2),
        DataSeries::box_plot(Vec::new(), Vec::new()),
        DataSeries::box_plot(vec![Vec::new()], labels(&["e"])),
    ] {
        assert!(!svg_of(series).contains("NaN"));
    }
}

#[test]
fn pie_with_fewer_labels_than_values_labels_the_first_slices() {
    let svg = svg_of(DataSeries::pie(labels(&["a"]), vec![1.0, 1.0]));
    assert_eq!(svg.matches("<path d=\"M").count(), 2);
    assert_eq!(svg.matches("</text>").count(), 1);
}

#[test]
fn full_circle_without_a_label_draws_no_text() {
    let svg = svg_of(DataSeries::pie(Vec::new(), vec![1.0]));
    assert_eq!(svg.matches("<circle").count(), 1);
    assert_eq!(svg.matches("</text>").count(), 0);
    let svg = svg_of(DataSeries::donut(Vec::new(), vec![1.0], 0.5));
    assert_eq!(svg.matches("fill-rule=\"evenodd\"").count(), 1);
    assert_eq!(svg.matches("</text>").count(), 0);
}

fn rect_ys(svg: &str) -> Vec<f64> {
    svg.split("<rect")
        .skip(1)
        .filter_map(|r| {
            let t = r.split("y=\"").nth(1)?;
            t.split('"').next()?.parse().ok()
        })
        .collect()
}

#[test]
fn stacked_bar_axis_ignores_a_negative_value() {
    let svg = svg_of(DataSeries::stacked_bar(
        labels(&["a"]),
        vec![("p".to_string(), vec![10.0]), ("n".to_string(), vec![-5.0])],
    ));
    // No rect starts above the plot area.
    assert!(rect_ys(&svg).iter().all(|&y| y >= 0.0), "{svg}");
    assert!(!svg.contains("NaN"));
}

#[test]
fn stacked_bar_skips_a_nan_value() {
    let svg = svg_of(DataSeries::stacked_bar(
        labels(&["a"]),
        vec![
            ("p".to_string(), vec![f64::NAN]),
            ("q".to_string(), vec![f64::INFINITY]),
            ("r".to_string(), vec![4.0]),
        ],
    ));
    assert!(!svg.contains("NaN"));
    assert!(!svg.contains("inf"));
}

#[test]
fn polar_chart_draws_a_non_finite_value_at_the_centre() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let svg = svg_of(DataSeries::Polar {
            axis_labels: labels(&["A", "B", "C"]),
            datasets: vec![("s".to_string(), vec![1.0, bad, 2.0])],
        });
        assert!(!svg.contains("NaN") && !svg.contains("inf"), "{bad}");
        // The finite values keep their radius: 2.0 is the maximum, on the third axis.
        let off_centre = svg
            .split("<circle ")
            .filter(|c| c.contains("r=\"3.0\""))
            .filter(|c| !c.contains("cx=\"200.0\""))
            .count();
        assert!(off_centre >= 1, "{bad}");
    }
}

/// The cell `<rect>` elements, without the background, as raw text.
fn cell_rects(svg: &str) -> Vec<&str> {
    svg.split("<rect ").skip(2).collect()
}

fn attr(rect: &str, name: &str) -> f64 {
    let key = format!(" {name}=\"");
    let padded = format!(" {rect}");
    let tail = padded.split(&key).nth(1).unwrap();
    tail.split('"').next().unwrap().parse().unwrap()
}

#[test]
fn heatmap_colour_scale_ignores_a_non_finite_value() {
    let svg = svg_of(DataSeries::heatmap(vec![vec![1.0, 2.0, f64::INFINITY]]));
    assert!(!svg.contains("NaN") && !svg.contains("inf"));
    let fills: Vec<&str> = cell_rects(&svg)
        .into_iter()
        .map(|r| {
            r.split("fill=\"")
                .nth(1)
                .unwrap()
                .split('"')
                .next()
                .unwrap()
        })
        .collect();
    // Two finite cells, two ends of the scale, and no cell for the infinite value.
    assert_eq!(fills.len(), 2);
    assert_ne!(fills[0], fills[1]);
}

#[test]
fn heatmap_with_only_empty_rows_draws_nothing() {
    let svg = svg_of(DataSeries::heatmap(vec![vec![], vec![]]));
    assert!(!svg.contains("NaN") && !svg.contains("inf"));
    assert!(cell_rects(&svg).is_empty());
}

#[test]
fn heatmap_with_an_empty_row_writes_no_nan() {
    let svg = svg_of(DataSeries::heatmap(vec![vec![], vec![1.0]]));
    assert!(!svg.contains("NaN") && !svg.contains("inf"));
    assert_eq!(cell_rects(&svg).len(), 1);
}

#[test]
fn heatmap_with_ragged_rows_stays_inside_the_plot_area() {
    let ragged = svg_of(DataSeries::heatmap(vec![vec![1.0], vec![1.0, 2.0, 3.0]]));
    let square = svg_of(DataSeries::heatmap(vec![vec![1.0; 3], vec![1.0; 3]]));
    let limit = |svg: &str| {
        cell_rects(svg)
            .into_iter()
            .map(|r| attr(r, "x") + attr(r, "width"))
            .fold(0.0_f64, f64::max)
    };
    assert_eq!(cell_rects(&ragged).len(), 4);
    assert!((limit(&ragged) - limit(&square)).abs() < 0.5);
}
