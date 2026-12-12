//! Coverage tests for `viz/render/svg_series.rs`, through the public `Chart` API.
//!
//! Each test builds one chart, renders it to SVG and asserts a named count or
//! substring that proves one branch of a series renderer.

use plotkit::viz::{Chart, ChartStyle, DataSeries};

const NAN: f64 = f64::NAN;
const GRID_STROKE: &str = "stroke=\"#e6e6e6\"";

fn svg_of(series: DataSeries) -> String {
    Chart::new()
        .size(400.0, 300.0)
        .add_series(series)
        .to_svg()
        .unwrap()
}

fn svg_with(series: DataSeries, style: ChartStyle) -> String {
    Chart::new()
        .size(400.0, 300.0)
        .style(style)
        .add_series(series)
        .to_svg()
        .unwrap()
}

/// Several series in one chart. A finite series sets the shared axes, so the
/// renderer of an empty or all-non-finite series is reached.
fn svg_of_all(series: Vec<DataSeries>) -> String {
    let mut chart = Chart::new().size(400.0, 300.0);
    for s in series {
        chart = chart.add_series(s);
    }
    chart.to_svg().unwrap()
}

fn no_grid() -> ChartStyle {
    ChartStyle::new().with_show_grid(false)
}

fn count(svg: &str, pattern: &str) -> usize {
    svg.matches(pattern).count()
}

/// A group label is drawn centred under its group; a legend entry is start-anchored.
fn group_label_drawn(svg: &str, label: &str) -> bool {
    svg.contains(&format!(
        "text-anchor=\"middle\" font-family=\"sans-serif\">{label}</text>"
    ))
}

fn rect_count(svg: &str) -> usize {
    count(svg, "<rect")
}

/// The `d` attribute of the first `<path d="...">` element.
fn first_path_d(svg: &str) -> &str {
    let start = svg.find("<path d=\"").expect("a path element") + "<path d=\"".len();
    let len = svg[start..].find('"').expect("closing quote");
    &svg[start..start + len]
}

#[test]
fn svg_series_render_line_empty_x_draws_no_path() {
    let svg = svg_of_all(vec![
        DataSeries::line(vec![], vec![]),
        DataSeries::scatter(vec![0.0, 1.0], vec![0.0, 1.0]),
    ]);
    assert_eq!(count(&svg, "<path d=\"M"), 0);
    // The scatter series sets the axes; its two points prove they were drawn.
    assert_eq!(count(&svg, "<circle"), 2);
}

#[test]
fn svg_series_render_line_nan_breaks_path_into_two_moves() {
    let svg = svg_of(DataSeries::line(
        vec![0.0, 1.0, 2.0, 3.0],
        vec![0.0, 1.0, NAN, 3.0],
    ));
    assert_eq!(count(&svg, "<path d=\"M"), 1);
    // The NaN point ends the first sub-path; the point after it starts a new one.
    assert_eq!(first_path_d(&svg).matches('M').count(), 2);
    assert!(!svg.contains("NaN"));
}

#[test]
fn svg_series_render_line_all_nonfinite_draws_no_path() {
    // Each pair has one NaN, so no point is finite, but x and y each have a finite value.
    let svg = svg_of(DataSeries::line(vec![NAN, 1.0], vec![1.0, NAN]));
    assert_eq!(count(&svg, "<path d=\"M"), 0);
    assert!(!svg.contains("NaN"));
}

#[test]
fn svg_series_render_bar_empty_labels_draws_no_bar() {
    let svg = svg_of(DataSeries::bar(vec![], vec![5.0]));
    assert_eq!(count(&svg, "<text"), 0);
}

#[test]
fn svg_series_render_bar_negative_value_draws_a_bar() {
    let base = rect_count(&svg_of(DataSeries::bar(vec![], vec![])));
    let svg = svg_of(DataSeries::bar(
        vec!["a".into(), "b".into()],
        vec![-10.0, 20.0],
    ));
    // Two bars: the negative one grows down from the zero line.
    assert_eq!(rect_count(&svg), base + 2);
    assert!(svg.contains(">a<") && svg.contains(">b<"));
}

#[test]
fn svg_series_render_bar_nan_value_keeps_label_without_bar() {
    let base = rect_count(&svg_of(DataSeries::bar(vec![], vec![])));
    let svg = svg_of(DataSeries::bar(
        vec!["x".into(), "y".into()],
        vec![NAN, 3.0],
    ));
    assert_eq!(rect_count(&svg), base + 1);
    assert!(svg.contains(">x<") && svg.contains(">y<"));
}

#[test]
fn svg_series_render_bar_grid_on_and_off() {
    let bar = || DataSeries::bar(vec!["a".into(), "b".into()], vec![4.0, 8.0]);
    assert!(count(&svg_of(bar()), GRID_STROKE) > 0);
    assert_eq!(count(&svg_with(bar(), no_grid()), GRID_STROKE), 0);
}

#[test]
fn svg_series_render_scatter_empty_x_draws_no_circle() {
    let svg = svg_of_all(vec![
        DataSeries::scatter(vec![], vec![]),
        DataSeries::line(vec![0.0, 1.0], vec![0.0, 1.0]),
    ]);
    assert_eq!(count(&svg, "<circle"), 0);
    // The line series sets the axes; its path proves they were drawn.
    assert_eq!(count(&svg, "<path d=\"M"), 1);
}

#[test]
fn svg_series_render_scatter_skips_non_finite_point() {
    let svg = svg_of(DataSeries::scatter(
        vec![1.0, 2.0, 3.0],
        vec![1.0, NAN, 3.0],
    ));
    assert_eq!(count(&svg, "<circle"), 2);
    assert!(!svg.contains("NaN"));
}

#[test]
fn svg_series_render_histogram_empty_data_draws_nothing() {
    let svg = svg_of(DataSeries::histogram(vec![], 3));
    assert_eq!(count(&svg, "<text"), 0);
}

#[test]
fn svg_series_render_histogram_zero_bins_draws_nothing() {
    let svg = svg_of(DataSeries::histogram(vec![1.0, 2.0], 0));
    assert_eq!(count(&svg, "<text"), 0);
}

/// Equal values are in one bin around the value, as in NumPy (#1659).
#[test]
fn svg_series_render_histogram_all_equal_draws_one_full_bar() {
    let base = rect_count(&svg_of(DataSeries::histogram(vec![], 3)));
    let svg = svg_of(DataSeries::histogram(vec![4.0, 4.0, 4.0], 3));
    assert_eq!(rect_count(&svg), base + 3);
    assert_eq!(count(&svg, r#"height="0.0""#), 2, "{svg}");
    assert!(svg.contains(">4<"), "{svg}");
}

#[test]
fn svg_series_render_histogram_normal_draws_three_bars() {
    let base = rect_count(&svg_of(DataSeries::histogram(vec![], 3)));
    // 1..=10 in 3 bins of width 3: counts 3, 3 and 4.
    let data: Vec<f64> = (1..=10).map(f64::from).collect();
    let svg = svg_of(DataSeries::histogram(data, 3));
    assert_eq!(rect_count(&svg), base + 3);
}

#[test]
fn svg_series_render_box_plot_no_groups_draws_nothing() {
    let svg = svg_of(DataSeries::box_plot(vec![], vec![]));
    assert_eq!(count(&svg, "<text"), 0);
}

#[test]
fn svg_series_render_box_plot_all_empty_draws_nothing() {
    let svg = svg_of(DataSeries::box_plot(
        vec![vec![], vec![]],
        vec!["a".into(), "b".into()],
    ));
    assert_eq!(count(&svg, "<text"), 0);
}

#[test]
fn svg_series_render_box_plot_empty_group_keeps_label_without_box() {
    let svg = svg_of(DataSeries::box_plot(
        vec![vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![]],
        vec!["full".into(), "none".into()],
    ));
    assert!(group_label_drawn(&svg, "full"));
    assert!(group_label_drawn(&svg, "none"));
    // Only the non-empty group draws a box fill (opacity 0.3).
    assert_eq!(count(&svg, "opacity=\"0.30\""), 1);
}

#[test]
fn svg_series_render_box_plot_grid_off_draws_no_grid() {
    let groups = || DataSeries::box_plot(vec![vec![1.0, 2.0, 3.0]], vec!["g".into()]);
    assert!(count(&svg_of(groups()), GRID_STROKE) > 0);
    assert_eq!(count(&svg_with(groups(), no_grid()), GRID_STROKE), 0);
}

#[test]
fn svg_series_render_box_plot_normal_group_draws_median_and_outline() {
    let svg = svg_of(DataSeries::box_plot(
        vec![vec![1.0, 2.0, 3.0, 4.0, 5.0]],
        vec!["g".into()],
    ));
    // Median line is 2 wide. The outline rect and the four whisker/cap lines are 1.5 wide.
    assert_eq!(count(&svg, "stroke-width=\"2\" />"), 1);
    assert_eq!(count(&svg, "stroke-width=\"1.5\" />"), 5);
}

#[test]
fn svg_series_render_heatmap_empty_data_draws_nothing() {
    let svg = svg_of(DataSeries::heatmap(vec![]));
    assert_eq!(count(&svg, "<text"), 0);
}

#[test]
fn svg_series_render_heatmap_all_equal_values_share_one_fill() {
    let svg = svg_of(DataSeries::heatmap(vec![vec![2.0, 2.0], vec![2.0, 2.0]]));
    // The first rect is the background; the four cells follow.
    let fills: Vec<&str> = svg
        .split("<rect ")
        .skip(2)
        .filter_map(|r| r.split("fill=\"").nth(1)?.split('"').next())
        .collect();
    assert_eq!(fills.len(), 4);
    assert!(fills.iter().all(|f| *f == fills[0]));
}

#[test]
fn svg_series_render_heatmap_axis_labels_are_drawn_when_given() {
    let svg = svg_of(DataSeries::Heatmap {
        data: vec![vec![1.0, 2.0], vec![3.0, 4.0]],
        x_labels: Some(vec!["c1".into(), "c2".into()]),
        y_labels: Some(vec!["r1".into(), "r2".into()]),
    });
    for label in ["c1", "c2", "r1", "r2"] {
        assert!(svg.contains(&format!(">{label}<")), "missing {label}");
    }
}

#[test]
fn svg_series_render_heatmap_no_labels_draws_no_label_text() {
    let svg = svg_of(DataSeries::heatmap(vec![vec![1.0, 2.0], vec![3.0, 4.0]]));
    assert_eq!(count(&svg, "<text"), 0);
}

#[test]
fn svg_series_render_area_empty_x_draws_no_area() {
    let svg = svg_of_all(vec![
        DataSeries::area(vec![], vec![]),
        DataSeries::scatter(vec![0.0, 1.0], vec![0.0, 1.0]),
    ]);
    assert_eq!(count(&svg, "opacity=\"0.3\""), 0);
    // The scatter series sets the axes; its two points prove they were drawn.
    assert_eq!(count(&svg, "<circle"), 2);
}

#[test]
fn svg_series_render_area_all_nonfinite_draws_no_area() {
    // Each pair has one NaN, so no point is finite, but x and y each have a finite value.
    let svg = svg_of(DataSeries::area(vec![NAN, 1.0], vec![1.0, NAN]));
    assert_eq!(count(&svg, "opacity=\"0.3\""), 0);
    assert!(!svg.contains("NaN"));
}

#[test]
fn svg_series_render_area_skips_nonfinite_point_and_closes() {
    let svg = svg_of(DataSeries::area(vec![0.0, 1.0, 2.0], vec![1.0, NAN, 3.0]));
    assert_eq!(count(&svg, "opacity=\"0.3\""), 1);
    let d = first_path_d(&svg);
    assert!(d.ends_with(" Z"), "area path must close: {d}");
    // Two finite points give two line segments, plus the closing segment.
    assert_eq!(d.matches('L').count(), 3);
}

#[test]
fn svg_series_render_pie_empty_values_draws_no_slice() {
    let svg = svg_of(DataSeries::pie(vec![], vec![]));
    assert_eq!(count(&svg, "<path"), 0);
}

#[test]
fn svg_series_render_pie_total_zero_draws_no_slice() {
    let svg = svg_of(DataSeries::pie(
        vec!["a".into(), "b".into()],
        vec![0.0, 0.0],
    ));
    assert_eq!(count(&svg, "<path"), 0);
    assert!(svg.contains("<svg"));
}

#[test]
fn svg_series_render_pie_large_slice_uses_large_arc_flag() {
    let svg = svg_of(DataSeries::pie(
        vec!["big".into(), "small".into()],
        vec![3.0, 1.0],
    ));
    // The 3/4 slice sweeps more than pi (large-arc flag 1); the 1/4 slice does not.
    assert!(svg.contains(" 0 1 1 "));
    assert!(svg.contains(" 0 0 1 "));
}

#[test]
fn svg_series_render_pie_fewer_labels_than_values() {
    let svg = svg_of(DataSeries::pie(
        vec!["p".into(), "q".into()],
        vec![1.0, 1.0, 1.0],
    ));
    assert!(svg.contains(">p<") && svg.contains(">q<"));
    assert_eq!(count(&svg, "<path"), 3);
}

#[test]
fn svg_series_render_stacked_bar_empty_labels_draws_nothing() {
    let svg = svg_of(DataSeries::stacked_bar(vec![], vec![]));
    assert_eq!(count(&svg, "<text"), 0);
}

#[test]
fn svg_series_render_stacked_bar_empty_datasets_draws_nothing() {
    let svg = svg_of(DataSeries::stacked_bar(vec!["a".into()], vec![]));
    assert_eq!(count(&svg, "<text"), 0);
}

#[test]
fn svg_series_render_stacked_bar_short_dataset_and_zero_value() {
    let datasets = || {
        vec![
            ("s1".to_string(), vec![5.0]),
            ("s2".to_string(), vec![0.0, 3.0]),
        ]
    };
    // Same datasets with no labels: the legend is in the baseline, no bars are drawn.
    let base = rect_count(&svg_of(DataSeries::stacked_bar(vec![], datasets())));
    let svg = svg_of(DataSeries::stacked_bar(
        vec!["a".into(), "b".into()],
        datasets(),
    ));
    // Bar a: s1 only (s2 is 0). Bar b: s2 only (s1 is missing, counts as 0).
    assert_eq!(rect_count(&svg), base + 2);
}

#[test]
fn svg_series_render_stacked_bar_grid_off_draws_no_grid() {
    let stacked = || DataSeries::stacked_bar(vec!["a".into()], vec![("s1".into(), vec![4.0])]);
    assert!(count(&svg_of(stacked()), GRID_STROKE) > 0);
    assert_eq!(count(&svg_with(stacked(), no_grid()), GRID_STROKE), 0);
}

#[test]
fn svg_series_render_violin_no_groups_draws_nothing() {
    let svg = svg_of(DataSeries::violin(vec![], vec![]));
    assert_eq!(count(&svg, "opacity=\"0.6\""), 0);
}

#[test]
fn svg_series_render_violin_all_empty_draws_nothing() {
    let svg = svg_of(DataSeries::violin(
        vec![vec![], vec![]],
        vec!["a".into(), "b".into()],
    ));
    assert_eq!(count(&svg, "opacity=\"0.6\""), 0);
    assert!(!group_label_drawn(&svg, "a") && !group_label_drawn(&svg, "b"));
}

#[test]
fn svg_series_render_violin_all_equal_values_draws_a_line_and_label() {
    // A group without spread draws one line at its value, and keeps its label.
    let svg = svg_of(DataSeries::violin(
        vec![vec![5.0, 5.0], vec![5.0, 5.0]],
        vec!["a".into(), "b".into()],
    ));
    assert_eq!(count(&svg, "opacity=\"0.6\""), 0);
    assert!(!svg.contains("NaN"));
    assert!(group_label_drawn(&svg, "a") && group_label_drawn(&svg, "b"));
    assert!(svg.contains("stroke-width=\"2\""));
}

#[test]
fn svg_series_render_violin_nonfinite_values_are_dropped() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let svg = svg_of(DataSeries::violin(
            vec![vec![1.0, bad, 3.0], vec![1.0, 2.0, 3.0]],
            vec!["a".into(), "b".into()],
        ));
        assert!(!svg.contains("NaN") && !svg.contains("inf"), "{bad}");
        assert_eq!(count(&svg, "opacity=\"0.6\""), 2, "{bad}");
        assert!(group_label_drawn(&svg, "a") && group_label_drawn(&svg, "b"));
    }
}

#[test]
fn svg_series_render_violin_empty_group_label_rules() {
    // An empty group with a label draws the label; with no label, it draws nothing.
    let with_label = svg_of(DataSeries::violin(
        vec![vec![], vec![1.0, 2.0, 3.0]],
        vec!["none".into(), "full".into()],
    ));
    assert!(group_label_drawn(&with_label, "none"));
    assert!(group_label_drawn(&with_label, "full"));

    let without_label = svg_of(DataSeries::violin(
        vec![vec![1.0, 2.0, 3.0], vec![]],
        vec!["one".into()],
    ));
    assert!(group_label_drawn(&without_label, "one"));
    // Only the first group has a label; the unlabelled empty group draws no text.
    assert_eq!(count(&without_label, "text-anchor=\"middle\""), 1);
}

#[test]
fn svg_series_render_violin_normal_group_draws_path_and_label() {
    let svg = svg_of(DataSeries::violin(
        vec![vec![1.0, 2.0, 2.5, 3.0, 4.0]],
        vec!["g".into()],
    ));
    assert_eq!(count(&svg, "opacity=\"0.6\""), 1);
    assert!(group_label_drawn(&svg, "g"));
}

#[test]
fn svg_series_render_violin_grid_off_draws_no_grid() {
    let violin = || DataSeries::violin(vec![vec![1.0, 2.0, 3.0]], vec!["g".into()]);
    assert!(count(&svg_of(violin()), GRID_STROKE) > 0);
    assert_eq!(count(&svg_with(violin(), no_grid()), GRID_STROKE), 0);
}

/// The shape of a chart does not depend on the unit of the data (#1628).
#[test]
fn svg_series_shape_follows_the_scale_of_the_data() {
    fn shapes(svg: &str) -> Vec<&str> {
        svg.lines()
            .flat_map(|l| l.split('<'))
            .filter(|e| e.starts_with("path") || e.starts_with("poly") || e.starts_with("circle"))
            .collect()
    }
    // Powers of ten that keep the axis ticks the same.
    type Make = fn(f64) -> DataSeries;
    let charts: [Make; 3] = [
        |u| {
            let data = [1.0, 2.0, 2.5, 3.0, 4.0].map(|v| v * u).to_vec();
            DataSeries::violin(vec![data], vec!["g".into()])
        },
        |u| {
            let data = [1.0, 2.0, 4.0].map(|v| v * u).to_vec();
            let axes = vec!["a".into(), "b".into(), "c".into()];
            DataSeries::polar(axes, vec![("s".into(), data)])
        },
        |u| {
            let z = vec![vec![0.0, u], vec![2.0 * u, 3.0 * u]];
            DataSeries::surface_3d(vec![0.0, 1.0], vec![0.0, 1.0], z)
        },
    ];
    for (i, make) in charts.iter().enumerate() {
        let plain = svg_of(make(1.0));
        assert!(!shapes(&plain).is_empty(), "chart {i}");
        for unit in [1e-20, 1e-12, 1e17] {
            let scaled = svg_of(make(unit));
            assert_eq!(shapes(&plain), shapes(&scaled), "chart {i}, unit {unit:e}");
        }
    }
}
