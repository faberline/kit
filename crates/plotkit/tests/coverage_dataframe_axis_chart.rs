//! Coverage tests for `viz/dataframe.rs`, `viz/axis.rs` and `viz/chart.rs` (issue #382).
//!
//! Tests only: every test asserts a value, a substring or an error text.
//! Public API only.

use plotkit::viz::axis::{format_tick, nice_ticks};
use plotkit::viz::chart::Chart;
use plotkit::viz::dataframe::{ColumnData, DataFramePlotter, Plottable};
use plotkit::viz::series_data::DataSeries;
use plotkit::viz::style::ChartStyle;
use plotkit::viz::VizError;

const TITLE: &str = "Plot Title";

fn sample_data() -> ColumnData {
    ColumnData::new()
        .add_f64("x", vec![1.0, 2.0, 3.0, 4.0, 5.0])
        .add_f64("y1", vec![10.0, 20.0, 15.0, 25.0, 30.0])
        .add_f64("y2", vec![5.0, 15.0, 10.0, 20.0, 25.0])
        .add_string(
            "label",
            vec!["A".into(), "B".into(), "C".into(), "D".into(), "E".into()],
        )
}

/// Assert that the chart carries the title and that the SVG shows it.
fn assert_titled(chart: Option<Chart>) {
    let chart = chart.expect("chart must exist");
    assert_eq!(chart.title.as_deref(), Some(TITLE));
    assert!(chart.to_svg().unwrap().contains(TITLE));
}

// ---------------------------------------------------------------- dataframe.rs

#[test]
fn dataframe_line_without_title_has_no_title() {
    let data = sample_data();
    let chart = DataFramePlotter::new(&data).line("x", "y1").unwrap();
    assert!(chart.title.is_none());
}

#[test]
fn dataframe_scatter_with_title() {
    let data = sample_data();
    assert_titled(DataFramePlotter::new(&data).title(TITLE).scatter("x", "y1"));
}

#[test]
fn dataframe_bar_with_title() {
    let data = sample_data();
    assert_titled(DataFramePlotter::new(&data).title(TITLE).bar("label", "y1"));
}

#[test]
fn dataframe_histogram_with_title() {
    let data = sample_data();
    assert_titled(DataFramePlotter::new(&data).title(TITLE).histogram("y1", 3));
}

#[test]
fn dataframe_box_plot_with_title() {
    let data = sample_data();
    assert_titled(
        DataFramePlotter::new(&data)
            .title(TITLE)
            .box_plot(&["y1", "y2"]),
    );
}

#[test]
fn dataframe_heatmap_with_title() {
    let data = sample_data();
    assert_titled(
        DataFramePlotter::new(&data)
            .title(TITLE)
            .heatmap(&["y1", "y2"]),
    );
}

#[test]
fn dataframe_area_with_title() {
    let data = sample_data();
    assert_titled(DataFramePlotter::new(&data).title(TITLE).area("x", "y1"));
}

#[test]
fn dataframe_pie_with_title() {
    let data = sample_data();
    assert_titled(DataFramePlotter::new(&data).title(TITLE).pie("label", "y1"));
}

#[test]
fn dataframe_multi_line_with_title() {
    let data = sample_data();
    assert_titled(
        DataFramePlotter::new(&data)
            .title(TITLE)
            .multi_line("x", &["y1"]),
    );
}

#[test]
fn dataframe_scatter_missing_column_is_none() {
    let data = sample_data();
    let p = DataFramePlotter::new(&data);
    assert!(p.scatter("x", "nope").is_none());
    assert!(p.scatter("nope", "y1").is_none());
}

#[test]
fn dataframe_line_missing_column_is_none() {
    let data = sample_data();
    let p = DataFramePlotter::new(&data);
    assert!(p.line("x", "nope").is_none());
    assert!(p.line("nope", "y1").is_none());
}

#[test]
fn dataframe_bar_missing_column_is_none() {
    let data = sample_data();
    let p = DataFramePlotter::new(&data);
    assert!(p.bar("nope", "y1").is_none());
    assert!(p.bar("label", "nope").is_none());
}

#[test]
fn dataframe_bar_text_value_column_is_none() {
    let data = sample_data();
    assert!(DataFramePlotter::new(&data).bar("label", "label").is_none());
}

#[test]
fn dataframe_histogram_missing_column_is_none() {
    let data = sample_data();
    assert!(DataFramePlotter::new(&data).histogram("nope", 3).is_none());
}

#[test]
fn dataframe_area_missing_column_is_none() {
    let data = sample_data();
    let p = DataFramePlotter::new(&data);
    assert!(p.area("nope", "y1").is_none());
    assert!(p.area("x", "nope").is_none());
}

#[test]
fn dataframe_pie_missing_column_is_none() {
    let data = sample_data();
    let p = DataFramePlotter::new(&data);
    assert!(p.pie("nope", "y1").is_none());
    assert!(p.pie("label", "nope").is_none());
}

#[test]
fn dataframe_multi_line_all_y_missing_is_none() {
    let data = sample_data();
    assert!(DataFramePlotter::new(&data)
        .multi_line("x", &["nope"])
        .is_none());
}

#[test]
fn dataframe_box_plot_no_columns_is_none() {
    let data = sample_data();
    let p = DataFramePlotter::new(&data);
    assert!(p.box_plot(&["nope"]).is_none());
    assert!(p.box_plot(&[]).is_none());
}

#[test]
fn dataframe_box_plot_skips_missing_column() {
    let data = sample_data();
    let chart = DataFramePlotter::new(&data)
        .box_plot(&["y1", "nope", "y2"])
        .unwrap();
    assert_eq!(chart.series.len(), 1);
    match &chart.series[0] {
        DataSeries::BoxPlot { data, labels, .. } => {
            assert_eq!(labels, &vec!["y1".to_string(), "y2".to_string()]);
            assert_eq!(data.len(), 2);
        }
        _ => panic!("not a box plot"),
    }
}

#[test]
fn dataframe_heatmap_no_columns_is_none() {
    let data = sample_data();
    let p = DataFramePlotter::new(&data);
    assert!(p.heatmap(&["nope"]).is_none());
    assert!(p.heatmap(&[]).is_none());
}

#[test]
fn dataframe_heatmap_columns_are_matrix_columns() {
    let data = ColumnData::new()
        .add_f64("a", vec![1.0, 2.0, 3.0])
        .add_f64("b", vec![4.0, 5.0]);
    let plotter = DataFramePlotter::new(&data);
    assert!(plotter.heatmap(&["missing"]).is_none());
    let chart = plotter.heatmap(&["a", "b"]).unwrap();
    match &chart.series[0] {
        DataSeries::Heatmap { data, .. } => {
            assert_eq!(data.len(), 3);
            assert_eq!(data[0], vec![1.0, 4.0]);
            assert_eq!(data[1], vec![2.0, 5.0]);
            assert_eq!(data[2][0], 3.0);
            assert!(data[2][1].is_nan());
        }
        _ => panic!("not a heatmap"),
    }
}

#[test]
fn dataframe_heatmap_skips_missing_column() {
    let data = sample_data();
    let chart = DataFramePlotter::new(&data)
        .heatmap(&["y1", "nope", "y2"])
        .unwrap();
    match &chart.series[0] {
        DataSeries::Heatmap { data, .. } => {
            // Each selected column is a column of the matrix.
            assert_eq!(data.len(), 5);
            assert_eq!(data[0], vec![10.0, 5.0]);
            assert_eq!(data[1], vec![20.0, 15.0]);
            assert_eq!(data[2], vec![15.0, 10.0]);
            assert_eq!(data[3], vec![25.0, 20.0]);
            assert_eq!(data[4], vec![30.0, 25.0]);
        }
        _ => panic!("not a heatmap"),
    }
}

#[test]
fn dataframe_bar_histogram_pie_keep_size() {
    let data = sample_data();
    let p = DataFramePlotter::new(&data).size(400.0, 300.0);
    for chart in [
        p.bar("label", "y1").unwrap(),
        p.histogram("y1", 3).unwrap(),
        p.pie("label", "y1").unwrap(),
    ] {
        assert_eq!(chart.width, 400.0);
        assert_eq!(chart.height, 300.0);
    }
}

#[test]
fn column_data_n_rows_text_first_column() {
    let data = ColumnData::new().add_string("s", vec!["a".into(), "b".into(), "c".into()]);
    assert_eq!(data.n_rows(), 3);
}

#[test]
fn column_data_default_has_zero_rows() {
    assert_eq!(ColumnData::default().n_rows(), 0);
}

#[test]
fn column_data_unknown_name_is_none() {
    let data = sample_data();
    assert!(data.get_f64_column("zzz").is_none());
    assert!(data.get_string_column("zzz").is_none());
}

#[test]
fn column_data_text_as_f64_is_none_and_float_as_text_is_none() {
    let data = sample_data();
    assert!(data.get_f64_column("label").is_none());
    assert!(data.get_string_column("x").is_none());
}

#[test]
fn column_data_duplicate_name_first_wins() {
    let data = ColumnData::new()
        .add_f64("v", vec![1.0])
        .add_f64("v", vec![2.0]);
    assert_eq!(data.get_f64_column("v"), Some(vec![1.0]));
}

// ---------------------------------------------------------------- axis.rs

#[test]
fn axis_nice_ticks_step_one() {
    let info = nice_ticks(0.0, 5.0, 5);
    assert_eq!(info.step, 1.0);
    assert_eq!(info.min, 0.0);
    assert_eq!(info.max, 5.0);
}

#[test]
fn axis_nice_ticks_step_two() {
    let info = nice_ticks(0.0, 15.0, 5);
    assert_eq!(info.step, 2.0);
    assert_eq!(info.min, 0.0);
    assert_eq!(info.max, 16.0);
}

#[test]
fn axis_nice_ticks_step_five() {
    let info = nice_ticks(0.0, 30.0, 5);
    assert_eq!(info.step, 5.0);
    assert_eq!(info.min, 0.0);
    assert_eq!(info.max, 30.0);
}

#[test]
fn axis_nice_ticks_step_ten() {
    let info = nice_ticks(0.0, 45.0, 5);
    assert_eq!(info.step, 10.0);
    assert_eq!(info.min, 0.0);
    assert_eq!(info.max, 50.0);
}

#[test]
fn axis_nice_ticks_zero_count_treated_as_one() {
    let info = nice_ticks(0.0, 10.0, 0);
    assert_eq!(info.step, 10.0);
    assert_eq!(info.min, 0.0);
    assert_eq!(info.max, 10.0);
    assert_eq!(info.ticks, vec![0.0, 10.0]);
}

#[test]
fn axis_nice_ticks_infinite_max_has_no_ticks() {
    assert!(nice_ticks(0.0, f64::INFINITY, 5).ticks.is_empty());
}

#[test]
fn axis_nice_ticks_nan_min_has_no_ticks() {
    assert!(nice_ticks(f64::NAN, 1.0, 5).ticks.is_empty());
}

#[test]
fn axis_format_tick_zero_and_tiny() {
    assert_eq!(format_tick(0.0), "0");
    assert_eq!(format_tick(1e-11), "1.0e-11");
}

#[test]
fn axis_format_tick_scientific_large() {
    assert_eq!(format_tick(2_000_000.0), "2.0e6");
    assert_eq!(format_tick(-2_500_000.0), "-2.5e6");
}

#[test]
fn axis_format_tick_scientific_small() {
    assert_eq!(format_tick(0.005), "5.0e-3");
}

#[test]
fn axis_format_tick_integer() {
    assert_eq!(format_tick(42.0), "42");
    assert_eq!(format_tick(-3.0), "-3");
}

#[test]
fn axis_format_tick_fraction() {
    assert_eq!(format_tick(2.5), "2.5");
    assert_eq!(format_tick(0.1234567891), "0.123457");
}

// ---------------------------------------------------------------- chart.rs

#[test]
fn chart_default_equals_new() {
    let d = Chart::default();
    let n = Chart::new();
    assert_eq!(d.width, n.width);
    assert_eq!(d.height, n.height);
    assert_eq!(d.width, 800.0);
    assert_eq!(d.height, 600.0);
    assert!(d.series.is_empty());
    assert!(d.title.is_none());
}

#[test]
fn chart_title_and_size_set_fields() {
    let chart = Chart::new().title("x").size(200.0, 100.0);
    assert_eq!(chart.title.as_deref(), Some("x"));
    assert_eq!(chart.width, 200.0);
    assert_eq!(chart.height, 100.0);
}

#[test]
fn chart_style_without_grid_draws_fewer_lines() {
    let bars = || {
        DataSeries::bar(
            vec!["A".into(), "B".into(), "C".into()],
            vec![10.0, 20.0, 30.0],
        )
    };
    let grid_on = Chart::new().add_series(bars());
    let grid_off = Chart::new()
        .style(ChartStyle::new().with_show_grid(false))
        .add_series(bars());
    assert!(!grid_off.style.show_grid);
    let lines_on = grid_on.to_svg().unwrap().matches("<line").count();
    let lines_off = grid_off.to_svg().unwrap().matches("<line").count();
    assert_eq!(lines_on, 8);
    assert_eq!(lines_off, 1);
}

#[test]
fn chart_x_label_only_is_not_rotated() {
    let chart = Chart::new()
        .x_label("Time")
        .add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0]));
    assert_eq!(chart.x_label.as_deref(), Some("Time"));
    let svg = chart.to_svg().unwrap();
    assert!(svg.contains("Time"));
    assert!(!svg.contains("rotate(-90,"));
}

#[test]
fn chart_y_label_is_rotated() {
    let chart = Chart::new()
        .y_label("Value")
        .add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0]));
    assert_eq!(chart.y_label.as_deref(), Some("Value"));
    let svg = chart.to_svg().unwrap();
    assert!(svg.contains("Value"));
    assert!(svg.contains("rotate(-90,"));
}

#[test]
fn chart_save_svg_writes_same_svg() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("out.svg");
    let chart = Chart::new().add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0]));
    chart.save_svg(&path).unwrap();
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        chart.to_svg().unwrap()
    );
}

#[test]
fn chart_save_svg_empty_chart_error_writes_no_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("out.svg");
    let err = Chart::new().save_svg(&path).unwrap_err();
    match &err {
        VizError::EmptyData(message) => assert_eq!(message, "no data series added"),
        other => panic!("wrong error: {other}"),
    }
    assert_eq!(format!("{}", err), "empty data: no data series added");
    assert!(!path.exists());
}

#[test]
fn chart_save_svg_missing_directory_is_io_error() {
    let dir = tempfile::tempdir().unwrap();
    let chart = Chart::new().add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0]));
    let err = chart
        .save_svg(dir.path().join("no_such_dir").join("out.svg"))
        .unwrap_err();
    assert!(matches!(err, VizError::IoError(_)));
}
