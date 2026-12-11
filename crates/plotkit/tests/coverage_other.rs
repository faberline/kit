//! Coverage tests for the remaining uncovered lines of `palette.rs`,
//! `series_data.rs`, `style.rs` and `render/svg.rs`, through the public API.

use plotkit::viz::annotation::{Annotation, ReferenceLineAnnotation, TextAnnotation};
use plotkit::viz::render::SvgRenderer;
use plotkit::viz::{
    categorical, interpolate_color, Chart, ChartStyle, Color, DataSeries, Palette, VizError,
};

fn empty_palette() -> Palette {
    Palette::new("e".to_string(), vec![])
}

#[test]
fn palette_is_empty_true_and_false() {
    assert!(empty_palette().is_empty());
    assert!(!categorical().is_empty());
}

#[test]
fn palette_interpolate_color_empty_palette_is_black() {
    assert_eq!(
        interpolate_color(&empty_palette(), 0.5),
        Color::new(0, 0, 0)
    );
}

#[test]
fn palette_interpolate_color_single_color_returns_it() {
    let one = Palette::new("one".to_string(), vec![Color::new(10, 20, 30)]);
    for t in [0.0, 0.5, 1.0] {
        assert_eq!(interpolate_color(&one, t), Color::new(10, 20, 30));
    }
}

#[test]
fn style_color_with_opacity_formats_rgba() {
    assert_eq!(Color::new(1, 2, 3).with_opacity(0.5), "rgba(1,2,3,0.50)");
    assert_eq!(
        Color::new(255, 0, 128).with_opacity(1.0),
        "rgba(255,0,128,1.00)"
    );
}

#[test]
fn series_data_with_label_bar_and_histogram() {
    match DataSeries::bar(vec!["a".to_string()], vec![1.0]).with_label("L") {
        DataSeries::Bar { label: Some(l), .. } => assert_eq!(l, "L"),
        other => panic!("bar label not set: {other:?}"),
    }
    match DataSeries::histogram(vec![1.0, 2.0, 3.0], 2).with_label("H") {
        DataSeries::Histogram { label: Some(l), .. } => assert_eq!(l, "H"),
        other => panic!("histogram label not set: {other:?}"),
    }
}

#[test]
fn series_data_with_label_unsupported_variant_is_unchanged() {
    // A pie has no label field: with_label takes the `_ => {}` arm.
    let with = DataSeries::pie(vec!["a".to_string()], vec![1.0]).with_label("X");
    let without = DataSeries::pie(vec!["a".to_string()], vec![1.0]);
    assert_eq!(format!("{with:?}"), format!("{without:?}"));
    assert!(!format!("{with:?}").contains('X'));
}

#[test]
fn svg_render_full_without_annotations_or_labels_returns_plain_render() {
    let style = ChartStyle::default();
    let series = [DataSeries::line(vec![0.0, 1.0], vec![0.0, 1.0])];

    let mut plain_renderer = SvgRenderer::new(400.0, 300.0);
    let plain = plain_renderer.render(&None, &series, &style).unwrap();

    let mut full_renderer = SvgRenderer::new(400.0, 300.0);
    let full = full_renderer
        .render_full(&None, &None, &None, &series, &style, &[])
        .unwrap();

    assert_eq!(full, plain);
    assert!(full.ends_with("</svg>"));
}

#[test]
fn svg_shared_axes_skips_empty_line_series() {
    let svg = Chart::new()
        .add_series(DataSeries::line(vec![], vec![]))
        .add_series(DataSeries::line(vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 4.0]))
        .to_svg()
        .unwrap();
    assert!(svg.contains("<svg"));
    assert!(!svg.contains("NaN"));
    // The second line is drawn; the empty one adds no path.
    assert_eq!(svg.matches("fill=\"none\"").count(), 1);
}

#[test]
fn svg_infer_tick_info_without_xy_series_uses_no_ticks() {
    // A bar chart has no Line, Scatter or Area series, so shared_axes is None.
    let svg = Chart::new()
        .x_label("x")
        .add_series(DataSeries::bar(
            vec!["a".to_string(), "b".to_string()],
            vec![1.0, 2.0],
        ))
        .annotate(Annotation::Text(TextAnnotation::new(1.0, 1.0, "note")))
        .to_svg()
        .unwrap();
    assert!(svg.contains("<svg"));
    assert!(svg.contains(">x<"));
    assert!(!svg.contains("NaN"));
}

#[test]
fn chart_to_svg_empty_chart_error_text() {
    match Chart::new().to_svg() {
        Err(VizError::EmptyData(m)) => assert_eq!(m, "no data series added"),
        other => panic!("unexpected: {other:?}"),
    }
}

fn ref_line_y(svg: &str) -> String {
    let at = svg.find("stroke-dasharray").expect("reference line");
    let start = svg[..at].rfind("<line").unwrap();
    let tag = &svg[start..at];
    let y = tag.find("y1=\"").unwrap() + 4;
    tag[y..y + tag[y..].find('"').unwrap()].to_string()
}

fn ref_line(value: f64) -> Annotation {
    Annotation::ReferenceLine(ReferenceLineAnnotation::horizontal(value).dash("4 2"))
}

#[test]
fn svg_bar_chart_reference_line_uses_the_bar_axis() {
    let svg = Chart::new()
        .size(800.0, 600.0)
        .add_series(DataSeries::bar(
            vec!["a".to_string(), "b".to_string()],
            vec![10.0, 100.0],
        ))
        .annotate(ref_line(50.0))
        .to_svg()
        .unwrap();
    assert_eq!(ref_line_y(&svg), "295.0");
}

#[test]
fn svg_histogram_reference_line_uses_the_count_axis() {
    // Counts 1 and 3 give the y axis 0 to 3.
    let svg = Chart::new()
        .size(800.0, 600.0)
        .add_series(DataSeries::histogram(vec![0.0, 10.0, 10.0, 10.0], 2))
        .annotate(ref_line(1.5))
        .to_svg()
        .unwrap();
    assert_eq!(ref_line_y(&svg), "295.0");
}

#[test]
fn svg_box_plot_reference_line_uses_the_box_axis() {
    let svg = Chart::new()
        .size(800.0, 600.0)
        .add_series(DataSeries::box_plot(
            vec![vec![0.0, 100.0], vec![]],
            vec!["a".to_string(), "b".to_string()],
        ))
        .annotate(ref_line(50.0))
        .to_svg()
        .unwrap();
    assert_eq!(ref_line_y(&svg), "295.0");
}

#[test]
fn svg_annotation_on_charts_without_axes_keeps_pixel_position() {
    let pie = DataSeries::pie(vec!["a".to_string()], vec![1.0]);
    let empty_box = DataSeries::box_plot(vec![vec![]], vec!["a".to_string()]);
    let empty_hist = DataSeries::histogram(vec![], 3);
    for series in [pie, empty_box, empty_hist] {
        let svg = Chart::new()
            .size(800.0, 600.0)
            .add_series(series)
            .annotate(ref_line(50.0))
            .to_svg()
            .unwrap();
        assert_eq!(ref_line_y(&svg), "50.0");
    }
}
