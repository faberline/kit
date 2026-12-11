//! Coverage tests for `viz/render/svg_legend.rs` and `viz/render/svg_annotation.rs`.
//! Each test renders a small chart through the public API and asserts a named part of the SVG.

use plotkit::viz::annotation::{
    Annotation, ArrowAnnotation, CircleAnnotation, RectAnnotation, ReferenceLineAnnotation,
    TextAnchor, TextAnnotation,
};
use plotkit::viz::render::SvgRenderer;
use plotkit::viz::{Chart, ChartStyle, Color, DataSeries, VizError};

fn svg(series: Vec<DataSeries>) -> String {
    let style = ChartStyle::default();
    let mut r = SvgRenderer::new(400.0, 300.0);
    r.render(&None, &series, &style).unwrap()
}

fn svg_full(series: Vec<DataSeries>, anns: Vec<Annotation>) -> String {
    let style = ChartStyle::default();
    let mut r = SvgRenderer::new(400.0, 300.0);
    r.render_full(&None, &None, &None, &series, &style, &anns)
        .unwrap()
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

/// Number of legend boxes: the background rect has opacity 0.9 and a stroke.
fn legend_box_count(svg: &str) -> usize {
    svg.matches(r##"opacity="0.9" stroke="#"##).count()
}

fn legend_text(label: &str) -> String {
    format!(
        r#"text-anchor="start" font-family="sans-serif">{}</text>"#,
        label
    )
}

// ---- legend, through render ------------------------------------------------

#[test]
fn svg_legend_render_legend_bar_histogram_area_labels() {
    let series = vec![
        DataSeries::bar(strings(&["a", "b"]), vec![1.0, 2.0]).with_label("Bars"),
        DataSeries::histogram(vec![1.0, 2.0, 3.0], 2).with_label("Hist"),
        DataSeries::area(vec![0.0, 1.0], vec![0.0, 1.0]).with_label("Fill"),
    ];
    let svg = svg(series);
    assert!(svg.contains(&legend_text("Bars")));
    assert!(svg.contains(&legend_text("Hist")));
    assert!(svg.contains(&legend_text("Fill")));
    assert_eq!(legend_box_count(&svg), 1);
}

#[test]
fn svg_legend_render_legend_donut_entries() {
    let svg = svg(vec![DataSeries::donut(
        strings(&["D1", "D2"]),
        vec![1.0, 2.0],
        0.5,
    )]);
    assert!(svg.contains(&legend_text("D1")));
    assert!(svg.contains(&legend_text("D2")));
    assert_eq!(legend_box_count(&svg), 1);
}

#[test]
fn svg_legend_render_legend_polar_entries() {
    let svg = svg(vec![DataSeries::polar(
        strings(&["a", "b", "c"]),
        vec![
            ("P1".to_string(), vec![1.0, 2.0, 3.0]),
            ("P2".to_string(), vec![2.0, 3.0, 1.0]),
        ],
    )]);
    assert!(svg.contains(&legend_text("P1")));
    assert!(svg.contains(&legend_text("P2")));
    assert_eq!(legend_box_count(&svg), 1);
}

#[test]
fn svg_legend_render_legend_unlabeled_series_no_legend() {
    let svg = svg(vec![
        DataSeries::line(vec![0.0, 1.0], vec![0.0, 1.0]),
        DataSeries::line(vec![0.0, 1.0], vec![1.0, 0.0]),
    ]);
    assert_eq!(legend_box_count(&svg), 0);
}

// ---- annotations, through render_full --------------------------------------

#[test]
fn svg_annotation_text_data_coords_without_ticks_uses_raw_value() {
    // A pie gives no tick info, so the data value is used as the pixel value.
    let svg = svg_full(
        vec![DataSeries::pie(strings(&["a"]), vec![1.0])],
        vec![Annotation::Text(TextAnnotation::new(5.0, 6.0, "t1"))],
    );
    assert!(svg.contains(r#"<text x="5.0" y="6.0""#));
    assert!(svg.contains(">t1</text>"));
}

#[test]
fn svg_annotation_text_pixel_coords_are_not_mapped() {
    let svg = svg_full(
        vec![],
        vec![Annotation::Text(
            TextAnnotation::new(100.0, 50.0, "p").pixel_coords(),
        )],
    );
    assert!(svg.contains(r#"<text x="100.0" y="50.0""#));
}

#[test]
fn svg_annotation_text_rotation_sets_transform() {
    let svg = svg_full(
        vec![],
        vec![Annotation::Text(
            TextAnnotation::new(10.0, 20.0, "r").rotation(30.0),
        )],
    );
    assert!(svg.contains(r#"transform="rotate(30.0,"#));
}

#[test]
fn svg_annotation_text_is_escaped_and_anchored() {
    let svg = svg_full(
        vec![],
        vec![Annotation::Text(
            TextAnnotation::new(10.0, 20.0, "<b>").anchor(TextAnchor::End),
        )],
    );
    assert!(svg.contains("&lt;b&gt;"));
    assert!(!svg.contains("<b>"));
    assert!(svg.contains(r#"text-anchor="end""#));
}

#[test]
fn svg_annotation_arrow_without_label_draws_no_text() {
    // A pie with no labels gives series elements but no text.
    let svg = svg_full(
        vec![DataSeries::pie(vec![], vec![1.0])],
        vec![Annotation::Arrow(ArrowAnnotation::new(
            10.0, 20.0, 50.0, 60.0,
        ))],
    );
    assert!(svg.contains(r#"<line x1="10.0" y1="20.0" x2="50.0" y2="60.0""#));
    assert!(svg.contains("<polygon"));
    assert!(!svg.contains("<text"));
}

#[test]
fn svg_annotation_arrow_with_label_draws_label() {
    let svg = svg_full(
        vec![],
        vec![Annotation::Arrow(
            ArrowAnnotation::new(10.0, 20.0, 50.0, 60.0).label("go"),
        )],
    );
    assert!(svg.contains(">go</text>"));
}

#[test]
fn svg_annotation_arrow_zero_length_has_no_nan() {
    let svg = svg_full(
        vec![],
        vec![Annotation::Arrow(ArrowAnnotation::new(
            10.0, 20.0, 10.0, 20.0,
        ))],
    );
    assert!(svg.contains("<polygon"));
    assert!(!svg.contains("NaN"));
}

#[test]
fn svg_annotation_reference_line_horizontal_without_ticks() {
    let svg = svg_full(
        vec![DataSeries::pie(vec![], vec![1.0])],
        vec![Annotation::ReferenceLine(
            ReferenceLineAnnotation::horizontal(40.0).label("h"),
        )],
    );
    assert!(svg.contains(r#"y1="40.0""#));
    assert!(svg.contains(">h</text>"));
    // The default line is dashed.
    assert!(svg.contains("stroke-dasharray"));
}

#[test]
fn svg_annotation_reference_line_solid_has_no_dash() {
    let svg = svg_full(
        vec![],
        vec![Annotation::ReferenceLine(
            ReferenceLineAnnotation::horizontal(40.0).solid(),
        )],
    );
    assert!(svg.contains(r#"y1="40.0""#));
    assert!(!svg.contains("stroke-dasharray"));
}

#[test]
fn svg_annotation_reference_line_vertical_without_ticks_is_labelled() {
    let svg = svg_full(
        vec![DataSeries::pie(vec![], vec![1.0])],
        vec![Annotation::ReferenceLine(
            ReferenceLineAnnotation::vertical(70.0).label("v"),
        )],
    );
    assert!(svg.contains(r#"x1="70.0""#));
    assert!(svg.contains(r#"text-anchor="middle" font-family="sans-serif">v</text>"#));
}

#[test]
fn svg_annotation_reference_line_vertical_without_label_draws_no_text() {
    let svg = svg_full(
        vec![],
        vec![Annotation::ReferenceLine(
            ReferenceLineAnnotation::vertical(70.0),
        )],
    );
    assert!(svg.contains(r#"x1="70.0""#));
    assert!(!svg.contains("<text"));
}

#[test]
fn svg_annotation_reference_lines_with_ticks_map_to_plot_area() {
    let line = || vec![DataSeries::line(vec![0.0, 10.0], vec![0.0, 100.0])];
    let base = svg(line()).matches("<line ").count();
    let with = svg_full(
        line(),
        vec![
            Annotation::ReferenceLine(ReferenceLineAnnotation::horizontal(50.0)),
            Annotation::ReferenceLine(ReferenceLineAnnotation::vertical(5.0)),
        ],
    );
    // Each reference line adds one <line>.
    assert_eq!(with.matches("<line ").count(), base + 2);
    assert!(!with.contains("NaN"));
}

#[test]
fn svg_annotation_rect_with_stroke_has_stroke_attributes() {
    let svg = svg_full(
        vec![],
        vec![Annotation::Rect(
            RectAnnotation::new(10.0, 20.0, 30.0, 40.0).stroke(Color::new(1, 2, 3)),
        )],
    );
    assert!(svg.contains(r##"stroke="#010203" stroke-width="1""##));
}

#[test]
fn svg_annotation_rect_without_stroke_has_no_stroke() {
    let svg = svg_full(
        vec![],
        vec![Annotation::Rect(RectAnnotation::new(
            10.0, 20.0, 30.0, 40.0,
        ))],
    );
    assert!(!svg.contains(r#"stroke-width="1""#));
}

#[test]
fn svg_annotation_rect_negative_size_is_positive() {
    let svg = svg_full(
        vec![],
        vec![Annotation::Rect(RectAnnotation::new(5.0, 5.0, -2.0, -2.0))],
    );
    assert!(!svg.contains("NaN"));
    assert!(!svg.contains(r#"width="-"#));
    assert!(!svg.contains(r#"height="-"#));
}

#[test]
fn svg_annotation_circle_without_stroke_has_no_stroke() {
    let svg = svg_full(
        vec![],
        vec![Annotation::Circle(CircleAnnotation::new(10.0, 20.0, 3.0))],
    );
    assert!(svg.contains("<circle "));
    assert!(!svg.contains(r#"stroke-width="1""#));
}

#[test]
fn svg_annotation_circle_with_stroke_has_stroke() {
    let svg = svg_full(
        vec![],
        vec![Annotation::Circle(
            CircleAnnotation::new(10.0, 20.0, 3.0).stroke(Color::new(1, 2, 3)),
        )],
    );
    assert!(svg.contains(r##"stroke="#010203" stroke-width="1""##));
}

#[test]
fn svg_annotation_render_full_axis_labels_without_annotations() {
    let style = ChartStyle::default();
    let mut r = SvgRenderer::new(400.0, 300.0);
    let svg = r
        .render_full(
            &None,
            &Some("X axis".to_string()),
            &Some("Y axis".to_string()),
            &[],
            &style,
            &[],
        )
        .unwrap();
    assert!(svg.contains(">X axis</text>"));
    assert!(svg.contains(">Y axis</text>"));
    assert!(svg.contains("rotate(-90,"));
}

#[test]
fn svg_legend_chart_without_series_is_empty_data_error() {
    let err = Chart::new().to_svg();
    assert!(matches!(err, Err(VizError::EmptyData(ref m)) if m == "no data series added"));
}
