//! Chart builder with fluent API.

use super::annotation::Annotation;
use super::error::{Result, VizError};
use super::render::SvgRenderer;
use super::series_data::DataSeries;
use super::style::ChartStyle;
use super::theme::ThemeName;
use std::path::Path;

/// The largest bin count that a histogram series can have.
pub(crate) const MAX_HISTOGRAM_BINS: usize = 10_000;

/// A chart that can render multiple data series.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Chart {
    /// Title drawn at the top of the chart.
    pub title: Option<String>,
    /// Label of the x axis.
    pub x_label: Option<String>,
    /// Label of the y axis.
    pub y_label: Option<String>,
    /// Width of the SVG in pixels. The default is 800.
    pub width: f64,
    /// Height of the SVG in pixels. The default is 600.
    pub height: f64,
    /// Data series in drawing order.
    pub series: Vec<DataSeries>,
    /// Colors, font sizes and grid setting.
    pub style: ChartStyle,
    /// Annotations drawn over the series.
    pub annotations: Vec<Annotation>,
}

impl Default for Chart {
    fn default() -> Self {
        Self::new()
    }
}

impl Chart {
    /// Create an empty chart of 800 by 600 pixels with the default style.
    ///
    /// # Examples
    ///
    /// ```
    /// use plotkit::viz::{Chart, DataSeries};
    ///
    /// let chart = Chart::new().add_series(DataSeries::line(vec![0.0, 1.0], vec![0.0, 1.0]));
    /// let svg = chart.to_svg().unwrap();
    /// assert!(svg.contains("<svg"));
    ///
    /// // A chart with no series cannot render.
    /// assert!(Chart::new().to_svg().is_err());
    /// ```
    pub fn new() -> Self {
        Self {
            title: None,
            x_label: None,
            y_label: None,
            width: 800.0,
            height: 600.0,
            series: Vec::new(),
            style: ChartStyle::default(),
            annotations: Vec::new(),
        }
    }

    /// Set the chart title.
    pub fn title(mut self, title: &str) -> Self {
        self.title = Some(title.to_string());
        self
    }

    /// Set the width and height in pixels.
    pub fn size(mut self, width: f64, height: f64) -> Self {
        self.width = width;
        self.height = height;
        self
    }

    /// Replace the chart style.
    pub fn style(mut self, style: ChartStyle) -> Self {
        self.style = style;
        self
    }

    /// Apply a named theme to this chart.
    ///
    /// # Examples
    ///
    /// ```
    /// use plotkit::viz::{Chart, DataSeries, ThemeName};
    ///
    /// let svg = Chart::new()
    ///     .theme(ThemeName::Dark)
    ///     .add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0]))
    ///     .to_svg()
    ///     .unwrap();
    /// assert!(svg.contains("#1e1e2e"));
    /// ```
    pub fn theme(mut self, name: ThemeName) -> Self {
        let theme = super::theme::Theme::from_name(name);
        self.style = theme.to_chart_style();
        self
    }

    /// Set the x-axis label.
    pub fn x_label(mut self, label: &str) -> Self {
        self.x_label = Some(label.to_string());
        self
    }

    /// Set the y-axis label.
    pub fn y_label(mut self, label: &str) -> Self {
        self.y_label = Some(label.to_string());
        self
    }

    /// Add a data series. The renderer draws series in the order of addition.
    ///
    /// Line, scatter and area series share one pair of axes. Bar series share one
    /// y axis, and their bars at one position are side by side: give each bar
    /// series the same labels, because a position has the label of the first
    /// series. Histograms share one pair of axes.
    ///
    /// These three groups do not share axes with each other, and a series of each
    /// other kind (such as a box plot) draws its own axes, all in the same place.
    /// So do not put a bar series and a line series, or two box plot series, in one
    /// chart: their scales differ. Use a [`SubplotGrid`](super::SubplotGrid) for that.
    pub fn add_series(mut self, series: DataSeries) -> Self {
        self.series.push(series);
        self
    }

    /// Add an annotation overlay.
    ///
    /// A position is in data units. On a category axis (the x axis of a bar,
    /// stacked bar, box plot or violin chart, and both axes of a heatmap) the
    /// value 0 is the centre of the first position, 1 of the second one, and so
    /// on. Row 0 of a heatmap is at the top. A chart without axes, such as a
    /// pie, takes the position in pixels. The axes are those of the line,
    /// scatter and area series, or else of the first series that draws axes.
    ///
    /// # Examples
    ///
    /// ```
    /// use plotkit::viz::annotation::{Annotation, ReferenceLineAnnotation};
    /// use plotkit::viz::{Chart, DataSeries};
    ///
    /// let svg = Chart::new()
    ///     .add_series(DataSeries::line(vec![1.0, 2.0, 3.0], vec![1.0, 2.0, 3.0]))
    ///     .annotate(Annotation::ReferenceLine(
    ///         ReferenceLineAnnotation::horizontal(2.0).label("limit"),
    ///     ))
    ///     .to_svg()
    ///     .unwrap();
    /// assert!(svg.contains("limit"));
    /// assert!(svg.contains("stroke-dasharray"));
    /// ```
    pub fn annotate(mut self, annotation: Annotation) -> Self {
        self.annotations.push(annotation);
        self
    }

    /// Render to SVG string.
    ///
    /// # Examples
    ///
    /// ```
    /// use plotkit::viz::{Chart, DataSeries};
    ///
    /// let svg = Chart::new()
    ///     .title("Demo")
    ///     .size(400.0, 300.0)
    ///     .add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0]))
    ///     .to_svg()
    ///     .unwrap();
    /// assert!(svg.starts_with("<svg"));
    /// assert!(svg.contains("Demo"));
    /// assert!(svg.trim_end().ends_with("</svg>"));
    /// ```
    pub fn to_svg(&self) -> Result<String> {
        if self.series.is_empty() {
            return Err(VizError::EmptyData("no data series added".into()));
        }
        self.render_svg()
    }

    /// Render the chart at its size: title, series, style, axis labels and
    /// annotations. `SubplotGrid` uses it for each cell (#579).
    pub(crate) fn render_svg(&self) -> Result<String> {
        let mut renderer = SvgRenderer::new(self.width, self.height);
        if self.annotations.is_empty() && self.x_label.is_none() && self.y_label.is_none() {
            renderer.render(&self.title, &self.series, &self.style)
        } else {
            renderer.render_full(
                &self.title,
                &self.x_label,
                &self.y_label,
                &self.series,
                &self.style,
                &self.annotations,
            )
        }
    }

    /// Save to SVG file.
    pub fn save_svg<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let svg = self.to_svg()?;
        std::fs::write(path, svg).map_err(|e| VizError::IoError(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chart_smaller_than_the_margins_draws_no_negative_size() {
        let svg = Chart::new()
            .size(60.0, 80.0)
            .add_series(DataSeries::bar(vec!["a".into()], vec![1.0]))
            .to_svg()
            .unwrap();
        assert!(!svg.contains("width=\"-"), "{svg}");
        assert!(!svg.contains("height=\"-"), "{svg}");
    }

    #[test]
    fn a_histogram_with_too_many_bins_is_refused() {
        for bins in [usize::MAX, 1 << 40, MAX_HISTOGRAM_BINS + 1] {
            let result = Chart::new()
                .add_series(DataSeries::histogram(vec![1.0, 2.0, 3.0], bins))
                .to_svg();
            assert!(
                matches!(result, Err(VizError::InvalidParameter(_))),
                "{bins}"
            );
        }
        let ok = Chart::new()
            .add_series(DataSeries::histogram(
                vec![1.0, 2.0, 3.0],
                MAX_HISTOGRAM_BINS,
            ))
            .to_svg();
        assert!(ok.is_ok());
    }

    #[test]
    fn a_size_that_is_not_finite_or_not_positive_is_refused() {
        for (w, h) in [
            (f64::NAN, 300.0),
            (400.0, f64::INFINITY),
            (0.0, 300.0),
            (400.0, -5.0),
        ] {
            let result = Chart::new()
                .size(w, h)
                .add_series(DataSeries::line(vec![1.0, 2.0], vec![1.0, 2.0]))
                .to_svg();
            assert!(
                matches!(result, Err(VizError::InvalidParameter(_))),
                "{w} {h}"
            );
        }
    }

    /// The (y, height) of each series bar. The bars of a series have its color.
    fn bars(svg: &str, color: &str) -> Vec<(f64, f64, f64)> {
        let number = |line: &str, name: &str| -> f64 {
            let rest = line.split(&format!(" {name}=\"")).nth(1).unwrap();
            rest.split('"').next().unwrap().parse().unwrap()
        };
        svg.lines()
            .filter(|l| l.contains("<rect") && l.contains(color) && l.contains("opacity=\"0.5"))
            .map(|l| (number(l, "x"), number(l, "width"), number(l, "height")))
            .collect()
    }

    /// Two bar series have one y axis, and no bar covers another one (#1659).
    #[test]
    fn bar_series_share_one_axis() {
        use crate::viz::style::BarStyle;
        let names = || vec!["p".to_string(), "q".to_string()];
        let series = |values, color| {
            let mut s = DataSeries::bar(names(), values);
            if let DataSeries::Bar { style, .. } = &mut s {
                *style = BarStyle::default().with_color(color).with_opacity(0.5);
            }
            s
        };
        let (red, blue) = (
            super::super::style::Color::new(255, 0, 0),
            super::super::style::Color::new(0, 0, 255),
        );
        let svg = Chart::new()
            .add_series(series(vec![10.0, 5.0], red))
            .add_series(series(vec![100.0, 50.0], blue))
            .to_svg()
            .unwrap();
        let (a, b) = (bars(&svg, "#ff0000"), bars(&svg, "#0000ff"));
        assert_eq!((a.len(), b.len()), (2, 2), "{svg}");
        for (a, b) in a.iter().zip(&b) {
            assert!((b.2 / a.2 - 10.0).abs() < 0.05, "{a:?} {b:?}");
            assert!((a.0 + a.1 - b.0).abs() < 0.2, "{a:?} {b:?}");
        }
        for text in [">p<", ">q<", ">100<"] {
            assert_eq!(svg.matches(text).count(), 1, "{text}");
        }
    }

    /// Two histograms have one pair of axes (#1659).
    #[test]
    fn histograms_share_one_pair_of_axes() {
        let svg = Chart::new()
            .add_series(DataSeries::histogram(vec![0.0, 1.0, 2.0, 2.0], 2))
            .add_series(DataSeries::histogram(vec![50.0, 90.0, 100.0], 2))
            .to_svg()
            .unwrap();
        assert_eq!(svg.matches(">100<").count(), 1, "{svg}");
        assert_eq!(svg.matches(">20<").count(), 1, "{svg}");
        // Six ticks on the x axis and seven on the y axis: one pair of axes.
        assert_eq!(svg.matches("<text").count(), 13, "{svg}");
    }

    #[test]
    fn a_histogram_without_data_does_not_change_the_other_one() {
        let one = DataSeries::histogram(vec![0.0, 1.0, 2.0, 2.0], 2);
        let alone = Chart::new().add_series(one.clone()).to_svg().unwrap();
        let both = Chart::new()
            .add_series(one)
            .add_series(DataSeries::histogram(vec![], 2))
            .to_svg()
            .unwrap();
        assert_eq!(alone, both);
    }

    #[test]
    fn a_bar_and_a_line_series_draw_two_sets_of_axes() {
        let svg = Chart::new()
            .add_series(DataSeries::bar(vec!["a".into()], vec![100.0]))
            .add_series(DataSeries::line(vec![1.0, 2.0], vec![0.0, 1000.0]))
            .to_svg()
            .unwrap();
        assert!(svg.contains(">100<") && svg.contains(">1000<"), "{svg}");
    }

    #[test]
    fn test_line_chart() {
        let chart = Chart::new()
            .title("Test Line")
            .size(400.0, 300.0)
            .add_series(DataSeries::line(
                vec![1.0, 2.0, 3.0, 4.0],
                vec![10.0, 20.0, 15.0, 25.0],
            ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("<svg"));
        assert!(svg.contains("Test Line"));
        assert!(svg.contains("<path"));
    }

    #[test]
    fn test_bar_chart() {
        let chart = Chart::new().add_series(DataSeries::bar(
            vec!["A".into(), "B".into(), "C".into()],
            vec![10.0, 20.0, 30.0],
        ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("<rect"));
    }

    #[test]
    fn test_scatter_chart() {
        let chart = Chart::new().add_series(DataSeries::scatter(
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
        ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("<circle"));
    }

    #[test]
    fn test_histogram() {
        let chart = Chart::new().add_series(DataSeries::histogram(
            vec![1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0],
            5,
        ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("<rect"));
    }

    #[test]
    fn test_box_plot() {
        let chart = Chart::new().add_series(DataSeries::box_plot(
            vec![vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![2.0, 3.0, 4.0, 5.0, 6.0]],
            vec!["A".into(), "B".into()],
        ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("<line"));
    }

    #[test]
    fn test_heatmap() {
        let chart = Chart::new().add_series(DataSeries::heatmap(vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
        ]));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("<rect"));
    }

    #[test]
    fn test_pie_chart() {
        let chart = Chart::new()
            .title("Market Share")
            .add_series(DataSeries::pie(
                vec!["A".into(), "B".into(), "C".into()],
                vec![40.0, 35.0, 25.0],
            ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("<path"));
        assert!(svg.contains("Market Share"));
    }

    #[test]
    fn test_area_chart() {
        let chart = Chart::new().add_series(DataSeries::area(
            vec![1.0, 2.0, 3.0, 4.0],
            vec![10.0, 20.0, 15.0, 25.0],
        ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("<path"));
        assert!(svg.contains("opacity=\"0.3\"")); // filled area
    }

    #[test]
    fn test_theme_dark() {
        let chart = Chart::new()
            .theme(ThemeName::Dark)
            .add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0]));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("<svg"));
        // Dark theme has a dark background (#1e1e2e)
        assert!(svg.contains("#1e1e2e"));
    }

    #[test]
    fn test_theme_publication() {
        let chart = Chart::new()
            .theme(ThemeName::Publication)
            .add_series(DataSeries::bar(
                vec!["A".into(), "B".into()],
                vec![10.0, 20.0],
            ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("<svg"));
        // The Publication theme promises a serif font and black axes.
        assert!(svg.contains(r#"font-family="Times New Roman, serif""#));
        assert!(!svg.contains(r#"font-family="sans-serif""#));
        assert!(svg.contains(r##"stroke="#000000""##));
    }

    #[test]
    fn test_custom_theme_reaches_the_svg() {
        let theme = super::super::theme::Theme::new()
            .with_font_family("Fira Sans, serif")
            .with_axis_color("#abcdef")
            .with_colors(vec!["#112233".into(), "#445566".into()]);
        let svg = Chart::new()
            .style(theme.to_chart_style())
            .title("T")
            .x_label("x")
            .y_label("y")
            .add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0]))
            .annotate(super::super::annotation::Annotation::Text(
                super::super::annotation::TextAnnotation::new(1.0, 3.0, "note"),
            ))
            .to_svg()
            .unwrap();
        assert!(!svg.contains("sans-serif\""));
        assert_eq!(
            svg.matches(r#"font-family="Fira Sans, serif""#).count(),
            svg.matches("<text").count()
        );
        // Two axis lines use the axis color.
        assert_eq!(svg.matches(r##"stroke="#abcdef""##).count(), 2);

        let pie = Chart::new()
            .style(theme.to_chart_style())
            .add_series(DataSeries::pie(
                vec!["a".into(), "b".into(), "c".into()],
                vec![1.0, 2.0, 3.0],
            ))
            .to_svg()
            .unwrap();
        assert_eq!(pie.matches(r##"fill="#112233""##).count(), 2);
        assert_eq!(pie.matches(r##"fill="#445566""##).count(), 1);

        let bar = Chart::new()
            .style(theme.to_chart_style())
            .add_series(DataSeries::bar(vec!["a".into()], vec![1.0]))
            .to_svg()
            .unwrap();
        assert!(bar.contains(r##"stroke="#abcdef""##));
    }

    #[test]
    fn test_font_family_is_escaped() {
        let style = ChartStyle::new().with_font_family(r#"A" onload="x"#);
        let svg = Chart::new()
            .style(style)
            .title("T")
            .add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0]))
            .to_svg()
            .unwrap();
        assert!(svg.contains(r#"font-family="A&quot; onload=&quot;x""#));
        assert!(!svg.contains(r#"onload="x""#));
    }

    #[test]
    fn test_style_palette_and_axis_color() {
        use super::super::style::{default_palette, Color};
        let style = ChartStyle::new()
            .with_axis_color(Color::new(1, 2, 3))
            .with_palette(vec![Color::new(9, 9, 9)]);
        assert_eq!(style.series_palette(), vec![Color::new(9, 9, 9)]);
        let svg = Chart::new()
            .style(style)
            .add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0]))
            .to_svg()
            .unwrap();
        assert!(svg.contains(r##"stroke="#010203""##));

        // An empty palette falls back to the default palette.
        let empty = ChartStyle::new().with_palette(Vec::new());
        assert_eq!(empty.series_palette(), default_palette());
        let pie = Chart::new()
            .style(empty)
            .add_series(DataSeries::pie(vec!["a".into()], vec![1.0]))
            .to_svg()
            .unwrap();
        assert!(pie.contains(&default_palette()[0].to_hex()));
    }

    #[test]
    fn test_empty_chart() {
        let chart = Chart::new();
        assert!(chart.to_svg().is_err());
    }

    #[test]
    fn test_stacked_bar_chart() {
        let chart = Chart::new()
            .title("Sales by Quarter")
            .add_series(DataSeries::stacked_bar(
                vec!["Q1".into(), "Q2".into(), "Q3".into()],
                vec![
                    ("Product A".into(), vec![20.0, 30.0, 25.0]),
                    ("Product B".into(), vec![15.0, 20.0, 30.0]),
                ],
            ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("<rect"));
        assert!(svg.contains("Q1"));
        assert!(svg.contains("Sales by Quarter"));
    }

    #[test]
    fn test_stacked_bar_single_dataset() {
        let chart = Chart::new().add_series(DataSeries::stacked_bar(
            vec!["A".into(), "B".into()],
            vec![("Only".into(), vec![10.0, 20.0])],
        ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("<rect"));
    }

    #[test]
    fn test_violin_chart() {
        let chart = Chart::new()
            .title("Distribution")
            .add_series(DataSeries::violin(
                vec![
                    vec![1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0],
                    vec![2.0, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0],
                ],
                vec!["Group A".into(), "Group B".into()],
            ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("<path"));
        assert!(svg.contains("Group A"));
        assert!(svg.contains("Distribution"));
    }

    #[test]
    fn test_violin_single_group() {
        let chart = Chart::new().add_series(DataSeries::violin(
            vec![vec![1.0, 2.0, 3.0, 4.0, 5.0]],
            vec!["Solo".into()],
        ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("Solo"));
    }

    #[test]
    fn test_svg_valid_xml() {
        let chart = Chart::new()
            .title("X < Y & Z")
            .add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0]));
        let svg = chart.to_svg().unwrap();
        // Special chars should be escaped
        assert!(svg.contains("&lt;"));
        assert!(svg.contains("&amp;"));
        assert!(svg.ends_with("</svg>"));
    }

    #[test]
    fn test_polar_chart() {
        let chart = Chart::new().title("Radar").add_series(DataSeries::polar(
            vec![
                "Speed".into(),
                "Power".into(),
                "Range".into(),
                "Stealth".into(),
            ],
            vec![("Fighter".into(), vec![90.0, 70.0, 60.0, 50.0])],
        ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("<path"));
        assert!(svg.contains("Speed"));
        assert!(svg.contains("Radar"));
    }

    #[test]
    fn test_donut_chart() {
        let chart = Chart::new().title("Donut").add_series(DataSeries::donut(
            vec!["A".into(), "B".into(), "C".into()],
            vec![40.0, 35.0, 25.0],
            0.5,
        ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("<path"));
        assert!(svg.contains("Donut"));
    }

    #[test]
    fn test_surface_3d_chart() {
        let chart = Chart::new()
            .title("Surface")
            .add_series(DataSeries::surface_3d(
                vec![0.0, 1.0, 2.0],
                vec![0.0, 1.0, 2.0],
                vec![
                    vec![1.0, 2.0, 3.0],
                    vec![4.0, 5.0, 6.0],
                    vec![7.0, 8.0, 9.0],
                ],
            ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("<path"));
        assert!(svg.contains("Surface"));
    }

    #[test]
    fn test_chart_with_axis_labels() {
        let chart = Chart::new()
            .title("With Labels")
            .x_label("Time (s)")
            .y_label("Value")
            .add_series(DataSeries::line(
                vec![1.0, 2.0, 3.0],
                vec![10.0, 20.0, 30.0],
            ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("Time (s)"));
        assert!(svg.contains("Value"));
        assert!(svg.contains("rotate(-90"));
        assert!(svg.ends_with("</svg>"));
    }

    #[test]
    fn test_chart_with_annotations() {
        use crate::viz::annotation::*;
        let chart = Chart::new()
            .add_series(DataSeries::line(
                vec![1.0, 2.0, 3.0, 4.0],
                vec![10.0, 20.0, 15.0, 25.0],
            ))
            .annotate(Annotation::Text(TextAnnotation::new(2.0, 20.0, "peak")))
            .annotate(Annotation::ReferenceLine(
                ReferenceLineAnnotation::horizontal(17.5).label("avg"),
            ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("peak"));
        assert!(svg.contains("avg"));
        assert!(svg.contains("stroke-dasharray"));
        assert!(svg.ends_with("</svg>"));
    }

    #[test]
    fn test_chart_with_arrow_annotation() {
        use crate::viz::annotation::*;
        let chart = Chart::new()
            .add_series(DataSeries::scatter(
                vec![1.0, 2.0, 3.0],
                vec![4.0, 5.0, 6.0],
            ))
            .annotate(Annotation::Arrow(
                ArrowAnnotation::new(1.0, 4.0, 3.0, 6.0).label("trend"),
            ));
        let svg = chart.to_svg().unwrap();
        assert!(svg.contains("trend"));
        assert!(svg.contains("<polygon"));
    }

    fn two_color_theme(a: &str, b: &str) -> ChartStyle {
        super::super::theme::Theme::new()
            .with_colors(vec![a.into(), b.into()])
            .to_chart_style()
    }

    fn line_with_color(y: f64, color: super::super::style::Color) -> DataSeries {
        DataSeries::Line {
            x: vec![1.0, 2.0],
            y: vec![y, y + 1.0],
            label: None,
            style: super::super::style::LineStyle::new().with_color(color),
        }
    }

    #[test]
    fn test_theme_recolors_line_series() {
        let chart = |style: ChartStyle| {
            Chart::new()
                .style(style)
                .add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0]).with_label("a"))
                .add_series(DataSeries::line(vec![1.0, 2.0], vec![5.0, 6.0]).with_label("b"))
                .to_svg()
                .unwrap()
        };
        let one = chart(two_color_theme("#aa0001", "#aa0002"));
        let two = chart(two_color_theme("#bb0001", "#bb0002"));
        assert_ne!(one, two);
        // Each series has its own palette color: one path and one legend box.
        assert!(one.contains(r##"stroke="#aa0001""##));
        assert!(one.contains(r##"stroke="#aa0002""##));
        assert!(one.contains(r##"fill="#aa0001" rx="2""##));
        assert!(one.contains(r##"fill="#aa0002" rx="2""##));
        assert!(two.contains(r##"stroke="#bb0001""##));
        assert!(two.contains(r##"stroke="#bb0002""##));
        assert!(!two.contains("#aa0001") && !two.contains("#aa0002"));

        // The built-in themes give different series colors too.
        let light = Chart::new()
            .theme(ThemeName::Light)
            .add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0]))
            .to_svg()
            .unwrap();
        let dark = Chart::new()
            .theme(ThemeName::Dark)
            .add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0]))
            .to_svg()
            .unwrap();
        assert!(light.contains(r##"stroke="#1f77b4""##));
        assert!(dark.contains(r##"stroke="#89b4fa""##));
    }

    #[test]
    fn test_explicit_series_color_ignores_theme() {
        use super::super::style::{BarStyle, Color, PointStyle};
        let red = Color::new(200, 10, 10);
        for style in [
            two_color_theme("#aa0001", "#aa0002"),
            two_color_theme("#bb0001", "#bb0002"),
        ] {
            let line = Chart::new()
                .style(style.clone())
                .add_series(line_with_color(1.0, red))
                .to_svg()
                .unwrap();
            assert!(line.contains(r##"stroke="#c80a0a""##));
            assert!(!line.contains(r##"stroke="#aa0001""##));
            assert!(!line.contains(r##"stroke="#bb0001""##));

            let bar = Chart::new()
                .style(style.clone())
                .add_series(DataSeries::Bar {
                    labels: vec!["a".into()],
                    values: vec![1.0],
                    label: None,
                    style: BarStyle::new().with_color(red),
                })
                .to_svg()
                .unwrap();
            assert!(bar.contains(r##"fill="#c80a0a""##));
            assert!(!bar.contains(r##"fill="#aa0001""##));
            assert!(!bar.contains(r##"fill="#bb0001""##));

            let scatter = Chart::new()
                .style(style)
                .add_series(DataSeries::Scatter {
                    x: vec![1.0, 2.0],
                    y: vec![3.0, 4.0],
                    label: None,
                    style: PointStyle::new().with_color(red),
                })
                .to_svg()
                .unwrap();
            assert_eq!(scatter.matches(r##"fill="#c80a0a""##).count(), 2);
        }
    }

    #[test]
    fn test_bar_and_scatter_take_theme_palette() {
        let style = two_color_theme("#aa0001", "#aa0002");
        let bar = Chart::new()
            .style(style.clone())
            .add_series(DataSeries::bar(
                vec!["a".into(), "b".into()],
                vec![1.0, 2.0],
            ))
            .to_svg()
            .unwrap();
        assert_eq!(bar.matches(r##"fill="#aa0001" opacity"##).count(), 2);

        // The scatter series is the second series, so it takes palette[1].
        // The line series before it keeps its explicit color.
        let scatter = Chart::new()
            .style(style)
            .add_series(line_with_color(
                1.0,
                super::super::style::Color::new(1, 1, 1),
            ))
            .add_series(DataSeries::scatter(vec![1.0, 2.0], vec![3.0, 4.0]))
            .to_svg()
            .unwrap();
        assert_eq!(scatter.matches(r##"fill="#aa0002""##).count(), 2);
        assert!(!scatter.contains("#aa0001"));
    }

    #[test]
    fn test_series_colors_cycle_through_palette() {
        let mut chart = Chart::new().style(two_color_theme("#aa0001", "#aa0002"));
        for i in 0..5 {
            chart = chart.add_series(
                DataSeries::line(vec![1.0, 2.0], vec![i as f64, i as f64 + 1.0])
                    .with_label(&format!("s{i}")),
            );
        }
        let svg = chart.to_svg().unwrap();
        // Series 0, 2 and 4 take palette[0]; series 1 and 3 take palette[1].
        assert_eq!(svg.matches(r##"stroke="#aa0001""##).count(), 3);
        assert_eq!(svg.matches(r##"stroke="#aa0002""##).count(), 2);
        assert_eq!(svg.matches(r##"fill="#aa0001" rx="2""##).count(), 3);
        assert_eq!(svg.matches(r##"fill="#aa0002" rx="2""##).count(), 2);
    }

    #[test]
    fn test_default_style_single_series_stays_blue() {
        let svg = Chart::new()
            .add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0]))
            .to_svg()
            .unwrap();
        assert!(svg.contains(&format!(
            r#"stroke="{}""#,
            super::super::style::BLUE.to_hex()
        )));
    }
}
