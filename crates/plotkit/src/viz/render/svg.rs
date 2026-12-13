//! Pure SVG renderer for charts — core struct, primitives, and dispatch.

use super::svg_series::{
    bar_group, box_y_ticks, finite_groups, histogram_axes, stacked_y_ticks, violin_y_ticks,
};
use crate::viz::annotation::Annotation;
use crate::viz::axis::{fraction, TickInfo};
use crate::viz::chart::MAX_HISTOGRAM_BINS;
use crate::viz::error::{Result, VizError};
use crate::viz::series_data::DataSeries;
use crate::viz::style::{series_color, ChartStyle, Color};

/// The pixels between a y tick label and the y axis.
const Y_LABEL_GAP: f64 = 5.0;

/// The room at the left edge for the y axis label. Its baseline is at x = 15.
const Y_LABEL_END: f64 = 14.0;

/// SVG renderer that builds an SVG string from chart elements.
pub struct SvgRenderer {
    pub(crate) width: f64,
    pub(crate) height: f64,
    pub(crate) margin: Margin,
    pub(crate) elements: Vec<String>,
    /// Font family of text elements, already escaped for XML.
    pub(crate) font_family: String,
}

#[derive(Debug, Clone)]
pub(crate) struct Margin {
    pub(crate) top: f64,
    pub(crate) right: f64,
    pub(crate) bottom: f64,
    pub(crate) left: f64,
}

impl Default for Margin {
    fn default() -> Self {
        Self {
            top: 40.0,
            right: 20.0,
            bottom: 50.0,
            left: 60.0,
        }
    }
}

impl SvgRenderer {
    /// Create a renderer for a canvas of `width` by `height` pixels.
    ///
    /// A canvas smaller than twice the default margins gets smaller margins,
    /// so that the plot area keeps a positive size.
    pub fn new(width: f64, height: f64) -> Self {
        let margin = Margin::default();
        let scale = (width / (2.0 * (margin.left + margin.right)))
            .min(height / (2.0 * (margin.top + margin.bottom)))
            .clamp(0.0, 1.0);
        Self {
            width,
            height,
            margin: Margin {
                top: margin.top * scale,
                right: margin.right * scale,
                bottom: margin.bottom * scale,
                left: margin.left * scale,
            },
            elements: Vec::new(),
            font_family: "sans-serif".into(),
        }
    }

    /// Make the left margin wide enough for the longest y tick label, so that
    /// no label is cut off (#1707). The margin keeps its size when the labels
    /// fit, and it is at most half of the chart.
    fn fit_left_margin(&mut self, series: &[DataSeries], style: &ChartStyle, room: f64) {
        let default = Self::new(self.width, self.height).margin.left;
        let needed = y_labels_width(series, style) + Y_LABEL_GAP + room;
        self.margin.left = default.max(needed.min(self.width / 2.0));
    }

    pub(crate) fn plot_width(&self) -> f64 {
        self.width - self.margin.left - self.margin.right
    }

    pub(crate) fn plot_height(&self) -> f64 {
        self.height - self.margin.top - self.margin.bottom
    }

    /// Refuse a canvas that is not finite and positive, and a series that the
    /// renderer cannot draw: a histogram with more than `MAX_HISTOGRAM_BINS`
    /// bins, or inputs of different lengths.
    fn check(&self, series: &[DataSeries]) -> Result<()> {
        if !(self.width.is_finite()
            && self.height.is_finite()
            && self.width > 0.0
            && self.height > 0.0)
        {
            return Err(VizError::InvalidParameter(format!(
                "chart size {} x {} must be finite and positive",
                self.width, self.height
            )));
        }
        for s in series {
            if let DataSeries::Histogram { bins, .. } = s {
                if *bins > MAX_HISTOGRAM_BINS {
                    return Err(VizError::InvalidParameter(format!(
                        "histogram bin count {bins} is above the limit of {MAX_HISTOGRAM_BINS}"
                    )));
                }
            }
            check_lengths(s)?;
        }
        Ok(())
    }

    /// Render a complete chart to SVG string.
    ///
    /// # Errors
    ///
    /// Returns [`VizError::InvalidParameter`] when the canvas size is not
    /// finite and positive, when a histogram has more than 10 000 bins, or when
    /// the inputs of a series have different lengths:
    ///
    /// - the `x` and `y` of a line, scatter or area series;
    /// - the `labels` and `values` of a bar series;
    /// - the `values` of a polar dataset and its `axis_labels`.
    ///
    /// A stacked bar dataset must not have more values than labels, and a value
    /// that it does not have is 0. A bar or stacked bar series without labels
    /// draws nothing. A pie, donut or heatmap can have fewer labels than items,
    /// but not more.
    pub fn render(
        &mut self,
        title: &Option<String>,
        series: &[DataSeries],
        style: &ChartStyle,
    ) -> Result<String> {
        self.render_with_room(title, series, style, 0.0)
    }

    /// [`Self::render`] with `room` pixels free at the left of the y tick labels.
    fn render_with_room(
        &mut self,
        title: &Option<String>,
        series: &[DataSeries],
        style: &ChartStyle,
        room: f64,
    ) -> Result<String> {
        self.check(series)?;
        self.elements.clear();
        self.fit_left_margin(series, style, room);
        self.font_family = escape_xml(&style.font_family);

        // Background
        self.rect(
            0.0,
            0.0,
            self.width,
            self.height,
            &style.background.to_hex(),
            1.0,
        );

        // Title
        if let Some(t) = title {
            self.text(
                self.width / 2.0,
                self.margin.top / 2.0 + 4.0,
                t,
                &style.text_color.to_hex(),
                style.title_size,
                "middle",
            );
        }

        // Shared axes for all Line, Scatter and Area series; drawn once
        let axes = shared_axes(series);
        if let Some(a) = &axes {
            self.draw_axes(&a.x.ticks, &a.y.ticks, &a.x, &a.y, style);
        }

        // All bar series share one y axis, and so do all histograms.
        let bars = bar_group(series);
        let mut bar_slot = 0;
        let histograms = histogram_axes(series);
        if let Some(a) = &histograms {
            self.draw_axes(&a.x.ticks, &a.y.ticks, &a.x, &a.y, style);
        }

        // Render each series. A series without a style color takes the
        // palette color of its position in `series`.
        let palette = style.series_palette();
        for (i, s) in series.iter().enumerate() {
            match s {
                DataSeries::Line {
                    x, y, style: ls, ..
                } => {
                    if let Some(a) = &axes {
                        self.render_line(x, y, &series_color(ls.color, &palette, i), ls.width, a);
                    }
                }
                DataSeries::Bar {
                    labels,
                    values,
                    style: bs,
                    ..
                } => {
                    if let Some(group) = bars.as_ref().filter(|_| !labels.is_empty()) {
                        self.render_bar(
                            labels,
                            values,
                            &series_color(bs.color, &palette, i),
                            bs.opacity,
                            style,
                            group,
                            bar_slot,
                        );
                        bar_slot += 1;
                    }
                }
                DataSeries::Scatter {
                    x, y, style: ps, ..
                } => {
                    if let Some(a) = &axes {
                        self.render_scatter(
                            x,
                            y,
                            &series_color(ps.color, &palette, i),
                            ps.radius,
                            ps.opacity,
                            a,
                        );
                    }
                }
                DataSeries::Histogram {
                    data,
                    bins,
                    style: bs,
                    ..
                } => {
                    if let Some(a) = &histograms {
                        self.render_histogram(
                            data,
                            *bins,
                            &series_color(bs.color, &palette, i),
                            bs.opacity,
                            a,
                        );
                    }
                }
                DataSeries::BoxPlot {
                    data,
                    labels,
                    style: bs,
                } => {
                    self.render_box_plot(data, labels, &series_color(bs.color, &palette, i), style);
                }
                DataSeries::Heatmap {
                    data,
                    x_labels,
                    y_labels,
                } => {
                    self.render_heatmap(data, x_labels, y_labels, style);
                }
                DataSeries::Area {
                    x, y, style: ls, ..
                } => {
                    if let Some(a) = &axes {
                        self.render_area(x, y, &series_color(ls.color, &palette, i), ls.width, a);
                    }
                }
                DataSeries::Pie { labels, values } => {
                    self.render_pie(labels, values, style);
                }
                DataSeries::StackedBar { labels, datasets } => {
                    self.render_stacked_bar(labels, datasets, style);
                }
                DataSeries::Violin { data, labels } => {
                    self.render_violin(data, labels, style);
                }
                DataSeries::Polar {
                    axis_labels,
                    datasets,
                } => {
                    self.render_polar(axis_labels, datasets, style);
                }
                DataSeries::Donut {
                    labels,
                    values,
                    hole_ratio,
                } => {
                    self.render_donut(labels, values, *hole_ratio, style);
                }
                DataSeries::Surface3D { x, y, z } => {
                    self.render_surface_3d(x, y, z, style);
                }
            }
        }

        // Legend (for multi-series charts)
        self.render_legend(series, style, &palette);

        Ok(self.build_svg())
    }

    /// Render a complete chart with annotations, axis labels, etc.
    ///
    /// # Errors
    ///
    /// The same as [`Self::render`].
    pub fn render_full(
        &mut self,
        title: &Option<String>,
        x_label: &Option<String>,
        y_label: &Option<String>,
        series: &[DataSeries],
        style: &ChartStyle,
        annotations: &[Annotation],
    ) -> Result<String> {
        // Use the standard render pipeline first. The y axis label takes room
        // at the left of the tick labels.
        let y_label_room = y_label.as_ref().map_or(0.0, |_| Y_LABEL_END);
        let svg = self.render_with_room(title, series, style, y_label_room)?;

        if annotations.is_empty() && x_label.is_none() && y_label.is_none() {
            return Ok(svg);
        }

        // Re-render with annotations and axis labels
        // We need to re-build because render() already called build_svg()
        // Remove the closing </svg> tag, append annotations, then close
        let base = svg.trim_end_matches("</svg>");
        let mut result = base.to_string();

        // Axis labels
        if let Some(xl) = x_label {
            result.push_str(&format!(
                r#"  <text x="{:.1}" y="{:.1}" fill="{}" font-size="{:.1}" text-anchor="middle" font-family="{}">{}</text>
"#,
                self.margin.left + self.plot_width() / 2.0,
                self.height - 5.0,
                style.text_color.to_hex(),
                style.font_size,
                self.font_family,
                escape_xml(xl)
            ));
        }

        if let Some(yl) = y_label {
            let yx = 15.0;
            let yy = self.margin.top + self.plot_height() / 2.0;
            result.push_str(&format!(
                r#"  <text x="{:.1}" y="{:.1}" fill="{}" font-size="{:.1}" text-anchor="middle" font-family="{}" transform="rotate(-90,{:.1},{:.1})">{}</text>
"#,
                yx, yy,
                style.text_color.to_hex(),
                style.font_size,
                self.font_family,
                yx, yy,
                escape_xml(yl)
            ));
        }

        // Render annotations (using approximate tick info from first XY series)
        if !annotations.is_empty() {
            let (x_info, y_info) = infer_tick_info(series);
            self.elements.clear();
            self.render_annotations(annotations, x_info.as_ref(), y_info.as_ref(), style);
            for elem in &self.elements {
                result.push_str("  ");
                result.push_str(elem);
                result.push('\n');
            }
        }

        result.push_str("</svg>");
        Ok(result)
    }

    pub(crate) fn draw_axes(
        &mut self,
        x_tick_vals: &[f64],
        y_tick_vals: &[f64],
        x_info: &TickInfo,
        y_info: &TickInfo,
        style: &ChartStyle,
    ) {
        let color = &style.text_color.to_hex();
        let axis_color = &style.axis_color.to_hex();
        let grid_color = &style.grid_color.to_hex();

        // X-axis
        self.line(
            self.margin.left,
            self.margin.top + self.plot_height(),
            self.margin.left + self.plot_width(),
            self.margin.top + self.plot_height(),
            axis_color,
            1.0,
        );
        // Y-axis
        self.line(
            self.margin.left,
            self.margin.top,
            self.margin.left,
            self.margin.top + self.plot_height(),
            axis_color,
            1.0,
        );

        // X ticks
        for &tick in x_tick_vals {
            let px = self.map_x(tick, x_info.min, x_info.max);
            if style.show_grid {
                self.line(
                    px,
                    self.margin.top,
                    px,
                    self.margin.top + self.plot_height(),
                    grid_color,
                    0.5,
                );
            }
            self.text(
                px,
                self.margin.top + self.plot_height() + 15.0,
                &x_info.label(tick),
                color,
                style.font_size,
                "middle",
            );
        }

        // Y ticks
        for &tick in y_tick_vals {
            let py = self.map_y(tick, y_info.min, y_info.max);
            if style.show_grid {
                self.line(
                    self.margin.left,
                    py,
                    self.margin.left + self.plot_width(),
                    py,
                    grid_color,
                    0.5,
                );
            }
            self.text(
                self.margin.left - 5.0,
                py + 4.0,
                &y_info.label(tick),
                color,
                style.font_size,
                "end",
            );
        }
    }

    pub(crate) fn map_x(&self, val: f64, min: f64, max: f64) -> f64 {
        self.margin.left + fraction(val, min, max) * self.plot_width()
    }

    pub(crate) fn map_y(&self, val: f64, min: f64, max: f64) -> f64 {
        self.margin.top + self.plot_height() - fraction(val, min, max) * self.plot_height()
    }

    // SVG primitives

    pub(crate) fn rect(&mut self, x: f64, y: f64, w: f64, h: f64, fill: &str, opacity: f64) {
        self.elements.push(format!(
            r#"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="{}" opacity="{:.2}" />"#,
            x, y, w, h, fill, opacity
        ));
    }

    pub(crate) fn circle(&mut self, cx: f64, cy: f64, r: f64, fill: &str, opacity: f64) {
        self.elements.push(format!(
            r#"<circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="{}" opacity="{:.2}" />"#,
            cx, cy, r, fill, opacity
        ));
    }

    /// A circle that carries its data value, so the HTML tooltip can show it.
    pub(crate) fn data_circle(
        &mut self,
        (cx, cy): (f64, f64),
        r: f64,
        fill: &str,
        opacity: f64,
        (x, y): (f64, f64),
    ) {
        self.elements.push(format!(
            r#"<circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="{}" opacity="{:.2}" data-x="{}" data-y="{}" />"#,
            cx, cy, r, fill, opacity, x, y
        ));
    }

    pub(crate) fn line(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, stroke: &str, width: f64) {
        self.elements.push(format!(
            r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="{}" />"#,
            x1, y1, x2, y2, stroke, width
        ));
    }

    pub(crate) fn text(
        &mut self,
        x: f64,
        y: f64,
        content: &str,
        fill: &str,
        size: f64,
        anchor: &str,
    ) {
        self.elements.push(format!(
            r#"<text x="{:.1}" y="{:.1}" fill="{}" font-size="{:.1}" text-anchor="{}" font-family="{}">{}</text>"#,
            x, y, fill, size, anchor, self.font_family, escape_xml(content)
        ));
    }

    pub(crate) fn build_svg(&self) -> String {
        let mut svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" viewBox="0 0 {} {}">"#,
            self.width, self.height, self.width, self.height
        );
        svg.push('\n');
        for elem in &self.elements {
            svg.push_str("  ");
            svg.push_str(elem);
            svg.push('\n');
        }
        svg.push_str("</svg>");
        svg
    }
}

// ── Free functions used by other submodules ────────────────────────────

/// Refuse a series whose inputs do not have the lengths that belong together,
/// so no value is dropped without an error (#1707).
fn check_lengths(series: &DataSeries) -> Result<()> {
    let same = |a: &str, n: usize, b: &str, m: usize| {
        if n == m {
            Ok(())
        } else {
            Err(VizError::InvalidParameter(format!(
                "{n} {a} and {m} {b} must have the same length"
            )))
        }
    };
    let at_most = |labels: usize, items: usize, name: &str| {
        if labels <= items {
            Ok(())
        } else {
            Err(VizError::InvalidParameter(format!(
                "{labels} labels are more than the {items} {name}"
            )))
        }
    };
    match series {
        DataSeries::Line { x, y, .. }
        | DataSeries::Scatter { x, y, .. }
        | DataSeries::Area { x, y, .. } => same("x values", x.len(), "y values", y.len()),
        // A bar or stacked bar series without labels draws nothing.
        DataSeries::Bar { labels, values, .. } if !labels.is_empty() => {
            same("labels", labels.len(), "values", values.len())
        }
        // A short dataset is allowed: a value that it does not have is 0.
        DataSeries::StackedBar { labels, datasets } if !labels.is_empty() => {
            datasets.iter().try_for_each(|(_, v)| {
                if v.len() <= labels.len() {
                    Ok(())
                } else {
                    Err(VizError::InvalidParameter(format!(
                        "{} values of a dataset are more than the {} labels",
                        v.len(),
                        labels.len()
                    )))
                }
            })
        }
        DataSeries::Polar {
            axis_labels,
            datasets,
        } => datasets.iter().try_for_each(|(_, v)| {
            same(
                "axis labels",
                axis_labels.len(),
                "values of a dataset",
                v.len(),
            )
        }),
        DataSeries::Pie { labels, values } | DataSeries::Donut { labels, values, .. } => {
            at_most(labels.len(), values.len(), "values")
        }
        DataSeries::Heatmap {
            data,
            x_labels,
            y_labels,
        } => {
            let columns = data.iter().map(Vec::len).max().unwrap_or(0);
            at_most(x_labels.as_ref().map_or(0, Vec::len), columns, "columns")?;
            at_most(y_labels.as_ref().map_or(0, Vec::len), data.len(), "rows")
        }
        // A box plot or violin draws no label without a group. A histogram has
        // one input, and a surface can have missing cells.
        DataSeries::Bar { .. }
        | DataSeries::StackedBar { .. }
        | DataSeries::BoxPlot { .. }
        | DataSeries::Violin { .. }
        | DataSeries::Histogram { .. }
        | DataSeries::Surface3D { .. } => Ok(()),
    }
}

/// An estimate of the width of a text in pixels, for a font of `size` pixels.
/// The estimate is for a sans-serif font: the renderer cannot measure text.
fn text_width(text: &str, size: f64) -> f64 {
    let ems: f64 = text
        .chars()
        .map(|c| match c {
            '.' | ',' | ':' | ' ' | 'i' | 'l' => 0.3,
            '-' => 0.35,
            'm' | 'w' | 'M' | 'W' => 0.85,
            c if c.is_ascii_uppercase() => 0.67,
            c if c.is_ascii() => 0.56,
            _ => 1.0,
        })
        .sum();
    ems * size
}

/// The width of the longest label at the left of a y axis, or 0.
fn y_labels_width(series: &[DataSeries], style: &ChartStyle) -> f64 {
    let ticks = |info: &TickInfo| {
        info.ticks
            .iter()
            .map(|&t| text_width(&info.label(t), style.font_size))
            .fold(0.0, f64::max)
    };
    // Line, scatter and area series share one y axis, and so do all bar
    // series and all histograms. Each other series draws its own.
    let shared = [
        shared_axes(series).map(|a| a.y),
        bar_group(series).map(|g| g.y),
        histogram_axes(series).map(|a| a.y),
    ];
    let own = series.iter().map(|s| match s {
        DataSeries::Bar { .. } | DataSeries::Histogram { .. } => 0.0,
        DataSeries::Heatmap { y_labels, .. } => y_labels
            .iter()
            .flatten()
            .map(|l| text_width(l, style.font_size * 0.8))
            .fold(0.0, f64::max),
        _ => own_axes_ticks(std::slice::from_ref(s))
            .1
            .map_or(0.0, |y| ticks(&y)),
    });
    shared
        .iter()
        .flatten()
        .map(ticks)
        .chain(own)
        .fold(0.0, f64::max)
}

/// X and Y ticks shared by all Line, Scatter and Area series of one chart.
pub(crate) struct SharedAxes {
    pub(crate) x: TickInfo,
    pub(crate) y: TickInfo,
}

/// Fold the min and max of x and y over all Line, Scatter and Area series.
/// Returns `None` when no such series has a finite x and a finite y value.
fn shared_axes(series: &[DataSeries]) -> Option<SharedAxes> {
    use crate::viz::axis::nice_ticks;

    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    let mut has_x = false;
    let mut has_y = false;

    for s in series {
        let (x, y, is_area) = match s {
            DataSeries::Line { x, y, .. } | DataSeries::Scatter { x, y, .. } => (x, y, false),
            DataSeries::Area { x, y, .. } => (x, y, true),
            _ => continue,
        };
        if x.is_empty() || y.is_empty() {
            continue;
        }
        for &v in x.iter().filter(|v| v.is_finite()) {
            x_min = x_min.min(v);
            x_max = x_max.max(v);
            has_x = true;
        }
        for &v in y.iter().filter(|v| v.is_finite()) {
            y_min = y_min.min(v);
            y_max = y_max.max(v);
            has_y = true;
        }
        if is_area {
            // An area is drawn from its baseline at zero, as render_area does.
            y_min = y_min.min(0.0);
            y_max = y_max.max(0.0);
        }
    }

    if !has_x || !has_y {
        return None;
    }
    Some(SharedAxes {
        x: nice_ticks(x_min, x_max, 5),
        y: nice_ticks(y_min, y_max, 5),
    })
}

/// The axis of `n` categories, or of the `n` columns or rows of a heatmap. A
/// position is 0 to `n - 1`, at the centre of its part of the axis.
fn category_axis(n: usize) -> TickInfo {
    TickInfo::new(-0.5, n as f64 - 0.5, Vec::new(), 1.0)
}

/// The axes of the first series that draws its own axes. An axis is `None`
/// when the series draws nothing.
fn own_axes_ticks(series: &[DataSeries]) -> (Option<TickInfo>, Option<TickInfo>) {
    series
        .iter()
        .find_map(|s| match s {
            DataSeries::Bar { .. } => {
                bar_group(series).map(|g| (Some(category_axis(g.positions)), Some(g.y)))
            }
            DataSeries::Histogram { .. } => histogram_axes(series).map(|a| (Some(a.x), Some(a.y))),
            DataSeries::BoxPlot { data, .. } => box_y_ticks(&finite_groups(data))
                .map(|y| (Some(category_axis(data.len())), Some(y))),
            DataSeries::Violin { data, .. } => violin_y_ticks(&finite_groups(data))
                .map(|y| (Some(category_axis(data.len())), Some(y))),
            DataSeries::StackedBar { labels, datasets }
                if !labels.is_empty() && !datasets.is_empty() =>
            {
                let y = stacked_y_ticks(labels.len(), datasets);
                Some((Some(category_axis(labels.len())), Some(y)))
            }
            DataSeries::Heatmap { data, .. } => {
                let columns = data.iter().map(Vec::len).max().filter(|&n| n > 0)?;
                // Row 0 is at the top, so the y axis runs down.
                let mut rows = category_axis(data.len());
                std::mem::swap(&mut rows.min, &mut rows.max);
                Some((Some(category_axis(columns)), Some(rows)))
            }
            _ => None,
        })
        .unwrap_or((None, None))
}

/// Try to infer X and Y tick info from the shared axes (for annotation mapping).
fn infer_tick_info(series: &[DataSeries]) -> (Option<TickInfo>, Option<TickInfo>) {
    match shared_axes(series) {
        Some(a) => (Some(a.x), Some(a.y)),
        None => own_axes_ticks(series),
    }
}

/// Escape `s` for XML text and attribute values. A character that XML 1.0
/// forbids (a control character other than tab, line feed and carriage return,
/// and U+FFFE and U+FFFF) is dropped.
pub(crate) fn escape_xml(s: &str) -> String {
    let s: String = s.chars().filter(|&c| is_xml_char(c)).collect();
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Return `true` if XML 1.0 allows `c` in a document.
fn is_xml_char(c: char) -> bool {
    !matches!(
        c,
        '\u{0}'..='\u{8}' | '\u{b}' | '\u{c}' | '\u{e}'..='\u{1f}' | '\u{fffe}' | '\u{ffff}'
    )
}

/// Viridis-like colormap approximation.
pub(crate) fn viridis(t: f64) -> Color {
    let t = t.clamp(0.0, 1.0);
    let r = (68.0 + t * (255.0 - 68.0) * t).min(255.0) as u8;
    let g = (1.0 + t * 220.0 + (1.0 - t) * t * 100.0).min(255.0) as u8;
    let b = (84.0 + (1.0 - t) * 150.0).min(255.0) as u8;
    Color::new(r, g, b)
}

/// Box plot statistics.
pub(crate) struct BoxStats {
    pub(crate) median: f64,
    pub(crate) q1: f64,
    pub(crate) q3: f64,
    pub(crate) whisker_low: f64,
    pub(crate) whisker_high: f64,
}

pub(crate) fn box_stats(data: &[f64]) -> BoxStats {
    let mut sorted = data.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    if n == 0 {
        return BoxStats {
            median: 0.0,
            q1: 0.0,
            q3: 0.0,
            whisker_low: 0.0,
            whisker_high: 0.0,
        };
    }

    let median = percentile_sorted(&sorted, 0.5);
    let q1 = percentile_sorted(&sorted, 0.25);
    let q3 = percentile_sorted(&sorted, 0.75);
    let iqr = q3 - q1;

    // With few values, no value may lie between the box and the fence. The
    // whisker then ends at the box, as in Matplotlib.
    let whisker_low = sorted
        .iter()
        .copied()
        .find(|&v| v >= q1 - 1.5 * iqr)
        .unwrap_or(q1)
        .min(q1);
    let whisker_high = sorted
        .iter()
        .rev()
        .copied()
        .find(|&v| v <= q3 + 1.5 * iqr)
        .unwrap_or(q3)
        .max(q3);

    BoxStats {
        median,
        q1,
        q3,
        whisker_low,
        whisker_high,
    }
}

pub(crate) fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let idx = p * (n - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = idx - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_refuses_a_bad_size_and_a_huge_histogram() {
        let style = ChartStyle::default();
        let hist = |bins| vec![DataSeries::histogram(vec![1.0, 2.0, 3.0], bins)];
        for bins in [usize::MAX, MAX_HISTOGRAM_BINS + 1] {
            let mut r = SvgRenderer::new(800.0, 600.0);
            let result = r.render(&None, &hist(bins), &style);
            assert!(matches!(result, Err(VizError::InvalidParameter(_))));
            let result = r.render_full(&None, &None, &None, &hist(bins), &style, &[]);
            assert!(matches!(result, Err(VizError::InvalidParameter(_))));
        }
        for (w, h) in [(f64::NAN, 600.0), (800.0, f64::INFINITY), (0.0, 600.0)] {
            let mut r = SvgRenderer::new(w, h);
            let result = r.render(&None, &hist(3), &style);
            assert!(matches!(result, Err(VizError::InvalidParameter(_))));
        }
    }

    #[test]
    fn escape_xml_drops_characters_that_xml_forbids() {
        assert_eq!(escape_xml("a\u{1}b\u{0}c\u{b}\u{1f}d\u{fffe}e"), "abcde");
        assert_eq!(escape_xml("a\tb\nc\rd"), "a\tb\nc\rd");
    }

    #[test]
    fn test_map_y_zero_range_returns_plot_middle() {
        let r = SvgRenderer::new(400.0, 300.0);
        let middle = r.margin.top + r.plot_height() / 2.0;
        assert_eq!(r.map_y(5.0, 2.0, 2.0), middle);
        // A range of one rounding step counts as zero.
        assert_eq!(r.map_y(1.0, 3.0, 3.0 + 1e-16), middle);
    }

    #[test]
    fn test_escape_xml_happy() {
        assert_eq!(escape_xml("hello world"), "hello world");
    }

    #[test]
    fn test_escape_xml_ampersand() {
        assert_eq!(escape_xml("A & B"), "A &amp; B");
    }

    #[test]
    fn test_escape_xml_angle_brackets() {
        assert_eq!(escape_xml("x < y > z"), "x &lt; y &gt; z");
    }

    #[test]
    fn test_escape_xml_quotes() {
        assert_eq!(escape_xml(r#"say "hi""#), "say &quot;hi&quot;");
    }

    #[test]
    fn test_escape_xml_all_special() {
        assert_eq!(escape_xml(r#"<a & "b">"#), "&lt;a &amp; &quot;b&quot;&gt;");
    }

    #[test]
    fn test_escape_xml_empty() {
        assert_eq!(escape_xml(""), "");
    }

    #[test]
    fn test_viridis_zero() {
        let c = viridis(0.0);
        assert_eq!(c.r, 68);
    }

    #[test]
    fn test_viridis_one() {
        let c = viridis(1.0);
        assert!(c.r > 200);
        assert!(c.g > 200);
    }

    #[test]
    fn test_viridis_clamp() {
        assert_eq!(viridis(-1.0).r, viridis(0.0).r);
        assert_eq!(viridis(2.0).r, viridis(1.0).r);
    }

    #[test]
    fn test_percentile_sorted_empty() {
        assert_eq!(percentile_sorted(&[], 0.5), 0.0);
    }

    #[test]
    fn test_percentile_sorted_single() {
        assert_eq!(percentile_sorted(&[42.0], 0.5), 42.0);
    }

    #[test]
    fn test_percentile_sorted_median() {
        assert_eq!(percentile_sorted(&[1.0, 2.0, 3.0], 0.5), 2.0);
    }

    #[test]
    fn test_box_stats_happy() {
        let s = box_stats(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]);
        assert!((s.median - 5.5).abs() < 1e-10);
        assert!(s.q1 < s.median);
        assert!(s.q3 > s.median);
    }

    #[test]
    fn test_box_stats_outlier() {
        let s = box_stats(&[1.0, 2.0, 3.0, 4.0, 5.0, 100.0]);
        assert!(s.whisker_high < 100.0);
    }

    #[test]
    fn test_box_stats_empty() {
        let s = box_stats(&[]);
        assert_eq!(s.median, 0.0);
        assert_eq!(s.whisker_low, 0.0);
        assert_eq!(s.whisker_high, 0.0);
    }

    #[test]
    fn test_map_x_happy() {
        let r = SvgRenderer::new(800.0, 600.0);
        let left = r.map_x(0.0, 0.0, 10.0);
        let right = r.map_x(10.0, 0.0, 10.0);
        assert!((left - 60.0).abs() < 1e-10);
        assert!((right - 780.0).abs() < 1e-10);
    }

    #[test]
    fn test_map_x_zero_range() {
        let r = SvgRenderer::new(800.0, 600.0);
        let px = r.map_x(5.0, 5.0, 5.0);
        assert!((px - (60.0 + 720.0 / 2.0)).abs() < 1e-10);
    }

    #[test]
    fn test_map_y_happy() {
        let r = SvgRenderer::new(800.0, 600.0);
        let top = r.map_y(10.0, 0.0, 10.0);
        let bottom = r.map_y(0.0, 0.0, 10.0);
        assert!((top - 40.0).abs() < 1e-10);
        assert!((bottom - 550.0).abs() < 1e-10);
    }

    #[test]
    fn test_plot_dimensions() {
        let r = SvgRenderer::new(800.0, 600.0);
        assert!((r.plot_width() - 720.0).abs() < 1e-10);
        assert!((r.plot_height() - 510.0).abs() < 1e-10);
    }

    #[test]
    fn test_rect_element() {
        let mut r = SvgRenderer::new(400.0, 300.0);
        r.rect(10.0, 20.0, 100.0, 50.0, "#ff0000", 0.8);
        assert!(r.elements[0].contains("<rect"));
        assert!(r.elements[0].contains("fill=\"#ff0000\""));
    }

    #[test]
    fn test_circle_element() {
        let mut r = SvgRenderer::new(400.0, 300.0);
        r.circle(50.0, 60.0, 5.0, "#00ff00", 1.0);
        assert!(r.elements[0].contains("<circle"));
    }

    #[test]
    fn test_line_element() {
        let mut r = SvgRenderer::new(400.0, 300.0);
        r.line(0.0, 0.0, 100.0, 100.0, "#000000", 2.0);
        assert!(r.elements[0].contains("<line"));
    }

    #[test]
    fn test_text_escapes_content() {
        let mut r = SvgRenderer::new(400.0, 300.0);
        r.text(10.0, 20.0, "A < B & C", "#000", 12.0, "middle");
        assert!(r.elements[0].contains("A &lt; B &amp; C"));
    }

    #[test]
    fn test_build_svg_structure() {
        let r = SvgRenderer::new(400.0, 300.0);
        let svg = r.build_svg();
        assert!(svg.starts_with("<svg"));
        assert!(svg.ends_with("</svg>"));
        assert!(svg.contains("width=\"400\""));
    }

    #[test]
    fn test_render_clears_elements() {
        let style = ChartStyle::default();
        let mut r = SvgRenderer::new(400.0, 300.0);
        r.rect(0.0, 0.0, 1.0, 1.0, "#000", 1.0);
        let series = vec![DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0])];
        r.render(&Some("Title".into()), &series, &style).unwrap();
        assert!(r.elements.len() > 1);
    }

    #[test]
    fn test_render_with_title() {
        let style = ChartStyle::default();
        let mut r = SvgRenderer::new(400.0, 300.0);
        let series = vec![DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0])];
        let svg = r.render(&Some("My Chart".into()), &series, &style).unwrap();
        assert!(svg.contains("My Chart"));
    }

    #[test]
    fn test_shared_axes_two_lines() {
        let style = ChartStyle::default();
        let mut r = SvgRenderer::new(400.0, 300.0);
        let series = vec![
            DataSeries::line(vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0]),
            DataSeries::line(vec![0.0, 1.0, 2.0], vec![0.0, 100.0, 200.0]),
        ];
        let svg = r.render(&None, &series, &style).unwrap();

        // Last point y of each path, in series order.
        let last_ys: Vec<f64> = svg
            .split("<path d=\"M")
            .skip(1)
            .map(|s| {
                let d = s.split('"').next().unwrap();
                let last = d.rsplit(' ').next().unwrap();
                last.split(',').nth(1).unwrap().parse::<f64>().unwrap()
            })
            .collect();
        assert_eq!(last_ys.len(), 2);

        let ticks = crate::viz::axis::nice_ticks(0.0, 200.0, 5);
        let expected_a = r.map_y(2.0, ticks.min, ticks.max);
        assert_eq!(format!("{:.1}", last_ys[0]), format!("{:.1}", expected_a));
        assert_eq!(format!("{:.1}", last_ys[1]), format!("{:.1}", 40.0));
        assert!(last_ys[0] > last_ys[1]);
    }

    #[test]
    fn test_shared_axes_drawn_once() {
        let style = ChartStyle::default();
        let mut r = SvgRenderer::new(400.0, 300.0);
        let series = vec![
            DataSeries::line(vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0]),
            DataSeries::line(vec![0.0, 1.0, 2.0], vec![0.0, 100.0, 200.0]),
        ];
        let svg = r.render(&None, &series, &style).unwrap();
        let expected = format!(
            r#"<line x1="60.0" y1="40.0" x2="60.0" y2="250.0" stroke="{}" stroke-width="1" />"#,
            style.text_color.to_hex()
        );
        assert_eq!(svg.matches(&expected).count(), 1);
    }

    #[test]
    fn test_shared_axes_bar_only_still_renders() {
        let style = ChartStyle::default();
        let mut r = SvgRenderer::new(400.0, 300.0);
        let series = vec![DataSeries::bar(
            vec!["a".to_string(), "b".to_string()],
            vec![1.0, 2.0],
        )];
        let svg = r.render(&None, &series, &style).unwrap();
        assert!(svg.starts_with("<svg"));
    }

    /// The `y` value of the first `<rect>` attribute list after `start`.
    fn rect_y_after(svg: &str, start: usize) -> f64 {
        let s = &svg[start..];
        let i = s.find(" y=\"").expect("rect has a y attribute") + 4;
        let j = s[i..].find('"').expect("y value is closed");
        s[i..i + j].parse::<f64>().expect("y is a number")
    }

    /// Start offsets of the bar rects (the ones with the bar fill and opacity).
    fn bar_rect_starts(svg: &str) -> Vec<usize> {
        let bs = crate::viz::style::BarStyle::default();
        let marker = format!(
            r#"fill="{}" opacity="{:.2}" />"#,
            crate::viz::style::BLUE.to_hex(),
            bs.opacity
        );
        svg.match_indices(&marker)
            .map(|(end, _)| svg[..end].rfind("<rect ").expect("bar rect start"))
            .collect()
    }

    #[test]
    fn test_bar_negative_below_zero_line() {
        let style = ChartStyle::default();
        let mut r = SvgRenderer::new(400.0, 300.0);
        let series = vec![DataSeries::bar(
            vec!["a".to_string(), "b".to_string()],
            vec![2.0, -2.0],
        )];
        let svg = r.render(&None, &series, &style).unwrap();

        let ticks = crate::viz::axis::nice_ticks(-2.0, 2.0, 5);
        let zero_y = r.map_y(0.0, ticks.min, ticks.max);
        let zero_str = format!("{:.1}", zero_y);

        let bars = bar_rect_starts(&svg);
        assert_eq!(bars.len(), 2, "one rect per bar");
        let y_a = rect_y_after(&svg, bars[0]);
        let y_b = rect_y_after(&svg, bars[1]);

        // The negative bar starts at the zero line and hangs below it.
        assert_eq!(format!("{:.1}", y_b), zero_str);
        // The positive bar ends at the zero line and rises above it.
        assert!(y_a < zero_y, "positive bar above zero: {y_a} < {zero_y}");
        assert!(!svg.contains("height=\"-"), "no negative bar height");

        // One zero line across the plot, in the text colour.
        let expected = format!(
            r#"<line x1="{:.1}" y1="{}" x2="{:.1}" y2="{}" stroke="{}" stroke-width="1" />"#,
            r.margin.left,
            zero_str,
            r.margin.left + r.plot_width(),
            zero_str,
            style.text_color.to_hex()
        );
        assert_eq!(svg.matches(&expected).count(), 1);
    }

    #[test]
    fn test_bar_nan_value_skipped() {
        let style = ChartStyle::default();
        let mut r = SvgRenderer::new(400.0, 300.0);
        let series = vec![DataSeries::bar(
            vec!["a".to_string(), "b".to_string()],
            vec![1.0, f64::NAN],
        )];
        let svg = r.render(&None, &series, &style).unwrap();

        assert!(!svg.contains("NaN"));
        assert_eq!(bar_rect_starts(&svg).len(), 1, "NaN bar draws no rect");
        assert!(svg.contains(">b</text>"), "label of the NaN bar is kept");
    }

    #[test]
    fn test_line_skips_nan() {
        let style = ChartStyle::default();
        let mut r = SvgRenderer::new(400.0, 300.0);
        let series = vec![DataSeries::line(
            vec![0.0, 1.0, 2.0],
            vec![0.0, f64::NAN, 2.0],
        )];
        let svg = r.render(&None, &series, &style).unwrap();

        assert!(!svg.contains("NaN"));
        let d = svg
            .split("<path d=\"")
            .nth(1)
            .expect("series path")
            .split('"')
            .next()
            .unwrap();
        // Two separate points: the gap starts a new sub-path, no segment joins them.
        assert_eq!(d.matches('M').count(), 2);
        assert_eq!(d.matches('L').count(), 0);
    }

    #[test]
    fn test_scatter_skips_nan() {
        let style = ChartStyle::default();
        let mut r = SvgRenderer::new(400.0, 300.0);
        let series = vec![DataSeries::scatter(
            vec![0.0, 1.0, 2.0],
            vec![0.0, f64::NAN, 2.0],
        )];
        let svg = r.render(&None, &series, &style).unwrap();

        assert!(!svg.contains("NaN"));
        assert_eq!(svg.matches("<circle").count(), 2);
    }

    #[test]
    fn test_area_skips_nan() {
        let style = ChartStyle::default();
        let mut r = SvgRenderer::new(400.0, 300.0);
        let series = vec![DataSeries::area(
            vec![0.0, 1.0, 2.0, 3.0],
            vec![1.0, f64::NAN, 2.0, 3.0],
        )];
        let svg = r.render(&None, &series, &style).unwrap();

        assert!(!svg.contains("NaN"));
        let d = svg
            .split("<path d=\"")
            .nth(1)
            .expect("area path")
            .split('"')
            .next()
            .unwrap();
        // Three finite points, then the return to the baseline: four `L`.
        assert_eq!(d.matches('L').count(), 4);
    }

    #[test]
    fn test_negative_area_stays_inside_the_plot() {
        let style = ChartStyle::default();
        let mut r = SvgRenderer::new(400.0, 300.0);
        let series = vec![DataSeries::area(
            vec![0.0, 1.0, 2.0],
            vec![-3.0, -2.0, -1.0],
        )];
        let svg = r.render(&None, &series, &style).unwrap();
        let d = svg
            .split("<path d=\"")
            .nth(1)
            .expect("area path")
            .split('"')
            .next()
            .unwrap();
        let top = r.margin.top;
        let bottom = r.margin.top + r.plot_height();
        let mut count = 0;
        for point in d.split(['M', 'L', 'Z']).filter(|p| !p.trim().is_empty()) {
            let y: f64 = point.trim().split(',').nth(1).unwrap().parse().unwrap();
            assert!(
                y >= top - 0.1 && y <= bottom + 0.1,
                "y {y} outside {top}..{bottom}"
            );
            count += 1;
        }
        assert_eq!(count, 5);
    }

    #[test]
    fn test_all_nan_line_draws_nothing() {
        let style = ChartStyle::default();
        let mut r = SvgRenderer::new(400.0, 300.0);
        let series = vec![DataSeries::line(vec![0.0, 1.0], vec![f64::NAN, f64::NAN])];
        let svg = r.render(&None, &series, &style).unwrap();

        assert!(!svg.contains("NaN"));
        assert!(!svg.contains("inf"));
        assert!(!svg.contains("<path"));
    }
}
