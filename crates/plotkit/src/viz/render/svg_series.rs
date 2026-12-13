//! Series rendering methods for SvgRenderer.

use crate::viz::axis::{fraction, is_constant_range, nice_ticks, TickInfo};
use crate::viz::series_data::DataSeries;
use crate::viz::style::{ChartStyle, Color};

use super::svg::{box_stats, viridis, SharedAxes, SvgRenderer};

impl SvgRenderer {
    pub(crate) fn render_line(
        &mut self,
        x: &[f64],
        y: &[f64],
        color: &Color,
        width: f64,
        axes: &SharedAxes,
    ) {
        if x.is_empty() || y.is_empty() {
            return;
        }

        let mut path = String::new();
        let mut pen_down = false;
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            // A non-finite point breaks the line: the next point starts a new sub-path.
            if !xi.is_finite() || !yi.is_finite() {
                pen_down = false;
                continue;
            }
            let px = self.map_x(xi, axes.x.min, axes.x.max);
            let py = self.map_y(yi, axes.y.min, axes.y.max);
            if pen_down {
                path.push_str(&format!(" L{:.1},{:.1}", px, py));
            } else {
                if !path.is_empty() {
                    path.push(' ');
                }
                path.push_str(&format!("M{:.1},{:.1}", px, py));
            }
            pen_down = true;
        }
        if path.is_empty() {
            return;
        }
        self.elements.push(format!(
            r#"<path d="{}" fill="none" stroke="{}" stroke-width="{}" />"#,
            path,
            color.to_hex(),
            width
        ));
    }

    /// Draw bar series number `slot` of the group. The bars of all series at one
    /// position are side by side, and they share one y axis (#1659).
    pub(crate) fn render_bar(
        &mut self,
        labels: &[String],
        values: &[f64],
        color: &Color,
        opacity: f64,
        style: &ChartStyle,
        group: &BarGroup,
        slot: usize,
    ) {
        let y_ticks = &group.y;
        let zero_y = self.map_y(0.0, y_ticks.min, y_ticks.max);
        let position_w = self.plot_width() / group.positions as f64;
        let group_w = position_w * 0.7;
        let bar_width = group_w / group.series as f64;
        let left = self.margin.left + position_w * 0.15;

        if slot == 0 {
            for &tick in &y_ticks.ticks {
                let py = self.map_y(tick, y_ticks.min, y_ticks.max);
                if style.show_grid {
                    self.line(
                        self.margin.left,
                        py,
                        self.margin.left + self.plot_width(),
                        py,
                        &style.grid_color.to_hex(),
                        1.0,
                    );
                }
                self.text(
                    self.margin.left - 5.0,
                    py + 4.0,
                    &y_ticks.label(tick),
                    &style.text_color.to_hex(),
                    style.font_size,
                    "end",
                );
            }
            for (i, label) in group.labels.iter().enumerate() {
                self.text(
                    left + i as f64 * position_w + group_w / 2.0,
                    self.margin.top + self.plot_height() + 15.0,
                    label,
                    &style.text_color.to_hex(),
                    style.font_size * 0.9,
                    "middle",
                );
            }
        }

        for (i, (_, &val)) in labels.iter().zip(values.iter()).enumerate() {
            let bx = left + i as f64 * position_w + slot as f64 * bar_width;
            // A bar grows from the zero line: up for a positive value, down for a negative one.
            if val.is_finite() {
                let vy = self.map_y(val, y_ticks.min, y_ticks.max);
                let by = zero_y.min(vy);
                let bar_h = (zero_y - vy).abs();
                self.rect(bx, by, bar_width, bar_h, &color.to_hex(), opacity);
            }
        }

        self.line(
            self.margin.left,
            zero_y,
            self.margin.left + self.plot_width(),
            zero_y,
            &style.axis_color.to_hex(),
            1.0,
        );
    }

    pub(crate) fn render_scatter(
        &mut self,
        x: &[f64],
        y: &[f64],
        color: &Color,
        radius: f64,
        opacity: f64,
        axes: &SharedAxes,
    ) {
        if x.is_empty() {
            return;
        }

        for (&xi, &yi) in x.iter().zip(y.iter()) {
            if !xi.is_finite() || !yi.is_finite() {
                continue;
            }
            let px = self.map_x(xi, axes.x.min, axes.x.max);
            let py = self.map_y(yi, axes.y.min, axes.y.max);
            self.data_circle((px, py), radius, &color.to_hex(), opacity, (xi, yi));
        }
    }

    /// Draw the bars of one histogram on the axes that all histograms share.
    pub(crate) fn render_histogram(
        &mut self,
        data: &[f64],
        bins: usize,
        color: &Color,
        opacity: f64,
        axes: &SharedAxes,
    ) {
        let Some(Bins {
            counts,
            min: first_edge,
            width: bin_width,
            ..
        }) = histogram_layout(data, bins)
        else {
            return;
        };
        let (x_ticks, y_ticks) = (&axes.x, &axes.y);

        for (i, &count) in counts.iter().enumerate() {
            // Each bin edge goes through the drawn axis, so that a bar
            // covers its true value range.
            let lo = first_edge + i as f64 * bin_width;
            let bx = self.map_x(lo, x_ticks.min, x_ticks.max);
            let hi = (lo + bin_width).min(x_ticks.max);
            let bar_w = self.map_x(hi, x_ticks.min, x_ticks.max) - bx;
            let bar_h = count as f64 / (y_ticks.max - y_ticks.min) * self.plot_height();
            let by = self.margin.top + self.plot_height() - bar_h;
            // The gap between two bars is 1 pixel, and at most a tenth of a
            // bar, so that a narrow bar keeps a positive width.
            let gap = (bar_w * 0.1).min(1.0);
            self.rect(bx, by, bar_w - gap, bar_h, &color.to_hex(), opacity);
        }
    }

    pub(crate) fn render_box_plot(
        &mut self,
        groups: &[Vec<f64>],
        labels: &[String],
        color: &Color,
        style: &ChartStyle,
    ) {
        let groups = finite_groups(groups);
        let Some(y_ticks) = box_y_ticks(&groups) else {
            return;
        };
        let groups = groups.as_slice();
        let stats: Vec<_> = groups.iter().map(|g| box_stats(g)).collect();

        for &tick in &y_ticks.ticks {
            let py = self.map_y(tick, y_ticks.min, y_ticks.max);
            if style.show_grid {
                self.line(
                    self.margin.left,
                    py,
                    self.margin.left + self.plot_width(),
                    py,
                    &style.grid_color.to_hex(),
                    1.0,
                );
            }
            self.text(
                self.margin.left - 5.0,
                py + 4.0,
                &y_ticks.label(tick),
                &style.text_color.to_hex(),
                style.font_size,
                "end",
            );
        }

        let group_w = self.plot_width() / groups.len() as f64;
        let box_w = group_w * 0.5;

        for (i, s) in stats.iter().enumerate() {
            // A group with no label gets an empty label.
            let label = labels.get(i).map_or("", String::as_str);
            let cx = self.margin.left + (i as f64 + 0.5) * group_w;
            if groups[i].is_empty() {
                self.text(
                    cx,
                    self.margin.top + self.plot_height() + 15.0,
                    label,
                    &style.text_color.to_hex(),
                    style.font_size * 0.9,
                    "middle",
                );
                continue;
            }
            let bx = cx - box_w / 2.0;

            let y_q1 = self.map_y(s.q1, y_ticks.min, y_ticks.max);
            let y_q3 = self.map_y(s.q3, y_ticks.min, y_ticks.max);
            let y_med = self.map_y(s.median, y_ticks.min, y_ticks.max);
            let y_wl = self.map_y(s.whisker_low, y_ticks.min, y_ticks.max);
            let y_wh = self.map_y(s.whisker_high, y_ticks.min, y_ticks.max);

            // Box fill
            self.rect(bx, y_q3, box_w, y_q1 - y_q3, &color.to_hex(), 0.3);
            // Box outline
            self.elements.push(format!(
                r#"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="none" stroke="{}" stroke-width="1.5" />"#,
                bx, y_q3, box_w, y_q1 - y_q3, color.to_hex()
            ));

            // Median line
            self.line(bx, y_med, bx + box_w, y_med, &color.to_hex(), 2.0);
            // Whiskers
            self.line(cx, y_q3, cx, y_wh, &color.to_hex(), 1.5);
            self.line(cx, y_q1, cx, y_wl, &color.to_hex(), 1.5);
            self.line(
                cx - box_w * 0.3,
                y_wh,
                cx + box_w * 0.3,
                y_wh,
                &color.to_hex(),
                1.5,
            );
            self.line(
                cx - box_w * 0.3,
                y_wl,
                cx + box_w * 0.3,
                y_wl,
                &color.to_hex(),
                1.5,
            );

            // Label
            self.text(
                cx,
                self.margin.top + self.plot_height() + 15.0,
                label,
                &style.text_color.to_hex(),
                style.font_size * 0.9,
                "middle",
            );
        }
    }

    pub(crate) fn render_heatmap(
        &mut self,
        data: &[Vec<f64>],
        x_labels: &Option<Vec<String>>,
        y_labels: &Option<Vec<String>>,
        style: &ChartStyle,
    ) {
        if data.is_empty() {
            return;
        }
        let n_rows = data.len();
        // Rows may differ in length. The grid is as wide as the longest row.
        let n_cols = data.iter().map(Vec::len).max().unwrap_or(0);
        if n_cols == 0 {
            return;
        }

        // The colour scale uses finite values only.
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        for &v in data.iter().flatten().filter(|v| v.is_finite()) {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }

        let cell_w = self.plot_width() / n_cols as f64;
        let cell_h = self.plot_height() / n_rows as f64;

        for (i, row) in data.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                // A non-finite cell is missing: it has no fill.
                if !val.is_finite() {
                    continue;
                }
                let color = viridis(fraction(val, vmin, vmax));
                let cx = self.margin.left + j as f64 * cell_w;
                let cy = self.margin.top + i as f64 * cell_h;
                // A size below 0.05 rounds to 0.0, so a very small cell is 0.1.
                self.rect(
                    cx,
                    cy,
                    cell_w.max(0.1),
                    cell_h.max(0.1),
                    &color.to_hex(),
                    1.0,
                );
            }
        }

        if let Some(labels) = x_labels {
            for (j, label) in labels.iter().enumerate() {
                self.text(
                    self.margin.left + (j as f64 + 0.5) * cell_w,
                    self.margin.top + self.plot_height() + 15.0,
                    label,
                    &style.text_color.to_hex(),
                    style.font_size * 0.8,
                    "middle",
                );
            }
        }

        if let Some(labels) = y_labels {
            for (i, label) in labels.iter().enumerate() {
                self.text(
                    self.margin.left - 5.0,
                    self.margin.top + (i as f64 + 0.5) * cell_h + 4.0,
                    label,
                    &style.text_color.to_hex(),
                    style.font_size * 0.8,
                    "end",
                );
            }
        }
    }

    pub(crate) fn render_area(
        &mut self,
        x: &[f64],
        y: &[f64],
        color: &Color,
        width: f64,
        axes: &SharedAxes,
    ) {
        if x.is_empty() || y.is_empty() {
            return;
        }

        // Only the finite points form the area; a non-finite point is left out.
        let pts: Vec<(f64, f64)> = x
            .iter()
            .zip(y.iter())
            .filter(|(xi, yi)| xi.is_finite() && yi.is_finite())
            .map(|(&xi, &yi)| (xi, yi))
            .collect();
        if pts.is_empty() {
            return;
        }

        let mut path = String::new();
        let baseline_y = self.map_y(axes.y.min.max(0.0), axes.y.min, axes.y.max);
        let first_px = self.map_x(pts[0].0, axes.x.min, axes.x.max);
        path.push_str(&format!("M{:.1},{:.1}", first_px, baseline_y));
        for &(xi, yi) in &pts {
            let px = self.map_x(xi, axes.x.min, axes.x.max);
            let py = self.map_y(yi, axes.y.min, axes.y.max);
            path.push_str(&format!(" L{:.1},{:.1}", px, py));
        }
        let last_px = self.map_x(pts[pts.len() - 1].0, axes.x.min, axes.x.max);
        path.push_str(&format!(" L{:.1},{:.1} Z", last_px, baseline_y));

        self.elements.push(format!(
            r#"<path d="{}" fill="{}" opacity="0.3" stroke="{}" stroke-width="{}" />"#,
            path,
            color.to_hex(),
            color.to_hex(),
            width
        ));
    }

    pub(crate) fn render_pie(&mut self, labels: &[String], values: &[f64], style: &ChartStyle) {
        let values = &slice_values(values);
        if values.is_empty() {
            return;
        }
        let total: f64 = values.iter().sum();
        if total <= 0.0 {
            return;
        }
        let cx = self.width / 2.0;
        let cy = self.height / 2.0;
        let r = (self.plot_width().min(self.plot_height()) / 2.0) * 0.8;
        let palette = style.series_palette();

        let mut start_angle: f64 = -std::f64::consts::FRAC_PI_2;
        for (i, &val) in values.iter().enumerate() {
            let sweep = 2.0 * std::f64::consts::PI * val / total;
            let end_angle = start_angle + sweep;
            if sweep <= 0.0 {
                continue;
            }
            let color = &palette[i % palette.len()];

            if sweep >= FULL_TURN - 1e-9 {
                // One slice has all the total. An arc from a point to itself draws nothing.
                self.elements.push(format!(
                    r##"<circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="{}" stroke="#ffffff" stroke-width="1" />"##,
                    cx, cy, r, color.to_hex()
                ));
                if let Some(label) = labels.get(i) {
                    self.text(
                        cx,
                        cy + 4.0,
                        label,
                        &style.text_color.to_hex(),
                        style.font_size * 0.85,
                        "middle",
                    );
                }
                break;
            }

            let x1 = cx + r * start_angle.cos();
            let y1 = cy + r * start_angle.sin();
            let arc = arc_commands((cx, cy), r, start_angle, end_angle);

            self.elements.push(format!(
                r##"<path d="M{:.1},{:.1} L{:.1},{:.1} {} Z" fill="{}" stroke="#ffffff" stroke-width="1" />"##,
                cx, cy, x1, y1, arc, color.to_hex()
            ));

            let mid = start_angle + sweep / 2.0;
            let lx = cx + r * 0.65 * mid.cos();
            let ly = cy + r * 0.65 * mid.sin();
            if i < labels.len() {
                self.text(
                    lx,
                    ly + 4.0,
                    &labels[i],
                    &style.text_color.to_hex(),
                    style.font_size * 0.85,
                    "middle",
                );
            }

            start_angle = end_angle;
        }
    }

    pub(crate) fn render_stacked_bar(
        &mut self,
        labels: &[String],
        datasets: &[(String, Vec<f64>)],
        style: &ChartStyle,
    ) {
        if labels.is_empty() || datasets.is_empty() {
            return;
        }

        let n = labels.len();
        let y_ticks = stacked_y_ticks(n, datasets);

        // Draw y-axis ticks
        for &tick in &y_ticks.ticks {
            let py = self.map_y(tick, y_ticks.min, y_ticks.max);
            if style.show_grid {
                self.line(
                    self.margin.left,
                    py,
                    self.margin.left + self.plot_width(),
                    py,
                    &style.grid_color.to_hex(),
                    1.0,
                );
            }
            self.text(
                self.margin.left - 5.0,
                py + 4.0,
                &y_ticks.label(tick),
                &style.text_color.to_hex(),
                style.font_size,
                "end",
            );
        }

        let palette = style.series_palette();
        let bar_width = self.plot_width() / n as f64 * 0.7;
        let gap = self.plot_width() / n as f64 * 0.15;

        for (i, label) in labels.iter().enumerate().take(n) {
            let bx = self.margin.left + gap + i as f64 * (bar_width + 2.0 * gap);
            let mut cumulative = 0.0_f64;

            for (di, (_, vals)) in datasets.iter().enumerate() {
                let val = vals.get(i).copied().unwrap_or(0.0);
                if !val.is_finite() || val <= 0.0 {
                    continue;
                }
                let y_bottom = cumulative;
                cumulative = (cumulative + val).min(f64::MAX);
                let y_top = cumulative;

                let py_bottom = self.map_y(y_bottom, y_ticks.min, y_ticks.max);
                let py_top = self.map_y(y_top, y_ticks.min, y_ticks.max);
                let bar_h = py_bottom - py_top;

                let color = &palette[di % palette.len()];
                self.rect(bx, py_top, bar_width, bar_h, &color.to_hex(), 0.85);
            }

            // Label
            self.text(
                bx + bar_width / 2.0,
                self.margin.top + self.plot_height() + 15.0,
                label,
                &style.text_color.to_hex(),
                style.font_size * 0.9,
                "middle",
            );
        }
    }

    pub(crate) fn render_violin(
        &mut self,
        groups: &[Vec<f64>],
        labels: &[String],
        style: &ChartStyle,
    ) {
        let groups = finite_groups(groups);
        let groups = groups.as_slice();
        let Some(y_ticks) = violin_y_ticks(groups) else {
            return;
        };

        // Draw y-axis ticks
        for &tick in &y_ticks.ticks {
            let py = self.map_y(tick, y_ticks.min, y_ticks.max);
            if style.show_grid {
                self.line(
                    self.margin.left,
                    py,
                    self.margin.left + self.plot_width(),
                    py,
                    &style.grid_color.to_hex(),
                    1.0,
                );
            }
            self.text(
                self.margin.left - 5.0,
                py + 4.0,
                &y_ticks.label(tick),
                &style.text_color.to_hex(),
                style.font_size,
                "end",
            );
        }

        let palette = style.series_palette();
        let group_w = self.plot_width() / groups.len() as f64;
        let half_w = group_w * 0.4; // max half-width for the violin shape

        for (gi, group) in groups.iter().enumerate() {
            let cx = self.margin.left + (gi as f64 + 0.5) * group_w;
            if group.is_empty() {
                if gi < labels.len() {
                    self.text(
                        cx,
                        self.margin.top + self.plot_height() + 15.0,
                        &labels[gi],
                        &style.text_color.to_hex(),
                        style.font_size * 0.9,
                        "middle",
                    );
                }
                continue;
            }
            let color = &palette[gi % palette.len()];

            // The kernel density estimate runs over the range of the group, as in
            // Matplotlib, so a narrow violin has all its points (#1707). It
            // runs in parts of the axis, so no square overflows.
            let parts: Vec<f64> = group
                .iter()
                .map(|&v| fraction(v, y_ticks.min, y_ticks.max))
                .collect();
            let low = parts.iter().copied().fold(f64::INFINITY, f64::min);
            let high = parts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if is_constant_range(low, high) {
                // No spread: draw one horizontal line at the group value.
                let mean = parts.iter().sum::<f64>() / parts.len() as f64;
                let py = self.map_y(mean, 0.0, 1.0);
                self.line(cx - half_w, py, cx + half_w, py, &color.to_hex(), 2.0);
            } else {
                // Build mirrored path
                let density = kernel_density(&parts, low, high, VIOLIN_POINTS);
                let max_density = density.iter().copied().fold(0.0_f64, f64::max);
                let n_pts = density.len();
                let mut right_points = Vec::with_capacity(n_pts);
                let mut left_points = Vec::with_capacity(n_pts);

                for (i, &d) in density.iter().enumerate() {
                    let t = i as f64 / (n_pts - 1) as f64;
                    let py = self.map_y(low + t * (high - low), 0.0, 1.0);
                    let dx = d / max_density * half_w;
                    right_points.push((cx + dx, py));
                    left_points.push((cx - dx, py));
                }

                // Build SVG path: right side top-to-bottom, then left side bottom-to-top
                let mut path = String::new();
                for (i, &(px, py)) in right_points.iter().enumerate() {
                    if i == 0 {
                        path.push_str(&format!("M{:.1},{:.1}", px, py));
                    } else {
                        path.push_str(&format!(" L{:.1},{:.1}", px, py));
                    }
                }
                for &(px, py) in left_points.iter().rev() {
                    path.push_str(&format!(" L{:.1},{:.1}", px, py));
                }
                path.push_str(" Z");

                self.elements.push(format!(
                    r#"<path d="{}" fill="{}" opacity="0.6" stroke="{}" stroke-width="1" />"#,
                    path,
                    color.to_hex(),
                    color.to_hex()
                ));
            }

            // Label
            if gi < labels.len() {
                self.text(
                    cx,
                    self.margin.top + self.plot_height() + 15.0,
                    &labels[gi],
                    &style.text_color.to_hex(),
                    style.font_size * 0.9,
                    "middle",
                );
            }
        }
    }
}

/// The number of points of the outline of a violin, as in Matplotlib.
const VIOLIN_POINTS: usize = 100;

/// Gaussian kernel density estimation at evenly spaced points.
fn kernel_density(data: &[f64], min_val: f64, max_val: f64, n_points: usize) -> Vec<f64> {
    let n = data.len() as f64;
    if n < 1.0 {
        return vec![0.0; n_points];
    }

    // Silverman's rule of thumb for bandwidth
    let mean = data.iter().sum::<f64>() / n;
    let variance = data.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n;
    // Equal values have no spread, only a rounding error of the mean. The
    // bandwidth is then a small part of the axis.
    let std_dev = match variance.sqrt() {
        s if s <= f64::EPSILON * mean.abs() => 1e-10 * (max_val - min_val),
        s => s,
    };
    let bandwidth = 1.06 * std_dev * n.powf(-0.2);

    let mut density = Vec::with_capacity(n_points);
    for i in 0..n_points {
        let t = i as f64 / (n_points - 1) as f64;
        let x = min_val + t * (max_val - min_val);

        let sum: f64 = data
            .iter()
            .map(|&xi| {
                let u = (x - xi) / bandwidth;
                (-0.5 * u * u).exp() / (2.0 * std::f64::consts::PI).sqrt()
            })
            .sum();

        density.push(sum / (n * bandwidth));
    }
    density
}

/// A slice that leaves less than this angle of the circle, in radians, has its
/// arcs drawn in two halves.
const NARROW_GAP: f64 = 0.1;

/// The arc commands of a path from `from` to `to`, on the circle of radius `r`.
/// The angles are in radians, and `to` below `from` goes the other way.
///
/// The ends of an arc over almost the full circle round to points that are very
/// close or equal, and then the arc is at a wrong place or draws nothing. So
/// such an arc is two halves (#1707).
pub(crate) fn arc_commands((cx, cy): (f64, f64), r: f64, from: f64, to: f64) -> String {
    let sweep = (to - from).abs();
    let clockwise = u8::from(to > from);
    let arc = |angle: f64, large_arc: bool| {
        format!(
            "A{:.1},{:.1} 0 {} {} {:.1},{:.1}",
            r,
            r,
            u8::from(large_arc),
            clockwise,
            cx + r * angle.cos(),
            cy + r * angle.sin()
        )
    };
    if sweep > FULL_TURN - NARROW_GAP {
        format!("{} {}", arc((from + to) / 2.0, false), arc(to, false))
    } else {
        arc(to, sweep > std::f64::consts::PI)
    }
}

/// One full turn in radians.
pub(crate) const FULL_TURN: f64 = 2.0 * std::f64::consts::PI;

/// Slice sizes of a pie or donut. A negative or non-finite value is not a
/// slice size. It becomes 0, so the chart draws no slice for it. The sizes are
/// divided by the largest size, so their sum is finite for any finite input.
pub(crate) fn slice_values(values: &[f64]) -> Vec<f64> {
    let sizes: Vec<f64> = values
        .iter()
        .map(|&v| if v.is_finite() && v > 0.0 { v } else { 0.0 })
        .collect();
    let max = sizes.iter().copied().fold(0.0, f64::max);
    if max > 0.0 {
        sizes.iter().map(|v| v / max).collect()
    } else {
        sizes
    }
}

/// What the bar series of one chart share.
pub(crate) struct BarGroup {
    /// The y axis. It spans zero and the finite values, so a negative bar fits.
    pub(crate) y: TickInfo,
    /// Number of bar series with a label.
    series: usize,
    /// Number of bar positions: the length of the longest label list.
    pub(crate) positions: usize,
    /// The label of each position, from the first series that has one.
    labels: Vec<String>,
}

/// Collect the bar series of a chart. Returns `None` when no bar series has a label.
pub(crate) fn bar_group(series: &[DataSeries]) -> Option<BarGroup> {
    let (mut y_min, mut y_max) = (0.0_f64, 0.0_f64);
    let mut count = 0;
    let mut names: Vec<String> = Vec::new();
    for s in series {
        let DataSeries::Bar { labels, values, .. } = s else {
            continue;
        };
        if labels.is_empty() {
            continue;
        }
        count += 1;
        names.extend(labels.iter().skip(names.len()).cloned());
        for &v in values.iter().filter(|v| v.is_finite()) {
            y_min = y_min.min(v);
            y_max = y_max.max(v);
        }
    }
    (count > 0).then(|| BarGroup {
        y: nice_ticks(y_min, y_max, 5),
        series: count,
        positions: names.len(),
        labels: names,
    })
}

/// Y ticks of a stacked bar chart with `n` stacks: from 0 to the highest stack.
pub(crate) fn stacked_y_ticks(n: usize, datasets: &[(String, Vec<f64>)]) -> TickInfo {
    let mut max_total = 0.0_f64;
    for i in 0..n {
        let total: f64 = datasets
            .iter()
            .map(|(_, vals)| vals.get(i).copied().unwrap_or(0.0))
            .filter(|v| v.is_finite() && *v > 0.0)
            .sum();
        // A sum above the `f64` limit ends at the limit.
        max_total = max_total.max(total.min(f64::MAX));
    }
    nice_ticks(0.0, max_total, 5)
}

/// Y ticks of a violin plot over the finite values of all groups.
/// Returns `None` when every group is empty.
pub(crate) fn violin_y_ticks(groups: &[Vec<f64>]) -> Option<TickInfo> {
    let mut all_min = f64::INFINITY;
    let mut all_max = f64::NEG_INFINITY;
    for &v in groups.iter().flatten() {
        all_min = all_min.min(v);
        all_max = all_max.max(v);
    }
    if all_min > all_max {
        return None;
    }
    if is_constant_range(all_min, all_max) {
        all_min -= 1.0;
        all_max += 1.0;
    }
    Some(nice_ticks(all_min, all_max, 5))
}

/// The bins of one histogram.
#[derive(Debug)]
pub(crate) struct Bins {
    counts: Vec<usize>,
    /// The first edge.
    min: f64,
    /// The last edge.
    max: f64,
    width: f64,
}

/// The axes that all histograms of a chart share. Returns `None` when no
/// histogram can be drawn.
pub(crate) fn histogram_axes(series: &[DataSeries]) -> Option<SharedAxes> {
    let all: Vec<Bins> = series
        .iter()
        .filter_map(|s| match s {
            DataSeries::Histogram { data, bins, .. } => histogram_layout(data, *bins),
            _ => None,
        })
        .collect();
    if all.is_empty() {
        return None;
    }
    let min = all.iter().map(|b| b.min).fold(f64::INFINITY, f64::min);
    let max = all.iter().map(|b| b.max).fold(f64::NEG_INFINITY, f64::max);
    let count = all.iter().flat_map(|b| &b.counts).copied().max();
    Some(SharedAxes {
        x: nice_ticks(min, max, 5),
        y: nice_ticks(0.0, count.unwrap_or(1) as f64, 5),
    })
}

/// The bins of a histogram. Non-finite values have no bin. Returns `None` when
/// nothing can be drawn.
pub(crate) fn histogram_layout(data: &[f64], bins: usize) -> Option<Bins> {
    let data: Vec<f64> = data.iter().copied().filter(|v| v.is_finite()).collect();
    if data.is_empty() || bins == 0 {
        return None;
    }
    let mut min_val = data.iter().copied().fold(f64::INFINITY, f64::min);
    let mut max_val = data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if is_constant_range(min_val, max_val) {
        // Equal values get a range around the value, as in NumPy. A large value
        // gets a larger range, because 0.5 does not change it (#1659).
        let pad = 0.5_f64.max(max_val.abs() * 1e-12);
        min_val -= pad;
        max_val += pad;
    }
    // A range that overflows f64 has no finite bin width.
    if !(max_val - min_val).is_finite() {
        return None;
    }
    let bin_width = (max_val - min_val) / bins as f64;
    let mut counts = vec![0usize; bins];
    for &val in &data {
        let mut idx = (((val - min_val) / bin_width).floor() as usize).min(bins - 1);
        // The division can round across an edge. The drawn edges decide, as in NumPy.
        if idx > 0 && val < min_val + idx as f64 * bin_width {
            idx -= 1;
        } else if idx + 1 < bins && val >= min_val + (idx + 1) as f64 * bin_width {
            idx += 1;
        }
        counts[idx] += 1;
    }
    Some(Bins {
        counts,
        min: min_val,
        max: max_val,
        width: bin_width,
    })
}

/// The groups of a box plot without non-finite values, which have no place in the statistics.
pub(crate) fn finite_groups(groups: &[Vec<f64>]) -> Vec<Vec<f64>> {
    groups
        .iter()
        .map(|g| g.iter().copied().filter(|v| v.is_finite()).collect())
        .collect()
}

/// Y ticks of a box plot over the whiskers of the non-empty groups.
/// Returns `None` when every group is empty.
pub(crate) fn box_y_ticks(groups: &[Vec<f64>]) -> Option<TickInfo> {
    let mut all_min = f64::INFINITY;
    let mut all_max = f64::NEG_INFINITY;
    for g in groups.iter().filter(|g| !g.is_empty()) {
        let s = box_stats(g);
        all_min = all_min.min(s.whisker_low);
        all_max = all_max.max(s.whisker_high);
    }
    if all_min > all_max {
        return None;
    }
    Some(nice_ticks(all_min, all_max, 5))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kernel_density_basic() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let density = kernel_density(&data, 0.0, 6.0, 20);
        assert_eq!(density.len(), 20);
        // Density should be positive in range
        assert!(density.iter().any(|&d| d > 0.0));
    }

    #[test]
    fn test_kernel_density_empty() {
        let density = kernel_density(&[], 0.0, 10.0, 10);
        assert!(density.iter().all(|&d| d == 0.0));
    }

    #[test]
    fn test_kernel_density_peak() {
        let data = vec![5.0, 5.0, 5.0, 5.0, 5.0];
        let density = kernel_density(&data, 0.0, 10.0, 21);
        // Peak should be near the middle (at x=5)
        let mid_idx = 10;
        let peak_idx = density
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .unwrap()
            .0;
        assert!((peak_idx as i32 - mid_idx).unsigned_abs() <= 1);
    }

    fn render_series(series: crate::viz::series_data::DataSeries) -> String {
        let style = ChartStyle::default();
        let mut r = SvgRenderer::new(400.0, 300.0);
        r.render(&None, &[series], &style).unwrap()
    }

    #[test]
    fn a_line_with_a_tiny_range_is_not_flat() {
        let svg = render_series(crate::viz::series_data::DataSeries::line(
            vec![1.0, 2.0, 3.0],
            vec![1e-16, 5e-16, 9e-16],
        ));
        let d = svg
            .split("<path d=\"")
            .nth(1)
            .and_then(|rest| rest.split('"').next())
            .unwrap();
        let mut ys: Vec<&str> = d
            .split(['M', 'L', ' '])
            .filter_map(|p| p.split(',').nth(1))
            .collect();
        assert_eq!(ys.len(), 3, "{d}");
        ys.sort();
        ys.dedup();
        assert_eq!(ys.len(), 3, "{d}");
    }

    // matplotlib.cbook.boxplot_stats([0, 0, 0, 1]): q1 0, med 0, q3 0.25,
    // whislo 0, whishi 0.25.
    #[test]
    fn a_box_never_leaves_the_axis() {
        let s = box_stats(&[0.0, 0.0, 0.0, 1.0]);
        assert_eq!((s.whisker_low, s.q3, s.whisker_high), (0.0, 0.25, 0.25));
        let s = box_stats(&[1.0, 1.0, 1.0, 0.0]);
        assert_eq!((s.whisker_low, s.q1, s.whisker_high), (0.75, 0.75, 1.0));
        let y = box_y_ticks(&[vec![0.0, 0.0, 0.0, 1.0]]).unwrap();
        assert!(y.min <= 0.0 && y.max >= 0.25, "{y:?}");
    }

    #[test]
    fn a_histogram_whose_range_overflows_draws_no_nan() {
        assert!(histogram_layout(&[-1e308, 1e308], 2).is_none());
        let svg = render_series(crate::viz::series_data::DataSeries::histogram(
            vec![-1e308, 1e308],
            2,
        ));
        assert!(!svg.contains("NaN"), "{svg}");
    }

    #[test]
    fn a_histogram_with_a_tiny_range_draws_bars() {
        assert!(histogram_layout(&[1e-17, 2e-17, 3e-17], 3).is_some());
        // Equal values are in the middle bin, as in NumPy.
        for v in [2e-17, 4.0, -1e300, 1e17] {
            let layout = histogram_layout(&[v, v], 3).unwrap();
            assert_eq!(layout.counts, [0, 2, 0], "{layout:?}");
        }
        let svg = render_series(crate::viz::series_data::DataSeries::histogram(
            vec![1e-17, 2e-17, 3e-17],
            3,
        ));
        assert!(svg.matches("<rect").count() > 3, "{svg}");
    }

    #[test]
    fn a_histogram_value_on_an_edge_is_in_the_bin_that_starts_there() {
        // numpy.histogram([4.2, 3.8, 5.0, 4.5, 3.8, 4.1], 4)
        let layout = histogram_layout(&[4.2, 3.8, 5.0, 4.5, 3.8, 4.1], 4).unwrap();
        assert_eq!(layout.counts, [2, 2, 1, 1]);
        // numpy.histogram([0.1, 0.3, 0.5], 6): 0.3 is one step below the edge 3
        let layout = histogram_layout(&[0.1, 0.3, 0.5], 6).unwrap();
        assert_eq!(layout.counts, [1, 0, 1, 0, 0, 1]);
    }

    #[test]
    fn a_histogram_without_data_or_bins_has_no_layout() {
        assert!(histogram_layout(&[], 4).is_none());
        assert!(histogram_layout(&[f64::NAN], 4).is_none());
        assert!(histogram_layout(&[1.0, 2.0], 0).is_none());
    }

    #[test]
    fn histogram_bars_line_up_with_the_axis_ticks() {
        let svg = render_series(crate::viz::series_data::DataSeries::histogram(
            vec![0.5, 9.7],
            2,
        ));
        let r = SvgRenderer::new(400.0, 300.0);
        let x0 = r.map_x(0.5, 0.0, 10.0);
        let x_mid = r.map_x(5.1, 0.0, 10.0);
        let x1 = r.map_x(9.7, 0.0, 10.0);
        let gap = ((x_mid - x0) * 0.1).min(1.0);
        for x in [x0, x_mid] {
            assert!(svg.contains(&format!("<rect x=\"{x:.1}\" ")), "{x} {svg}");
        }
        let w2 = x1 - x_mid - gap;
        assert!(svg.contains(&format!("width=\"{w2:.1}\"")), "{w2} {svg}");
    }

    #[test]
    fn a_histogram_with_more_bins_than_pixels_draws_bars_of_positive_width() {
        let data: Vec<f64> = (0..5000).map(f64::from).collect();
        let svg = render_series(crate::viz::series_data::DataSeries::histogram(data, 1000));
        assert!(!svg.contains("width=\"-"), "{svg}");
    }

    #[test]
    fn test_pie_huge_values_draw_every_slice() {
        use crate::viz::series_data::DataSeries;
        let svg = render_series(DataSeries::pie(
            vec!["a".to_string(), "b".to_string()],
            vec![f64::MAX, f64::MAX],
        ));
        assert_eq!(svg.matches(r#"<path d="M"#).count(), 2);
        assert!(!svg.contains("NaN"));
    }

    #[test]
    fn test_box_plot_empty_group() {
        use crate::viz::series_data::DataSeries;
        let series = DataSeries::box_plot(
            vec![vec![1.0, 2.0, 3.0], vec![]],
            vec!["a".to_string(), "b".to_string()],
        );
        let svg = render_series(series);
        assert!(svg.contains(r#"text-anchor="middle" font-family="sans-serif">b</text>"#));
        assert!(!svg.contains("NaN"));
    }

    #[test]
    fn test_box_plot_missing_labels_still_draw_every_box() {
        use crate::viz::series_data::DataSeries;
        let groups = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
        let outlines = r#"fill="none" stroke="#;
        let none = render_series(DataSeries::box_plot(groups.clone(), vec![]));
        let with_labels = render_series(DataSeries::box_plot(
            groups.clone(),
            vec!["a".to_string(), "b".to_string()],
        ));
        let one = render_series(DataSeries::box_plot(groups, vec!["a".to_string()]));
        let boxes = with_labels.matches(outlines).count();
        assert!(boxes >= 2);
        assert_eq!(none.matches(outlines).count(), boxes);
        assert_eq!(one.matches(outlines).count(), boxes);
    }

    #[test]
    fn test_box_plot_all_empty() {
        use crate::viz::series_data::DataSeries;
        let series =
            DataSeries::box_plot(vec![vec![], vec![]], vec!["a".to_string(), "b".to_string()]);
        let svg = render_series(series);
        assert!(svg.contains("<svg"));
        assert!(!svg.contains("NaN"));
    }

    #[test]
    fn test_violin_empty_group() {
        use crate::viz::series_data::DataSeries;
        let series = DataSeries::violin(
            vec![vec![1.0, 2.0], vec![]],
            vec!["a".to_string(), "b".to_string()],
        );
        let svg = render_series(series);
        assert!(svg.contains(r#"text-anchor="middle" font-family="sans-serif">b</text>"#));
        assert!(!svg.contains("NaN"));
    }

    #[test]
    fn test_violin_all_empty() {
        use crate::viz::series_data::DataSeries;
        let series =
            DataSeries::violin(vec![vec![], vec![]], vec!["a".to_string(), "b".to_string()]);
        let svg = render_series(series);
        assert!(!svg.contains("NaN"));
    }
}
