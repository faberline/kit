//! Subplot grid — arrange multiple charts in a grid layout.
//!
//! Each cell can hold an optional `Chart` which is rendered as a sub-SVG
//! translated to the appropriate grid position.

use super::chart::Chart;
use super::error::{Result, VizError};

/// The largest number of cells that `SubplotGrid::new` accepts (10 000).
const MAX_CELLS: usize = 10_000;

/// A grid of subplots, each cell holding an optional `Chart`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SubplotGrid {
    /// Number of grid rows.
    rows: usize,
    /// Number of grid columns.
    cols: usize,
    /// Cells in row-major order. The length is `rows * cols`. An empty cell is `None`.
    charts: Vec<Option<Chart>>,
    /// Total SVG width in pixels. The default is 1000.
    pub width: f64,
    /// Total SVG height in pixels. The default is 800.
    pub height: f64,
}

impl SubplotGrid {
    /// Create a new subplot grid with the given dimensions.
    ///
    /// # Panics
    ///
    /// Panics when `rows * cols` overflows or is more than 10 000 cells.
    pub fn new(rows: usize, cols: usize) -> Self {
        let cells = rows
            .checked_mul(cols)
            .filter(|n| *n <= MAX_CELLS)
            .unwrap_or_else(|| {
                panic!("subplot grid of {rows} x {cols} cells is more than {MAX_CELLS} cells")
            });
        Self {
            rows,
            cols,
            charts: vec![None; cells],
            width: 1000.0,
            height: 800.0,
        }
    }

    /// The number of grid rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The number of grid columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The chart at a grid position (0-indexed).
    ///
    /// Returns `None` for an empty cell and for a position outside the grid.
    pub fn chart(&self, row: usize, col: usize) -> Option<&Chart> {
        if row >= self.rows || col >= self.cols {
            return None;
        }
        self.charts[row * self.cols + col].as_ref()
    }

    /// Set the overall SVG dimensions.
    pub fn size(mut self, width: f64, height: f64) -> Self {
        self.width = width;
        self.height = height;
        self
    }

    /// Place a chart at a specific grid position (0-indexed).
    ///
    /// Panics if row or col is out of bounds.
    pub fn set(&mut self, row: usize, col: usize, chart: Chart) {
        assert!(
            row < self.rows,
            "row {} out of bounds ({} rows)",
            row,
            self.rows
        );
        assert!(
            col < self.cols,
            "col {} out of bounds ({} cols)",
            col,
            self.cols
        );
        self.charts[row * self.cols + col] = Some(chart);
    }

    /// Render the entire subplot grid to a single SVG string.
    ///
    /// # Errors
    ///
    /// Returns `VizError::InvalidParameter` when the grid has no rows or no
    /// columns, when the width or height is not finite or not positive, or
    /// when a cell with a chart is too small for its padding.
    ///
    /// # Examples
    ///
    /// ```
    /// use plotkit::viz::{Chart, DataSeries, SubplotGrid};
    ///
    /// let mut grid = SubplotGrid::new(1, 2).size(800.0, 400.0);
    /// let chart = Chart::new().add_series(DataSeries::line(vec![1.0, 2.0], vec![1.0, 2.0]));
    /// grid.set(0, 0, chart);
    /// let svg = grid.to_svg().unwrap();
    /// assert!(svg.starts_with("<svg"));
    /// assert!(svg.contains("<g transform="));
    /// ```
    pub fn to_svg(&self) -> Result<String> {
        if self.rows == 0 || self.cols == 0 {
            return Err(VizError::InvalidParameter(format!(
                "grid {} x {} must have at least one row and one column",
                self.rows, self.cols
            )));
        }
        if !(self.width.is_finite()
            && self.height.is_finite()
            && self.width > 0.0
            && self.height > 0.0)
        {
            return Err(VizError::InvalidParameter(format!(
                "grid size {} x {} must be finite and positive",
                self.width, self.height
            )));
        }
        let cell_w = self.width / self.cols as f64;
        let cell_h = self.height / self.rows as f64;
        let padding = 10.0;

        let mut svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" viewBox="0 0 {} {}">"#,
            self.width, self.height, self.width, self.height
        );
        svg.push('\n');

        // White background
        svg.push_str(&format!(
            r##"  <rect x="0" y="0" width="{}" height="{}" fill="#ffffff" />"##,
            self.width, self.height
        ));
        svg.push('\n');

        for row in 0..self.rows {
            for col in 0..self.cols {
                if let Some(chart) = &self.charts[row * self.cols + col] {
                    let tx = col as f64 * cell_w + padding;
                    let ty = row as f64 * cell_h + padding;
                    let inner_w = cell_w - 2.0 * padding;
                    let inner_h = cell_h - 2.0 * padding;
                    if inner_w <= 0.0 || inner_h <= 0.0 {
                        return Err(VizError::InvalidParameter(format!(
                            "cell size {} x {} is too small for the padding of {}",
                            cell_w, cell_h, padding
                        )));
                    }

                    // Render sub-chart at cell size
                    let sub_chart = Chart {
                        title: chart.title.clone(),
                        x_label: chart.x_label.clone(),
                        y_label: chart.y_label.clone(),
                        width: inner_w,
                        height: inner_h,
                        series: chart.series.clone(),
                        style: chart.style.clone(),
                        annotations: chart.annotations.clone(),
                    };

                    // The same drawing as `Chart::to_svg`, with the axis
                    // labels and the annotations (#579).
                    let inner_svg = sub_chart.render_svg()?;

                    // Strip outer <svg> and </svg> tags to embed as a group
                    let inner_content = strip_svg_wrapper(&inner_svg);

                    svg.push_str(&format!(
                        r#"  <g transform="translate({:.1},{:.1})">"#,
                        tx, ty
                    ));
                    svg.push('\n');
                    svg.push_str(&inner_content);
                    svg.push('\n');
                    svg.push_str("  </g>\n");
                }
            }
        }

        svg.push_str("</svg>");
        Ok(svg)
    }
}

/// Strip the outer `<svg ...>` and `</svg>` tags, returning the inner content.
fn strip_svg_wrapper(svg: &str) -> String {
    let start = svg.find('>').map(|i| i + 1).unwrap_or(0);
    let end = svg.rfind("</svg>").unwrap_or(svg.len());
    svg[start..end].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::viz::series_data::DataSeries;

    #[test]
    fn test_subplot_new() {
        let grid = SubplotGrid::new(2, 3);
        assert_eq!(grid.rows, 2);
        assert_eq!(grid.cols, 3);
        assert_eq!(grid.charts.len(), 6);
        assert!(grid.charts.iter().all(|c| c.is_none()));
    }

    #[test]
    fn new_accepts_the_largest_grid() {
        let grid = SubplotGrid::new(100, 100);
        assert_eq!(grid.charts.len(), MAX_CELLS);
        assert!(SubplotGrid::new(2, 3).chart(1, 2).is_none());
    }

    #[test]
    #[should_panic(expected = "more than")]
    fn new_panics_when_the_product_overflows() {
        let _ = SubplotGrid::new(usize::MAX, 2);
    }

    #[test]
    #[should_panic(expected = "more than")]
    fn new_panics_for_a_huge_grid() {
        let _ = SubplotGrid::new(1 << 20, 1 << 20);
    }

    #[test]
    fn test_subplot_set_and_render() {
        let mut grid = SubplotGrid::new(1, 2).size(800.0, 400.0);

        let chart_a = Chart::new().title("Chart A").add_series(DataSeries::line(
            vec![1.0, 2.0, 3.0],
            vec![10.0, 20.0, 30.0],
        ));

        let chart_b = Chart::new().title("Chart B").add_series(DataSeries::bar(
            vec!["X".into(), "Y".into()],
            vec![15.0, 25.0],
        ));

        grid.set(0, 0, chart_a);
        grid.set(0, 1, chart_b);

        let svg = grid.to_svg().unwrap();
        assert!(svg.contains("<svg"));
        assert!(svg.contains("</svg>"));
        assert!(svg.contains("Chart A"));
        assert!(svg.contains("Chart B"));
        assert!(svg.contains("<g transform"));
    }

    #[test]
    fn a_cell_draws_the_axis_labels_and_annotations_of_its_chart() {
        use crate::viz::annotation::{Annotation, TextAnnotation};
        let chart = Chart::new()
            .title("Load")
            .x_label("Time (s)")
            .y_label("Requests")
            .annotate(Annotation::Text(TextAnnotation::new(2.0, 20.0, "peak")))
            .add_series(DataSeries::line(
                vec![1.0, 2.0, 3.0],
                vec![10.0, 20.0, 15.0],
            ));
        let mut grid = SubplotGrid::new(1, 2).size(800.0, 400.0);
        grid.set(0, 0, chart.clone());
        let svg = grid.to_svg().unwrap();

        for text in ["Time (s)", "Requests", "peak"] {
            assert!(svg.contains(text), "the cell must draw {text:?}");
        }
        // A cell is 400 x 400 with 10 px of padding: the chart alone at
        // 380 x 380 draws the same content (#579).
        let alone = chart.size(380.0, 380.0).to_svg().unwrap();
        assert!(svg.contains(&strip_svg_wrapper(&alone)));
    }

    #[test]
    fn test_subplot_empty_cells() {
        let mut grid = SubplotGrid::new(2, 2).size(600.0, 600.0);

        // Only fill one cell
        grid.set(
            0,
            0,
            Chart::new().add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0])),
        );

        let svg = grid.to_svg().unwrap();
        assert!(svg.contains("<svg"));
        // Only one <g transform> group expected
        let g_count = svg.matches("<g transform").count();
        assert_eq!(g_count, 1);
    }

    #[test]
    #[should_panic(expected = "row 2 out of bounds")]
    fn test_subplot_out_of_bounds_row() {
        let mut grid = SubplotGrid::new(2, 2);
        grid.set(2, 0, Chart::new());
    }

    #[test]
    #[should_panic(expected = "col 3 out of bounds")]
    fn test_subplot_out_of_bounds_col() {
        let mut grid = SubplotGrid::new(2, 2);
        grid.set(0, 3, Chart::new());
    }

    #[test]
    #[should_panic(expected = "row 0 out of bounds (0 rows)")]
    fn set_on_a_grid_without_rows_panics_with_the_bounds_message() {
        SubplotGrid::new(0, 1).set(0, 0, Chart::new());
    }

    #[test]
    fn the_accessors_read_the_grid() {
        let mut grid = SubplotGrid::new(2, 3);
        assert_eq!((grid.rows(), grid.cols()), (2, 3));
        assert!(grid.chart(1, 2).is_none());
        grid.set(1, 2, Chart::new().title("T"));
        assert!(grid.chart(1, 2).is_some());
        assert!(grid.chart(2, 0).is_none());
        assert!(grid.chart(0, 3).is_none());
    }

    #[test]
    fn a_cell_smaller_than_the_margins_is_refused() {
        let bar = || Chart::new().add_series(DataSeries::bar(vec!["a".into()], vec![1.0]));
        // 1000 / 60 = 16.7 wide: the padding leaves no room.
        let mut wide = SubplotGrid::new(1, 60);
        wide.set(0, 0, bar());
        assert!(matches!(wide.to_svg(), Err(VizError::InvalidParameter(_))));
        // 800 / 100 = 8 high.
        let mut tall = SubplotGrid::new(100, 1);
        tall.set(0, 0, bar());
        assert!(matches!(tall.to_svg(), Err(VizError::InvalidParameter(_))));
        // An empty cell draws nothing, so a small cell is no error.
        assert!(SubplotGrid::new(1, 60).to_svg().is_ok());
    }

    #[test]
    fn a_histogram_with_too_many_bins_in_a_cell_is_refused() {
        let mut grid = SubplotGrid::new(1, 1);
        grid.set(
            0,
            0,
            Chart::new().add_series(DataSeries::histogram(vec![1.0, 2.0], usize::MAX)),
        );
        assert!(matches!(grid.to_svg(), Err(VizError::InvalidParameter(_))));
    }

    #[test]
    fn a_bad_grid_size_is_refused() {
        for (w, h) in [
            (f64::NAN, 400.0),
            (400.0, f64::INFINITY),
            (0.0, 400.0),
            (400.0, -1.0),
        ] {
            let mut grid = SubplotGrid::new(1, 1).size(w, h);
            grid.set(0, 0, Chart::new());
            assert!(
                matches!(grid.to_svg(), Err(VizError::InvalidParameter(_))),
                "{w} x {h}"
            );
        }
        assert!(matches!(
            SubplotGrid::new(0, 2).to_svg(),
            Err(VizError::InvalidParameter(_))
        ));
        assert!(matches!(
            SubplotGrid::new(2, 0).to_svg(),
            Err(VizError::InvalidParameter(_))
        ));
    }

    #[test]
    fn test_subplot_size_builder() {
        let grid = SubplotGrid::new(1, 1).size(500.0, 400.0);
        assert_eq!(grid.width, 500.0);
        assert_eq!(grid.height, 400.0);
    }

    #[test]
    fn test_strip_svg_wrapper() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300">
  <rect x="0" y="0" width="400" height="300" />
</svg>"#;
        let inner = strip_svg_wrapper(svg);
        assert!(inner.contains("<rect"));
        assert!(!inner.contains("<svg"));
        assert!(!inner.contains("</svg>"));
    }
}
