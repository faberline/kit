//! Data series types for charts.

use super::style::{BarStyle, LineStyle, PointStyle};

/// A data series to be plotted on a chart.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum DataSeries {
    /// Line through `(x, y)` points.
    Line {
        /// X values.
        x: Vec<f64>,
        /// Y values. Same length as `x`.
        y: Vec<f64>,
        /// Legend label.
        label: Option<String>,
        /// Line color and width.
        style: LineStyle,
    },
    /// Vertical bars, one for each label.
    Bar {
        /// Category labels.
        labels: Vec<String>,
        /// Bar heights. Same length as `labels`.
        values: Vec<f64>,
        /// Legend label.
        label: Option<String>,
        /// Bar color and opacity.
        style: BarStyle,
    },
    /// Points drawn as circles.
    Scatter {
        /// X values.
        x: Vec<f64>,
        /// Y values. Same length as `x`.
        y: Vec<f64>,
        /// Legend label.
        label: Option<String>,
        /// Marker color, radius and opacity.
        style: PointStyle,
    },
    /// Histogram of raw values.
    Histogram {
        /// Raw values. The renderer counts them into bins.
        data: Vec<f64>,
        /// Number of bins. `to_svg` returns `VizError::InvalidParameter` for more than 10 000 bins.
        bins: usize,
        /// Legend label.
        label: Option<String>,
        /// Bar color and opacity.
        style: BarStyle,
    },
    /// Box plot with one box for each group.
    BoxPlot {
        /// One list of values for each group.
        data: Vec<Vec<f64>>,
        /// Group labels.
        labels: Vec<String>,
        /// Box color and opacity.
        style: BarStyle,
    },
    /// Color grid of a matrix. The renderer maps values to colors.
    Heatmap {
        /// Matrix in row-major order. Row 0 is drawn at the top.
        data: Vec<Vec<f64>>,
        /// Optional labels for the columns.
        x_labels: Option<Vec<String>>,
        /// Optional labels for the rows.
        y_labels: Option<Vec<String>>,
    },
    /// Pie chart with one slice for each label.
    Pie {
        /// Slice labels.
        labels: Vec<String>,
        /// Slice values. Same length as `labels`.
        values: Vec<f64>,
    },
    /// Line with the area below it filled.
    Area {
        /// X values.
        x: Vec<f64>,
        /// Y values. Same length as `x`.
        y: Vec<f64>,
        /// Legend label.
        label: Option<String>,
        /// Line color and width.
        style: LineStyle,
    },
    /// Stacked vertical bars.
    StackedBar {
        /// Category labels, one for each stack.
        labels: Vec<String>,
        /// Named datasets as `(name, values)`. Each `values` has one entry for each label.
        datasets: Vec<(String, Vec<f64>)>,
    },
    /// Violin plot with one violin for each group.
    Violin {
        /// One list of values for each group.
        data: Vec<Vec<f64>>,
        /// Group labels.
        labels: Vec<String>,
    },
    /// Polar/Radar chart: each dataset is a named series of values
    /// matching the axis labels.
    Polar {
        /// Names of the axes.
        axis_labels: Vec<String>,
        /// Named datasets as `(name, values)`. Each `values` has one entry for each axis.
        datasets: Vec<(String, Vec<f64>)>,
    },
    /// Donut chart: like pie but with an inner radius hole.
    Donut {
        /// Slice labels.
        labels: Vec<String>,
        /// Slice values. Same length as `labels`.
        values: Vec<f64>,
        /// Inner radius as fraction of outer radius (0.0-1.0).
        hole_ratio: f64,
    },
    /// 3D surface: z values on a grid of columns and rows at equal distances.
    Surface3D {
        /// X coordinates of the columns of `z`.
        x: Vec<f64>,
        /// Y coordinates of the rows of `z`.
        y: Vec<f64>,
        /// Z values with `y.len()` rows and `x.len()` columns.
        z: Vec<Vec<f64>>,
    },
}

/// The hole ratio of a donut. A finite ratio is clamped to 0.0-0.95. A ratio
/// that is NaN or infinite is 0.5.
pub(crate) fn clamp_hole_ratio(hole_ratio: f64) -> f64 {
    if hole_ratio.is_finite() {
        hole_ratio.clamp(0.0, 0.95)
    } else {
        0.5
    }
}

impl DataSeries {
    /// Create a line series from x and y vectors.
    ///
    /// `x` and `y` must have the same length, as for a scatter or area series.
    /// If they do not, the chart does not render: `to_svg` returns
    /// `VizError::InvalidParameter`.
    ///
    /// # Examples
    ///
    /// ```
    /// use plotkit::viz::{Chart, DataSeries};
    ///
    /// let series = DataSeries::line(vec![1.0, 2.0, 3.0], vec![2.0, 4.0, 3.0]);
    /// let svg = Chart::new().add_series(series).to_svg().unwrap();
    /// assert!(svg.contains("<path"));
    /// ```
    pub fn line(x: Vec<f64>, y: Vec<f64>) -> Self {
        DataSeries::Line {
            x,
            y,
            label: None,
            style: LineStyle::default(),
        }
    }

    /// Create a bar series from labels and values.
    ///
    /// # Examples
    ///
    /// ```
    /// use plotkit::viz::{Chart, DataSeries};
    ///
    /// let series = DataSeries::bar(vec!["A".into(), "B".into()], vec![3.0, 5.0]);
    /// let svg = Chart::new().add_series(series).to_svg().unwrap();
    /// assert!(svg.contains("<rect"));
    /// ```
    pub fn bar(labels: Vec<String>, values: Vec<f64>) -> Self {
        DataSeries::Bar {
            labels,
            values,
            label: None,
            style: BarStyle::default(),
        }
    }

    /// Create a scatter series from x and y vectors.
    ///
    /// # Examples
    ///
    /// ```
    /// use plotkit::viz::{Chart, DataSeries};
    ///
    /// let series = DataSeries::scatter(vec![1.0, 2.0], vec![3.0, 4.0]);
    /// let svg = Chart::new().add_series(series).to_svg().unwrap();
    /// assert!(svg.contains("<circle"));
    /// ```
    pub fn scatter(x: Vec<f64>, y: Vec<f64>) -> Self {
        DataSeries::Scatter {
            x,
            y,
            label: None,
            style: PointStyle::default(),
        }
    }

    /// Create a histogram from data.
    pub fn histogram(data: Vec<f64>, bins: usize) -> Self {
        DataSeries::Histogram {
            data,
            bins,
            label: None,
            style: BarStyle::default(),
        }
    }

    /// Create a box plot from multiple data groups.
    ///
    /// A whisker ends at the last value within 1.5 times the interquartile
    /// range of the box. A value outside the whiskers is not drawn.
    pub fn box_plot(data: Vec<Vec<f64>>, labels: Vec<String>) -> Self {
        DataSeries::BoxPlot {
            data,
            labels,
            style: BarStyle::default(),
        }
    }

    /// Create a heatmap from a 2D matrix.
    pub fn heatmap(data: Vec<Vec<f64>>) -> Self {
        DataSeries::Heatmap {
            data,
            x_labels: None,
            y_labels: None,
        }
    }

    /// Create a pie chart from labels and values.
    ///
    /// A negative or non-finite value has no slice and does not count in the total.
    ///
    /// # Examples
    ///
    /// ```
    /// use plotkit::viz::{Chart, DataSeries};
    ///
    /// let series = DataSeries::pie(vec!["A".into(), "B".into()], vec![60.0, 40.0]);
    /// let svg = Chart::new().title("Share").add_series(series).to_svg().unwrap();
    /// assert!(svg.contains("Share"));
    /// ```
    pub fn pie(labels: Vec<String>, values: Vec<f64>) -> Self {
        DataSeries::Pie { labels, values }
    }

    /// Create an area chart (filled line) from x and y vectors.
    ///
    /// The area starts at zero. A point that is not finite is left out, and the line goes from
    /// the point before it to the point after it.
    pub fn area(x: Vec<f64>, y: Vec<f64>) -> Self {
        DataSeries::Area {
            x,
            y,
            label: None,
            style: LineStyle::default(),
        }
    }

    /// Create a stacked bar chart from labels and named datasets.
    ///
    /// Each dataset is a `(name, values)` tuple where `values.len()` should
    /// equal `labels.len()`. A negative or non-finite value is not drawn and
    /// does not change the axis.
    pub fn stacked_bar(labels: Vec<String>, datasets: Vec<(String, Vec<f64>)>) -> Self {
        DataSeries::StackedBar { labels, datasets }
    }

    /// Create a violin plot from multiple data groups.
    ///
    /// Each inner `Vec<f64>` is one group; `labels` names each group.
    pub fn violin(data: Vec<Vec<f64>>, labels: Vec<String>) -> Self {
        DataSeries::Violin { data, labels }
    }

    /// Create a polar/radar chart from axis labels and named datasets.
    ///
    /// Each dataset is `(name, values)` where `values.len()` should equal
    /// `axis_labels.len()`. The scale starts at zero in the centre, so a negative or
    /// non-finite value is drawn at the centre.
    pub fn polar(axis_labels: Vec<String>, datasets: Vec<(String, Vec<f64>)>) -> Self {
        DataSeries::Polar {
            axis_labels,
            datasets,
        }
    }

    /// Create a donut chart from labels, values, and hole ratio.
    ///
    /// `hole_ratio` is the inner radius as a fraction of the outer radius (0.0-1.0).
    /// Use 0.4-0.6 for a typical donut. A ratio outside 0.0-0.95 is clamped.
    /// A ratio that is NaN or infinite becomes 0.5. A negative or non-finite value has no
    /// slice and does not count in the total.
    pub fn donut(labels: Vec<String>, values: Vec<f64>, hole_ratio: f64) -> Self {
        DataSeries::Donut {
            labels,
            values,
            hole_ratio: clamp_hole_ratio(hole_ratio),
        }
    }

    /// Create a 3D surface (rendered as a projected wireframe + heatmap).
    ///
    /// `x` has length `n_cols`, `y` has length `n_rows`, and `z` is `n_rows x n_cols`.
    /// The drawing uses only the number of the coordinates: it puts the columns and the rows at
    /// equal distances, in the order of `z`. It leaves out each cell that has a corner with a
    /// `z` that is NaN, infinite or missing. A surface with no complete cell is empty.
    pub fn surface_3d(x: Vec<f64>, y: Vec<f64>, z: Vec<Vec<f64>>) -> Self {
        DataSeries::Surface3D { x, y, z }
    }

    /// Set the series label (for legend).
    pub fn with_label(mut self, label: &str) -> Self {
        match &mut self {
            DataSeries::Line { label: l, .. } => *l = Some(label.to_string()),
            DataSeries::Bar { label: l, .. } => *l = Some(label.to_string()),
            DataSeries::Scatter { label: l, .. } => *l = Some(label.to_string()),
            DataSeries::Histogram { label: l, .. } => *l = Some(label.to_string()),
            DataSeries::Area { label: l, .. } => *l = Some(label.to_string()),
            _ => {}
        }
        self
    }
}
