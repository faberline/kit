//! Colors, styles, and theming for charts.

/// RGB color.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Color {
    /// Red channel, 0 to 255.
    pub r: u8,
    /// Green channel, 0 to 255.
    pub g: u8,
    /// Blue channel, 0 to 255.
    pub b: u8,
}

impl Color {
    /// Create a color from red, green and blue channels.
    pub const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }

    /// Return the color as a lowercase hex string such as `"#1f77b4"`.
    ///
    /// # Examples
    ///
    /// ```
    /// use plotkit::viz::Color;
    ///
    /// assert_eq!(Color::new(31, 119, 180).to_hex(), "#1f77b4");
    /// ```
    pub fn to_hex(&self) -> String {
        format!("#{:02x}{:02x}{:02x}", self.r, self.g, self.b)
    }

    /// Return the color as a CSS `rgba(r,g,b,a)` string with the opacity at two decimals.
    pub fn with_opacity(&self, opacity: f64) -> String {
        format!("rgba({},{},{},{:.2})", self.r, self.g, self.b, opacity)
    }
}

// Default palette (colorblind-friendly)
/// Blue (31, 119, 180).
pub const BLUE: Color = Color::new(31, 119, 180);
/// Orange (255, 127, 14).
pub const ORANGE: Color = Color::new(255, 127, 14);
/// Green (44, 160, 44).
pub const GREEN: Color = Color::new(44, 160, 44);
/// Red (214, 39, 40).
pub const RED: Color = Color::new(214, 39, 40);
/// Purple (148, 103, 189).
pub const PURPLE: Color = Color::new(148, 103, 189);
/// Brown (140, 86, 75).
pub const BROWN: Color = Color::new(140, 86, 75);
/// Pink (227, 119, 194).
pub const PINK: Color = Color::new(227, 119, 194);
/// Gray (127, 127, 127).
pub const GRAY: Color = Color::new(127, 127, 127);

/// Default color palette.
pub fn default_palette() -> Vec<Color> {
    vec![BLUE, ORANGE, GREEN, RED, PURPLE, BROWN, PINK, GRAY]
}

/// Line style.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LineStyle {
    /// Line color.
    pub color: Color,
    /// Line width in pixels.
    pub width: f64,
}

impl LineStyle {
    /// Return the default value. It equals [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::color`].
    pub fn with_color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }

    /// Set [`Self::width`].
    pub fn with_width(mut self, width: f64) -> Self {
        self.width = width;
        self
    }
}

impl Default for LineStyle {
    fn default() -> Self {
        Self {
            color: BLUE,
            width: 2.0,
        }
    }
}

/// Bar style.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BarStyle {
    /// Bar fill color.
    pub color: Color,
    /// Bar opacity from 0.0 to 1.0.
    pub opacity: f64,
}

impl BarStyle {
    /// Return the default value. It equals [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::color`].
    pub fn with_color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }

    /// Set [`Self::opacity`].
    pub fn with_opacity(mut self, opacity: f64) -> Self {
        self.opacity = opacity;
        self
    }
}

impl Default for BarStyle {
    fn default() -> Self {
        Self {
            color: BLUE,
            opacity: 0.8,
        }
    }
}

/// Point style for scatter plots.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PointStyle {
    /// Marker color.
    pub color: Color,
    /// Marker radius in pixels.
    pub radius: f64,
    /// Marker opacity from 0.0 to 1.0.
    pub opacity: f64,
}

impl PointStyle {
    /// Return the default value. It equals [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::color`].
    pub fn with_color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }

    /// Set [`Self::opacity`].
    pub fn with_opacity(mut self, opacity: f64) -> Self {
        self.opacity = opacity;
        self
    }

    /// Set [`Self::radius`].
    pub fn with_radius(mut self, radius: f64) -> Self {
        self.radius = radius;
        self
    }
}

impl Default for PointStyle {
    fn default() -> Self {
        Self {
            color: BLUE,
            radius: 4.0,
            opacity: 0.7,
        }
    }
}

/// Overall chart style.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ChartStyle {
    /// Background color of the whole chart.
    pub background: Color,
    /// Color of titles, labels and tick text.
    pub text_color: Color,
    /// Color of grid lines.
    pub grid_color: Color,
    /// Base font size in pixels.
    pub font_size: f64,
    /// Title font size in pixels.
    pub title_size: f64,
    /// Whether grid lines are drawn.
    pub show_grid: bool,
    /// CSS font family list of every text element. The default is
    /// `"sans-serif"`. The renderer escapes it for XML.
    pub font_family: String,
    /// Color of the x and y axis lines and of the bar chart base line.
    pub axis_color: Color,
    /// Colors, in order, of the series kinds that draw one color for each
    /// value or dataset (pie, donut, stacked bar, violin and polar) and of
    /// their legend entries. A line, bar, scatter, area, histogram or box plot
    /// series uses the color of its own style. An empty list uses
    /// [`default_palette`].
    pub palette: Vec<Color>,
}

impl ChartStyle {
    /// Return the default value. It equals [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::background`].
    pub fn with_background(mut self, background: Color) -> Self {
        self.background = background;
        self
    }

    /// Set [`Self::text_color`].
    pub fn with_text_color(mut self, text_color: Color) -> Self {
        self.text_color = text_color;
        self
    }

    /// Set [`Self::grid_color`].
    pub fn with_grid_color(mut self, grid_color: Color) -> Self {
        self.grid_color = grid_color;
        self
    }

    /// Set [`Self::font_size`].
    pub fn with_font_size(mut self, font_size: f64) -> Self {
        self.font_size = font_size;
        self
    }

    /// Set [`Self::title_size`].
    pub fn with_title_size(mut self, title_size: f64) -> Self {
        self.title_size = title_size;
        self
    }

    /// Set [`Self::show_grid`].
    pub fn with_show_grid(mut self, show_grid: bool) -> Self {
        self.show_grid = show_grid;
        self
    }

    /// Set [`Self::font_family`].
    pub fn with_font_family(mut self, font_family: impl Into<String>) -> Self {
        self.font_family = font_family.into();
        self
    }

    /// Set [`Self::axis_color`].
    pub fn with_axis_color(mut self, axis_color: Color) -> Self {
        self.axis_color = axis_color;
        self
    }

    /// Set [`Self::palette`].
    pub fn with_palette(mut self, palette: Vec<Color>) -> Self {
        self.palette = palette;
        self
    }

    /// The palette the renderer uses: [`Self::palette`], or
    /// [`default_palette`] when it is empty.
    pub(crate) fn series_palette(&self) -> Vec<Color> {
        if self.palette.is_empty() {
            default_palette()
        } else {
            self.palette.clone()
        }
    }
}

impl Default for ChartStyle {
    fn default() -> Self {
        Self {
            background: Color::new(255, 255, 255),
            text_color: Color::new(51, 51, 51),
            grid_color: Color::new(230, 230, 230),
            font_size: 12.0,
            title_size: 16.0,
            show_grid: true,
            font_family: "sans-serif".into(),
            axis_color: Color::new(51, 51, 51),
            palette: default_palette(),
        }
    }
}
