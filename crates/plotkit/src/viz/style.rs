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
pub struct LineStyle {
    /// Line color.
    pub color: Color,
    /// Line width in pixels.
    pub width: f64,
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
pub struct BarStyle {
    /// Bar fill color.
    pub color: Color,
    /// Bar opacity from 0.0 to 1.0.
    pub opacity: f64,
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
pub struct PointStyle {
    /// Marker color.
    pub color: Color,
    /// Marker radius in pixels.
    pub radius: f64,
    /// Marker opacity from 0.0 to 1.0.
    pub opacity: f64,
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
        }
    }
}
