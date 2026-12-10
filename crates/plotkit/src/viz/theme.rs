//! Chart theme system with preset themes.
//!
//! Provides named themes (Light, Dark, Minimal, Publication) that configure
//! background, text, grid, axis colors, font settings, and color palettes.

use super::style::{ChartStyle, Color};

/// Named theme presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ThemeName {
    /// White background, dark gray text.
    Light,
    /// Dark background (`#1e1e2e`) with light text.
    Dark,
    /// White background with light grid lines and a short gray palette.
    Minimal,
    /// White background, black text and a serif font.
    Publication,
}

/// A complete visual theme for charts.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Theme {
    /// Background color as a hex string.
    pub background: String,
    /// Text color as a hex string.
    pub text_color: String,
    /// Grid line color as a hex string.
    pub grid_color: String,
    /// CSS font family list.
    pub font_family: String,
    /// Base font size in pixels.
    pub font_size: f64,
    /// Axis line color as a hex string.
    pub axis_color: String,
    /// Palette as hex strings, in order. It becomes [`ChartStyle::palette`]:
    /// the color of each series whose style color is `None`, in series
    /// order, and the colors of pie, donut, stacked bar, violin and polar
    /// series. A series with an explicit style color keeps it.
    pub colors: Vec<String>,
}

impl Default for Theme {
    /// The [`ThemeName::Light`] theme.
    fn default() -> Self {
        Self::from_name(ThemeName::Light)
    }
}

impl Theme {
    /// Return the default value, the [`ThemeName::Light`] theme. It equals [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::background`].
    pub fn with_background(mut self, background: impl Into<String>) -> Self {
        self.background = background.into();
        self
    }

    /// Set [`Self::text_color`].
    pub fn with_text_color(mut self, text_color: impl Into<String>) -> Self {
        self.text_color = text_color.into();
        self
    }

    /// Set [`Self::grid_color`].
    pub fn with_grid_color(mut self, grid_color: impl Into<String>) -> Self {
        self.grid_color = grid_color.into();
        self
    }

    /// Set [`Self::font_family`].
    pub fn with_font_family(mut self, font_family: impl Into<String>) -> Self {
        self.font_family = font_family.into();
        self
    }

    /// Set [`Self::font_size`].
    pub fn with_font_size(mut self, font_size: f64) -> Self {
        self.font_size = font_size;
        self
    }

    /// Set [`Self::axis_color`].
    pub fn with_axis_color(mut self, axis_color: impl Into<String>) -> Self {
        self.axis_color = axis_color.into();
        self
    }

    /// Set [`Self::colors`].
    pub fn with_colors(mut self, colors: Vec<String>) -> Self {
        self.colors = colors;
        self
    }
}

impl Theme {
    /// Create a theme from a preset name.
    ///
    /// # Examples
    ///
    /// ```
    /// use plotkit::viz::{Theme, ThemeName};
    ///
    /// let theme = Theme::from_name(ThemeName::Dark);
    /// assert_eq!(theme.background, "#1e1e2e");
    /// assert_eq!(theme.to_chart_style().show_grid, true);
    /// ```
    pub fn from_name(name: ThemeName) -> Self {
        match name {
            ThemeName::Light => Self::light(),
            ThemeName::Dark => Self::dark(),
            ThemeName::Minimal => Self::minimal(),
            ThemeName::Publication => Self::publication(),
        }
    }

    fn light() -> Self {
        Self {
            background: "#ffffff".into(),
            text_color: "#333333".into(),
            grid_color: "#e6e6e6".into(),
            font_family: "sans-serif".into(),
            font_size: 12.0,
            axis_color: "#333333".into(),
            colors: vec![
                "#1f77b4".into(),
                "#ff7f0e".into(),
                "#2ca02c".into(),
                "#d62728".into(),
                "#9467bd".into(),
                "#8c564b".into(),
                "#e377c2".into(),
                "#7f7f7f".into(),
                "#bcbd22".into(),
                "#17becf".into(),
            ],
        }
    }

    fn dark() -> Self {
        Self {
            background: "#1e1e2e".into(),
            text_color: "#cdd6f4".into(),
            grid_color: "#45475a".into(),
            font_family: "sans-serif".into(),
            font_size: 12.0,
            axis_color: "#a6adc8".into(),
            colors: vec![
                "#89b4fa".into(),
                "#fab387".into(),
                "#a6e3a1".into(),
                "#f38ba8".into(),
                "#cba6f7".into(),
                "#f5c2e7".into(),
                "#94e2d5".into(),
                "#f9e2af".into(),
                "#74c7ec".into(),
                "#b4befe".into(),
            ],
        }
    }

    fn minimal() -> Self {
        Self {
            background: "#ffffff".into(),
            text_color: "#555555".into(),
            grid_color: "#f0f0f0".into(),
            font_family: "Helvetica, Arial, sans-serif".into(),
            font_size: 11.0,
            axis_color: "#999999".into(),
            colors: vec![
                "#333333".into(),
                "#666666".into(),
                "#999999".into(),
                "#bbbbbb".into(),
                "#1f77b4".into(),
                "#ff7f0e".into(),
            ],
        }
    }

    fn publication() -> Self {
        Self {
            background: "#ffffff".into(),
            text_color: "#000000".into(),
            grid_color: "#d9d9d9".into(),
            font_family: "Times New Roman, serif".into(),
            font_size: 14.0,
            axis_color: "#000000".into(),
            colors: vec![
                "#000000".into(),
                "#e41a1c".into(),
                "#377eb8".into(),
                "#4daf4a".into(),
                "#984ea3".into(),
                "#ff7f00".into(),
                "#a65628".into(),
                "#f781bf".into(),
            ],
        }
    }

    /// Convert this theme into a `ChartStyle`. The style keeps every field of
    /// the theme: colors, font family, font size, axis color and palette.
    ///
    /// # Examples
    ///
    /// ```
    /// use plotkit::viz::{Chart, DataSeries, Theme};
    ///
    /// let theme = Theme::new()
    ///     .with_font_family("Georgia, serif")
    ///     .with_axis_color("#123456");
    /// let svg = Chart::new()
    ///     .style(theme.to_chart_style())
    ///     .add_series(DataSeries::line(vec![1.0, 2.0], vec![3.0, 4.0]))
    ///     .to_svg()
    ///     .unwrap();
    /// assert!(svg.contains(r#"font-family="Georgia, serif""#));
    /// assert!(svg.contains(r##"stroke="#123456""##));
    /// ```
    pub fn to_chart_style(&self) -> ChartStyle {
        ChartStyle {
            background: parse_hex_color(&self.background),
            text_color: parse_hex_color(&self.text_color),
            grid_color: parse_hex_color(&self.grid_color),
            font_size: self.font_size,
            title_size: self.font_size + 4.0,
            show_grid: true,
            font_family: self.font_family.clone(),
            axis_color: parse_hex_color(&self.axis_color),
            palette: self.palette_colors(),
        }
    }

    /// Get the palette colors parsed as `Color` values.
    pub fn palette_colors(&self) -> Vec<Color> {
        self.colors.iter().map(|c| parse_hex_color(c)).collect()
    }
}

/// Parse a hex color string (`#rrggbb`, `#rgb`, with or without `#`) into a `Color`.
///
/// A string that is not a valid hex color gives black. It never panics.
fn parse_hex_color(hex: &str) -> Color {
    let hex = hex.trim_start_matches('#');
    let digits: Option<Vec<u8>> = hex
        .chars()
        .map(|c| c.to_digit(16).map(|d| d as u8))
        .collect();
    match digits.as_deref() {
        Some([r, g, b]) => Color::new(r * 17, g * 17, b * 17),
        Some([r1, r2, g1, g2, b1, b2, ..]) => Color::new(r1 * 16 + r2, g1 * 16 + g2, b1 * 16 + b2),
        _ => Color::new(0, 0, 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_theme_light() {
        let theme = Theme::from_name(ThemeName::Light);
        assert_eq!(theme.background, "#ffffff");
        assert!(!theme.colors.is_empty());
    }

    #[test]
    fn test_theme_dark() {
        let theme = Theme::from_name(ThemeName::Dark);
        assert_eq!(theme.background, "#1e1e2e");
        assert_eq!(theme.text_color, "#cdd6f4");
    }

    #[test]
    fn test_theme_minimal() {
        let theme = Theme::from_name(ThemeName::Minimal);
        assert!(theme.font_family.contains("Helvetica"));
        assert_eq!(theme.font_size, 11.0);
    }

    #[test]
    fn test_theme_publication() {
        let theme = Theme::from_name(ThemeName::Publication);
        assert!(theme.font_family.contains("Times"));
        assert_eq!(theme.font_size, 14.0);
    }

    #[test]
    fn test_to_chart_style() {
        let theme = Theme::from_name(ThemeName::Dark);
        let style = theme.to_chart_style();
        assert_eq!(style.background, Color::new(0x1e, 0x1e, 0x2e));
        assert_eq!(style.font_size, 12.0);
        assert_eq!(style.title_size, 16.0);
        assert!(style.show_grid);
    }

    #[test]
    fn test_palette_colors() {
        let theme = Theme::from_name(ThemeName::Light);
        let colors = theme.palette_colors();
        assert_eq!(colors.len(), 10);
        assert_eq!(colors[0], Color::new(31, 119, 180)); // #1f77b4
    }

    #[test]
    fn test_parse_hex_color() {
        assert_eq!(parse_hex_color("#ff0000"), Color::new(255, 0, 0));
        assert_eq!(parse_hex_color("#00ff00"), Color::new(0, 255, 0));
        assert_eq!(parse_hex_color("#0000ff"), Color::new(0, 0, 255));
        assert_eq!(parse_hex_color("1f77b4"), Color::new(31, 119, 180));
    }

    #[test]
    fn test_parse_hex_color_short_and_non_ascii() {
        assert_eq!(parse_hex_color("#fff"), Color::new(255, 255, 255));
        assert_eq!(parse_hex_color("#f80"), Color::new(255, 136, 0));
        assert_eq!(parse_hex_color("#a\u{e9}234"), Color::new(0, 0, 0));
        let style = Theme::new().with_background("#a\u{e9}234").to_chart_style();
        assert_eq!(style.background, Color::new(0, 0, 0));
    }

    #[test]
    fn test_parse_hex_color_invalid() {
        assert_eq!(parse_hex_color("#xyz"), Color::new(0, 0, 0));
        assert_eq!(parse_hex_color(""), Color::new(0, 0, 0));
    }

    #[test]
    fn test_all_themes_have_colors() {
        for name in [
            ThemeName::Light,
            ThemeName::Dark,
            ThemeName::Minimal,
            ThemeName::Publication,
        ] {
            let theme = Theme::from_name(name);
            assert!(
                theme.colors.len() >= 6,
                "Theme {:?} should have at least 6 colors",
                name
            );
        }
    }
}
