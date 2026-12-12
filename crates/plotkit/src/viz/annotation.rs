//! Annotations and labels for charts.
//!
//! Provides text annotations, arrows, reference lines, shapes,
//! and data labels that can be overlaid on any chart.

use super::style::Color;

/// An annotation to overlay on a chart.
///
/// An annotation with a position or a size that is not finite is not drawn.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Annotation {
    /// Text label at a specific position.
    Text(TextAnnotation),
    /// Arrow from one point to another.
    Arrow(ArrowAnnotation),
    /// Horizontal or vertical reference line.
    ReferenceLine(ReferenceLineAnnotation),
    /// Rectangle shape overlay.
    Rect(RectAnnotation),
    /// Circle shape overlay.
    Circle(CircleAnnotation),
}

/// Text annotation at a data or pixel position.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TextAnnotation {
    /// X position, in data units, or in pixels if `pixel_coords` is true.
    pub x: f64,
    /// Y position, in data units, or in pixels if `pixel_coords` is true.
    pub y: f64,
    /// Text to draw. The renderer escapes XML characters.
    pub text: String,
    /// Font size in pixels.
    pub font_size: f64,
    /// Text color.
    pub color: Color,
    /// Horizontal alignment of the text relative to the position.
    pub anchor: TextAnchor,
    /// If true, x/y are pixel coordinates; otherwise data coordinates.
    pub pixel_coords: bool,
    /// Optional rotation in degrees.
    pub rotation: Option<f64>,
}

impl TextAnnotation {
    /// Create a text annotation at data coordinates.
    pub fn new(x: f64, y: f64, text: &str) -> Self {
        Self {
            x,
            y,
            text: text.to_string(),
            font_size: 12.0,
            color: Color::new(51, 51, 51),
            anchor: TextAnchor::Start,
            pixel_coords: false,
            rotation: None,
        }
    }

    /// Set the font size in pixels.
    pub fn font_size(mut self, size: f64) -> Self {
        self.font_size = size;
        self
    }

    /// Set the text color.
    pub fn color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }

    /// Set the text anchor.
    pub fn anchor(mut self, anchor: TextAnchor) -> Self {
        self.anchor = anchor;
        self
    }

    /// Set the rotation in degrees around the text position.
    pub fn rotation(mut self, degrees: f64) -> Self {
        self.rotation = Some(degrees);
        self
    }

    /// Treat the x and y values as pixel coordinates instead of data coordinates.
    pub fn pixel_coords(mut self) -> Self {
        self.pixel_coords = true;
        self
    }
}

/// Text anchor position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextAnchor {
    /// Text starts at the position.
    Start,
    /// Text is centered on the position.
    Middle,
    /// Text ends at the position.
    End,
}

impl TextAnchor {
    /// Return the SVG `text-anchor` value: `"start"`, `"middle"` or `"end"`.
    pub fn as_str(&self) -> &'static str {
        match self {
            TextAnchor::Start => "start",
            TextAnchor::Middle => "middle",
            TextAnchor::End => "end",
        }
    }
}

/// Arrow annotation from one point to another.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ArrowAnnotation {
    /// X of the arrow start, in data units.
    pub x1: f64,
    /// Y of the arrow start, in data units.
    pub y1: f64,
    /// X of the arrow tip, in data units.
    pub x2: f64,
    /// Y of the arrow tip, in data units.
    pub y2: f64,
    /// Color of the shaft and the head.
    pub color: Color,
    /// Shaft stroke width in pixels.
    pub width: f64,
    /// Length of the arrow head in pixels.
    pub head_size: f64,
    /// Optional text label near the arrow head.
    pub label: Option<String>,
}

impl ArrowAnnotation {
    /// Create an arrow from `(x1, y1)` to `(x2, y2)` in data units.
    ///
    /// The defaults are a dark gray color, width 1.5, head size 8 and no label.
    pub fn new(x1: f64, y1: f64, x2: f64, y2: f64) -> Self {
        Self {
            x1,
            y1,
            x2,
            y2,
            color: Color::new(51, 51, 51),
            width: 1.5,
            head_size: 8.0,
            label: None,
        }
    }

    /// Set the arrow color.
    pub fn color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }

    /// Set the shaft stroke width in pixels.
    pub fn width(mut self, w: f64) -> Self {
        self.width = w;
        self
    }

    /// Set the size of the arrow head in pixels.
    pub fn head_size(mut self, size: f64) -> Self {
        self.head_size = size;
        self
    }

    /// Set the text label. The renderer draws it near the arrow tip.
    pub fn label(mut self, text: &str) -> Self {
        self.label = Some(text.to_string());
        self
    }
}

/// Horizontal or vertical reference line.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ReferenceLineAnnotation {
    /// Whether the line is horizontal or vertical.
    pub direction: RefLineDirection,
    /// Position in data units: a y value for a horizontal line, an x value for a vertical line.
    pub value: f64,
    /// Line color.
    pub color: Color,
    /// Stroke width in pixels.
    pub width: f64,
    /// SVG `stroke-dasharray` value, or `None` for a solid line.
    pub dash: Option<String>,
    /// Optional text label drawn near the end of the line.
    pub label: Option<String>,
}

/// Direction of a reference line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefLineDirection {
    /// Line across the plot at a y value.
    Horizontal,
    /// Line down the plot at an x value.
    Vertical,
}

impl ReferenceLineAnnotation {
    /// Create a dashed red horizontal line at `y_value` (data units).
    pub fn horizontal(y_value: f64) -> Self {
        Self {
            direction: RefLineDirection::Horizontal,
            value: y_value,
            color: Color::new(214, 39, 40),
            width: 1.5,
            dash: Some("5,3".to_string()),
            label: None,
        }
    }

    /// Create a dashed red vertical line at `x_value` (data units).
    pub fn vertical(x_value: f64) -> Self {
        Self {
            direction: RefLineDirection::Vertical,
            value: x_value,
            color: Color::new(214, 39, 40),
            width: 1.5,
            dash: Some("5,3".to_string()),
            label: None,
        }
    }

    /// Set the line color.
    pub fn color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }

    /// Set the stroke width in pixels.
    pub fn width(mut self, w: f64) -> Self {
        self.width = w;
        self
    }

    /// Set the SVG `stroke-dasharray` value, for example `"2,2"`.
    pub fn dash(mut self, pattern: &str) -> Self {
        self.dash = Some(pattern.to_string());
        self
    }

    /// Remove the dash pattern so that the line is solid.
    pub fn solid(mut self) -> Self {
        self.dash = None;
        self
    }

    /// Set the text label.
    pub fn label(mut self, text: &str) -> Self {
        self.label = Some(text.to_string());
        self
    }
}

/// Rectangle shape annotation.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RectAnnotation {
    /// X of one corner, in data units.
    pub x: f64,
    /// Y of that corner, in data units. The rectangle extends from this y down to `y - height`.
    pub y: f64,
    /// Width in data units.
    pub width: f64,
    /// Height in data units.
    pub height: f64,
    /// Fill color.
    pub fill: Color,
    /// Fill opacity from 0.0 to 1.0.
    pub opacity: f64,
    /// Optional outline color. The outline is 1 pixel wide.
    pub stroke: Option<Color>,
}

impl RectAnnotation {
    /// Create a rectangle at `(x, y)` with the given size, all in data units.
    ///
    /// The defaults are a light gray fill, opacity 0.3 and no outline.
    pub fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
            fill: Color::new(200, 200, 200),
            opacity: 0.3,
            stroke: None,
        }
    }

    /// Set the fill color.
    pub fn fill(mut self, color: Color) -> Self {
        self.fill = color;
        self
    }

    /// Set the fill opacity from 0.0 to 1.0.
    pub fn opacity(mut self, o: f64) -> Self {
        self.opacity = o;
        self
    }

    /// Set the outline color.
    pub fn stroke(mut self, color: Color) -> Self {
        self.stroke = Some(color);
        self
    }
}

/// Circle shape annotation.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CircleAnnotation {
    /// X of the center, in data units.
    pub cx: f64,
    /// Y of the center, in data units.
    pub cy: f64,
    /// Radius in pixels.
    pub radius: f64,
    /// Fill color.
    pub fill: Color,
    /// Fill opacity from 0.0 to 1.0.
    pub opacity: f64,
    /// Optional outline color. The outline is 1 pixel wide.
    pub stroke: Option<Color>,
}

impl CircleAnnotation {
    /// Create a circle with its center at `(cx, cy)` in data units and a radius in pixels.
    ///
    /// The defaults are a light gray fill, opacity 0.3 and no outline.
    pub fn new(cx: f64, cy: f64, radius: f64) -> Self {
        Self {
            cx,
            cy,
            radius,
            fill: Color::new(200, 200, 200),
            opacity: 0.3,
            stroke: None,
        }
    }

    /// Set the fill color.
    pub fn fill(mut self, color: Color) -> Self {
        self.fill = color;
        self
    }

    /// Set the fill opacity from 0.0 to 1.0.
    pub fn opacity(mut self, o: f64) -> Self {
        self.opacity = o;
        self
    }

    /// Set the outline color.
    pub fn stroke(mut self, color: Color) -> Self {
        self.stroke = Some(color);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_text_annotation_builder() {
        let ann = TextAnnotation::new(1.0, 2.0, "hello")
            .font_size(14.0)
            .color(Color::new(255, 0, 0))
            .anchor(TextAnchor::Middle)
            .rotation(45.0);
        assert_eq!(ann.text, "hello");
        assert_eq!(ann.font_size, 14.0);
        assert_eq!(ann.rotation, Some(45.0));
        assert_eq!(ann.anchor, TextAnchor::Middle);
    }

    #[test]
    fn test_arrow_annotation_builder() {
        let arr = ArrowAnnotation::new(0.0, 0.0, 10.0, 10.0)
            .color(Color::new(0, 0, 255))
            .width(2.0)
            .label("important");
        assert_eq!(arr.label, Some("important".into()));
        assert_eq!(arr.width, 2.0);
    }

    #[test]
    fn test_reference_line_horizontal() {
        let line = ReferenceLineAnnotation::horizontal(50.0)
            .color(Color::new(0, 128, 0))
            .solid()
            .label("threshold");
        assert_eq!(line.direction, RefLineDirection::Horizontal);
        assert_eq!(line.value, 50.0);
        assert!(line.dash.is_none());
        assert_eq!(line.label, Some("threshold".into()));
    }

    #[test]
    fn test_reference_line_vertical() {
        let line = ReferenceLineAnnotation::vertical(3.0).width(2.0);
        assert_eq!(line.direction, RefLineDirection::Vertical);
        assert_eq!(line.value, 3.0);
        assert!(line.dash.is_some());
    }

    #[test]
    fn test_rect_annotation_builder() {
        let r = RectAnnotation::new(1.0, 2.0, 10.0, 20.0)
            .fill(Color::new(255, 0, 0))
            .opacity(0.5)
            .stroke(Color::new(0, 0, 0));
        assert_eq!(r.opacity, 0.5);
        assert!(r.stroke.is_some());
    }

    #[test]
    fn test_circle_annotation_builder() {
        let c = CircleAnnotation::new(5.0, 5.0, 10.0)
            .fill(Color::new(0, 255, 0))
            .opacity(0.4)
            .stroke(Color::new(0, 0, 0));
        assert_eq!(c.radius, 10.0);
        assert_eq!(c.opacity, 0.4);
    }

    #[test]
    fn test_annotation_enum_variants() {
        let text = Annotation::Text(TextAnnotation::new(0.0, 0.0, "test"));
        let arrow = Annotation::Arrow(ArrowAnnotation::new(0.0, 0.0, 1.0, 1.0));
        let hline = Annotation::ReferenceLine(ReferenceLineAnnotation::horizontal(5.0));
        let rect = Annotation::Rect(RectAnnotation::new(0.0, 0.0, 10.0, 10.0));
        let circ = Annotation::Circle(CircleAnnotation::new(5.0, 5.0, 3.0));
        // Just ensure they can be created and matched
        assert!(matches!(text, Annotation::Text(_)));
        assert!(matches!(arrow, Annotation::Arrow(_)));
        assert!(matches!(hline, Annotation::ReferenceLine(_)));
        assert!(matches!(rect, Annotation::Rect(_)));
        assert!(matches!(circ, Annotation::Circle(_)));
    }

    #[test]
    fn test_text_anchor_as_str() {
        assert_eq!(TextAnchor::Start.as_str(), "start");
        assert_eq!(TextAnchor::Middle.as_str(), "middle");
        assert_eq!(TextAnchor::End.as_str(), "end");
    }

    #[test]
    fn test_text_pixel_coords() {
        let ann = TextAnnotation::new(100.0, 200.0, "px").pixel_coords();
        assert!(ann.pixel_coords);
    }
}
