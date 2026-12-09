//! The style structs are `#[non_exhaustive]`. Code outside the crate builds
//! them with `new()` or `default()` and sets each public field with a setter.

use plotkit::viz::axis::Axis;
use plotkit::viz::style::{BarStyle, ChartStyle, Color, LineStyle, PointStyle};
use plotkit::viz::theme::{Theme, ThemeName};

const RED: Color = Color::new(255, 0, 0);
const GREEN: Color = Color::new(0, 255, 0);
const BLUE: Color = Color::new(0, 0, 255);

#[test]
fn line_style_sets_every_field() {
    let style = LineStyle::new().with_color(RED).with_width(3.5);
    assert_eq!(style.color, Some(RED));
    assert_eq!(LineStyle::new().color, None);
    assert_eq!(style.width, 3.5);
    assert_eq!(
        format!("{:?}", LineStyle::new()),
        format!("{:?}", LineStyle::default())
    );
}

#[test]
fn bar_style_sets_every_field() {
    let style = BarStyle::new().with_color(GREEN).with_opacity(0.4);
    assert_eq!(style.color, Some(GREEN));
    assert_eq!(BarStyle::new().color, None);
    assert_eq!(style.opacity, 0.4);
    assert_eq!(
        format!("{:?}", BarStyle::new()),
        format!("{:?}", BarStyle::default())
    );
}

#[test]
fn point_style_sets_every_field() {
    let style = PointStyle::new()
        .with_color(BLUE)
        .with_radius(6.0)
        .with_opacity(0.3);
    assert_eq!(style.color, Some(BLUE));
    assert_eq!(PointStyle::new().color, None);
    assert_eq!(style.radius, 6.0);
    assert_eq!(style.opacity, 0.3);
    assert_eq!(
        format!("{:?}", PointStyle::new()),
        format!("{:?}", PointStyle::default())
    );
}

#[test]
fn chart_style_sets_every_field() {
    let style = ChartStyle::new()
        .with_background(RED)
        .with_text_color(GREEN)
        .with_grid_color(BLUE)
        .with_font_size(13.0)
        .with_title_size(21.0)
        .with_show_grid(false);
    assert_eq!(style.background, RED);
    assert_eq!(style.text_color, GREEN);
    assert_eq!(style.grid_color, BLUE);
    assert_eq!(style.font_size, 13.0);
    assert_eq!(style.title_size, 21.0);
    assert!(!style.show_grid);
    assert_eq!(
        format!("{:?}", ChartStyle::new()),
        format!("{:?}", ChartStyle::default())
    );
}

#[test]
fn axis_sets_every_field() {
    let axis = Axis::new()
        .with_label("time")
        .with_min(-1.0)
        .with_max(9.0)
        .with_tick_count(4);
    assert_eq!(axis.label.as_deref(), Some("time"));
    assert_eq!(axis.min, Some(-1.0));
    assert_eq!(axis.max, Some(9.0));
    assert_eq!(axis.tick_count, 4);
    assert_eq!(
        format!("{:?}", Axis::new()),
        format!("{:?}", Axis::default())
    );
}

#[test]
fn theme_sets_every_field() {
    let theme = Theme::new()
        .with_background("#000000")
        .with_text_color("#111111")
        .with_grid_color("#222222")
        .with_font_family("serif")
        .with_font_size(15.0)
        .with_axis_color("#333333")
        .with_colors(vec!["#444444".to_string()]);
    assert_eq!(theme.background, "#000000");
    assert_eq!(theme.text_color, "#111111");
    assert_eq!(theme.grid_color, "#222222");
    assert_eq!(theme.font_family, "serif");
    assert_eq!(theme.font_size, 15.0);
    assert_eq!(theme.axis_color, "#333333");
    assert_eq!(theme.colors, vec!["#444444".to_string()]);
}

#[test]
fn theme_default_is_the_light_theme() {
    let light = Theme::from_name(ThemeName::Light);
    assert_eq!(
        format!("{:?}", Theme::new()),
        format!("{:?}", Theme::default())
    );
    assert_eq!(format!("{:?}", Theme::default()), format!("{light:?}"));
}
