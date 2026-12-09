//! The data records are `#[non_exhaustive]`. Code outside the crate builds
//! them with a constructor and sets each other public field with a setter.

use plotkit::viz::annotation::{ArrowAnnotation, ReferenceLineAnnotation};
use plotkit::viz::axis::{nice_ticks, TickInfo};
use plotkit::viz::{Color, Palette};

const RED: Color = Color::new(255, 0, 0);

#[test]
fn arrow_annotation_sets_every_field() {
    let arrow = ArrowAnnotation::new(1.0, 2.0, 3.0, 4.0)
        .color(RED)
        .width(2.5)
        .head_size(12.0)
        .label("peak");
    assert_eq!(
        (arrow.x1, arrow.y1, arrow.x2, arrow.y2),
        (1.0, 2.0, 3.0, 4.0)
    );
    assert_eq!(arrow.color, RED);
    assert_eq!(arrow.width, 2.5);
    assert_eq!(arrow.head_size, 12.0);
    assert_eq!(arrow.label.as_deref(), Some("peak"));
}

#[test]
fn reference_line_sets_dash_pattern() {
    let line = ReferenceLineAnnotation::horizontal(5.0).dash("2,2");
    assert_eq!(line.dash.as_deref(), Some("2,2"));
    assert!(line.solid().dash.is_none());
}

#[test]
fn palette_and_tick_info_build_from_outside() {
    let palette = Palette::new("mine", vec![RED]);
    assert_eq!(palette.name, "mine");
    assert_eq!(palette.colors, vec![RED]);

    let info = TickInfo::new(0.0, 10.0, vec![0.0, 5.0, 10.0], 5.0);
    assert_eq!((info.min, info.max, info.step), (0.0, 10.0, 5.0));
    assert_eq!(info.ticks, vec![0.0, 5.0, 10.0]);
    let computed = nice_ticks(0.0, 10.0, 3);
    let copy = TickInfo::new(
        computed.min,
        computed.max,
        computed.ticks.clone(),
        computed.step,
    );
    assert_eq!(format!("{copy:?}"), format!("{computed:?}"));
}
