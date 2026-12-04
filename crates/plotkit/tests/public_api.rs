//! Root public-surface check for plotkit. Fails to compile if a public item is removed.

use plotkit::viz::VizError;

fn takes<T>() {}

fn viz_error_label(e: &VizError) -> &'static str {
    match e {
        VizError::EmptyData(_) => "empty_data",
        VizError::InvalidParameter(_) => "invalid_parameter",
        VizError::IoError(_) => "io_error",
    }
}

#[test]
fn viz_root_reexports_exist() {
    takes::<plotkit::viz::Chart>();
    takes::<plotkit::viz::VizError>();
    takes::<plotkit::viz::Palette>();
    takes::<plotkit::viz::DataSeries>();
    takes::<plotkit::viz::BarStyle>();
    takes::<plotkit::viz::ChartStyle>();
    takes::<plotkit::viz::Color>();
    takes::<plotkit::viz::LineStyle>();
    takes::<plotkit::viz::PointStyle>();
    takes::<plotkit::viz::SubplotGrid>();
    takes::<plotkit::viz::Theme>();
    takes::<plotkit::viz::ThemeName>();
    takes::<plotkit::viz::Result<()>>();
}

#[test]
fn viz_root_functions_exist() {
    let p = plotkit::viz::categorical();
    assert!(!p.is_empty());
    let _ = plotkit::viz::sequential_blue();
    let _ = plotkit::viz::diverging();
    let _ = plotkit::viz::interpolate_color(&p, 0.5);
}

#[test]
fn viz_modules_exist() {
    takes::<plotkit::viz::annotation::Annotation>();
    takes::<plotkit::viz::axis::Axis>();
    takes::<plotkit::viz::chart::Chart>();
    takes::<plotkit::viz::dataframe::ColumnData>();
    takes::<plotkit::viz::export::ExportFormat>();
    takes::<plotkit::viz::palette::Palette>();
    takes::<plotkit::viz::render::SvgRenderer>();
    takes::<plotkit::viz::series_data::DataSeries>();
    takes::<plotkit::viz::style::Color>();
    takes::<plotkit::viz::subplot::SubplotGrid>();
    takes::<plotkit::viz::theme::Theme>();
}

#[test]
fn viz_error_variants_are_exhaustive() {
    let cases = [
        (VizError::EmptyData("a".to_string()), "empty_data"),
        (
            VizError::InvalidParameter("a".to_string()),
            "invalid_parameter",
        ),
        (VizError::IoError("a".to_string()), "io_error"),
    ];
    for (err, label) in &cases {
        assert_eq!(viz_error_label(err), *label);
    }
}
