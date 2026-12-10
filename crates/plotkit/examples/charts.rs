//! Build a line chart and a bar chart, place them side by side, and render
//! SVG and HTML in memory. Each step checks the output.
//!
//! Run with `cargo run -p faberline-plotkit --example charts`.

use plotkit::viz::{Chart, DataSeries, SubplotGrid, ThemeName};

fn main() {
    let x: Vec<f64> = (0..20).map(|i| i as f64 * 0.5).collect();
    let y: Vec<f64> = x.iter().map(|v| v.sin()).collect();

    let line = Chart::new()
        .title("Sine wave")
        .x_label("t")
        .y_label("sin(t)")
        .size(480.0, 320.0)
        .add_series(DataSeries::line(x, y).with_label("sin"));
    let line_svg = line.to_svg().expect("line chart renders");
    assert!(line_svg.starts_with("<svg"));
    assert!(line_svg.contains("Sine wave"));
    println!("line chart: {} bytes of SVG", line_svg.len());

    let bars = Chart::new()
        .title("Units by region")
        .theme(ThemeName::Dark)
        .add_series(DataSeries::bar(
            vec!["north".into(), "south".into(), "east".into()],
            vec![20.0, 15.0, 20.0],
        ));
    let bars_svg = bars.to_svg().expect("bar chart renders");
    assert!(bars_svg.contains("Units by region"));
    assert!(bars_svg.contains("north"));
    println!("bar chart: {} bytes of SVG", bars_svg.len());

    let mut grid = SubplotGrid::new(1, 2).size(960.0, 320.0);
    grid.set(0, 0, line.clone());
    grid.set(0, 1, bars);
    let grid_svg = grid.to_svg().expect("grid renders");
    assert!(grid_svg.contains("Sine wave") && grid_svg.contains("Units by region"));
    println!("grid: {} bytes of SVG", grid_svg.len());

    let html = plotkit::viz::export::to_html(&line).expect("HTML renders");
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(html.contains(&line_svg));
    println!("html: {} bytes", html.len());

    println!("ok");
}
