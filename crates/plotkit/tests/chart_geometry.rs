//! The geometry of charts with extreme or unusual input (#1707).

use plotkit::viz::annotation::{Annotation, ReferenceLineAnnotation, TextAnnotation};
use plotkit::viz::{Chart, DataSeries, VizError};

fn svg_of(series: DataSeries) -> String {
    Chart::new().add_series(series).to_svg().unwrap()
}

fn names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("n{i}")).collect()
}

/// The value of an attribute of one element.
fn attr<'a>(element: &'a str, name: &str) -> &'a str {
    let tail = element.split(&format!(" {name}=\"")).nth(1).unwrap();
    tail.split('"').next().unwrap()
}

fn number(element: &str, name: &str) -> f64 {
    attr(element, name).parse().unwrap()
}

/// The (x, text) of each `<text>` with the given anchor.
fn texts<'a>(svg: &'a str, anchor: &str) -> Vec<(f64, &'a str)> {
    let anchor = format!("text-anchor=\"{anchor}\"");
    svg.lines()
        .filter(|l| l.contains("<text") && l.contains(&anchor))
        .map(|l| {
            let text = l.split('>').nth(1).unwrap().split('<').next().unwrap();
            (number(l, "x"), text)
        })
        .collect()
}

/// The points of a path, and for each arc its start and its end.
fn arcs(d: &str) -> Vec<(String, String)> {
    let mut at = String::new();
    let mut found = Vec::new();
    let mut tokens = d.split(' ');
    while let Some(token) = tokens.next() {
        if token.starts_with('A') {
            // "Arx,ry" rotation large-arc sweep end
            let end = tokens.nth(3).unwrap().to_string();
            found.push((at.clone(), end.clone()));
            at = end;
        } else if token.len() > 1 {
            at = token[1..].to_string();
        }
    }
    found
}

#[test]
fn a_pie_and_a_donut_with_a_dominant_slice_draw_it() {
    let values = vec![100_000.0, 1.0];
    for (series, arc_count) in [
        (DataSeries::pie(names(2), values.clone()), 2),
        (DataSeries::donut(names(2), values.clone(), 0.5), 4),
    ] {
        let svg = svg_of(series);
        let path = svg.lines().find(|l| l.contains("<path")).unwrap();
        let found = arcs(attr(path, "d"));
        assert_eq!(found.len(), arc_count, "{path}");
        // An arc from a point to itself draws nothing.
        for (start, end) in found {
            assert_ne!(start, end, "{path}");
        }
    }
}

/// The `y1` of the dashed line.
fn line_at(chart: Chart, line: ReferenceLineAnnotation, name: &str) -> f64 {
    let svg = chart
        .annotate(Annotation::ReferenceLine(line))
        .to_svg()
        .unwrap();
    let element = svg.lines().find(|l| l.contains("dasharray")).unwrap();
    number(element, name)
}

#[test]
fn annotations_use_the_axes_of_category_charts() {
    let stacked = DataSeries::stacked_bar(names(2), vec![("s".into(), vec![80.0, 100.0])]);
    let violin = DataSeries::violin(vec![vec![0.0, 100.0]], names(1));
    for series in [stacked.clone(), violin.clone()] {
        let chart = Chart::new().add_series(series);
        let y = line_at(chart, ReferenceLineAnnotation::horizontal(50.0), "y1");
        assert_eq!(y, 295.0);
    }

    // On a category axis, 0 is the centre of the first position.
    let bar = DataSeries::bar(names(2), vec![1.0, 2.0]);
    let boxes = DataSeries::box_plot(vec![vec![1.0, 2.0], vec![3.0]], names(2));
    let violins = DataSeries::violin(vec![vec![1.0, 2.0], vec![3.0]], names(2));
    let heat = DataSeries::heatmap(vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
    for series in [bar, boxes, violins, stacked, heat.clone()] {
        let chart = Chart::new().add_series(series);
        let x = line_at(chart, ReferenceLineAnnotation::vertical(1.0), "x1");
        assert_eq!(x, 600.0);
    }

    // Row 0 of a heatmap is at the top.
    let svg = Chart::new()
        .add_series(heat)
        .annotate(Annotation::Text(TextAnnotation::new(1.0, 0.0, "here")))
        .to_svg()
        .unwrap();
    let text = svg.lines().find(|l| l.contains(">here<")).unwrap();
    assert_eq!((number(text, "x"), number(text, "y")), (600.0, 167.5));
}

#[test]
fn a_chart_without_a_drawn_axis_keeps_pixel_positions() {
    for series in [
        DataSeries::stacked_bar(vec![], vec![]),
        DataSeries::violin(vec![vec![]], names(1)),
        DataSeries::heatmap(vec![]),
        DataSeries::heatmap(vec![vec![]]),
    ] {
        let chart = Chart::new().add_series(series);
        let x = line_at(chart, ReferenceLineAnnotation::vertical(70.0), "x1");
        assert_eq!(x, 70.0);
    }
}

#[test]
fn a_narrow_violin_is_at_its_values() {
    let svg = svg_of(DataSeries::violin(
        vec![vec![49.9, 50.0, 50.1], vec![0.0, 100.0]],
        names(2),
    ));
    let path = svg.lines().find(|l| l.contains("<path")).unwrap();
    let points: Vec<(f64, f64)> = attr(path, "d")
        .split(' ')
        .filter_map(|p| {
            let (x, y) = p.get(1..)?.split_once(',')?;
            Some((x.parse().unwrap(), y.parse().unwrap()))
        })
        .collect();
    // The axis is 0 to 100 on the pixels 550 to 40, so 49.9 to 50.1 is 295.5 to 294.5.
    assert!(
        points.iter().all(|p| (294.4..=295.6).contains(&p.1)),
        "{path}"
    );
    // The widest point has the full half width of 144 around the centre 240.
    let widest = points.iter().map(|p| p.0).fold(0.0, f64::max);
    assert_eq!(widest, 384.0, "{path}");
}

#[test]
fn a_long_y_tick_label_is_inside_the_chart() {
    let line = || DataSeries::line(vec![0.0, 1.0], vec![16_000_000_000.0, 16_050_000_000.0]);
    let heat = DataSeries::Heatmap {
        data: vec![vec![1.0]],
        x_labels: None,
        y_labels: Some(vec!["a long row label".into()]),
    };
    let histogram = DataSeries::histogram([vec![1.0; 2], vec![2.0]].concat(), 2);
    for (chart, room) in [
        (Chart::new().add_series(line()), 0.0),
        // The rotated y axis label has its baseline at x = 15.
        (Chart::new().add_series(line()).y_label("bytes"), 14.0),
        (Chart::new().add_series(heat), 0.0),
        (
            Chart::new()
                .add_series(histogram)
                .add_series(line())
                .size(400.0, 300.0),
            0.0,
        ),
    ] {
        let svg = chart.to_svg().unwrap();
        for (x, label) in texts(&svg, "end") {
            // A digit is about 0.55 of the font size of 12. The row label is
            // about 67 pixels at its size of 9.6.
            let width = if label.contains(' ') {
                67.0
            } else {
                label.len() as f64 * 6.6
            };
            assert!(x - width >= room, "{label} ends at {x}");
        }
    }

    // A label that fits does not move the plot area, with a y label or without.
    let short = DataSeries::line(vec![0.0, 1.0], vec![0.0, 500_000.0]);
    for chart in [
        Chart::new().add_series(short.clone()),
        Chart::new().add_series(short).y_label("n"),
    ] {
        let svg = chart.to_svg().unwrap();
        assert!(texts(&svg, "end").iter().all(|(x, _)| *x == 55.0), "{svg}");
    }

    // Capital letters are wider than small ones.
    let svg = svg_of(DataSeries::Heatmap {
        data: vec![vec![1.0]],
        x_labels: None,
        y_labels: Some(vec!["MEAN DAILY LOAD".into()]),
    });
    assert!(texts(&svg, "end")[0].0 >= 90.0, "{svg}");

    // A very long label takes at most half of a small chart.
    let svg = Chart::new()
        .size(400.0, 300.0)
        .add_series(DataSeries::Heatmap {
            data: vec![vec![1.0], vec![2.0]],
            x_labels: None,
            y_labels: Some(vec!["x".repeat(500), "宽".repeat(8)]),
        })
        .to_svg()
        .unwrap();
    assert!(texts(&svg, "end").iter().all(|(x, _)| *x == 195.0), "{svg}");
}

#[test]
fn inputs_of_different_lengths_are_refused() {
    let v = |n: usize| (0..n).map(|i| i as f64).collect::<Vec<f64>>();
    let set = |n: usize| vec![("s".to_string(), v(n))];
    let heat = |x: usize, y: usize| DataSeries::Heatmap {
        data: vec![vec![1.0, 2.0]],
        x_labels: Some(names(x)),
        y_labels: Some(names(y)),
    };
    for series in [
        DataSeries::line(v(4), v(2)),
        DataSeries::line(v(2), v(4)),
        DataSeries::scatter(v(3), v(2)),
        DataSeries::area(v(2), v(0)),
        DataSeries::bar(names(2), v(3)),
        DataSeries::bar(names(3), v(2)),
        DataSeries::stacked_bar(names(2), set(3)),
        DataSeries::polar(names(3), set(2)),
        DataSeries::pie(names(3), v(2)),
        DataSeries::donut(names(3), v(2), 0.5),
        heat(3, 1),
        heat(2, 2),
    ] {
        let result = Chart::new().add_series(series.clone()).to_svg();
        assert!(
            matches!(result, Err(VizError::InvalidParameter(_))),
            "{series:?}: {result:?}"
        );
    }
    // Fewer labels than items are allowed: the other items have no label. A box
    // plot or violin also takes more labels than groups.
    for series in [
        DataSeries::pie(names(1), v(3)),
        DataSeries::box_plot(vec![v(2), v(2)], names(1)),
        DataSeries::violin(vec![v(2), v(2)], names(1)),
        DataSeries::box_plot(vec![v(2)], names(3)),
        DataSeries::violin(vec![v(2)], names(3)),
        heat(1, 0),
        // A short stacked bar dataset, and bars without labels.
        DataSeries::stacked_bar(names(2), set(1)),
        DataSeries::stacked_bar(vec![], set(2)),
        DataSeries::bar(vec![], v(1)),
    ] {
        assert!(Chart::new().add_series(series).to_svg().is_ok());
    }
}

#[test]
fn a_heatmap_with_many_rows_or_columns_has_cells_with_a_size() {
    let rows = svg_of(DataSeries::heatmap(vec![vec![1.0]; 20_000]));
    assert!(!rows.contains("height=\"0.0\""));
    let columns = svg_of(DataSeries::heatmap(vec![vec![1.0; 20_000]]));
    assert!(!columns.contains("width=\"0.0\""));
}

#[test]
fn the_labels_of_one_axis_have_one_form() {
    // The x tick labels have the anchor "middle", the y tick labels "end".
    let labels = |x: Vec<f64>, anchor: &str| -> Vec<String> {
        let y = x.clone();
        let svg = svg_of(DataSeries::line(x, y));
        texts(&svg, anchor)
            .iter()
            .map(|(_, t)| t.to_string())
            .collect()
    };
    let time = labels(vec![1.7e9, 1.7e9 + 7200.0], "middle");
    assert_eq!(time[0], "1700000000");
    assert!(time.iter().all(|l| !l.contains('e')), "{time:?}");
    assert_eq!(
        labels(vec![0.0, 1_000_000.0], "end"),
        ["0", "200000", "400000", "600000", "800000", "1000000"]
    );
    assert_eq!(
        labels(vec![0.0, 0.012], "end"),
        ["0", "0.002", "0.004", "0.006", "0.008", "0.01", "0.012"]
    );
    // One form is enough: the short one stays.
    assert_eq!(labels(vec![0.0, 4e6], "end")[1], "1.0e6");
    assert_eq!(labels(vec![-4e-3, 4e-3], "end")[0], "-4.0e-3");
}
