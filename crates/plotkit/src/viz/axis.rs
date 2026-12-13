//! Nice-tick algorithm for axis labels.

/// Computed tick positions and labels for rendering.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TickInfo {
    /// Lower bound of the axis after rounding to a nice value.
    pub min: f64,
    /// Upper bound of the axis after rounding to a nice value.
    pub max: f64,
    /// Tick positions from `min` to `max`, in steps of `step`. The list is empty if the input is not finite.
    pub ticks: Vec<f64>,
    /// Distance between two ticks. The value is 1, 2 or 5 times a power of ten,
    /// or half of the range when the range is near the limit of `f64`.
    pub step: f64,
}

impl TickInfo {
    /// Create tick information from the axis bounds, the tick positions and
    /// the step. [`nice_ticks`] computes these values from a data range.
    pub fn new(min: f64, max: f64, ticks: Vec<f64>, step: f64) -> Self {
        Self {
            min,
            max,
            ticks,
            step,
        }
    }
}

/// True when `min` and `max` are the same value for the chart, so the data
/// is constant. The test is relative to the size of the values, not to an
/// absolute limit, so data near 1e-16 still has a range.
pub(crate) fn is_constant_range(min: f64, max: f64) -> bool {
    let range = (max - min).abs();
    range.is_finite() && range <= f64::EPSILON * min.abs().max(max.abs())
}

/// The position of `v` in the range, as a part of `max - min`. It is 0.5 for
/// constant data. A range of finite values that is too large for `f64` is
/// measured at half the scale.
pub(crate) fn fraction(v: f64, min: f64, max: f64) -> f64 {
    if is_constant_range(min, max) {
        return 0.5;
    }
    let range = max - min;
    if range.is_finite() {
        (v - min) / range
    } else {
        (v / 2.0 - min / 2.0) / (max / 2.0 - min / 2.0)
    }
}

/// The most ticks that [`nice_ticks`] aims for. A larger `tick_count` is lowered to this value.
const MAX_TICK_COUNT: usize = 1000;

/// Compute "nice" tick marks for an axis range.
///
/// Based on the Wilkinson algorithm: finds a "nice" step size (1, 2, 5 × 10^k)
/// and rounds min/max to nice boundaries. A `tick_count` above 1000 is lowered to 1000.
///
/// # Examples
///
/// ```
/// use plotkit::viz::axis::nice_ticks;
///
/// let info = nice_ticks(0.0, 100.0, 5);
/// assert_eq!(info.step, 20.0);
/// assert_eq!(info.ticks, vec![0.0, 20.0, 40.0, 60.0, 80.0, 100.0]);
/// ```
pub fn nice_ticks(data_min: f64, data_max: f64, tick_count: usize) -> TickInfo {
    if is_constant_range(data_min, data_max) {
        // Constant data
        // The end ticks drop float noise, so `v - 1.0` is 0 and not -1.1e-16 for v = 1 - 1e-16.
        let v = data_min;
        let (low, high) = (clean(v - 1.0, 1e-9), clean(v + 1.0, 1e-9));
        return TickInfo {
            min: low,
            max: high,
            ticks: vec![low, v, high],
            step: 1.0,
        };
    }

    let range = data_max - data_min;
    let rough_step = range / tick_count.clamp(1, MAX_TICK_COUNT) as f64;
    let mag = 10.0_f64.powf(rough_step.log10().floor());
    let norm = rough_step / mag;

    let nice_step = if norm <= 1.5 {
        1.0 * mag
    } else if norm <= 3.5 {
        2.0 * mag
    } else if norm <= 7.5 {
        5.0 * mag
    } else {
        10.0 * mag
    };

    let nice_min = clean((data_min / nice_step).floor() * nice_step, nice_step);
    let nice_max = clean((data_max / nice_step).ceil() * nice_step, nice_step);

    // Infinite or NaN when a bound is, and when only the range is too large.
    if !nice_step.is_finite() || nice_step <= 0.0 || !(nice_max - nice_min).is_finite() {
        if data_min.is_finite() && data_max.is_finite() {
            // The nice bounds overflow, so the axis ends at the data.
            return TickInfo {
                min: data_min,
                max: data_max,
                ticks: vec![data_min, data_min / 2.0 + data_max / 2.0, data_max],
                step: data_max / 2.0 - data_min / 2.0,
            };
        }
        return TickInfo {
            min: nice_min,
            max: nice_max,
            ticks: Vec::new(),
            step: nice_step,
        };
    }

    let n = ((nice_max - nice_min) / nice_step).round() as usize;
    let ticks: Vec<f64> = (0..=n)
        .map(|i| clean(nice_min + i as f64 * nice_step, nice_step))
        .collect();

    TickInfo {
        min: nice_min,
        max: nice_max,
        ticks,
        step: nice_step,
    }
}

/// Round `v` to a few decimals more than the step needs, to drop float noise.
fn clean(v: f64, step: f64) -> f64 {
    let decimals = (-step.log10().floor()).max(0.0) as i32 + 1;
    let p = 10f64.powi(decimals);
    let scaled = v * p;
    if !p.is_finite() || !scaled.is_finite() {
        // The scale would overflow: the value is too large or the step too small
        // for float noise to matter, so keep the value as it is.
        return v;
    }
    scaled.round() / p
}

impl TickInfo {
    /// The label of a tick of this axis: [`format_tick`], or the whole value when
    /// that text is too short for the step. Without this, each tick of an axis
    /// from 2 000 000 to 2 050 000 has the label `2.0e6` (#1659).
    ///
    /// All labels of one axis have the same form. The whole value is used for
    /// each tick when one short text is too short, or when only some of the
    /// ticks have an exponent (#1707).
    pub(crate) fn label(&self, tick: f64) -> String {
        if self.has_short_labels() {
            format_tick(tick)
        } else if tick == 0.0 {
            "0".to_string()
        } else if (1e-5..1e15).contains(&tick.abs()) {
            tick.to_string()
        } else {
            format!("{tick:e}")
        }
    }

    /// True when [`format_tick`] gives a good label for each tick.
    fn has_short_labels(&self) -> bool {
        let (mut plain, mut exponent) = (false, false);
        self.ticks.iter().all(|&tick| {
            let short = format_tick(tick);
            if tick != 0.0 {
                exponent |= short.contains('e');
                plain |= !short.contains('e');
            }
            let shown: f64 = short.parse().unwrap_or(tick);
            (shown - tick).abs() <= self.step.abs() * 0.01
        }) && !(plain && exponent)
    }
}

/// Format a tick value for display.
///
/// # Examples
///
/// ```
/// use plotkit::viz::axis::format_tick;
///
/// assert_eq!(format_tick(0.0), "0");
/// assert_eq!(format_tick(100.0), "100");
/// assert_eq!(format_tick(3.5), "3.5");
/// ```
pub fn format_tick(val: f64) -> String {
    if val == 0.0 {
        "0".to_string()
    } else if val.abs() >= 1e6 || (val.abs() < 0.01 && val.abs() > 0.0) {
        format!("{:.1e}", val)
    } else if (val - val.round()).abs() < 1e-10 {
        format!("{:.0}", val)
    } else {
        format!("{}", (val * 1e6).round() / 1e6)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each tick has its own label, and the label shows the value (#1659).
    #[test]
    fn labels_show_the_value_of_each_tick() {
        for (min, max) in [
            (2e6, 2.05e6),
            (1.7e9, 1.7e9 + 7200.0),
            (-3.0004e7, -3e7),
            (0.00121, 0.00124),
            (1.0, 1.0 + 4e-7),
            (3e20, 3.0001e20),
            (1.00001e-9, 1.00002e-9),
            (0.0, 100.0),
            (0.0, 5e6),
        ] {
            let info = nice_ticks(min, max, 5);
            let labels: Vec<_> = info.ticks.iter().map(|&t| info.label(t)).collect();
            for (label, tick) in labels.iter().zip(&info.ticks) {
                let shown: f64 = label.parse().unwrap();
                assert!((shown - tick).abs() <= info.step * 0.01, "{labels:?}");
            }
            for pair in labels.windows(2) {
                assert_ne!(pair[0], pair[1], "{labels:?}");
            }
        }
        let info = nice_ticks(2e6, 2.05e6, 5);
        assert_eq!(info.label(2.01e6), "2010000");
        assert_eq!(nice_ticks(0.0, 5e6, 5).label(2e6), "2.0e6");
        assert_eq!(
            nice_ticks(3e20, 3.0001e20, 5).label(3.00002e20),
            "3.00002e20"
        );
    }

    #[test]
    fn test_nice_ticks_basic() {
        let info = nice_ticks(0.0, 100.0, 5);
        assert!(info.min <= 0.0);
        assert!(info.max >= 100.0);
        assert!(info.ticks.len() >= 3);
        // Step should be "nice" (20 for 0-100 with 5 ticks)
        assert!([10.0, 20.0, 25.0, 50.0].contains(&info.step));
    }

    #[test]
    fn test_nice_ticks_small_range() {
        let info = nice_ticks(0.1, 0.9, 5);
        assert!(info.step > 0.0);
        assert!(info.ticks.len() >= 3);
    }

    #[test]
    fn test_nice_ticks_negative() {
        let info = nice_ticks(-50.0, 50.0, 5);
        assert!(info.min <= -50.0);
        assert!(info.max >= 50.0);
    }

    #[test]
    fn test_nice_ticks_constant() {
        let info = nice_ticks(5.0, 5.0, 5);
        assert_eq!(info.ticks.len(), 3);
    }

    #[test]
    fn test_format_tick() {
        assert_eq!(format_tick(0.0), "0");
        assert_eq!(format_tick(100.0), "100");
        assert_eq!(format_tick(3.5), "3.5");
    }

    #[test]
    fn test_nice_ticks_no_float_noise() {
        let info = nice_ticks(0.0, 0.3, 5);
        assert_eq!(info.ticks.len(), 7);
        let labels: Vec<String> = info.ticks.iter().map(|&t| format_tick(t)).collect();
        assert_eq!(labels, ["0", "0.05", "0.1", "0.15", "0.2", "0.25", "0.3"]);
        assert_eq!(info.max, 0.3);
    }

    #[test]
    fn test_format_tick_quarter() {
        assert_eq!(format_tick(0.25), "0.25");
    }

    #[test]
    fn test_format_tick_noise() {
        assert_eq!(format_tick(0.1 + 0.2), "0.3");
    }

    #[test]
    fn a_small_tick_is_not_shown_as_zero() {
        assert_eq!(format_tick(5e-11), "5.0e-11");
        assert_eq!(format_tick(-5e-11), "-5.0e-11");
        assert_eq!(format_tick(0.0), "0");
        let info = nice_ticks(1e-11, 4e-11, 5);
        let labels: Vec<String> = info.ticks.iter().map(|&t| format_tick(t)).collect();
        let mut distinct = labels.clone();
        distinct.sort();
        distinct.dedup();
        assert_eq!(distinct.len(), labels.len(), "{labels:?}");
    }

    #[test]
    fn a_tiny_range_is_not_constant_data() {
        let info = nice_ticks(1e-16, 9e-16, 5);
        assert!(info.ticks.len() >= 3);
        assert!(info.max < 1e-14, "{info:?}");
        assert!(info.ticks.windows(2).all(|w| w[0] < w[1]));
        // Equal values and values that differ by one rounding step are constant.
        assert_eq!(nice_ticks(2.0, 2.0, 5).ticks, vec![1.0, 2.0, 3.0]);
        assert_eq!(nice_ticks(1.0, 1.0 + f64::EPSILON, 5).step, 1.0);
        assert!(!is_constant_range(f64::NAN, 1.0));
        assert!(!is_constant_range(0.0, f64::INFINITY));
    }

    #[test]
    fn extreme_ranges_give_finite_ticks() {
        let big = nice_ticks(0.0, 1e308, 5);
        assert!(big.max.is_finite() && big.max >= 1e308, "{big:?}");
        assert!(big.ticks.len() >= 2);
        let small = nice_ticks(0.0, 1e-307, 5);
        assert!(small.min.is_finite() && small.max.is_finite(), "{small:?}");
        assert!(small.ticks.len() >= 2);
        let svg = crate::viz::Chart::new()
            .add_series(crate::viz::DataSeries::line(
                vec![1.0, 2.0],
                vec![0.0, 1e-307],
            ))
            .to_svg();
        assert!(!svg.unwrap().contains("NaN"));
    }

    #[test]
    fn a_range_near_the_f64_limit_has_finite_ticks() {
        let m = f64::MAX;
        let info = nice_ticks(-m, m, 5);
        assert_eq!((info.min, info.max, info.step), (-m, m, m));
        assert_eq!(info.ticks, vec![-m, 0.0, m]);
        assert_eq!(fraction(0.0, -m, m), 0.5);
        assert_eq!(fraction(m, -m, m), 1.0);
        assert_eq!(fraction(3.0, 1.0, 5.0), 0.5);
        assert_eq!(fraction(1e300, 1e300, 1e300), 0.5);
        use crate::viz::DataSeries as D;
        let y = vec![-m, 0.0, m];
        let labels = || vec!["a".to_string(), "b".to_string(), "c".to_string()];
        for s in [
            D::line(y.clone(), y.clone()),
            D::area(y.clone(), y.clone()),
            D::bar(labels(), y.clone()),
            D::box_plot(vec![y.clone()], labels()),
            D::violin(vec![y.clone()], labels()),
            D::violin(vec![vec![1e300]], labels()),
            D::histogram(vec![1.0, m], 7),
            D::stacked_bar(
                labels(),
                vec![("s".to_string(), y.clone()), ("t".to_string(), y.clone())],
            ),
            D::heatmap(vec![y.clone()]),
            D::surface_3d(
                vec![0.0, 1.0, 2.0],
                vec![0.0, 1.0],
                vec![y.clone(), y.clone()],
            ),
            // A flat surface has no height range.
            D::surface_3d(vec![0.0, 1.0], vec![0.0, 1.0], vec![vec![1.0; 2]; 2]),
        ] {
            let svg = crate::viz::Chart::new().add_series(s).to_svg().unwrap();
            assert!(!svg.contains("NaN") && !svg.contains("inf"), "{svg}");
        }
    }

    /// The bounds are finite here, but not the range between them (#1690).
    #[test]
    fn few_ticks_near_the_f64_limit_do_not_panic() {
        for count in 0..4 {
            for (min, max) in [
                (-1.0, 1e308),
                (-1e308, 1.0),
                (-1e308, 1e308),
                (0.0, 1.7e308),
            ] {
                let info = nice_ticks(min, max, count);
                assert!((2..=20).contains(&info.ticks.len()), "{info:?}");
                assert!(info.ticks.iter().all(|t| t.is_finite()), "{info:?}");
                assert!(info.min <= min && info.max >= max, "{info:?}");
            }
        }
    }

    #[test]
    fn a_huge_tick_count_is_capped() {
        let info = nice_ticks(0.0, 1.0, usize::MAX);
        assert!(info.ticks.len() <= 2100, "{}", info.ticks.len());
        assert!(info.ticks.len() >= 2);
    }

    #[test]
    fn constant_data_with_float_noise_has_clean_end_ticks() {
        let v = 0.7 + 0.2 + 0.1;
        let info = nice_ticks(v, v, 5);
        let labels: Vec<String> = info.ticks.iter().map(|&t| format_tick(t)).collect();
        assert_eq!(labels, ["0", "1", "2"]);
        assert_eq!(info.min, info.ticks[0]);
        assert_eq!(info.max, info.ticks[2]);
    }

    #[test]
    fn test_nice_ticks_non_finite() {
        let info = nice_ticks(f64::INFINITY, f64::NEG_INFINITY, 5);
        assert!(info.ticks.is_empty());
    }
}
