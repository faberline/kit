//! Axis configuration and nice-tick algorithm.

/// Axis configuration.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Axis {
    /// Optional axis label text.
    pub label: Option<String>,
    /// Optional lower limit of the axis, in data units.
    pub min: Option<f64>,
    /// Optional upper limit of the axis, in data units.
    pub max: Option<f64>,
    /// Wanted number of tick intervals. The default is 5.
    pub tick_count: usize,
}

impl Axis {
    /// Return the default value. It equals [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::label`] to `Some(label)`.
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Set [`Self::min`] to `Some(min)`.
    pub fn with_min(mut self, min: f64) -> Self {
        self.min = Some(min);
        self
    }

    /// Set [`Self::max`] to `Some(max)`.
    pub fn with_max(mut self, max: f64) -> Self {
        self.max = Some(max);
        self
    }

    /// Set [`Self::tick_count`].
    pub fn with_tick_count(mut self, tick_count: usize) -> Self {
        self.tick_count = tick_count;
        self
    }
}

impl Default for Axis {
    fn default() -> Self {
        Self {
            label: None,
            min: None,
            max: None,
            tick_count: 5,
        }
    }
}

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
    /// Distance between two ticks. The value is 1, 2 or 5 times a power of ten.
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

/// Compute "nice" tick marks for an axis range.
///
/// Based on the Wilkinson algorithm: finds a "nice" step size (1, 2, 5 × 10^k)
/// and rounds min/max to nice boundaries.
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
    if (data_max - data_min).abs() < 1e-15 {
        // Constant data
        let v = data_min;
        return TickInfo {
            min: v - 1.0,
            max: v + 1.0,
            ticks: vec![v - 1.0, v, v + 1.0],
            step: 1.0,
        };
    }

    let range = data_max - data_min;
    let rough_step = range / tick_count.max(1) as f64;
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

    if !nice_step.is_finite() || nice_step <= 0.0 || !nice_min.is_finite() || !nice_max.is_finite()
    {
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
    (v * p).round() / p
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
    if val.abs() < 1e-10 {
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
    fn test_nice_ticks_non_finite() {
        let info = nice_ticks(f64::INFINITY, f64::NEG_INFINITY, 5);
        assert!(info.ticks.is_empty());
    }
}
