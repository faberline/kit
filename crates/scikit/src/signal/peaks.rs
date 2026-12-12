//! Peak detection (scipy.signal.find_peaks equivalent).

/// A detected peak.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Peak {
    /// Index of the peak in the input array.
    pub index: usize,
    /// Value at the peak.
    pub height: f64,
    /// Prominence of the peak.
    pub prominence: f64,
}

/// Options for peak detection.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct PeakOptions {
    /// Minimum height for a peak.
    pub height: Option<f64>,
    /// Minimum distance between peaks (in samples).
    pub distance: Option<usize>,
    /// Minimum prominence.
    pub prominence: Option<f64>,
}

impl PeakOptions {
    /// Return the default value. It equals [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::height`] to `Some(height)`.
    pub fn with_height(mut self, height: f64) -> Self {
        self.height = Some(height);
        self
    }

    /// Set [`Self::distance`] to `Some(distance)`.
    pub fn with_distance(mut self, distance: usize) -> Self {
        self.distance = Some(distance);
        self
    }

    /// Set [`Self::prominence`] to `Some(prominence)`.
    pub fn with_prominence(mut self, prominence: f64) -> Self {
        self.prominence = Some(prominence);
        self
    }
}

/// Find peaks in a 1D signal.
///
/// The filters run in the order of SciPy: height, distance, prominence.
/// A flat top counts as one peak at its middle sample. When two peaks with the same height
/// are nearer than `distance`, the later one stays. SciPy does not fix this choice.
pub fn find_peaks(data: &[f64], options: &PeakOptions) -> Vec<Peak> {
    if data.len() < 3 {
        return vec![];
    }

    // Find all local maxima. A flat top is one peak at its middle sample,
    // as in SciPy `_local_maxima_1d`.
    let mut candidates: Vec<(usize, f64)> = Vec::new();
    let last = data.len() - 1;
    let mut i = 1;
    while i < last {
        if data[i - 1] < data[i] {
            let mut ahead = i + 1;
            while ahead < last && data[ahead] == data[i] {
                ahead += 1;
            }
            if data[ahead] < data[i] {
                let mid = (i + ahead - 1) / 2;
                candidates.push((mid, data[mid]));
                i = ahead;
            }
        }
        i += 1;
    }

    // Filter by height
    if let Some(min_h) = options.height {
        candidates.retain(|&(_, h)| h >= min_h);
    }

    // The prominence is the height above the higher of the two bases.
    let left = lowest_before_higher(data.iter());
    let right = lowest_before_higher(data.iter().rev());
    let mut peaks: Vec<Peak> = candidates
        .iter()
        .map(|&(idx, h)| Peak {
            index: idx,
            height: h,
            prominence: h - left[idx].max(right[last - idx]),
        })
        .collect();

    // Filter by distance (keep highest peaks first)
    if let Some(min_dist) = options.distance {
        let mut order: Vec<usize> = (0..peaks.len()).collect();
        order.sort_by(|&a, &b| {
            crate::cmp_nan_last(peaks[b].height, peaks[a].height).then(b.cmp(&a))
        });
        let mut keep = vec![true; peaks.len()];
        // The peaks are in index order, so only the neighbours can be too near. A kept peak
        // removes only lower ones: a higher one that is near has removed it before.
        for i in order {
            if !keep[i] {
                continue;
            }
            let near = |j: &usize| peaks[i].index.abs_diff(peaks[*j].index) < min_dist;
            (0..i).rev().take_while(near).for_each(|j| keep[j] = false);
            (i + 1..peaks.len())
                .take_while(near)
                .for_each(|j| keep[j] = false);
        }
        let filtered: Vec<Peak> = peaks
            .into_iter()
            .zip(keep.iter())
            .filter(|(_, &k)| k)
            .map(|(p, _)| p)
            .collect();
        peaks = filtered;
    }

    // Filter by prominence
    if let Some(min_p) = options.prominence {
        peaks.retain(|p| p.prominence >= min_p);
    }

    // Sort by index for consistent output
    peaks.sort_by_key(|p| p.index);
    peaks
}

/// For each sample, the lowest value from that sample back to the first one that is higher.
///
/// The stack holds the samples that no later one has passed, so the cost is linear. A scan for
/// each peak is quadratic when many peaks have the same height (#1661). A NaN is skipped.
fn lowest_before_higher<'a>(data: impl Iterator<Item = &'a f64>) -> Vec<f64> {
    let mut stack: Vec<(f64, f64)> = Vec::new();
    data.map(|&v| {
        let mut low = v;
        while let Some(&(_, below)) = stack.last().filter(|top| top.0 <= v) {
            low = low.min(below);
            stack.pop();
        }
        if !v.is_nan() {
            stack.push((v, low));
        }
        low
    })
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The prominence of a scan from the peak to each side.
    fn scanned_prominence(data: &[f64], at: usize) -> f64 {
        let side = |values: &mut dyn Iterator<Item = &f64>| {
            let mut low = data[at];
            for &v in values {
                low = low.min(v);
                if v > data[at] {
                    break;
                }
            }
            low
        };
        let left = side(&mut data[..at].iter().rev());
        let right = side(&mut data[at + 1..].iter());
        data[at] - left.max(right)
    }

    #[test]
    fn the_prominence_equals_the_one_of_a_full_scan() {
        let mut seed = 11u64;
        for levels in [2, 5, 1000] {
            let data: Vec<f64> = (0..600)
                .map(|i| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    if i % 97 == 5 {
                        f64::NAN
                    } else {
                        ((seed >> 33) % levels) as f64
                    }
                })
                .collect();
            let peaks = find_peaks(&data, &PeakOptions::new());
            assert!(peaks.len() > 50);
            for p in peaks {
                assert_eq!(p.prominence, scanned_prominence(&data, p.index), "{p:?}");
            }
        }
    }

    /// A scan for each peak needs about 1e11 steps here (#1661).
    #[test]
    fn many_peaks_of_the_same_height_have_a_linear_cost() {
        let data: Vec<f64> = (0..600_001).map(|i| f64::from(i % 2)).collect();
        let peaks = find_peaks(&data, &PeakOptions::new());
        assert_eq!(peaks.len(), 300_000);
        assert!(peaks.iter().all(|p| p.prominence == 1.0));
    }

    /// The distance filter looks only at the neighbours. It keeps the same peaks as a
    /// comparison of all pairs, from the highest peak to the lowest (#1647).
    #[test]
    fn the_distance_filter_keeps_the_peaks_of_the_full_comparison() {
        let mut seed = 7u64;
        for distance in [0, 1, 2, 3, 7, 50, 1000] {
            let data: Vec<f64> = (0..400)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (seed >> 60) as f64
                })
                .collect();
            let mut all: Vec<(usize, f64)> = find_peaks(&data, &PeakOptions::new())
                .iter()
                .map(|p| (p.index, p.height))
                .collect();
            all.sort_by(|a, b| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0)));
            let mut want: Vec<usize> = Vec::new();
            for (index, _) in all {
                if want.iter().all(|w| w.abs_diff(index) >= distance) {
                    want.push(index);
                }
            }
            want.sort_unstable();
            let got = find_peaks(&data, &PeakOptions::new().with_distance(distance));
            let got: Vec<usize> = got.iter().map(|p| p.index).collect();
            assert_eq!(got, want, "distance {distance}");
        }
    }

    #[test]
    fn distance_filter_keeps_rightmost_of_equal_peaks() {
        let opts = PeakOptions::new().with_distance(3);
        let p = find_peaks(&[0.0, 1.0, 0.0, 1.0, 0.0], &opts);
        assert_eq!(p.iter().map(|p| p.index).collect::<Vec<_>>(), vec![3]);
        let p = find_peaks(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], &opts);
        assert_eq!(p.iter().map(|p| p.index).collect::<Vec<_>>(), vec![1, 5]);
    }

    #[test]
    fn test_find_peaks_simple() {
        let data = vec![0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0];
        let peaks = find_peaks(&data, &PeakOptions::default());
        assert_eq!(peaks.len(), 3);
        assert_eq!(peaks[0].index, 1);
        assert_eq!(peaks[1].index, 3);
        assert_eq!(peaks[2].index, 5);
    }

    #[test]
    fn test_find_peaks_height_filter() {
        let data = vec![0.0, 1.0, 0.0, 5.0, 0.0, 2.0, 0.0];
        let peaks = find_peaks(
            &data,
            &PeakOptions {
                height: Some(3.0),
                ..Default::default()
            },
        );
        assert_eq!(peaks.len(), 1);
        assert_eq!(peaks[0].index, 3);
    }

    #[test]
    fn test_find_peaks_distance_filter() {
        let data = vec![0.0, 3.0, 0.0, 2.0, 0.0, 5.0, 0.0];
        let peaks = find_peaks(
            &data,
            &PeakOptions {
                distance: Some(3),
                ..Default::default()
            },
        );
        // Should keep peaks at index 5 (highest) and 1 (distance >= 3 from 5)
        assert!(peaks.len() <= 3);
        assert!(peaks.iter().any(|p| p.index == 5));
    }

    #[test]
    fn test_find_peaks_empty() {
        let data = vec![1.0, 2.0];
        let peaks = find_peaks(&data, &PeakOptions::default());
        assert!(peaks.is_empty());
    }

    #[test]
    fn test_find_peaks_prominence_filter() {
        // Peak 1 has prominence 1 and peak 3 has prominence 5.
        let data = vec![0.0, 1.0, 0.0, 5.0, 0.0];
        let peaks = find_peaks(
            &data,
            &PeakOptions {
                prominence: Some(2.0),
                ..Default::default()
            },
        );
        let idx: Vec<usize> = peaks.iter().map(|p| p.index).collect();
        assert_eq!(idx, vec![3]);
    }

    fn indexes(data: &[f64], options: &PeakOptions) -> Vec<usize> {
        find_peaks(data, options).iter().map(|p| p.index).collect()
    }

    #[test]
    fn distance_filter_runs_before_prominence_filter() {
        // scipy.signal.find_peaks(x, distance=3, prominence=1.0) -> [7]
        let data = [0.0, 3.0, 0.0, 4.0, 3.9, 3.9, 3.9, 10.0, 0.0];
        let options = PeakOptions::new().with_distance(3).with_prominence(1.0);
        assert_eq!(indexes(&data, &options), vec![7]);
    }

    #[test]
    fn flat_peak_is_reported_at_its_middle() {
        let options = PeakOptions::default();
        // scipy.signal.find_peaks([0, 2, 2, 0]) -> [1]
        assert_eq!(indexes(&[0.0, 2.0, 2.0, 0.0], &options), vec![1]);
        // scipy.signal.find_peaks([0, 2, 2, 2, 0]) -> [2]
        assert_eq!(indexes(&[0.0, 2.0, 2.0, 2.0, 0.0], &options), vec![2]);
        let peaks = find_peaks(&[0.0, 2.0, 2.0, 0.0], &options);
        assert_eq!(peaks[0].height, 2.0);
        assert_eq!(peaks[0].prominence, 2.0);
        // A flat top that rises again, or that reaches the end, is not a peak.
        assert!(indexes(&[0.0, 2.0, 2.0, 3.0, 0.0], &options) == vec![3]);
        assert!(indexes(&[0.0, 2.0, 2.0], &options).is_empty());
    }
}
