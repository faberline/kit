//! Distance metrics and distance matrix computation.

/// Euclidean distance between two points.
///
/// # Panics
///
/// Panics if the two points have different dimensions.
///
/// # Examples
///
/// ```
/// use scikit::spatial::euclidean;
///
/// assert!((euclidean(&[0.0, 0.0], &[3.0, 4.0]) - 5.0).abs() < 1e-12);
/// ```
pub fn euclidean(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

/// Manhattan (L1) distance between two points.
///
/// # Panics
///
/// Panics if `a` and `b` have different lengths.
pub fn manhattan(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum()
}

/// Chebyshev (L-infinity) distance between two points.
///
/// The result is NaN when a component difference is NaN, as in SciPy.
///
/// # Panics
///
/// Panics if `a` and `b` have different lengths.
pub fn chebyshev(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, |m, d| {
            if d.is_nan() || m.is_nan() {
                f64::NAN
            } else {
                m.max(d)
            }
        })
}

/// Minkowski distance of order `p` between two points.
///
/// # Panics
///
/// Panics if `a` and `b` differ in length, or if `p` is below 1 or NaN.
pub fn minkowski(a: &[f64], b: &[f64], p: f64) -> f64 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    assert!(p >= 1.0, "p must be >= 1");
    if p.is_infinite() {
        return chebyshev(a, b);
    }
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs().powf(p))
        .sum::<f64>()
        .powf(1.0 / p)
}

/// Cosine distance: 1 - cosine_similarity.
///
/// The result is clipped to [0, 2]. A zero vector gives 1. A small non-zero
/// vector is not treated as zero, and a very large vector does not overflow.
/// The result is NaN when an element is NaN, as in SciPy.
///
/// # Panics
///
/// Panics if `a` and `b` differ in length.
pub fn cosine_distance(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    // Scale each vector by its largest absolute element. The squares then
    // neither overflow nor underflow, and the angle does not change.
    if a.iter().chain(b.iter()).any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let scale_a = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let scale_b = b.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if scale_a == 0.0 || scale_b == 0.0 {
        return 1.0;
    }
    let dot: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x / scale_a) * (y / scale_b))
        .sum();
    let norm_a: f64 = a.iter().map(|x| (x / scale_a).powi(2)).sum::<f64>().sqrt();
    let norm_b: f64 = b.iter().map(|x| (x / scale_b).powi(2)).sum::<f64>().sqrt();
    (1.0 - dot / (norm_a * norm_b)).clamp(0.0, 2.0)
}

/// Compute pairwise distance matrix (condensed form) for a set of points.
///
/// Returns a condensed distance vector of length n*(n-1)/2,
/// where n is the number of points.
///
/// The metric is `"euclidean"`, `"manhattan"` (or `"cityblock"`),
/// `"chebyshev"` or `"cosine"`.
///
/// # Panics
///
/// Panics on another metric name, as `scipy.spatial.distance.pdist` raises
/// `ValueError`. Panics if two points have different dimensions.
pub fn pdist(points: &[Vec<f64>], metric: &str) -> Vec<f64> {
    let distance = metric_fn(metric);
    let n = points.len();
    let mut result = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    for i in 0..n {
        for j in i + 1..n {
            result.push(distance(&points[i], &points[j]));
        }
    }
    result
}

/// Compute distance matrix between two sets of points.
///
/// Returns a flattened row-major matrix of shape (m, n). The metrics are
/// the same as for [`pdist`].
///
/// # Panics
///
/// Panics on an unknown metric name, as `scipy.spatial.distance.cdist`
/// raises `ValueError`. Panics if two points have different dimensions.
pub fn cdist(xa: &[Vec<f64>], xb: &[Vec<f64>], metric: &str) -> Vec<f64> {
    let distance = metric_fn(metric);
    let m = xa.len();
    let n = xb.len();
    let mut result = Vec::with_capacity(m * n);
    for a in xa {
        for b in xb {
            result.push(distance(a, b));
        }
    }
    result
}

/// The distance function for a metric name.
fn metric_fn(metric: &str) -> fn(&[f64], &[f64]) -> f64 {
    match metric {
        "euclidean" => euclidean,
        "manhattan" | "cityblock" => manhattan,
        "chebyshev" => chebyshev,
        "cosine" => cosine_distance,
        _ => panic!("Unknown Distance Metric: {metric}"),
    }
}

/// Convert condensed distance vector to full square distance matrix (flattened).
///
/// # Panics
///
/// Panics if the length of `condensed` is not `n * (n - 1) / 2` for a whole
/// number `n`.
pub fn squareform(condensed: &[f64]) -> Vec<f64> {
    // n*(n-1)/2 = len => n = (1 + sqrt(1 + 8*len)) / 2
    let len = condensed.len();
    let n = ((1.0 + (1.0 + 8.0 * len as f64).sqrt()) / 2.0).round() as usize;
    assert_eq!(n * (n - 1) / 2, len, "invalid condensed vector length");

    let mut matrix = vec![0.0; n * n];
    let mut idx = 0;
    for i in 0..n {
        for j in i + 1..n {
            matrix[i * n + j] = condensed[idx];
            matrix[j * n + i] = condensed[idx];
            idx += 1;
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "dimension mismatch")]
    fn minkowski_panics_for_different_lengths() {
        minkowski(&[1.0, 2.0], &[1.0], 2.0);
    }

    #[test]
    #[should_panic(expected = "p must be >= 1")]
    fn minkowski_panics_for_p_below_one() {
        minkowski(&[1.0], &[2.0], 0.5);
    }

    #[test]
    #[should_panic(expected = "p must be >= 1")]
    fn minkowski_panics_for_nan_p() {
        minkowski(&[1.0], &[2.0], f64::NAN);
    }

    #[test]
    #[should_panic(expected = "dimension mismatch")]
    fn cosine_distance_panics_for_different_lengths() {
        cosine_distance(&[1.0, 2.0], &[1.0]);
    }

    #[test]
    fn cosine_distance_does_not_overflow_or_underflow() {
        assert_eq!(cosine_distance(&[1e200, 0.0], &[1e200, 0.0]), 0.0);
        assert_eq!(cosine_distance(&[1e-200, 0.0], &[1e-200, 0.0]), 0.0);
        assert_eq!(cosine_distance(&[1e200, 0.0], &[-1e200, 0.0]), 2.0);
        assert!((cosine_distance(&[1e200, 0.0], &[0.0, 1e-200]) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn cosine_distance_of_identical_small_vectors_is_zero() {
        assert_eq!(cosine_distance(&[1e-16, 0.0], &[1e-16, 0.0]), 0.0);
        assert_eq!(cosine_distance(&[1e-16, 0.0], &[-1e-16, 0.0]), 2.0);
    }

    #[test]
    fn pdist_of_no_points_or_one_point_is_empty() {
        assert!(super::pdist(&[], "euclidean").is_empty());
        assert!(super::pdist(&[vec![1.0, 2.0]], "euclidean").is_empty());
    }

    #[test]
    #[should_panic(expected = "dimension mismatch")]
    fn manhattan_panics_for_different_lengths() {
        manhattan(&[1.0], &[1.0, 2.0]);
    }

    #[test]
    #[should_panic(expected = "dimension mismatch")]
    fn chebyshev_panics_for_different_lengths() {
        chebyshev(&[1.0], &[1.0, 2.0]);
    }

    #[test]
    #[should_panic(expected = "dimension mismatch")]
    fn pdist_panics_for_points_of_different_dimensions() {
        super::pdist(&[vec![0.0], vec![0.0, 1.0]], "euclidean");
    }

    #[test]
    #[should_panic(expected = "dimension mismatch")]
    fn cdist_panics_for_points_of_different_dimensions() {
        super::cdist(&[vec![0.0]], &[vec![0.0, 1.0]], "euclidean");
    }

    #[test]
    #[should_panic(expected = "invalid condensed vector length")]
    fn squareform_panics_for_an_invalid_length() {
        super::squareform(&[1.0, 2.0]);
    }

    #[test]
    #[should_panic(expected = "Unknown Distance Metric: mahalanobis")]
    fn pdist_refuses_an_unknown_metric() {
        super::pdist(&[vec![0.0], vec![1.0]], "mahalanobis");
    }

    #[test]
    #[should_panic(expected = "Unknown Distance Metric: foo")]
    fn cdist_refuses_an_unknown_metric() {
        super::cdist(&[vec![0.0]], &[vec![1.0]], "foo");
    }

    #[test]
    fn an_unknown_metric_is_refused_also_for_no_points() {
        let result = std::panic::catch_unwind(|| super::pdist(&[], "foo"));
        assert!(result.is_err());
    }

    #[test]
    fn cityblock_is_manhattan() {
        let p = [vec![0.0, 0.0], vec![1.0, 2.0]];
        assert_eq!(super::pdist(&p, "cityblock"), vec![3.0]);
        assert_eq!(super::cdist(&p[..1], &p[1..], "manhattan"), vec![3.0]);
    }

    #[test]
    fn test_euclidean() {
        let a = vec![0.0, 0.0];
        let b = vec![3.0, 4.0];
        assert!((euclidean(&a, &b) - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_manhattan() {
        let a = vec![0.0, 0.0];
        let b = vec![3.0, 4.0];
        assert!((manhattan(&a, &b) - 7.0).abs() < 1e-10);
    }

    #[test]
    fn test_chebyshev() {
        let a = vec![0.0, 0.0];
        let b = vec![3.0, 4.0];
        assert!((chebyshev(&a, &b) - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_minkowski_p2_eq_euclidean() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        assert!((minkowski(&a, &b, 2.0) - euclidean(&a, &b)).abs() < 1e-10);
    }

    #[test]
    fn test_minkowski_p1_eq_manhattan() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        assert!((minkowski(&a, &b, 1.0) - manhattan(&a, &b)).abs() < 1e-10);
    }

    #[test]
    fn test_cosine_distance() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        assert!((cosine_distance(&a, &b) - 1.0).abs() < 1e-10);

        let c = vec![1.0, 0.0];
        assert!((cosine_distance(&a, &c) - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_pdist() {
        let pts = vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]];
        let d = pdist(&pts, "euclidean");
        assert_eq!(d.len(), 3); // 3 choose 2
        assert!((d[0] - 1.0).abs() < 1e-10); // (0,0)-(1,0)
        assert!((d[1] - 1.0).abs() < 1e-10); // (0,0)-(0,1)
        assert!((d[2] - 2.0_f64.sqrt()).abs() < 1e-10); // (1,0)-(0,1)
    }

    #[test]
    fn test_cdist() {
        let xa = vec![vec![0.0, 0.0], vec![1.0, 1.0]];
        let xb = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let d = cdist(&xa, &xb, "euclidean");
        assert_eq!(d.len(), 4); // 2x2
        assert!((d[0] - 1.0).abs() < 1e-10); // (0,0)-(1,0)
        assert!((d[1] - 1.0).abs() < 1e-10); // (0,0)-(0,1)
    }

    #[test]
    fn test_squareform() {
        let condensed = vec![1.0, 2.0, 3.0]; // 3 points
        let sq = squareform(&condensed);
        assert_eq!(sq.len(), 9); // 3x3
        assert!((sq[0] - 0.0).abs() < 1e-10); // diagonal
        assert!((sq[1] - 1.0).abs() < 1e-10); // (0,1)
        assert!((sq[3] - 1.0).abs() < 1e-10); // (1,0) symmetric
    }

    #[test]
    fn test_minkowski_infinite_order_equals_chebyshev() {
        // max(|1-4|, |2-0|, |3-3|) = 3
        let d = minkowski(&[1.0, 2.0, 3.0], &[4.0, 0.0, 3.0], f64::INFINITY);
        assert_eq!(d, 3.0);
    }

    #[test]
    fn test_cosine_distance_with_zero_vector_is_one() {
        // A zero vector has no direction. The function defines the distance as 1.
        assert_eq!(cosine_distance(&[0.0, 0.0], &[1.0, 2.0]), 1.0);
        assert_eq!(cosine_distance(&[1.0, 2.0], &[0.0, 0.0]), 1.0);
    }

    #[test]
    fn test_nan_input_gives_nan() {
        let nan = f64::NAN;
        assert!(chebyshev(&[nan], &[0.0]).is_nan());
        assert!(chebyshev(&[nan, 1.0], &[0.0, 0.0]).is_nan());
        assert!(chebyshev(&[1.0, nan], &[0.0, 0.0]).is_nan());
        assert!(minkowski(&[nan], &[0.0], f64::INFINITY).is_nan());
        assert!(pdist(&[vec![nan], vec![0.0]], "chebyshev")[0].is_nan());
        assert!(cosine_distance(&[nan], &[1.0]).is_nan());
        assert!(cosine_distance(&[nan, 0.0], &[1.0, 1.0]).is_nan());
        assert!(cosine_distance(&[1.0], &[nan]).is_nan());
    }
}
