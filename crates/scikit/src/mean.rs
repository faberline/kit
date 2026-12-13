//! The mean without the rounding error of the sum, for each module that needs one.

/// Adds `x` to a sum and to the part that the additions before it rounded away.
pub(crate) fn add_exact((sum, lost): (f64, f64), x: f64) -> (f64, f64) {
    let next = sum + x;
    let added = next - sum;
    (next, lost + ((sum - (next - added)) + (x - added)))
}

/// The mean of `n` values with this sum and this lost part.
pub(crate) fn mean_of_sum((sum, lost): (f64, f64), n: usize) -> f64 {
    // The lost part of an infinite sum is NaN.
    let exact = Some(sum + lost).filter(|s| s.is_finite());
    exact.unwrap_or(sum) / n as f64
}

/// The mean of `data`, NaN for no data.
///
/// The mean of equal values is that value. The sum of them has a rounding error, so without
/// this rule data without variance would get a small one.
///
/// The sum keeps the part that each addition rounds away. The error is at most about
/// `eps * |mean| + eps^2 * sum(|x|)`. So it is small also when large values cancel (#1690) and for
/// values far from 0, such as Unix times. It is not small when values more than about 1e30 times
/// the mean cancel.
pub(crate) fn mean_of(data: &[f64]) -> f64 {
    match data {
        [first, rest @ ..] if rest.iter().all(|x| x == first) => *first,
        _ => mean_of_sum(data.iter().copied().fold((0.0, 0.0), add_exact), data.len()),
    }
}

/// The exact mean of `data` minus its rounded mean `mean`. It is 0 for equal values, and when
/// the sum overflows or is not finite.
///
/// A rounded mean has an error of up to about one unit in the last place. Far from 0 that
/// error is as large as the deviations, so `(x - mean) - rounded_away(data, mean)` is the
/// deviation from the exact mean (#1705, #1713). `x - mean` itself has no rounding error for a
/// value near the mean.
#[cfg(feature = "stats")]
pub(crate) fn rounded_away(data: &[f64], mean: f64) -> f64 {
    if data.iter().all(|&x| x == mean) {
        return 0.0;
    }
    let (sum, lost) = data.iter().copied().fold((0.0, 0.0), add_exact);
    let n = data.len() as f64;
    // `sum - n * mean` with one rounding
    let rest = ((-n).mul_add(mean, sum) + lost) / n;
    Some(rest).filter(|r| r.is_finite()).unwrap_or(0.0)
}

/// The mean of `data` and the part that its rounding removed, see [`rounded_away`].
#[cfg(feature = "stats")]
pub(crate) fn mean_and_rest(data: &[f64]) -> (f64, f64) {
    let mean = mean_of(data);
    (mean, rounded_away(data, mean))
}
