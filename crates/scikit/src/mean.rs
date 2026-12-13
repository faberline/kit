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
