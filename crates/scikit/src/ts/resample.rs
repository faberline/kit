//! Resampling (downsample / upsample) for time series data.
//!
//! Operates on raw `&[f64]` slices with a specified frequency ratio.

use super::error::{Result, TsError};

/// Aggregation method for downsampling.
///
/// `Mean`, `Sum` and `Median` give NaN for a group that has a NaN.
/// `Min` and `Max` skip NaN, as `f64::min` and `f64::max` do. They give NaN for a group that has
/// only NaN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AggMethod {
    /// Mean of the group.
    Mean,
    /// Sum of the group.
    Sum,
    /// Smallest value of the group.
    Min,
    /// Largest value of the group.
    Max,
    /// First value of the group.
    First,
    /// Last value of the group.
    Last,
    /// Median of the group.
    Median,
}

/// Interpolation method for upsampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum InterpMethod {
    /// Linear interpolation between the two neighbor points.
    Linear,
    /// Each new point takes the value of the previous original point.
    ForwardFill,
    /// Each new point takes the value of the next original point.
    BackwardFill,
    /// Each new point takes the value of the nearest original point.
    Nearest,
}

/// Downsample a time series by grouping every `factor` consecutive points.
///
/// If the data length is not evenly divisible by `factor`, the last
/// (partial) group is still included.
///
/// A NaN in a group gives NaN for the mean, the sum and the median. The minimum and the maximum
/// skip it. `First` and `Last` give the value at that place, also when it is NaN; pandas gives the
/// first or the last value that is not NaN.
pub fn downsample(data: &[f64], factor: usize, method: AggMethod) -> Result<Vec<f64>> {
    if factor == 0 {
        return Err(TsError::InvalidParameter(
            "downsample factor must be > 0".into(),
        ));
    }
    if data.is_empty() {
        return Ok(Vec::new());
    }

    let mut result = Vec::with_capacity(data.len().div_ceil(factor));
    for chunk in data.chunks(factor) {
        let val = aggregate(chunk, method);
        result.push(val);
    }
    Ok(result)
}

/// Upsample a time series by inserting `factor - 1` interpolated points
/// between each original point.
///
/// Output length = `(data.len() - 1) * factor + 1` for linear/nearest,
/// or `data.len() * factor` for ffill/bfill.
///
/// # Errors
///
/// Returns `TsError::InvalidParameter` when `factor` is 0 or the output length
/// overflows `usize` or cannot be reserved.
pub fn upsample(data: &[f64], factor: usize, method: InterpMethod) -> Result<Vec<f64>> {
    if factor == 0 {
        return Err(TsError::InvalidParameter(
            "upsample factor must be > 0".into(),
        ));
    }
    if data.is_empty() {
        return Ok(Vec::new());
    }
    if factor == 1 {
        return Ok(data.to_vec());
    }

    match method {
        InterpMethod::Linear => upsample_linear(data, factor),
        InterpMethod::ForwardFill => upsample_ffill(data, factor),
        InterpMethod::BackwardFill => upsample_bfill(data, factor),
        InterpMethod::Nearest => upsample_nearest(data, factor),
    }
}

fn aggregate(chunk: &[f64], method: AggMethod) -> f64 {
    match method {
        AggMethod::Mean => chunk.iter().sum::<f64>() / chunk.len() as f64,
        AggMethod::Sum => chunk.iter().sum(),
        AggMethod::Min => chunk.iter().copied().fold(f64::NAN, f64::min),
        AggMethod::Max => chunk.iter().copied().fold(f64::NAN, f64::max),
        AggMethod::First => chunk[0],
        AggMethod::Last => chunk[chunk.len() - 1],
        AggMethod::Median => {
            // Like `numpy.median`, a NaN in the group gives NaN (issue #521).
            if chunk.iter().any(|x| x.is_nan()) {
                return f64::NAN;
            }
            let mut sorted = chunk.to_vec();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let mid = sorted.len() / 2;
            if sorted.len().is_multiple_of(2) {
                (sorted[mid - 1] + sorted[mid]) / 2.0
            } else {
                sorted[mid]
            }
        }
    }
}

fn output_too_large() -> TsError {
    TsError::InvalidParameter("resample output length is too large".into())
}

/// Reserve room for `len` values, or return an error when `len` is too large.
fn reserve_output(len: usize) -> Result<Vec<f64>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| output_too_large())?;
    Ok(v)
}

fn upsample_linear(data: &[f64], factor: usize) -> Result<Vec<f64>> {
    if data.len() == 1 {
        return Ok(vec![data[0]]);
    }
    let out_len = (data.len() - 1)
        .checked_mul(factor)
        .and_then(|n| n.checked_add(1))
        .ok_or_else(output_too_large)?;
    let mut result = reserve_output(out_len)?;
    for i in 0..data.len() - 1 {
        let start = data[i];
        let end = data[i + 1];
        for j in 0..factor {
            let t = j as f64 / factor as f64;
            // At t == 0 the result is the sample itself, even when `end` is infinite.
            result.push(if j == 0 {
                start
            } else {
                start + t * (end - start)
            });
        }
    }
    result.push(*data.last().unwrap());
    Ok(result)
}

fn upsample_ffill(data: &[f64], factor: usize) -> Result<Vec<f64>> {
    let out_len = data
        .len()
        .checked_mul(factor)
        .ok_or_else(output_too_large)?;
    let mut result = reserve_output(out_len)?;
    for &val in data {
        for _ in 0..factor {
            result.push(val);
        }
    }
    Ok(result)
}

fn upsample_bfill(data: &[f64], factor: usize) -> Result<Vec<f64>> {
    let out_len = data
        .len()
        .checked_mul(factor)
        .ok_or_else(output_too_large)?;
    let mut result = reserve_output(out_len)?;
    for (i, &_val) in data.iter().enumerate() {
        let fill_val = if i + 1 < data.len() {
            data[i + 1]
        } else {
            data[i]
        };
        // First position keeps original, rest fill with next
        result.push(data[i]);
        for _ in 1..factor {
            result.push(fill_val);
        }
    }
    Ok(result)
}

fn upsample_nearest(data: &[f64], factor: usize) -> Result<Vec<f64>> {
    if data.len() == 1 {
        return Ok(vec![data[0]]);
    }
    let out_len = (data.len() - 1)
        .checked_mul(factor)
        .and_then(|n| n.checked_add(1))
        .ok_or_else(output_too_large)?;
    let mut result = reserve_output(out_len)?;
    for i in 0..data.len() - 1 {
        for j in 0..factor {
            let t = j as f64 / factor as f64;
            if t < 0.5 {
                result.push(data[i]);
            } else {
                result.push(data[i + 1]);
            }
        }
    }
    result.push(*data.last().unwrap());
    Ok(result)
}

/// Resample with a ratio (general case).
///
/// `target_len` specifies the desired output length. Uses linear interpolation.
/// One input point is repeated `target_len` times.
pub fn resample_to_len(data: &[f64], target_len: usize) -> Result<Vec<f64>> {
    if target_len == 0 {
        return Err(TsError::InvalidParameter("target_len must be > 0".into()));
    }
    if data.is_empty() {
        return Ok(Vec::new());
    }
    if data.len() == 1 {
        let mut result = reserve_output(target_len)?;
        result.resize(target_len, data[0]);
        return Ok(result);
    }
    if target_len == 1 {
        return Ok(vec![data[0]]);
    }

    let mut result = reserve_output(target_len)?;
    for i in 0..target_len {
        let t = i as f64 * (data.len() - 1) as f64 / (target_len - 1) as f64;
        let lo = t.floor() as usize;
        let hi = (lo + 1).min(data.len() - 1);
        let frac = t - lo as f64;
        // At frac == 0 the result is the sample itself, even when `data[hi]` is infinite.
        result.push(if frac == 0.0 {
            data[lo]
        } else {
            data[lo] * (1.0 - frac) + data[hi] * frac
        });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_and_max_of_a_group_with_only_nan_are_nan() {
        let data = [f64::NAN, f64::NAN, f64::NAN, 3.0, 5.0, 4.0];
        for (method, want) in [(AggMethod::Min, [3.0, 4.0]), (AggMethod::Max, [3.0, 5.0])] {
            let out = downsample(&data, 2, method).unwrap();
            assert!(out[0].is_nan() && out[1..] == want, "{method:?}: {out:?}");
        }
    }

    #[test]
    fn huge_output_lengths_return_an_error() {
        let big = 1usize << 63;
        for m in [
            InterpMethod::Linear,
            InterpMethod::Nearest,
            InterpMethod::ForwardFill,
            InterpMethod::BackwardFill,
        ] {
            assert!(upsample(&[1.0, 2.0, 3.0], big, m).is_err());
            assert!(upsample(&[1.0, 2.0], usize::MAX, m).is_err());
        }
        assert!(upsample(&[1.0; 4], 1usize << 62, InterpMethod::ForwardFill).is_err());
        assert!(resample_to_len(&[1.0, 2.0], usize::MAX).is_err());
        assert!(resample_to_len(&[1.0], usize::MAX).is_err());
    }

    #[test]
    fn upsample_linear_keeps_a_sample_next_to_an_infinite_value() {
        let out = upsample(&[1.0, f64::INFINITY], 2, InterpMethod::Linear).unwrap();
        assert_eq!(out, vec![1.0, f64::INFINITY, f64::INFINITY]);
    }

    #[test]
    fn resample_to_len_keeps_a_sample_next_to_an_infinite_value() {
        let out = resample_to_len(&[1.0, f64::INFINITY], 2).unwrap();
        assert_eq!(out, vec![1.0, f64::INFINITY]);
    }

    #[test]
    fn resample_to_len_of_one_point_repeats_it_target_len_times() {
        // numpy.interp(numpy.linspace(0, 0, 4), [0], [5]) -> [5, 5, 5, 5]
        assert_eq!(resample_to_len(&[5.0], 4).unwrap(), vec![5.0; 4]);
        assert_eq!(resample_to_len(&[5.0], 1).unwrap(), vec![5.0]);
    }

    #[test]
    fn test_downsample_mean() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let result = downsample(&data, 2, AggMethod::Mean).unwrap();
        assert_eq!(result.len(), 3);
        assert!((result[0] - 1.5).abs() < 1e-10);
        assert!((result[1] - 3.5).abs() < 1e-10);
        assert!((result[2] - 5.5).abs() < 1e-10);
    }

    #[test]
    fn test_downsample_sum() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = downsample(&data, 3, AggMethod::Sum).unwrap();
        assert_eq!(result.len(), 2);
        assert!((result[0] - 6.0).abs() < 1e-10);
        assert!((result[1] - 9.0).abs() < 1e-10);
    }

    #[test]
    fn test_downsample_min_max() {
        let data = vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0];
        let mins = downsample(&data, 3, AggMethod::Min).unwrap();
        assert!((mins[0] - 1.0).abs() < 1e-10);
        let maxs = downsample(&data, 3, AggMethod::Max).unwrap();
        assert!((maxs[1] - 9.0).abs() < 1e-10);
    }

    #[test]
    fn test_upsample_linear() {
        let data = vec![0.0, 10.0, 20.0];
        let result = upsample(&data, 2, InterpMethod::Linear).unwrap();
        assert_eq!(result.len(), 5);
        assert!((result[0] - 0.0).abs() < 1e-10);
        assert!((result[1] - 5.0).abs() < 1e-10);
        assert!((result[2] - 10.0).abs() < 1e-10);
        assert!((result[3] - 15.0).abs() < 1e-10);
        assert!((result[4] - 20.0).abs() < 1e-10);
    }

    #[test]
    fn test_upsample_ffill() {
        let data = vec![1.0, 2.0, 3.0];
        let result = upsample(&data, 3, InterpMethod::ForwardFill).unwrap();
        assert_eq!(result.len(), 9);
        assert!((result[0] - 1.0).abs() < 1e-10);
        assert!((result[1] - 1.0).abs() < 1e-10);
        assert!((result[2] - 1.0).abs() < 1e-10);
        assert!((result[3] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_resample_to_len() {
        let data = vec![0.0, 10.0, 20.0];
        let result = resample_to_len(&data, 5).unwrap();
        assert_eq!(result.len(), 5);
        assert!((result[0] - 0.0).abs() < 1e-10);
        assert!((result[2] - 10.0).abs() < 1e-10);
        assert!((result[4] - 20.0).abs() < 1e-10);
    }

    #[test]
    fn test_empty() {
        assert!(downsample(&[], 2, AggMethod::Mean).unwrap().is_empty());
        assert!(upsample(&[], 2, InterpMethod::Linear).unwrap().is_empty());
    }

    #[test]
    fn test_invalid_factor() {
        assert!(downsample(&[1.0], 0, AggMethod::Mean).is_err());
        assert!(upsample(&[1.0], 0, InterpMethod::Linear).is_err());
    }

    #[test]
    fn test_downsample_median() {
        let data = vec![1.0, 3.0, 2.0, 8.0, 5.0, 7.0];
        let result = downsample(&data, 3, AggMethod::Median).unwrap();
        assert!((result[0] - 2.0).abs() < 1e-10); // median of [1,3,2]
        assert!((result[1] - 7.0).abs() < 1e-10); // median of [8,5,7]
    }

    #[test]
    fn upsample_by_one_returns_input_for_every_method() {
        let data = [1.0, 5.0, 2.0];
        for method in [
            InterpMethod::Linear,
            InterpMethod::ForwardFill,
            InterpMethod::BackwardFill,
            InterpMethod::Nearest,
        ] {
            assert_eq!(upsample(&data, 1, method).unwrap(), data.to_vec());
        }
    }

    #[test]
    fn upsample_single_point_linear_and_nearest_return_that_point() {
        assert_eq!(
            upsample(&[7.0], 3, InterpMethod::Linear).unwrap(),
            vec![7.0]
        );
        assert_eq!(
            upsample(&[7.0], 3, InterpMethod::Nearest).unwrap(),
            vec![7.0]
        );
    }

    #[test]
    fn resample_to_len_rejects_zero_target() {
        let err = resample_to_len(&[1.0, 2.0], 0).unwrap_err();
        assert!(matches!(err, TsError::InvalidParameter(_)));
    }

    #[test]
    fn resample_to_len_of_empty_data_is_empty() {
        assert!(resample_to_len(&[], 4).unwrap().is_empty());
    }

    #[test]
    fn resample_to_len_single_point_or_single_target_returns_first_value() {
        assert_eq!(resample_to_len(&[4.0], 3).unwrap(), vec![4.0; 3]);
        assert_eq!(resample_to_len(&[4.0, 5.0, 6.0], 1).unwrap(), vec![4.0]);
    }

    #[test]
    fn upsample_bfill_and_nearest_fill_between_points() {
        assert_eq!(
            upsample(&[1.0, 2.0], 2, InterpMethod::BackwardFill).unwrap(),
            vec![1.0, 2.0, 2.0, 2.0]
        );
        // t = 0 takes the left point; t = 0.5 takes the right point
        assert_eq!(
            upsample(&[1.0, 2.0], 2, InterpMethod::Nearest).unwrap(),
            vec![1.0, 2.0, 2.0]
        );
        assert_eq!(
            upsample(&[1.0, 2.0, 3.0], 4, InterpMethod::Nearest).unwrap(),
            vec![1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]
        );
    }
}
