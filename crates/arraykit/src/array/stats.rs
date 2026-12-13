//! Statistical reduction operations for N-dimensional arrays.
//!
//! Implements NumPy-style reductions: sum, mean, min, max with axis support.

use super::dtype::ArrayElement;
use super::error::{ArrayError, Result};
use super::ndarray::{try_vec_with_capacity, try_zeros_vec, NdArray};
use super::ops::NumericOps;
use super::shape::Shape;
use std::ops::{Add, Div};

/// Trait for types that support statistical operations.
pub trait StatOps: ArrayElement + NumericOps + Add<Output = Self> + PartialOrd {
    /// Convert from usize (for mean calculation).
    fn from_usize(n: usize) -> Self;

    /// Convert to `f64` (exact for `i32` and `f32`; `i64` may round).
    fn to_f64(self) -> f64;

    /// The result of a mean or variance of no elements.
    /// NaN for floats; integers have no NaN, so they return zero.
    fn empty_value() -> Self;

    /// Add with overflow check. `None` on integer overflow.
    fn checked_add(self, rhs: Self) -> Option<Self>;
}

impl StatOps for f32 {
    fn from_usize(n: usize) -> Self {
        n as f32
    }

    fn to_f64(self) -> f64 {
        self as f64
    }

    fn empty_value() -> Self {
        f32::NAN
    }

    fn checked_add(self, rhs: Self) -> Option<Self> {
        Some(self + rhs)
    }
}

impl StatOps for f64 {
    fn from_usize(n: usize) -> Self {
        n as f64
    }

    fn to_f64(self) -> f64 {
        self
    }

    fn empty_value() -> Self {
        f64::NAN
    }

    fn checked_add(self, rhs: Self) -> Option<Self> {
        Some(self + rhs)
    }
}

impl StatOps for i32 {
    fn from_usize(n: usize) -> Self {
        n as i32
    }

    fn to_f64(self) -> f64 {
        self as f64
    }

    fn empty_value() -> Self {
        0
    }

    fn checked_add(self, rhs: Self) -> Option<Self> {
        i32::checked_add(self, rhs)
    }
}

impl StatOps for i64 {
    fn from_usize(n: usize) -> Self {
        n as i64
    }

    fn to_f64(self) -> f64 {
        self as f64
    }

    fn empty_value() -> Self {
        0
    }

    fn checked_add(self, rhs: Self) -> Option<Self> {
        i64::checked_add(self, rhs)
    }
}

/// The number of values that a sum adds before [`settle`].
pub(super) const SUM_BLOCK: usize = 128;

/// The sum of the values in the blocks of at most [`SUM_BLOCK`] values.
///
/// It keeps the part that each addition rounds away, so the error does not grow with the number
/// of values (#1697). Integers wrap.
pub(super) fn sum_of_blocks<T, B>(blocks: impl Iterator<Item = B>) -> T
where
    T: NumericOps,
    B: Iterator<Item = T>,
{
    let zero = (T::zero(), T::zero());
    exact_sum(blocks.fold(zero, |sum, block| settle(block.fold(sum, add_exact))))
}

/// The sum of the term of each value.
pub(super) fn sum_of<T: NumericOps>(data: &[T], term: impl Fn(T) -> T) -> T {
    let blocks = data.chunks(SUM_BLOCK);
    sum_of_blocks(blocks.map(|block| block.iter().map(|&x| term(x))))
}

/// Moves the lost part into the sum, as far as it fits. The lost part is itself a plain sum, so
/// over many `f32` values it would get a rounding error that counts.
pub(super) fn settle<T: NumericOps>((sum, lost): (T, T)) -> (T, T) {
    let next = exact_sum((sum, lost));
    (next, lost.elem_sub(next.elem_sub(sum)))
}

/// The sum with the part that the additions rounded away.
pub(super) fn exact_sum<T: NumericOps>((sum, lost): (T, T)) -> T {
    let exact = sum.elem_add(lost);
    // The lost part of an infinite sum is NaN.
    if exact.elem_sub(exact) == T::zero() {
        exact
    } else {
        sum
    }
}

/// Adds `x` to a sum and to the part that the additions before it rounded away.
pub(super) fn add_exact<T: NumericOps>((sum, lost): (T, T), x: T) -> (T, T) {
    let next = sum.elem_add(x);
    let added = next.elem_sub(sum);
    let error = (sum.elem_sub(next.elem_sub(added))).elem_add(x.elem_sub(added));
    (next, lost.elem_add(error))
}

/// The mean of `n` values with this sum and this lost part.
pub(super) fn mean_of_sum<T: StatOps + Div<Output = T>>(sum: (T, T), n: usize) -> T {
    exact_sum(sum) / T::from_usize(n)
}

/// The mean of `data`; the empty value of the type for no data.
///
/// The mean of equal values is that value. Their sum has a rounding error, so without this rule
/// data without variance would get a small one.
///
/// The sum keeps the part that each addition rounds away. The error is at most about
/// `eps * |mean| + eps^2 * sum(|x|)`. So it is small also when large values cancel (#1690) and for
/// values far from 0, such as Unix times. It is not small when values more than about 1e30 times
/// the mean cancel.
pub(super) fn mean_of<T: StatOps + Div<Output = T>>(data: &[T]) -> T {
    match data {
        [] => T::empty_value(),
        [first, rest @ ..] if rest.iter().all(|x| x == first) => *first,
        _ => sum_of(data, |x| x) / T::from_usize(data.len()),
    }
}

/// The value at the part `t` (above 0, below 1) of the way from `a` to `b`, as NumPy computes it.
/// It is never outside of `a` and `b`, and the value of two equal numbers is that number.
fn between(a: f64, b: f64, t: f64) -> f64 {
    let step = b - a;
    if a == b {
        a
    } else if !step.is_finite() {
        a * (1.0 - t) + b * t
    } else if t < 0.5 {
        a + step * t
    } else {
        b - step * (1.0 - t)
    }
}

/// True when the data are constant up to rounding error of the mean.
///
/// This is the test of SciPy: `m2 <= (eps * mean)^2`. `m2` is the population variance.
/// The rounding error of the mean grows with the length, so equal values are a case of their own.
fn is_constant(data: &[f64], m2: f64, mean: f64) -> bool {
    m2 <= (f64::EPSILON * mean).powi(2) || data.iter().all(|x| *x == data[0])
}

/// `true` for a NaN. Works for any `PartialOrd` type, where `x != x` only holds for NaN.
#[allow(clippy::eq_op)]
pub(super) fn is_nan_like<T: PartialOrd + Copy>(x: T) -> bool {
    x != x
}

/// Minimum fold step. A NaN wins over any value, in any order.
fn pick_min<T: PartialOrd + Copy>(acc: Option<T>, x: T) -> Option<T> {
    match acc {
        None => Some(x),
        Some(m) if is_nan_like(m) => Some(m),
        Some(_) if is_nan_like(x) => Some(x),
        Some(m) => Some(if x < m { x } else { m }),
    }
}

/// Maximum fold step. A NaN wins over any value, in any order.
fn pick_max<T: PartialOrd + Copy>(acc: Option<T>, x: T) -> Option<T> {
    match acc {
        None => Some(x),
        Some(m) if is_nan_like(m) => Some(m),
        Some(_) if is_nan_like(x) => Some(x),
        Some(m) => Some(if x > m { x } else { m }),
    }
}

/// Error when `axis` has length zero but the other axes hold cells.
fn check_axis_not_empty(dims: &[usize], axis: usize, name: &str) -> Result<()> {
    if axis < dims.len()
        && dims[axis] == 0
        && dims.iter().enumerate().all(|(i, &d)| i == axis || d > 0)
    {
        return Err(super::error::ArrayError::InvalidOperation(format!(
            "{name} of an empty axis"
        )));
    }
    Ok(())
}

impl<T: StatOps> NdArray<T> {
    /// Sum of all elements.
    ///
    /// Integer sums wrap on overflow in every build. Use `checked_sum` to get an
    /// error. The rounding error of a float sum does not grow with the number of elements, also
    /// for `f32`.
    ///
    /// # Example
    /// ```
    /// use arraykit::NdArray;
    /// let arr = NdArray::new(vec![1, 2, 3, 4], vec![2, 2]).unwrap();
    /// assert_eq!(arr.sum(), 10);
    ///
    /// // The sum wraps, also in a debug build.
    /// let big = NdArray::new(vec![i32::MAX, 1], vec![2]).unwrap();
    /// assert_eq!(big.sum(), i32::MIN);
    /// ```
    pub fn sum(&self) -> T {
        sum_of(&self.data, |x| x)
    }

    /// Sum of all elements, with an error on integer overflow.
    ///
    /// # Example
    /// ```
    /// use arraykit::NdArray;
    /// let arr = NdArray::new(vec![1, 2, 3], vec![3]).unwrap();
    /// assert_eq!(arr.checked_sum().unwrap(), 6);
    /// ```
    pub fn checked_sum(&self) -> Result<T> {
        let mut acc = T::zero();
        for &x in self.data.iter() {
            acc = match T::checked_add(acc, x) {
                Some(v) => v,
                None => {
                    return Err(ArrayError::InvalidOperation(
                        "integer overflow in sum".into(),
                    ))
                }
            };
        }
        // Without an overflow this is the same integer. For floats it has a smaller error.
        Ok(self.sum())
    }

    /// Sum along a specific axis, returning an array with that axis removed.
    ///
    /// # Example
    /// ```
    /// use arraykit::NdArray;
    /// let arr = NdArray::new(vec![1, 2, 3, 4], vec![2, 2]).unwrap();
    /// let row_sums = arr.sum_axis(1).unwrap();
    /// let col_sums = arr.sum_axis(0).unwrap();
    /// assert_eq!(row_sums.data(), &[3, 7]);
    /// assert_eq!(col_sums.data(), &[4, 6]);
    /// ```
    pub fn sum_axis(&self, axis: usize) -> Result<NdArray<T>> {
        self.reduce_axis(axis, |slice| sum_of(slice, |x| x))
    }

    /// Mean of all elements as `f64`, exact for integer element types.
    ///
    /// Returns NaN for an empty array. Use this instead of `mean` when an
    /// integer array must not truncate (`[1, 2]` gives `1.5`).
    pub fn mean_f64(&self) -> f64 {
        let data: Vec<f64> = self.data.iter().map(|&x| x.to_f64()).collect();
        mean_of(&data)
    }

    /// Minimum of all elements.
    ///
    /// A NaN in the array gives `Some(NaN)`, in any position.
    pub fn min(&self) -> Option<T> {
        self.data.iter().fold(None, |acc, &x| pick_min(acc, x))
    }

    /// Minimum along a specific axis. A NaN in a slice gives NaN.
    ///
    /// Returns an error when the axis has length zero and the result is not
    /// empty, because an empty slice has no minimum.
    pub fn min_axis(&self, axis: usize) -> Result<NdArray<T>> {
        check_axis_not_empty(self.dims(), axis, "min_axis")?;
        self.reduce_axis(axis, |slice| {
            slice
                .iter()
                .fold(None, |acc: Option<T>, &x| pick_min(acc, x))
                .unwrap_or(T::zero())
        })
    }

    /// Maximum of all elements.
    ///
    /// A NaN in the array gives `Some(NaN)`, in any position.
    pub fn max(&self) -> Option<T> {
        self.data.iter().fold(None, |acc, &x| pick_max(acc, x))
    }

    /// Maximum along a specific axis. A NaN in a slice gives NaN.
    ///
    /// Returns an error when the axis has length zero and the result is not
    /// empty, because an empty slice has no maximum.
    pub fn max_axis(&self, axis: usize) -> Result<NdArray<T>> {
        check_axis_not_empty(self.dims(), axis, "max_axis")?;
        self.reduce_axis(axis, |slice| {
            slice
                .iter()
                .fold(None, |acc: Option<T>, &x| pick_max(acc, x))
                .unwrap_or(T::zero())
        })
    }

    /// Internal: reduce along an axis using the given reduction function.
    fn reduce_axis<F>(&self, axis: usize, reduce_fn: F) -> Result<NdArray<T>>
    where
        F: Fn(&[T]) -> T,
    {
        use super::error::ArrayError;

        if axis >= self.ndim() {
            return Err(ArrayError::IndexOutOfBounds {
                index: vec![axis],
                shape: self.dims().to_vec(),
            });
        }

        let dims = self.dims();
        let axis_len = dims[axis];

        // Build output shape (remove the axis dimension)
        let out_dims: Vec<usize> = dims
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| if i != axis { Some(d) } else { None })
            .collect();

        let mut result = try_vec_with_capacity::<T>(&out_dims)?;
        let out_size: usize = out_dims.iter().product();
        if out_size == 0 {
            return Ok(NdArray {
                data: vec![],
                shape: Shape::new(out_dims),
            });
        }

        // Calculate strides for iteration
        let strides = self.compute_strides();
        let axis_stride = strides[axis];

        // Iterate over all positions in the output array
        let mut out_index = vec![0usize; out_dims.len()];
        for _ in 0..out_size {
            // Map output index to source index (insert 0 at axis position)
            let mut src_base_index = Vec::with_capacity(dims.len());
            let mut out_pos = 0;
            for i in 0..dims.len() {
                if i == axis {
                    src_base_index.push(0);
                } else {
                    src_base_index.push(out_index[out_pos]);
                    out_pos += 1;
                }
            }

            // Collect elements along the axis
            let base_offset = self.shape.offset(&src_base_index).unwrap_or(0);
            let slice: Vec<T> = (0..axis_len)
                .map(|i| self.data[base_offset + i * axis_stride])
                .collect();

            result.push(reduce_fn(&slice));

            // Increment output index
            for j in (0..out_dims.len()).rev() {
                out_index[j] += 1;
                if out_index[j] < out_dims[j] {
                    break;
                }
                out_index[j] = 0;
            }
        }

        Ok(NdArray {
            data: result,
            shape: Shape::new(out_dims),
        })
    }

    /// Compute strides for the array (row-major order).
    fn compute_strides(&self) -> Vec<usize> {
        let dims = self.dims();
        let mut strides = vec![1; dims.len()];
        for i in (0..dims.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * dims[i + 1];
        }
        strides
    }
}

// Mean requires division, so separate impl for float types
impl<T: StatOps + Div<Output = T>> NdArray<T> {
    /// Mean of all elements.
    ///
    /// For integer types the division truncates (`[1, 2]` gives `1`); use
    /// `mean_f64` for the exact value.
    ///
    /// # Example
    /// ```
    /// use arraykit::NdArray;
    /// let arr = NdArray::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    /// assert_eq!(arr.mean(), 2.5);
    /// ```
    pub fn mean(&self) -> T {
        mean_of(&self.data)
    }

    /// Mean along a specific axis.
    ///
    /// An axis of length zero gives the value of `mean` for no elements:
    /// NaN for floats and zero for integers.
    pub fn mean_axis(&self, axis: usize) -> Result<NdArray<T>> {
        use super::error::ArrayError;

        if axis >= self.ndim() {
            return Err(ArrayError::IndexOutOfBounds {
                index: vec![axis],
                shape: self.dims().to_vec(),
            });
        }

        self.reduce_axis(axis, mean_of)
    }
}

/// Trait for types that support variance calculations.
pub trait VarOps:
    StatOps + Div<Output = Self> + std::ops::Mul<Output = Self> + std::ops::Sub<Output = Self>
{
    /// Returns the square root of the value.
    fn sqrt_val(self) -> Self;
}

impl VarOps for f32 {
    fn sqrt_val(self) -> Self {
        self.sqrt()
    }
}

impl VarOps for f64 {
    fn sqrt_val(self) -> Self {
        self.sqrt()
    }
}

impl<T: VarOps> NdArray<T> {
    /// Variance of all elements.
    ///
    /// Uses Bessel's correction (N-1 denominator) for sample variance.
    ///
    /// Returns NaN for fewer than two elements.
    pub fn var(&self) -> T {
        if self.size() <= 1 {
            return T::empty_value();
        }

        let mean = self.mean();
        let sum_sq = sum_of(&self.data, |x| (x - mean) * (x - mean));

        sum_sq / T::from_usize(self.size() - 1)
    }

    /// Population variance (N denominator).
    pub fn var_pop(&self) -> T {
        if self.size() == 0 {
            return T::empty_value();
        }

        let mean = self.mean();
        let sum_sq = sum_of(&self.data, |x| (x - mean) * (x - mean));

        sum_sq / T::from_usize(self.size())
    }

    /// Standard deviation of all elements.
    ///
    /// Uses Bessel's correction (N-1 denominator) for sample std.
    pub fn std(&self) -> T {
        self.var().sqrt_val()
    }

    /// Population standard deviation (N denominator).
    pub fn std_pop(&self) -> T {
        self.var_pop().sqrt_val()
    }

    /// Variance along a specific axis.
    pub fn var_axis(&self, axis: usize) -> Result<NdArray<T>> {
        use super::error::ArrayError;

        if axis >= self.ndim() {
            return Err(ArrayError::IndexOutOfBounds {
                index: vec![axis],
                shape: self.dims().to_vec(),
            });
        }

        self.reduce_axis(axis, |slice| {
            if slice.len() <= 1 {
                return T::empty_value();
            }
            let mean = mean_of(slice);
            let sum_sq = sum_of(slice, |x| (x - mean) * (x - mean));
            sum_sq / T::from_usize(slice.len() - 1)
        })
    }

    /// Standard deviation along a specific axis.
    pub fn std_axis(&self, axis: usize) -> Result<NdArray<T>> {
        let var_arr = self.var_axis(axis)?;
        Ok(NdArray {
            data: var_arr.data().iter().map(|&x| x.sqrt_val()).collect(),
            shape: var_arr.shape().clone(),
        })
    }
}

impl<T: StatOps> NdArray<T> {
    /// Index of minimum element. On equal minima the first index wins. A NaN
    /// is the result when there is one: the index of the first NaN, as in NumPy.
    pub fn argmin(&self) -> Option<usize> {
        if self.data.is_empty() {
            return None;
        }
        if let Some(i) = self.first_nan() {
            return Some(i);
        }
        self.data
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
    }

    /// Index of maximum element. On equal maxima the first index wins, as in NumPy.
    /// A NaN is the result when there is one: the index of the first NaN.
    pub fn argmax(&self) -> Option<usize> {
        if self.data.is_empty() {
            return None;
        }
        if let Some(i) = self.first_nan() {
            return Some(i);
        }
        // `max_by` returns the last of equal elements, so scan from the end.
        self.data
            .iter()
            .enumerate()
            .rev()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
    }

    /// Index of the first NaN (a value that is not equal to itself).
    #[allow(clippy::eq_op)]
    fn first_nan(&self) -> Option<usize> {
        self.data.iter().position(|x| x != x)
    }

    /// Cumulative sum along the flattened array.
    ///
    /// Each place adds back the part that the additions before it rounded away, so the error does
    /// not grow with the length. `numpy.cumsum` and the `cumsum` of pandas add the values one
    /// after the other, so their results can differ from this one.
    pub fn cumsum(&self) -> NdArray<T> {
        let mut result = Vec::with_capacity(self.size());
        let mut acc = (T::zero(), T::zero());
        for block in self.data.chunks(SUM_BLOCK) {
            for &x in block {
                acc = add_exact(acc, x);
                result.push(exact_sum(acc));
            }
            acc = settle(acc);
        }
        NdArray {
            data: result,
            shape: self.shape.clone(),
        }
    }
}

impl<T: StatOps + std::ops::Mul<Output = T>> NdArray<T> {
    /// Cumulative product along the flattened array.
    pub fn cumprod(&self) -> NdArray<T> {
        let mut result = Vec::with_capacity(self.size());
        let mut acc = T::one();
        for &x in &self.data {
            acc = acc.elem_mul(x);
            result.push(acc);
        }
        NdArray {
            data: result,
            shape: self.shape.clone(),
        }
    }
}

// Advanced statistics for float types (extended in Phase 2)
impl NdArray<f64> {
    /// Compute the median of all elements.
    ///
    /// Data that holds a NaN gives `Some(NaN)`, as `numpy.median`.
    pub fn median(&self) -> Option<f64> {
        if self.data.is_empty() {
            return None;
        }
        if self.data.iter().any(|x| x.is_nan()) {
            return Some(f64::NAN);
        }

        let mut sorted = self.data.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));

        let mid = sorted.len() / 2;
        if sorted.len().is_multiple_of(2) {
            Some((sorted[mid - 1] + sorted[mid]) / 2.0)
        } else {
            Some(sorted[mid])
        }
    }

    /// Compute the mode (most frequent value).
    ///
    /// Values are compared exactly by their bit pattern: `-0.0` equals `0.0`,
    /// all NaN are one value, and values that differ by less than 1e-10 are
    /// different keys. On a tie the smallest value wins.
    pub fn mode(&self) -> Option<f64> {
        if self.data.is_empty() {
            return None;
        }

        use std::collections::HashMap;

        // Exact key: the bit pattern, with -0.0 mapped to 0.0 and all NaN as one key.
        fn key(x: f64) -> u64 {
            if x.is_nan() {
                f64::NAN.to_bits()
            } else if x == 0.0 {
                0.0f64.to_bits()
            } else {
                x.to_bits()
            }
        }

        let mut counts: HashMap<u64, (usize, f64)> = HashMap::new();
        for &x in &self.data {
            let entry = counts.entry(key(x)).or_insert((0, x));
            entry.0 += 1;
        }

        // Highest count wins; on equal counts the smallest value wins.
        counts
            .into_values()
            .fold(
                None,
                |best: Option<(usize, f64)>, (count, value)| match best {
                    None => Some((count, value)),
                    Some((best_count, best_value)) => {
                        if count > best_count
                            || (count == best_count && value.total_cmp(&best_value).is_lt())
                        {
                            Some((count, value))
                        } else {
                            Some((best_count, best_value))
                        }
                    }
                },
            )
            .map(|(_, value)| value)
    }

    /// Compute the skewness of all elements.
    ///
    /// Measures asymmetry of the distribution.
    /// - Positive skew: tail extends right
    /// - Negative skew: tail extends left
    ///
    /// Returns NaN when the variance is zero (as scipy.stats.skew).
    pub fn skew(&self) -> f64 {
        let n = self.data.len() as f64;
        if n < 3.0 {
            return f64::NAN;
        }

        let mean = self.mean();
        let m2: f64 = self.data.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n;
        let m3: f64 = self.data.iter().map(|&x| (x - mean).powi(3)).sum::<f64>() / n;

        if is_constant(&self.data, m2, mean) {
            return f64::NAN;
        }

        let g1 = m3 / m2.powf(1.5);

        // Fisher's adjustment for sample bias
        let adjustment = ((n * (n - 1.0)).sqrt()) / (n - 2.0);
        adjustment * g1
    }

    /// Compute the excess kurtosis of all elements.
    ///
    /// Measures "tailedness" of the distribution.
    /// - Excess kurtosis > 0: heavy tails (leptokurtic)
    /// - Excess kurtosis < 0: light tails (platykurtic)
    /// - Excess kurtosis = 0: normal distribution
    ///
    /// Returns NaN when the variance is zero (as scipy.stats.kurtosis).
    pub fn kurtosis(&self) -> f64 {
        let n = self.data.len() as f64;
        if n < 4.0 {
            return f64::NAN;
        }

        let mean = self.mean();
        let m2: f64 = self.data.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n;
        let m4: f64 = self.data.iter().map(|&x| (x - mean).powi(4)).sum::<f64>() / n;

        if is_constant(&self.data, m2, mean) {
            return f64::NAN;
        }

        let g2 = m4 / (m2 * m2) - 3.0;

        // Adjust for sample bias
        let adjustment = (n - 1.0) / ((n - 2.0) * (n - 3.0));
        adjustment * ((n + 1.0) * g2 + 6.0)
    }

    /// Compute z-scores for all elements.
    ///
    /// Z-score = (x - mean) / std
    ///
    /// Returns all NaN when the standard deviation is zero or the array has one
    /// element (as scipy.stats.zscore with ddof=1).
    pub fn zscore(&self) -> NdArray<f64> {
        if self.data.is_empty() {
            return self.clone();
        }

        let mean = self.mean();
        let std = self.std();
        let m2 =
            self.data.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / self.data.len() as f64;

        // One value has no degrees of freedom: scipy gives NaN.
        if self.data.len() == 1 || is_constant(&self.data, m2, mean) {
            return NdArray {
                data: vec![f64::NAN; self.data.len()],
                shape: self.shape.clone(),
            };
        }

        let data: Vec<f64> = self.data.iter().map(|&x| (x - mean) / std).collect();
        NdArray {
            data,
            shape: self.shape.clone(),
        }
    }

    /// Compute the nth central moment.
    pub fn moment(&self, n: i32) -> f64 {
        if self.data.is_empty() {
            return f64::NAN;
        }

        let mean = self.mean();
        self.data.iter().map(|&x| (x - mean).powi(n)).sum::<f64>() / self.data.len() as f64
    }

    /// Compute the interquartile range (IQR).
    pub fn iqr(&self) -> Option<f64> {
        let q1 = self.percentile(25.0)?;
        let q3 = self.percentile(75.0)?;
        Some(q3 - q1)
    }

    /// Compute the geometric mean.
    pub fn geometric_mean(&self) -> f64 {
        if self.data.is_empty() {
            return f64::NAN;
        }

        // A negative value or a NaN gives NaN. A zero gives 0, as SciPy.
        if self.data.iter().any(|&x| x < 0.0 || x.is_nan()) {
            return f64::NAN;
        }
        if self.data.contains(&0.0) {
            return 0.0;
        }

        let log_sum: f64 = self.data.iter().map(|&x| x.ln()).sum();
        (log_sum / self.data.len() as f64).exp()
    }

    /// Compute the harmonic mean.
    pub fn harmonic_mean(&self) -> f64 {
        if self.data.is_empty() {
            return f64::NAN;
        }

        // A negative value or a NaN gives NaN. A zero gives 0, as SciPy.
        if self.data.iter().any(|&x| x < 0.0 || x.is_nan()) {
            return f64::NAN;
        }
        if self.data.contains(&0.0) {
            return 0.0;
        }

        let inv_sum: f64 = self.data.iter().map(|&x| 1.0 / x).sum();
        self.data.len() as f64 / inv_sum
    }

    /// Compute the trimmed mean: the mean without the fraction `proportiontocut` of the values
    /// at each end.
    ///
    /// A fraction that leaves no value gives the median; SciPy raises an error there. A NaN in
    /// the data or a NaN fraction gives NaN.
    pub fn trim_mean(&self, proportiontocut: f64) -> f64 {
        if self.data.is_empty() || proportiontocut.is_nan() {
            return f64::NAN;
        }
        if self.data.iter().any(|x| x.is_nan()) {
            return f64::NAN;
        }

        let mut sorted = self.data.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));

        let n = sorted.len();
        let k = (n as f64 * proportiontocut) as usize;

        if k >= n.div_ceil(2) {
            return self.median().unwrap_or(f64::NAN);
        }

        let trimmed = &sorted[k..n - k];
        mean_of(trimmed)
    }

    /// Compute the standard error of the mean.
    pub fn sem(&self) -> f64 {
        if self.data.len() < 2 {
            return f64::NAN;
        }

        let n = self.data.len() as f64;
        self.std() / n.sqrt()
    }

    /// Compute the coefficient of variation: the sample standard deviation (ddof 1)
    /// divided by the absolute value of the mean.
    pub fn coefficient_of_variation(&self) -> f64 {
        if self.data.is_empty() {
            return f64::NAN;
        }

        let mean = self.mean();

        if mean == 0.0 {
            return f64::NAN;
        }

        self.std() / mean.abs()
    }

    /// Compute the q-th percentile of the data.
    ///
    /// q should be between 0 and 100. Data that holds a NaN gives `Some(NaN)`.
    pub fn percentile(&self, q: f64) -> Option<f64> {
        if self.data.is_empty() || !(0.0..=100.0).contains(&q) {
            return None;
        }
        if self.data.iter().any(|x| x.is_nan()) {
            return Some(f64::NAN);
        }

        let mut sorted = self.data.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));

        let idx = (q / 100.0) * (sorted.len() - 1) as f64;
        let lower = idx.floor() as usize;
        let upper = idx.ceil() as usize;

        if lower == upper {
            Some(sorted[lower])
        } else {
            Some(between(sorted[lower], sorted[upper], idx - lower as f64))
        }
    }

    /// Compute the q-th quantile (q between 0 and 1).
    pub fn quantile(&self, q: f64) -> Option<f64> {
        self.percentile(q * 100.0)
    }

    /// Compute correlation coefficient matrix.
    ///
    /// Input should be 2D where each row is a variable and each column is an observation.
    ///
    /// A variable with zero variance gives NaN in its row and column (as numpy.corrcoef).
    pub fn corrcoef(&self) -> Result<NdArray<f64>> {
        if self.ndim() != 2 {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![2],
                got: vec![self.ndim()],
            });
        }

        let (n_vars, n_obs) = (self.dims()[0], self.dims()[1]);
        if n_obs < 2 {
            return Err(ArrayError::InvalidOperation(
                "need at least 2 observations".into(),
            ));
        }

        // Compute means
        let means: Vec<f64> = (0..n_vars)
            .map(|i| mean_of(&self.data[i * n_obs..(i + 1) * n_obs]))
            .collect();

        // Compute covariance matrix
        let mut cov = try_zeros_vec::<f64>(&[n_vars, n_vars])?;
        for i in 0..n_vars {
            for j in i..n_vars {
                let mut sum = 0.0;
                for k in 0..n_obs {
                    sum += (self.data[i * n_obs + k] - means[i])
                        * (self.data[j * n_obs + k] - means[j]);
                }
                cov[i * n_vars + j] = sum / (n_obs - 1) as f64;
                cov[j * n_vars + i] = cov[i * n_vars + j];
            }
        }

        // Compute correlation from covariance
        let mut corr = try_zeros_vec::<f64>(&[n_vars, n_vars])?;
        for i in 0..n_vars {
            for j in 0..n_vars {
                let std_i = cov[i * n_vars + i].sqrt();
                let std_j = cov[j * n_vars + j].sqrt();
                if std_i > 0.0 && std_j > 0.0 {
                    // A rounding error must not give a value outside [-1, 1], as in NumPy.
                    corr[i * n_vars + j] = (cov[i * n_vars + j] / (std_i * std_j)).clamp(-1.0, 1.0);
                } else {
                    corr[i * n_vars + j] = f64::NAN;
                }
            }
        }

        NdArray::new(corr, vec![n_vars, n_vars])
    }

    /// Compute covariance matrix.
    pub fn cov(&self) -> Result<NdArray<f64>> {
        if self.ndim() != 2 {
            return Err(ArrayError::ShapeMismatch {
                expected: vec![2],
                got: vec![self.ndim()],
            });
        }

        let (n_vars, n_obs) = (self.dims()[0], self.dims()[1]);
        if n_obs < 2 {
            return Err(ArrayError::InvalidOperation(
                "need at least 2 observations".into(),
            ));
        }

        // Compute means
        let means: Vec<f64> = (0..n_vars)
            .map(|i| mean_of(&self.data[i * n_obs..(i + 1) * n_obs]))
            .collect();

        // Compute covariance matrix
        let mut cov = try_zeros_vec::<f64>(&[n_vars, n_vars])?;
        for i in 0..n_vars {
            for j in i..n_vars {
                let mut sum = 0.0;
                for k in 0..n_obs {
                    sum += (self.data[i * n_obs + k] - means[i])
                        * (self.data[j * n_obs + k] - means[j]);
                }
                cov[i * n_vars + j] = sum / (n_obs - 1) as f64;
                cov[j * n_vars + i] = cov[i * n_vars + j];
            }
        }

        NdArray::new(cov, vec![n_vars, n_vars])
    }

    /// Compute histogram.
    ///
    /// Returns (counts, bin_edges).
    ///
    /// NaN values are skipped. The bin edges span the finite values only.
    /// Constant data uses the range `[v - s, v + s]` with `s = max(0.5, |v| * f64::EPSILON * bins)`,
    /// so `s` is 0.5 for small `v` (as NumPy) and the bins keep a positive width for large `v`
    /// (NumPy raises an error there).
    /// `-inf` counts in the first bin and `+inf` counts in the last bin.
    /// A bin holds the values from its left edge up to its right edge, without the right
    /// edge; the last bin holds its right edge too. The returned edges decide, as in NumPy.
    /// The result is empty when there are no finite values or `bins` is zero.
    ///
    /// # Panics
    ///
    /// Panics when `bins + 1` overflows `usize`, with the message
    /// `histogram: bins + 1 overflows usize`. Panics or aborts too when the
    /// memory for `bins` counts and `bins + 1` edges cannot be allocated.
    pub fn histogram(&self, bins: usize) -> (Vec<usize>, Vec<f64>) {
        if bins == 0 {
            return (vec![], vec![]);
        }
        assert!(
            bins.checked_add(1).is_some(),
            "histogram: bins + 1 overflows usize"
        );

        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for &val in &self.data {
            if val.is_finite() {
                min = min.min(val);
                max = max.max(val);
            }
        }
        if min > max {
            return (vec![], vec![]);
        }

        if min == max {
            // NumPy widens a zero-width range by 0.5 on each side. Above 2^52
            // the spacing of f64 is more than 1, so the step must be at least
            // one spacing for each bin, or the edges repeat. The result stays finite.
            let step = (min.abs() * f64::EPSILON * bins as f64).max(0.5);
            min = (min - step).max(f64::MIN);
            max = (max + step).min(f64::MAX);
        }

        let mut counts = vec![0usize; bins];
        // When `max - min` overflows, work with halved values so that finite
        // input gives finite edges and correct counts.
        let wide = !(max - min).is_finite();
        let mut bin_edges: Vec<f64> = if wide {
            (0..=bins)
                .map(|i| {
                    let t = i as f64 / bins as f64;
                    min * (1.0 - t) + max * t
                })
                .collect()
        } else {
            let bin_width = (max - min) / bins as f64;
            (0..=bins).map(|i| min + i as f64 * bin_width).collect()
        };
        let bin_width = (max - min) / bins as f64;
        let half_range = max / 2.0 - min / 2.0;
        // The last edge is exactly the maximum, as in NumPy.
        bin_edges[bins] = max;

        for &val in &self.data {
            if val.is_nan() {
                continue;
            }
            let pos = if wide {
                (val / 2.0 - min / 2.0) / half_range * bins as f64
            } else {
                (val - min) / bin_width
            };
            let mut bin_idx = pos.floor() as usize;
            if bin_idx >= bins {
                bin_idx = bins - 1;
            }
            // The division can round across an edge. The returned edges decide, as in NumPy.
            if bin_idx > 0 && val < bin_edges[bin_idx] {
                bin_idx -= 1;
            } else if bin_idx + 1 < bins && val >= bin_edges[bin_idx + 1] {
                bin_idx += 1;
            }
            counts[bin_idx] += 1;
        }

        (counts, bin_edges)
    }
}

#[cfg(test)]
mod equal_values_tests {
    use super::*;

    /// A linear relation has a correlation of at most 1, so `sqrt(1 - r^2)` is a number (#1651).
    #[test]
    fn a_correlation_is_never_above_one() {
        for n in 3..200 {
            let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin() * 0.1).collect();
            let rows: Vec<f64> = x.iter().copied().chain(x.iter().map(|v| 3.0 * v)).collect();
            let c = NdArray::new(rows, vec![2, n]).unwrap().corrcoef().unwrap();
            assert!(
                c.data().iter().all(|r| *r <= 1.0 && *r > 1.0 - 1e-12),
                "{c:?}"
            );
        }
    }

    /// A NaN in the lower triangle is an error, as in LAPACK.
    #[test]
    fn cholesky_rejects_nan() {
        for k in [0, 2, 3] {
            let mut a = vec![4.0, 1.0, 1.0, 3.0];
            a[k] = f64::NAN;
            assert!(
                NdArray::new(a, vec![2, 2]).unwrap().cholesky().is_err(),
                "{k}"
            );
        }
    }

    /// The sum of many equal values has a rounding error. It is not a variance (#1648).
    #[test]
    fn equal_values_have_no_skew_kurtosis_zscore_or_correlation() {
        for n in [4, 7, 1000, 100_000] {
            let a = NdArray::new(vec![0.1; n], vec![n]).unwrap();
            assert!(a.skew().is_nan() && a.kurtosis().is_nan(), "{n}");
            assert!(a.zscore().data().iter().all(|z| z.is_nan()), "{n}");
        }
        let rows = vec![0.1, 0.1, 0.1, 1.0, 2.0, 4.0];
        let c = NdArray::new(rows, vec![2, 3]).unwrap().corrcoef().unwrap();
        assert!(c.data()[..3].iter().all(|v| v.is_nan()), "{c:?}");
        assert!((c.data()[3] - 1.0).abs() < 1e-12);
    }

    /// The same rule for the mean, the variance and the covariance (#1680).
    #[test]
    fn equal_values_have_no_variance() {
        for n in [3, 7, 30] {
            let a = NdArray::new(vec![0.1; n], vec![1, n]).unwrap();
            assert_eq!((a.mean(), a.mean_f64()), (0.1, 0.1));
            assert_eq!((a.var(), a.std_pop()), (0.0, 0.0));
            assert_eq!(a.mean_axis(1).unwrap().data(), [0.1]);
            assert_eq!(a.std_axis(1).unwrap().data(), [0.0]);
            assert_eq!(a.cov().unwrap().data(), [0.0]);
            let line = NdArray::new(vec![0.1; n], vec![n]).unwrap();
            let rolling = line.rolling(3).unwrap();
            assert_eq!(rolling.mean().data()[n - 1], 0.1);
            assert_eq!(rolling.var().data()[n - 1], 0.0);
            assert_eq!(rolling.std().data()[n - 1], 0.0);
        }
    }

    /// The value between two equal numbers was one step above them (#1692).
    #[test]
    fn a_value_between_two_numbers_is_not_outside_of_them() {
        assert_eq!(between(0.1, 0.1, 0.18), 0.1);
        assert_eq!(between(1.0, 2.0, 0.25), 1.25);
        assert_eq!(between(1.0, 2.0, 0.75), 1.75);
        // The distance of the two numbers is above the largest f64.
        assert_eq!(between(-f64::MAX, f64::MAX, 0.5), 0.0);
        assert_eq!(between(f64::INFINITY, f64::INFINITY, 0.5), f64::INFINITY);
        for i in 1..1000 {
            let (b, t) = (0.1 + f64::from(i) * 1e-17, f64::from(i) / 1000.0);
            assert!((0.1..=b).contains(&between(0.1, b, t)), "{i}");
        }
    }

    /// The sum of a part of the window is infinite, and the sum of the window is not (#1692).
    #[test]
    fn the_rolling_mean_does_not_overflow_before_the_window_does() {
        let data = vec![0.0, 0.0, -1.7e308, 0.0, 1.7e308, 1.7e308, 0.0, 0.0];
        let array = NdArray::new(data, vec![8]).unwrap();
        let got = array.rolling(4).unwrap().min_periods(1).unwrap().mean();
        assert_eq!(got.data()[5], 4.25e307);
        assert_eq!(got.data()[6], f64::INFINITY);
        assert_eq!(array.percentile(50.0), Some(0.0));
        let equal = NdArray::new(vec![0.1, 0.1], vec![2]).unwrap();
        assert_eq!(equal.percentile(18.0), Some(0.1));
    }

    /// The rolling mean does not go over each window, but it gives the mean of the window.
    #[test]
    fn the_rolling_mean_is_the_mean_of_each_window() {
        // Large values that cancel, equal values, and values that are not finite.
        let mut data: Vec<f64> = (0..50).map(|i| (i * i % 17) as f64 * 0.1).collect();
        (data[5], data[6]) = (1e16, -1e16);
        data[20..29].fill(0.1);
        (data[35], data[42]) = (f64::INFINITY, f64::NAN);
        let array = NdArray::new(data.clone(), vec![50]).unwrap();
        let whole: Vec<i64> = (0..50).map(|i| i * i % 23 - 9).collect();
        let integers = NdArray::new(whole.clone(), vec![50]).unwrap();
        for window in [1, 2, 3, 7, 16, 49, 50, 51, usize::MAX] {
            for least in [0, 1, window.min(5), window] {
                let rolling = array.rolling(window).unwrap().min_periods(least).unwrap();
                let got = rolling.mean();
                let rolling = integers.rolling(window).unwrap();
                let exact = rolling.min_periods(least).unwrap().mean();
                for i in 0..50 {
                    let start = (i + 1_usize).saturating_sub(window);
                    let (mut want, mut want_exact) = (0.0, 0);
                    if i + 1 >= least {
                        want = mean_of(&data[start..=i]);
                        want_exact = mean_of(&whole[start..=i]);
                    }
                    let got = got.data()[i];
                    let near = (got - want).abs() <= 4.0 * f64::EPSILON * want.abs();
                    let same = got == want || (got.is_nan() && want.is_nan());
                    assert!(same || near, "{window} {least} {i}: {got} {want}");
                    assert_eq!(exact.data()[i], want_exact, "{window} {least} {i}");
                }
            }
        }
    }

    /// The sum of many Unix times has a rounding error, and the mean must not get it (#1688).
    #[test]
    fn the_mean_of_large_values_has_no_error_of_the_sum() {
        let base = 1.7e9;
        let data: Vec<f64> = (0..20_000).map(|i| base + (i % 7) as f64 * 0.1).collect();
        let offsets: Vec<f64> = data.iter().map(|x| x - base).collect();
        let want = base + offsets.iter().sum::<f64>() / 20_000.0;
        assert!((mean_of(&data) - want).abs() <= 2.4e-7);
        // Large values that cancel (#1690).
        assert_eq!(mean_of(&[1e16, -1e16, 1.0, 0.5]), 0.375);
        assert_eq!(mean_of(&[1e8_f32, -1e8, 1.0, 0.5]), 0.375);
        // An infinite mean stays infinite.
        assert_eq!(mean_of(&[1.0, f64::INFINITY]), f64::INFINITY);
    }

    /// The plain sum of a million `0.1_f32` is 100958.34 (#1697).
    #[test]
    fn a_sum_of_many_f32_has_no_large_error() {
        let n = 1_000_000;
        let tenth = NdArray::new(vec![0.1_f32; n], vec![n]).unwrap();
        let one = NdArray::new(vec![1.0_f32; n], vec![n]).unwrap();
        let (row, column) = (
            tenth.reshape(vec![1, n]).unwrap(),
            one.reshape(vec![n, 1]).unwrap(),
        );
        let want = 100_000.0_f32;
        assert_eq!(tenth.sum(), want);
        // The mean of values that are not all equal, and a window that is not the whole array.
        let mut other = vec![0.1_f32; n];
        other[0] = 0.2;
        assert!((mean_of(&other) - 0.1).abs() <= 2e-7);
        let other = NdArray::new(other, vec![n]).unwrap();
        let means = other.rolling(n - 1).unwrap().mean();
        for mean in &means.data()[n - 2..] {
            assert!((mean - 0.1).abs() <= 2e-7, "{mean}");
        }
        assert_eq!(tenth.checked_sum().unwrap(), want);
        assert_eq!(tenth.cumsum().data()[n - 1], want);
        assert_eq!(tenth.rolling(n).unwrap().sum().data()[n - 1], want);
        assert_eq!(row.sum_axis(1).unwrap().data(), &[want]);
        assert_eq!(tenth.dot(&one).unwrap().data(), &[want]);
        assert_eq!(row.dot(&one).unwrap().data(), &[want]);
        // Each block of a matrix product is a plain sum.
        let product = row.matmul(&column).unwrap().data()[0];
        assert!((product - want).abs() <= 0.2, "{product}");

        // Each value is 0.1 from the mean.
        let data: Vec<f32> = (0..n).map(|i| [0.0, 0.2][i % 2]).collect();
        let spread = NdArray::new(data, vec![1, n]).unwrap();
        let axis = spread.var_axis(1).unwrap();
        for var in [spread.var(), spread.var_pop(), axis.data()[0]] {
            assert!((var - 0.01).abs() <= 2e-8, "{var}");
        }
    }

    /// One type goes through each path of `matmul`: errors, a short and a long inner length.
    #[test]
    fn matmul_checks_the_shapes_and_adds_in_blocks() {
        let ones = |shape: Vec<usize>| {
            let size = shape.iter().product();
            NdArray::new(vec![1.0_f64; size], shape).unwrap()
        };
        assert!(ones(vec![3]).matmul(&ones(vec![3, 1])).is_err());
        assert!(ones(vec![2, 3]).matmul(&ones(vec![2, 3])).is_err());
        let huge = 1 << 40;
        assert!(ones(vec![huge, 0]).matmul(&ones(vec![0, huge])).is_err());
        for k in [1, 127, 128, 129, 256, 300] {
            let product = ones(vec![2, k]).matmul(&ones(vec![k, 3])).unwrap();
            assert_eq!(product.data(), &[k as f64; 6]);
        }
        // One block alone is infinite, and the whole sum is not (#1699).
        let big = f64::MAX * 0.9;
        let mut data = vec![0.0; 300];
        for (i, x) in [(0, -big), (128, big), (129, big), (130, -big)] {
            data[i] = x;
        }
        let row = NdArray::new(data, vec![1, 300]).unwrap();
        let mut other = vec![1.0; 600];
        other[1] = f64::NAN;
        let other = NdArray::new(other, vec![300, 2]).unwrap();
        let product = row.matmul(&other).unwrap();
        assert_eq!(product.data()[0], 0.0);
        assert!(product.data()[1].is_nan());
    }

    /// The lost part of an infinite sum is NaN, and must not get into the result (#1697).
    #[test]
    fn an_infinite_sum_stays_infinite_and_integers_wrap() {
        let mut data = vec![1.0_f64; 300];
        data[7] = f64::INFINITY;
        let a = NdArray::new(data, vec![300]).unwrap();
        let (row, column) = (
            a.reshape(vec![1, 300]).unwrap(),
            a.reshape(vec![300, 1]).unwrap(),
        );
        assert_eq!(a.sum(), f64::INFINITY);
        assert_eq!(a.cumsum().data()[6..9], [7.0, f64::INFINITY, f64::INFINITY]);
        assert_eq!(row.matmul(&column).unwrap().data(), &[f64::INFINITY]);

        let big = NdArray::new(vec![i32::MAX; 300], vec![300]).unwrap();
        let (row, column) = (
            big.reshape(vec![1, 300]).unwrap(),
            big.reshape(vec![300, 1]).unwrap(),
        );
        assert_eq!(big.sum(), -300);
        assert_eq!(row.matmul(&column).unwrap().data(), &[300]);
    }
}
