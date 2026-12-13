//! Rolling window operations for N-dimensional arrays.

use super::dtype::ArrayElement;
use super::error::{ArrayError, Result};
use super::ndarray::NdArray;
use super::shape::Shape;
use super::stats::{
    add_exact, is_nan_like, mean_of, mean_of_sum, settle, sum_of, StatOps, SUM_BLOCK,
};
use std::ops::Div;

/// Rolling window over a 1D array.
///
/// A NaN in a window gives NaN, as in NumPy. pandas skips it. `count` counts it as a value.
pub struct Rolling<'a, T: ArrayElement> {
    array: &'a NdArray<T>,
    window: usize,
    min_periods: usize,
}

impl<'a, T: ArrayElement> Rolling<'a, T> {
    /// Create a new rolling window.
    ///
    /// Returns `ArrayError::InvalidOperation` when `window` is 0 or when the
    /// array is not 1-dimensional.
    pub fn new(array: &'a NdArray<T>, window: usize) -> Result<Self> {
        if array.ndim() != 1 {
            return Err(ArrayError::InvalidOperation(
                "rolling needs a 1-dimensional array".into(),
            ));
        }
        if window == 0 {
            return Err(ArrayError::InvalidOperation(
                "rolling window must be at least 1".into(),
            ));
        }
        Ok(Self {
            array,
            window,
            min_periods: window,
        })
    }

    /// Set minimum number of observations required.
    ///
    /// Returns `ArrayError::InvalidOperation` when `min_periods` is above the
    /// window, as pandas raises `ValueError`. A window never holds more values than
    /// its length, so no window could be valid.
    pub fn min_periods(mut self, min_periods: usize) -> Result<Self> {
        if min_periods > self.window {
            return Err(ArrayError::InvalidOperation(format!(
                "min_periods {min_periods} must be <= window {}",
                self.window
            )));
        }
        self.min_periods = min_periods;
        Ok(self)
    }
}

impl<'a, T: StatOps> Rolling<'a, T> {
    /// Rolling sum.
    ///
    /// A place before `min_periods` holds zero, because an integer type has no NaN. pandas gives NaN.
    pub fn sum(&self) -> NdArray<T> {
        let n = self.array.size();
        let mut result = Vec::with_capacity(n);

        for i in 0..n {
            if i + 1 < self.min_periods {
                result.push(T::zero());
            } else {
                let start = i.saturating_sub(self.window - 1);
                result.push(sum_of(&self.array.data[start..=i], |x| x));
            }
        }

        NdArray {
            data: result,
            shape: self.array.shape.clone(),
        }
    }

    /// Rolling count.
    pub fn count(&self) -> Vec<usize> {
        let n = self.array.size();
        let mut result = Vec::with_capacity(n);

        for i in 0..n {
            let start = i.saturating_sub(self.window - 1);
            let count = i - start + 1;
            result.push(count.min(self.window));
        }

        result
    }
}

impl<'a, T: StatOps + Div<Output = T>> Rolling<'a, T> {
    /// Rolling mean.
    ///
    /// A place before `min_periods` holds zero, as for `sum`. The division truncates for an
    /// integer type. The time grows with the length of the array, not with the window. Only a window
    /// whose sum is not finite is computed from its own values, so many of them take longer.
    pub fn mean(&self) -> NdArray<T> {
        let data = &self.array.data;
        let window = self.window;
        // The array is cut into blocks of one window. A window is the end of one block and the
        // start of the next one, so no value has to be taken out of a sum.
        let zero = (T::zero(), T::zero());
        let mut ends = vec![zero; data.len()];
        let mut sum = zero;
        for (i, &x) in data.iter().enumerate().rev() {
            if i % window == window - 1 {
                sum = zero;
            }
            sum = add_exact(sum, x);
            if i % SUM_BLOCK == 0 {
                sum = settle(sum);
            }
            ends[i] = sum;
        }

        let mut result = Vec::with_capacity(data.len());
        // The number of equal values up to this place.
        let mut equal = 0;
        // The place after the last NaN and after the last infinite value.
        let (mut after_nan, mut after_infinite) = (0, 0);
        for (i, &x) in data.iter().enumerate() {
            if is_nan_like(x) {
                after_nan = i + 1;
            } else if is_nan_like(x.elem_sub(x)) {
                after_infinite = i + 1;
            }
            if i % window == 0 {
                sum = zero;
            }
            sum = add_exact(sum, x);
            if i % SUM_BLOCK == 0 {
                sum = settle(sum);
            }
            equal = if i > 0 && x == data[i - 1] {
                equal + 1
            } else {
                1
            };
            let count = window.min(i + 1);
            result.push(if count < self.min_periods {
                T::zero()
            } else if equal >= count {
                // The mean of equal values is that value, without the rounding error of the sum.
                x
            } else if i < window || i % window == window - 1 {
                mean_of_sum(sum, count)
            } else {
                let start = i + 1 - window;
                let (total, lost) = add_exact(ends[start], sum.0);
                let mean = mean_of_sum((total, lost.elem_add(sum.1)), count);
                // The sum of a part of the window can be infinite when the sum of the window is
                // not. Such a window is added in its own order.
                let overflow = is_nan_like(mean.elem_sub(mean))
                    && after_nan <= start
                    && (is_nan_like(mean) || after_infinite <= start);
                if overflow {
                    mean_of(&data[start..=i])
                } else {
                    mean
                }
            });
        }

        NdArray {
            data: result,
            shape: self.array.shape.clone(),
        }
    }
}

impl<'a> Rolling<'a, f64> {
    /// Rolling min.
    pub fn min(&self) -> NdArray<f64> {
        let n = self.array.size();
        let mut result = Vec::with_capacity(n);

        for i in 0..n {
            if i + 1 < self.min_periods {
                result.push(f64::NAN);
            } else {
                let start = i.saturating_sub(self.window - 1);
                let min = self.array.data[start..=i]
                    .iter()
                    .fold(f64::INFINITY, |a, &b| {
                        if a.is_nan() || b.is_nan() {
                            f64::NAN
                        } else {
                            a.min(b)
                        }
                    });
                result.push(min);
            }
        }

        NdArray {
            data: result,
            shape: self.array.shape.clone(),
        }
    }

    /// Rolling max.
    pub fn max(&self) -> NdArray<f64> {
        let n = self.array.size();
        let mut result = Vec::with_capacity(n);

        for i in 0..n {
            if i + 1 < self.min_periods {
                result.push(f64::NAN);
            } else {
                let start = i.saturating_sub(self.window - 1);
                let max = self.array.data[start..=i]
                    .iter()
                    .fold(f64::NEG_INFINITY, |a, &b| {
                        if a.is_nan() || b.is_nan() {
                            f64::NAN
                        } else {
                            a.max(b)
                        }
                    });
                result.push(max);
            }
        }

        NdArray {
            data: result,
            shape: self.array.shape.clone(),
        }
    }

    /// Rolling standard deviation.
    pub fn std(&self) -> NdArray<f64> {
        let n = self.array.size();
        let mut result = Vec::with_capacity(n);

        for i in 0..n {
            if i + 1 < self.min_periods {
                result.push(f64::NAN);
            } else {
                let start = i.saturating_sub(self.window - 1);
                let slice = &self.array.data[start..=i];
                let count = slice.len() as f64;
                let mean = mean_of(slice);
                let var = slice.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (count - 1.0);
                result.push(var.sqrt());
            }
        }

        NdArray {
            data: result,
            shape: self.array.shape.clone(),
        }
    }

    /// Rolling variance.
    pub fn var(&self) -> NdArray<f64> {
        let n = self.array.size();
        let mut result = Vec::with_capacity(n);

        for i in 0..n {
            if i + 1 < self.min_periods {
                result.push(f64::NAN);
            } else {
                let start = i.saturating_sub(self.window - 1);
                let slice = &self.array.data[start..=i];
                let count = slice.len() as f64;
                let mean = mean_of(slice);
                let var = slice.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (count - 1.0);
                result.push(var);
            }
        }

        NdArray {
            data: result,
            shape: self.array.shape.clone(),
        }
    }
}

impl<T: ArrayElement> NdArray<T> {
    /// Create a rolling window view.
    pub fn rolling(&self, window: usize) -> Result<Rolling<'_, T>> {
        Rolling::new(self, window)
    }
}

// Additional array manipulation
impl<T: ArrayElement> NdArray<T> {
    /// Remove axes of length 1.
    pub fn squeeze(&self) -> Self {
        let new_dims: Vec<usize> = self.dims().iter().filter(|&&d| d != 1).cloned().collect();
        if new_dims.is_empty() {
            Self {
                data: self.data.clone(),
                shape: Shape::new(vec![1]),
            }
        } else {
            Self {
                data: self.data.clone(),
                shape: Shape::new(new_dims),
            }
        }
    }

    /// Add an axis of length 1 at the specified position.
    ///
    /// `axis` is at most the number of dimensions: an `axis` equal to the number of
    /// dimensions adds the new axis last.
    ///
    /// # Errors
    ///
    /// Returns `ArrayError::InvalidAxis` when `axis` is above the number of
    /// dimensions, as `np.expand_dims` raises `AxisError`.
    pub fn expand_dims(&self, axis: usize) -> Result<Self> {
        let mut new_dims = self.dims().to_vec();
        if axis > new_dims.len() {
            return Err(ArrayError::InvalidAxis {
                axis,
                ndim: new_dims.len() + 1,
            });
        }
        new_dims.insert(axis, 1);
        Ok(Self {
            data: self.data.clone(),
            shape: Shape::new(new_dims),
        })
    }

    /// Reverse the order of elements.
    pub fn flip(&self) -> Self {
        let mut data = self.data.clone();
        data.reverse();
        Self {
            data,
            shape: self.shape.clone(),
        }
    }

    /// Roll elements along the array.
    pub fn roll(&self, shift: isize) -> Self {
        let n = self.size();
        if n == 0 {
            return self.clone();
        }

        let shift = ((shift % n as isize) + n as isize) as usize % n;
        let mut data = Vec::with_capacity(n);
        for i in 0..n {
            let src_idx = (n + i - shift) % n;
            data.push(self.data[src_idx]);
        }

        Self {
            data,
            shape: self.shape.clone(),
        }
    }

    /// Pad array with zeros.
    /// Supports only 1-D arrays; other input returns `ArrayError::InvalidOperation`.
    /// Returns `ArrayError::InvalidOperation` too when the padded size does not fit in `usize`
    /// or when the memory for the result cannot be reserved.
    pub fn pad(&self, pad_width: usize) -> Result<Self> {
        if self.ndim() != 1 {
            return Err(ArrayError::InvalidOperation(format!(
                "pad supports only 1-D arrays; got {}-D",
                self.ndim()
            )));
        }

        let n = self.size();
        let overflow = || ArrayError::InvalidOperation("pad: size overflows usize".into());
        let new_size = pad_width
            .checked_mul(2)
            .and_then(|p| p.checked_add(n))
            .ok_or_else(overflow)?;
        let mut data = Vec::new();
        data.try_reserve_exact(new_size)
            .map_err(|_| ArrayError::InvalidOperation("pad: cannot reserve memory".into()))?;
        data.resize(new_size, T::zero());
        for (i, &v) in self.data.iter().enumerate() {
            data[pad_width + i] = v;
        }

        Ok(Self {
            data,
            shape: Shape::new(vec![new_size]),
        })
    }
}

impl NdArray<f64> {
    /// Compute differences between consecutive elements.
    /// Supports only 1-D arrays; other input returns `ArrayError::InvalidOperation`.
    pub fn diff(&self, n: usize) -> Result<Self> {
        if self.ndim() != 1 {
            return Err(ArrayError::InvalidOperation(format!(
                "diff supports only 1-D arrays; got {}-D",
                self.ndim()
            )));
        }
        if n == 0 {
            return Ok(self.clone());
        }
        if n >= self.size() {
            return Err(ArrayError::InvalidOperation(format!(
                "diff needs n < size; got n = {} and size {}",
                n,
                self.size()
            )));
        }

        let mut result = self.data.clone();
        for _ in 0..n {
            let new_len = result.len() - 1;
            let mut new_result = Vec::with_capacity(new_len);
            for i in 0..new_len {
                new_result.push(result[i + 1] - result[i]);
            }
            result = new_result;
        }

        let result_len = result.len();
        Ok(Self {
            data: result,
            shape: Shape::new(vec![result_len]),
        })
    }

    /// Linear interpolation.
    ///
    /// Returns NaN for each point when `xp` or `fp` is empty, or when `xp` and `fp`
    /// have different lengths.
    ///
    /// `xp` must be in ascending order, as for `numpy.interp`. The function does not check it.
    /// At a knot that is repeated, the result is the value of the last copy, as in NumPy.
    pub fn interp(x: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
        x.iter()
            .map(|&xi| {
                if xp.is_empty() || xp.len() != fp.len() {
                    return f64::NAN;
                }
                if xi.is_nan() {
                    return f64::NAN;
                }
                // One knot gives its value, also when it is NaN, as in NumPy.
                if xi < xp[0] || xp.len() == 1 {
                    return fp[0];
                }
                if xi >= xp[xp.len() - 1] {
                    return fp[fp.len() - 1];
                }

                // The last knot that is not above `xi` is the left end of the interval,
                // as in NumPy. For sorted knots it is before the last index. The clamp
                // keeps an index for knots that are not sorted or hold a NaN.
                let i = xp
                    .partition_point(|&knot| knot <= xi)
                    .clamp(1, xp.len() - 1)
                    - 1;

                // Linear interpolation
                let x0 = xp[i];
                let x1 = xp[i + 1];
                let y0 = fp[i];
                let y1 = fp[i + 1];

                // At the knot the value is exact, also for an infinite neighbour value.
                if xi == x0 {
                    return y0;
                }
                let r = y0 + (y1 - y0) * (xi - x0) / (x1 - x0);
                if !r.is_nan() {
                    return r;
                }
                // NumPy's fallbacks for an infinite neighbour value: the slope form from
                // the right knot, then the common value when both knots are equal.
                let slope = (y1 - y0) / (x1 - x0);
                let r = slope * (xi - x1) + y1;
                if r.is_nan() && y0 == y1 {
                    y0
                } else {
                    r
                }
            })
            .collect()
    }

    /// Numerical gradient.
    /// Supports only 1-D arrays with at least 2 elements; other input returns `ArrayError::InvalidOperation`.
    pub fn gradient(&self) -> Result<Self> {
        if self.ndim() != 1 {
            return Err(ArrayError::InvalidOperation(format!(
                "gradient supports only 1-D arrays; got {}-D",
                self.ndim()
            )));
        }
        if self.size() < 2 {
            return Err(ArrayError::InvalidOperation(format!(
                "gradient needs at least 2 elements; got {}",
                self.size()
            )));
        }

        let n = self.size();
        let mut result = Vec::with_capacity(n);

        // Forward difference for first point
        result.push(self.data[1] - self.data[0]);

        // Central difference for interior points
        for i in 1..n - 1 {
            result.push((self.data[i + 1] - self.data[i - 1]) / 2.0);
        }

        // Backward difference for last point
        result.push(self.data[n - 1] - self.data[n - 2]);

        Ok(Self {
            data: result,
            shape: self.shape.clone(),
        })
    }
}

// Rotate 90 degrees for 2D arrays
/// Source offsets of a counterclockwise quarter turn of an `m` by `n` array.
/// The result is empty, and the function does no loop work, when `m * n` is 0.
fn rot90_sources(m: usize, n: usize) -> Vec<usize> {
    if m == 0 || n == 0 {
        return Vec::new();
    }
    let mut sources = Vec::with_capacity(m * n);
    for j in (0..n).rev() {
        for i in 0..m {
            sources.push(i * n + j);
        }
    }
    sources
}

impl<T: ArrayElement> NdArray<T> {
    /// Rotate array 90 degrees counterclockwise.
    /// Supports only 2-D arrays; other input returns `ArrayError::InvalidOperation`.
    pub fn rot90(&self, k: usize) -> Result<Self> {
        if self.ndim() != 2 {
            return Err(ArrayError::InvalidOperation(format!(
                "rot90 supports only 2-D arrays; got {}-D",
                self.ndim()
            )));
        }

        let k = k % 4;
        if k == 0 {
            return Ok(self.clone());
        }

        let mut result = self.clone();

        for _ in 0..k {
            let (old_m, old_n) = (result.dims()[0], result.dims()[1]);
            let new_data: Vec<T> = rot90_sources(old_m, old_n)
                .into_iter()
                .map(|src| result.data[src])
                .collect();

            result = Self {
                data: new_data,
                shape: Shape::new(vec![old_n, old_m]),
            };
        }

        Ok(result)
    }
}
