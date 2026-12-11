//! DType system for array element types.
//!
//! Supports core numeric types (f32, f64, i32, i64) and boolean.

use std::fmt;

/// Data type descriptor for array elements.
///
/// # Examples
///
/// ```
/// use arraykit::DType;
///
/// assert_eq!(DType::Float64.size(), 8);
/// assert_eq!(DType::Int32.numpy_str(), "int32");
/// assert_eq!(DType::Bool.to_string(), "bool");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DType {
    /// 32-bit floating point (`f32`).
    Float32,
    /// 64-bit floating point (`f64`).
    Float64,
    /// 32-bit signed integer (`i32`).
    Int32,
    /// 64-bit signed integer (`i64`).
    Int64,
    /// Boolean (`bool`).
    Bool,
}

impl DType {
    /// Size in bytes of this dtype.
    pub fn size(&self) -> usize {
        match self {
            DType::Float32 => 4,
            DType::Float64 => 8,
            DType::Int32 => 4,
            DType::Int64 => 8,
            DType::Bool => 1,
        }
    }

    /// NumPy-compatible string representation.
    pub fn numpy_str(&self) -> &'static str {
        match self {
            DType::Float32 => "float32",
            DType::Float64 => "float64",
            DType::Int32 => "int32",
            DType::Int64 => "int64",
            DType::Bool => "bool",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.numpy_str())
    }
}

/// Trait for types that can be stored in an NdArray.
pub trait ArrayElement: Clone + Copy + Default + PartialEq + fmt::Debug + 'static {
    /// The [`DType`] that describes this element type.
    const DTYPE: DType;

    /// The additive identity of the type (`0`, `0.0` or `false`).
    fn zero() -> Self;
    /// The multiplicative identity of the type (`1`, `1.0` or `true`).
    fn one() -> Self;
}

impl ArrayElement for f32 {
    const DTYPE: DType = DType::Float32;
    fn zero() -> Self {
        0.0
    }
    fn one() -> Self {
        1.0
    }
}

impl ArrayElement for f64 {
    const DTYPE: DType = DType::Float64;
    fn zero() -> Self {
        0.0
    }
    fn one() -> Self {
        1.0
    }
}

impl ArrayElement for i32 {
    const DTYPE: DType = DType::Int32;
    fn zero() -> Self {
        0
    }
    fn one() -> Self {
        1
    }
}

impl ArrayElement for i64 {
    const DTYPE: DType = DType::Int64;
    fn zero() -> Self {
        0
    }
    fn one() -> Self {
        1
    }
}

impl ArrayElement for bool {
    const DTYPE: DType = DType::Bool;
    fn zero() -> Self {
        false
    }
    fn one() -> Self {
        true
    }
}

/// Element types that `NdArray::arange` supports.
pub trait RangeElement: ArrayElement + PartialOrd {
    /// Number of elements of `arange(start, stop, step)`. `step` is not zero.
    fn range_len(start: Self, stop: Self, step: Self) -> usize;

    /// Whether `start`, `stop` and `step` are valid bounds. A float bound that is
    /// infinite or NaN is not. `NdArray::arange` returns an error for such a bound.
    fn range_bounds_ok(_start: Self, _stop: Self, _step: Self) -> bool {
        true
    }

    /// The i-th element: `start + i * step`.
    fn range_nth(start: Self, step: Self, i: usize) -> Self;
}

impl RangeElement for i32 {
    fn range_len(start: Self, stop: Self, step: Self) -> usize {
        let (a, b, s) = (start as i128, stop as i128, step as i128);
        if s > 0 && a < b {
            ((b - a + s - 1) / s) as usize
        } else if s < 0 && a > b {
            ((a - b + (-s) - 1) / (-s)) as usize
        } else {
            0
        }
    }

    fn range_nth(start: Self, step: Self, i: usize) -> Self {
        (start as i128 + i as i128 * step as i128) as i32
    }
}

impl RangeElement for i64 {
    fn range_len(start: Self, stop: Self, step: Self) -> usize {
        let (a, b, s) = (start as i128, stop as i128, step as i128);
        if s > 0 && a < b {
            ((b - a + s - 1) / s) as usize
        } else if s < 0 && a > b {
            ((a - b + (-s) - 1) / (-s)) as usize
        } else {
            0
        }
    }

    fn range_nth(start: Self, step: Self, i: usize) -> Self {
        (start as i128 + i as i128 * step as i128) as i64
    }
}

impl RangeElement for f32 {
    fn range_bounds_ok(start: Self, stop: Self, step: Self) -> bool {
        start.is_finite() && stop.is_finite() && step.is_finite()
    }

    fn range_len(start: Self, stop: Self, step: Self) -> usize {
        // An infinite quotient saturates to usize::MAX, which `arange` rejects.
        let n = ((stop as f64 - start as f64) / step as f64).ceil();
        if n > 0.0 {
            n as usize
        } else {
            0
        }
    }

    fn range_nth(start: Self, step: Self, i: usize) -> Self {
        start + (i as f32) * step
    }
}

impl RangeElement for f64 {
    fn range_bounds_ok(start: Self, stop: Self, step: Self) -> bool {
        start.is_finite() && stop.is_finite() && step.is_finite()
    }

    fn range_len(start: Self, stop: Self, step: Self) -> usize {
        // An infinite quotient saturates to usize::MAX, which `arange` rejects.
        let n = ((stop - start) / step).ceil();
        if n > 0.0 {
            n as usize
        } else {
            0
        }
    }

    fn range_nth(start: Self, step: Self, i: usize) -> Self {
        start + (i as f64) * step
    }
}
