//! Arithmetic operations for N-dimensional arrays.
//!
//! Implements element-wise operations with NumPy-style broadcasting.

use super::dtype::ArrayElement;
use super::error::Result;
use super::ndarray::NdArray;
use super::shape::Shape;
use std::ops::{Add, Div, Mul, Sub};

/// Trait for numeric operations.
///
/// The `elem_*` methods are the element rules of the array operations.
/// Float types use the plain IEEE operations. Integer types wrap on overflow
/// in every build, and an integer division by zero gives 0, as in NumPy.
pub trait NumericOps:
    ArrayElement + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
    /// Add two elements. Integers wrap on overflow.
    fn elem_add(self, other: Self) -> Self;
    /// Subtract two elements. Integers wrap on overflow.
    fn elem_sub(self, other: Self) -> Self;
    /// Multiply two elements. Integers wrap on overflow.
    fn elem_mul(self, other: Self) -> Self;
    /// Divide two elements. An integer division by zero gives 0, and the
    /// minimum value divided by -1 wraps.
    fn elem_div(self, other: Self) -> Self;
}

macro_rules! impl_numeric_ops_float {
    ($($t:ty),*) => {$(
        impl NumericOps for $t {
            fn elem_add(self, other: Self) -> Self {
                self + other
            }
            fn elem_sub(self, other: Self) -> Self {
                self - other
            }
            fn elem_mul(self, other: Self) -> Self {
                self * other
            }
            fn elem_div(self, other: Self) -> Self {
                self / other
            }
        }
    )*};
}

macro_rules! impl_numeric_ops_int {
    ($($t:ty),*) => {$(
        impl NumericOps for $t {
            fn elem_add(self, other: Self) -> Self {
                self.wrapping_add(other)
            }
            fn elem_sub(self, other: Self) -> Self {
                self.wrapping_sub(other)
            }
            fn elem_mul(self, other: Self) -> Self {
                self.wrapping_mul(other)
            }
            fn elem_div(self, other: Self) -> Self {
                if other == 0 {
                    0
                } else {
                    self.wrapping_div(other)
                }
            }
        }
    )*};
}

impl_numeric_ops_float!(f32, f64);
impl_numeric_ops_int!(i32, i64);

impl<T: NumericOps> NdArray<T> {
    /// Element-wise addition with broadcasting.
    ///
    /// # Errors
    ///
    /// Returns an error if the two shapes cannot broadcast to a common shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use arraykit::NdArray;
    ///
    /// let a = NdArray::new(vec![1, 2, 3, 4], vec![2, 2]).unwrap();
    /// let b = NdArray::new(vec![10, 20], vec![2]).unwrap();
    /// assert_eq!(a.add(&b).unwrap().data(), &[11, 22, 13, 24]);
    /// ```
    pub fn add(&self, other: &NdArray<T>) -> Result<NdArray<T>> {
        self.binary_op(other, |a, b| a.elem_add(b))
    }

    /// Element-wise subtraction with broadcasting.
    pub fn sub(&self, other: &NdArray<T>) -> Result<NdArray<T>> {
        self.binary_op(other, |a, b| a.elem_sub(b))
    }

    /// Element-wise multiplication with broadcasting.
    pub fn mul(&self, other: &NdArray<T>) -> Result<NdArray<T>> {
        self.binary_op(other, |a, b| a.elem_mul(b))
    }

    /// Element-wise division with broadcasting.
    ///
    /// An integer division by zero gives 0. Integer overflow wraps.
    pub fn div(&self, other: &NdArray<T>) -> Result<NdArray<T>> {
        self.binary_op(other, |a, b| a.elem_div(b))
    }

    /// Apply a binary operation with broadcasting.
    fn binary_op<F>(&self, other: &NdArray<T>, op: F) -> Result<NdArray<T>>
    where
        F: Fn(T, T) -> T,
    {
        let broadcast_shape = Shape::broadcast(self.shape(), other.shape())?;

        // Broadcast both arrays to the target shape
        let a = self.broadcast_to(&broadcast_shape)?;
        let b = other.broadcast_to(&broadcast_shape)?;

        // Apply operation element-wise
        let data: Vec<T> = a
            .data()
            .iter()
            .zip(b.data())
            .map(|(&x, &y)| op(x, y))
            .collect();

        NdArray::new(data, broadcast_shape)
    }

    /// Add a scalar to all elements.
    pub fn add_scalar(&self, scalar: T) -> NdArray<T> {
        let data: Vec<T> = self.data().iter().map(|&x| x.elem_add(scalar)).collect();
        NdArray {
            data,
            shape: self.shape().clone(),
        }
    }

    /// Multiply all elements by a scalar.
    pub fn mul_scalar(&self, scalar: T) -> NdArray<T> {
        let data: Vec<T> = self.data().iter().map(|&x| x.elem_mul(scalar)).collect();
        NdArray {
            data,
            shape: self.shape().clone(),
        }
    }
}

// Implement std::ops traits for ergonomic syntax

impl<T: NumericOps> Add for &NdArray<T> {
    type Output = Result<NdArray<T>>;

    fn add(self, rhs: Self) -> Self::Output {
        self.add(rhs)
    }
}

impl<T: NumericOps> Sub for &NdArray<T> {
    type Output = Result<NdArray<T>>;

    fn sub(self, rhs: Self) -> Self::Output {
        self.sub(rhs)
    }
}

impl<T: NumericOps> Mul for &NdArray<T> {
    type Output = Result<NdArray<T>>;

    fn mul(self, rhs: Self) -> Self::Output {
        self.mul(rhs)
    }
}

impl<T: NumericOps> Div for &NdArray<T> {
    type Output = Result<NdArray<T>>;

    fn div(self, rhs: Self) -> Self::Output {
        self.div(rhs)
    }
}
