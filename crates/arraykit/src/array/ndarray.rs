//! Core N-dimensional array implementation.

use super::dtype::{ArrayElement, RangeElement};
use super::error::{ArrayError, Result};
use super::shape::Shape;
use super::slice::{AxisSlice, SliceInfo};
use super::view::ArrayView;
use std::fmt;

/// N-dimensional array with contiguous storage and NumPy-like semantics.
#[derive(Clone)]
pub struct NdArray<T: ArrayElement> {
    pub(crate) data: Vec<T>,
    pub(crate) shape: Shape,
}

impl<T: ArrayElement> NdArray<T> {
    /// Create an array from data and shape.
    ///
    /// The data is in row-major order.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::DataLengthMismatch`] if `data.len()` is not the
    /// number of elements that `shape` needs.
    ///
    /// # Examples
    ///
    /// ```
    /// use arraykit::NdArray;
    ///
    /// let a = NdArray::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    /// assert_eq!(a.dims(), &[2, 2]);
    /// assert_eq!(a.get(&[1, 0]).unwrap(), 3.0);
    /// assert!(NdArray::new(vec![1.0, 2.0, 3.0], vec![2, 2]).is_err());
    /// ```
    pub fn new(data: Vec<T>, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        let expected = shape.size();
        if data.len() != expected {
            return Err(ArrayError::DataLengthMismatch {
                len: data.len(),
                shape: shape.dims().to_vec(),
                expected,
            });
        }
        Ok(Self { data, shape })
    }

    /// Create an array filled with zeros.
    ///
    /// # Panics
    ///
    /// Panics if the shape has more elements than a `Vec` can hold, for
    /// example a shape whose size does not fit in `usize`. The same holds for
    /// `ones` and `full`.
    ///
    /// # Examples
    ///
    /// ```
    /// use arraykit::NdArray;
    ///
    /// let z = NdArray::<f64>::zeros(vec![2, 3]);
    /// assert_eq!(z.size(), 6);
    /// assert!(z.data().iter().all(|&x| x == 0.0));
    /// ```
    pub fn zeros(shape: impl Into<Shape>) -> Self {
        let shape = shape.into();
        let size = shape.size();
        Self {
            data: vec![T::zero(); size],
            shape,
        }
    }

    /// Create an array filled with ones.
    ///
    /// # Examples
    ///
    /// ```
    /// use arraykit::NdArray;
    ///
    /// let o = NdArray::<i32>::ones(vec![3]);
    /// assert_eq!(o.data(), &[1, 1, 1]);
    /// ```
    pub fn ones(shape: impl Into<Shape>) -> Self {
        let shape = shape.into();
        let size = shape.size();
        Self {
            data: vec![T::one(); size],
            shape,
        }
    }

    /// Create an array filled with a specific value.
    pub fn full(shape: impl Into<Shape>, value: T) -> Self {
        let shape = shape.into();
        let size = shape.size();
        Self {
            data: vec![value; size],
            shape,
        }
    }

    /// Create a 1D array from a range.
    ///
    /// Returns an error if `step` is zero, if a float `start`, `stop` or `step` is
    /// infinite or NaN, or if the array would be larger than `isize::MAX` bytes
    /// (NumPy raises `ValueError` for these). Returns an empty array if the range
    /// is empty (for example `start >= stop` with a positive step). The length
    /// is `ceil((stop - start) / step)` and element `i` is `start + i * step`,
    /// as in NumPy.
    ///
    /// # Example
    /// ```
    /// use arraykit::NdArray;
    /// let a = NdArray::arange(0, 5, 2).unwrap();
    /// assert_eq!(a.data(), &[0, 2, 4]);
    /// ```
    pub fn arange(start: T, stop: T, step: T) -> Result<Self>
    where
        T: RangeElement,
    {
        if step == T::zero() {
            return Err(ArrayError::InvalidOperation(
                "arange step must not be zero".into(),
            ));
        }
        check_arange_len(
            T::range_bounds_ok(start, stop, step),
            T::range_len(start, stop, step),
            std::mem::size_of::<T>(),
        )
        .map(|len| Self {
            data: (0..len).map(|i| T::range_nth(start, step, i)).collect(),
            shape: Shape::new(vec![len]),
        })
    }

    /// Create a 2D identity matrix.
    ///
    /// # Panics
    ///
    /// Panics with "eye: n * n overflows usize" if `n * n` does not fit in `usize`.
    ///
    /// # Example
    /// ```
    /// use arraykit::NdArray;
    /// let eye = NdArray::<f64>::eye(3);
    /// assert_eq!(eye.dims(), &[3, 3]);
    /// assert_eq!(eye.data(), &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    /// ```
    pub fn eye(n: usize) -> Self {
        let size = n.checked_mul(n).expect("eye: n * n overflows usize");
        let mut data = vec![T::zero(); size];
        for i in 0..n {
            data[i * n + i] = T::one();
        }
        Self {
            data,
            shape: Shape::new(vec![n, n]),
        }
    }

    /// Create an identity matrix (alias for eye).
    ///
    /// # Panics
    ///
    /// Panics if `n * n` does not fit in `usize`, as `eye` does.
    pub fn identity(n: usize) -> Self {
        Self::eye(n)
    }

    /// Create a diagonal matrix from a 1D array, or extract diagonal from 2D.
    pub fn diag(arr: &NdArray<T>) -> Result<Self> {
        match arr.ndim() {
            1 => {
                // Create diagonal matrix from 1D array
                let n = arr.size();
                let mut data = try_zeros_vec::<T>(&[n, n])?;
                for i in 0..n {
                    data[i * n + i] = arr.data[i];
                }
                Ok(Self {
                    data,
                    shape: Shape::new(vec![n, n]),
                })
            }
            2 => {
                // Extract diagonal from 2D matrix
                let dims = arr.dims();
                let n = dims[0].min(dims[1]);
                let mut data = Vec::with_capacity(n);
                for i in 0..n {
                    data.push(arr.data[i * dims[1] + i]);
                }
                Ok(Self {
                    data,
                    shape: Shape::new(vec![n]),
                })
            }
            _ => Err(ArrayError::ShapeMismatch {
                expected: vec![1],
                got: arr.dims().to_vec(),
            }),
        }
    }

    /// Get the shape of this array.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Get dimensions as a slice.
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }

    /// Borrow this array as a view. The view shares the buffer; nothing is copied.
    pub fn view(&self) -> ArrayView<'_, T> {
        ArrayView::new(&self.data, 0, self.shape.clone())
    }

    /// Get the number of dimensions (rank).
    pub fn ndim(&self) -> usize {
        self.shape.ndim()
    }

    /// Get the total number of elements.
    pub fn size(&self) -> usize {
        self.shape.size()
    }

    /// Get the underlying data as a slice.
    pub fn data(&self) -> &[T] {
        &self.data
    }

    /// Get mutable access to the underlying data.
    pub fn data_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Get element at multi-dimensional index.
    pub fn get(&self, index: &[usize]) -> Result<T> {
        let offset = self.shape.offset(index)?;
        Ok(self.data[offset])
    }

    /// Set element at multi-dimensional index.
    pub fn set(&mut self, index: &[usize], value: T) -> Result<()> {
        let offset = self.shape.offset(index)?;
        self.data[offset] = value;
        Ok(())
    }

    /// Reshape the array (must have same total size).
    ///
    /// Returns a new array. The data is copied.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::ShapeMismatch`] if the new shape has a different
    /// number of elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use arraykit::NdArray;
    ///
    /// let a = NdArray::arange(0, 6, 1).unwrap();
    /// let b = a.reshape(vec![2, 3]).unwrap();
    /// assert_eq!(b.dims(), &[2, 3]);
    /// assert!(a.reshape(vec![4]).is_err());
    /// ```
    pub fn reshape(&self, new_shape: impl Into<Shape>) -> Result<Self> {
        let new_shape = new_shape.into();
        if new_shape.size() != self.size() {
            return Err(ArrayError::ShapeMismatch {
                expected: new_shape.dims().to_vec(),
                got: self.shape.dims().to_vec(),
            });
        }
        Ok(Self {
            data: self.data.clone(),
            shape: new_shape,
        })
    }

    /// Flatten to a 1D array.
    pub fn flatten(&self) -> Self {
        Self {
            data: self.data.clone(),
            shape: Shape::new(vec![self.size()]),
        }
    }

    /// Slice the array.
    pub fn slice(&self, info: &SliceInfo) -> Result<Self> {
        let output_shape = info.output_shape(self.dims())?;
        if self.data.is_empty() || output_shape.contains(&0) {
            // No element to copy: do not walk the index space.
            return Ok(Self {
                data: Vec::new(),
                shape: Shape::new(output_shape),
            });
        }
        let output_size: usize = output_shape.iter().product();

        let mut result = Vec::with_capacity(output_size);
        self.slice_recursive(info.slices(), &mut vec![], &mut result)?;

        Ok(Self {
            data: result,
            shape: Shape::new(output_shape),
        })
    }

    fn slice_recursive(
        &self,
        slices: &[AxisSlice],
        current_index: &mut Vec<usize>,
        result: &mut Vec<T>,
    ) -> Result<()> {
        let axis = current_index.len();

        if axis >= self.ndim() {
            // Base case: collect element
            let offset = self.shape.offset(current_index)?;
            result.push(self.data[offset]);
            return Ok(());
        }

        let slice = if axis < slices.len() {
            slices[axis]
        } else {
            AxisSlice::Full
        };

        let dim_len = self.dims()[axis];
        let norm = slice.normalize(dim_len)?;

        if norm.is_index {
            // Index: single element, recurse
            current_index.push(norm.start);
            self.slice_recursive(slices, current_index, result)?;
            current_index.pop();
        } else if norm.step > 0 {
            // Positive step
            // Step k times from the start: k < output_len keeps the sum in range.
            for k in 0..norm.output_len {
                let i = norm.start as isize + k as isize * norm.step;
                current_index.push(i as usize);
                self.slice_recursive(slices, current_index, result)?;
                current_index.pop();
            }
        } else {
            // Negative step
            for k in 0..norm.output_len {
                let i = norm.start as isize + k as isize * norm.step;
                current_index.push(i as usize);
                self.slice_recursive(slices, current_index, result)?;
                current_index.pop();
            }
        }

        Ok(())
    }

    /// Transpose the array (reverse all axes).
    ///
    /// For 2D arrays, this swaps rows and columns.
    /// For higher dimensions, this reverses the order of all axes.
    pub fn transpose(&self) -> Self {
        if self.ndim() <= 1 {
            return self.clone();
        }

        let old_dims = self.dims();
        let new_dims: Vec<usize> = old_dims.iter().rev().cloned().collect();
        let new_shape = Shape::new(new_dims.clone());

        let mut result = Vec::with_capacity(self.size());
        let mut new_index = vec![0usize; self.ndim()];

        for _ in 0..self.size() {
            // Map new_index to old_index (reverse the axes)
            let old_index: Vec<usize> = new_index.iter().rev().cloned().collect();
            let offset = self.shape.offset(&old_index).unwrap_or(0);
            result.push(self.data[offset]);

            // Increment new_index
            for j in (0..new_dims.len()).rev() {
                new_index[j] += 1;
                if new_index[j] < new_dims[j] {
                    break;
                }
                new_index[j] = 0;
            }
        }

        Self {
            data: result,
            shape: new_shape,
        }
    }

    /// Transpose with specific axis permutation.
    ///
    /// # Arguments
    /// * `axes` - The new order of axes. Must be a permutation of 0..ndim.
    pub fn transpose_axes(&self, axes: &[usize]) -> Result<Self> {
        if axes.len() != self.ndim() {
            return Err(ArrayError::ShapeMismatch {
                expected: self.dims().to_vec(),
                got: axes.to_vec(),
            });
        }

        // Validate axes is a valid permutation
        let mut seen = vec![false; self.ndim()];
        for &ax in axes {
            if ax >= self.ndim() || seen[ax] {
                return Err(ArrayError::ShapeMismatch {
                    expected: (0..self.ndim()).collect(),
                    got: axes.to_vec(),
                });
            }
            seen[ax] = true;
        }

        let old_dims = self.dims();
        let new_dims: Vec<usize> = axes.iter().map(|&ax| old_dims[ax]).collect();
        let new_shape = Shape::new(new_dims.clone());

        let mut result = Vec::with_capacity(self.size());
        let mut new_index = vec![0usize; self.ndim()];

        for _ in 0..self.size() {
            // Map new_index to old_index using axes permutation
            let mut old_index = vec![0usize; self.ndim()];
            for (new_ax, &old_ax) in axes.iter().enumerate() {
                old_index[old_ax] = new_index[new_ax];
            }
            let offset = self.shape.offset(&old_index).unwrap_or(0);
            result.push(self.data[offset]);

            // Increment new_index
            for j in (0..new_dims.len()).rev() {
                new_index[j] += 1;
                if new_index[j] < new_dims[j] {
                    break;
                }
                new_index[j] = 0;
            }
        }

        Ok(Self {
            data: result,
            shape: new_shape,
        })
    }

    /// Broadcast this array to a target shape.
    pub fn broadcast_to(&self, target: &Shape) -> Result<Self> {
        let broadcast_strides = self.shape.broadcast_strides(target)?;
        let size = check_broadcast_size(target.size(), std::mem::size_of::<T>())?;
        let mut result = Vec::with_capacity(size);

        let mut index = vec![0usize; target.ndim()];
        for _ in 0..target.size() {
            let offset: usize = index
                .iter()
                .zip(&broadcast_strides)
                .map(|(i, s)| i * s)
                .sum();
            result.push(self.data[offset]);

            // Increment index
            for j in (0..target.ndim()).rev() {
                index[j] += 1;
                if index[j] < target.dims()[j] {
                    break;
                }
                index[j] = 0;
            }
        }

        Ok(Self {
            data: result,
            shape: target.clone(),
        })
    }
}

impl<T: ArrayElement + fmt::Display> fmt::Debug for NdArray<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NdArray(shape={:?}, dtype={})", self.dims(), T::DTYPE)
    }
}

impl<T: ArrayElement + fmt::Display> fmt::Display for NdArray<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.data.is_empty() {
            // No element to print: do not walk the dims.
            return write!(f, "[]");
        }
        self.fmt_recursive(f, 0, &mut vec![])
    }
}

impl<T: ArrayElement + fmt::Display> NdArray<T> {
    fn fmt_recursive(
        &self,
        f: &mut fmt::Formatter<'_>,
        depth: usize,
        index: &mut Vec<usize>,
    ) -> fmt::Result {
        if depth == self.ndim() {
            let val = self.get(index).map_err(|_| fmt::Error)?;
            write!(f, "{}", val)?;
        } else if depth == self.ndim() - 1 {
            // Last dimension: print as row
            write!(f, "[")?;
            for i in 0..self.dims()[depth] {
                if i > 0 {
                    write!(f, ", ")?;
                }
                index.push(i);
                self.fmt_recursive(f, depth + 1, index)?;
                index.pop();
            }
            write!(f, "]")?;
        } else {
            write!(f, "[")?;
            for i in 0..self.dims()[depth] {
                if i > 0 {
                    write!(f, ",\n{}", " ".repeat(depth + 1))?;
                }
                index.push(i);
                self.fmt_recursive(f, depth + 1, index)?;
                index.pop();
            }
            write!(f, "]")?;
        }
        Ok(())
    }
}

/// Check the bounds and the length of an `arange` result. This is not generic, so
/// that one copy of the error paths serves every element type.
fn check_arange_len(bounds_ok: bool, len: usize, elem_size: usize) -> Result<usize> {
    if !bounds_ok {
        return Err(ArrayError::InvalidOperation(
            "arange bounds must be finite".into(),
        ));
    }
    if len
        .checked_mul(elem_size.max(1))
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(ArrayError::InvalidOperation(
            "arange length exceeds the maximum allowed size".into(),
        ));
    }
    Ok(len)
}

/// Check the element count of a `broadcast_to` result. This is not generic, so
/// that one copy of the error path serves every element type.
fn check_broadcast_size(size: usize, elem_size: usize) -> Result<usize> {
    if size
        .checked_mul(elem_size.max(1))
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(ArrayError::InvalidOperation(
            "broadcast_to: the target shape is too large".into(),
        ));
    }
    Ok(size)
}

/// Error for a result whose size does not fit in memory.
fn result_too_large(dims: &[usize]) -> ArrayError {
    ArrayError::InvalidOperation(format!("result shape {dims:?} is too large"))
}

/// Make an empty vector with room for the elements of a result with the given
/// dims, or return an error.
///
/// The product of the dims can overflow `usize` for an empty operand with a
/// huge dim, and the allocation can fail. The caller gets an error in both cases.
pub(crate) fn try_vec_with_capacity<T>(dims: &[usize]) -> Result<Vec<T>> {
    let len = dims
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| result_too_large(dims))?;
    let mut data = Vec::new();
    if data.try_reserve_exact(len).is_err() {
        return Err(result_too_large(dims));
    }
    Ok(data)
}

/// Make a vector of zeros for a result with the given dims, or return an error.
pub(crate) fn try_zeros_vec<T: ArrayElement>(dims: &[usize]) -> Result<Vec<T>> {
    let mut data = try_vec_with_capacity::<T>(dims)?;
    let len = dims.iter().product();
    data.resize(len, T::zero());
    Ok(data)
}
