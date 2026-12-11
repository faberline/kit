//! Shape and stride utilities for N-dimensional arrays.

use super::error::{ArrayError, Result};

/// Shape descriptor for N-dimensional arrays.
///
/// A public `Shape` always has row-major (C-style) strides, because
/// [`NdArray`](crate::NdArray) stores its data in row-major order. Only the
/// crate's own views build a shape with other strides, so code outside the
/// crate cannot give an array strides that do not match its data:
///
/// ```compile_fail
/// use arraykit::Shape;
///
/// let shape = Shape::with_strides(vec![2, 2], vec![2, 2]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: Vec<usize>,
    strides: Vec<usize>,
}

impl Shape {
    /// Create a new shape with row-major (C-style) strides.
    pub fn new(dims: Vec<usize>) -> Self {
        let strides = Self::compute_strides(&dims);
        Self { dims, strides }
    }

    /// Create a shape with custom strides. Only views use this, so it is not
    /// public: an `NdArray` with strides that are not row-major reads the
    /// wrong cell or panics.
    pub(crate) fn with_strides(dims: Vec<usize>, strides: Vec<usize>) -> Result<Self> {
        if dims.len() != strides.len() {
            return Err(ArrayError::ShapeMismatch {
                expected: dims.clone(),
                got: vec![strides.len()],
            });
        }
        Ok(Self { dims, strides })
    }

    /// Compute row-major strides for given dimensions.
    fn compute_strides(dims: &[usize]) -> Vec<usize> {
        if dims.is_empty() {
            return vec![];
        }
        let mut strides = vec![1usize; dims.len()];
        for i in (0..dims.len() - 1).rev() {
            strides[i] = strides[i + 1].saturating_mul(dims[i + 1]);
        }
        strides
    }

    /// Number of dimensions (rank).
    pub fn ndim(&self) -> usize {
        self.dims.len()
    }

    /// Dimensions as a slice.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Strides as a slice.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Total number of elements.
    ///
    /// If the product of the dimensions does not fit in `usize`, the result
    /// is `usize::MAX`. No array can hold that many elements, so
    /// `NdArray::new` and `NdArray::reshape` return an error for such a shape.
    pub fn size(&self) -> usize {
        self.dims.iter().fold(1usize, |n, &d| n.saturating_mul(d))
    }

    /// Check if a multi-dimensional index is valid.
    pub fn contains(&self, index: &[usize]) -> bool {
        if index.len() != self.dims.len() {
            return false;
        }
        index.iter().zip(&self.dims).all(|(i, d)| i < d)
    }

    /// Convert multi-dimensional index to linear offset.
    ///
    /// Returns `ArrayError::IndexOutOfBounds` when the index is outside the
    /// shape, or when the offset does not fit in `usize`. The second case
    /// happens only for a shape whose size is above `usize::MAX`, which no
    /// array can hold.
    pub fn offset(&self, index: &[usize]) -> Result<usize> {
        let out_of_bounds = || ArrayError::IndexOutOfBounds {
            index: index.to_vec(),
            shape: self.dims.clone(),
        };
        if !self.contains(index) {
            return Err(out_of_bounds());
        }
        index
            .iter()
            .zip(&self.strides)
            .try_fold(0usize, |acc, (&i, &s)| {
                i.checked_mul(s).and_then(|x| acc.checked_add(x))
            })
            .ok_or_else(out_of_bounds)
    }

    /// Compute the broadcast shape of two shapes following NumPy rules.
    pub fn broadcast(a: &Shape, b: &Shape) -> Result<Shape> {
        let max_ndim = a.ndim().max(b.ndim());
        let mut result = vec![0; max_ndim];

        for (i, out) in result.iter_mut().enumerate() {
            let a_dim = if i < max_ndim - a.ndim() {
                1
            } else {
                a.dims[i - (max_ndim - a.ndim())]
            };
            let b_dim = if i < max_ndim - b.ndim() {
                1
            } else {
                b.dims[i - (max_ndim - b.ndim())]
            };

            if a_dim == b_dim {
                *out = a_dim;
            } else if a_dim == 1 {
                *out = b_dim;
            } else if b_dim == 1 {
                *out = a_dim;
            } else {
                return Err(ArrayError::BroadcastError {
                    left: a.dims.clone(),
                    right: b.dims.clone(),
                });
            }
        }

        Ok(Shape::new(result))
    }

    /// Get broadcast strides for this shape to match target shape.
    pub fn broadcast_strides(&self, target: &Shape) -> Result<Vec<usize>> {
        // Guard: target must have >= rank than self
        if target.ndim() < self.ndim() {
            return Err(ArrayError::BroadcastError {
                left: self.dims.clone(),
                right: target.dims.clone(),
            });
        }

        let offset = target.ndim() - self.ndim();
        let mut result = vec![0; target.ndim()];

        for (i, out) in result.iter_mut().enumerate() {
            if i < offset {
                *out = 0; // Broadcast dimension
            } else {
                let self_idx = i - offset;
                if self.dims[self_idx] == target.dims[i] {
                    *out = self.strides[self_idx];
                } else if self.dims[self_idx] == 1 {
                    *out = 0; // Broadcast this dimension
                } else {
                    return Err(ArrayError::BroadcastError {
                        left: self.dims.clone(),
                        right: target.dims.clone(),
                    });
                }
            }
        }

        Ok(result)
    }
}

impl From<Vec<usize>> for Shape {
    fn from(dims: Vec<usize>) -> Self {
        Shape::new(dims)
    }
}

impl From<&[usize]> for Shape {
    fn from(dims: &[usize]) -> Self {
        Shape::new(dims.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offset_overflow_is_an_error() {
        let shape = Shape::new(vec![3, (usize::MAX / 2) + 1]);
        assert!(shape.contains(&[2, 0]));
        assert!(matches!(
            shape.offset(&[2, 0]),
            Err(ArrayError::IndexOutOfBounds { .. })
        ));
        // The sum can overflow when no single product does.
        let shape = Shape::with_strides(vec![2, 2], vec![usize::MAX, usize::MAX]).unwrap();
        assert!(shape.offset(&[1, 1]).is_err());
        assert_eq!(shape.offset(&[1, 0]).unwrap(), usize::MAX);
        assert_eq!(shape.offset(&[0, 0]).unwrap(), 0);
    }

    #[test]
    fn with_strides_length_mismatch_is_error() {
        let error = Shape::with_strides(vec![2, 3], vec![1]).unwrap_err();
        assert_eq!(
            error,
            ArrayError::ShapeMismatch {
                expected: vec![2, 3],
                got: vec![1]
            }
        );
    }

    #[test]
    fn with_strides_keeps_the_given_strides() {
        let shape = Shape::with_strides(vec![2, 3], vec![1, 2]).unwrap();
        assert_eq!(shape.dims(), &[2, 3]);
        assert_eq!(shape.strides(), &[1, 2]);
    }
}
