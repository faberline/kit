//! Array manipulation operations.
//!
//! Implements stacking, concatenating, splitting, sorting, and utility functions.

use super::dtype::ArrayElement;
use super::error::{ArrayError, Result};
use super::ndarray::NdArray;
use super::shape::Shape;
use std::collections::HashSet;

impl<T: ArrayElement> NdArray<T> {
    /// Concatenate arrays along an existing axis.
    pub fn concatenate(arrays: &[&NdArray<T>], axis: usize) -> Result<NdArray<T>> {
        if arrays.is_empty() {
            return Err(ArrayError::InvalidOperation("empty array list".into()));
        }

        let first = arrays[0];
        let ndim = first.ndim();

        if axis >= ndim {
            return Err(ArrayError::IndexOutOfBounds {
                index: vec![axis],
                shape: first.dims().to_vec(),
            });
        }

        // Verify all arrays have same shape except along axis
        for arr in &arrays[1..] {
            if arr.ndim() != ndim {
                return Err(ArrayError::ShapeMismatch {
                    expected: first.dims().to_vec(),
                    got: arr.dims().to_vec(),
                });
            }
            for (i, (&d1, &d2)) in first.dims().iter().zip(arr.dims()).enumerate() {
                if i != axis && d1 != d2 {
                    return Err(ArrayError::ShapeMismatch {
                        expected: first.dims().to_vec(),
                        got: arr.dims().to_vec(),
                    });
                }
            }
        }

        // Calculate new shape
        let mut new_dims = first.dims().to_vec();
        let lens: Vec<usize> = arrays.iter().map(|a| a.dims()[axis]).collect();
        new_dims[axis] = checked_axis_sum(&lens)?;

        // Build result
        let total_size = Shape::new(new_dims.clone()).size();
        let mut result = Vec::with_capacity(total_size);

        // Each array gives one block of contiguous values for each index of the axes
        // before `axis`. An empty result has no block: do not walk a huge empty axis.
        if total_size > 0 {
            let blocks: usize = new_dims[..axis].iter().product();
            for block in 0..blocks {
                for arr in arrays {
                    let len = arr.data.len() / blocks;
                    result.extend_from_slice(&arr.data[block * len..(block + 1) * len]);
                }
            }
        }

        NdArray::new(result, new_dims)
    }

    /// Stack arrays along a new axis.
    pub fn stack(arrays: &[&NdArray<T>], axis: usize) -> Result<NdArray<T>> {
        if arrays.is_empty() {
            return Err(ArrayError::InvalidOperation("empty array list".into()));
        }

        let first = arrays[0];

        // All arrays must have same shape
        for arr in &arrays[1..] {
            if arr.dims() != first.dims() {
                return Err(ArrayError::ShapeMismatch {
                    expected: first.dims().to_vec(),
                    got: arr.dims().to_vec(),
                });
            }
        }

        if axis > first.ndim() {
            return Err(ArrayError::InvalidAxis {
                axis,
                ndim: first.ndim() + 1,
            });
        }

        // Insert new axis
        let mut new_dims = first.dims().to_vec();
        new_dims.insert(axis, arrays.len());

        let total_size = Shape::new(new_dims.clone()).size();
        let mut result = Vec::with_capacity(total_size);

        // Iterate through result indices
        let mut out_index = vec![0usize; new_dims.len()];

        for _ in 0..total_size {
            let arr_idx = out_index[axis];
            let src_index: Vec<usize> = out_index
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| if i != axis { Some(v) } else { None })
                .collect();

            let offset = arrays[arr_idx].shape.offset(&src_index)?;
            result.push(arrays[arr_idx].data[offset]);

            // Increment index
            for j in (0..new_dims.len()).rev() {
                out_index[j] += 1;
                if out_index[j] < new_dims[j] {
                    break;
                }
                out_index[j] = 0;
            }
        }

        NdArray::new(result, new_dims)
    }

    /// Vertical stack (row-wise, axis=0).
    pub fn vstack(arrays: &[&NdArray<T>]) -> Result<NdArray<T>> {
        if arrays.is_empty() {
            return Err(ArrayError::InvalidOperation("empty array list".into()));
        }

        // As in numpy.vstack, each array of fewer than 2 dimensions becomes
        // one row of shape (1, n). Other arrays stay as they are.
        let rows = arrays
            .iter()
            .map(|a| {
                if a.ndim() < 2 {
                    NdArray::new(a.data().to_vec(), vec![1, a.size()]).map(Some)
                } else {
                    Ok(None)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let refs: Vec<&NdArray<T>> = arrays
            .iter()
            .zip(&rows)
            .map(|(a, row)| row.as_ref().unwrap_or(a))
            .collect();
        Self::concatenate(&refs, 0)
    }

    /// Horizontal stack (column-wise, axis=1 for 2D, axis=0 for 1D).
    pub fn hstack(arrays: &[&NdArray<T>]) -> Result<NdArray<T>> {
        if arrays.is_empty() {
            return Err(ArrayError::InvalidOperation("empty array list".into()));
        }

        let ndim = arrays[0].ndim();
        if ndim == 1 {
            Self::concatenate(arrays, 0)
        } else {
            Self::concatenate(arrays, 1)
        }
    }

    /// Split array into multiple sub-arrays.
    pub fn split(&self, indices: &[usize], axis: usize) -> Result<Vec<NdArray<T>>> {
        if axis >= self.ndim() {
            return Err(ArrayError::IndexOutOfBounds {
                index: vec![axis],
                shape: self.dims().to_vec(),
            });
        }

        let axis_len = self.dims()[axis];
        let mut split_points = vec![0];
        split_points.extend_from_slice(indices);
        split_points.push(axis_len);

        let mut results = Vec::new();

        for i in 0..split_points.len() - 1 {
            // Clamp like numpy's slicing: an empty piece is kept, never skipped.
            let start = split_points[i].min(axis_len);
            let end = split_points[i + 1].min(axis_len).max(start);

            // Create sub-array
            let mut new_dims = self.dims().to_vec();
            new_dims[axis] = end - start;

            let sub_size = Shape::new(new_dims.clone()).size();
            let mut sub_data = Vec::with_capacity(sub_size);

            let mut out_index = vec![0usize; self.ndim()];
            for _ in 0..sub_size {
                let mut src_index = out_index.clone();
                src_index[axis] += start;
                let offset = self.shape.offset(&src_index)?;
                sub_data.push(self.data[offset]);

                // Increment index
                for j in (0..self.ndim()).rev() {
                    out_index[j] += 1;
                    if out_index[j] < new_dims[j] {
                        break;
                    }
                    out_index[j] = 0;
                }
            }

            results.push(NdArray::new(sub_data, new_dims)?);
        }

        Ok(results)
    }

    /// Repeat elements of an array.
    ///
    /// # Panics
    ///
    /// Panics with "repeat: size * repeats overflows usize" if the result size does not
    /// fit in `usize`.
    pub fn repeat(&self, repeats: usize) -> NdArray<T> {
        let new_size = self
            .size()
            .checked_mul(repeats)
            .expect("repeat: size * repeats overflows usize");
        let mut result = Vec::with_capacity(new_size);
        for &val in &self.data {
            for _ in 0..repeats {
                result.push(val);
            }
        }
        NdArray {
            data: result,
            shape: Shape::new(vec![new_size]),
        }
    }

    /// Tile the array.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidOperation`] when the result size does not fit in `usize`
    /// or the memory for it cannot be reserved.
    pub fn tile(&self, reps: &[usize]) -> Result<NdArray<T>> {
        if reps.is_empty() {
            return Ok(self.clone());
        }

        // Pad reps or dims to match
        let ndim = self.ndim().max(reps.len());
        let mut dims = vec![1; ndim];
        let offset = ndim - self.ndim();
        for (i, &d) in self.dims().iter().enumerate() {
            dims[offset + i] = d;
        }

        let mut tile_reps = vec![1; ndim];
        let rep_offset = ndim - reps.len();
        for (i, &r) in reps.iter().enumerate() {
            tile_reps[rep_offset + i] = r;
        }

        // Calculate output shape
        let overflow = || ArrayError::InvalidOperation("tile: result size overflows usize".into());
        let mut out_dims: Vec<usize> = Vec::with_capacity(ndim);
        let mut out_size: usize = 1;
        for (&d, &r) in dims.iter().zip(tile_reps.iter()) {
            let out_d = d.checked_mul(r).ok_or_else(overflow)?;
            out_size = out_size.checked_mul(out_d).ok_or_else(overflow)?;
            out_dims.push(out_d);
        }
        let mut result = Vec::new();
        result.try_reserve_exact(out_size).map_err(|_| overflow())?;

        let mut out_index = vec![0usize; ndim];
        for _ in 0..out_size {
            // Map output index to source index
            let src_index: Vec<usize> = out_index
                .iter()
                .zip(dims.iter())
                .map(|(&o, &d)| o % d)
                .collect();

            // Handle case where source has fewer dims
            let flat_idx = if self.ndim() < ndim {
                let src_start = ndim - self.ndim();
                let mut idx = 0;
                let mut stride = 1;
                for i in (src_start..ndim).rev() {
                    idx += src_index[i] * stride;
                    stride *= self.dims()[i - src_start];
                }
                idx
            } else {
                self.shape.offset(&src_index).unwrap_or(0)
            };

            result.push(self.data[flat_idx]);

            // Increment index
            for j in (0..ndim).rev() {
                out_index[j] += 1;
                if out_index[j] < out_dims[j] {
                    break;
                }
                out_index[j] = 0;
            }
        }

        NdArray::new(result, out_dims)
    }

    /// Get unique elements, sorted (as `numpy.unique`).
    pub fn unique(&self) -> NdArray<T>
    where
        T: std::hash::Hash + Eq + Ord,
    {
        let mut seen = HashSet::new();
        let mut unique_data: Vec<T> = self
            .data
            .iter()
            .filter(|&&x| seen.insert(x))
            .copied()
            .collect();
        unique_data.sort();

        let len = unique_data.len();
        NdArray {
            data: unique_data,
            shape: Shape::new(vec![len]),
        }
    }

    /// Sort the array (flattened).
    pub fn sort(&self) -> NdArray<T>
    where
        T: Ord,
    {
        let mut sorted = self.data.clone();
        sorted.sort();
        NdArray {
            data: sorted,
            shape: self.shape.clone(),
        }
    }

    /// Get indices that would sort the array (stable, as
    /// `numpy.argsort(kind="stable")`). NaN values sort last.
    pub fn argsort(&self) -> Vec<usize>
    where
        T: PartialOrd,
    {
        let mut indices: Vec<usize> = (0..self.size()).collect();
        // A value that is not equal to itself is NaN. Putting NaN last makes
        // the order total; without it `sort_by` can panic (issue #520).
        indices.sort_by(|&a, &b| {
            let (x, y) = (&self.data[a], &self.data[b]);
            #[allow(clippy::eq_op)]
            match (x != x, y != y) {
                (true, true) => std::cmp::Ordering::Equal,
                (true, false) => std::cmp::Ordering::Greater,
                (false, true) => std::cmp::Ordering::Less,
                (false, false) => x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal),
            }
        });
        indices
    }
}

// Logical reductions
impl NdArray<bool> {
    /// Returns true if all elements are true.
    pub fn all(&self) -> bool {
        self.data.iter().all(|&x| x)
    }

    /// Returns true if any element is true.
    pub fn any(&self) -> bool {
        self.data.iter().any(|&x| x)
    }
}

impl<T: ArrayElement + PartialOrd> NdArray<T> {
    /// Check if two arrays are element-wise equal within tolerance.
    pub fn allclose(&self, other: &NdArray<T>, rtol: f64, atol: f64) -> bool
    where
        T: Into<f64> + Copy,
    {
        if self.dims() != other.dims() {
            return false;
        }

        self.data.iter().zip(other.data.iter()).all(|(&a, &b)| {
            let a_f: f64 = a.into();
            let b_f: f64 = b.into();
            // As NumPy isclose: an infinity is close only to the same infinity.
            if a_f.is_infinite() || b_f.is_infinite() {
                return a_f == b_f;
            }
            (a_f - b_f).abs() <= atol + rtol * b_f.abs()
        })
    }
}

/// Sum the axis lengths of the inputs of `concatenate`. This is not generic, so
/// that one copy of the error path serves every element type.
fn checked_axis_sum(lens: &[usize]) -> Result<usize> {
    lens.iter()
        .try_fold(0usize, |n, &len| n.checked_add(len))
        .ok_or_else(|| ArrayError::InvalidOperation("concatenate: axis length overflows".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each cell of the result comes from the array that owns its index (#1651).
    #[test]
    fn concatenate_joins_arrays_of_different_lengths_on_each_axis() {
        for axis in 0..3 {
            let mut start = 0;
            let parts: Vec<NdArray<i64>> = [2, 0, 1, 3]
                .iter()
                .map(|&len| {
                    let mut dims = vec![2, 3, 2];
                    dims[axis] = len;
                    let size = dims.iter().product::<usize>() as i64;
                    let data = (start..start + size).collect();
                    start += size;
                    NdArray::new(data, dims).unwrap()
                })
                .collect();
            let refs: Vec<&NdArray<i64>> = parts.iter().collect();
            let joined = NdArray::concatenate(&refs, axis).unwrap();
            assert_eq!(joined.dims()[axis], 6);
            assert_eq!(joined.size() as i64, start);
            let mut first = 0;
            for part in &parts {
                let d = part.dims().to_vec();
                for k in 0..part.size() {
                    let mut index = vec![k / (d[1] * d[2]), k / d[2] % d[1], k % d[2]];
                    let want = part.get(&index).unwrap();
                    index[axis] += first;
                    assert_eq!(joined.get(&index).unwrap(), want);
                }
                first += d[axis];
            }
        }
        let empty = NdArray::<i64>::new(vec![], vec![usize::MAX, 0]).unwrap();
        let joined = NdArray::concatenate(&[&empty, &empty], 1).unwrap();
        assert_eq!(joined.dims(), &[usize::MAX, 0]);
    }
}
