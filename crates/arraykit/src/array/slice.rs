//! Slicing and indexing for N-dimensional arrays.

use super::error::{ArrayError, Result};

/// Slice specification for a single axis.
///
/// # Examples
///
/// ```
/// use arraykit::array::AxisSlice;
///
/// let n = AxisSlice::range(1, 4).normalize(10).unwrap();
/// assert_eq!((n.start, n.stop, n.step, n.output_len), (1, 4, 1, 3));
/// assert!(AxisSlice::Index(10).normalize(10).is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AxisSlice {
    /// Single index (reduces dimension).
    Index(usize),
    /// Range with start, stop, step (None means use default).
    Slice {
        /// First index. A negative value counts from the end.
        start: Option<isize>,
        /// Index after the last one. A negative value counts from the end.
        stop: Option<isize>,
        /// Distance between selected indices. Must not be zero.
        step: Option<isize>,
    },
    /// Select all elements along this axis.
    Full,
}

/// Normalized slice info for iteration.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct NormalizedSlice {
    /// First index to read. It is not negative.
    pub start: usize,
    /// Index at which to stop. It is `isize` so that it can be `-1` for a negative step.
    pub stop: isize,
    /// Distance between read indices. It is not zero.
    pub step: isize,
    /// Number of elements that the slice selects.
    pub output_len: usize,
    /// True if the slice came from `AxisSlice::Index`, which removes the dimension.
    pub is_index: bool,
}

impl AxisSlice {
    /// Create a slice from start to stop with step 1.
    pub fn range(start: isize, stop: isize) -> Self {
        AxisSlice::Slice {
            start: Some(start),
            stop: Some(stop),
            step: None,
        }
    }

    /// Create a slice with explicit step.
    pub fn range_step(start: isize, stop: isize, step: isize) -> Self {
        AxisSlice::Slice {
            start: Some(start),
            stop: Some(stop),
            step: Some(step),
        }
    }

    /// Normalize this slice for an axis of given length.
    ///
    /// Returns an error when `len` is larger than `isize::MAX`, because the
    /// slice bounds are `isize`.
    pub fn normalize(&self, len: usize) -> Result<NormalizedSlice> {
        let ilen = axis_len(len)?;
        match self {
            AxisSlice::Index(i) => {
                if *i >= len {
                    return Err(ArrayError::InvalidSlice {
                        start: *i as isize,
                        stop: *i as isize,
                        step: 1,
                        len,
                    });
                }
                Ok(NormalizedSlice {
                    start: *i,
                    stop: (*i + 1) as isize,
                    step: 1,
                    output_len: 1,
                    is_index: true,
                })
            }
            AxisSlice::Full => Ok(NormalizedSlice {
                start: 0,
                stop: ilen,
                step: 1,
                output_len: len,
                is_index: false,
            }),
            AxisSlice::Slice { start, stop, step } => {
                let step = step.unwrap_or(1);
                if step == 0 {
                    return Err(ArrayError::InvalidSlice {
                        start: start.unwrap_or(0),
                        stop: stop.unwrap_or(ilen),
                        step: 0,
                        len,
                    });
                }

                // Same rules as CPython `PySlice_AdjustIndices` (NumPy).
                // A positive step clamps to [0, len].
                // A negative step clamps to [-1, len - 1].
                let (lower, upper) = if step > 0 { (0, ilen) } else { (-1, ilen - 1) };
                let adjust = |raw: isize| -> isize {
                    let shifted = if raw < 0 { raw + ilen } else { raw };
                    shifted.clamp(lower, upper)
                };
                let mut norm_start = match start {
                    Some(v) => adjust(*v),
                    None if step > 0 => 0,
                    None => ilen - 1,
                };
                let mut norm_stop = match stop {
                    Some(v) => adjust(*v),
                    None if step > 0 => ilen,
                    None => -1,
                };

                // Calculate output length
                let output_len = if step > 0 {
                    if norm_stop <= norm_start {
                        0
                    } else {
                        // (stop - start - 1) / step + 1 cannot overflow, unlike
                        // the ceiling division with step - 1 added first.
                        ((norm_stop - norm_start - 1) / step) as usize + 1
                    }
                } else if norm_start <= norm_stop {
                    0
                } else {
                    ((norm_start - norm_stop - 1) as usize) / step.unsigned_abs() + 1
                };
                if output_len == 0 {
                    // An empty result must not hold a start of -1.
                    norm_start = 0;
                    norm_stop = 0;
                }
                let norm_start = norm_start as usize;

                Ok(NormalizedSlice {
                    start: norm_start,
                    stop: norm_stop,
                    step,
                    output_len,
                    is_index: false,
                })
            }
        }
    }
}

/// Collection of slice specifications for all axes.
#[derive(Debug, Clone)]
pub struct SliceInfo {
    slices: Vec<AxisSlice>,
}

impl SliceInfo {
    /// Create slice info from one [`AxisSlice`] for each leading axis.
    ///
    /// # Examples
    ///
    /// ```
    /// use arraykit::array::{AxisSlice, SliceInfo};
    /// use arraykit::NdArray;
    ///
    /// let a = NdArray::new(vec![1, 2, 3, 4, 5, 6], vec![2, 3]).unwrap();
    /// let info = SliceInfo::new(vec![AxisSlice::Index(1), AxisSlice::Full]);
    /// assert_eq!(a.slice(&info).unwrap().data(), &[4, 5, 6]);
    /// ```
    pub fn new(slices: Vec<AxisSlice>) -> Self {
        Self { slices }
    }

    /// Returns the slice specifications, one for each axis.
    pub fn slices(&self) -> &[AxisSlice] {
        &self.slices
    }

    /// Calculate output shape after applying this slice info.
    pub fn output_shape(&self, input_shape: &[usize]) -> Result<Vec<usize>> {
        if self.slices.len() > input_shape.len() {
            return Err(ArrayError::InvalidAxis {
                axis: self.slices.len(),
                ndim: input_shape.len(),
            });
        }

        let mut result = Vec::new();

        for (i, slice) in self.slices.iter().enumerate() {
            let normalized = slice.normalize(input_shape[i])?;
            // Index reduces dimension, skip it
            if !normalized.is_index {
                result.push(normalized.output_len);
            }
        }

        // Append remaining dimensions
        for &dim in &input_shape[self.slices.len()..] {
            result.push(dim);
        }

        Ok(result)
    }

    /// Normalize all slices for iteration.
    pub fn normalize_all(&self, input_shape: &[usize]) -> Result<Vec<NormalizedSlice>> {
        if self.slices.len() > input_shape.len() {
            return Err(ArrayError::InvalidAxis {
                axis: self.slices.len(),
                ndim: input_shape.len(),
            });
        }
        let mut result = Vec::with_capacity(input_shape.len());

        for (i, slice) in self.slices.iter().enumerate() {
            result.push(slice.normalize(input_shape[i])?);
        }

        // Remaining axes get Full slice
        for &dim in &input_shape[self.slices.len()..] {
            result.push(NormalizedSlice {
                start: 0,
                stop: axis_len(dim)?,
                step: 1,
                output_len: dim,
                is_index: false,
            });
        }

        Ok(result)
    }
}

/// Convert an axis length to `isize`. The cast `len as isize` wraps to a
/// negative value for a length above `isize::MAX`.
fn axis_len(len: usize) -> Result<isize> {
    isize::try_from(len).map_err(|_| {
        ArrayError::InvalidOperation(format!(
            "slice: axis length {len} is larger than isize::MAX"
        ))
    })
}
