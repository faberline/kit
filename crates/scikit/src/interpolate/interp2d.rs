//! 2D bilinear interpolation on a regular grid.

/// Bilinear interpolation on a 2D grid.
///
/// # Arguments
///
/// * `x_grid` - Sorted x coordinates of the grid
/// * `y_grid` - Sorted y coordinates of the grid
/// * `values` - Z values at grid points in row-major order (len = x_grid.len() * y_grid.len()).
///   `values[i * y_grid.len() + j]` corresponds to `(x_grid[i], y_grid[j])`.
/// * `xi` - Query x coordinate
/// * `yi` - Query y coordinate
///
/// # Errors
///
/// Returns an error if a grid has fewer than 2 points, if `values` has the wrong length, or if
/// a grid holds a NaN or infinite value or is not sorted in ascending order.
///
/// A query point outside the grid is not an error. The function clamps the point to the grid
/// edge and returns the value at the edge.
///
/// The result uses all four corners of the cell, so a NaN or an infinite value in one corner gives
/// NaN also at a grid point of that cell. `interp1d` gives the value of the data point there.
///
/// # Example
///
/// ```
/// use scikit::interpolate::interp2d;
///
/// let x = vec![0.0, 1.0];
/// let y = vec![0.0, 1.0];
/// let values = vec![0.0, 1.0, 2.0, 3.0]; // z(0,0)=0, z(0,1)=1, z(1,0)=2, z(1,1)=3
/// let z = interp2d(&x, &y, &values, 0.5, 0.5).unwrap();
/// assert!((z - 1.5).abs() < 1e-10);
/// ```
pub fn interp2d(
    x_grid: &[f64],
    y_grid: &[f64],
    values: &[f64],
    xi: f64,
    yi: f64,
) -> Result<f64, Interp2dError> {
    let nx = x_grid.len();
    let ny = y_grid.len();

    if nx < 2 || ny < 2 {
        return Err(Interp2dError::InsufficientGrid { nx, ny });
    }
    if values.len() != nx * ny {
        return Err(Interp2dError::DimensionMismatch {
            expected: nx * ny,
            got: values.len(),
        });
    }

    if !is_ascending(x_grid) {
        return Err(Interp2dError::InvalidGrid { axis: 'x' });
    }
    if !is_ascending(y_grid) {
        return Err(Interp2dError::InvalidGrid { axis: 'y' });
    }

    // Clamp to grid boundaries
    let xi_clamped = xi.clamp(x_grid[0], x_grid[nx - 1]);
    let yi_clamped = yi.clamp(y_grid[0], y_grid[ny - 1]);

    let ix = find_interval(x_grid, xi_clamped);
    let iy = find_interval(y_grid, yi_clamped);

    let x0 = x_grid[ix];
    let x1 = x_grid[ix + 1];
    let y0 = y_grid[iy];
    let y1 = y_grid[iy + 1];

    // Normalized distances
    let tx = if x1 == x0 {
        0.0
    } else {
        (xi_clamped - x0) / (x1 - x0)
    };
    let ty = if y1 == y0 {
        0.0
    } else {
        (yi_clamped - y0) / (y1 - y0)
    };

    // Four corner values
    let q00 = values[ix * ny + iy];
    let q01 = values[ix * ny + (iy + 1)];
    let q10 = values[(ix + 1) * ny + iy];
    let q11 = values[(ix + 1) * ny + (iy + 1)];

    // Bilinear interpolation
    let result = q00 * (1.0 - tx) * (1.0 - ty)
        + q10 * tx * (1.0 - ty)
        + q01 * (1.0 - tx) * ty
        + q11 * tx * ty;

    Ok(result)
}

/// Errors from 2D interpolation.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Interp2dError {
    /// Grid too small (need at least 2 points in each dimension).
    InsufficientGrid {
        /// Number of grid points along x.
        nx: usize,
        /// Number of grid points along y.
        ny: usize,
    },
    /// Values length doesn't match grid dimensions.
    DimensionMismatch {
        /// Number of values the grid needs.
        expected: usize,
        /// Number of values given.
        got: usize,
    },
    /// A grid holds a NaN or infinite value, or is not sorted in ascending order.
    InvalidGrid {
        /// The axis of the grid: `'x'` or `'y'`.
        axis: char,
    },
}

impl std::fmt::Display for Interp2dError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Interp2dError::InsufficientGrid { nx, ny } => {
                write!(f, "grid too small: nx={nx}, ny={ny} (need >= 2 each)")
            }
            Interp2dError::DimensionMismatch { expected, got } => {
                write!(f, "values length mismatch: expected {expected}, got {got}")
            }
            Interp2dError::InvalidGrid { axis } => {
                write!(
                    f,
                    "{axis} grid must be finite and sorted in ascending order"
                )
            }
        }
    }
}

impl std::error::Error for Interp2dError {}

/// True when every value is finite and no value is smaller than the one before it.
fn is_ascending(grid: &[f64]) -> bool {
    grid.iter().all(|v| v.is_finite()) && grid.windows(2).all(|w| w[0] <= w[1])
}

/// Binary-search for the interval containing `val` in a sorted array.
/// Returns `i` such that `grid[i] <= val <= grid[i+1]`.
fn find_interval(grid: &[f64], val: f64) -> usize {
    let n = grid.len();
    if val <= grid[0] {
        return 0;
    }
    if val >= grid[n - 1] {
        return n - 2;
    }
    let mut lo = 0;
    let mut hi = n - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if grid[mid] <= val {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_interp2d_center() {
        // 2x2 grid: z = x + y
        let x_grid = vec![0.0, 1.0];
        let y_grid = vec![0.0, 1.0];
        let values = vec![0.0, 1.0, 1.0, 2.0];
        let z = interp2d(&x_grid, &y_grid, &values, 0.5, 0.5).unwrap();
        assert!((z - 1.0).abs() < 1e-10, "expected 1.0, got {z}");
    }

    #[test]
    fn test_interp2d_corners_exact() {
        let x_grid = vec![0.0, 1.0, 2.0];
        let y_grid = vec![0.0, 1.0, 2.0];
        // z = x * y
        let values = vec![
            0.0, 0.0, 0.0, // x=0
            0.0, 1.0, 2.0, // x=1
            0.0, 2.0, 4.0, // x=2
        ];
        // Query at grid points should return exact values
        assert!((interp2d(&x_grid, &y_grid, &values, 0.0, 0.0).unwrap() - 0.0).abs() < 1e-10);
        assert!((interp2d(&x_grid, &y_grid, &values, 1.0, 1.0).unwrap() - 1.0).abs() < 1e-10);
        assert!((interp2d(&x_grid, &y_grid, &values, 2.0, 2.0).unwrap() - 4.0).abs() < 1e-10);
        assert!((interp2d(&x_grid, &y_grid, &values, 1.0, 2.0).unwrap() - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_interp2d_midpoints() {
        let x_grid = vec![0.0, 1.0, 2.0];
        let y_grid = vec![0.0, 1.0, 2.0];
        // z = 2*x + 3*y (bilinear in x and y — should be exact)
        let mut values = vec![0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                values[i * 3 + j] = 2.0 * x_grid[i] + 3.0 * y_grid[j];
            }
        }
        let z = interp2d(&x_grid, &y_grid, &values, 0.5, 0.5).unwrap();
        let expected = 2.0 * 0.5 + 3.0 * 0.5;
        assert!((z - expected).abs() < 1e-10, "expected {expected}, got {z}");

        let z2 = interp2d(&x_grid, &y_grid, &values, 1.5, 1.5).unwrap();
        let expected2 = 2.0 * 1.5 + 3.0 * 1.5;
        assert!(
            (z2 - expected2).abs() < 1e-10,
            "expected {expected2}, got {z2}"
        );
    }

    #[test]
    fn test_interp2d_boundary_clamp() {
        let x_grid = vec![0.0, 1.0];
        let y_grid = vec![0.0, 1.0];
        let values = vec![1.0, 2.0, 3.0, 4.0];
        // Query outside boundary should be clamped
        let z = interp2d(&x_grid, &y_grid, &values, -1.0, 0.5).unwrap();
        // Clamped to x=0: lerp between z(0,0)=1 and z(0,1)=2 at ty=0.5 -> 1.5
        assert!((z - 1.5).abs() < 1e-10, "expected 1.5, got {z}");
    }

    #[test]
    fn test_interp2d_dimension_mismatch() {
        let x_grid = vec![0.0, 1.0];
        let y_grid = vec![0.0, 1.0];
        let values = vec![1.0, 2.0, 3.0]; // wrong length
        assert!(interp2d(&x_grid, &y_grid, &values, 0.5, 0.5).is_err());
    }

    #[test]
    fn test_interp2d_insufficient_grid() {
        let x_grid = vec![0.0];
        let y_grid = vec![0.0, 1.0];
        let values = vec![1.0, 2.0];
        assert!(interp2d(&x_grid, &y_grid, &values, 0.0, 0.5).is_err());
    }

    #[test]
    fn interp2d_uses_first_row_when_x_cells_are_degenerate() {
        // x_grid has zero width, so tx = 0 and the x = 1 row is used:
        // row 0 is [0, 10] at y = [0, 1]; at y = 0.25 the value is 2.5.
        let values = [0.0, 10.0, 20.0, 30.0];
        let z = interp2d(&[1.0, 1.0], &[0.0, 1.0], &values, 1.0, 0.25).unwrap();
        assert!((z - 2.5).abs() < 1e-12, "got {z}");
    }

    #[test]
    fn interp2d_uses_first_column_when_y_cells_are_degenerate() {
        // y_grid has zero width, so ty = 0 and column 0 is used:
        // column 0 is [1, 3] at x = [0, 1]; at x = 0.5 the value is 2.
        let values = [1.0, 2.0, 3.0, 4.0];
        let z = interp2d(&[0.0, 1.0], &[2.0, 2.0], &values, 0.5, 2.0).unwrap();
        assert!((z - 2.0).abs() < 1e-12, "got {z}");
    }

    #[test]
    fn interp2d_error_messages_name_the_sizes() {
        let err = interp2d(&[0.0], &[0.0, 1.0], &[1.0, 2.0], 0.0, 0.5).unwrap_err();
        assert_eq!(
            err.to_string(),
            "grid too small: nx=1, ny=2 (need >= 2 each)"
        );
        let err = interp2d(&[0.0, 1.0], &[0.0, 1.0], &[1.0, 2.0, 3.0], 0.5, 0.5).unwrap_err();
        assert_eq!(err.to_string(), "values length mismatch: expected 4, got 3");
    }

    #[test]
    fn interp2d_rejects_a_descending_or_non_finite_grid() {
        let v = [0.0, 0.0, 1.0, 1.0];
        let err = interp2d(&[1.0, 0.0], &[0.0, 1.0], &v, 0.5, 0.5).unwrap_err();
        assert_eq!(
            err.to_string(),
            "x grid must be finite and sorted in ascending order"
        );
        let err = interp2d(&[0.0, 1.0], &[1.0, 0.0], &v, 0.5, 0.5).unwrap_err();
        assert_eq!(
            err.to_string(),
            "y grid must be finite and sorted in ascending order"
        );
        assert!(interp2d(&[f64::NAN, 1.0], &[0.0, 1.0], &v, 0.5, 0.5).is_err());
        assert!(interp2d(&[0.0, f64::NAN], &[0.0, 1.0], &v, 0.5, 0.5).is_err());
        assert!(interp2d(&[0.0, f64::INFINITY], &[0.0, 1.0], &v, 0.5, 0.5).is_err());
    }

    #[test]
    fn interp2d_clamps_a_point_outside_the_grid_to_the_edge() {
        let values = [1.0, 2.0, 3.0, 4.0];
        let z = interp2d(&[0.0, 1.0], &[0.0, 1.0], &values, 5.0, 5.0).unwrap();
        assert_eq!(z, 4.0);
    }

    #[test]
    fn interp2d_interpolates_on_a_grid_with_tiny_spacing() {
        let values = [0.0, 0.0, 10.0, 10.0];
        let z = interp2d(&[0.0, 1e-15], &[0.0, 1.0], &values, 0.5e-15, 0.0).unwrap();
        assert!((z - 5.0).abs() < 1e-9, "got {z}");
        let values = [0.0, 10.0, 0.0, 10.0];
        let z = interp2d(&[0.0, 1.0], &[0.0, 1e-15], &values, 0.0, 0.5e-15).unwrap();
        assert!((z - 5.0).abs() < 1e-9, "got {z}");
    }
}
