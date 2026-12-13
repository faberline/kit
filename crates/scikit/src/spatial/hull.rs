//! Convex hull algorithms (Graham scan).

/// Compute the 2D convex hull using Graham scan.
///
/// Returns indices of points on the hull in counter-clockwise order.
/// Points are given as `(x, y)` pairs.
///
/// The coordinates must be finite. With a NaN coordinate the indices have no meaning, and
/// [`convex_hull_area`] gives NaN. SciPy raises an error there.
pub fn convex_hull(points: &[(f64, f64)]) -> Vec<usize> {
    let n = points.len();
    if n < 3 {
        return (0..n).collect();
    }

    // Find the bottom-most point (and leftmost if tied)
    let mut pivot = 0;
    for i in 1..n {
        if points[i].1 < points[pivot].1
            || (points[i].1 == points[pivot].1 && points[i].0 < points[pivot].0)
        {
            pivot = i;
        }
    }

    // Sort by polar angle with respect to pivot
    let mut indices: Vec<usize> = (0..n).collect();
    indices.swap(0, pivot);
    let p0 = points[pivot];

    indices[1..].sort_by(|&a, &b| {
        let angle_a = (points[a].1 - p0.1).atan2(points[a].0 - p0.0);
        let angle_b = (points[b].1 - p0.1).atan2(points[b].0 - p0.0);
        crate::cmp_nan_last(angle_a, angle_b).then_with(|| {
            let da = sq_dist_2d(p0, points[a]);
            let db = sq_dist_2d(p0, points[b]);
            crate::cmp_nan_last(da, db)
        })
    });

    // Graham scan
    let mut hull: Vec<usize> = Vec::with_capacity(n);
    for &idx in &indices {
        while hull.len() >= 2 {
            let a = hull[hull.len() - 2];
            let b = hull[hull.len() - 1];
            if cross(points[a], points[b], points[idx]) <= 0.0 {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(idx);
    }

    hull
}

/// Compute the area enclosed by the convex hull of 2D points.
///
/// Uses the shoelace formula on the hull vertices.
pub fn convex_hull_area(points: &[(f64, f64)]) -> f64 {
    let hull_indices = convex_hull(points);
    if hull_indices.len() < 3 {
        return 0.0;
    }

    let hull_pts: Vec<(f64, f64)> = hull_indices.iter().map(|&i| points[i]).collect();
    shoelace_area(&hull_pts)
}

/// The area of a polygon with three or more points: the sum of the triangles at its first point.
/// The products of the coordinates themselves lose the area when the polygon is far from 0.
fn shoelace_area(polygon: &[(f64, f64)]) -> f64 {
    let triangles = polygon[1..].windows(2);
    let area: f64 = triangles.map(|p| cross(polygon[0], p[0], p[1])).sum();
    area.abs() / 2.0
}

/// Cross product of vectors OA and OB where O=(ox,oy), A=(ax,ay), B=(bx,by).
fn cross(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

fn sq_dist_2d(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0) * (a.0 - b.0) + (a.1 - b.1) * (a.1 - b.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_area_is_nan_when_a_coordinate_is_nan() {
        for at in 0..5 {
            let mut points = vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
            points.insert(at, (f64::NAN, 0.5));
            assert!(convex_hull_area(&points).is_nan(), "{at}");
        }
    }

    #[test]
    fn test_convex_hull_square() {
        let points = vec![
            (0.0, 0.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (0.0, 1.0),
            (0.5, 0.5), // interior point
        ];
        let hull = convex_hull(&points);
        assert_eq!(hull.len(), 4);
        // Interior point (0.5, 0.5) should not be on hull
        assert!(!hull.contains(&4));
    }

    #[test]
    fn test_convex_hull_triangle() {
        let points = vec![(0.0, 0.0), (4.0, 0.0), (2.0, 3.0)];
        let hull = convex_hull(&points);
        assert_eq!(hull.len(), 3);
    }

    /// The area was 0 for coordinates such as Unix times.
    #[test]
    fn the_area_does_not_depend_on_the_place() {
        let base = 1.7e9;
        let points = [
            (0.0, 0.0),
            (0.5, 0.0),
            (0.75, 0.5),
            (0.0, 0.25),
            (0.25, 0.125),
        ];
        let want = convex_hull_area(&points);
        assert_eq!(want, 0.21875);
        let moved = points.map(|(x, y)| (x + base, y - base));
        assert_eq!(convex_hull_area(&moved), want);
    }

    /// The order of the angles did not agree with the cross product for nearly collinear points,
    /// and the area was 0.04 (#1713). Rational arithmetic on the same floats gives the hull
    /// `[1, 0, 3]`: the point 2 is a little right of the edge from 1 to 0.
    #[test]
    fn nearly_collinear_points_give_the_hull_of_the_cross_product() {
        let points = [(0.5, 0.4), (0.2, 0.1), (0.3, 0.2), (0.2, 0.9)];
        assert_eq!(convex_hull(&points), vec![1, 0, 3]);
        assert!((convex_hull_area(&points) - 0.12).abs() < 1e-15);
        // The same points in each order give the same hull, from the lowest point.
        for shift in 0..4 {
            let turned: Vec<(f64, f64)> = (0..4).map(|i| points[(i + shift) % 4]).collect();
            let hull: Vec<(f64, f64)> = convex_hull(&turned).iter().map(|&i| turned[i]).collect();
            assert_eq!(hull, vec![points[1], points[0], points[3]], "{shift}");
        }
    }

    /// The hull starts at the lowest point (the left one of two), and goes counter-clockwise.
    #[test]
    fn the_hull_starts_at_the_lowest_point_and_turns_left() {
        let points = [(1.0, 1.0), (2.0, 0.0), (0.0, 1.0), (0.0, 0.0), (2.0, 2.0)];
        assert_eq!(convex_hull(&points), vec![3, 1, 4, 2]);
        // Equal points and points on an edge are not vertices.
        let points = [(0.0, 0.0), (1.0, 0.0), (0.0, 0.0), (2.0, 0.0), (1.0, 1.0)];
        assert_eq!(convex_hull(&points), vec![0, 3, 4]);
        assert_eq!(convex_hull(&[(1.0, 1.0); 3]), vec![0, 2]);
    }

    #[test]
    fn test_convex_hull_area_square() {
        let points = vec![(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)];
        let area = convex_hull_area(&points);
        assert!((area - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_convex_hull_area_with_interior() {
        let points = vec![
            (0.0, 0.0),
            (4.0, 0.0),
            (4.0, 4.0),
            (0.0, 4.0),
            (1.0, 1.0), // interior
            (2.0, 2.0), // interior
        ];
        let area = convex_hull_area(&points);
        assert!((area - 16.0).abs() < 1e-10);
    }

    #[test]
    fn test_convex_hull_collinear() {
        let points = vec![(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)];
        let hull = convex_hull(&points);
        assert!(hull.len() <= 3);
    }

    #[test]
    fn test_convex_hull_two_points() {
        let points = vec![(0.0, 0.0), (1.0, 1.0)];
        let hull = convex_hull(&points);
        assert_eq!(hull.len(), 2);
    }
}
