//! Convex hull algorithms (Andrew's monotone chain).

/// Compute the 2D convex hull with Andrew's monotone chain.
///
/// Returns indices of points on the hull in counter-clockwise order, from the lowest point (the
/// left one of two lowest points). Points on an edge are not in the hull. Points are given as
/// `(x, y)` pairs.
///
/// Each turn is the exact sign of a cross product, so nearly collinear points give the hull of
/// exact arithmetic. Before, an order by angle and a rounded sign could disagree, and the hull
/// lost a vertex or kept a point inside (#1713).
///
/// The coordinates must be finite. With a NaN coordinate the indices have no meaning, and
/// [`convex_hull_area`] gives NaN. SciPy raises an error there.
pub fn convex_hull(points: &[(f64, f64)]) -> Vec<usize> {
    let n = points.len();
    if n < 3 {
        return (0..n).collect();
    }

    // Sort by x, then by y.
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&a, &b| {
        let (pa, pb) = (points[a], points[b]);
        crate::cmp_nan_last(pa.0, pb.0).then_with(|| crate::cmp_nan_last(pa.1, pb.1))
    });

    // The lower chain from left to right and the upper chain from right to left. The last point
    // of each chain is the first point of the other.
    let mut hull = chain(points, indices.iter().copied());
    let mut upper = chain(points, indices.iter().rev().copied());
    hull.pop();
    upper.pop();
    hull.extend(upper);

    // Start at the lowest point, and at the left one of two.
    let lowest = |&a: &usize, &b: &usize| {
        let (pa, pb) = (points[a], points[b]);
        crate::cmp_nan_last(pa.1, pb.1).then_with(|| crate::cmp_nan_last(pa.0, pb.0))
    };
    let first = (0..hull.len()).min_by(|&i, &j| lowest(&hull[i], &hull[j]));
    hull.rotate_left(first.unwrap_or(0));
    hull
}

/// The points of `order` that make a left turn at each step: a point that does not is dropped.
fn chain(points: &[(f64, f64)], order: impl Iterator<Item = usize>) -> Vec<usize> {
    let mut chain: Vec<usize> = Vec::new();
    for idx in order {
        while let [.., a, b] = chain[..] {
            if turn(points[a], points[b], points[idx]) <= 0.0 {
                chain.pop();
            } else {
                break;
            }
        }
        chain.push(idx);
    }
    chain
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
///
/// The sum is exact up to its last rounding, so a thin polygon of nearly collinear points has
/// the area of exact arithmetic (#1713). The rounded sum of the triangles is kept where a
/// product of the coordinates overflows, and for a NaN.
fn shoelace_area(polygon: &[(f64, f64)]) -> f64 {
    let triangles = polygon[1..].windows(2);
    let mut parts = Vec::new();
    for p in triangles.clone() {
        add_cross(&mut parts, polygon[0], p[0], p[1]);
    }
    let area: f64 = if parts.iter().all(|e| e.is_finite()) {
        // The parts are in the order of their size, so the small ones are not lost.
        parts.iter().sum()
    } else {
        triangles.map(|p| cross(polygon[0], p[0], p[1])).sum()
    };
    area.abs() / 2.0
}

/// Cross product of vectors OA and OB where O=(ox,oy), A=(ax,ay), B=(bx,by).
fn cross(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

/// The cross product of OA and OB with the exact sign: positive for a left turn, 0 for
/// collinear points, negative for a right turn.
///
/// The rounded [`cross`] has the right sign when it is larger than its error bound (Shewchuk,
/// "Adaptive Precision Floating-Point Arithmetic", 1997). Else the sign comes from the exact sum
/// of the products of the coordinates. A rounded sign made the hull lose a vertex of nearly
/// collinear points, or keep a point inside (#1713).
fn turn(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let left = (a.0 - o.0) * (b.1 - o.1);
    let right = (a.1 - o.1) * (b.0 - o.0);
    let det = left - right;
    let bound = (3.0 + 16.0 * f64::EPSILON) * f64::EPSILON * (left.abs() + right.abs());
    if det.abs() > bound || !det.is_finite() {
        return det;
    }
    let mut parts = Vec::new();
    add_cross(&mut parts, o, a, b);
    // The largest part that is not 0 has the sign of the sum. A product that overflows makes
    // a part infinite or NaN, so then the rounded value is kept.
    match parts.iter().rev().find(|e| **e != 0.0) {
        Some(_) if parts.iter().any(|e| !e.is_finite()) => det,
        Some(&e) => e,
        None => 0.0,
    }
}

/// Adds the cross product of OA and OB to the expansion `parts` without a rounding error.
///
/// The cross product is `ax*by - ax*oy - ox*by - ay*bx + ay*ox + oy*bx`: the terms `ox*oy`
/// cancel. Each product is the sum of its rounded value and its rounding error. Products below
/// about 1e-292 can lose their last bits.
fn add_cross(parts: &mut Vec<f64>, o: (f64, f64), a: (f64, f64), b: (f64, f64)) {
    let products = [
        (a.0, b.1),
        (-a.0, o.1),
        (-o.0, b.1),
        (-a.1, b.0),
        (a.1, o.0),
        (o.1, b.0),
    ];
    for (x, y) in products {
        let product = x * y;
        add_part(parts, x.mul_add(y, -product));
        add_part(parts, product);
    }
}

/// Adds `x` to an expansion without a rounding error. An expansion is a list of floats that do
/// not overlap, in the order of their size, and its value is their exact sum (Shewchuk's
/// Grow-Expansion). A part that is 0 is dropped, so the list stays short.
fn add_part(parts: &mut Vec<f64>, x: f64) {
    let mut sum = x;
    let mut kept = 0;
    for i in 0..parts.len() {
        let e = parts[i];
        let next = sum + e;
        let rounded = next - sum;
        let lost = (sum - (next - rounded)) + (e - rounded);
        sum = next;
        if lost != 0.0 {
            parts[kept] = lost;
            kept += 1;
        }
    }
    parts.truncate(kept);
    parts.push(sum);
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

    /// Points and the indices of their hull.
    type Case = (&'static [(f64, f64)], &'static [usize]);

    /// A rounded cross product has the wrong sign for some nearly collinear points: the hull
    /// lost a vertex or kept a point inside (#1713). The expected hulls come from rational
    /// arithmetic on the same floats.
    #[test]
    fn nearly_collinear_points_give_the_hull_of_exact_arithmetic() {
        let cases: [Case; 6] = [
            (
                &[
                    (0.1, 0.3),
                    (0.0, 0.0),
                    (0.0, 0.3),
                    (0.2, 0.8999999999999999),
                    (0.1, 0.6),
                ],
                &[1, 0, 3, 4, 2],
            ),
            (
                &[
                    (-2.693124544428483, 0.5659827285919503),
                    (-2.295448680678519, 1.0772802676990472),
                    (-2.738079371321203, 0.5081836654441676),
                    (-2.6075869823760502, 0.675959594087935),
                    (-2.3281098955674313, 1.0352872771275883),
                ],
                &[2, 0, 3, 1, 4],
            ),
            (
                &[
                    (0.6768260216076655, 1.0416334563527128),
                    (0.5675523957968872, 0.9011387945959979),
                    (0.609791379193964, 0.955446058963668),
                    (0.292136529373885, 0.5470326806235665),
                ],
                &[3, 2, 0, 1],
            ),
            (
                &[
                    (-2.819614127804241, 0.40335326425168994),
                    (-2.6184556131287153, 0.6619856402630802),
                    (-2.685401634635452, 0.5759121840401331),
                    (-2.22168573127064, 1.172118345509177),
                    (-2.3599419328101927, 0.9943603721011804),
                ],
                &[0, 4, 3, 1],
            ),
            (
                &[
                    (-2.729961303846128, 0.5186211807692636),
                    (-2.734384241123203, 0.51293454712731),
                    (-2.79902425266525, 0.4298259608589646),
                    (-2.77063171256332, 0.4663306552757309),
                    (-2.3213971195856153, 1.0439179891042092),
                    (-2.6289177728884834, 0.6485342920005215),
                ],
                &[2, 3, 0, 4],
            ),
            (
                &[
                    (-2.2098597383718794, 1.187323193521869),
                    (-2.8096930304013643, 0.41610896091253147),
                    (-2.705989993983339, 0.5494414363071354),
                    (-2.621715560393339, 0.6577942794942786),
                    (-2.6803877774262816, 0.5823585718804949),
                    (-2.6615750799110858, 0.6065463258286037),
                    (-2.242223259046439, 1.1457129526545784),
                ],
                &[1, 5, 0, 6, 3],
            ),
        ];
        for (points, want) in cases {
            assert_eq!(convex_hull(points), want);
        }
    }

    /// Where a product of the coordinates overflows, the sign is the one of the rounded cross
    /// product.
    #[test]
    fn collinear_points_with_huge_coordinates_are_collinear() {
        let (x, d) = (1e160, 1e150);
        let points = [(x, x), (x + d, x + d), (x + 2.0 * d, x + 2.0 * d)];
        assert_eq!(convex_hull(&points), vec![0, 2]);
        assert_eq!(convex_hull_area(&points), 0.0);
        // The area is the rounded one there.
        let points = [(x, x), (x + d, x), (x, x + d)];
        let (area, side) = (convex_hull_area(&points), (x + d) - x);
        assert!((area / (0.5 * side * side) - 1.0).abs() < 1e-12, "{area}");
    }

    /// The rounded area of a thin triangle was 0, the exact one is 1.38e-17 (#1713). The
    /// expected value comes from rational arithmetic on the same floats.
    #[test]
    fn a_thin_hull_has_the_area_of_exact_arithmetic() {
        let points = [
            (0.6318571992088957, 0.9838163989828661),
            (0.13304916022079705, 0.3424917774267391),
            (0.6565443736351114, 1.015557051816572),
        ];
        let area = convex_hull_area(&points);
        let want = 1.382_462_288_476_678_5e-17;
        assert!((area / want - 1.0).abs() < 1e-15, "{area}");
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
