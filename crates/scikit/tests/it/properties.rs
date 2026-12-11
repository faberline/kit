//! Property tests for numeric invariants (issue #521).
//!
//! Each property holds for every input, not only for one fixture. Each
//! module needs only the features of the functions it tests.

#![allow(dead_code)]

use proptest::prelude::*;

/// A finite value of moderate size.
fn value() -> impl Strategy<Value = f64> {
    -1.0e3..1.0e3
}

fn values(min: usize, max: usize) -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(value(), min..=max)
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

#[cfg(feature = "stats")]
mod stats {
    use super::*;
    use scikit::stats::{describe, kurtosis, median, percentile, skew, zscore};

    fn mean(v: &[f64]) -> f64 {
        v.iter().sum::<f64>() / v.len() as f64
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn std_is_shift_invariant_and_scales(
            data in values(2, 40), shift in value(), scale in -10.0f64..10.0,
        ) {
            let base = describe(&data).std;
            let shifted: Vec<f64> = data.iter().map(|x| x + shift).collect();
            let scaled: Vec<f64> = data.iter().map(|x| x * scale).collect();
            let tol = 1e-9 * (max_abs(&data) + shift.abs());
            prop_assert!((describe(&shifted).std - base).abs() <= tol);
            prop_assert!((describe(&scaled).std - scale.abs() * base).abs() <= 1e-9 * (1.0 + scale.abs() * max_abs(&data)));
        }

        #[test]
        fn zscore_has_mean_zero_and_unit_std(data in values(2, 40)) {
            let spread = data.iter().fold(f64::NEG_INFINITY, |m, &x| m.max(x))
                - data.iter().fold(f64::INFINITY, |m, &x| m.min(x));
            prop_assume!(spread > 1e-3);
            let z = zscore(&data);
            prop_assert!(mean(&z).abs() <= 1e-9);
            prop_assert!(close(describe(&z).std, 1.0, 1e-9));
        }

        #[test]
        fn skew_and_kurtosis_follow_affine_maps(
            data in values(4, 40), shift in value(), scale in 0.1f64..10.0,
        ) {
            let spread = data.iter().fold(f64::NEG_INFINITY, |m, &x| m.max(x))
                - data.iter().fold(f64::INFINITY, |m, &x| m.min(x));
            prop_assume!(spread > 1.0);
            let moved: Vec<f64> = data.iter().map(|x| x * scale + shift).collect();
            let flipped: Vec<f64> = data.iter().map(|x| -x).collect();
            prop_assert!(close(skew(&moved), skew(&data), 1e-6));
            prop_assert!(close(skew(&flipped), -skew(&data), 1e-6));
            prop_assert!(close(kurtosis(&moved), kurtosis(&data), 1e-6));
        }

        #[test]
        fn percentile_is_monotone_and_bounded(
            data in values(1, 40), p in 0.0f64..=100.0, q in 0.0f64..=100.0,
        ) {
            let (lo, hi) = if p <= q { (p, q) } else { (q, p) };
            let a = percentile(&data, lo).unwrap();
            let b = percentile(&data, hi).unwrap();
            prop_assert!(a <= b + 1e-9 * (1.0 + max_abs(&data)));
            let min = data.iter().cloned().fold(f64::INFINITY, f64::min);
            let max = data.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            prop_assert_eq!(percentile(&data, 0.0).unwrap(), min);
            prop_assert_eq!(percentile(&data, 100.0).unwrap(), max);
            prop_assert!(close(percentile(&data, 50.0).unwrap(), median(&data).unwrap(), 1e-12));
        }

        #[test]
        fn nan_propagates_like_numpy(data in values(1, 20), at in 0usize..20, negative in any::<bool>()) {
            let mut data = data;
            let nan = if negative { -f64::NAN } else { f64::NAN };
            let at = at % (data.len() + 1);
            data.insert(at, nan);
            prop_assert!(median(&data).unwrap().is_nan());
            prop_assert!(percentile(&data, 0.0).unwrap().is_nan());
            prop_assert!(percentile(&data, 100.0).unwrap().is_nan());
            let d = describe(&data);
            prop_assert!(d.mean.is_nan());
            prop_assert!(d.min.is_nan());
            prop_assert!(d.max.is_nan());
            prop_assert!(d.median.is_nan());
            prop_assert!(scikit::stats::mode(&data).unwrap().is_nan());
        }
    }

    #[test]
    fn empty_input_has_no_value() {
        assert_eq!(median(&[]), None);
        assert_eq!(percentile(&[], 50.0), None);
        assert!(skew(&[]).is_nan());
        assert!(kurtosis(&[]).is_nan());
        assert!(zscore(&[]).is_empty());
        let d = describe(&[]);
        assert_eq!(d.count, 0);
        assert!(d.mean.is_nan() && d.std.is_nan() && d.min.is_nan() && d.max.is_nan());
    }
}

#[cfg(feature = "fft")]
mod fft {
    use super::*;
    use scikit::fft::{fft, ifft, irfft, rfft, Complex};

    fn signal(max: usize) -> impl Strategy<Value = Vec<Complex>> {
        prop::collection::vec((value(), value()), 1..=max)
            .prop_map(|v| v.into_iter().map(|(re, im)| Complex::new(re, im)).collect())
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn ifft_inverts_fft(x in signal(70)) {
            let back = ifft(&fft(&x));
            prop_assert_eq!(back.len(), x.len());
            let tol = 1e-9 * (1.0 + x.iter().map(|c| c.norm()).fold(0.0, f64::max));
            for (a, b) in back.iter().zip(&x) {
                prop_assert!((a.re - b.re).abs() <= tol && (a.im - b.im).abs() <= tol);
            }
        }

        #[test]
        fn parseval_holds(x in signal(70)) {
            let n = x.len() as f64;
            let time: f64 = x.iter().map(|c| c.norm().powi(2)).sum();
            let freq: f64 = fft(&x).iter().map(|c| c.norm().powi(2)).sum::<f64>() / n;
            prop_assert!(close(time, freq, 1e-9));
        }

        #[test]
        fn irfft_inverts_rfft(x in values(1, 70)) {
            let spectrum = rfft(&x);
            prop_assert_eq!(spectrum.len(), x.len() / 2 + 1);
            let back = irfft(&spectrum, x.len());
            let tol = 1e-9 * (1.0 + max_abs(&x));
            for (a, b) in back.iter().zip(&x) {
                prop_assert!((a - b).abs() <= tol);
            }
        }
    }

    #[test]
    fn empty_input_gives_empty_output() {
        assert!(fft(&[]).is_empty());
        assert!(ifft(&[]).is_empty());
        assert!(irfft(&[], 0).is_empty());
    }
}

#[cfg(feature = "interpolate")]
mod interpolate {
    use super::*;
    use scikit::interpolate::{interp1d, CubicSpline, InterpKind};

    /// Strictly increasing knots with gaps of at least 0.01.
    fn knots(min: usize, max: usize) -> impl Strategy<Value = (Vec<f64>, Vec<f64>)> {
        prop::collection::vec((0.01f64..10.0, value()), min..=max).prop_map(|v| {
            let mut x = Vec::with_capacity(v.len());
            let mut at = -50.0;
            let mut y = Vec::with_capacity(v.len());
            for (gap, yi) in v {
                at += gap;
                x.push(at);
                y.push(yi);
            }
            (x, y)
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn every_kind_passes_through_the_knots((x, y) in knots(2, 30)) {
            let tol = 1e-9 * (1.0 + max_abs(&y));
            for kind in [InterpKind::Linear, InterpKind::CubicSpline, InterpKind::Nearest] {
                let at = interp1d(&x, &y, &x, kind);
                for (a, b) in at.iter().zip(&y) {
                    prop_assert!((a - b).abs() <= tol, "{:?}: {} != {}", kind, a, b);
                }
            }
        }

        #[test]
        fn linear_data_is_reproduced(
            (x, _) in knots(2, 30), slope in value(), icept in value(), t in 0.0f64..1.0,
        ) {
            let y: Vec<f64> = x.iter().map(|xi| slope * xi + icept).collect();
            let q = x[0] + t * (x[x.len() - 1] - x[0]);
            let want = slope * q + icept;
            let tol = 1e-8 * (1.0 + max_abs(&y));
            prop_assert!((interp1d(&x, &y, &[q], InterpKind::Linear)[0] - want).abs() <= tol);
            prop_assert!((CubicSpline::new(&x, &y).unwrap().eval(q) - want).abs() <= tol);
        }

        #[test]
        fn linear_result_stays_between_neighbours((x, y) in knots(2, 30), t in 0.0f64..1.0) {
            let q = x[0] + t * (x[x.len() - 1] - x[0]);
            let i = x.iter().rposition(|&xi| xi <= q).unwrap().min(x.len() - 2);
            let v = interp1d(&x, &y, &[q], InterpKind::Linear)[0];
            let (lo, hi) = (y[i].min(y[i + 1]), y[i].max(y[i + 1]));
            prop_assert!(v >= lo - 1e-9 * (1.0 + lo.abs()) && v <= hi + 1e-9 * (1.0 + hi.abs()));
        }
    }
}

#[cfg(feature = "integrate")]
mod integrate {
    use super::*;
    use scikit::integrate::{fixed_quad, quad, simps, trapezoid};

    fn poly(c: &[f64], x: f64) -> f64 {
        c.iter().rev().fold(0.0, |acc, &ci| acc * x + ci)
    }

    /// Exact integral of the polynomial with coefficients `c` over [a, b].
    fn exact(c: &[f64], a: f64, b: f64) -> f64 {
        let anti = |x: f64| {
            c.iter()
                .enumerate()
                .map(|(k, ci)| ci * x.powi(k as i32 + 1) / (k as f64 + 1.0))
                .sum::<f64>()
        };
        anti(b) - anti(a)
    }

    fn coeffs(degree: usize) -> impl Strategy<Value = Vec<f64>> {
        prop::collection::vec(-10.0f64..10.0, degree + 1)
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn quad_is_exact_for_cubics(c in coeffs(3), a in -5.0f64..5.0, w in 0.0f64..5.0) {
            let b = a + w;
            let got = quad(|x| poly(&c, x), a, b, 1e-10).value;
            prop_assert!(close(got, exact(&c, a, b), 1e-9));
        }

        #[test]
        fn gauss_legendre_is_exact_to_degree_2n_minus_1(
            n in 1usize..=5, c in coeffs(9), a in -2.0f64..2.0, w in 0.0f64..2.0,
        ) {
            let c = &c[..2 * n];
            let b = a + w;
            let got = fixed_quad(|x| poly(c, x), a, b, n).unwrap();
            let scale = 1.0 + c.iter().map(|ci| ci.abs()).sum::<f64>() * 4f64.powi(2 * n as i32);
            prop_assert!((got - exact(c, a, b)).abs() <= 1e-12 * scale);
        }

        #[test]
        fn sampled_rules_are_exact_for_their_degree(
            c in coeffs(3), a in -5.0f64..5.0, h in 0.01f64..1.0, half in 1usize..20,
        ) {
            let intervals = 2 * half;
            let ys: Vec<f64> = (0..=intervals).map(|i| poly(&c, a + h * i as f64)).collect();
            let b = a + h * intervals as f64;
            prop_assert!(close(simps(&ys, h), exact(&c, a, b), 1e-9));
            let line = &c[..2];
            let yl: Vec<f64> = (0..=intervals).map(|i| poly(line, a + h * i as f64)).collect();
            prop_assert!(close(trapezoid(&yl, h), exact(line, a, b), 1e-9));
        }
    }

    #[test]
    fn short_input_integrates_to_zero() {
        assert_eq!(trapezoid(&[], 1.0), 0.0);
        assert_eq!(trapezoid(&[3.0], 1.0), 0.0);
        assert_eq!(simps(&[], 1.0), 0.0);
        assert!(fixed_quad(|x| x, 0.0, 1.0, 0).is_err());
        assert!(fixed_quad(|x| x, 0.0, 1.0, 6).is_err());
    }
}

#[cfg(feature = "optimize")]
mod optimize {
    use super::*;
    use scikit::optimize::{bfgs, brentq, nelder_mead};

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        #[test]
        fn minimizers_do_not_end_worse_than_the_start(
            centre in prop::collection::vec(-5.0f64..5.0, 1..=4),
            start in prop::collection::vec(-5.0f64..5.0, 4),
            weights in prop::collection::vec(0.1f64..10.0, 4),
        ) {
            let n = centre.len();
            let x0 = &start[..n];
            let f = |x: &[f64]| -> f64 {
                x.iter().zip(&centre).zip(&weights).map(|((xi, ci), wi)| wi * (xi - ci).powi(2)).sum()
            };
            let g = |x: &[f64]| -> Vec<f64> {
                x.iter().zip(&centre).zip(&weights).map(|((xi, ci), wi)| 2.0 * wi * (xi - ci)).collect()
            };
            let f0 = f(x0);
            let nm = nelder_mead(f, x0, 2000, 1e-10).unwrap();
            prop_assert!(nm.fun <= f0);
            prop_assert!(close(nm.fun, f(&nm.x), 1e-12));
            let bf = bfgs(f, g, x0, 500, 1e-10).unwrap();
            prop_assert!(bf.fun <= f0);
            prop_assert!(close(bf.fun, f(&bf.x), 1e-12));
            prop_assert!(bf.fun <= 1e-8);
        }

        #[test]
        fn nelder_mead_survives_nan_values(start in -5.0f64..5.0, edge in -5.0f64..5.0) {
            // NaN to the right of `edge`; the minimum (x = -1) is not always inside.
            let f = |x: &[f64]| if x[0] > edge { f64::NAN } else { (x[0] + 1.0).powi(2) };
            let r = nelder_mead(f, &[start], 500, 1e-10).unwrap();
            if !f(&[start]).is_nan() {
                prop_assert!(!r.fun.is_nan());
                prop_assert!(r.fun <= f(&[start]));
            }
        }

        #[test]
        fn brentq_finds_a_root_of_a_monotone_cubic(root in -10.0f64..10.0, k in 0.1f64..10.0) {
            let f = |x: f64| k * (x - root) + (x - root).powi(3);
            let r = brentq(f, -20.0, 20.0, 1e-12, 200).unwrap();
            prop_assert!((r - root).abs() <= 1e-9);
        }
    }
}

#[cfg(feature = "spatial")]
mod spatial {
    use super::*;
    use scikit::spatial::{convex_hull, convex_hull_area, KdTree};

    fn point(dim: usize) -> impl Strategy<Value = Vec<f64>> {
        prop::collection::vec(-100.0f64..100.0, dim)
    }

    fn dist(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn kdtree_matches_brute_force(
            points in prop::collection::vec(point(3), 1..60), q in point(3), k in 1usize..8, r in 0.0f64..80.0,
        ) {
            let tree = KdTree::new(&points);
            let mut all: Vec<f64> = points.iter().map(|p| dist(p, &q)).collect();
            all.sort_by(|a, b| a.total_cmp(b));
            let got = tree.query(&q, k);
            prop_assert_eq!(got.len(), k.min(points.len()));
            for (g, want) in got.iter().zip(&all) {
                prop_assert!((g.distance - want).abs() <= 1e-9);
                prop_assert!((dist(&points[g.index], &q) - g.distance).abs() <= 1e-9);
            }
            let ball = tree.query_ball(&q, r);
            prop_assert_eq!(ball.len(), all.iter().filter(|&&d| d <= r).count());
        }

        #[test]
        fn hull_contains_every_point(raw in prop::collection::vec((-100.0f64..100.0, -100.0f64..100.0), 3..60)) {
            let hull = convex_hull(&raw);
            prop_assert!(hull.len() >= 2);
            let m = hull.len();
            if m >= 3 {
                for &p in &raw {
                    for i in 0..m {
                        let a = raw[hull[i]];
                        let b = raw[hull[(i + 1) % m]];
                        let cross = (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0);
                        prop_assert!(cross >= -1e-6, "point {:?} is outside edge {:?}-{:?}", p, a, b);
                    }
                }
            }
            let (x0, x1) = raw.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| (lo.min(p.0), hi.max(p.0)));
            let (y0, y1) = raw.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| (lo.min(p.1), hi.max(p.1)));
            let area = convex_hull_area(&raw);
            prop_assert!(area >= 0.0 && area <= (x1 - x0) * (y1 - y0) + 1e-6);
        }

        #[test]
        fn hull_survives_nan(raw in prop::collection::vec((-100.0f64..100.0, -100.0f64..100.0), 3..30), at in 0usize..30) {
            let mut raw = raw;
            let at = at % raw.len();
            raw[at].1 = f64::NAN;
            let _ = convex_hull(&raw);
        }
    }

    #[test]
    #[should_panic(expected = "point coordinates must be finite")]
    fn kdtree_refuses_a_nan_point() {
        let _ = KdTree::new(&[vec![0.0, 0.0], vec![f64::NAN, 1.0]]);
    }

    #[test]
    #[should_panic(expected = "point coordinates must be finite")]
    fn kdtree_refuses_an_infinite_point() {
        let _ = KdTree::new(&[vec![0.0, f64::INFINITY]]);
    }

    #[test]
    #[should_panic(expected = "query point must not be NaN")]
    fn kdtree_refuses_a_nan_query() {
        let _ = KdTree::new(&[vec![0.0, 0.0]]).query(&[f64::NAN, 0.0], 1);
    }

    #[test]
    #[should_panic(expected = "query point must not be NaN")]
    fn kdtree_refuses_a_nan_ball_query() {
        let _ = KdTree::new(&[vec![0.0, 0.0]]).query_ball(&[0.0, f64::NAN], 1.0);
    }
}

#[cfg(feature = "ts")]
mod ts {
    use super::*;
    use scikit::ts::{downsample, AggMethod};

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn downsample_groups_follow_their_definition(data in values(1, 60), factor in 1usize..8) {
            let n_groups = data.len().div_ceil(factor);
            for method in [AggMethod::Mean, AggMethod::Sum, AggMethod::Min, AggMethod::Max,
                           AggMethod::First, AggMethod::Last, AggMethod::Median] {
                let out = downsample(&data, factor, method).unwrap();
                prop_assert_eq!(out.len(), n_groups);
                for (g, chunk) in data.chunks(factor).enumerate() {
                    let mut s = chunk.to_vec();
                    s.sort_by(|a, b| a.total_cmp(b));
                    let want = match method {
                        AggMethod::Mean => chunk.iter().sum::<f64>() / chunk.len() as f64,
                        AggMethod::Sum => chunk.iter().sum(),
                        AggMethod::Min => s[0],
                        AggMethod::Max => s[s.len() - 1],
                        AggMethod::First => chunk[0],
                        AggMethod::Last => chunk[chunk.len() - 1],
                        AggMethod::Median => {
                            let m = s.len() / 2;
                            if s.len() % 2 == 0 { (s[m - 1] + s[m]) / 2.0 } else { s[m] }
                        }
                        _ => unreachable!("the strategy draws only the methods above"),
                    };
                    prop_assert!(close(out[g], want, 1e-12), "{:?} group {}", method, g);
                }
            }
        }

        #[test]
        fn median_of_a_group_with_nan_is_nan(data in values(1, 20), at in 0usize..20) {
            let mut data = data;
            let at = at % (data.len() + 1);
            data.insert(at, f64::NAN);
            let out = downsample(&data, data.len(), AggMethod::Median).unwrap();
            prop_assert!(out[0].is_nan());
        }
    }
}
