//! `lstsq` scale and minimum-norm behavior, as in NumPy with rcond=None.

use arraykit::NdArray;

fn close(got: f64, want: f64) -> bool {
    (got - want).abs() < 1e-9 * want.abs().max(1.0)
}

#[test]
fn small_scaled_full_rank_system_is_solved() {
    let a = NdArray::new(vec![1e-13, 0.0, 0.0, 1e-13], vec![2, 2]).unwrap();
    let b = NdArray::new(vec![1e-13, 1e-13], vec![2]).unwrap();
    let r = a.lstsq(&b).unwrap();
    assert_eq!(r.rank, 2);
    assert!(close(r.x.data()[0], 1.0) && close(r.x.data()[1], 1.0));
}

#[test]
fn underdetermined_system_gives_the_minimum_norm_solution() {
    let a = NdArray::new(vec![1.0, 1.0], vec![1, 2]).unwrap();
    let b = NdArray::new(vec![2.0], vec![1]).unwrap();
    let r = a.lstsq(&b).unwrap();
    assert_eq!(r.rank, 1);
    assert!(close(r.x.data()[0], 1.0) && close(r.x.data()[1], 1.0));
}

#[test]
fn rank_deficient_system_gives_the_minimum_norm_solution() {
    let a = NdArray::new(vec![1.0; 6], vec![3, 2]).unwrap();
    let b = NdArray::new(vec![1.0, 2.0, 3.1], vec![3]).unwrap();
    let r = a.lstsq(&b).unwrap();
    assert_eq!(r.rank, 1);
    assert!(close(r.x.data()[0], 1.0166666666666666));
    assert!(close(r.x.data()[1], 1.0166666666666666));
}

/// A tall system with known coefficients. The thin decomposition keeps memory O(rows * cols).
fn tall_system(rows: usize) -> (NdArray<f64>, NdArray<f64>) {
    let mut x = Vec::with_capacity(rows * 3);
    let mut y = Vec::with_capacity(rows);
    for i in 0..rows {
        let t = i as f64 / rows as f64;
        let (a, b, c) = (t, (t * 7.0).sin(), 1.0);
        x.extend([a, b, c]);
        y.push(2.0 * a - 3.0 * b + 0.5 * c);
    }
    (
        NdArray::new(x, vec![rows, 3]).unwrap(),
        NdArray::new(y, vec![rows]).unwrap(),
    )
}

#[test]
fn tall_system_with_20000_rows_is_solved_with_thin_memory() {
    // The old code built a 20000 x 20000 U (3.2 GB each buffer).
    let (a, b) = tall_system(20_000);
    let r = a.lstsq(&b).unwrap();
    assert_eq!(r.rank, 3);
    for (got, want) in r.x.data().iter().zip([2.0, -3.0, 0.5]) {
        assert!(close(*got, want));
    }
    assert!(r.residuals < 1e-12);
}

#[test]
fn wide_system_matches_the_minimum_norm_solution() {
    // x + y + z = 3 and y - z = 0: the minimum-norm solution is [1, 1, 1].
    let a = NdArray::new(vec![1.0, 1.0, 1.0, 0.0, 1.0, -1.0], vec![2, 3]).unwrap();
    let b = NdArray::new(vec![3.0, 0.0], vec![2]).unwrap();
    let r = a.lstsq(&b).unwrap();
    assert_eq!(r.rank, 2);
    for got in r.x.data() {
        assert!(close(*got, 1.0));
    }
}

#[test]
fn non_finite_entries_are_an_error() {
    for bad in [f64::NAN, f64::INFINITY] {
        let a = NdArray::new(vec![1.0, bad, 1.0, 2.0], vec![2, 2]).unwrap();
        let b = NdArray::new(vec![1.0, 2.0], vec![2]).unwrap();
        assert!(a.lstsq(&b).is_err());
    }
}
