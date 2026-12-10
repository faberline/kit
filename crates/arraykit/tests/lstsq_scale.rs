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
