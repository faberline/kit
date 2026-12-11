//! `qr`, `svd` and `lstsq` return an error for an empty matrix whose result is too large.

use arraykit::array::{ArrayError, NdArray};

fn empty(dims: Vec<usize>) -> NdArray<f64> {
    NdArray::new(vec![], dims).unwrap()
}

#[test]
fn qr_returns_an_error_when_q_is_too_large() {
    for m in [1usize << 33, 1 << 31] {
        let r = empty(vec![m, 0]).qr();
        assert!(matches!(r, Err(ArrayError::InvalidOperation(_))));
    }
}

#[test]
fn svd_returns_an_error_when_u_or_vt_is_too_large() {
    for d in [1usize << 33, 1 << 31] {
        assert!(matches!(
            empty(vec![d, 0]).svd(),
            Err(ArrayError::InvalidOperation(_))
        ));
        assert!(matches!(
            empty(vec![0, d]).svd(),
            Err(ArrayError::InvalidOperation(_))
        ));
    }
}

#[test]
fn lstsq_returns_an_error_when_the_svd_is_too_large() {
    let a = empty(vec![0, 1 << 33]);
    let b = empty(vec![0]);
    assert!(a.lstsq(&b).is_err());
}

#[test]
fn qr_and_svd_of_small_empty_matrices_still_work() {
    let q = empty(vec![3, 0]).qr().unwrap();
    assert_eq!(q.q.dims(), &[3, 3]);
    let s = empty(vec![0, 2]).svd().unwrap();
    assert_eq!(s.vt.dims(), &[2, 2]);
}
