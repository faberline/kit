//! Integer reductions and linear algebra wrap on overflow, as NumPy does.
//! The same result holds in debug and release builds.

use arraykit::NdArray;

fn v(data: Vec<i32>) -> NdArray<i32> {
    let n = data.len();
    NdArray::new(data, vec![n]).unwrap()
}

#[test]
fn sum_wraps() {
    // np.array([2**31-1, 1], dtype=np.int32).sum() == -2147483648
    assert_eq!(v(vec![i32::MAX, 1]).sum(), i32::MIN);
}

#[test]
fn mean_wraps_through_sum() {
    // The sum wraps to i32::MIN, then divides by 2.
    assert_eq!(v(vec![i32::MAX, 1]).mean(), i32::MIN / 2);
}

#[test]
fn sum_axis_wraps() {
    let a = NdArray::new(vec![i32::MAX, 1, 5, 6], vec![2, 2]).unwrap();
    assert_eq!(a.sum_axis(1).unwrap().data(), &[i32::MIN, 11]);
}

#[test]
fn cumsum_wraps() {
    assert_eq!(
        v(vec![i32::MAX, 1, 1]).cumsum().data(),
        &[i32::MAX, i32::MIN, i32::MIN + 1]
    );
}

#[test]
fn cumprod_wraps() {
    // 65536 * 65536 = 2**32, which wraps to 0 in int32.
    assert_eq!(v(vec![65536, 65536, 3]).cumprod().data(), &[65536, 0, 0]);
}

#[test]
fn matmul_wraps() {
    let a = NdArray::new(vec![65536, 0, 0, 1], vec![2, 2]).unwrap();
    let b = NdArray::new(vec![65536, 0, 0, 1], vec![2, 2]).unwrap();
    assert_eq!(a.matmul(&b).unwrap().data(), &[0, 0, 0, 1]);
}

#[test]
fn dot_wraps() {
    let r = v(vec![65536, i32::MAX]).dot(&v(vec![65536, 1])).unwrap();
    assert_eq!(r.data(), &[i32::MAX]);
    let m = NdArray::new(vec![65536, i32::MAX], vec![1, 2]).unwrap();
    assert_eq!(m.dot(&v(vec![65536, 1])).unwrap().data(), &[i32::MAX]);
    let sum = NdArray::new(vec![i32::MAX, 1], vec![1, 2]).unwrap();
    assert_eq!(sum.dot(&v(vec![1, 1])).unwrap().data(), &[i32::MIN]);
}

#[test]
fn outer_wraps() {
    let r = v(vec![65536]).outer(&v(vec![65536])).unwrap();
    assert_eq!(r.data(), &[0]);
}

#[test]
fn trace_wraps() {
    let a = NdArray::new(vec![i32::MAX, 0, 0, 1], vec![2, 2]).unwrap();
    assert_eq!(a.trace().unwrap(), i32::MIN);
}

#[test]
fn rolling_sum_and_mean_wrap() {
    let a = v(vec![i32::MAX, 1]);
    assert_eq!(a.rolling(2).unwrap().sum().data(), &[0, i32::MIN]);
    assert_eq!(a.rolling(2).unwrap().mean().data(), &[0, i32::MIN / 2]);
}
