//! A slice step near `isize::MAX` or `isize::MIN` does not overflow.
//! NumPy reference, a = arange(10): a[1:4:sys.maxsize] is [1], a[8:0:-sys.maxsize] is [8],
//! a[8:0:-sys.maxsize - 1] is [8].

use arraykit::array::{AxisSlice, NdArray, SliceInfo};

fn ten() -> NdArray<i32> {
    NdArray::new((0..10).collect::<Vec<i32>>(), vec![10]).unwrap()
}

#[test]
fn huge_positive_step_gives_one_element() {
    let s = AxisSlice::range_step(1, 4, isize::MAX);
    assert_eq!(s.normalize(10).unwrap().output_len, 1);
    let info = SliceInfo::new(vec![s]);
    assert_eq!(ten().slice(&info).unwrap().data(), &[1]);
    assert_eq!(ten().view().slice(&info).unwrap().to_owned().data(), &[1]);
}

#[test]
fn huge_negative_step_gives_one_element() {
    for step in [isize::MIN, isize::MIN + 1] {
        let s = AxisSlice::range_step(8, 0, step);
        assert_eq!(s.normalize(10).unwrap().output_len, 1);
        let info = SliceInfo::new(vec![s]);
        assert_eq!(ten().slice(&info).unwrap().data(), &[8]);
    }
}
