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

#[test]
fn ordinary_steps_still_match_numpy() {
    // NumPy reference, a = arange(10)
    let cases: [(isize, isize, isize, &[i32]); 4] = [
        (0, 10, 3, &[0, 3, 6, 9]), // a[0:10:3]
        (8, 0, -3, &[8, 5, 2]),    // a[8:0:-3]
        (4, 4, 1, &[]),            // a[4:4]
        (2, 5, -1, &[]),           // a[2:5:-1]
    ];
    for (start, stop, step, want) in cases {
        let info = SliceInfo::new(vec![AxisSlice::range_step(start, stop, step)]);
        assert_eq!(ten().slice(&info).unwrap().data(), want);
        if step > 0 {
            let view = ten().view().slice(&info).unwrap().to_owned();
            assert_eq!(view.data(), want);
        } else {
            assert!(ten().view().slice(&info).is_err());
        }
    }
    let info = SliceInfo::new(vec![AxisSlice::Index(2)]);
    assert_eq!(ten().slice(&info).unwrap().data(), &[2]);
    assert_eq!(ten().view().slice(&info).unwrap().to_owned().data(), &[2]);
}
