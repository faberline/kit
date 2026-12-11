//! A slice with a negative step matches NumPy when start or stop is out of range.

use arraykit::array::{AxisSlice, NdArray, SliceInfo};

fn take(len: usize, start: Option<isize>, stop: Option<isize>, step: isize) -> Vec<i32> {
    let data: Vec<i32> = (0..len as i32).collect();
    let a = NdArray::new(data, vec![len]).unwrap();
    let info = SliceInfo::new(vec![AxisSlice::Slice {
        start,
        stop,
        step: Some(step),
    }]);
    a.slice(&info).unwrap().data().to_vec()
}

#[test]
fn negative_step_clamps_like_numpy() {
    // NumPy reference, a = arange(5)
    assert_eq!(take(5, Some(-10), None, -1), Vec::<i32>::new()); // a[-10::-1]
    assert_eq!(take(5, Some(5), Some(0), -1), vec![4, 3, 2, 1]); // a[5:0:-1]
    assert_eq!(take(5, Some(10), None, -1), vec![4, 3, 2, 1, 0]); // a[10::-1]
    assert_eq!(take(5, Some(4), Some(-10), -1), vec![4, 3, 2, 1, 0]); // a[4:-10:-1]
    assert_eq!(take(5, Some(-1), Some(-3), -1), vec![4, 3]); // a[-1:-3:-1]
    assert_eq!(take(5, Some(1), Some(3), -1), Vec::<i32>::new()); // a[1:3:-1]
    assert_eq!(take(5, None, None, -2), vec![4, 2, 0]); // a[::-2]
}

#[test]
fn slice_of_empty_axis_is_empty_for_every_step() {
    for step in [-2, -1, 1, 2] {
        assert!(take(0, None, None, step).is_empty());
    }
    assert!(take(0, Some(3), Some(-3), -1).is_empty());
}

#[test]
fn positive_step_clamps_like_numpy() {
    assert_eq!(take(5, Some(-10), Some(10), 2), vec![0, 2, 4]); // a[-10:10:2]
    assert_eq!(take(5, Some(7), None, 1), Vec::<i32>::new()); // a[7:]
    assert_eq!(take(5, None, Some(-10), 1), Vec::<i32>::new()); // a[:-10]
}
