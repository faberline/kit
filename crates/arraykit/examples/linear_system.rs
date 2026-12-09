//! Solve a small linear system, check the answer, and compute statistics.
//!
//! Run with `cargo run -p arraykit --example linear_system`.

use arraykit::NdArray;

fn main() {
    // A x = b with the known answer x = [1, 2, 3].
    let a = NdArray::new(
        vec![4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0],
        vec![3, 3],
    )
    .expect("3 x 3 matrix");
    let b = NdArray::new(vec![6.0, 10.0, 8.0], vec![3]).expect("vector of 3");

    let x = a.solve(&b).expect("A is not singular");
    println!("x = {:?}", x.data());
    for (got, want) in x.data().iter().zip([1.0, 2.0, 3.0]) {
        assert!((got - want).abs() < 1e-12, "x = {:?}", x.data());
    }

    // Check the answer: A x must give b again.
    let ax = a
        .matmul(&x.reshape(vec![3, 1]).expect("reshape"))
        .expect("matmul");
    for (got, want) in ax.data().iter().zip(b.data()) {
        assert!((got - want).abs() < 1e-12);
    }

    // Statistics along an axis: the column sums of A.
    let col_sums = a.sum_axis(0).expect("axis 0");
    println!("column sums = {:?}", col_sums.data());
    assert_eq!(col_sums.data(), &[5.0, 5.0, 3.0]);

    let samples =
        NdArray::new(vec![2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0], vec![8]).expect("vector of 8");
    println!(
        "mean = {}, population std = {}",
        samples.mean(),
        samples.std_pop()
    );
    assert_eq!(samples.mean(), 5.0);
    assert_eq!(samples.std_pop(), 2.0);

    println!("ok");
}
