//! `histogram` puts each value in the bin that its own returned edges give.

use arraykit::NdArray;

#[test]
fn a_value_on_an_edge_is_in_the_bin_that_starts_there() {
    // numpy.histogram([4.2, 3.8, 5.0, 4.5, 3.8, 4.1], 4)
    let a = NdArray::new(vec![4.2, 3.8, 5.0, 4.5, 3.8, 4.1], vec![6]).unwrap();
    assert_eq!(a.histogram(4).0, [2, 2, 1, 1]);
}

#[test]
fn the_counts_agree_with_the_returned_edges() {
    for seed in 0..400usize {
        let n = 2 + seed % 23;
        let data: Vec<f64> = (0..n)
            .map(|i| ((i * i * 37 + seed * 11) % 101) as f64 / 10.0 - 4.0)
            .collect();
        let a = NdArray::new(data.clone(), vec![n]).unwrap();
        for bins in 1..14 {
            let (counts, edges) = a.histogram(bins);
            let mut want = vec![0; bins];
            for v in &data {
                let bin = edges[1..bins].iter().filter(|e| v >= e).count();
                want[bin] += 1;
                assert!(edges[0] <= *v && *v <= edges[bins], "{v} {edges:?}");
            }
            assert_eq!(counts, want, "{data:?} {edges:?}");
        }
    }
}
