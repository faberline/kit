use scikit::stats::kstest_normal;
fn main() {
    for x in [vec![1.0, 2.0], vec![1.0, 2.0, 4.0], vec![1.0, 2.0, 4.0, 9.0], vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0], vec![3.0; 10],
              vec![1.0, 2.0, f64::NAN, 3.0], vec![1.0, 2.0, 3.0, f64::INFINITY], vec![1e300, -1e300, 0.0, 1e299, 5.0], vec![1e-300, 2e-300, 5e-300, 1e-300, 9e-300]] {
        let r = kstest_normal(&x);
        println!("{:?} -> stat {} p {}", x, r.statistic, r.pvalue);
    }
    let big: Vec<f64> = (0..200000).map(|i| ((i as f64) * 0.618033988749).fract()).collect();
    let r = kstest_normal(&big); println!("uniform 200000 -> {} {}", r.statistic, r.pvalue);
    let big: Vec<f64> = (0..200000).map(|i| { let u = ((i as f64 + 0.5) / 200000.0).clamp(1e-12, 1.0 - 1e-12); (u / (1.0 - u)).ln() }).collect();
    let r = kstest_normal(&big); println!("logistic 200000 -> {} {}", r.statistic, r.pvalue);
    // heavy ties: 100 values, 2 distinct
    let t: Vec<f64> = (0..100).map(|i| (i % 2) as f64).collect();
    let r = kstest_normal(&t); println!("binary 100 -> {} {}", r.statistic, r.pvalue);
}
