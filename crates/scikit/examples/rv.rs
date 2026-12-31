use scikit::ts::{ArimaModel, ArimaOrder};
use std::time::Instant;

fn sim(ar: &[f64], ma: &[f64], n: usize, seed: u64, mean: f64) -> Vec<f64> {
    let mut s = seed;
    let mut u = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64 };
    let m = ar.len() + ma.len();
    let (mut x, mut e) = (vec![0.0; m], vec![0.0; m]);
    for _ in 0..n + 200 {
        let z = (-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos();
        let past = |c: &[f64], v: &[f64]| -> f64 { c.iter().zip(v.iter().rev()).map(|(c, v)| c * v).sum() };
        let nx = z + past(ar, &x) + past(ma, &e);
        x.push(nx); e.push(z);
    }
    x[x.len() - n..].iter().map(|v| v + mean).collect()
}
fn show(name: &str, d: &[f64], o: ArimaOrder) {
    let t = Instant::now();
    let r = std::panic::catch_unwind(|| ArimaModel::fit(d, o));
    let el = t.elapsed();
    match r {
        Ok(Ok(m)) => println!("{name}: {:?} ar={:?} ma={:?} int={} t={:?}", o, m.ar_coeffs(), m.ma_coeffs(), m.intercept(), el),
        Ok(Err(e)) => println!("{name}: {:?} ERR {e:?} t={:?}", o, el),
        Err(_) => println!("{name}: PANIC"),
    }
}
fn main() {
    let a = std::env::args().nth(1).unwrap_or_default();
    let x = sim(&[0.6], &[0.4], 300, 3, 5.0);
    if a == "scale" {
        for u in [1e-300, 1e-100, 1e-8, 1.0, 1e8, 1e100, 1e300] {
            let y: Vec<f64> = x.iter().map(|v| v * u).collect();
            show(&format!("scale {u:e}"), &y, ArimaOrder::new(1, 0, 1));
            show(&format!("scale d1 {u:e}"), &y, ArimaOrder::new(1, 1, 1));
        }
    }
    if a == "short" {
        for n in 3..16 { show(&format!("n={n}"), &x[..n], ArimaOrder::new(1, 0, 1)); }
        for n in 4..16 { show(&format!("n={n} 2,1,2"), &x[..n], ArimaOrder::new(2, 1, 2)); }
        for n in 4..12 { show(&format!("n={n} 0,0,1"), &x[..n], ArimaOrder::new(0, 0, 1)); }
    }
    if a == "special" {
        show("const", &[2.0;50], ArimaOrder::new(1,0,1));
        show("const d1", &[2.0;50], ArimaOrder::new(1,1,1));
        show("linear d1", &(0..50).map(|i| i as f64).collect::<Vec<_>>(), ArimaOrder::new(1,1,1));
        show("linear d0", &(0..50).map(|i| i as f64).collect::<Vec<_>>(), ArimaOrder::new(1,0,1));
        show("randomwalk d0", &{let mut l=0.0; sim(&[],&[],300,5,0.0).iter().map(|e|{l+=e;l}).collect::<Vec<_>>()}, ArimaOrder::new(1,0,1));
        show("randomwalk d0 0,0,1", &{let mut l=0.0; sim(&[],&[],300,5,0.0).iter().map(|e|{l+=e;l}).collect::<Vec<_>>()}, ArimaOrder::new(0,0,1));
        let mut y = x.clone(); y[10] = f64::NAN; show("nan", &y, ArimaOrder::new(1,0,1)); show("nan q0", &y, ArimaOrder::new(1,0,0));
        y[10] = f64::INFINITY; show("inf", &y, ArimaOrder::new(1,0,1)); show("inf q0", &y, ArimaOrder::new(1,0,0));
        let big: Vec<f64> = x.iter().enumerate().map(|(i,v)| if i==5 {1e300} else {*v}).collect();
        show("one 1e300", &big, ArimaOrder::new(1,0,1));
        let wave: Vec<f64> = (0..200).map(|i| (i as f64 * 0.7).sin()).collect();
        show("wave 1,0,1", &wave, ArimaOrder::new(1,0,1));
        show("wave 2,0,2", &wave, ArimaOrder::new(2,0,2));
        let alt: Vec<f64> = (0..100).map(|i| if i%2==0 {1.0} else {-1.0}).collect();
        show("alt", &alt, ArimaOrder::new(1,0,1));
        let imp: Vec<f64> = (0..100).map(|i| if i==50 {1.0} else {0.0}).collect();
        show("impulse", &imp, ArimaOrder::new(1,0,1));
        let st: Vec<f64> = (0..100).map(|i| if i<50 {0.0} else {1.0}).collect();
        show("step", &st, ArimaOrder::new(1,0,1));
        let int: Vec<f64> = (0..100).map(|i| ((i*7+3)%5) as f64).collect();
        show("ints", &int, ArimaOrder::new(2,0,2));
    }
    if a == "order" {
        for &(p,q,n) in &[(3,3,500),(5,5,1000),(8,8,2000),(12,12,2000),(15,15,2000),(20,20,3000),(30,30,3000)] {
            let ar: Vec<f64> = (0..p).map(|i| 0.3/(i as f64+1.0)).collect();
            let ma: Vec<f64> = (0..q).map(|i| 0.2/(i as f64+1.0)).collect();
            let d = sim(&ar,&ma,n,9,0.0);
            show(&format!("order p={p} q={q} n={n}"), &d, ArimaOrder::new(p,0,q));
        }
    }
    if a == "long" {
        for n in [1000, 10000, 100000] { let d = sim(&[0.6],&[0.4],n,4,0.0); show(&format!("long {n}"), &d, ArimaOrder::new(1,0,1)); let d = sim(&[0.5,-0.3],&[0.6,0.2],n,4,0.0); show(&format!("long22 {n}"), &d, ArimaOrder::new(2,0,2)); }
    }
    if a == "near" {
        for phi in [0.95, 0.99, 0.999, 1.0, 1.01] {
            let d = sim(&[phi], &[0.4], 500, 8, 0.0);
            show(&format!("phi {phi}"), &d, ArimaOrder::new(1,0,1));
        }
        for th in [-0.99, -1.0, -1.2, 1.0] {
            let d = sim(&[0.5], &[th], 500, 8, 0.0);
            show(&format!("theta {th}"), &d, ArimaOrder::new(1,0,1));
        }
        // overdifferenced
        let d = sim(&[0.5], &[], 500, 8, 0.0);
        show("overdiff", &d, ArimaOrder::new(1,1,1));
        show("overdiff2", &d, ArimaOrder::new(1,2,1));
    }
    if a == "sim" {
        // many seeds, small n, check coefficient sanity, errors, time
        let mut errs=0; let mut worst=0.0f64; let t=Instant::now();
        for seed in 0..300u64 { let d = sim(&[0.5,-0.3],&[0.6,0.2],150,seed+100,10.0);
            match ArimaModel::fit(&d, ArimaOrder::new(2,0,2)) { Ok(m)=>{ for c in m.ar_coeffs().iter().chain(m.ma_coeffs()) { worst=worst.max(c.abs()); } }, Err(_)=>errs+=1 } }
        println!("errs {errs}/300 worst |c| {worst} t={:?}", t.elapsed());
        let mut errs=0; let t=Instant::now();
        for seed in 0..300u64 { let d = sim(&[0.5],&[0.4],60,seed+100,10.0);
            if ArimaModel::fit(&d, ArimaOrder::new(1,0,1)).is_err(){errs+=1} }
        println!("111 n=60 errs {errs}/300 t={:?}", t.elapsed());
    }
    if a == "fc" {
        let m = ArimaModel::fit(&x, ArimaOrder::new(1,0,1)).unwrap();
        println!("{:?}", m.forecast(&x, 5)); println!("aic {}", m.aic(&x));
        println!("short fc {:?}", m.forecast(&x[..1], 3));
    }
    if a == "edge" {
        let d = sim(&[0.6], &[0.4], 500, 2, 1.0);
        show("p10 q1 n500", &d, ArimaOrder::new(10, 0, 1));
        show("p1 q10 n500", &d, ArimaOrder::new(1, 0, 10));
        show("p0 q10 n500", &d, ArimaOrder::new(0, 0, 10));
        show("p1 q10 n30", &d[..30], ArimaOrder::new(1, 0, 10));
        show("p5 q5 n20", &d[..20], ArimaOrder::new(5, 0, 5));
        show("p1 q1 d3 n500", &d, ArimaOrder::new(1, 3, 1));
        show("p1 q1 d0 n 5", &d[..5], ArimaOrder::new(1, 0, 1));
        let big = sim(&[0.6], &[0.4], 1_000_000, 2, 1.0);
        show("n=1e6", &big, ArimaOrder::new(1, 0, 1));
        let m = ArimaModel::fit(&d, ArimaOrder::new(1, 0, 1)).unwrap();
        println!("fitted head {:?}", &m.fitted_values(&d)[..3]);
        let m2 = ArimaModel::fit(&d, ArimaOrder::new(1, 1, 1)).unwrap();
        println!("fc d1 {:?} aic {}", m2.forecast(&d, 3), m2.aic(&d));
        let big2: Vec<f64> = d.iter().map(|v| v * 1e154).collect();
        show("1e154 scale", &big2, ArimaOrder::new(1, 0, 1));
        let big3: Vec<f64> = d.iter().map(|v| v * 1e307).collect();
        show("1e307 scale", &big3, ArimaOrder::new(1, 0, 1));
        show("1e307 scale q0", &big3, ArimaOrder::new(1, 0, 0));
    }
    if a == "dump" {
        let cfgs: Vec<(Vec<f64>, Vec<f64>, usize, usize, usize)> = vec![
            (vec![0.5], vec![0.3], 40, 1, 1), (vec![0.5], vec![0.3], 80, 1, 1), (vec![0.9], vec![-0.5], 60, 1, 1),
            (vec![0.5, -0.3], vec![0.6, 0.2], 120, 2, 2), (vec![], vec![0.5], 50, 0, 2), (vec![0.4], vec![], 50, 1, 1),
            (vec![0.3, 0.2], vec![0.4], 100, 2, 1), (vec![-0.7], vec![0.7], 70, 1, 1), (vec![0.5], vec![0.3], 200, 3, 3),
        ];
        for (ci, (ar, ma, n, p, q)) in cfgs.iter().enumerate() { for seed in 0..12u64 {
            let d = sim(ar, ma, *n, seed + 500 + ci as u64 * 100, 2.0);
            if let Ok(m) = ArimaModel::fit(&d, ArimaOrder::new(*p, 0, *q)) {
                let j = |v: &[f64]| v.iter().map(|x| format!("{x:.17e}")).collect::<Vec<_>>().join(",");
                println!("{p} {q} {}|{}|{}", j(&d), j(m.ar_coeffs()), j(m.ma_coeffs()));
            } else { println!("{p} {q} ERR"); }
        }}
    }
    if a == "grid" {
        let kinds: Vec<(&str, Vec<f64>, Vec<f64>)> = vec![("wn", vec![], vec![]), ("ar1", vec![0.7], vec![]), ("ma1", vec![], vec![0.6]), ("arma11", vec![0.5], vec![0.3]), ("ar2", vec![0.5,-0.3], vec![])];
        for n in [30usize, 100, 300, 1000] {
            let mut tot = 0; let mut fails = std::collections::BTreeMap::<String, u32>::new(); let mut maxt = 0.0f64; let mut wall = 0.0;
            for (name, ar, ma) in &kinds { for seed in 0..10u64 {
                let d = sim(ar, ma, n, seed * 7 + 1, 3.0);
                for p in 0..=4usize { for q in 1..=4usize { for dd in 0..=1usize {
                    let t = Instant::now(); let r = ArimaModel::fit(&d, ArimaOrder::new(p, dd, q)); let e = t.elapsed().as_secs_f64(); maxt = maxt.max(e); wall += e; tot += 1;
                    if r.is_err() { *fails.entry(format!("{name} p{p} d{dd} q{q}")).or_default() += 1; }
                }}}
            }}
            println!("n={n} total {tot} fails {} maxt {maxt:.3}s wall {wall:.1}s", fails.values().sum::<u32>());
            for (k, v) in fails.iter().take(25) { println!("   {k}: {v}/10"); }
        }
    }
}
