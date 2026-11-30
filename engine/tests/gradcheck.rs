// Backprop must match central finite differences of the loss on a tiny net (all params, incl. inactive w1 rows).
use engine::nn::Net;
use rand::{RngExt, SeedableRng, rngs::StdRng};

#[test]
fn backprop_matches_finite_differences() {
    let mut rng = StdRng::seed_from_u64(1);
    let mut net = Net::zeros(10, 6, 4);
    for arr in net.arrays_mut() {
        arr.iter_mut().for_each(|x| *x = rng.random_range(-0.8..0.8));
    }
    let (active, target) = ([1u16, 4, 7], -0.9);
    let loss = |n: &Net| {
        let a: Vec<usize> = active.iter().map(|&i| i as usize).collect();
        (n.eval(&a) as f64 - target as f64).powi(2)
    };
    let mut g = Net::zeros(10, 6, 4);
    let out = net.backprop(&active, target, 1.0, &mut g);
    assert!((out - net.eval(&[1, 4, 7])).abs() < 1e-6);
    let eps = 1e-3;
    let mut worst = 0.0f64;
    for a in 0..6 {
        for i in 0..g.arrays()[a].len() {
            let orig = net.arrays()[a][i];
            net.arrays_mut()[a][i] = orig + eps;
            let up = loss(&net);
            net.arrays_mut()[a][i] = orig - eps;
            let down = loss(&net);
            net.arrays_mut()[a][i] = orig;
            let num = (up - down) / (2.0 * eps as f64);
            let err = (num - g.arrays()[a][i] as f64).abs();
            worst = worst.max(err);
            assert!(err < 1e-3 + 1e-2 * num.abs(), "array {a} index {i}: analytic {} numeric {num}", g.arrays()[a][i]);
        }
    }
    // guard against a vacuous pass where every ReLU is dead
    assert!(g.w1.iter().filter(|x| **x != 0.0).count() >= 6 && g.w2.iter().any(|x| *x != 0.0));
    println!("gradcheck: {} params, max abs error {worst:.2e}, loss {:.4}", g.arrays().iter().map(|a| a.len()).sum::<usize>(), loss(&net));
}
