pub(super) fn power(x: &[[f32; 2]]) -> f64 {
    x.iter()
        .map(|[a, b]| f64::from((a + b) * 0.5).powi(2))
        .sum()
}
pub(super) fn when(x: &[[f32; 2]], fraction: f64) -> usize {
    let target = power(x) * fraction;
    let mut total = 0.;
    x.chunks(48)
        .position(|frame| {
            total += power(frame);
            total >= target
        })
        .unwrap()
}
