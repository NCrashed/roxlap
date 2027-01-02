//! Wind streaks over cells that actually lost a visible layer. A wisp
//! keeps its birth direction, even if the wind later turns.
use roxlap_render::{DynSpriteTransform, Rgb};
struct Wisp {
    birth: u64,
    at: [f32; 3],
    speed: f32,
}
#[derive(Default)]
pub(super) struct Veil(Vec<Wisp>);
const LIFE: u64 = 72;

impl Veil {
    pub fn step(&mut self, clock: u64, wind: i32, lifted: &[[f32; 3]]) {
        if !clock.is_multiple_of(6) {
            return;
        }
        self.0.retain(|p| clock.wrapping_sub(p.birth) < LIFE);
        if wind == 0 {
            return;
        }
        let n = lifted.len().div_ceil(45).min(12);
        for i in 0..n {
            let at = lifted[(i * lifted.len() / n + clock as usize % lifted.len()) % lifted.len()];
            let speed = wind as f32 * (64. + (at[1] * 0.1).cos() * 23.);
            self.0.push(Wisp {
                birth: clock,
                at,
                speed,
            });
        }
    }

    pub fn draw(&self, clock: u64) -> impl Iterator<Item = (DynSpriteTransform, Rgb, u8)> + '_ {
        self.0.iter().map(move |p| {
            let t = clock.wrapping_sub(p.birth) as f32 / LIFE as f32;
            let [x, y, z] = p.at;
            let xf = DynSpriteTransform {
                pos: [
                    x + p.speed * t,
                    y + 6. * (t * 3. + x).sin(),
                    z - 4. - 25. * t,
                ],
                right: [12. + 32. * t, 0., 0.],
                up: [0., 8. + 8. * t, 0.],
                forward: [0., 0., 5. + 15. * t],
            };
            (
                xf,
                Rgb(0xff_da_93),
                (38. * (t * std::f32::consts::PI).sin()) as u8,
            )
        })
    }
}
