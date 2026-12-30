//! Present only completed ticks. Interpolate both the cargo and the
//! continuous water surface on the same clock, including slow frames.
use super::{
    super::pond::{Patch, Pond},
    tank::{CELL, DEPTH, Tank, WIDTH},
    yard::Rig,
};
use roxlap_render::SceneRenderer;

type Heights = [[f32; WIDTH]; DEPTH];
#[derive(Clone)]
struct Sample {
    heights: Heights,
    piston: f32,
    cargo: f32,
    tick: f32,
}
impl Sample {
    fn read(t: &Tank) -> Self {
        Self {
            heights: std::array::from_fn(|y| {
                std::array::from_fn(|x| t.depth(x as i32, y as i32) as f32)
            }),
            cargo: t.crate_z() as f32,
            piston: t.piston_z() as f32,
            tick: t.water.tick_number() as f32,
        }
    }
}

pub struct Display {
    pond: Pond,
    rig: Rig,
    previous: Sample,
    current: Sample,
}
impl Display {
    pub fn new(r: &mut SceneRenderer, t: &Tank) -> Self {
        let current = Sample::read(t);
        Self {
            pond: Pond::new(r),
            rig: Rig::new(r),
            previous: current.clone(),
            current,
        }
    }
    pub fn advance(&mut self, t: &Tank) {
        let mut next = Sample::read(t);
        // A cell stroke takes four ticks. Slew the visible ram at that speed.
        next.piston = self.current.piston + (next.piston - self.current.piston).clamp(-1., 1.);
        self.previous = std::mem::replace(&mut self.current, next);
    }
    pub fn reset(&mut self, t: &Tank) {
        self.current = Sample::read(t);
        self.previous = self.current.clone();
    }
    pub fn show(&mut self, r: &mut SceneRenderer, alpha: f32) {
        let mix = |a: f32, b: f32| a + (b - a) * alpha;
        let (a, b) = (&self.previous, &self.current);
        self.rig
            .show(r, mix(a.piston, b.piston), mix(a.cargo, b.cargo));
        let phase = mix(a.tick, b.tick) * 0.043;
        let heights: Heights =
            std::array::from_fn(|y| std::array::from_fn(|x| mix(a.heights[y][x], b.heights[y][x])));
        for y in 0..DEPTH {
            for x in 0..WIDTH {
                let patch = patch(&heights, x, y);
                let angle = phase + x as f32 * 0.57 + y as f32 * 1.67;
                let shine = ((angle.sin() - 0.92) * 8.).max(0.);
                self.pond.draw(r, &patch, angle, shine);
            }
        }
        self.pond.finish(r);
    }
}

fn patch(heights: &Heights, x: usize, y: usize) -> Patch {
    let s = CELL as f32;
    let centre = [
        (x as f32 + 0.5 - WIDTH as f32 * 0.5) * s,
        (y as f32 + 0.5 - DEPTH as f32 * 0.5) * s,
        0.,
    ];
    let corners = [y, y + 1].map(|j| [x, x + 1].map(|i| corner(heights, i, j, heights[y][x]) * s));
    Patch::from_corners(centre, s, corners)
}

fn corner(heights: &Heights, i: usize, j: usize, base: f32) -> f32 {
    let mut total = 0.;
    let mut count = 0.;
    for row in &heights[j.saturating_sub(1)..(j + 1).min(DEPTH)] {
        for &h in &row[i.saturating_sub(1)..(i + 1).min(WIDTH)] {
            // The water underneath the plunger must not drag its
            // neighbours down into a trench around the casting.
            if (h - base).abs() < 1.25 {
                total += h;
                count += 1.;
            }
        }
    }
    total / count
}

#[test]
fn water_under_the_ram_does_not_lower_the_shared_free_surface() {
    let mut h = [[7.; WIDTH]; DEPTH];
    h[0][0] = 5.75;
    h[0][1] = 7.75;
    assert_eq!(corner(&h, 1, 1, 7.), 7.25);
    assert_eq!(corner(&h, 1, 1, 5.75), 5.75);
    assert_eq!(corner(&h, WIDTH, DEPTH, 7.), 7.);
}
