use super::{
    super::pond::{Patch, Pond},
    art::SILL,
    land::{SIZE, X, Y, height},
    wadi::{H, TANK, W, Wadi},
};
use roxlap_render::{Rgb, SceneRenderer};

pub fn tint(load: f32, depth: f32) -> u32 {
    let deep = (depth / 16.).clamp(0., 1.).sqrt();
    let channel = |a: f32, b: f32| (a + (b - a) * load.clamp(0., 1.)).round() as u32;
    channel(55. - 48. * deep, 204. - 73. * deep) << 16
        | channel(226. - 96. * deep, 127. - 49. * deep) << 8
        | channel(214. - 31. * deep, 61. - 29. * deep)
}

#[derive(Clone, Copy, Default)]
struct Film {
    bed: f32,
    depth: f32,
    silt: f32,
}

impl Film {
    fn level(self) -> f32 {
        self.bed + self.depth
    }
}
pub struct Water {
    pond: Pond,
    film: Vec<Film>,
}
impl Water {
    pub fn new(r: &mut SceneRenderer) -> Self {
        Self {
            pond: Pond::new(r),
            film: vec![Film::default(); W * H],
        }
    }
    // A transfer can cross both face parities during one tick. Average
    // adjacent sweeps for the skin, never for the inventory.
    pub fn sample(&mut self, w: &Wadi, snap: bool) {
        let t = if snap { 1. } else { 0.32 };
        for (f, b) in self.film.iter_mut().zip(&w.cells) {
            f.bed = height(b.surface().floor());
            f.depth += (height(b.surface().depth()) - f.depth) * t;
            f.silt += (height(b.suspended()) - f.silt) * t;
        }
    }
    pub fn present(&mut self, r: &mut SceneRenderer, w: &Wadi, mass: u64) {
        for (i, &f) in self.film.iter().enumerate() {
            if f.depth < 0.08 {
                continue;
            }
            let x = (i % W) as i32;
            let y = (i / W) as i32;
            let a = (X + x * SIZE + SIZE / 2) as f32;
            let b = (Y + y * SIZE + SIZE / 2) as f32;
            let corners = [y, y + 1].map(|v| [x, x + 1].map(|u| self.corner(u, v, f)));
            let patch = Patch::from_corners([a, b, f.bed - 0.8], SIZE as f32, corners);
            let load = f.silt / f.depth;
            let phase = a * 0.17 + b * 0.39 + w.tick as f32 * 0.045;
            let sun = (phase.sin() + (phase * 1.7 + a * 0.33).sin() * 0.32 - 0.94) * 2.1;
            let ripple = (a * 0.43 + (b * 0.15).sin() + b * 0.38 - w.tick as f32 * 0.24).sin();
            let shine = sun.max((ripple - 0.64) * 2.6 * (load * 10.).min(1.));
            self.pond
                .draw_suspension(r, &patch, shine, Rgb(tint((load * 5.7).min(1.), f.depth)));
        }
        self.cistern(r, w, mass);
        self.pond.finish(r);
    }
    fn corner(&self, x: i32, y: i32, local: Film) -> f32 {
        let mut sum = 0.;
        let mut n = 0.;
        for v in (y - 1).max(0)..=y.min(H as i32 - 1) {
            for u in (x - 1).max(0)..=x.min(W as i32 - 1) {
                let f = self.film[v as usize * W + u as usize];
                if f.depth >= 0.08 {
                    sum += f.level();
                    n += 1.;
                }
            }
        }
        // Keep a film visible over the quantized voxel stair.
        let top = (sum / n).max(local.bed + 0.12) + 0.62;
        top - local.bed + 0.8
    }
    fn cistern(&mut self, r: &mut SceneRenderer, w: &Wadi, mass: u64) {
        let [nx, ny, _] = TANK;
        let h = mass as f32 / (nx * ny * roxlap_fluids::flow::FULL as i32) as f32 * SIZE as f32;
        if h > 0.02 {
            for x in 0..nx / 2 {
                for y in 0..ny / 2 {
                    let a = (x * 2 + 1 - nx / 2) * SIZE;
                    let b = Y + (y * 2 + 1 - ny) * SIZE;
                    let pool = Patch::from_corners(
                        [a as f32, b as f32, SILL as f32],
                        (SIZE * 2) as f32,
                        [[h; 2]; 2],
                    );
                    let shine = (w.tick as f32 * 0.06 + (x * 43 + y * 17) as f32)
                        .cos()
                        .powi(32)
                        * 0.45;
                    self.pond.draw(r, &pool, shine);
                }
            }
        }
        if w.feed > 0 {
            let drop = (SILL as f32 - self.film[W / 2].level()).max(0.);
            let lip =
                Patch::from_corners([0., Y as f32, SILL as f32 - drop], 16., [[drop + 2.; 2]; 2]);
            let mut sheet = lip.layer(SILL as f32 - drop - 1., SILL as f32 + 2.);
            sheet.up[1] = 3.;
            self.pond.foam.put(r, sheet, 215);
        }
    }
}
