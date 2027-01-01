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
// Average volumes before taking their ratio. A thin, clear fringe should
// pick up the colour of the adjacent plume, not outline it in cyan.
fn turbidity(film: &[Film], x: usize, y: usize) -> f32 {
    let local = film[y * W + x];
    let (mut silt, mut depth) = (local.silt, local.depth);
    for v in y.saturating_sub(1)..=(y + 1).min(H - 1) {
        for u in x.saturating_sub(1)..=(x + 1).min(W - 1) {
            let f = film[v * W + u];
            silt += f.silt;
            depth += f.depth;
        }
    }
    silt / depth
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
            let current = w.current(i);
            let load = if current.is_some() {
                turbidity(&self.film, x as usize, y as usize)
            } else {
                f.silt / f.depth
            };
            let phase = a * 0.17 + b * 0.39 + w.tick as f32 * 0.045;
            let sun = (phase.sin() + (phase * 1.7 + a * 0.33).sin() * 0.32 - 0.94) * 2.1;
            let ripple = (a * 0.43 + (b * 0.15).sin() + b * 0.38 - w.tick as f32 * 0.24).sin();
            let [u, v] = current.unwrap_or_default().map(|v| v as f32);
            let speed = u.hypot(v);
            let shine =
                sun.max((ripple - 0.64) * 2.6 * (load * 10.).min(1.)) * (1. - speed / 2.).max(0.);
            self.pond
                .draw_suspension(r, &patch, shine, Rgb(tint((load * 5.7).min(1.), f.depth)));
            if speed > 2. {
                let t = (w.tick as f32 * 0.073 + a * 0.37 + b * 0.13).rem_euclid(1.);
                let alpha = ((speed - 2.) * 17.).min(195.) * (4. * t * (1. - t));
                self.pond
                    .foam
                    .put(r, streak(&patch, [u / speed, v / speed], t), alpha as u8);
            }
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

// A short streak travels along the projected current. Both tangent vectors
// follow the slope of the water so the foam stays on the rushing sheet.
fn streak(p: &Patch, [x, y]: [f32; 2], phase: f32) -> roxlap_render::DynSpriteTransform {
    let h = p.ground + f32::midpoint(p.rear, p.front);
    let mut foam = p.layer(h, h + 0.12);
    let (a, b) = (foam.right, foam.up);
    for k in 0..3 {
        let along = x * a[k] + y * b[k];
        foam.pos[k] += along * (phase - 0.5) * 0.45;
        foam.right[k] = along * 0.52;
        foam.up[k] = (x * b[k] - y * a[k]) * 0.089;
    }
    foam
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_thin_fringe_shares_turbidity_without_wrapping_across_the_map() {
        let mut wet = vec![Film::default(); W * H];
        wet[W] = Film {
            depth: 0.1,
            ..Film::default()
        };
        wet[W - 1] = Film {
            depth: 8.,
            silt: 1.,
            ..Film::default()
        };
        assert_eq!(turbidity(&wet, 0, 1), 0.);
        wet[W + 1] = wet[W - 1];
        let share = turbidity(&wet, 0, 1);
        assert!(share > 0.11 && share < 0.125);
        assert_eq!(wet[W].silt, 0.);
        wet[W * H - 1] = wet[W + 1];
        assert_eq!(turbidity(&wet, W - 1, H - 1), 0.125);

        wet.fill(Film {
            depth: 1.,
            ..Film::default()
        });
        wet[3 * W + 3].silt = 0.25;
        assert_eq!(turbidity(&wet, 3, 3), 0.05);
        assert_eq!(turbidity(&wet, 4, 4), 0.025);
        assert_eq!(turbidity(&wet, 2, 2), 0.025);
    }
    #[test]
    fn the_foam_travels_with_the_current_on_a_sloping_surface() {
        let p = Patch::from_corners([1., 2., 3.], 4., [[1., 1.], [3., 3.]]);
        let a = streak(&p, [0., 1.], 0.);
        let b = streak(&p, [0., 1.], 1.);
        assert_eq!(a.pos[0], 1.);
        assert!((a.pos[1] - 1.1).abs() < 0.0001);
        assert!((a.pos[2] - (super::super::super::pond::FLOOR as f32 - 4.61)).abs() < 0.0001);
        assert!(a.forward[2] > 0.);
        assert!((a.right[1] - 2.08).abs() < 0.0001);
        assert!((a.up[0] + 0.356).abs() < 0.0001);
        assert!((b.pos[1] - a.pos[1] - 1.8).abs() < 0.0001);
        assert!((a.pos[2] - b.pos[2] - 0.9).abs() < 0.0001);
        assert!(a.right[1] > 2. && a.right[2] < 0.);
        assert!(a.up[0] < 0. && a.up[1] == 0.);
    }
}
