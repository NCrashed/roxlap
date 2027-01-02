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

const VISIBLE: f32 = 0.08;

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

fn corner(film: &[Film], x: i32, y: i32, local: Film) -> f32 {
    let mut sum = 0.;
    let mut n = 0.;
    for v in (y - 1).max(0)..=y.min(H as i32 - 1) {
        for u in (x - 1).max(0)..=x.min(W as i32 - 1) {
            let f = film[v as usize * W + u as usize];
            if f.depth >= VISIBLE {
                sum += f.level();
                n += 1.;
            }
        }
    }
    // Keep a film visible over the quantized voxel stair.
    let top = (sum / n).max(local.bed + 0.12) + 0.62;
    top - local.bed + 0.8
}

fn channel_patch(film: &[Film], x: usize, y: usize) -> Patch {
    let local = film[y * W + x];
    let (x, y) = (x as i32, y as i32);
    let corners = [y, y + 1].map(|v| [x, x + 1].map(|u| corner(film, u, v, local)));
    // The box extends down into the bank. Its vertical faces must not
    // share a plane with the sand risers. Move a wet seam downhill by
    // the same amount on both sides. At a dry lip stay inside the bank.
    let margin = |u: i32, v: i32| {
        const CLEARANCE: f32 = 0.02;
        if (0..W as i32).contains(&u) && (0..H as i32).contains(&v) {
            let other = film[v as usize * W + u as usize];
            if other.depth >= VISIBLE {
                return (local.bed - other.bed).clamp(-1., 1.) * CLEARANCE;
            }
        }
        -CLEARANCE
    };
    let span = |origin: i32, lo: f32, hi: f32| {
        let start = origin as f32 - lo;
        let end = (origin + SIZE) as f32 + hi;
        (f32::midpoint(start, end), end - start)
    };
    let (a, w) = span(X + x * SIZE, margin(x - 1, y), margin(x + 1, y));
    let (b, h) = span(Y + y * SIZE, margin(x, y - 1), margin(x, y + 1));
    Patch::from_rect([a, b, local.bed - 0.8], [w, h], corners)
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
            if f.depth < VISIBLE {
                continue;
            }
            let (x, y) = (i % W, i / W);
            let a = (X + x as i32 * SIZE + SIZE / 2) as f32;
            let b = (Y + y as i32 * SIZE + SIZE / 2) as f32;
            let patch = channel_patch(&self.film, x, y);
            let current = w.current(i);
            let load = if current.is_some() {
                turbidity(&self.film, x, y)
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

    fn bounds(p: &Patch, axis: usize) -> [f32; 2] {
        let face = p.skins(1.).next().unwrap();
        let half = [face.right[0], face.up[1]][axis] * 0.5;
        [face.pos[axis] - half, face.pos[axis] + half]
    }

    #[test]
    fn steep_water_meets_at_a_shared_edge_clear_of_the_sand_wall() {
        let mut film = vec![Film::default(); W * H];
        let wet = |bed| Film {
            bed,
            depth: 0.25,
            silt: 0.,
        };
        let (x, y) = (24, 17);
        let i = y * W + x;
        film[i] = wet(45.);
        for (axis, stride, edge) in [(0, 1, -12.), (1, W, -48.)] {
            for drop in [4., -4., 0.] {
                film[i + stride] = wet(45. - drop);
                let a = channel_patch(&film, x, y);
                let b = channel_patch(&film, x + stride % W, y + stride / W);
                let hi = bounds(&a, axis)[1];
                let lo = bounds(&b, axis)[0];
                assert!((hi - lo).abs() < 0.00002, "wet seam {hi} vs {lo}");
                assert!(
                    (hi - edge - drop.clamp(-1., 1.) * 0.02).abs() < 0.00002,
                    "edge {hi} over wall {edge}"
                );
            }
            film[i + stride] = Film::default();
        }
    }

    #[test]
    fn a_wet_lip_stops_inside_the_dry_bank_even_at_the_grid_boundary() {
        let mut film = vec![Film::default(); W * H];
        for (x, y) in [(0, 0), (W - 1, H - 1), (20, 18)] {
            let i = y * W + x;
            film[i] = Film {
                bed: 40.,
                depth: 0.1,
                silt: 0.,
            };
            let p = channel_patch(&film, x, y);
            for (axis, edge) in [(0, X + x as i32 * SIZE), (1, Y + y as i32 * SIZE)] {
                let [lo, hi] = bounds(&p, axis);
                assert!((lo - edge as f32 - 0.02).abs() < 0.00002);
                assert!((hi - (edge + SIZE) as f32 + 0.02).abs() < 0.00002);
            }
            let top = p.skins(1.).next().unwrap();
            let level = super::super::super::pond::FLOOR as f32 - top.pos[2] + top.forward[2] * 0.5;
            assert!((level - 40.74).abs() < 0.00002);
        }
    }

    #[test]
    fn the_first_visible_film_joins_its_neighbours_at_the_averaged_height() {
        let mut film = vec![Film::default(); W * H];
        for (i, bed, depth) in [
            (0, 40., 0.08),
            (1, 39., 3.),
            (W, 38., 6.),
            (W + 1, 36., 10.),
        ] {
            film[i] = Film {
                bed,
                depth,
                silt: 0.,
            };
        }
        let p = channel_patch(&film, 0, 0);
        // North-west is clamped above the soil. Other corners average
        // two or four free surfaces, including the first wet cell.
        assert!((p.ground + p.rear - 41.20).abs() < 0.00002);
        assert!((p.ground + p.front - 43.15).abs() < 0.00002);
        // A newly flooded lower neighbour on the first row or column
        // receives the edge of the higher tile, even at the depth cutoff.
        film[0].bed = 35.;
        assert!(
            (bounds(&channel_patch(&film, 1, 0), 0)[0] - (X + SIZE) as f32 + 0.02).abs() < 0.00002
        );
        assert!(
            (bounds(&channel_patch(&film, 0, 1), 1)[0] - (Y + SIZE) as f32 + 0.02).abs() < 0.00002
        );
    }
}
