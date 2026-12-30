//! Free surfaces from the simulated column depths. At a live step the lip
//! and the downstream pool are joined by a thin, aerated falling sheet.
use super::{
    basin::{BACK, Basin, FRONT, columns},
    effects::Effects,
    parts::pose,
    pool::Pool,
    valley::SIZE,
};
use roxlap_render::{DynSpriteTransform as Pose, Material, Rgb, SceneRenderer};

const S: f32 = SIZE as f32;
// Render thin flowing films too, fading the last few quanta into the rock.
const MIN: f32 = 0.0005;

fn coverage(amount: f32) -> f32 {
    ((amount - MIN) / 0.003).clamp(0., 1.)
}

// A glint stays at the same spot and fades in and out over about 20 ticks.
// The cycle wraps at the same phase even after a long run.
fn glint(x: i32, y: i32, tick: u64) -> f32 {
    let offset = (x * 47 + y * 83 + x * y * 13).rem_euclid(120);
    let angle = ((tick % 120) as i32 + offset) as f32 * (std::f32::consts::TAU / 120.);
    ((angle.cos() - 0.875) * 8.).max(0.)
}

pub struct Water {
    body: Pool,
    skin: Pool,
    film: Pool,
    foam: Pool,
    sheets: Pool,
}

fn slab(x: f32, y: f32, low: f32, high: f32) -> Pose {
    let mut xf = pose(x, y, f32::midpoint(low, high), 0.);
    xf.right[0] = S;
    xf.up[1] = S;
    xf.forward[2] = high - low;
    xf
}

fn tint(depth: f32, phase: f32) -> Rgb {
    let shallow = (1. / (1. + depth * 0.57)).sqrt();
    let shift = phase.sin() * 6.;
    let channel = |v: f32| (v + shift) as u32;
    Rgb((channel(5. + 28. * shallow) << 16)
        | (channel(99. + 110. * shallow) << 8)
        | channel(164. + 50. * shallow))
}

// The front and rear edges share the same height with neighbouring
// water on this terrace. Keep an actual ledge sharp for the waterfall.
struct Patch {
    x: f32,
    y: f32,
    ground: f32,
    rear: f32,
    front: f32,
}

impl Patch {
    fn new(b: &Basin, x: i32, y: i32, depth: f32) -> Self {
        let ground = b.bottom(x, y);
        let edge = |v| {
            if (BACK..=FRONT).contains(&v)
                && b.bottom(x, v) == ground
                && b.surface_depth(x, v) >= MIN
            {
                f32::midpoint(depth, b.surface_depth(x, v)) * S
            } else {
                depth * S
            }
        };
        Self {
            x: x as f32 * S,
            y: y as f32 * S,
            ground: ground as f32 * S,
            rear: edge(y - 1),
            front: edge(y + 1),
        }
    }
    fn layer(&self, lo: f32, hi: f32) -> Pose {
        let mut p = slab(self.x, self.y, lo, hi);
        p.up[2] = self.rear - self.front;
        p
    }
}

struct Fall {
    x: f32,
    y: f32,
    lip: f32,
    foot: f32,
    flow: f32,
    opacity: f32,
}

fn sheet_opacity(flux: f32, depth: f32, drop: f32) -> f32 {
    coverage(flux.min(depth)) * (drop * 4.).clamp(0., 1.)
}

fn fall(b: &Basin, x: i32, y: i32, depth: f32) -> Option<Fall> {
    let floor = b.bottom(x, y);
    if y == FRONT || floor <= b.bottom(x, y + 1) {
        return None;
    }
    let lower = b.surface_depth(x, y + 1);
    let lip = floor as f32 + depth;
    let foot = b.bottom(x, y + 1) as f32 + lower;
    // The receiving cell may still be dry when the first water crosses
    // the lip. Fade the sheet with the actual discharge and submergence.
    let current = b.spill_flux(x, y);
    let opacity = sheet_opacity(current, depth, lip - foot);
    if opacity <= 0. {
        return None;
    }
    Some(Fall {
        x: x as f32 * S,
        y: y as f32 * S + S * 0.5,
        lip: lip * S,
        foot: foot * S,
        opacity,
        flow: (current * 5.).sqrt().min(1.),
    })
}

impl Water {
    pub fn new(r: &mut SceneRenderer) -> Self {
        Self {
            body: Pool::medium(r, 0x08_77_b8, 3, 44),
            skin: Pool::new(r, [1; 3], 0xff_ff_ff),
            film: Pool::layered(r, 0xff_ff_ff, 5, Material::alpha_blend(255)),
            foam: Pool::layered(r, 0xcf_ff_f8, 5, Material::alpha_blend(255)),
            sheets: Pool::medium(r, 0x52_db_ee, 4, 126),
        }
    }

    pub fn draw(&mut self, r: &mut SceneRenderer, b: &Basin, fx: &mut Effects, tick: u64) {
        for (x, y) in columns() {
            let depth = b.surface_depth(x, y);
            if depth < MIN {
                continue;
            }
            let patch = Patch::new(b, x, y, depth);
            let phase = (x * 3 + y * 5) as f32 * 0.19 - tick as f32 * 0.04;
            self.pool(r, &patch, phase, glint(x, y, tick));
            if let Some(f) = fall(b, x, y, depth) {
                let seed = ((tick % 19) as i32 + x * x * 7 + y * 11 + x * 3).rem_euclid(19);
                self.waterfall(r, &f, seed as f32 / 19.);
                if (seed % 5) as f32 + 0.5 < 3. * f.flow * f.opacity {
                    fx.splash(f.x, f.y + 2., f.foot);
                }
            }
        }
        for p in [
            &mut self.body,
            &mut self.skin,
            &mut self.film,
            &mut self.foam,
            &mut self.sheets,
        ] {
            p.finish(r);
        }
    }
    fn pool(&mut self, r: &mut SceneRenderer, p: &Patch, phase: f32, shine: f32) {
        let depth = f32::midpoint(p.rear, p.front);
        let h = p.ground + depth;
        let width = (depth * 0.1).min(0.27);
        let low = p.ground - (p.rear - p.front).abs() * 0.5;
        self.body.put(r, p.layer(low, h - width), 201);
        let opacity = coverage(depth / S);
        // Opaque patches terminate the ray before the interior volumes.
        let skin = if opacity < 1. {
            &mut self.film
        } else {
            &mut self.skin
        };
        let id = skin.put(r, p.layer(h - width, h), (255. * opacity) as u8);
        r.set_sprite_instance_tint(id, tint(depth / S, phase));
        if shine > 0. {
            let mut glint = p.layer(h, h + 0.12);
            glint.right[0] = 4.;
            glint.up[1] = 0.7;
            glint.up[2] *= 0.7 / S;
            self.foam.put(r, glint, (205. * shine * opacity) as u8);
        }
    }
    fn waterfall(&mut self, r: &mut SceneRenderer, f: &Fall, t: f32) {
        let mut sheet = slab(f.x, f.y + 1., f.foot, f.lip);
        sheet.up[1] = 1.4 + 2.2 * f.flow;

        self.sheets
            .put(r, sheet, ((128. + 120. * f.flow) * f.opacity) as u8);
        let mut edge = slab(f.x, f.y + 1.8, f.foot - 0.8, f.foot + 0.9 + f.flow);
        edge.up[1] = 3.5 + 2.5 * f.flow + 0.45 * (t * std::f32::consts::TAU).sin();
        edge.right[0] = sheet.right[0];
        self.foam.put(r, edge, (255. * f.opacity) as u8);
        let z = f.lip - (0.03 + 0.97 * t * t) * (f.lip - f.foot);
        let mut streak = slab(
            f.x + (f.x * 1.1).sin() * 2.,
            f.y + sheet.up[1] * 0.5 + 1.,
            z,
            (z + 2. + 9. * t).min(f.lip),
        );
        streak.up[1] = 0.7;
        streak.right[0] = 0.4 + f.flow;
        let fade = (t * std::f32::consts::PI).sin();
        self.foam.put(r, streak, (255. * f.opacity * fade) as u8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn neighbouring_patches_meet_on_a_slope_but_stop_at_a_cliff() {
        let mut b = Basin::default();
        for _ in 0..60 {
            b.tick();
        }
        let patch = |y| Patch::new(&b, -9, y, b.surface_depth(-9, y));
        let a = patch(-7);
        let next = patch(-6);
        assert!(a.front > 0. && a.rear != a.front);
        assert_eq!(a.front, next.rear);
        assert_eq!(next.front, b.surface_depth(-9, -6) * S);
        let h = a.ground + f32::midpoint(a.rear, a.front);
        let cover = a.layer(h - 0.2, h);
        let actual = super::super::hall::FLOOR as f32 - cover.pos[2]
            + (cover.forward[2] - cover.up[2]) * 0.5;
        assert!((actual - (a.ground + next.rear)).abs() < 0.0001);
    }

    #[test]
    fn central_spill_remains_visible_on_alternating_sweeps() {
        let mut b = Basin::default();
        for tick in 1..=240 {
            b.tick();
            if tick < 130 {
                continue;
            }
            for x in -1..=1 {
                let depth = b.surface_depth(x, 5);
                let f = fall(&b, x, 5, depth).expect("uninterrupted central spill");
                assert!(
                    f.opacity > 0.95,
                    "fading at x={x}, tick {tick}, depth {depth}"
                );
            }
        }
    }

    #[test]
    fn glints_fade_in_place_instead_of_flashing() {
        for (x, y) in [(-9, -17), (0, 0), (12, 3)] {
            let shine = |t| glint(x, y, t);
            let mut bright = 0;
            for t in 0..120 {
                let a = shine(t);
                assert!((0.0..=1.0).contains(&a));
                assert!((a - shine(t + 1)).abs() < 0.21);
                assert_eq!(a, shine(t + 120));
                bright += usize::from(a > 0.5);
            }
            assert!((12..=16).contains(&bright));
        }
        assert_ne!(glint(0, 0, 0), glint(1, 0, 0));
        assert_ne!(glint(0, 0, 0), glint(0, 1, 0));
    }

    #[test]
    fn a_fall_fades_with_supply_and_stops_when_submerged() {
        assert_eq!(sheet_opacity(1., 1., 4.), 1.);
        assert_eq!(sheet_opacity(-1., 1., 4.), 0.);
        assert_eq!(sheet_opacity(1., 0., 4.), 0.);
        assert_eq!(sheet_opacity(1., 1., -1.), 0.);
        assert_eq!(sheet_opacity(1., 1., 0.125), 0.5);
        for (q, d) in [(0.002, 1.), (1., 0.002)] {
            assert!((sheet_opacity(q, d, 4.) - 0.5).abs() < 1e-6);
        }
    }
}
