//! Free surfaces from the simulated column depths. At a live step the lip
//! and the downstream pool are joined by a thin, aerated falling sheet.
use super::{
    basin::{BACK, Basin, FRONT, columns},
    effects::Effects,
    parts::pose,
    pool::Pool,
    valley::SIZE,
};
use roxlap_render::{DynSpriteTransform as Pose, Rgb, SceneRenderer};

const S: f32 = SIZE as f32;
const MIN: f32 = 0.0125;

pub struct Water {
    body: Pool,
    skin: Pool,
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
            if (BACK..=FRONT).contains(&v) && b.bottom(x, v) == ground && b.depth(x, v) >= MIN {
                f32::midpoint(depth, b.depth(x, v)) * S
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
}

fn fall(b: &Basin, x: i32, y: i32, depth: f32) -> Option<Fall> {
    let floor = b.bottom(x, y);
    if y == FRONT || floor <= b.bottom(x, y + 1) {
        return None;
    }
    let lower = b.depth(x, y + 1);
    let lip = floor as f32 + depth;
    let foot = b.bottom(x, y + 1) as f32 + lower;
    let current = b.current(x, y);
    if lower < MIN || lip - foot < 0.25 || current < 0.0015 {
        return None;
    }
    Some(Fall {
        x: x as f32 * S,
        y: y as f32 * S + S * 0.5,
        lip: lip * S,
        foot: foot * S,
        flow: (current * 5.).sqrt().min(1.),
    })
}

impl Water {
    pub fn new(r: &mut SceneRenderer) -> Self {
        Self {
            body: Pool::medium(r, 0x08_77_b8, 3, 44),
            skin: Pool::new(r, [1; 3], 0xff_ff_ff),
            foam: Pool::new(r, [1; 3], 0xcf_ff_f8),
            sheets: Pool::medium(r, 0x52_db_ee, 4, 126),
        }
    }

    pub fn draw(&mut self, r: &mut SceneRenderer, b: &Basin, fx: &mut Effects, tick: u64) {
        for (x, y) in columns() {
            let depth = b.depth(x, y);
            if depth < MIN {
                continue;
            }
            let patch = Patch::new(b, x, y, depth);
            let phase = (x * 3 + y * 5) as f32 * 0.19 - tick as f32 * 0.09;
            self.pool(r, &patch, phase);
            if let Some(f) = fall(b, x, y, depth) {
                let seed = ((tick % 19) as i32 + x * x * 7 + y * 11 + x * 3).rem_euclid(19);
                self.waterfall(r, &f, seed as f32 / 19.);
                if ((seed % 5) as f32) < 3. * f.flow {
                    fx.splash(f.x, f.y + 2., f.foot);
                }
            }
        }
        for p in [
            &mut self.body,
            &mut self.skin,
            &mut self.foam,
            &mut self.sheets,
        ] {
            p.finish(r);
        }
    }
    fn pool(&mut self, r: &mut SceneRenderer, p: &Patch, phase: f32) {
        let depth = f32::midpoint(p.rear, p.front);
        let h = p.ground + depth;
        let width = (depth * 0.1).min(0.27);
        let low = p.ground - (p.rear - p.front).abs() * 0.5;
        self.body.put(r, p.layer(low, h - width), 201);
        let id = self.skin.put(r, p.layer(h - width, h), 255);
        r.set_sprite_instance_tint(id, tint(depth / S, phase));
        if (phase * 5.2 + p.x * 7.3).sin() > 0.96 {
            let mut glint = p.layer(h, h + 0.12);
            glint.right[0] = 4.;
            glint.up[1] = 0.7;
            glint.up[2] *= 0.7 / S;
            self.foam.put(r, glint, 255);
        }
    }
    fn waterfall(&mut self, r: &mut SceneRenderer, f: &Fall, t: f32) {
        let mut sheet = slab(f.x, f.y + 1., f.foot, f.lip);
        sheet.up[1] = 1.4 + 2.2 * f.flow;

        self.sheets.put(r, sheet, (128. + 120. * f.flow) as u8);
        let mut edge = slab(f.x, f.y + 1.8, f.foot - 0.8, f.foot + 0.9 + f.flow);
        edge.up[1] = 3. + 2.5 * f.flow + t;
        edge.right[0] = sheet.right[0];
        self.foam.put(r, edge, 255);
        let z = f.lip - (0.03 + 0.97 * t * t) * (f.lip - f.foot);
        let mut streak = slab(
            f.x + (f.x * 1.1).sin() * 2.,
            f.y + sheet.up[1] * 0.5 + 1.,
            z,
            (z + 2. + 9. * t).min(f.lip),
        );
        streak.up[1] = 0.7;
        streak.right[0] = 0.4 + f.flow;
        self.foam.put(r, streak, 255);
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
        let patch = |y| Patch::new(&b, -9, y, b.depth(-9, y));
        let a = patch(-7);
        let next = patch(-6);
        assert!(a.front > 0. && a.rear != a.front);
        assert_eq!(a.front, next.rear);
        assert_eq!(next.front, b.depth(-9, -6) * S);
        let h = a.ground + f32::midpoint(a.rear, a.front);
        let cover = a.layer(h - 0.2, h);
        let actual = super::super::hall::FLOOR as f32 - cover.pos[2]
            + (cover.forward[2] - cover.up[2]) * 0.5;
        assert!((actual - (a.ground + next.rear)).abs() < 0.0001);
    }
}
