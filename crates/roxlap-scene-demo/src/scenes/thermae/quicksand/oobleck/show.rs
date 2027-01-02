//! Copper presses, a submerged mosaic and a continuous opaque surface.
//! The material tint follows local jamming, including the wake of a stride.
use super::super::super::{
    desert::{BLUE, GOLD, NAVY, RED, WHITE},
    hall::{FLOOR, block, paint},
    parts::{model, pose, spawn},
    pond::{Patch, Pond},
};
use super::super::{art, display::Walker, pit::METRE};
use super::bath::{Bath, CELL, H, POSTS, W, centre};
use glam::IVec3;
use roxlap_fluids::{flow::FULL, granular::SuspensionBall};
use roxlap_render::{
    DynSpriteTransform as Pose, Kv6, Rgb, SceneRenderer, SpriteInstanceId as Part, SpriteModelId,
};
use roxlap_scene::{Grid, Scene, SpanOp};

fn paving(g: &mut Grid) {
    for y in [-60, 40] {
        g.set_rect_with_colfunc(
            IVec3::new(-80, y, FLOOR),
            IVec3::new(79, y + 19, FLOOR),
            SpanOp::Insert,
            |x, y, _| {
                let u = x.rem_euclid(10);
                let v = y.rem_euclid(10);
                paint(if u == 0 || v == 0 {
                    0xc5_80_57
                } else if (u - 5).abs() + (v - 5).abs() <= 2 {
                    BLUE
                } else {
                    WHITE
                })
            },
        );
    }
}
fn gantry(g: &mut Grid, x: i32, colour: u32) {
    for a in [x - 13, x + 13] {
        block(g, [a - 1, -12, -15], [a + 1, -9, 65], NAVY);
        for h in [4, 51, 60, 65] {
            block(g, [a - 2, -13, h], [a + 2, -8, h + 2], GOLD);
        }
    }
    block(g, [x - 17, -13, 57], [x + 17, -5, 61], colour);
    block(g, [x - 17, -13, 62], [x + 17, -5, 63], GOLD);
    block(g, [x - 5, -9, 56], [x + 5, -4, 66], NAVY);
    for a in [x - 4, x + 3] {
        block(g, [a, -10, 55], [a + 1, -3, 67], GOLD);
    }
    for h in (0..36).step_by(4) {
        block(g, [x - 14, 4, h + 1], [x - 13, 5, h + 2], WHITE);
        block(g, [x - 14, 4, h + 3], [x - 13, 5, h + 4], RED);
    }
}
// A terracotta landing circle makes both lift-off and the wet front legible.
fn tile(x: i32, y: i32) -> u32 {
    let (u, v) = (x as f32 + 0.5, y as f32 + 0.5);
    let r = u.hypot(v);
    let ray = (u.atan2(v) * 8.).cos();
    match r as i32 {
        0..=10 | 28 | 34 => GOLD,
        11 | 26..=27 | 35..=36 => NAVY,
        12..=23 if r < 17. + 6. * ray => 0xff_eb_ae,
        29..=33 if ray > 0. => WHITE,
        0..=34 => 0xb7_54_35,
        _ if ((x >> 3) ^ (y >> 3)) & 1 == 0 => BLUE,
        _ => NAVY,
    }
}

fn gear(g: &mut Grid) {
    g.set_rect(
        IVec3::new(-80, -40, FLOOR),
        IVec3::new(79, 39, FLOOR + 15),
        None,
    );
    g.set_rect_with_colfunc(
        IVec3::new(-80, -40, FLOOR + 16),
        IVec3::new(79, 39, FLOOR + 17),
        SpanOp::Insert,
        |x, y, _| paint(tile(x, y)),
    );
    for (post, colour) in POSTS.into_iter().zip([BLUE, RED]) {
        gantry(g, post[0] as i32, colour);
    }
}
pub fn build() -> Scene {
    art::court(paving, gear)
}

fn stamp(colour: u32) -> Kv6 {
    model([15, 15, 19], |x, y, z| {
        let r = x * x + y * y;
        if r > 55 {
            return None;
        }
        Some(match z {
            7.. if r < 12 => GOLD,
            7.. => NAVY,
            -9..=-7 | 5..=6 | 0 => GOLD,
            -6 | 4 => NAVY,
            _ if x.abs() + y.abs() == 7 => WHITE,
            _ => colour,
        })
    })
}

const RADIUS: f32 = 16.5;

fn pearl() -> Kv6 {
    model([33; 3], |x, y, z| {
        if x * x + y * y + z * z > 272 {
            return None;
        }
        let light = ((-x + y + 2 * z) as f32 / 40.).clamp(-1., 1.);
        let glint = (x + 6).pow(2) + (y - 11).pow(2) + (z - 11).pow(2);
        let rim = (z as f32 * 0.5 + (x as f32 * 0.35).sin() * 0.75).cos();
        let gray = (181. + 55. * light + 8. * rim) as u32;
        Some(if glint < 14 {
            0xff_ff_ff
        } else {
            gray * 0x01_01_01
        })
    })
}

// Equal-volume ellipsoid. Squash at impact recovers during the rebound.
// Later the core spreads and shrinks according to the actual volume left.
fn ball_pose(ball: &SuspensionBall, fraction: f32) -> Pose {
    let volume = ball.volume() as f32 / FULL as f32 * CELL.powi(3);
    let radius = (volume * (0.75 / std::f32::consts::PI)).cbrt();
    let gap = ball.clearance_m() * METRE;
    let impact = (1. - gap / 7.).max(0.) * (ball.velocity_m_s().abs() / 4.).min(1.);
    let squash = (1. - 0.32 * impact) * (0.16 + 0.84 * fraction);
    let h = radius * squash;
    let width = radius / squash.sqrt();
    let mut xf = pose(0., 0., -METRE + gap + h, 0.);
    xf.right[0] = width / RADIUS;
    xf.up[1] = xf.right[0];
    xf.forward[2] = h / RADIUS;
    xf
}

struct Pearl {
    model: SpriteModelId,
    shadow: SpriteModelId,
    live: Option<[Part; 2]>,
}

impl Pearl {
    fn new(r: &mut SceneRenderer) -> Self {
        let disk = model([33, 33, 1], |x, y, _| {
            (x * x + y * y <= 272).then_some(0x24_16_32_u32)
        });
        Self {
            model: r.add_sprite_model(&pearl()),
            shadow: r.add_sprite_model(&disk),
            live: None,
        }
    }

    fn spawn(&self, r: &mut SceneRenderer) -> [Part; 2] {
        let [orb, shade] = [self.model, self.shadow]
            .map(|id| r.add_sprite_instance_posed(id, Pose::default()).unwrap());
        // The spherical gradient is baked into the model, avoiding flicker
        // from the changing voxel face normals during compression.
        r.set_sprite_instance_lighting(orb, roxlap_render::BillboardLighting::FullBright);
        // Pond's thin alpha layer. The footprint stays on the tile.
        r.set_sprite_instance_material(shade, 5);
        r.set_sprite_instance_shadow_flags(
            shade,
            roxlap_render::ShadowFlags {
                casts: false,
                receives: false,
            },
        );
        [orb, shade]
    }

    fn sync(&mut self, r: &mut SceneRenderer, b: &Bath) {
        let Some(ball) = b.ball.as_ref().filter(|v| v.volume() > 0) else {
            for id in self.live.take().into_iter().flatten() {
                r.remove_sprite_instance(id);
            }
            return;
        };
        let [orb, shade] = self.live.unwrap_or_else(|| self.spawn(r));
        self.live = Some([orb, shade]);
        let fraction = b.solid_fraction();
        let shape = ball_pose(ball, fraction);
        r.set_sprite_instance_transform(orb, shape);
        r.set_sprite_instance_tint(orb, tint(ball.locked().powi(2) * fraction, 0., 0.));
        let size = shape.right[0] * (1. + 0.12 * ball.clearance_m());
        let mut shadow = pose(0., 0., -METRE + 0.04, 0.);
        shadow.right[0] = size;
        shadow.up[1] = size;
        shadow.forward[2] = 0.04;
        r.set_sprite_instance_transform(shade, shadow);
        r.set_sprite_instance_alpha(shade, (146. * fraction / (1. + ball.clearance_m())) as u8);
    }
}

pub struct Apparatus {
    walker: Walker,
    pearl: Pearl,
    stamps: [Part; 2],
    ropes: [Part; 2],
    pond: Pond,
}

fn height(b: &Bath, i: usize) -> f32 {
    b.cells[i].column().level() as f32 * CELL / FULL as f32
}

fn corner(b: &Bath, x: usize, y: usize) -> f32 {
    let mut total = 0.;
    let mut n = 0.;
    for v in y.saturating_sub(1)..=y.min(H - 1) {
        for u in x.saturating_sub(1)..=x.min(W - 1) {
            total += height(b, v * W + u);
            n += 1.;
        }
    }
    total / n
}

fn tint(lock: f32, slope: f32, light: f32) -> Rgb {
    let bright = light * 0.025 + slope * 0.16;
    let lock = lock.sqrt();
    let channel = |liquid: f32, solid: f32| {
        (liquid + (solid - liquid) * lock + bright * 255.).clamp(0., 255.) as u32
    };
    Rgb((channel(103., 255.) << 16) | (channel(208., 186.) << 8) | channel(186., 68.))
}

fn surface(b: &Bath, pos: [f32; 2]) -> f32 {
    b.at(pos).map_or(0., |s| {
        s.column().level() as f32 * CELL / FULL as f32 - METRE
    })
}

impl Apparatus {
    pub fn new(r: &mut SceneRenderer) -> Self {
        let rope = model([1; 3], |_, _, _| Some(0x61_34_22));
        Self {
            walker: Walker::new(r),
            pearl: Pearl::new(r),
            stamps: [BLUE, RED].map(|colour| {
                spawn(
                    r,
                    &stamp(colour),
                    roxlap_render::DynSpriteTransform::default(),
                )
            }),
            ropes: std::array::from_fn(|_| {
                spawn(r, &rope, roxlap_render::DynSpriteTransform::default())
            }),
            pond: Pond::new(r),
        }
    }
    pub fn sync(&mut self, r: &mut SceneRenderer, b: &Bath) {
        self.pearl.sync(r, b);
        self.walker.sync(r, &b.person, surface(b, b.person.pos));
        for (k, [x, y]) in POSTS.into_iter().enumerate() {
            let h = if b.ball.is_some() {
                36.
            } else {
                surface(b, [x, y]) + (b.clearance[k] - b.depths()[k]) * METRE
            };
            r.set_sprite_instance_transform(self.stamps[k], pose(x, y, h + 9.5, 0.));
            let top = h + 18.;
            let mut cord = pose(x, y, f32::midpoint(top, 60.), 0.);
            cord.forward[2] = (60. - top).max(0.1);
            r.set_sprite_instance_transform(self.ropes[k], cord);
        }
        self.draw_bath(r, b);
    }

    fn draw_bath(&mut self, r: &mut SceneRenderer, b: &Bath) {
        for (i, c) in b.cells.iter().enumerate() {
            if height(b, i) < 0.06 {
                continue;
            }
            let [x, y] = centre(i);
            let u = i % W;
            let v = i / W;
            let depths = [v, v + 1].map(|a| [u, u + 1].map(|d| corner(b, d, a) + 0.12));
            let patch = Patch::from_corners([x, y, -METRE - 0.09], CELL, depths);
            let phase = (x * 0.075 + y * 0.14 + (x * 0.08).sin() * 2.).sin();
            let shine = ((phase * 4. + (x * 0.11 - y * 0.27).sin()).cos() - 0.92).max(0.) * 4.;
            let slope = (patch.rear - patch.front).clamp(-1., 1.);
            self.pond
                .draw_suspension(r, &patch, shine, tint(c.locked(), slope, phase));
        }
        self.pond.finish(r);
    }
}

#[test]
fn the_rendered_core_conserves_volume_and_never_rides_on_its_own_puddle() {
    let mut b = Bath::new();
    b.drop_ball(super::bath::HIGH);
    let mut squashed = false;
    let mut softening = false;
    for _ in 0..360 {
        b.step(super::Command::default());
        let ball = b.ball.as_ref().unwrap();
        if ball.volume() == 0 {
            break;
        }
        let xf = ball_pose(ball, b.solid_fraction());
        let width = xf.right[0] * RADIUS;
        let h = xf.forward[2] * RADIUS;
        let volume = 4. / 3. * std::f32::consts::PI * width * width * h;
        let expected = ball.volume() as f32 / FULL as f32 * CELL.powi(3);
        assert!((volume / expected - 1.).abs() < 1e-5);
        assert_eq!(xf.right[0], xf.up[1]);
        let gap = FLOOR as f32 + METRE - xf.pos[2] - h;
        assert!((gap - ball.clearance_m() * METRE).abs() < 0.0001);
        if !ball.at_rest() && ball.velocity_m_s().abs() < 0.32 {
            assert!(h > 0.95 * width, "round again near each apex");
        }
        if (0.03..0.15).contains(&ball.clearance_m()) && ball.velocity_m_s().abs() > 4. {
            assert!(h < 0.70 * width, "compress before lift-off");
            squashed = true;
        }
        softening |= ball.at_rest() && h < width * 0.2;
    }
    assert!(squashed && softening);
}
