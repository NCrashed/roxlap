//! A brass hourglass stand. The spindle sits behind the bulbs, leaving
//! the front completely clear for watching the moving sand.
use super::super::{
    hall::{self, BRASS, COPPER, FLOOR, GOLD, IRON, TEAL, block, drum, paint},
    parts::pose,
};
use super::glass::{Glass, radius};
use super::sand::model as sand;

use roxlap_render::{Kv6, Material, SceneRenderer, ShadowFlags, SpriteInstanceId, SpriteModelId};
use roxlap_scene::Scene;

pub const CENTRE: i32 = FLOOR - 75;
const JADE: u32 = 0x0b_43_4b;
const WOOD: u32 = 0x73_31_25;
const CRYSTAL: u32 = 0x63_ca_d3;
const GLINT: u32 = 0xc6_fa_ff;

pub fn build() -> Scene {
    let mut scene = hall::courtyard();
    let id = scene.grids().next().unwrap().0;
    let g = scene.grid_mut(id).unwrap();
    for (r, lo, hi, rgb) in [
        (47, 1, 2, IRON),
        (45, 3, 4, BRASS),
        (43, 5, 7, JADE),
        (41, 8, 8, GOLD),
        (40, 9, 10, WOOD),
    ] {
        drum(g, (0, 0), r, lo, hi, rgb);
    }
    block(g, [-6, -38, 11], [6, -32, 79], JADE);
    for h in [12, 16, 69, 76] {
        block(g, [-7, -39, h], [7, -31, h + 1], BRASS);
    }
    block(g, [-2, -34, 73], [2, -3, 77], BRASS);
    scene
}

fn band(h: i32) -> u32 {
    match h {
        50 | 55 | 59 => GOLD,
        51 | 57 => BRASS,
        52..=54 => JADE,
        _ => WOOD,
    }
}
fn cap(x: i32, y: i32, h: i32, r2: i32) -> Option<u32> {
    let r = if h <= 51 { 34 } else { 36 };
    if r2 > r * r {
        return None;
    }
    if h == 50 && r2 < 25 * 25 {
        return Some(WOOD);
    }
    let tooth = (x.abs() + y.abs()) % 6;
    Some(if h == 53 && tooth < 2 { TEAL } else { band(h) })
}

fn post_finish(x: i32, y: i32, h: i32) -> u32 {
    match h {
        0 | 3 | 40 | 44 | 48 | 49 => GOLD,
        1 | 4 | 39 | 45 | 47 => BRASS,
        2 | 41..=43 => COPPER,
        _ if x.abs() == 31 && y.abs() == 2 => BRASS,
        _ => JADE,
    }
}

fn post(x: i32, y: i32, h: i32) -> Option<u32> {
    let r2 = (x.abs() - 31).pow(2) + y * y;
    let waist = h <= 4 || (39..=45).contains(&h);
    let limit = if waist { 16 } else { 7 };
    (r2 <= limit).then(|| post_finish(x, y, h))
}

fn frame(x: i32, y: i32, z: i32) -> Option<u32> {
    let h = z.max(-1 - z);
    let r2 = x * x + y * y;
    if h >= 50 {
        return cap(x, y, h, r2);
    }
    if h <= 2 && (17..=45).contains(&r2) {
        return Some(if h == 2 { GOLD } else { COPPER });
    }
    post(x, y, h)
}

fn shell(x: i32, y: i32, z: i32) -> Option<u32> {
    let r2 = (x * x + y * y) as f32;
    let r = radius(z.div_euclid(2)) * 2. + 1.;
    if (r - 0.1).powi(2) > r2 || r2 > (r + 1.25).powi(2) {
        return None;
    }
    let light = (x as f32 + 0.72 * r).abs() < 0.9 && y > 0 && z.abs() % 42 > 10;
    Some(if light { GLINT } else { CRYSTAL })
}

fn carved(w: u32, h: u32, colour: impl Fn(i32, i32, i32) -> Option<u32>) -> Kv6 {
    Kv6::from_fn(w, w, h, |x, y, z| {
        colour(
            x as i32 - (w / 2) as i32,
            y as i32 - (w / 2) as i32,
            z as i32 - (h / 2) as i32,
        )
        .map(paint)
    })
}

// Keep the gauge in sync with the published surface. A sleeping
// chamber requires no scans of the open voxels, even with the HUD on.
pub struct Reading {
    pub slope: Option<f64>,
    pub caught: f64,
    pub error: i64,
}

impl Reading {
    fn new(g: &Glass) -> Self {
        Self {
            slope: g.slope(),
            caught: g.received() as f64 * 100. / g.initial as f64,
            error: g.bed.inventory() as i64 - g.initial as i64,
        }
    }
}

pub struct Display {
    pub reading: Reading,
    frame: SpriteInstanceId,
    glass: SpriteInstanceId,
    grains: SpriteInstanceId,
    model: SpriteModelId,
}
impl Display {
    pub fn new(r: &mut SceneRenderer, g: &Glass) -> Self {
        let xf = pose(0., 0., 75., 0.);
        let frame = super::super::parts::spawn(r, &carved(73, 120, frame), xf);
        r.define_material(1, Material::alpha_blend(35));
        r.define_material(2, Material::alpha_blend(145));
        let shell_id = r.add_sprite_model_with_materials(
            &carved(57, 100, shell),
            &[(paint(CRYSTAL).rgb_part(), 1), (paint(GLINT).rgb_part(), 2)],
        );
        let glass = r.add_sprite_instance_posed(shell_id, xf).unwrap();
        r.set_sprite_instance_shadow_flags(
            glass,
            ShadowFlags {
                casts: false,
                receives: false,
            },
        );
        let model = r.add_sprite_model(&sand(g));
        let grains = r.add_sprite_instance_posed(model, xf).unwrap();
        Self {
            reading: Reading::new(g),
            frame,
            glass,
            grains,
            model,
        }
    }
    pub fn refresh(&mut self, r: &mut SceneRenderer, g: &Glass) {
        self.reading = Reading::new(g);
        r.refresh_sprite_model(self.model, &sand(g));
    }
    pub fn turn(&self, r: &mut SceneRenderer, angle: f32) {
        let xf = pose(0., 0., 75., angle);
        for id in [self.frame, self.glass, self.grains] {
            r.set_sprite_instance_transform(id, xf);
        }
    }
    pub fn cutaway(&self, r: &mut SceneRenderer, hide: bool) {
        r.set_sprite_instance_alpha(self.glass, if hide { 0 } else { 255 });
    }
}
