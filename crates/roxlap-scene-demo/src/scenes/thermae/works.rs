//! Cutaway masonry and reusable sprites for the hydraulic experiment.
use super::{
    bath::{Bath, TOP, cell, floor},
    hall::{BRASS, COPPER, GOLD, IRON, TEAL, block, drum},
    parts::{model, pose, spawn},
};
use roxlap_fluids::flow::FULL;
use roxlap_render::{
    DynSpriteTransform as Pose, Material, SceneRenderer, SpriteInstanceId as Part, SpriteModelId,
};
use roxlap_scene::Grid;
use winit::keyboard::KeyCode;

const TRANSLUCENT: u8 = 3;
const BASE: i32 = 17;
const STONE: u32 = 0xed_c5_8b;
const RED: u32 = 0x9c_40_29;
const BONE: u32 = 0xff_eb_b7;

pub fn build(g: &mut Grid) {
    block(g, [-80, 1, 14], [80, 25, 16], BRASS);
    for x in -18..=-5 {
        let h = BASE + floor(x) * 4;
        block(
            g,
            [x * 4 - 2, 4, BASE],
            [x * 4 + 1, 22, h - 2],
            if x % 2 == 0 { RED } else { COPPER },
        );
        block(g, [x * 4 - 2, 3, h - 1], [x * 4 + 1, 23, h], BONE);
    }
    masonry(g);
    flue(g);
}

fn masonry(g: &mut Grid) {
    // Rear and side walls leave the front open to the viewer.
    for (lo, hi) in [(-74, 5), (50, 73)] {
        block(g, [lo, 3, BASE], [hi, 6, 56], TEAL);
        for h in (18..56).step_by(6) {
            block(g, [lo, 7, h], [hi, 7, h], 0x18_90_85);
        }
    }
    for (x, h) in [(-77, 99), (-46, 98), (6, 98), (48, 69), (76, 69)] {
        let low = if x == -46 { 49 } else { 17 };
        for y in [4, 21] {
            block(g, [x - 1, y, low], [x + 1, y + 2, h], BRASS);
            for z in (low..h).step_by(8) {
                block(g, [x - 2, y, z], [x + 2, y + 3, z + 1], GOLD);
            }
        }
    }
    for (lo, hi, h) in [(-80, 9, 97), (46, 79, 67)] {
        block(g, [lo, 1, h], [hi, 25, h + 2], IRON);
        block(g, [lo - 1, 0, h + 3], [hi + 1, 26, h + 4], BRASS);
        block(g, [lo, 0, h + 5], [hi, 24, h + 6], RED);
    }
    // Cold collector fins and the delivery nozzle above the cistern.
    for x in (-44..=-16).step_by(4) {
        block(g, [x, 6, 95], [x + 1, 19, 100], TEAL);
        block(g, [x, 18, 96], [x + 1, 21, 99], 0x77_ea_ee);
    }
    drum(g, (-68, 13), 4, 94, 105, COPPER);
    drum(g, (-68, 13), 5, 93, 95, GOLD);
    block(g, [-70, -7, 103], [-66, 13, 107], COPPER);
    block(g, [-70, -8, 17], [-66, -4, 105], COPPER);
    block(g, [-70, -8, 16], [68, -4, 20], COPPER);
    block(g, [66, -6, 16], [70, 9, 20], COPPER);
}

fn flue(g: &mut Grid) {
    // Bridge over the pressure channel. The blue strip in the opening is
    // drawn only when the corresponding cells really contain water.
    block(g, [6, 9, 17], [49, 10, 22], IRON);
    block(g, [6, 2, 22], [49, 24, 24], BRASS);
    for x in [9, 16, 39, 46] {
        block(g, [x, 9, 17], [x + 1, 17, 22], COPPER);
    }
    block(g, [13, 1, 25], [42, 23, 27], IRON);
    block(g, [18, 3, 28], [37, 6, 94], 0x99_70_60);
    for x in [14, 38] {
        for h in (28..93).step_by(6) {
            block(g, [x, 2, h], [x + 3, 23, h + 4], RED);
            block(g, [x, 2, h + 5], [x + 3, 23, h + 5], STONE);
        }
    }
    for h in [33, 75, 92] {
        block(g, [11, 0, h], [44, 23, h + 2], COPPER);
        block(g, [12, 24, h], [43, 24, h + 1], GOLD);
    }
    block(g, [17, 5, 28], [38, 20, 31], IRON);
}

struct Pool {
    model: SpriteModelId,
    live: Vec<Part>,
    used: usize,
}

impl Pool {
    fn new(r: &mut SceneRenderer, size: [u32; 3], color: u32) -> Self {
        Self {
            model: r.add_sprite_model(&model(size, |_, _, _| Some(color))),
            live: Vec::new(),
            used: 0,
        }
    }
    fn put(&mut self, r: &mut SceneRenderer, xf: Pose, alpha: u8) {
        if self.used == self.live.len() {
            let id = r.add_sprite_instance_posed(self.model, xf).unwrap();
            if alpha != 255 {
                r.set_sprite_instance_material(id, TRANSLUCENT);
            }
            self.live.push(id);
        } else {
            r.set_sprite_instance_transform(self.live[self.used], xf);
        }
        let id = self.live[self.used];
        if alpha != 255 {
            r.set_sprite_instance_alpha(id, alpha);
        }
        self.used += 1;
    }
    fn finish(&mut self, r: &mut SceneRenderer) {
        for id in self.live.drain(self.used..) {
            r.remove_sprite_instance(id);
        }
        self.used = 0;
    }
}

pub struct Works {
    pub bath: Bath,
    water: Pool,
    foam: Pool,
    mist: Pool,
    smoke: Pool,
    fire: Pool,
    sluice: Part,
    wheel: Part,
    damper: Part,
    drawn: Option<u64>,
}

fn slab(x: i32, y: i32, bottom: f32, height: f32) -> Pose {
    let mut xf = pose(
        (x * 4) as f32,
        (13 + 4 * y) as f32,
        BASE as f32 + bottom + height * 0.5,
        0.,
    );
    xf.forward[2] = height;
    xf
}

// Stretch a suspended partial layer into a drop with the same volume.
// Keep the footprint of a puddle or a full liquid column unchanged.
fn droplet(x: i32, y: i32, base: f32, height: f32) -> Pose {
    let span = (4. * height).sqrt();
    let width = (height / span).sqrt();
    let mut xf = slab(x, y, base + (4. - span) * 0.5, span);
    xf.right[0] = width;
    xf.up[1] = width;
    xf
}

impl Works {
    pub fn install(r: &mut SceneRenderer) -> Self {
        r.define_material(TRANSLUCENT, Material::alpha_blend(210));
        let door = model([2, 16, 36], |_, _, z| {
            Some(if z % 5 == 0 { GOLD } else { 0x9d_47_28 })
        });
        let handle = model([11, 3, 11], |x, _, z| {
            let rr = x * x + z * z;
            (rr <= 30 && (rr >= 17 || x == 0)).then_some(if rr < 17 { GOLD } else { RED })
        });
        Self {
            bath: Bath::default(),
            water: Pool::new(r, [4, 4, 1], 0x10_93_cd),
            foam: Pool::new(r, [4, 4, 1], 0x56_e5_ed),
            mist: Pool::new(r, [4, 10, 4], 0xe8_fc_ff),
            smoke: Pool::new(r, [4, 10, 4], 0x002a_2232),
            fire: Pool::new(r, [2, 5, 1], 0xff_92_17),
            sluice: spawn(r, &door, Pose::default()),
            wheel: spawn(r, &handle, Pose::default()),
            damper: spawn(
                r,
                &model([21, 14, 2], |_, _, _| Some(IRON)),
                Pose::default(),
            ),
            drawn: None,
        }
    }

    pub fn control(&mut self, key: KeyCode) {
        let b = &mut self.bath;
        match key {
            KeyCode::KeyG => b.toggle_gate(),
            KeyCode::KeyV => b.toggle_valve(),
            KeyCode::KeyF => b.toggle_flue(),
            KeyCode::KeyH => b.fire = !b.fire,
            KeyCode::KeyC => b.cool = !b.cool,
            KeyCode::KeyU => b.pump = !b.pump,
            _ => {}
        }
    }

    pub fn reset(&mut self) {
        self.bath = Bath::default();
        self.drawn = None;
    }

    pub fn update(&mut self, r: &mut SceneRenderer, t: f32) {
        let b = &self.bath;
        let mut door = pose(-46., 13., if b.gate() { 89. } else { 67. }, 0.);
        if b.gate() {
            door.forward[2] = 0.18;
        }
        r.set_sprite_instance_transform(self.sluice, door);
        let angle = if b.valve() {
            0.
        } else {
            std::f32::consts::FRAC_PI_2
        };
        r.set_sprite_instance_transform(self.wheel, pose(30., 25., 20., angle));
        r.set_sprite_instance_transform(
            self.damper,
            pose(28., if b.flue() { -4. } else { 13. }, 77., 0.),
        );
        if b.fire {
            for i in 0..9 {
                let h = 6. + 3. * (i as f32 * 3.7 + t * 12.).sin();
                let mut xf = pose((20 + 2 * i) as f32, 13., 32. + h / 2., 0.);
                xf.forward[2] = h;
                self.fire.put(r, xf, 255);
            }
        }
        self.fire.finish(r);
        if self.drawn != Some(b.revision) {
            self.drawn = Some(b.revision);
            self.rebuild(r);
        }
    }

    fn rebuild(&mut self, r: &mut SceneRenderer) {
        for x in -18..=18 {
            let mut gas = [0u32; TOP as usize];
            for y in -1..=1 {
                self.column(r, x, y, &mut gas);
            }
            let pool = if (5..=9).contains(&x) {
                &mut self.smoke
            } else {
                &mut self.mist
            };
            for (i, n) in gas.into_iter().enumerate() {
                if n > 64 {
                    let density = (n as f32 / (3 * FULL) as f32).sqrt();
                    let xf = pose((4 * x) as f32, 13., (BASE + 2) as f32 + 4. * i as f32, 0.);
                    pool.put(r, xf, (185. * density) as u8);
                }
            }
        }
        for pool in [
            &mut self.water,
            &mut self.foam,
            &mut self.mist,
            &mut self.smoke,
        ] {
            pool.finish(r);
        }
    }

    fn liquid(&mut self, r: &mut SceneRenderer, x: i32, y: i32, start: f32, end: f32) {
        let height = end - start;
        if start > (floor(x) * 4) as f32 && height < 4. {
            self.water.put(r, droplet(x, y, start, height), 195);
            return;
        }
        let cap = height.min(0.65);
        if height > cap {
            self.water.put(r, slab(x, y, start, height - cap), 158);
        }
        self.foam.put(r, slab(x, y, end - cap, cap), 255);
    }

    fn column(&mut self, r: &mut SceneRenderer, x: i32, y: i32, gas: &mut [u32]) {
        let mut start = 0.;
        let mut end = 0.;
        for h in 1..=TOP + 1 {
            let f = self.bath.world.sample(cell(x, y, h)).unwrap_or_default();
            if h <= TOP {
                gas[(h - 1) as usize] += f.steam + f.smoke;
            }
            let base = ((h - 1) * 4) as f32;
            if end > start && (f.water < 128 || end < base - 0.05) {
                self.liquid(r, x, y, start, end);
                start = base;
                end = base;
            }
            if f.water >= 128 {
                if start == end {
                    start = base;
                }
                end = base + 4. * f.water as f32 / FULL as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn falling_condensate_fits_inside_the_cell_at_its_original_volume() {
        for height in [4. * 128. / FULL as f32, 0.1, 0.75, 2., 3.9] {
            let xf = droplet(-7, 0, 40., height);
            let span = xf.forward[2];
            assert!(span > height && span <= 4.);
            assert!(xf.right[0] < 1. && xf.up[1] < 1.);
            assert!((xf.right[0] * xf.up[1] * span - height).abs() < 1e-5);
        }
    }
}
