//! Cutaway masonry and reusable sprites for the hydraulic experiment.
mod history;
use super::{
    bath::{Bath, TOP, cell, floor},
    hall::{BRASS, COPPER, GOLD, IRON, TEAL, block, drum},
    parts::{model, pose, spawn},
    pool::Pool,
};
use roxlap_fluids::flow::FULL;
use roxlap_render::{DynSpriteTransform as Pose, SceneRenderer, SpriteInstanceId as Part};
use roxlap_scene::Grid;
use std::time::{Duration, Instant};
use winit::keyboard::KeyCode;

const WATER: u8 = 3;
const STEAM: u8 = 4;
const SMOKE: u8 = 5;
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

pub struct Works {
    pub bath: Bath,
    water: Pool,
    foam: Pool,
    mist: Pool,
    smoke: Pool,
    fire: Pool,
    plates: Pool,
    notice: Option<(Instant, &'static str)>,
    sluice: Part,
    wheel: Part,
    damper: Part,
    history: history::History,
    drawn: Option<(u64, Option<u64>)>,
}

fn slab(x: i32, y: i32, bottom: f32, height: f32) -> Pose {
    let mut xf = pose(
        (x * 4) as f32,
        (13 + 4 * y) as f32,
        BASE as f32 + bottom + height * 0.5,
        0.,
    );
    xf.right[0] = 4.;
    xf.up[1] = 4.;
    xf.forward[2] = height;
    xf
}

// Stretch a suspended partial layer into a drop with the same volume.
// Keep the footprint of a puddle or a full liquid column unchanged.
fn droplet(x: i32, y: i32, base: f32, height: f32) -> Pose {
    let span = (4. * height).sqrt();
    let width = 4. * (height / span).sqrt();
    let mut xf = slab(x, y, base + (4. - span) * 0.5, span);
    xf.right[0] = width;
    xf.up[1] = width;
    xf
}

fn gas(r: &mut SceneRenderer, pool: &mut Pool, x: i32, y: i32, base: f32, amount: u32) {
    if amount > 16 {
        let opacity = 255. * (amount as f32 / FULL as f32).sqrt();
        pool.put(r, slab(x, y, base, 4.), opacity as u8);
    }
}

// The front edge of the stove fades as the charge is spent. The fins
// change from turquoise to amber as their latent heat capacity runs out.
fn indicators(r: &mut SceneRenderer, parts: &mut Pool, b: &Bath) {
    use roxlap_render::Rgb;
    let heat = ((b.hot.temperature_c() - 100.) / 120.).clamp(0., 1.);
    let warm = ((b.roof.temperature_c() - 20.) / 70.).clamp(0., 1.);
    if b.burning() {
        let mut edge = pose(-60., 24., 47., 0.);
        edge.right[0] = 27.;
        edge.forward[2] = 2.;
        let id = parts.put(r, edge, 255);
        r.set_sprite_instance_tint(id, Rgb(0x00ff_0016 | (((60. + 130. * heat) as u32) << 8)));
    }
    if b.cool {
        let red = (50. + 205. * warm) as u32;
        let blue = (250. - 190. * warm) as u32;
        let tint = Rgb((red << 16) | 0x00_bf_00 | blue);
        for x in (-44..=-16).step_by(4) {
            let mut fin = pose(x as f32 + 1., 25., 97., 0.);
            fin.right[0] = 2.;
            fin.forward[2] = 5.;
            let id = parts.put(r, fin, 255);
            r.set_sprite_instance_tint(id, tint);
        }
    }
    parts.finish(r);
}

impl Works {
    pub fn install(r: &mut SceneRenderer) -> Self {
        let door = model([2, 16, 36], |_, _, z| {
            Some(if z % 5 == 0 { GOLD } else { 0x9d_47_28 })
        });
        let handle = model([11, 3, 11], |x, _, z| {
            let rr = x * x + z * z;
            (rr <= 30 && (rr >= 17 || x == 0)).then_some(if rr < 17 { GOLD } else { RED })
        });
        Self {
            bath: Bath::default(),
            water: Pool::medium(r, 0x08_8c_c6, WATER, 48),
            foam: Pool::new(r, [1; 3], 0x56_e5_ed),
            mist: Pool::medium(r, 0xe8_fc_ff, STEAM, 72),
            smoke: Pool::medium(r, 0x002a_2232, SMOKE, 106),
            notice: None,
            plates: Pool::new(r, [1; 3], 0xff_ff_ff),
            fire: Pool::new(r, [2, 5, 1], 0xff_92_17),
            sluice: spawn(r, &door, Pose::default()),
            wheel: spawn(r, &handle, Pose::default()),
            damper: spawn(
                r,
                &model([21, 14, 2], |_, _, _| Some(IRON)),
                Pose::default(),
            ),
            history: history::History::default(),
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

    pub fn checkpoint(&mut self, load: bool) -> bool {
        let path = super::save_path("ROXLAP_THERMAE_SAVE", "thermae.rxf");
        let result = if load {
            Bath::load(&path).map(|bath| {
                self.history = history::History::restored(&bath);
                self.bath = bath;
                self.drawn = None;
                "Loaded"
            })
        } else {
            self.bath.save(&path).map(|()| "Saved")
        };
        let restored = load && result.is_ok();
        let status = result.unwrap_or_else(|error| {
            eprintln!("Thermae {} — {error}", path.display());
            if load { "Load failed" } else { "Save failed" }
        });
        self.notice = Some((Instant::now(), status));
        restored
    }
    pub fn notice(&self) -> Option<&'static str> {
        self.notice
            .filter(|(t, _)| t.elapsed() < Duration::from_secs(3))
            .map(|(_, text)| text)
    }
    pub fn reset(&mut self) {
        self.notice = None;
        self.bath = Bath::default();
        self.history = history::History::default();
        self.drawn = None;
    }

    pub fn tick(&mut self) {
        self.history.capture(&self.bath);
        self.bath.tick();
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
        if b.burning() {
            for i in 0..9 {
                let h = 6. + 3. * (i as f32 * 3.7 + t * 12.).sin();
                let mut xf = pose((20 + 2 * i) as f32, 13., 32. + h / 2., 0.);
                xf.forward[2] = h;
                self.fire.put(r, xf, 255);
            }
        }
        self.fire.finish(r);
        indicators(r, &mut self.plates, b);
        let revisions = (b.revision, self.history.revision);
        if self.drawn != Some(revisions) {
            self.drawn = Some(revisions);
            self.rebuild(r);
        }
    }

    fn rebuild(&mut self, r: &mut SceneRenderer) {
        for x in -18..=18 {
            for y in -1..=1 {
                self.column(r, x, y);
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
        let cap = height.min(0.35);
        if height > cap {
            self.water.put(r, slab(x, y, start, height - cap), 194);
        }
        self.foam.put(r, slab(x, y, end - cap, cap), 255);
    }

    fn column(&mut self, r: &mut SceneRenderer, x: i32, y: i32) {
        let column = self.history.column(&self.bath, x, y);
        for (i, layer) in column.iter().enumerate() {
            let base = i as f32 * 4.;
            gas(r, &mut self.mist, x, y, base, layer.steam);
            gas(r, &mut self.smoke, x, y, base, layer.smoke);
            if layer.water > 0 {
                let height = 4. * layer.water as f32 / FULL as f32;
                self.liquid(r, x, y, base, base + height);
            }
        }
    }
}

// Boiling leaves traces of gas between wet layers. Sum the actual water
// before drawing the free surface. A dry gap still separates falling drops.
pub(super) fn water_spans(
    column: &[u32],
    scale: f32,
    minimum: u32,
    mut emit: impl FnMut(f32, f32),
) {
    wet_runs(column, minimum, |bottom, volume| {
        let start = bottom as f32 * scale;
        emit(start, start + scale * volume as f32 / FULL as f32);
    });
}

fn wet_runs(column: &[u32], minimum: u32, mut emit: impl FnMut(usize, u32)) {
    let wet = |n: u32| n >= minimum;
    let mut bottom = 0;
    for run in column.chunk_by(|&a, &b| wet(a) == wet(b)) {
        if wet(run[0]) {
            emit(bottom, run.iter().sum());
        }
        bottom += run.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_free_surface_per_wet_run_even_during_boiling() {
        let mut bath = Bath {
            fire: true,
            ..Bath::default()
        };
        for _ in 0..90 {
            bath.tick();
        }
        let water: Vec<_> = (1..=TOP)
            .map(|h| bath.world.sample(cell(-17, 0, h)).unwrap_or_default().water)
            .collect();
        let mut spans = Vec::new();
        water_spans(&water, 4., 128, |a, b| spans.push((a, b)));
        assert_eq!(spans, [(32., 32. + bath.level(-17) as f32 * 4.)]);
        spans.clear();
        water_spans(&[FULL / 2, FULL, 0, FULL / 4], 4., 128, |a, b| {
            spans.push((a, b));
        });
        assert_eq!(spans, [(0., 6.), (12., 13.)]);
        spans.clear();
        water_spans(&[127, 128, 128, 0], 4., 128, |a, b| spans.push((a, b)));
        assert_eq!(spans, [(4., 4. + 1. / 64.)]);
    }

    #[test]
    fn neighbouring_parcels_touch_and_share_one_world_scale() {
        let a = slab(-2, 0, 3., 15.);
        let b = slab(-1, 1, 18., 2.);
        assert_eq!(a.right[0], b.pos[0] - a.pos[0]);
        assert_eq!(b.up[1], b.pos[1] - a.pos[1]);
        assert_eq!(a.pos[2] - a.forward[2] / 2., b.pos[2] + b.forward[2] / 2.);
    }

    #[test]
    fn falling_condensate_fits_inside_the_cell_at_its_original_volume() {
        for height in [4. * 128. / FULL as f32, 0.1, 0.75, 2., 3.9] {
            let xf = droplet(-7, 0, 40., height);
            assert_eq!(xf.pos, pose(-28., 13., (BASE + 42) as f32, 0.).pos);
            let span = xf.forward[2];
            assert!(span > height && span <= 4.);
            assert!(xf.right[0] < 4. && xf.up[1] < 4.);
            assert!((xf.right[0] * xf.up[1] * span - 16. * height).abs() < 1e-5);
        }
    }
}
