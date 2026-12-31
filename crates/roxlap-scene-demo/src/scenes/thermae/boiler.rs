//! Continuous boiler equipment on the atmospheric beam bench.
mod plume;
use super::{
    beam,
    hall::{BRASS, COPPER, FLOOR, GOLD, IRON, TEAL, block, drum},
    parts::{model, pose, spawn},
    pool::Pool,
};
pub(super) use plume::Exhaust;
use roxlap_fluids::SteamSupply;
use roxlap_render::{DensityField, Feature, SceneRenderer, SpriteInstanceId as Part};
use roxlap_scene::Grid;
use std::f32::consts::FRAC_PI_2;

pub(super) fn control(supply: &mut SteamSupply, key: winit::keyboard::KeyCode) {
    use winit::keyboard::KeyCode;
    match key {
        KeyCode::KeyU => supply.feed_open = !supply.feed_open,
        KeyCode::KeyV => supply.valve_open = !supply.valve_open,
        KeyCode::KeyX => supply.ruptured = !supply.ruptured,
        _ => {}
    }
}

pub(super) fn build(g: &mut Grid) {
    beam::build(g);
    // The automatic feed climbs the outside of the copper shell.
    block(g, [-86, 11, 14], [-83, 15, 51], TEAL);
    block(g, [-84, 11, 47], [-79, 15, 51], TEAL);
    for h in [17, 32, 45] {
        drum(g, (-84, 13), 3, h, h + 2, BRASS);
    }
    for (r, lo, hi, rgb) in [(4, 74, 75, BRASS), (2, 76, 78, IRON), (3, 79, 79, GOLD)] {
        drum(g, (-69, 13), r, lo, hi, rgb);
    }
    block(g, [-57, 14, 43], [-53, 18, 47], IRON);
    for h in [41, 48] {
        drum(g, (-55, 13), 4, h, h + 1, BRASS);
    }
}

pub(super) struct Fittings {
    main: Part,
    feed: Part,
    relief: Part,
    patch: Part,
    cloud: plume::Cloud,
    fog: Pool,
}

impl Fittings {
    pub fn install(r: &mut SceneRenderer) -> Self {
        let handle = model([11, 3, 11], |x, y, z| match x * x + z * z {
            0..=4 => Some(GOLD),
            5..=15 if y == 0 && z == 0 => Some(IRON),
            16..=27 => Some(0xc8_3c_28),
            _ => None,
        });
        let cap = model([7, 3, 7], |x, _, z| (x * x + z * z <= 12).then_some(COPPER));
        let plug = model([7, 7, 3], |x, y, _| (x * x + y * y <= 10).then_some(BRASS));
        Self {
            main: spawn(r, &handle, pose(-55., 18., 65., 0.)),
            feed: spawn(r, &handle, pose(-84., 18., 33., 0.)),
            patch: spawn(r, &cap, pose(-55., 19., 45., 0.)),
            relief: spawn(r, &plug, pose(-69., 13., 81., 0.)),
            cloud: plume::Cloud::default(),
            fog: Pool::medium(r, 0xd3_ef_ff, 7, 46),
        }
    }

    pub fn update(&mut self, r: &mut SceneRenderer, drum: &SteamSupply, history: &Exhaust) {
        let angle = |open| if open { 0. } else { FRAC_PI_2 };
        let lift = if drum.last().relief_kg > 0. { 3. } else { 0. };
        let patch = if drum.ruptured { 39. } else { 45. };
        for (part, xf) in [
            (self.main, pose(-55., 18., 65., angle(drum.valve_open))),
            (self.feed, pose(-84., 18., 33., angle(drum.feed_open))),
            (self.patch, pose(-55., 19., patch, 0.)),
            (self.relief, pose(-69., 13., 81. + lift, 0.)),
        ] {
            r.set_sprite_instance_transform(part, xf);
        }
        if r.supports(Feature::DensityField) && r.set_density_field(self.cloud.field(history)) {
            return;
        }
        for puff in history.puffs().step_by(2) {
            let [x, y, h] = puff.center;
            let mut m = pose(x, y, h, 0.);
            let width = 1.5 * puff.radius;
            m.right[0] = width;
            m.up[1] = width;
            m.forward[2] = width;
            self.fog.put(r, m, (puff.opacity * 255.) as u8);
        }
        self.fog.finish(r);
    }
}

impl plume::Cloud {
    fn field(&mut self, history: &Exhaust) -> Option<DensityField<'_>> {
        use plume::{CORNER, SIZE, STEP};
        // With no visible discharge, clear the renderer instead of marching
        // through a transparent volume on every frame of the cold start.
        history.puffs().next()?;
        self.fill(history);
        Some(DensityField {
            origin: [CORNER[0], CORNER[1], FLOOR as f32 - CORNER[2]],
            cell_size: STEP,
            dimensions: SIZE,
            voxels: &self.cells,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_fluids::SteamFlow;

    #[test]
    fn idle_or_repaired_pipe_does_not_keep_an_empty_gpu_volume() {
        let mut gas = plume::Cloud::default();
        let mut history = Exhaust::default();
        assert!(gas.field(&history).is_none());
        history.push(SteamFlow {
            leak_kg: 0.00001,
            ..Default::default()
        });
        let field = gas.field(&history).unwrap();
        assert!(field.voxels.iter().any(|cell| cell[3] > 0));
        for _ in 0..120 {
            history.push(SteamFlow::default());
        }
        assert!(gas.field(&history).is_none());
    }
}
