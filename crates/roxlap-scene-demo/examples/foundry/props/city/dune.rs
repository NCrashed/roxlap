//! Tanit. The drift owns all loose material. Its second voxel grid is
//! derived and can be rebuilt after loading just the town and the stock.
mod dust;
mod layout;
mod loads;
mod sand;
#[cfg(test)]
mod tests;

use super::{City, Reader, STREAM, Works, Writer, flood::BED, people::People};
use crate::{
    props::cascade::Cut,
    sound::city::{Cue, Effect},
};
use dust::Veil;
use glam::DVec3;
use layout::SITES;
use roxlap_fluids::granular::FULL;
use roxlap_physics::{PhysicsWorld, TerrainChipping, WaterColumn};
use roxlap_scene::{GridId, GridTransform, Scene, VoxelHit};
use roxlap_scene_demo::sand::Surface;
use sand::Field;
use std::io;

const LO: [i32; 2] = [-40, -28];
const SIZE: [u16; 2] = [152, 56];
const PITCH: i32 = 8;

pub(crate) fn build() -> io::Result<(Scene, TerrainChipping, Works)> {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let mut cols = layout::desert();
    let mut chips = super::stone_and_soil(grid);
    super::raise_town(grid, &mut chips, &mut cols, &SITES);
    cols.reverse();
    scene.grid_mut(grid).unwrap().set_columns(&cols);
    let mut works = Works {
        secondary: Some(0),
        ..Works::default()
    };
    if !std::env::args().any(|a| a == "--no-rubble") {
        works.enable_rubble_in(
            &mut scene,
            grid,
            ([-3, -2, 0], [6, 4, 1]),
            layout::ground,
            STREAM,
        )?;
    }
    Ok((scene, chips, works))
}

pub(crate) fn spawn() -> (DVec3, f64, f64) {
    for s in std::env::args() {
        match s.as_str() {
            "--dune-crest" => return (DVec3::new(538., 0., -50.), std::f64::consts::PI, 0.28),
            "--dune-street" => return (DVec3::new(-100., -6., 162.), 0., -0.09),
            "--dune-court" => return (DVec3::new(-56., -69., 162.), 0.69, -0.13),
            _ => {}
        }
    }
    (DVec3::new(-289., -232., 21.), 0.53, 0.30)
}

pub(crate) fn camera(i: usize) -> roxlap_core::Camera {
    let glide = |start, duration| roxlap_render::tour::ease(i as f64, start, duration);
    let (eye, yaw, pitch) = match i {
        0..=77 => {
            let t = glide(0., 77.);
            (
                [-289. + 89. * t, -232. + 66. * t, 7. - 95. * t],
                0.53,
                0.30 + 0.18 * t,
            )
        }
        78..=131 => {
            let t = glide(78., 53.);
            (
                [520. - 102. * t, -8. + 46. * t, -100. + 55. * t],
                3.1 + 0.15 * t,
                0.39 + 0.18 * t,
            )
        }
        132..=194 => {
            let t = glide(132., 62.);
            ([129. - 40. * t, 0., 147. - 72. * t], 0., -0.18 + 0.49 * t)
        }
        195..=265 => {
            let t = glide(195., 70.);
            (
                [-100. + 45. * t, -5., 139. - 115. * t],
                0.09,
                0.04 + 0.40 * t,
            )
        }
        _ => {
            let t = glide(266., 213.);
            (
                [-292. + 260. * t, -260. - 66. * t, -74. - 99. * t],
                0.84 + 0.67 * t,
                0.54 + 0.24 * t,
            )
        }
    };
    roxlap_core::Camera::from_yaw_pitch(eye, yaw, pitch)
}

pub(crate) struct Basin {
    surface: Surface,
    field: Field,
    pending: bool,
    veil: Veil,
}

impl City {
    pub(crate) fn tanit(
        scene: &mut Scene,
        previous: Option<(Surface, &mut Reader)>,
    ) -> io::Result<Self> {
        let mut city = Self::district(scene, &SITES, super::seam, 1)?;
        city.include(scene, &SITES)?;
        let (mut surface, saved) = if let Some((s, input)) = previous {
            (s, Some((input.read()?, input.read()?)))
        } else {
            (
                Surface::new(scene, LO, SIZE, BED, PITCH).with_motion(scene),
                None,
            )
        };
        let g = scene.grid(city.grid).unwrap();
        city.people = People::port(g);
        let field = Field::new(g, saved)?;
        surface.sync(scene, &field.sand);
        city.dune = Some(Box::new(Basin {
            surface,
            field,
            pending: false,
            veil: Veil::default(),
        }));
        Ok(city)
    }

    pub(crate) fn load_tanit(&mut self, scene: &mut Scene, input: &mut Reader) -> io::Result<()> {
        let previous = self.dune.take().unwrap();
        *self = Self::tanit(scene, Some((previous.surface, input)))?;
        self.restore_district(input)?;
        self.people.restore_port(input, 5)
    }
}

impl Basin {
    pub(crate) fn owns(&self, id: GridId) -> bool {
        self.surface.id == id
    }

    pub(crate) fn draw(&self, frame: &mut crate::props::Drawing) {
        frame.sand = Some((
            self.surface.spray().clone(),
            (self.field.storm.clock % 2) as f32,
        ));
        frame.dust.extend(
            self.veil
                .draw(self.field.storm.clock)
                .map(|(xf, rgb, a)| (xf, rgb, a, 2)),
        );
    }
    pub(super) fn save(&self, out: &mut Writer) -> io::Result<()> {
        out.write(&self.field.storm)?;
        out.write(&self.field.sand.snapshot())
    }

    pub(super) fn title(&self) -> String {
        let s = &self.field.storm;
        let wind = if s.left == 0 {
            "calm"
        } else if s.wind < 0 {
            "west"
        } else {
            "east"
        };
        format!(
            "Tanit    {wind}  {:.1}s    market {:.1}m    scoop {:.1}/4",
            f64::from(s.left) / 10.,
            self.field.depth(0, 0) / crate::play::SCALE,
            f64::from(s.carried) / f64::from(FULL)
        )
    }

    pub(crate) fn cut(&mut self, cut: Cut) {
        let s = &mut self.field.storm;
        match cut {
            Cut::Collapse => s.toggle(),
            Cut::Column => s.wind = -s.wind,
            Cut::Gate => self.pending = true,
            Cut::Brackets => {}
        }
    }

    pub(crate) fn edit(&mut self, scene: &mut Scene, id: GridId, hit: VoxelHit, add: bool) -> bool {
        if !self.owns(id) && !add {
            return false;
        }
        let transform = scene.grid(id).unwrap().transform;
        let at = transform.origin
            + transform.rotation
                * ((hit.cell.as_dvec3() + DVec3::splat(0.5)) * transform.voxel_world_size);
        let mut p = sand::cell(at);
        if add {
            let normal = hit.normal.to_array();
            for i in 0..3 {
                p[i] += normal[i];
            }
        }
        let changed = self.field.transfer(p, add);
        if changed {
            self.surface.edit(scene, &self.field.sand);
        }
        changed
    }

    fn gate(&mut self, world: &mut PhysicsWorld, scene: &mut Scene, id: GridId) {
        if !std::mem::take(&mut self.pending) || self.field.storm.open {
            return;
        }
        let mut cut = Vec::new();
        for y in -20..=20 {
            for x in -3..=3 {
                for h in 1..layout::arch(y) {
                    cut.push(SITES[0].at(x, y, h));
                }
            }
        }
        world.carve_cells(scene, id, &cut, |_| crate::architecture::paint(0xdf_99_65));
        self.field.storm.open = true;
    }

    fn hazard(&self, p: DVec3) -> Option<WaterColumn> {
        let [x, y, _] = sand::cell(p);
        let depth = self.field.depth(x, y);
        let s = self.field.storm;
        let speed = if s.left > 0 {
            f64::from(s.wind) * 18.
        } else {
            0.
        };
        (depth > 0.)
            .then(|| WaterColumn::new(f64::from(BED) - depth, f64::from(BED), DVec3::X * speed))
    }

    pub(super) fn advance(
        &mut self,
        scene: &mut Scene,
        id: GridId,
        people: &mut People,
        out: &mut Vec<Cue>,
        world: &mut PhysicsWorld,
    ) {
        self.gate(world, scene, id);
        let publish = self.field.advance(scene.grid(id).unwrap());
        if self.field.storm.clock.is_multiple_of(2) {
            self.surface
                .step(scene, &self.field.sand, &self.field.transfers, publish);
        }
        if publish {
            let s = self.field.storm;
            self.veil.step(
                s.clock,
                if self.field.moved > 0 { s.wind } else { 0 },
                &self.surface.lifted,
            );
            if self.field.moved > 0
                && self.field.storm.clock.is_multiple_of(48)
                && let Some(at) = self.surface.lifted.get(self.surface.lifted.len() / 2)
            {
                out.push(Cue::new(
                    Effect::Ash,
                    DVec3::from_array(at.map(f64::from)),
                    0.46,
                ));
            }
        } else if self.field.moved == 0 {
            self.veil.step(self.field.storm.clock, 0, &[]);
        }
        people.advance_dune(scene, id, |p| self.hazard(p), out);
    }
}
