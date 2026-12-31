//! Kallipolis. The city owns the wet loads, the ordinary district solver
//! still decides which masonry gives way and how the released pieces split.
mod layout;
mod river;
mod surface;
#[cfg(test)]
mod tests;

use super::{City, Reader, STREAM, Works, Writer};
use crate::props::cascade::Cut;
use glam::{DVec3, IVec3};
use layout::SITES;
use river::Water;
use roxlap_physics::{Anchor, PhysicsWorld, TerrainChipping, TerrainLoad};
use roxlap_scene::{GridTransform, Scene};
use std::{io, sync::Arc};
pub(crate) use surface::{Sheet, View};

pub(super) const BED: i32 = 176;
const WEST: i32 = -288;
const SOUTH: i32 = -192;
const DX: i32 = 8;
const SIZE: [usize; 2] = [64, 48];
const GRAVITY: f64 = 157.;
const AREA: f64 = 244. * 384.;
const LAKE: f64 = 120. * AREA;
const TANK: f64 = 41. * 41. * 18.;
const TROUGH: f64 = 211. * 12. * 8.;
const INITIAL: f64 = LAKE + 2. * (TANK + TROUGH);
const BRANCH: [i32; 2] = [-88, 88];

pub(crate) fn build() -> io::Result<(Scene, TerrainChipping, Works)> {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let mut cols = layout::shore();
    let mut chips = super::stone_and_soil(grid);
    super::raise_town(grid, &mut chips, &mut cols, &SITES);
    cols.reverse();
    scene.grid_mut(grid).unwrap().set_columns(&cols);
    let mut works = Works {
        secondary: Some(0),
        // Deep water keeps distant debris moving. Retain the occupied
        // shape for buoyancy and use two contact boxes beyond the player.
        far_boxes: std::num::NonZeroUsize::new(2),
        ..Default::default()
    };
    if !std::env::args().any(|a| a == "--no-rubble") {
        works.enable_rubble_in(
            &mut scene,
            grid,
            ([-2, -2, 0], [5, 4, 1]),
            layout::ground,
            STREAM,
        )?;
    }
    Ok((scene, chips, works))
}

pub(crate) struct Port {
    pub town: City,
    water: Water,
    sheet: Arc<Sheet>,
    requests: Vec<Cut>,
    next_rush: u64,
}

impl Port {
    pub fn new(scene: &Scene) -> io::Result<Self> {
        Self::with_water(scene, None)
    }

    fn with_water(scene: &Scene, saved: Option<Water>) -> io::Result<Self> {
        // Flood debris stays mobile for much longer than dry stone. Keep
        // connected slabs together until a secondary impact splits them.
        let mut town = City::district(
            scene,
            &SITES,
            |p| super::seam(p.div_euclid(IVec3::splat(2))),
            1,
        )?;
        town.include(scene, &SITES)?;
        let g = scene.grid(town.grid).unwrap();
        town.people = super::people::People::port(g);
        let water = if let Some(mut water) = saved {
            water.restore(g)?;
            water
        } else {
            Water::new(g)
        };
        Ok(Self {
            town,
            sheet: Arc::new(Sheet::new(&water)),
            water,
            requests: Vec::new(),
            next_rush: 0,
        })
    }

    pub fn sheet(&self) -> Arc<Sheet> {
        self.sheet.clone()
    }

    pub fn sample(&self, p: DVec3) -> Option<roxlap_physics::WaterColumn> {
        // The reservoir is separate from the street samples used by
        // pedestrian warnings. A closed dam must hide it from the crowd.
        if (236. ..480.).contains(&p.x) && (-192. ..192.).contains(&p.y) && self.water.lake > 0. {
            return Some(roxlap_physics::WaterColumn::new(
                self.water.level(),
                f64::from(BED),
                DVec3::ZERO,
            ));
        }
        if (219. ..236.).contains(&p.x)
            && let Some(opening) = self.water.through_gate(p)
        {
            return Some(opening);
        }
        self.water.sample(p)
    }

    pub fn title(&self) -> String {
        format!(
            "Kallipolis   Lake {:.0}%   Outflow {:.1} m³/s   {} sites hit   {} pending",
            self.water.lake / LAKE * 100.,
            self.water.discharge / 4096.,
            self.water.hits.count_ones(),
            self.town.pending
        )
    }

    pub fn anchors(&self, world: &PhysicsWorld, works: &Works, anchors: &mut Vec<Anchor>) {
        self.town.anchors(anchors);
        for p in &works.props {
            if p.kind == super::Kind::CARGO
                && !p.fragment
                && let Some(body) = world.body(p.id)
            {
                anchors.push(Anchor {
                    center: body.position,
                    radius: 28.,
                });
            }
        }
    }

    pub fn cut(&mut self, cut: Cut) {
        if !self.requests.contains(&cut) {
            self.requests.push(cut);
        }
    }

    // Blow out only the core of the headwall. The cap, buttresses and side
    // masonry are still registered structures with live supports.
    fn breach(&mut self, scene: &mut Scene) {
        let g = scene.grid_mut(self.town.grid).unwrap();
        for (z, y, top) in [(62, 59, 95), (96, 54, 132), (133, 47, 172)] {
            g.set_rect(IVec3::new(219, -y, z), IVec3::new(239, y, top), None);
        }
        self.town.district.wake(self.town.buildings[0]);
        self.town
            .sounds
            .push(crate::sound::city::Cue::collapse(DVec3::new(
                223., 0., 115.,
            )));
    }

    pub fn commands(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        chips: &TerrainChipping,
        blast: Option<roxlap_core::Camera>,
    ) {
        if self.town.sounds.len() >= 32 {
            self.town.sounds.clear();
        }
        let target = blast.and_then(|cam| self.town.target(scene, cam));
        for request in std::mem::take(&mut self.requests) {
            match request {
                Cut::Collapse => self.breach(scene),
                Cut::Column => self.town.undermine(world, scene, &chips.materials, 3),
                Cut::Gate => self.town.undermine(world, scene, &chips.materials, 4),
                Cut::Brackets => {}
            }
        }
        if let Some(i) = target {
            self.town.undermine(world, scene, &chips.materials, i);
        }
    }

    fn sound(&mut self) {
        use crate::sound::city::{Cue, Effect};
        if self.water.clock < self.next_rush {
            return;
        }
        let main = self
            .water
            .jets
            .first()
            .map(|j| (IVec3::new(190, j.y, 138), self.water.discharge));
        let source = self
            .water
            .falls
            .iter()
            .copied()
            .chain(main)
            .max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((at, rate)) = source {
            let gain = (rate as f32 / 700_000.).sqrt().clamp(0.05, 0.85);
            self.town
                .sounds
                .push(Cue::new(Effect::Torrent, at.as_dvec3(), gain));
            self.next_rush = self.water.clock + 60;
        }
    }

    pub fn step(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        works: &mut Works,
        chips: &TerrainChipping,
        focus: Anchor,
        loads: &[TerrainLoad],
    ) -> io::Result<()> {
        self.water.clock += 1;
        if self.water.clock.is_multiple_of(2) {
            let g = scene.grid(self.town.grid).unwrap();
            if self.water.tick(g) {
                self.water.pressure(&mut self.town)?;
                self.sound();
                self.sheet = Arc::new(Sheet::new(&self.water));
            }
        }
        self.town.people.advance_port(
            scene,
            self.town.grid,
            |at| self.water.sample(at),
            &mut self.town.sounds,
        );
        self.town.step(world, scene, works, chips, focus, loads)
    }

    pub fn save(&self, out: &mut Writer) -> io::Result<()> {
        self.save_environment(out)?;
        self.town.people.save_port(out)
    }

    // Version 3 ends here. Append new records after this common prefix.
    fn save_environment(&self, out: &mut Writer) -> io::Result<()> {
        out.write(&self.water)?;
        out.write(&self.town.settling)?;
        out.write(&self.town.shock)?;
        self.town.district.save_damage(out)?;
        for &id in &self.town.buildings {
            out.write(&self.town.district.pending_forces(id))?;
        }
        Ok(())
    }

    pub fn load(scene: &Scene, input: &mut Reader, version: u32) -> io::Result<Self> {
        let mut p = Self::with_water(scene, Some(input.read()?))?;
        p.town.settling = input.read()?;
        p.town.shock = input.read()?;
        p.town.district.load_damage(input)?;
        p.town.restore_forces(input)?;
        if version >= 4 {
            p.town.people.restore_port(input, version)?;
        }
        Ok(p)
    }
}
