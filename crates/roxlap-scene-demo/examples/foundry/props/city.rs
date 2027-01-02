//! An island town. Buildings share one editable grid, never a global support graph.
mod arena;
pub(crate) mod dune;
pub(crate) mod flood;
pub(crate) use arena::{festival_camera, tour_camera};
mod buildings;
mod coast;
mod contacts;
mod country;
pub(crate) mod eruption;
use eruption::{END, VENT, arrival};
pub(crate) mod people;
mod plan;
mod pressure;
mod sea;
mod sky;
mod trees;
pub(crate) use country::height;
pub(crate) use sea::Sea;
pub(crate) use sky::{ash_sky, desert, panorama};
pub(crate) use trees::FALL_TICKS;

use super::{
    Kind, Works,
    cascade::Crushing,
    stonework::{CERAMIC, GLASS, GRANITE, SANDSTONE, SOIL, TIMBER},
};
use crate::{
    architecture::paint,
    edit::{DEBRIS_KG_PER_CELL, PIVOT, Volume},
};
use glam::IVec3;
use plan::{Design, Mason, OLD_TOWN, PLOTS};
use roxlap_core::Camera;
use roxlap_physics::{
    Anchor, Destruction, DestructionBudget, Fallen, MasonryMaterial, PhysicsWorld, StructureConfig,
    StructureId, TerrainChipping, TerrainLoad, TerrainMaterials,
    checkpoint::{Reader, Writer},
};
use roxlap_scene::{GridId, GridTransform, Scene};
use std::{fmt::Write, io};

// From the overlook the waterfront is still visible after its temporary
// physics anchor expires. Keep that sightline warm without simulating it.
pub(crate) const STREAM: roxlap_physics::DebrisConfig = roxlap_physics::DebrisConfig {
    prefetch: 13. * crate::play::SCALE,
    retain: 16. * crate::play::SCALE,
    ..crate::play::DEBRIS_STREAM
};

fn stone_and_soil(grid: GridId) -> TerrainChipping {
    let mut chips = TerrainChipping::default();
    chips.limits.loose = 0;
    chips.materials.set_default(grid, SOIL);
    super::interiors::configure(&mut chips.materials, 0xdf_b5_7e, 0xda_c6_a5);
    chips.materials.set_interior(
        SOIL,
        roxlap_scene::Texture3D::from_fn(super::interiors::soil),
    );
    chips.materials.set_interior(CERAMIC, paint(0xcc_68_3c));
    chips.materials.set_interior(GLASS, paint(0x7d_dc_cf));
    chips
}

fn raise_town(
    grid: GridId,
    chips: &mut TerrainChipping,
    cols: &mut Vec<roxlap_scene::ColumnSpan>,
    plots: &[plan::Plot],
) {
    for &plot in plots {
        let [lo, hi] = plot.bounds();
        let material = if matches!(plot.design, Design::Dam) {
            GRANITE
        } else {
            SANDSTONE
        };
        chips.materials.paint(grid, lo, hi, material);
        if matches!(plot.design, Design::Temple | Design::Shrine) {
            chips
                .materials
                .paint(grid, lo.with_z(hi.z - 6), hi, GRANITE);
        }
        Mason {
            plot,
            cols,
            materials: Some((grid, &mut chips.materials)),
        }
        .build();
    }
}

pub(crate) fn build() -> io::Result<(Scene, TerrainChipping, Works)> {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let mut cols = coast::landscape(false);
    eruption::island(&mut cols);
    let mut chips = stone_and_soil(grid);
    eruption::cone_interior(grid, &mut chips.materials);
    trees::interiors(grid, &mut chips.materials);
    raise_town(grid, &mut chips, &mut cols, &PLOTS);
    // set_columns assigns the first colour at each occupied cell.
    cols.reverse();
    scene.grid_mut(grid).unwrap().set_columns(&cols);
    let mut works = Works {
        secondary: Some(0),
        ..Works::default()
    };
    if !std::env::args().any(|arg| arg == "--no-rubble") {
        let [a, b] = country::REGION.map(|p| roxlap_scene::voxel_split(p).0);
        works.enable_rubble_in(
            &mut scene,
            grid,
            (a.to_array(), (b - a + IVec3::ONE).as_uvec3().to_array()),
            coast::ground,
            STREAM,
        )?;
    }
    Ok((scene, chips, works))
}

// Two slanted families of joints. The small offsets change alignment at
// different heights. Disconnected walls with one label still fall separately.
fn seam(p: IVec3) -> u16 {
    let a = (p.x + p.y / 4 - p.z / 7).div_euclid(28);
    let b = (p.y - p.x / 5 + p.z / 6).div_euclid(31);
    ((a & 31) | ((b & 31) << 5)) as u16
}

// Only scripted charges give the masonry an impulse. Ordinary brush cuts
// and lost bearings are gravity-driven. Use the actual release pivot as a lever.
fn blast(world: &mut PhysicsWorld, plot: plan::Plot, body: &Fallen, surge: bool) -> io::Result<()> {
    let at = world.body(body.body).unwrap().position;
    let offset = at - plot.centre.as_dvec3();
    let horizontal = if surge {
        (at - VENT).truncate().normalize() * 1.4 + offset.truncate().normalize_or_zero() * 0.32
    } else {
        offset.truncate().normalize_or_zero()
    };
    let impulse = horizontal.extend(-0.2) * crate::play::SCALE * 2.2;
    let mass = body.kg_per_cell * f64::from(body.shape.count());
    world.apply_impulse_at(body.body, impulse * mass, at)?;
    Ok(())
}

pub(crate) struct City {
    pub(crate) dune: Option<Box<dune::Basin>>,
    grid: GridId,
    district: Destruction,
    plots: &'static [plan::Plot; PLOTS.len()],
    buildings: Vec<StructureId>,
    pub crushing: Crushing,
    wave: Option<usize>,
    front: Option<Box<pressure::Front>>,
    trees: trees::Grove,
    pub people: people::People,
    pub sounds: Vec<crate::sound::city::Cue>,
    settling: [u8; PLOTS.len()],
    shock: [u8; PLOTS.len()],
    resident: usize,
    pub resident_cells: usize,
    pending: usize,
}

impl City {
    pub fn register(scene: &Scene) -> io::Result<Self> {
        let mut city = Self::empty(scene)?;
        city.include(scene, &PLOTS)?;
        Ok(city)
    }

    fn include(&mut self, scene: &Scene, plots: &[plan::Plot]) -> io::Result<()> {
        for plot in plots {
            let stone = MasonryMaterial {
                mass_kg: DEBRIS_KG_PER_CELL,
                compression_n: 500.,
                tension_n: 450.,
            };
            let mut config = StructureConfig::new(stone, plot.centre.z);
            config.crack = pressure::crack;
            for (id, compression_n, tension_n) in [
                (GRANITE, 850., 630.),
                (TIMBER, 430., 350.),
                (CERAMIC, 330., 220.),
                (GLASS, 180., 110.),
            ] {
                config.materials.insert(
                    id,
                    MasonryMaterial {
                        compression_n,
                        tension_n,
                        ..stone
                    },
                );
            }
            self.buildings.push(self.district.register_structure(
                scene,
                self.grid,
                plot.bounds(),
                config,
            )?);
        }
        Ok(())
    }

    fn empty(scene: &Scene) -> io::Result<Self> {
        Self::district(scene, &PLOTS, seam, 3)
    }

    fn district(
        scene: &Scene,
        plots: &'static [plan::Plot; PLOTS.len()],
        split: fn(IVec3) -> u16,
        millis: u64,
    ) -> io::Result<Self> {
        let grid = scene.grids().next().unwrap().0;
        let district = Destruction::new_with_pivot(
            DestructionBudget {
                time: std::time::Duration::from_millis(millis),
                max_commits: 1,
                max_cut_cells: 24_576,
                max_resident_cells: 2_500_000,
                ..Default::default()
            },
            PIVOT,
        )?
        .with_fragment_groups(split)
        .with_simultaneous_failures();
        Ok(Self {
            grid,
            district,
            plots,
            buildings: Vec::new(),
            crushing: Crushing::default(),
            dune: None,
            wave: None,
            front: None,
            trees: trees::Grove::new(),
            people: people::People::default(),
            sounds: Vec::new(),
            settling: [0; PLOTS.len()],
            shock: [0; PLOTS.len()],
            resident: 0,
            resident_cells: 0,
            pending: 0,
        })
    }

    pub fn title(&self) -> String {
        if let Some(d) = &self.dune {
            return d.title();
        }
        let mut s = format!(
            "Helios    {}/{} structures loaded    {} pending",
            self.resident,
            PLOTS.len(),
            self.pending
        );
        if let Some(t) = self.wave {
            let passed = PLOTS.into_iter().filter(|&p| arrival(p) < t).count();
            let _ = write!(s, "    Eruption    {passed}/{} swept", PLOTS.len());
            if t < 180 {
                s.push_str("    Look uphill!");
            }
        }
        s
    }

    pub fn wave_tick(&self) -> Option<usize> {
        self.wave
    }

    pub fn collapse(&mut self) {
        self.start_eruption(std::env::args().any(|a| a == "--scripted-collapse"));
    }

    pub fn start_eruption(&mut self, scripted: bool) {
        if self.wave.is_none() {
            self.wave = Some(0);
            self.front = (!scripted).then(Box::default);
        }
    }

    pub fn pressure_sites(&self) -> usize {
        self.front
            .as_ref()
            .map_or(0, |f| f.loaded.iter().filter(|&&v| v).count())
    }

    pub fn pending(&self) -> usize {
        self.pending
    }

    fn target(&self, scene: &Scene, camera: Camera) -> Option<usize> {
        let hit = scene.raycast(camera.pos.into(), camera.forward.into(), 620.)?;
        self.plots
            .iter()
            .position(|p| hit.grid == self.grid && p.contains(hit.voxel))
    }

    pub fn terrain_hit(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        works: &mut Works,
        materials: &TerrainMaterials,
        hit: roxlap_physics::TerrainImpact,
    ) -> io::Result<()> {
        self.wake_hit(hit.grid, hit.cell);
        if hit.grid == self.grid && self.dune.is_none() {
            self.trees.hit(
                world,
                scene.grid_mut(self.grid).unwrap(),
                works,
                materials,
                hit,
            )?;
        }
        Ok(())
    }

    pub fn contact_sounds(
        &mut self,
        world: &PhysicsWorld,
        works: &Works,
        chips: &TerrainChipping,
        hits: &roxlap_physics::Impacts,
    ) {
        self.sounds.extend(
            contacts::cues(self.grid, world, works, chips, hits)
                .into_iter()
                .map(crate::sound::city::Cue::from),
        );
    }

    pub(crate) fn wake_hit(&mut self, grid: GridId, cell: IVec3) {
        if grid == self.grid
            && let Some(i) = self.plots.iter().position(|p| p.contains(cell))
        {
            self.district.wake(self.buildings[i]);
        }
    }

    // Headless benchmark only. Count terrain above the charge, excluding the rubble layer.
    pub fn remaining(&self, scene: &Scene) -> usize {
        let grid = scene.grid(self.grid).unwrap();
        let mut remaining = 0;
        for plot in self.plots {
            let [lo, hi] = plot.bounds();
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..plot.cut_level() {
                        remaining += usize::from(grid.voxel_solid(IVec3::new(x, y, z)));
                    }
                }
            }
        }
        remaining
    }

    fn undermine(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        materials: &TerrainMaterials,
        index: usize,
    ) {
        let plot = self.plots[index];
        let [lo, hi] = plot.bounds().map(|p| p.with_z(plot.cut_level()));
        let g = scene.grid(self.grid).unwrap();
        let cells: Vec<_> = (lo.x..=hi.x)
            .flat_map(|x| (lo.y..=hi.y).map(move |y| IVec3::new(x, y, lo.z)))
            .filter(|&p| g.voxel_solid(p))
            .collect();
        world.carve_cells(scene, self.grid, &cells, |p| {
            materials.interior_at(self.grid, p, paint(0xdf_b5_7e))
        });
        self.shock[index] = 120;
        self.district.wake(self.buildings[index]);
    }

    pub fn commands(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        materials: &TerrainMaterials,
        blast: Option<Camera>,
    ) {
        if let Some(index) = blast.and_then(|cam| self.target(scene, cam)) {
            self.undermine(world, scene, materials, index);
        }
        // Cue lists are drained per published snapshot. Headless runs can
        // advance indefinitely without a consumer.
        if self.sounds.len() >= 32 {
            self.sounds.clear();
        }
        if let Some(dune) = &mut self.dune {
            dune.advance(scene, self.grid, &mut self.people, &mut self.sounds, world);
            return;
        }
        self.people.advance_city(
            scene,
            self.grid,
            self.wave,
            self.front.as_deref(),
            &mut self.sounds,
        );
        crate::sound::city::volcano(self.wave, &mut self.sounds);
        if let Some(t) = self.wave {
            self.trees
                .sweep(world, scene, self.grid, t, self.front.as_deref());
            if self.front.is_none() {
                for (i, plot) in PLOTS.into_iter().enumerate() {
                    if arrival(plot) == t {
                        self.undermine(world, scene, materials, i);
                    }
                }
            }
            self.wave = (t + 1 < END).then_some(t + 1);
            if self.wave.is_none() {
                self.front = None;
            }
        }
    }

    // Structural work can continue beyond the player. Keep the corresponding
    // rigid bodies and collider pages active for three seconds after a release.
    pub fn anchors(&self, anchors: &mut Vec<Anchor>) {
        anchors.truncate(1);
        for (plot, ttl) in self.plots.iter().zip(self.settling) {
            if ttl == 0 {
                continue;
            }
            let [lo, hi] = plot.bounds().map(IVec3::as_dvec3);
            anchors.push(Anchor {
                center: (lo + hi) * 0.5,
                radius: lo.distance(hi) * 0.5 + 12.,
            });
        }
    }

    fn start_settling(&mut self, i: usize) {
        // One audible failure per building until its releases have subsided.
        if self.settling[i] == 0 {
            self.sounds.push(crate::sound::city::Cue::collapse(
                self.plots[i].centre.as_dvec3(),
            ));
        }
        self.settling[i] = 180;
    }

    pub fn step(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        works: &mut Works,
        chips: &TerrainChipping,
        mut focus: Anchor,
        loads: &[TerrainLoad],
    ) -> io::Result<()> {
        if let (Some(t), Some(front)) = (self.wave, &mut self.front) {
            let tick = t.saturating_sub(1);
            front.advance(
                tick,
                scene.grid(self.grid).unwrap(),
                self.grid,
                &chips.materials,
                &mut self.district,
                &self.buildings,
            )?;
            front.push(tick, works, world)?;
        }
        if let Some(basin) = &self.dune {
            basin.pressure(&mut self.district, &self.buildings)?;
        }
        focus.radius = focus.radius.min(112.);
        let status = self
            .district
            .step(world, scene, &chips.materials, &[focus], loads)?;
        self.resident = status.resident_models;
        self.resident_cells = status.resident_cells;
        self.pending = status.pending;
        for ttl in self.settling.iter_mut().chain(&mut self.shock) {
            *ttl = ttl.saturating_sub(1);
        }
        for release in status.releases {
            self.release(world, works, release)?;
        }
        Ok(())
    }

    fn release(
        &mut self,
        world: &mut PhysicsWorld,
        works: &mut Works,
        release: roxlap_physics::Release,
    ) -> io::Result<()> {
        let i = self
            .buildings
            .iter()
            .position(|&id| id == release.structure)
            .unwrap();
        self.start_settling(i);
        if self.shock[i] > 0 {
            for body in &release.bodies {
                blast(
                    world,
                    self.plots[i],
                    body,
                    self.front.is_none() && self.wave.is_some_and(|t| t > arrival(self.plots[i])),
                )?;
            }
        }
        if let (Some(dust), Some(v)) = (&mut works.dust, release.dust.first()) {
            dust.emit(
                &release.dust,
                v.at.as_dvec3(),
                GridTransform::identity(),
                false,
            );
        }
        works.add_shards(
            world,
            Kind::DEBRIS,
            release.bodies.into_iter().map(|body| {
                (
                    body.body,
                    Volume::fragment(body.volume, body.shape, 1., body.kg_per_cell),
                )
            }),
        );
        Ok(())
    }

    pub fn save(&self, out: &mut Writer) -> io::Result<()> {
        if let Some(dune) = &self.dune {
            dune.save(out)?;
            self.save_district(out)?;
            return self.people.save_port(out);
        }
        out.write(&self.wave)?;
        out.write(&self.settling)?;
        out.write(&self.shock)?;
        self.district.save_damage(out)?;
        out.write(&self.people)?;
        out.write(&self.front)?;
        for &id in &self.buildings {
            out.write(&self.district.pending_forces(id))?;
        }
        Ok(())
    }

    fn save_district(&self, out: &mut Writer) -> io::Result<()> {
        out.write(&self.settling)?;
        out.write(&self.shock)?;
        self.district.save_damage(out)?;
        for &id in &self.buildings {
            out.write(&self.district.pending_forces(id))?;
        }
        Ok(())
    }

    fn restore_district(&mut self, input: &mut Reader) -> io::Result<()> {
        self.settling = input.read()?;
        self.shock = input.read()?;
        self.district.load_damage(input)?;
        self.restore_forces(input)
    }

    fn extend_town(&self, scene: &mut Scene, version: u32) {
        let mut cols = coast::landscape(true);
        if version < 4 {
            eruption::island(&mut cols);
        }
        for &plot in &PLOTS[OLD_TOWN..] {
            Mason {
                plot,
                cols: &mut cols,
                materials: None,
            }
            .build();
        }
        cols.reverse();
        scene.grid_mut(self.grid).unwrap().set_columns(&cols);
    }

    // One byte per structural model in each array. Earlier saves end at
    // the old town, leaving the new quarters and farms undisturbed.
    fn read_timers(&mut self, input: &mut Reader, version: u32) -> io::Result<usize> {
        if version < 5 {
            self.settling[..OLD_TOWN].copy_from_slice(&input.read::<[u8; OLD_TOWN]>()?);
            self.shock[..OLD_TOWN].copy_from_slice(&input.read::<[u8; OLD_TOWN]>()?);
            Ok(OLD_TOWN)
        } else {
            self.settling = input.read()?;
            self.shock = input.read()?;
            Ok(PLOTS.len())
        }
    }

    fn restore_buildings(
        &mut self,
        scene: &mut Scene,
        input: &mut Reader,
        version: u32,
    ) -> io::Result<()> {
        let saved = self.read_timers(input, version)?;
        if saved < PLOTS.len() {
            self.extend_town(scene, version);
        }
        // Damage records must match the structure IDs in the original save.
        self.include(scene, &PLOTS[..saved])?;
        self.district.load_damage(input)?;
        self.include(scene, &PLOTS[saved..])?;
        Ok(())
    }

    pub fn load(scene: &mut Scene, input: &mut Reader, version: u32) -> io::Result<Self> {
        let mut city = Self::empty(scene)?;
        city.wave = eruption::read_wave(input, version)?;
        city.restore_buildings(scene, input, version)?;
        if version >= 6 {
            city.people = input.read::<people::People>()?.checked()?;
        }
        if version >= 7 {
            city.restore_pressure(input)?;
        }
        Ok(city)
    }

    fn restore_pressure(&mut self, input: &mut Reader) -> io::Result<()> {
        self.front = input
            .read::<Option<pressure::Front>>()?
            .map(pressure::Front::checked)
            .transpose()?
            .map(Box::new);
        if self.front.is_some() && self.wave.is_none() {
            return Err(io::Error::other("pressure without an eruption"));
        }
        self.restore_forces(input)
    }

    fn restore_forces(&mut self, input: &mut Reader) -> io::Result<()> {
        for &id in &self.buildings {
            for (at, force) in input.read::<Vec<(IVec3, glam::DVec3)>>()? {
                self.district.apply_force(id, at, force)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;
    use roxlap_physics::Config;
    use std::time::{Duration, Instant};

    #[test]
    fn city_rock_soil_masonry_and_trunks_have_distinct_interiors() {
        let (scene, chips, _) = build().unwrap();
        let id = scene.grids().next().unwrap().0;
        let inside = |p| chips.materials.interior_at(id, p, paint(0xff_00_ff));
        let cone = IVec3::new(VENT.x as i32, 0, 50);
        let earth = IVec3::new(-34, 30, 190);
        assert_ne!(inside(cone), inside(earth));
        assert_ne!(inside(earth), inside(earth + IVec3::Z * 7));
        let trunk = IVec3::new(-209, 57, height(-209, 57) - 4);
        assert_eq!(chips.materials.at(id, trunk), SOIL);
        let wood = inside(trunk).rgb_part().0;
        assert!(wood >> 16 > 130 && (wood & 255) < 100);
        let wall = PLOTS[0].at(0, 0, 30);
        assert_ne!(inside(wall), inside(wall + IVec3::Z * 5));
    }

    #[test]
    fn city_houses_have_stone_mosaics_and_furniture_clear_of_doors() {
        let (scene, chips, _) = build().unwrap();
        let (id, grid) = scene.grids().next().unwrap();
        for p in PLOTS {
            if let Design::House(i) = p.design {
                let x = if i.is_multiple_of(2) { -5 } else { 5 };
                for (pos, material) in [
                    (p.at(-22, 18, 14), GLASS),
                    (p.at(-22, 18, 11), SANDSTONE),
                    (p.at(-25, 12, 16), TIMBER),
                    (p.at(0, 15, 11), TIMBER),
                    (p.at(x, 15, 15), CERAMIC),
                    (p.at(-x, 15, 12), CERAMIC),
                ] {
                    assert!(grid.voxel_solid(pos));
                    assert_eq!(chips.materials.at(id, pos), material);
                }
                assert_eq!(grid.voxel_color(p.centre), Some(paint(0xf6_b3_3d)));
                assert!(grid.voxel_solid(p.at(0, 15, 11)));
                assert!(grid.voxel_solid(p.at(0, -15, 7)));
                for u in -21..=21 {
                    assert!(!grid.voxel_solid(p.at(u, 0, 1)));
                }
            }
        }
    }

    #[test]
    fn city_front_removes_the_tree_without_carving_its_terrace() {
        let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
        let (mut scene, chips, _) = build().unwrap();
        let mut city = City::register(&scene).unwrap();
        let foot = IVec3::new(-209, 57, height(-209, 57));
        let crown = foot - IVec3::Z * 21;
        let next = IVec3::new(-192, 94, height(-192, 94) - 21);
        let tick = eruption::SURGE + (foot.as_dvec3() - VENT).truncate().length().round() as usize;
        city.wave = Some(tick - 1);
        city.commands(&mut world, &mut scene, &chips.materials, None);
        assert!(scene.grid(city.grid).unwrap().voxel_solid(crown));
        city.commands(&mut world, &mut scene, &chips.materials, None);
        let g = scene.grid(city.grid).unwrap();
        assert!(!g.voxel_solid(crown));
        assert!(g.voxel_solid(foot) && g.voxel_solid(next));
    }

    #[test]
    fn city_pressure_wave_does_not_cut_a_hidden_foundation_on_arrival() {
        let (mut scene, chips, _) = build().unwrap();
        let mut city = City::register(&scene).unwrap();
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let plot = PLOTS[4];
        let pier = plot.at(-20, 13, 3);
        assert!(scene.grid(city.grid).unwrap().voxel_solid(pier));
        city.collapse();
        city.wave = Some(arrival(plot));
        city.commands(&mut world, &mut scene, &chips.materials, None);
        assert!(scene.grid(city.grid).unwrap().voxel_solid(pier));
        assert_eq!(city.shock[4], 0);
    }

    #[test]
    fn city_surge_cuts_each_plot_once_then_returns_to_daylight() {
        let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
        let mut scene = Scene::new();
        scene.add_grid(GridTransform::identity());
        let mut city = City::register(&scene).unwrap();
        let chips = TerrainChipping::default();
        city.start_eruption(true);
        for tick in 0..END {
            assert_eq!(city.wave, Some(tick));
            city.commands(&mut world, &mut scene, &chips.materials, None);
            for (plot, shock) in PLOTS.into_iter().zip(city.shock) {
                assert_eq!(shock > 0, arrival(plot) == tick);
            }
            city.shock.fill(0);
        }
        assert!(city.wave.is_none());
    }

    #[test]
    fn city_v3_restore_adds_the_cone_without_rebuilding_the_town() {
        let mut scene = Scene::new();
        let grid = scene.add_grid(GridTransform::identity());
        let mark = IVec3::new(0, 0, 133);
        scene
            .grid_mut(grid)
            .unwrap()
            .set_voxel(mark, Some(paint(0xa6_5a_10)));
        let mut city = City::empty(&scene).unwrap();
        city.include(&scene, &PLOTS[..OLD_TOWN]).unwrap();
        city.wave = Some(108);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v3");
        let mut saved = Writer::create(&path).unwrap();
        saved.write(&city.wave).unwrap();
        saved.write(&[0u8; OLD_TOWN]).unwrap();
        saved.write(&[0u8; OLD_TOWN]).unwrap();
        city.district.save_damage(&mut saved).unwrap();
        saved.commit().unwrap();
        let mut reader = Reader::open(path).unwrap();
        let restored = City::load(&mut scene, &mut reader, 3).unwrap();
        reader.finish().unwrap();
        let ground = scene.grid(grid).unwrap();
        assert!(ground.voxel_solid(mark));
        assert!(ground.voxel_solid(IVec3::new(88, 228, 84)));
        assert_eq!(restored.buildings.len(), PLOTS.len());
        assert!(ground.voxel_solid(VENT.as_ivec3().with_z(0)));
        assert_eq!(restored.wave, Some(arrival(PLOTS[6])));
    }

    #[test]
    fn city_wakes_only_the_hit_plot_and_releases_idle_anchors() {
        let (mut scene, chips, mut works) = build().unwrap();
        let mut city = City::register(&scene).unwrap();
        let player = Anchor {
            center: DVec3::splat(900.),
            radius: 1.,
        };
        let mut anchors = vec![player];
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let hit = PLOTS[0].at(-39, 34, 11);
        city.wake_hit(city.grid, hit);
        city.step(&mut world, &mut scene, &mut works, &chips, player, &[])
            .unwrap();
        assert_eq!(city.pending, 1);
        city.settling[0] = 1;
        city.anchors(&mut anchors);
        assert_eq!(anchors.len(), 2);
        city.step(&mut world, &mut scene, &mut works, &chips, player, &[])
            .unwrap();
        city.anchors(&mut anchors);
        assert_eq!(anchors.len(), 1);
        assert_eq!(anchors[0].center, player.center);
        assert!(city.remaining(&scene) > 100_000);
    }

    #[test]
    fn plots_fit_and_the_wave_visits_every_foundation_once() {
        assert!(arrival(PLOTS[4]) < arrival(PLOTS[3]));
        assert!(arrival(PLOTS[3]) < arrival(PLOTS[0]));
        assert!(PLOTS.into_iter().all(|plot| arrival(plot) < END));
        for plot in PLOTS {
            let [lo, hi] = plot.bounds();
            let mut cols = Vec::new();
            Mason {
                plot,
                cols: &mut cols,
                materials: None,
            }
            .build();
            for c in cols {
                for z in [c.z0, c.z1] {
                    let p = IVec3::new(c.x, c.y, z);
                    assert!(
                        p.cmpge(lo).all() && p.cmple(hi).all(),
                        "{p:?} outside {lo:?} .. {hi:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn city_has_no_loose_or_overloaded_courses_before_the_first_cut() {
        let (mut scene, chips, _) = build().unwrap();
        let mut city = City::register(&scene).unwrap();
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let anchors = [Anchor {
            center: DVec3::ZERO,
            radius: 500.,
        }];
        let start = Instant::now();
        loop {
            let step = city
                .district
                .step(&mut world, &mut scene, &chips.materials, &anchors, &[])
                .unwrap();
            assert!(step.releases.is_empty());
            for (i, &id) in city.buildings.iter().enumerate() {
                if let Some(model) = city.district.model(id) {
                    assert!(
                        model.loose().is_empty(),
                        "plot {i} has loose cells {:?}",
                        model.loose().first()
                    );
                    let peak = model
                        .bearings()
                        .iter()
                        .map(|b| b.utilization)
                        .fold(0., f64::max);
                    assert!(peak <= 1., "plot {i} overloaded at {peak}");
                }
            }
            if step.resident_models == PLOTS.len() {
                assert_eq!(step.pending, 0);
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(12),
                "{} resident, {} blocked",
                step.resident_models,
                step.blocked
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn city_avenue_reaches_the_arena_floor_and_the_far_gate() {
        let (scene, _, _) = build().unwrap();
        let grid = scene.grids().next().unwrap().1;
        let outskirts = grid
            .chunk_indices()
            .filter(|c| c.y.abs() >= 3 && c.x >= -2 && c.x <= 2)
            .count();
        assert!(outskirts >= 8);
        let mut last = 154i32;
        for y in 35..=445 {
            let at = IVec3::new(88, y, 0);
            let floor = (96..=160)
                .find(|&z| grid.voxel_solid(at.with_z(z)))
                .unwrap_or_else(|| panic!("no paving at {at:?}"));
            assert!(
                last.abs_diff(floor) <= 1,
                "ledge at {at:?}: {last} -> {floor}"
            );
            for x in 83..=93 {
                for z in floor - 28..floor {
                    assert!(
                        !grid.voxel_solid(IVec3::new(x, y, z)),
                        "blocked at {x},{y},{z}"
                    );
                }
            }
            last = floor;
        }
        assert_eq!(last, 122);
        assert!(
            grid.voxel_solid(IVec3::new(88, 228, 84)),
            "gate has a vaulted roof"
        );
        assert!(grid.voxel_solid(IVec3::new(88, 326, 122)), "sand");
        assert!(grid.voxel_solid(IVec3::new(-80, -400, 210)), "farmland");
    }

    #[test]
    fn city_arena_blast_only_severs_the_aimed_quarter() {
        let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
        let (mut scene, chips, _) = build().unwrap();
        let mut city = City::register(&scene).unwrap();
        let camera = Camera::from_yaw_pitch([104., 157., 104.], std::f64::consts::FRAC_PI_2, 0.);
        let index = city.target(&scene, camera).unwrap();
        assert_eq!(PLOTS[index].centre, IVec3::new(154, 272, 122));
        let piers = [IVec3::new(104, 228, 119), IVec3::new(73, 228, 119)];
        let stands = |scene: &Scene| piers.map(|p| scene.grid(city.grid).unwrap().voxel_solid(p));
        assert_eq!(stands(&scene), [true, true]);
        city.commands(&mut world, &mut scene, &chips.materials, Some(camera));
        assert_eq!(
            piers.map(|p| scene.grid(city.grid).unwrap().voxel_solid(p)),
            [false, true]
        );
    }

    #[test]
    fn city_entries_fit_the_walker_and_the_blast_only_hits_the_target() {
        let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
        let (mut scene, chips, _) = build().unwrap();
        let mut city = City::register(&scene).unwrap();
        let grid = scene.grid(city.grid).unwrap();
        for p in PLOTS {
            if matches!(p.design, Design::Stoa | Design::Fountain | Design::Arena) {
                continue;
            }
            let podium = if matches!(p.design, Design::House(_)) {
                0
            } else {
                6
            };
            for x in -45..=0 {
                for y in -5..=5 {
                    for z in 1..=28 {
                        let at = p.at(x, y, z + podium);
                        if at.cmpge(p.bounds()[0]).all() && at.cmple(p.bounds()[1]).all() {
                            assert!(
                                !grid.voxel_solid(at),
                                "blocked entrance at {at:?} for {:?}",
                                p.centre
                            );
                        }
                    }
                }
            }
        }
        let cam = Camera::from_yaw_pitch([-156., -34., 94.], -std::f64::consts::FRAC_PI_2, 0.);
        let first = PLOTS[4].at(-20, 13, 3);
        let other = PLOTS[5].at(-20, 13, 3);
        assert!(grid.voxel_solid(first) && grid.voxel_solid(other));
        city.commands(&mut world, &mut scene, &chips.materials, Some(cam));
        let g = scene.grid(city.grid).unwrap();
        assert!(!g.voxel_solid(first) && g.voxel_solid(other));
    }
}
