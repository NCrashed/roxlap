//! A radial sheet of pressure travelling down the terraces. Each angular
//! sample carries separate layers above ground. Only the current rim is live.
use super::{CERAMIC, GLASS, GRANITE, Kind, PLOTS, TIMBER, VENT, Works, eruption::SURGE, height};
use glam::{DVec2, DVec3, IVec3};
use roxlap_physics::{Bearing, Destruction, PhysicsWorld, StructureId, TerrainMaterials};
use roxlap_scene::{Grid, GridId};
use serde::{Deserialize, Serialize};
use std::io;

const LANES: usize = 360;
const LAYERS: usize = 24;
const ARC: f64 = 2.;
const ANGLE: f64 = ARC / LANES as f64;
const RISE: i32 = 4;
const BATCH: usize = 12;
// Artistic scale in newtons per exposed voxel face at the first street.
const PRESSURE: f64 = 10_500.;

fn direction(lane: usize) -> DVec2 {
    DVec2::from_angle((lane as f64 + 0.5) * ANGLE - ARC * 0.5)
}

fn incident(radius: f64) -> f64 {
    PRESSURE * (360. / radius.max(360.)).powi(2)
}

// A solid consumes some of the incident pulse. Air transmits it all.
// One cell of glass offers less resistance than a stone pier.
fn intercept(energy: &mut f32, material: u8) -> f64 {
    let fraction = match material {
        GLASS => 0.08,
        TIMBER => 0.19,
        CERAMIC => 0.27,
        GRANITE => 0.64,
        _ => 0.42,
    };
    let stopped = *energy * fraction;
    *energy -= stopped;
    f64::from(stopped)
}

// Brittle failure across a joint under catastrophic shear. Ordinary
// compression, fatigue and local bending keep the progressive edge crack.
pub(super) fn crack(b: &Bearing) -> Vec<IVec3> {
    if b.utilization >= 19. && b.shear_n.length() > 900. * b.contacts().len() as f64 {
        b.contacts().to_vec()
    } else {
        b.crack().collect()
    }
}

#[derive(Default, Clone, Copy, Serialize, Deserialize)]
struct Patch {
    at: IVec3,
    peak: f64,
    force: DVec2,
}

impl Patch {
    // Use a real loaded voxel. The arithmetic centre could be in a doorway.
    fn add(&mut self, p: IVec3, normal: DVec2, load: f64) {
        self.force += normal * load;
        if load > self.peak {
            self.peak = load;
            self.at = p;
        }
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Front {
    energy: Vec<[f32; LAYERS]>,
    #[serde(skip)]
    pub loaded: [bool; PLOTS.len()],
    // Four height bands on each side of the centreline preserve leverage
    // and off-centre impacts without queuing a load per voxel.
    patches: [[Patch; 8]; PLOTS.len()],
}

impl Default for Front {
    fn default() -> Self {
        Self {
            energy: vec![[1.; LAYERS]; LANES],
            loaded: [false; PLOTS.len()],
            patches: [[Patch::default(); 8]; PLOTS.len()],
        }
    }
}

struct Street<'a> {
    grid: &'a Grid,
    id: GridId,
    materials: &'a TerrainMaterials,
    radius: f64,
}

impl Street<'_> {
    fn trace(&self, ray: DVec2, energy: &mut [f32; LAYERS], patches: &mut [[Patch; 8]]) {
        let xy = (VENT.truncate() + ray * self.radius).floor().as_ivec2();
        let base = xy.extend(height(xy.x, xy.y));
        let site = PLOTS.iter().position(|p| p.contains(base));
        let area = self.radius * ANGLE * f64::from(RISE);
        let load = incident(self.radius) * area;
        for (i, level) in energy.iter_mut().enumerate() {
            let at = base - IVec3::Z * (2 + RISE * i as i32);
            if *level < 0.001 || !self.grid.voxel_solid(at) {
                continue;
            }
            let loss = intercept(level, self.materials.at(self.id, at));
            if let Some(j) = site.filter(|&j| PLOTS[j].contains(at)) {
                let offset = (at - PLOTS[j].centre).as_dvec3().truncate();
                let side = usize::from(ray.perp_dot(offset) > 0.);
                let band = 2 * (i * 4 / LAYERS) + side;
                patches[j][band].add(at, ray, load * loss);
            }
        }
    }
}

impl Front {
    #[cfg(test)]
    pub fn shade_for_test(&mut self) {
        self.energy.fill([0.; LAYERS]);
    }

    pub fn checked(self) -> io::Result<Self> {
        let valid = self.energy.len() == LANES
            && self.energy.iter().flatten().all(|v| (0.0..=1.).contains(v))
            && self.patches.iter().zip(PLOTS).all(|(sites, plot)| {
                sites.iter().all(|s| {
                    s.force.is_finite()
                        && s.force.length() < 1e10
                        && s.peak.is_finite()
                        && (s.peak == 0. || plot.contains(s.at))
                })
            });
        if !valid {
            return Err(io::Error::other("invalid surge front"));
        }
        Ok(self)
    }

    // Conservative lateral exchange. A narrow shadow fills from its edges
    // gradually. No longitudinal history or second city-sized grid is needed.
    fn spread(&mut self) {
        let mut left = self.energy[0];
        for i in 0..LANES {
            let current = self.energy[i];
            let right = self.energy.get(i + 1).copied().unwrap_or(current);
            for z in 0..LAYERS {
                self.energy[i][z] = 0.75 * current[z] + 0.125 * (left[z] + right[z]);
            }
            left = current;
        }
    }

    pub fn advance(
        &mut self,
        tick: usize,
        grid: &Grid,
        id: GridId,
        materials: &TerrainMaterials,
        district: &mut Destruction,
        buildings: &[StructureId],
    ) -> io::Result<()> {
        let radius = tick.saturating_sub(SURGE);
        // Start on the near shore, clear of the volcanic cone.
        if radius < 240 {
            return Ok(());
        }
        let street = Street {
            grid,
            id,
            materials,
            radius: radius as f64,
        };
        for (n, energy) in self.energy.iter_mut().enumerate() {
            street.trace(direction(n), energy, &mut self.patches);
        }
        if radius.is_multiple_of(6) {
            self.spread();
        }
        for (i, patches) in self.patches.iter_mut().enumerate() {
            if (radius + i).is_multiple_of(BATCH) {
                for p in std::mem::take(patches).into_iter().filter(|s| s.peak > 0.) {
                    district.apply_force(buildings[i], p.at, p.force.extend(0.))?;
                    self.loaded[i] = true;
                }
            }
        }
        Ok(())
    }

    // People sample at chest level and trees at the trunk. Their
    // reactions run just before the front enters the next column.
    pub fn exposure(&self, at: DVec3) -> f64 {
        let delta = (at - VENT).truncate();
        let index = (delta.to_angle() + ARC * 0.5) / ANGLE;
        let falloff = incident(delta.length()) / PRESSURE;
        if !(0.0..LANES as f64).contains(&index) {
            return falloff;
        }
        let pos = at.floor().as_ivec3();
        let layer = ((height(pos.x, pos.y) - pos.z).max(0) / RISE) as usize;
        let strength = self.energy[index as usize]
            .get(layer)
            .copied()
            .unwrap_or(0.);
        f64::from(strength) * falloff
    }

    fn gust(&self, at: DVec3, radius: f64) -> DVec3 {
        let delta = (at - VENT).truncate();
        let behind = radius - delta.length();
        if !(0.0..24.).contains(&behind) {
            return DVec3::ZERO;
        }
        let pulse = (1. - behind / 24.) * self.exposure(at);
        delta.normalize_or_zero().extend(-0.12) * pulse
    }

    pub fn push(&self, tick: usize, works: &Works, world: &mut PhysicsWorld) -> io::Result<()> {
        let radius = tick.saturating_sub(SURGE) as f64;
        for p in works
            .props
            .iter()
            .filter(|p| p.fragment && p.kind == Kind::DEBRIS)
        {
            let Some(b) = world.body(p.id).filter(|b| !b.suspended) else {
                continue;
            };
            let gust = self.gust(b.position, radius);
            if gust.length_squared() > 0.0001 {
                let cells = f64::from(p.volume.shape.count());
                let area = cells.cbrt().powi(2);
                let impulse =
                    (area * 2.4).min(cells * 0.5) * p.volume.kg_per_cell * crate::play::SCALE;
                // Flow travels one world unit per tick. Let light shards
                // approach its speed without riding an accelerating front.
                let speed = b.velocity.truncate().dot(gust.truncate().normalize());
                let drag = (1. - speed * roxlap_physics::DT).clamp(0., 1.);
                world.apply_impulse(p.id, gust * impulse * drag)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{City, paint};
    use super::*;
    use roxlap_physics::checkpoint::{Reader, Writer};
    use roxlap_scene::{GridTransform, Scene};

    #[test]
    fn pressure_wave_arch_shades_the_upper_band_and_transmits_through_the_gate() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let mut materials = TerrainMaterials::default();
        materials.set_default(id, GRANITE);
        let mut energy = [1.; LAYERS];
        let mut loads = [[Patch::default(); 8]; PLOTS.len()];
        for x in -6..0 {
            let at = IVec3::new(x, 0, height(x, 0) - 6);
            scene
                .grid_mut(id)
                .unwrap()
                .set_voxel(at, Some(paint(0xff_ff_ff)));
            let street = Street {
                grid: scene.grid(id).unwrap(),
                id,
                materials: &materials,
                radius: 500. + f64::from(x),
            };
            street.trace(DVec2::X, &mut energy, &mut loads);
        }
        assert!(energy[1] < 0.01 && energy[0] == 1.);
        assert!(loads[3][0].force.x > 0. && loads[3][0].force.y == 0.);
        // The surface behind the opening receives the unspent lower pulse.
        let mut behind = [1.; LAYERS];
        let direct = intercept(&mut behind[0], GRANITE);
        assert_eq!(intercept(&mut energy[0], GRANITE), direct);
        assert!(intercept(&mut energy[1], GRANITE) < direct * 0.01);
    }

    #[test]
    fn pressure_wave_falloff_materials_and_shadow_edges() {
        assert!(incident(400.) > incident(750.));
        let stopped = [GLASS, TIMBER, CERAMIC, super::super::SANDSTONE, GRANITE].map(|m| {
            let mut pulse = 1.;
            let loss = intercept(&mut pulse, m);
            assert!((loss + f64::from(pulse) - 1.).abs() < 1e-6);
            loss
        });
        assert!(stopped.windows(2).all(|p| p[0] < p[1]));
        let mut front = Front::default();
        front.energy[180][0] = 0.;
        let at = IVec3::new(0, 0, height(0, 0) - 2).as_dvec3();
        assert_eq!(front.gust(at, 500.), DVec3::ZERO);
        front.spread();
        assert_eq!(front.energy[180][0], 0.25);
        assert_eq!(
            front.energy[179][0] + front.energy[180][0] + front.energy[181][0],
            2.
        );
        let gust = front.gust(at, 500.);
        assert!(gust.x > 0. && gust.z < 0.);
        assert_eq!(front.gust(at, 499.), DVec3::ZERO);
        assert_eq!(front.gust(at, 524.), DVec3::ZERO);
        front.energy[1][3] = f32::NAN;
        assert!(front.checked().is_err());
    }

    #[test]
    fn pressure_wave_accelerates_only_exposed_stone() {
        let mut works = Works::default();
        let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
        let at = IVec3::new(0, 0, height(0, 0) - 10);
        let stone = works.drop_test_stone(&mut world, at);
        let mut front = Front::default();
        front.energy.fill([0.; LAYERS]);
        front.push(SURGE + 500, &works, &mut world).unwrap();
        assert_eq!(world.body(stone).unwrap().velocity, DVec3::ZERO);
        front.energy.fill([1.; LAYERS]);
        front.push(SURGE + 500, &works, &mut world).unwrap();
        assert!(world.body(stone).unwrap().velocity.x > 0.);
    }

    #[test]
    fn pressure_wave_loads_a_cold_facade_without_bombs_or_predefined_cuts() {
        let mut scene = Scene::new();
        let grid = scene.add_grid(GridTransform::identity());
        let pier = PLOTS[3].centre;
        scene.grid_mut(grid).unwrap().set_rect(
            pier - IVec3::new(4, 4, 22),
            pier + IVec3::new(4, 4, 0),
            Some(paint(0xff_ff_ff)),
        );
        let mut city = City::register(&scene).unwrap();
        let mut front = Front::default();
        let materials = TerrainMaterials::default();
        for r in 490..530 {
            front
                .advance(
                    SURGE + r,
                    scene.grid(grid).unwrap(),
                    grid,
                    &materials,
                    &mut city.district,
                    &city.buildings,
                )
                .unwrap();
        }
        let loads = city.district.pending_forces(city.buildings[3]);
        assert!(!loads.is_empty());
        for &(at, f) in loads {
            assert!(scene.grid(grid).unwrap().voxel_solid(at));
            assert!(f.x > 0. && f.z == 0.);
        }
        assert!(city.district.pending_forces(city.buildings[0]).is_empty());
    }

    #[test]
    fn pressure_wave_checkpoint_keeps_shadows_patches_and_cold_loads() {
        let mut scene = Scene::new();
        scene.add_grid(GridTransform::identity());
        let mut city = City::register(&scene).unwrap();
        city.start_eruption(false);
        city.wave = Some(612);
        let front = city.front.as_mut().unwrap();
        front.energy[18][2] = 0.5;
        let at = PLOTS[0].at(0, 0, 14);
        front.patches[0][1].add(at, DVec2::X, 1500.);
        let force = DVec3::X * 3000.;
        city.district
            .apply_force(city.buildings[0], at, force)
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wave");
        let mut out = Writer::create(&path).unwrap();
        city.save(&mut out).unwrap();
        out.commit().unwrap();
        let mut input = Reader::open(path).unwrap();
        let mut copy = City::load(&mut scene, &mut input, 7).unwrap();
        input.finish().unwrap();
        copy.collapse();
        assert_eq!(copy.wave, Some(612));
        let front = copy.front.unwrap();
        assert_eq!(front.energy[18][2], 0.5);
        assert_eq!(front.patches[0][1].force, DVec2::X * 1500.);
        assert_eq!(
            copy.district.pending_forces(copy.buildings[0]),
            &[(at, force)]
        );
    }
}
