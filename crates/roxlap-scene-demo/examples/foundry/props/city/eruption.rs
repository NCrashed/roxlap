//! The advancing surge and the skyline both use the same fixed-step clock.
//! Positive Z points down. Only the launch is scripted. From there the bombs
//! are editable Rapier bodies with the same saves and contacts as rubble.
use super::{City, Kind, PLOTS, Volume, Works, coast::grain, paint, plan::Plot};
use crate::{architecture::EMBER, edit::PIVOT, play::SCALE};
use glam::{DQuat, DVec3};
use roxlap_physics::{Anchor, BodyState, PhysicsWorld, TerrainImpact};
use roxlap_scene::{ColumnSpan, Scene, SpanOp};
use std::io;

pub(crate) const VENT: DVec3 = DVec3::new(-500., 0., -84.);
pub(crate) const SURGE: usize = 130;
pub(crate) const END: usize = 1140;
const TARGETS: [usize; 10] = [4, 5, 1, 14, 8, 2, 0, 9, 12, 0];

pub(super) fn arrival(plot: Plot) -> usize {
    arrival_at(plot.centre.as_dvec3())
}

pub(crate) fn arrival_at(at: DVec3) -> usize {
    SURGE + (at - VENT).truncate().length().round() as usize
}

pub(super) fn read_wave(input: &mut super::Reader, version: u32) -> io::Result<Option<usize>> {
    input
        .read::<Option<usize>>()?
        .map(|tick| resume(tick, version))
        .transpose()
}

// v3 used one charge every 54 ticks. Resume at the earliest foundation
// still awaiting a charge, without launching a second salvo over the town.
fn resume(tick: usize, version: u32) -> io::Result<usize> {
    const CHARGES: [usize; super::plan::OLD_TOWN] =
        [4, 5, 6, 7, 8, 9, 14, 1, 3, 10, 11, 2, 13, 12, 0];
    if version < 4 && tick < 54 * CHARGES.len() {
        return Ok(CHARGES[tick.div_ceil(54)..]
            .iter()
            .map(|&i| arrival(PLOTS[i]))
            .min()
            .unwrap_or(END - 1));
    }
    if version >= 4 && tick < END {
        return Ok(tick);
    }
    Err(io::Error::other("invalid city wave"))
}

#[test]
fn city_v3_wave_skips_bombardment_and_the_already_cut_houses() {
    assert_eq!(resume(108, 3).unwrap(), arrival(PLOTS[6]));
    assert_eq!(resume(809, 3).unwrap(), END - 1);
    assert!(resume(810, 3).is_err());
    assert_eq!(resume(1021, 4).unwrap(), 1021);
    assert!(resume(END, 4).is_err());
}

// Striated slopes, a broken lip and a hollow caldera across the channel.
pub(crate) fn slope_at(dx: i32, y: i32) -> (i32, u32) {
    let r = f64::from(dx).hypot(f64::from(y));
    let a = f64::from(y).atan2(f64::from(dx));
    let fold = (13. * a + r * 0.022).sin()
        + 0.6 * (31. * a - r * 0.046).cos()
        + 0.22 * (63. * a + r * 0.12).sin();
    let n = grain(dx, y);
    let slope = (r - 25.).max(0.) / (160. + 10. * fold + 6. * (5. * a).cos());
    let z = -62. + 270. * slope.powf(0.82) + (26. - r).max(0.) * 1.1 + 6. * fold + f64::from(n % 5);
    let shade = (23. + 9. * fold + f64::from(n % 15) + 10. * slope) as u32;
    let rock = if r < 22. {
        0x4b_24_25
    } else {
        0x30_25_31 + shade * 0x01_01_01
    };
    (z as i32, rock)
}

const EXTENT: i32 = 202;

pub(super) fn cone_interior(id: roxlap_scene::GridId, map: &mut roxlap_physics::TerrainMaterials) {
    use glam::IVec3;
    let lo = IVec3::new(VENT.x as i32 - EXTENT, -EXTENT, -128);
    let hi = IVec3::new(VENT.x as i32 + EXTENT, EXTENT, 228);
    let texture = roxlap_scene::Texture3D::from_fn(move |local| {
        let p = lo + local;
        let dx = p.x - VENT.x as i32;
        let (top, _) = slope_at(dx, p.y);
        if top > 208 || p.z < top {
            return crate::props::interiors::soil(p);
        }
        let n = grain(dx + 3 * p.z, p.y - p.z);
        let fault = (dx - 2 * p.y
            + p.z.div_euclid(3)
            + (grain(dx.div_euclid(6), p.y.div_euclid(5)) % 3) as i32)
            .rem_euclid(31);
        let base = match fault {
            0 if p.z > top + 3 => 0xe9_48_0b,
            0..=2 => 0x66_2e_29,
            _ => 0x2d_23_30,
        };
        paint(base + (n % 20) * 0x01_01_01)
    });
    map.paint_textured(id, lo, hi, super::SOIL, texture);
}

pub(super) fn island(cols: &mut Vec<ColumnSpan>) {
    for dx in -EXTENT..=EXTENT {
        for y in -EXTENT..=EXTENT {
            let (z, rock) = slope_at(dx, y);
            if z > 208 {
                continue;
            }
            cols.push(ColumnSpan {
                x: VENT.x as i32 + dx,
                y,
                z0: z,
                z1: 228,
                color: paint(rock),
            });
        }
    }
}

// Distance to the two closest cooling plates. Thin incandescent cracks
// follow their boundaries across all six sides of a spinning rock.
fn basalt(x: i32, y: i32, z: i32, seed: i32) -> u32 {
    let p = glam::ivec3(x, y, z) - PIVOT;
    let mut first = i32::MAX;
    let mut second = i32::MAX;
    for i in 0..21 {
        let axis = |k| (grain(i + seed * 37, k) % 23) as i32 - 11;
        let d = (p - glam::ivec3(axis(7), axis(13), axis(113))).length_squared();
        second = second.min(d.max(first));
        first = first.min(d);
    }
    let n = grain(x + 2 * z, y - z);
    match second - first + n as i32 % 3 {
        0..=4 => EMBER,
        5..=10 => 0xf3_41_0a,
        _ => 0x27_17_20 + (n % 34) * 0x01_01_01,
    }
}

fn launch(world: &mut PhysicsWorld, works: &mut Works, index: usize) -> io::Result<()> {
    let plot = PLOTS[TARGETS[index]];
    let seconds = 3.25 + 0.19 * (index % 4) as f64;
    let to = plot
        .at(-7, if index % 2 == 0 { -9 } else { 9 }, 29)
        .as_dvec3();
    let v = (to - VENT) / seconds - DVec3::Z * (0.5 * 9.81 * SCALE * seconds);
    let radius = 9 + index as u32 % 3;
    let texture =
        roxlap_scene::Texture3D::from_fn(move |p| paint(basalt(p.x, p.y, p.z, index as i32)));
    let mut rock = Volume::new([12; 3], 1., 140., Some(&texture), |g| {
        g.set_sphere_with_colfunc(PIVOT, radius, SpanOp::Insert, |x, y, z| {
            texture.sample(glam::IVec3::new(x, y, z))
        });
    })?;
    // This prop appears after registration. Publish its initial sprite pages.
    rock.tiles.rebuild();
    let id = world.spawn_voxels(VENT, DQuat::IDENTITY, v, &rock.shape, rock.kg_per_cell)?;
    // A couple gives the bomb spin without changing its ballistic target.
    world.apply_impulse_at(id, DVec3::Y * 1300., VENT - DVec3::Z * 7.)?;
    world.apply_impulse(id, DVec3::NEG_Y * 1300.)?;
    works.add_fragment(Kind::BOMB, id, rock);
    Ok(())
}

pub(crate) struct Eruption {
    pub tick: usize,
    pub bombs: Vec<BodyState>,
    pub trees: Vec<super::trees::Falling>,
}

fn airborne<'a>(works: &'a Works, world: &'a PhysicsWorld) -> impl Iterator<Item = BodyState> + 'a {
    works
        .props
        .iter()
        .filter(|p| p.kind == Kind::BOMB)
        .filter_map(|p| world.body(p.id))
}

impl City {
    pub fn eruption(&self, works: &Works, world: &PhysicsWorld) -> Option<Eruption> {
        self.wave.map(|tick| Eruption {
            tick,
            bombs: airborne(works, world).collect(),
            trees: self.trees.falling.clone(),
        })
    }

    pub fn track_bombs(&self, works: &Works, world: &PhysicsWorld, anchors: &mut Vec<Anchor>) {
        if self.wave.is_some() {
            anchors.extend(airborne(works, world).map(|p| Anchor {
                center: p.position,
                radius: 26.,
            }));
        }
    }

    // The first terrain contact spends the charge. The basalt remains on the
    // ground as ordinary debris. A miss cannot punch through the walkable bed.
    pub fn bombard(
        &mut self,
        world: &mut PhysicsWorld,
        works: &mut Works,
        scene: &mut Scene,
        materials: &super::TerrainMaterials,
        hits: &[TerrainImpact],
    ) -> io::Result<()> {
        let Some(t) = self.wave else { return Ok(()) };
        if t >= 42 && (t - 42) % 36 == 0 && (t - 42) / 36 < TARGETS.len() {
            launch(world, works, (t - 42) / 36)?;
        }
        for prop in works.props.iter_mut().filter(|p| p.kind == Kind::BOMB) {
            if let Some(hit) = hits.iter().find(|h| h.body == prop.id) {
                prop.kind = Kind::DEBRIS;
                self.sounds
                    .push(crate::sound::city::Cue::collapse(hit.cell.as_dvec3()));
                self.crater(world, scene, materials, hit);
            } else if t >= 720 {
                prop.kind = Kind::DEBRIS;
            }
        }
        Ok(())
    }

    fn crater(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        materials: &super::TerrainMaterials,
        hit: &TerrainImpact,
    ) {
        if hit.grid != self.grid || hit.speed < 3. {
            return;
        }
        let Some(i) = PLOTS.iter().position(|p| p.contains(hit.cell)) else {
            return;
        };
        let radius = (PLOTS[i].cut_level() - hit.cell.z - 1).clamp(0, 14);
        if radius == 0 {
            return;
        }
        let mut cells = Vec::new();
        let grid = scene.grid(self.grid).unwrap();
        for x in -radius..=radius {
            for y in -radius..=radius {
                for z in -radius..=radius {
                    let delta = glam::IVec3::new(x, y, z);
                    let at = hit.cell + delta;
                    if delta.length_squared() <= radius * radius && grid.voxel_solid(at) {
                        cells.push(at);
                    }
                }
            }
        }
        world.carve_cells(scene, self.grid, &cells, |p| {
            materials.interior_at(self.grid, p, paint(0xdf_b5_7e))
        });
        self.district.wake(self.buildings[i]);
        self.settling[i] = 180;
    }
}

#[test]
fn city_bomb_publishes_a_solid_sprite_and_starts_above_the_vent() {
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    let mut works = Works::default();
    launch(&mut world, &mut works, 0).unwrap();
    let start = airborne(&works, &world).next().unwrap();
    assert_eq!(start.position, VENT);
    assert!(start.velocity.x > 0. && start.velocity.z < 0.);
    let rock = &mut works.props[0].volume;
    assert_eq!(
        rock.grid.voxel_color(PIVOT),
        Some(paint(basalt(32, 32, 32, 0)))
    );
    let pages = rock
        .tiles
        .publish(&rock.grid, roxlap_render::Backend::Gpu)
        .unwrap();
    assert!(pages.replaces_all() && pages.keys().len() > 0);
    assert!(
        rock.tiles
            .publish(&rock.grid, roxlap_render::Backend::Gpu)
            .is_none()
    );
}
