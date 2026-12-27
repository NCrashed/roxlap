//! Both wings and the central crossings bear on the courtyard paving.
//! Each tier passes static weight and live reactions into the tier below.
mod batches;
pub(super) use batches::batches;
mod courtyard;
mod frame;
mod snapshot;
pub(super) use snapshot::Snapshot;

use super::{
    Arcade, Bearing, FractureAction, GRANITE, GRANITE_BLOCK, Grid, Masonry, MasonryMaterial,
    PhysicsWorld, SANDSTONE, STONE, Scene, TerrainChipping, Works,
};
use crate::{
    architecture::paint,
    props::{Kind, OnCut, weight_mesh},
};
use glam::{DVec3, IVec3};
use roxlap_physics::Body;
use std::io;

const LEVELS: [i32; 3] = [48, 87, 126];
const RIBS: [i32; 2] = [-50, -38];
const LEFT: i32 = -50;
const RIGHT: i32 = -31;
const EDGE: i32 = 22;
const SEAT: i32 = 24;
const DEPTH: i32 = 4;
const PIN: DVec3 = DVec3::new(-40., 0., 16.);

// A deck and its four brackets. Each bracket rests on a transverse beam.
fn regions(mut visit: impl FnMut(IVec3, IVec3, u8)) {
    for z in LEVELS {
        visit(
            IVec3::new(LEFT, -EDGE, z),
            IVec3::new(RIGHT, EDGE, z + DEPTH - 1),
            GRANITE,
        );
        for x in RIBS {
            for (a, b) in [(-28, -20), (20, 28)] {
                visit(
                    IVec3::new(x, a, z + DEPTH),
                    IVec3::new(x + 7, b, z + DEPTH + 1),
                    SANDSTONE,
                );
            }
        }
    }
}

// A landing can chip its own contact cell. Move the reaction only
// through the thickness of the deck, never across the void to the next
// floor. Integrate the impulse over exactly one successful masonry step.
pub(super) fn reactions(
    grid: &Grid,
    shocks: std::collections::BTreeMap<[i32; 3], f64>,
) -> impl Iterator<Item = (IVec3, f64)> {
    shocks.into_iter().filter_map(|(point, impulse)| {
        let at = IVec3::from_array(point);
        let contact = (0..DEPTH)
            .map(|d| at + IVec3::Z * d)
            .find(|&p| grid.voxel_solid(p))?;
        Some((contact, impulse / roxlap_physics::DT))
    })
}

pub(super) fn foundation(p: IVec3) -> bool {
    p.z == 159
}

fn deck(p: IVec3) -> bool {
    (LEFT..=RIGHT).contains(&p.x)
        && p.y.abs() <= EDGE
        && LEVELS.iter().any(|&z| (z..z + DEPTH).contains(&p.z))
}

fn bracket(p: IVec3) -> Option<(i32, i32)> {
    if !(20..=28).contains(&p.y.abs()) {
        return None;
    }
    let x = RIBS.into_iter().find(|&x| (x..x + 8).contains(&p.x))?;
    let z = LEVELS
        .into_iter()
        .map(|z| z + DEPTH)
        .find(|&z| (z..z + 2).contains(&p.z))?;
    Some((x, z))
}

// Let a detached column tumble independently of the adjacent paving,
// beams and brackets, even when their faces still touch.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Member {
    Crossing = 1,
    Bracket,
    Crown,
    Beam,
    Shaft,
    Finial,
}

fn label(p: IVec3) -> Member {
    if deck(p) {
        return Member::Crossing;
    }
    if bracket(p).is_some() {
        return Member::Bracket;
    }
    let wing = p.y.abs() >= 60;
    if wing && p.z < 21 {
        return Member::Finial;
    }
    if p.z < 17 {
        return Member::Crown;
    }
    let depth = if wing { 4 } else { 8 };
    if LEVELS.iter().any(|&z| (z..z + depth).contains(&p.z)) {
        Member::Beam
    } else {
        Member::Shaft
    }
}

#[derive(Clone, Copy)]
pub(super) enum Cut {
    Brackets,
    Column,
}

// Use the same staged cut as a failure. Only the touched 16³ collision
// pages need patching, even when the courtyard covers several chunks.
pub(super) fn notch(g: &Grid, cut: Cut) -> Vec<(IVec3, FractureAction)> {
    let mut mask = Vec::new();
    if matches!(cut, Cut::Column) {
        return cut_column(g);
    }
    let z = LEVELS[0] + DEPTH;
    for x in RIBS {
        for u in x..x + 8 {
            for y in 20..SEAT {
                for v in [-y, y] {
                    for h in z..=z + 1 {
                        let p = IVec3::new(u, v, h);
                        if g.voxel_solid(p) {
                            mask.push((p, FractureAction::Crush));
                        }
                    }
                }
            }
        }
    }
    mask
}

fn cut_column(g: &Grid) -> super::CutMask {
    let mut mask = Vec::new();
    let centre = IVec3::new(frame::COLUMNS[2], frame::AXIS, 146);
    for x in -3..=3 {
        for y in -3..=3 {
            for z in -1..=1 {
                let p = centre + IVec3::new(x, y, z);
                if g.voxel_solid(p) {
                    mask.push((p, FractureAction::Crush));
                }
            }
        }
    }
    mask
}

pub(super) fn gauge(model: &Masonry, i: usize) -> Option<(DVec3, &Bearing)> {
    let z = *LEVELS.get(i)?;
    if !model
        .bearings()
        .iter()
        .any(|b| b.peak.z == z + DEPTH - 1 && deck(b.peak))
    {
        return None;
    }
    let state = model
        .bearings()
        .iter()
        .filter(|b| {
            (z..=z + DEPTH + 1).contains(&b.peak.z) && (deck(b.peak) || bracket(b.peak).is_some())
        })
        .max_by(|a, b| a.utilization.total_cmp(&b.utilization))?;
    Some((
        DVec3::new(f64::from(LEFT - 1), -26., f64::from(z + 2)),
        state,
    ))
}

pub(super) fn failure(b: &Bearing, g: &Grid) -> Vec<(IVec3, FractureAction)> {
    let mut mask = Vec::new();
    if let Some((x, z)) = bracket(b.peak) {
        return shear(g, x, z, b.peak.y.signum());
    }
    for p in b.crack() {
        let depth = if deck(p) {
            1
        } else {
            2 + (p.x * 13 + p.y * 7 + p.z).rem_euclid(3)
        };
        for d in 0..depth {
            let q = p - IVec3::Z * d;
            if label(q) != label(p) || !g.voxel_solid(q) {
                break;
            }
            mask.push((q, FractureAction::Crush));
        }
    }
    mask
}

fn shear(g: &Grid, x: i32, z: i32, side: i32) -> super::CutMask {
    let mut mask = Vec::new();
    // Shear the overstressed bracket at its root.
    for u in x..x + 8 {
        for h in z..=z + 1 {
            let p = IVec3::new(u, SEAT * side, h);
            if g.voxel_solid(p) {
                mask.push((p, FractureAction::Crush));
            }
        }
    }
    mask
}

// A readout needs a continuous load path from the capital to the
// foundation. Ignore a surviving stump below a severed shaft.
fn columns(model: &Masonry) -> impl Iterator<Item = (DVec3, &Bearing)> {
    use frame::{AXIS, COLUMNS, PORTALS, TOWERS};
    [-1, 1]
        .into_iter()
        .flat_map(|side| {
            let outer = COLUMNS.map(|x| (x, side * AXIS, LEVELS[2] + 4));
            let inner = PORTALS
                .into_iter()
                .flat_map(move |x| TOWERS.map(|y| (x, side * y, LEVELS[2] + 8)));
            outer.into_iter().chain(inner)
        })
        .filter_map(move |(x, y, top)| {
            let mut attached = false;
            let worst = model
                .bearings()
                .iter()
                .filter(|b| {
                    let p = b.peak;
                    (top..159).contains(&p.z) && (p.x - x).abs() <= 6 && (p.y - y).abs() <= 6
                })
                .inspect(|b| attached |= b.peak.z == top)
                .max_by(|a, b| a.utilization.total_cmp(&b.utilization))?;
            attached.then_some((DVec3::new(f64::from(x), f64::from(y), 146.), worst))
        })
}

impl Works {
    pub fn carve_masonry(
        &mut self,
        world: &mut PhysicsWorld,
        grid: &mut Grid,
        hit: roxlap_physics::VoxelHit,
        radius: i32,
    ) -> bool {
        let cells = crate::quarry::cut(grid, hit, radius);
        let mut trim = Vec::new();
        for &p in &cells {
            courtyard::trim(grid, p, &mut trim);
        }
        if !trim.is_empty() {
            grid.carve_cells_with_colfunc(
                &trim.into_iter().map(|(p, _)| p).collect::<Vec<_>>(),
                |_| paint(0xed_bc_83),
            );
        }
        self.release_mounts(world, grid);
        !cells.is_empty()
    }
}

impl Arcade {
    pub fn columns(&self) -> impl Iterator<Item = (DVec3, &Bearing)> {
        matches!(self.site, super::Site::Temple { .. })
            .then_some(&self.model)
            .into_iter()
            .flat_map(columns)
    }

    pub fn cut_column(&mut self) {
        if let super::Site::Temple { request, .. } = &mut self.site {
            *request = Some(Cut::Column);
        }
    }

    pub fn build_temple(
        world: &mut PhysicsWorld,
    ) -> io::Result<(Scene, TerrainChipping, Works, Self)> {
        let scene = courtyard::build();
        let (grid, g) = scene.grids().next().unwrap();
        let mut chips = TerrainChipping::default();
        chips.limits.loose = 0;
        chips.materials.set_interior(GRANITE, paint(0x84_b1_ad));
        chips.materials.set_interior(SANDSTONE, paint(0xd2_81_47));
        frame::parts(|lo, hi, id, _| chips.materials.paint(grid, lo, hi, id));
        let snapshot = Snapshot::capture(g);
        let model = Masonry::solve(snapshot.expand(), foundation)?;
        let arcade = Self {
            shocks: std::collections::BTreeMap::new(),
            site: super::Site::Temple {
                request: None,
                snapshot,
            },
            grid,
            crushing: super::Crushing::default(),
            model,
            revision: g.mutation_counter(),
            remaining: std::collections::VecDeque::new(),
            analysis: None,
            job: None,
        };
        let mut works = Works {
            secondary: Some(0),
            ..Works::default()
        };
        // A short drop transfers weight gently, below the impact threshold.
        let centre = DVec3::new(-40., 0., f64::from(LEVELS[0]) - 9.12);
        let id = works.prop(
            world,
            Body::ball(centre, 9., 180.),
            Kind::WEIGHT,
            weight_mesh,
        )?;
        works.rope(
            world,
            PIN,
            id,
            -DVec3::Z * 9.,
            centre.z - PIN.z - 9.,
            OnCut::Release,
        )?;
        works.latch = works.cables.last().copied();
        Ok((scene, chips, works, arcade))
    }
}

#[cfg(test)]
mod tests;
