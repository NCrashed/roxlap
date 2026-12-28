//! Both wings and the central crossings bear on the courtyard paving.
//! Each tier passes static weight and live reactions into the tier below.
mod batches;
mod courtyard;
mod frame;
mod snapshot;
pub(super) use courtyard::Ornaments;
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

pub(in super::super) const PAVING: [IVec3; 2] =
    [IVec3::new(-203, -119, 160), IVec3::new(54, 119, 167)];
const SUBSOIL: [IVec3; 2] = [IVec3::new(-255, -199, 176), IVec3::new(135, 199, 191)];

// Reserve the finite court only. Without a hint each new deposit can
// change the empty layer's addressing and force a full GPU scene repack.
pub(in super::super) fn rubble_region() -> ([i32; 3], [u32; 3]) {
    let [lo, hi] = SUBSOIL.map(|at| roxlap_scene::voxel_split(at).0);
    (lo.to_array(), (hi - lo + IVec3::ONE).as_uvec3().to_array())
}

pub(in super::super) fn on_ground(p: IVec3) -> bool {
    [PAVING, SUBSOIL]
        .iter()
        .any(|&[a, b]| p.cmpge(a).all() && p.cmple(b).all())
}

pub(crate) const BRAZIERS: [IVec3; 4] = [
    IVec3::new(-101, -42, 143),
    IVec3::new(-101, 42, 143),
    IVec3::new(12, -36, 143),
    IVec3::new(12, 36, 143),
];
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
    shocks: &std::collections::BTreeMap<[i32; 3], f64>,
) -> impl Iterator<Item = (IVec3, f64)> + Clone {
    shocks.iter().filter_map(move |(&point, &impulse)| {
        let at = IVec3::from_array(point);
        let contact = (0..DEPTH)
            .map(|d| at + IVec3::Z * d)
            .find(|&p| grid.voxel_solid(p))?;
        Some((contact, impulse / roxlap_physics::DT))
    })
}

pub(super) type SideHits = std::collections::BTreeMap<([i32; 3], [i32; 3]), f64>;

pub(super) fn side_reactions(grid: &Grid, hits: &SideHits) -> impl Iterator<Item = (IVec3, DVec3)> {
    hits.iter().filter_map(move |(&(point, normal), &impulse)| {
        let inward = -IVec3::from_array(normal);
        let contact = (0..DEPTH)
            .map(|d| IVec3::from_array(point) + inward * d)
            .find(|&p| grid.voxel_solid(p))?;
        Some((contact, inward.as_dvec3() * (impulse / roxlap_physics::DT)))
    })
}

pub(super) fn foundation(p: IVec3) -> bool {
    p.z == PAVING[0].z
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

#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum Cut {
    Brackets,
    Column,
    Gate,
    Collapse,
}

// Use the same staged cut as a failure. Only the touched 16³ collision
// pages need patching, even when the courtyard covers several chunks.
pub(super) fn notch(g: &Grid, cut: Cut) -> Vec<(IVec3, FractureAction)> {
    let mut mask = Vec::new();
    match cut {
        Cut::Collapse => return collapse(g),
        Cut::Column => return column_cut(g, 1),
        // Leave the two back rows intact. Their contact stress decides
        // whether the wall can carry the arch after this cut.
        Cut::Gate => return cut_box(g, [20, 14, 139].into(), [43, 66, 141].into()),
        Cut::Brackets => {}
    }
    let z = LEVELS[0] + DEPTH;
    for x in RIBS {
        for (lo, hi) in [(1 - SEAT, -20), (20, SEAT - 1)] {
            mask.extend(cut_box(g, [x, lo, z].into(), [x + 7, hi, z + 1].into()));
        }
    }
    mask
}

// A single edit starts failures on independent footings. Only the initial
// notches are prescribed. The toe behind the gate still carries the arch.
fn collapse(g: &Grid) -> super::CutMask {
    let mut mask = notch(g, Cut::Brackets);
    mask.extend(notch(g, Cut::Gate));
    for side in [-1, 1] {
        mask.extend(column_cut(g, side));
        let y = side * 97;
        mask.extend(cut_box(
            g,
            [-103, y - 7, 60].into(),
            [-100, y + 7, 85].into(),
        ));
    }
    mask
}

fn column_cut(g: &Grid, side: i32) -> super::CutMask {
    let at = IVec3::new(frame::COLUMNS[2], side * frame::AXIS, 146);
    let half = IVec3::new(3, 3, 1);
    cut_box(g, at - half, at + half)
}

fn cut_box(g: &Grid, lo: IVec3, hi: IVec3) -> super::CutMask {
    let mut mask = Vec::new();
    for x in lo.x..=hi.x {
        for y in lo.y..=hi.y {
            for z in lo.z..=hi.z {
                let p = IVec3::new(x, y, z);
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

// A pure couple tilts cracks in opposite directions at opposite edges.
fn fracture_slope(b: &Bearing, snap: &Snapshot) -> DVec3 {
    if snap.zone == frame::Zone::Arcade && label(b.peak) == Member::Beam {
        b.shear_at(b.peak).normalize_or_zero().extend(0.)
    } else {
        DVec3::ZERO
    }
}

pub(super) fn failure(b: &Bearing, g: &Grid, snap: &Snapshot) -> Vec<(IVec3, FractureAction)> {
    let mut mask = Vec::new();
    if let Some((x, z)) = bracket(b.peak) {
        return shear(g, x, z, b.peak.y.signum());
    }
    let slope = fracture_slope(b, snap);
    for p in b.crack() {
        let depth = if deck(p) {
            1
        } else {
            2 + (p.x * 13 + p.y * 7 + p.z).rem_euclid(3)
        };
        for d in 0..depth {
            let shift = (slope * (f64::from(d) * 0.75)).round().as_ivec3();
            let q = p - IVec3::Z * d + shift;
            if !g.voxel_solid(q) || (snap.zone == frame::Zone::Arcade && label(q) != label(p)) {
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
        self.release_mounts(world, grid);
        !cells.is_empty()
    }
}

pub(super) fn temple_patches(g: &Grid) -> io::Result<Vec<super::Patch>> {
    let mut patches = Vec::new();
    for zone in frame::Zone::ALL {
        let mut snapshot = Snapshot::capture(g, zone);
        let model = snapshot.solve()?;
        let remaining = snapshot.release(model.loose());
        let mut patch = super::Patch::new(super::Site::Temple(snapshot), model);
        patch.remaining = remaining;
        patches.push(patch);
    }
    Ok(patches)
}

impl Arcade {
    pub fn columns(&self) -> impl Iterator<Item = (DVec3, &Bearing)> {
        self.is_temple()
            .then_some(&self.patches[0].model)
            .into_iter()
            .flat_map(columns)
    }

    pub fn gate_piers(&self) -> impl Iterator<Item = (DVec3, &Bearing)> {
        let gate = self
            .patches
            .iter()
            .find(|p| matches!(&p.site, super::Site::Temple(s) if s.zone == frame::Zone::Gate));
        [-1, 1].into_iter().filter_map(move |side| {
            let joints = gate?.model.bearings();
            // Ignore the stump after the course below the arch loses support.
            if !joints
                .iter()
                .any(|b| b.peak.z == 115 && b.peak.y.signum() == side)
            {
                return None;
            }
            let worst = joints
                .iter()
                .filter(|b| b.peak.y.signum() == side && b.peak.z >= 96)
                .max_by(|a, b| a.utilization.total_cmp(&b.utilization))?;
            Some((DVec3::new(19., 43. * f64::from(side), 125.), worst))
        })
    }

    pub fn court_center() -> DVec3 {
        (PAVING[0].with_z(0) + PAVING[1]).as_dvec3() * 0.5
    }

    pub fn repair_legacy_ground(&self, scene: &mut Scene) {
        if self.is_temple() {
            courtyard::subsoil(scene.grid_mut(self.grid).unwrap());
        }
    }

    pub fn request_cut(&mut self, cut: Cut) {
        if cut == Cut::Collapse && self.wave.is_some() {
            return;
        }
        if self.is_temple() && !self.requests.contains(&cut) {
            self.requests.push(cut);
        }
    }

    pub fn build_temple(
        world: &mut PhysicsWorld,
    ) -> io::Result<(Scene, TerrainChipping, Works, Self)> {
        let (mut scene, ornaments) = courtyard::build();
        let (grid, g) = scene.grids().next().unwrap();
        let mut chips = TerrainChipping::default();
        chips.limits.loose = 0;
        chips.materials.set_interior(GRANITE, paint(0x84_b1_ad));
        chips.materials.set_interior(SANDSTONE, paint(0xd2_81_47));
        chips.materials.paint(grid, PAVING[0], PAVING[1], SANDSTONE);
        chips.materials.paint(grid, SUBSOIL[0], SUBSOIL[1], GRANITE);
        frame::parts(|lo, hi, id, _| chips.materials.paint(grid, lo, hi, id));
        let patches = temple_patches(g)?;
        let mut arcade = Self::new(grid, g, patches);
        arcade.ornaments = ornaments;
        let mut works = Works {
            secondary: Some(0),
            ..Works::default()
        };
        if !std::env::args().any(|arg| arg == "--no-rubble") {
            works.enable_rubble(&mut scene, grid)?;
        }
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
