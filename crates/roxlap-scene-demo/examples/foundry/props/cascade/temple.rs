//! Three independently supported crossings. The only connection between
//! storeys is through the physical bodies that land on the floor below.
mod courtyard;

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

// The last course of each bracket is embedded in the fixed tower.
// Share the exact extents between construction, impact materials and analysis.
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
                visit(
                    IVec3::new(x, if a > 0 { SEAT } else { a }, z + DEPTH + 2),
                    IVec3::new(x + 7, if b < 0 { -SEAT } else { b }, z + DEPTH + 2),
                    SANDSTONE,
                );
            }
        }
    }
}

pub(super) fn foundation(p: IVec3) -> bool {
    LEVELS.contains(&(p.z - DEPTH - 2))
}

pub(super) fn material(z: i32) -> u8 {
    if LEVELS.iter().any(|&top| (top..top + DEPTH).contains(&z)) {
        GRANITE
    } else {
        SANDSTONE
    }
}

pub(super) fn snapshot(g: &Grid) -> Vec<(IVec3, MasonryMaterial)> {
    let mut cells = Vec::new();
    regions(|lo, hi, id| {
        let stone = if id == GRANITE { GRANITE_BLOCK } else { STONE };
        for x in lo.x..=hi.x {
            for y in lo.y..=hi.y {
                for z in lo.z..=hi.z {
                    let p = IVec3::new(x, y, z);
                    if g.voxel_solid(p) {
                        cells.push((p, stone));
                    }
                }
            }
        }
    });
    cells
}

// Use the same staged cut as a failure. Only the touched 16³ collision
// pages need patching, even when the courtyard covers several chunks.
pub(super) fn notch(g: &Grid) -> Vec<(IVec3, FractureAction)> {
    let mut mask = Vec::new();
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

pub(super) fn gauge(model: &Masonry, i: usize) -> Option<(DVec3, &Bearing)> {
    let z = *LEVELS.get(i)?;
    if !model.bearings().iter().any(|b| b.peak.z == z + DEPTH - 1) {
        return None;
    }
    let state = model
        .bearings()
        .iter()
        .filter(|b| (z..=z + DEPTH + 1).contains(&b.peak.z))
        .max_by(|a, b| a.utilization.total_cmp(&b.utilization))?;
    Some((
        DVec3::new(f64::from(LEFT - 1), -26., f64::from(z + 2)),
        state,
    ))
}

pub(super) fn failure(model: &Masonry, g: &Grid) -> Vec<(IVec3, FractureAction)> {
    let mut mask = Vec::new();
    for b in model.bearings().iter().filter(|b| b.damage() >= 1.) {
        if material(b.peak.z) == GRANITE {
            mask.extend(b.crack().map(|p| (p, FractureAction::Crush)));
            continue;
        }
        // Shear the overstressed bracket at its root, leaving the others intact.
        let z = LEVELS
            .iter()
            .find(|&&z| b.peak.z == z + DEPTH || b.peak.z == z + DEPTH + 1)
            .unwrap()
            + DEPTH;
        let x = if b.peak.x < RIBS[1] { RIBS[0] } else { RIBS[1] };
        for u in x..x + 8 {
            for h in z..=z + 1 {
                let p = IVec3::new(u, SEAT * b.peak.y.signum(), h);
                if g.voxel_solid(p) {
                    mask.push((p, FractureAction::Crush));
                }
            }
        }
    }
    mask
}

impl Arcade {
    pub fn build_temple(
        world: &mut PhysicsWorld,
    ) -> io::Result<(Scene, TerrainChipping, Works, Self)> {
        let scene = courtyard::build();
        let (grid, g) = scene.grids().next().unwrap();
        let mut chips = TerrainChipping::default();
        chips.limits.loose = 0;
        chips.materials.set_interior(GRANITE, paint(0x84_b1_ad));
        chips.materials.set_interior(SANDSTONE, paint(0xd2_81_47));
        regions(|lo, hi, id| chips.materials.paint(grid, lo, hi, id));
        let arcade = Self {
            site: super::Site::Temple {
                cut_requested: false,
            },
            grid,
            crushing: super::Crushing::default(),
            model: Masonry::solve(snapshot(g), foundation)?,
            revision: g.mutation_counter(),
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
