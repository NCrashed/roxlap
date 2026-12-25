//! An opt-in structural scene. Only geometry changes resample masonry.
//! A single background job publishes one wave of failing piers at a time.
mod masonry;

use super::{
    Works,
    stonework::{PreparedChips, SANDSTONE},
};
use crate::edit::DEBRIS_KG_PER_CELL;
use glam::{DVec3, IVec3};
use roxlap_physics::{
    AsyncDemolition, ChipLimits, FractureAction, LoadGraph, MemberLoad, MemberState, PhysicsWorld,
    TerrainChipping, TerrainDemolition,
};
use roxlap_scene::{Grid, GridId, Scene};
use std::io;

const PIERS: usize = 7;
const X: i32 = -70;
const CAP: i32 = 108;
const FOOT: i32 = 152;
const WAVE: usize = 2;

fn center(i: usize) -> i32 {
    (i as i32 - (PIERS / 2) as i32) * 20
}

fn course(i: usize, z: i32) -> impl Iterator<Item = IVec3> {
    let (width, radius) = if (CAP + 5..FOOT).contains(&z) {
        (3, 3)
    } else {
        (6, 5)
    };
    (X - width..X + width)
        .flat_map(move |x| (-radius..=radius).map(move |d| IVec3::new(x, center(i) + d, z)))
}

// If several courses tie, start at a mortar joint. Stagger the joints so
// adjacent intact piers need not buckle at exactly the same height.
fn seam(i: usize) -> i32 {
    126 + (i * 3 % 4) as i32 * 7
}

fn pier_load(g: &Grid, i: usize) -> (Option<MemberLoad>, Option<i32>) {
    let mut total = 0;
    let mut weakest = (usize::MAX, 0, 0);
    for z in CAP..160 {
        let n = course(i, z).filter(|&p| g.voxel_solid(p)).count();
        if z == CAP && n == 0 {
            return (None, None); // Nothing above the stump can carry a span.
        }
        // Include the plinth in the load path, but its own weight
        // rests on the paving below the shaft.
        if z < FOOT {
            total += n;
        }
        weakest = weakest.min((n, z.abs_diff(seam(i)), z));
    }
    let (area, _, z) = weakest;
    // A through cut can leave the capital attached to both decks.
    let strength = if i == 0 || i == PIERS - 1 { 20.5 } else { 27. };
    let load = (area > 0).then_some(MemberLoad {
        mass_kg: total as f64 * DEBRIS_KG_PER_CELL,
        capacity_n: area as f64 * strength,
    });
    (load, Some(z))
}

fn span_load(g: &Grid, i: usize) -> Option<MemberLoad> {
    let mut count = 0;
    for x in X - 7..X + 7 {
        for y in center(i) + 1..center(i + 1) {
            for z in 87..CAP {
                count += usize::from(g.voxel_solid(IVec3::new(x, y, z)));
            }
        }
    }
    (count > 0).then_some(MemberLoad {
        mass_kg: count as f64 * DEBRIS_KG_PER_CELL,
        capacity_n: f64::MAX,
    })
}

fn split(p: IVec3, end: i32) -> FractureAction {
    if p.z >= end - 1 || matches!(p.z, CAP | 112 | 126 | 140) {
        FractureAction::Crush
    } else {
        FractureAction::Detach(u16::from(p.x >= X))
    }
}

fn break_mask((i, z): (usize, i32)) -> impl Iterator<Item = (IVec3, FractureAction)> {
    let end = (z + 2).min(FOOT - 1);
    (CAP..=end)
        .flat_map(move |z| course(i, z))
        .map(move |p| (p, split(p, end)))
}

fn launch(at: IVec3) -> (DVec3, DVec3) {
    let out = if at.x < X { -1. } else { 1. };
    let side = f64::from((at.y * 7 + at.z * 3).rem_euclid(17) - 8) * 0.06;
    (at.as_dvec3(), DVec3::new(out, side, 0.).normalize())
}

pub(crate) struct Arcade {
    grid: GridId,
    graph: LoadGraph,
    loads: [Option<MemberLoad>; PIERS * 2 - 1],
    sections: [Option<i32>; PIERS],
    revision: u64,
    job: Option<AsyncDemolition<PreparedChips>>,
}

impl Arcade {
    pub fn build() -> io::Result<(Scene, TerrainChipping, Self)> {
        let scene = masonry::build();
        let grid = scene.grids().next().unwrap().0;
        let mut chips = TerrainChipping::default();
        chips.limits.loose = crate::quarry::MAX_LOOSE;
        chips.limits.search = 4 * chips.limits.loose;
        chips
            .materials
            .set_interior(SANDSTONE, crate::architecture::paint(0xef_af_74));
        let mut graph = LoadGraph::new(0.135)?;
        for i in 0..PIERS {
            graph.add_member(&[])?;
            chips.materials.paint(
                grid,
                IVec3::new(X - 3, center(i) - 3, CAP + 5),
                IVec3::new(X + 2, center(i) + 3, FOOT - 1),
                SANDSTONE,
            );
        }
        for i in 0..PIERS - 1 {
            graph.add_member(&[i, i + 1])?;
        }
        let mut arcade = Self {
            grid,
            graph,
            loads: [None; PIERS * 2 - 1],
            sections: [None; PIERS],
            revision: 0,
            job: None,
        };
        arcade.measure(scene.grid(grid).unwrap());
        Ok((scene, chips, arcade))
    }

    fn measure(&mut self, g: &Grid) {
        self.revision = g.mutation_counter();
        for i in 0..PIERS {
            (self.loads[i], self.sections[i]) = pier_load(g, i);
        }
        for i in 0..PIERS - 1 {
            self.loads[PIERS + i] = span_load(g, i);
        }
    }

    pub fn piers(&self) -> impl Iterator<Item = (DVec3, MemberState)> + '_ {
        self.graph.states()[..PIERS]
            .iter()
            .enumerate()
            .filter(|(i, _)| self.loads[*i].is_some())
            .map(|(i, &s)| {
                (
                    DVec3::new(f64::from(X - 4), f64::from(center(i)) + 0.5, 121.),
                    s,
                )
            })
    }

    pub fn standing(&self) -> usize {
        self.loads[..PIERS].iter().flatten().count()
    }

    pub fn pending(&self) -> bool {
        self.job.is_some()
    }

    // Only notch two of the six layers. No other support is targeted.
    fn notch(&self, scene: &mut Scene) {
        let grid = scene.grid_mut(self.grid).unwrap();
        let cells: Vec<_> = (133..=137)
            .flat_map(|z| course(PIERS / 2, z))
            .filter(|p| p.x < X - 1 && grid.voxel_solid(*p))
            .collect();
        if !cells.is_empty() {
            grid.carve_cells_with_colfunc(&cells, |_| crate::architecture::paint(0xb9_67_43));
        }
    }

    fn schedule(&mut self, scene: &Scene, works: &Works, limits: ChipLimits) -> io::Result<()> {
        let mut failures = (0..PIERS)
            .filter(|&i| self.loads[i].is_none() || self.graph.states()[i].failed())
            .filter_map(|i| self.sections[i].map(|z| (i, z)))
            .take(WAVE)
            .peekable();
        if failures.peek().is_none() {
            return Ok(());
        }
        let limits = ChipLimits {
            cells: WAVE * 2400,
            ..limits
        };
        let plan = TerrainDemolition::new(scene, self.grid, failures.flat_map(break_mask), limits)?
            .with_support(|p| p.z >= 160);
        let batch = works.chip_batch(works.backend);
        self.job = Some(plan.prepare_async(move |cut, t| batch.prepare(&cut.pieces, t, 2.)));
        Ok(())
    }

    pub fn step(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        works: &mut Works,
        chips: &TerrainChipping,
        trigger: bool,
    ) -> io::Result<()> {
        if trigger {
            self.notch(scene);
        }
        let g = scene.grid(self.grid).unwrap();
        if g.mutation_counter() != self.revision {
            // Even changes outside a pending mask can unload its supports.
            self.job = None;
            self.measure(g);
        }
        self.graph.step(&self.loads)?;
        if self.job.is_none() {
            self.schedule(scene, works, chips.limits)?;
        }
        let Some(job) = &mut self.job else {
            return Ok(());
        };
        let Some((cut, prepared)) = job.poll(world, scene, &chips.materials, 2048)? else {
            return Ok(());
        };
        self.job = None;
        let grid = scene.grid(self.grid).unwrap();
        if let Some(dust) = &mut works.dust {
            dust.emit(
                &cut.dust,
                DVec3::new(f64::from(X), 0., 135.),
                grid.transform,
                false,
            );
        }
        works.eject(world, grid.transform, cut.pieces, prepared, launch)?;
        self.measure(grid);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
