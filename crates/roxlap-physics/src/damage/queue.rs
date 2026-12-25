//! Limit the number and total source size of contact-driven fracture attempts.
use super::{BodyId, Crack, FractureMaterial, Impact, VoxelShape, VoxelVolume, positive};
use crate::geometry::Solid;
use std::{
    collections::{HashMap, VecDeque, hash_map::Entry},
    sync::{Arc, Weak},
};

/// Work allowed in one [`FractureQueue::next_batch`] call.
/// A zero in either field pauses dispatch but still collects contacts.
#[derive(Clone, Copy, Debug)]
pub struct FractureBudget {
    /// Maximum number of distinct bodies to process.
    pub bodies: usize,
    /// Sum of occupied cells in the source bodies. A larger first body
    /// runs alone so it cannot starve the rest of the queue.
    pub cells: usize,
}

impl Default for FractureBudget {
    fn default() -> Self {
        Self {
            bodies: 2,
            cells: 4096,
        }
    }
}

struct Pending {
    crack: Crack,
    // Snapshot identity only. Do not retain the geometry of unloaded bodies.
    parts: Weak<[Arc<Solid>]>,
    cells: usize,
}

impl Pending {
    fn current(&self, grid: &VoxelVolume, shape: &VoxelShape) -> bool {
        self.parts.ptr_eq(&Arc::downgrade(&shape.parts))
            && grid.material(self.crack.cell) == Some(self.crack.material)
    }
}

/// A FIFO of body-local contacts. Keep one per physics world and poll after
/// every successful step, including steps with no new hits. Each eligible
/// body holds at most one place, even if it contacts many neighbours.
#[derive(Default)]
pub struct FractureQueue {
    waiting: VecDeque<Pending>,
    slots: HashMap<BodyId, usize>,
}

impl FractureQueue {
    /// Distinct bodies still waiting for a fracture attempt.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.waiting.len()
    }

    /// Pick the strongest qualifying hit per body, preserving the order in
    /// which bodies first qualified. Supply the current grid and baked shape
    /// for each eligible body, and `None` for missing or excluded bodies.
    /// Rebaking a shape invalidates its waiting hit. Cloning the shape or
    /// moving the body preserves it. Keep the same material rules throughout.
    ///
    /// Apply each returned hit immediately with [`crate::PhysicsWorld::fracture_volume`]
    /// and a one-hit slice, or submit it to [`crate::PhysicsWorld::fracture_async`].
    /// Selection does not evaluate the crack pattern,
    /// edit geometry or reserve new bodies. Budgets cover attempts, including
    /// patterns that remove no cells.
    #[must_use]
    pub fn next_batch<'a, 'm>(
        &mut self,
        hits: &[Impact],
        volume: impl Fn(BodyId) -> Option<(&'a VoxelVolume, &'a VoxelShape)>,
        material: impl Fn(u8) -> Option<FractureMaterial<'m>>,
        budget: FractureBudget,
    ) -> Vec<Impact> {
        self.next_batch_with_limit(hits, volume, material, budget, usize::MAX)
    }

    /// Like [`Self::next_batch`], but defer individual bodies above
    /// `max_body_cells` regardless of remaining batch capacity. Pass
    /// `budget.cells` while a worker is busy to let small bodies pass. Resume
    /// normal dispatch when the worker is free so large bodies get a turn.
    #[must_use]
    pub fn next_batch_with_limit<'a, 'm>(
        &mut self,
        hits: &[Impact],
        volume: impl Fn(BodyId) -> Option<(&'a VoxelVolume, &'a VoxelShape)>,
        material: impl Fn(u8) -> Option<FractureMaterial<'m>>,
        budget: FractureBudget,
        max_body_cells: usize,
    ) -> Vec<Impact> {
        self.waiting
            .retain(|p| volume(p.crack.hit.body).is_some_and(|(g, s)| p.current(g, s)));
        self.slots.clear();
        self.slots.extend(
            self.waiting
                .iter()
                .enumerate()
                .map(|(i, p)| (p.crack.hit.body, i)),
        );
        for &hit in hits {
            if let Some((grid, shape)) = volume(hit.body)
                && positive(hit.impulse)
                && let Some((crack, _)) = shape.strike(grid, hit, &material)
            {
                self.offer(crack, shape);
            }
        }
        self.dispatch(budget, max_body_cells)
    }

    fn offer(&mut self, crack: Crack, shape: &VoxelShape) {
        match self.slots.entry(crack.hit.body) {
            Entry::Occupied(slot) => {
                let pending = &mut self.waiting[*slot.get()];
                if crack.hit.impulse >= pending.crack.hit.impulse {
                    pending.crack = crack;
                }
            }
            Entry::Vacant(slot) => {
                slot.insert(self.waiting.len());
                self.waiting.push_back(Pending {
                    crack,
                    parts: Arc::downgrade(&shape.parts),
                    cells: shape.count() as usize,
                });
            }
        }
    }

    fn dispatch(&mut self, mut budget: FractureBudget, limit: usize) -> Vec<Impact> {
        let mut batch = Vec::new();
        let mut next = 0;
        while batch.len() < budget.bodies && budget.cells > 0 {
            let Some(front) = self.waiting.get(next) else {
                break;
            };
            if front.cells > limit {
                next += 1;
                continue;
            }
            if !batch.is_empty() && front.cells > budget.cells {
                break;
            }
            budget.cells = budget.cells.saturating_sub(front.cells);
            batch.push(self.waiting.remove(next).unwrap().crack.hit);
        }
        batch
    }
}
