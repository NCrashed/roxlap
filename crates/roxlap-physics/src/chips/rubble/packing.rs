//! Round-robin admission. Only a successful projection retires a host prop.
use super::{Debris, PhysicsWorld, Placement, RubbleLayer, RubbleOutcome, Scene, TerrainMaterials};
use crate::{BodyId, BodyState, geometry::Solid};
use glam::{DQuat, DVec3, IVec3};
use std::{
    collections::HashMap,
    io,
    sync::{Arc, Weak},
};

/// Limits for one [packing pass](RubbleLayer::pack_next). Independent of
/// the layer's admission policy and of single-body placement methods.
#[derive(Clone, Copy, Debug)]
pub struct RubbleBudget {
    /// Maximum host slots visited, including filtered or moving bodies.
    pub scan: usize,
    /// Maximum projections. The first successful deposit ends the pass.
    pub attempts: usize,
    /// Total source voxels across projections. Skip larger pieces entirely.
    pub cells: u32,
    /// Minimum calls between attempts on a rejected body. Zero disables caching.
    pub retry_ticks: u32,
    /// Let [supported debris](PhysicsWorld::rest_debris) rest at its actual
    /// pose when another body blocks the rounded projection.
    pub rest_blocked: bool,
}

impl Default for RubbleBudget {
    fn default() -> Self {
        Self {
            scan: 32,
            attempts: 3,
            cells: 8192,
            retry_ticks: 120,
            rest_blocked: false,
        }
    }
}

#[derive(PartialEq)]
struct Pose(DVec3, DQuat);

impl From<BodyState> for Pose {
    fn from(state: BodyState) -> Self {
        Self(state.position, state.rotation)
    }
}

struct Rejection {
    tick: u64,
    pose: Pose,
    // Rebaking can change the fit even when the voxel count stays constant.
    // A weak reference identifies the bake without retaining the geometry.
    parts: Weak<[Arc<Solid>]>,
    revisions: (u64, u64),
    blocker: Option<(BodyId, Pose)>,
}

impl Rejection {
    fn waiting(
        &self,
        world: &PhysicsWorld,
        elapsed: u64,
        delay: u64,
        pose: &Pose,
        shape: &crate::VoxelShape,
        revisions: (u64, u64),
    ) -> bool {
        if elapsed < delay {
            return true;
        }
        if *pose != self.pose
            || revisions != self.revisions
            || !std::ptr::eq(self.parts.as_ptr(), Arc::as_ptr(&shape.parts))
        {
            return false;
        }
        let Some((id, previous)) = &self.blocker else {
            return true;
        };
        // A blocker can be reshaped without moving. Periodically recheck it.
        elapsed < 5 * delay && world.body(*id).is_some_and(|b| Pose::from(b) == *previous)
    }
}

#[derive(Default)]
pub(super) struct Packing {
    cursor: usize,
    tick: u64,
    deferred: HashMap<BodyId, Rejection>,
}

impl Packing {
    fn advance(&mut self, world: &PhysicsWorld, delay: u32) {
        self.tick += 1;
        if delay == 0 {
            self.deferred.clear();
        } else if self.tick.is_multiple_of(u64::from(delay)) {
            self.deferred.retain(|&id, _| world.body(id).is_some());
        }
    }
}

impl RubbleLayer {
    /// Forget the scan position and failed fits, for example when your
    /// foundation predicate changes independently of terrain edits.
    pub fn reset_packing(&mut self) {
        self.packing = Packing::default();
    }

    fn candidate<T>(
        &self,
        world: &PhysicsWorld,
        piece: &Debris<'_, T>,
        revisions: (u64, u64),
    ) -> Option<Pose> {
        if piece.shape.count() > self.policy.max_cells.min(self.budget.cells) {
            return None;
        }
        let b = world.body(piece.body)?;
        let pose = Pose::from(b);
        if self.packing.deferred.get(&piece.body).is_some_and(|last| {
            last.waiting(
                world,
                self.packing.tick - last.tick,
                u64::from(self.budget.retry_ticks),
                &pose,
                piece.shape,
                revisions,
            )
        }) {
            return None;
        }
        self.eligible(
            world,
            piece.body,
            b,
            Placement::Pack(self.policy.max_vertical_shift),
        )
        .then_some(pose)
    }

    fn defer<T>(
        &mut self,
        world: &mut PhysicsWorld,
        piece: &Debris<'_, T>,
        pose: Pose,
        revisions: (u64, u64),
        outcome: RubbleOutcome,
    ) {
        let blocker = if let RubbleOutcome::Occupied(other) = outcome {
            if self.budget.rest_blocked {
                world.rest_debris(piece.body, |grid, _| grid == self.base || grid == self.grid);
            }
            world.body(other).map(|state| (other, state.into()))
        } else {
            None
        };
        if self.budget.retry_ticks > 0 {
            self.packing.deferred.insert(
                piece.body,
                Rejection {
                    tick: self.packing.tick,
                    pose,
                    parts: Arc::downgrade(&piece.shape.parts),
                    revisions,
                    blocker,
                },
            );
        }
    }

    /// After [release](Self::release) returns `None`, scan a bounded part of
    /// the host slice once per solved tick. Return `None` from `offer` for
    /// props that must stay live. The support predicate is as for [try_pack](Self::try_pack).
    ///
    /// On `Some(i)` the body is gone. Call `props.swap_remove(i)` and retire
    /// that render instance. The next pass starts with its replacement.
    /// No sorting, copying or allocation of a candidate list is needed.
    /// Rejected fits wait for a change in pose, baked geometry, either grid
    /// or the obstructing body, subject to [the budget](RubbleBudget).
    ///
    /// # Errors
    /// As for [try_pack](Self::try_pack). A failed call retires no body.
    pub fn pack_next<P, T>(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        materials: &mut TerrainMaterials,
        props: &mut [P],
        mut offer: impl FnMut(&mut P) -> Option<Debris<'_, T>>,
        support: impl Fn(IVec3) -> bool,
    ) -> io::Result<Option<usize>> {
        let (base, layer) = self.grids(scene, materials)?;
        let revisions = (base.mutation_counter(), layer.mutation_counter());
        let mut left = self.budget;
        self.packing.advance(world, left.retry_ticks);
        for _ in 0..left.scan.min(props.len()) {
            if left.attempts == 0 || left.cells == 0 {
                break;
            }
            let index = self.packing.cursor % props.len();
            self.packing.cursor = index + 1;
            let Some(piece) = offer(&mut props[index]) else {
                continue;
            };
            let Some(pose) = self.candidate(world, &piece, revisions) else {
                continue;
            };
            let count = piece.shape.count();
            if count > left.cells {
                self.packing.cursor = index;
                break;
            }
            let outcome = self.try_pack_detailed(world, scene, materials, &piece, &support)?;
            if outcome == RubbleOutcome::Merged {
                self.packing.deferred.remove(&piece.body);
                self.packing.cursor = index;
                return Ok(Some(index));
            }
            self.defer(world, &piece, pose, revisions, outcome);
            left.cells -= count;
            left.attempts -= 1;
        }
        Ok(None)
    }
}
