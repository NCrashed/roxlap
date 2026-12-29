//! Merge resting fragments into a shared terrain grid without welding them
//! to the buildings that support them. The layer retains only voxel data
//! and the original downward contacts needed to reverse a deposit.
mod clearance;
mod packing;
pub use packing::RubbleBudget;
mod projection;
mod streaming;
use super::{
    FractureAction, TerrainFragments, TerrainMaterials, TerrainVoxel, changed_pages, plan,
};
use crate::{Debris, PhysicsWorld, invalid};
use glam::IVec3;
use roxlap_scene::{
    CHUNK_SIZE_Z, ColumnSpan, Grid, GridId, Scene, SceneInstance, Solidity, VoxColor, voxel_split,
};
use std::{collections::HashMap, io};

// VXL keeps only exposed colours. Remember hidden colours and physical
// materials as well, even after a neighbour covers the original surface.
type Colours = HashMap<IVec3, (VoxColor, u8)>;

#[derive(Clone)]
pub(super) struct Paint {
    scene: SceneInstance,
    chunks: HashMap<IVec3, Colours>,
}

impl Paint {
    pub(super) fn voxel(&self, at: IVec3) -> Option<TerrainVoxel> {
        let &(color, material) = self.chunks.get(&voxel_split(at).0)?.get(&at)?;
        Some(TerrainVoxel {
            at,
            color,
            material,
        })
    }

    fn insert(&mut self, v: TerrainVoxel) {
        self.chunks
            .entry(voxel_split(v.at).0)
            .or_default()
            .insert(v.at, (v.color, v.material));
    }
}

fn column(v: TerrainVoxel) -> ColumnSpan {
    let p = v.at;
    ColumnSpan {
        x: p.x,
        y: p.y,
        z0: p.z,
        z1: p.z,
        color: v.color,
    }
}

/// Rules for a whole rubble layer, including stones restored from a save.
/// The host can also filter which [`Debris`] to offer by material, tag or age.
/// Use [`Self::terrain`] for cleanup. The default retains manual lifting
/// for compatibility with [`RubbleLayer::new`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RubblePolicy {
    /// Largest source volume admitted by either deposit method. Must be positive.
    pub max_cells: u32,
    /// Maximum angular distance in degrees from a grid-aligned orientation
    /// (0..=45). Snap the whole piece rigidly about its bounds centre. With
    /// `None`, allow oblique deposits and resample individual cells.
    pub max_angle_degrees: Option<f64>,
    /// Maximum vertical correction for [`RubbleLayer::try_pack`], in cells (0..=2).
    pub max_vertical_shift: u8,
    /// Require full solver sleep even for [`RubbleLayer::try_pack`].
    pub require_sleep: bool,
    /// Permit [`RubbleLayer::lift`] on intact deposits. Cutting and loss
    /// of support always work, independently of this setting.
    pub allow_lift: bool,
}

impl RubblePolicy {
    /// Retire loose pieces into terrain that can be damaged or undermined.
    #[must_use]
    pub const fn terrain() -> Self {
        Self {
            max_cells: u32::MAX,
            max_angle_degrees: None,
            max_vertical_shift: 2,
            require_sleep: false,
            allow_lift: false,
        }
    }

    fn validate(self) -> io::Result<()> {
        if self.max_cells == 0 {
            return Err(invalid("rubble max_cells must be positive"));
        }
        if self.max_vertical_shift > 2 {
            return Err(invalid("rubble vertical shift must be in 0..=2"));
        }
        if self
            .max_angle_degrees
            .is_some_and(|angle| !(0.0..=45.0).contains(&angle))
        {
            return Err(invalid("rubble angle must be in 0..=45 degrees"));
        }
        Ok(())
    }
}

impl Default for RubblePolicy {
    fn default() -> Self {
        Self {
            allow_lift: true,
            ..Self::terrain()
        }
    }
}

/// Outcome of an attempt to merge a loose fragment into terrain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RubbleOutcome {
    /// The source body was retired. Discard its editable volume and visual instance.
    Merged,
    /// Another body's geometry occupies the proposed cells. Retry later even if
    /// the fragment and terrain are unchanged.
    Occupied(crate::BodyId),
    /// The motion, attachment, projection or support checks failed.
    Rejected,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Placement {
    Exact,
    Pack(u8),
}

enum Contact {
    Overlap,
    Air,
    Supported(Vec<IVec3>),
}

#[derive(Clone)]
struct Stone {
    cells: Vec<IVec3>,
    feet: Vec<IVec3>,
    // Streaming works on stone bounds and chunk keys, never all cells each tick.
    chunks: Vec<IVec3>,
    lo: IVec3,
    hi: IVec3,
}

impl Stone {
    fn new(cells: Vec<IVec3>, feet: Vec<IVec3>) -> Self {
        let (mut lo, mut hi) = (IVec3::MAX, IVec3::MIN);
        let mut chunks = Vec::new();
        for &p in &cells {
            lo = lo.min(p);
            hi = hi.max(p);
            let at = voxel_split(p).0;
            if chunks.last() != Some(&at) {
                chunks.push(at);
            }
        }
        chunks.sort_unstable_by_key(IVec3::to_array);
        chunks.dedup();
        Self {
            cells,
            feet,
            chunks,
            lo,
            hi,
        }
    }

    fn fit(
        base: &Grid,
        layer: &Grid,
        voxels: &mut [TerrainVoxel],
        policy: Solidity,
        support: impl Fn(IVec3) -> bool,
        mode: Placement,
    ) -> Option<Self> {
        if let Some(passable) = policy.passable
            && voxels.iter().any(|v| passable(v.color))
        {
            return None;
        }
        let limit = match mode {
            Placement::Exact => 0,
            Placement::Pack(shift) => i32::from(shift),
        };
        let (dz, feet) = Self::surface(base, layer, voxels, policy, support, limit)?;
        let cells: Vec<_> = voxels
            .iter_mut()
            .map(|v| {
                v.at.z += dz;
                v.at
            })
            .collect();
        (mode != Placement::Exact || connected(&cells)).then(|| Self::new(cells, feet))
    }

    fn surface(
        base: &Grid,
        layer: &Grid,
        voxels: &[TerrainVoxel],
        policy: Solidity,
        support: impl Fn(IVec3) -> bool,
        limit: i32,
    ) -> Option<(i32, Vec<IVec3>)> {
        let mut dz = 0;
        // Walk only towards the first clear surface. Never jump through
        // an obstacle to reach another floor or move an object sideways.
        loop {
            let points = voxels.iter().map(|v| v.at + IVec3::Z * dz);
            match Self::contact(base, layer, points, policy, &support)? {
                Contact::Overlap if dz <= 0 && dz > -limit => dz -= 1,
                Contact::Air if dz >= 0 && dz < limit => dz += 1,
                Contact::Supported(feet) => return Some((dz, feet)),
                _ => return None,
            }
        }
    }

    fn contact(
        base: &Grid,
        layer: &Grid,
        points: impl Iterator<Item = IVec3> + Clone,
        policy: Solidity,
        support: &impl Fn(IVec3) -> bool,
    ) -> Option<Contact> {
        if points.clone().any(|p| Self::reserved(base, p)) {
            return None;
        }
        if points
            .clone()
            .any(|p| base.voxel_solid(p) || layer.voxel_solid(p))
        {
            return Some(Contact::Overlap);
        }
        let feet: Vec<_> = points
            .map(|p| p + IVec3::Z)
            .filter(|&p| {
                plan::blocks(layer, p, policy) || (plan::blocks(base, p, policy) && support(p))
            })
            .collect();
        Some(if feet.is_empty() {
            Contact::Air
        } else {
            Contact::Supported(feet)
        })
    }

    fn reserved(base: &Grid, at: IVec3) -> bool {
        let (chunk, local) = voxel_split(at);
        local.z == CHUNK_SIZE_Z - 1 || base.archived_chunk(chunk).is_some()
    }

    fn disturbed(&self, base: &Grid, layer: &Grid, edited: bool, policy: Solidity) -> bool {
        // Only earlier stones could have supplied these contacts. New
        // neighbours cannot create cycles that keep a stack aloft.
        self.feet
            .iter()
            .any(|&p| !plan::blocks(base, p, policy) && !plan::blocks(layer, p, policy))
            || (edited && self.cells.iter().any(|&p| !layer.voxel_solid(p)))
    }
}

fn connected(cells: &[IVec3]) -> bool {
    let mut unseen: std::collections::HashSet<_> = cells.iter().copied().collect();
    let mut stack = vec![cells[0]];
    unseen.remove(&cells[0]);
    while let Some(p) = stack.pop() {
        stack.extend(plan::neighbors(p).filter(|q| unseen.remove(q)));
    }
    unseen.is_empty()
}

// Keep a monotonic version across eviction and reload. An old collider
// job or queued contact at this address must never match a replacement.
fn layer_remove(layer: &mut Grid, at: IVec3) {
    layer.chunks.remove(&at);
    layer.bump_chunk_version(at);
}

impl PhysicsWorld {
    fn free_fragment(&self, id: crate::BodyId) -> bool {
        id.0 != self.fixed
            && !self.attached(id)
            && self
                .fractures
                .get(&id)
                .is_none_or(|job| job.strong_count() == 0)
    }
}

/// Reversible static debris on a resident landscape. All deposited stones
/// share one editable grid and its terrain colliders. Keep the same scene,
/// physics world and material map for the lifetime of the layer. The host
/// may carve cells from the layer, but must leave insertion to this type.
pub struct RubbleLayer {
    /// Per-call limits for [automatic packing](Self::pack_next).
    pub budget: RubbleBudget,
    packing: packing::Packing,
    policy: RubblePolicy,
    scene: SceneInstance,
    base: GridId,
    grid: GridId,
    stones: Vec<Stone>,
    revisions: (u64, u64),
    stream: Option<Box<streaming::Stream>>,
}

impl RubbleLayer {
    /// Add an empty grid aligned with the ground, before creating any render mirror.
    ///
    /// # Errors
    /// Returns an error when the ground grid does not exist.
    pub fn new(scene: &mut Scene, base: GridId) -> io::Result<Self> {
        Self::with_policy(scene, base, RubblePolicy::default())
    }

    /// Create a layer with explicit admission and interaction rules. Configure
    /// these again before loading. A save holds geometry, not game rules.
    ///
    /// # Errors
    /// Returns an error for invalid limits or a missing foundation.
    pub fn with_policy(scene: &mut Scene, base: GridId, policy: RubblePolicy) -> io::Result<Self> {
        policy.validate()?;
        let g = scene
            .grid(base)
            .ok_or_else(|| invalid("missing rubble foundation"))?;
        let revision = g.mutation_counter();
        let grid = scene.add_grid(g.transform);
        Ok(Self {
            budget: RubbleBudget::default(),
            packing: packing::Packing::default(),
            policy,
            scene: scene.instance(),
            base,
            grid,
            stones: Vec::new(),
            revisions: (revision, 0),
            stream: None,
        })
    }

    /// Rules used for new deposits and manual lifting.
    #[must_use]
    pub fn policy(&self) -> RubblePolicy {
        self.policy
    }

    /// Update admission rules for future deposits. Changes to `allow_lift`
    /// also affect existing deposits, including those restored from disk.
    /// Clears cached packing decisions without reprojecting existing voxels.
    ///
    /// # Errors
    /// Invalid limits leave the previous rules intact.
    pub fn set_policy(&mut self, policy: RubblePolicy) -> io::Result<()> {
        policy.validate()?;
        self.policy = policy;
        self.reset_packing();
        Ok(())
    }

    /// The editable rubble grid. It uses the ground's local coordinates.
    #[must_use]
    pub fn grid(&self) -> GridId {
        self.grid
    }

    /// Number of original bodies in resident terrain, excluding [archived](Self::archived) stones.
    #[must_use]
    pub fn len(&self) -> usize {
        self.stones.len()
    }

    /// Number of voxels in resident stones, excluding archived deposits.
    #[must_use]
    pub fn voxel_count(&self) -> usize {
        self.stones.iter().map(|s| s.cells.len()).sum()
    }

    /// Whether this layer has no resident stones.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.stones.is_empty()
    }

    fn grids<'a>(
        &self,
        scene: &'a Scene,
        materials: &TerrainMaterials,
    ) -> io::Result<(&'a Grid, &'a Grid)> {
        let base = scene
            .grid(self.base)
            .ok_or_else(|| invalid("missing rubble foundation"))?;
        let layer = scene
            .grid(self.grid)
            .ok_or_else(|| invalid("missing rubble layer"))?;
        if scene.instance() != self.scene || base.transform != layer.transform {
            return Err(invalid(
                "rubble layer belongs to a different scene or transform",
            ));
        }
        match materials.rubble.get(&self.grid) {
            Some(paint) if paint.scene == self.scene => {}
            None if self.is_empty() => {}
            _ => return Err(invalid("wrong rubble material map")),
        }
        Ok((base, layer))
    }

    /// Offer a sleeping fragment after calling [release](Self::release).
    /// The predicate selects fixed foundation cells directly below it in
    /// grid-local +Z. Settled stones can support later deposits.
    ///
    /// On success the body has been removed. Drop its visual instance and
    /// editable volume. A refusal leaves the source intact. Moving, pinned,
    /// suspended or fracturing pieces never qualify. Projection requires
    /// matching voxel sizes, only blocking colours, a connected result,
    /// at most 5% volume change and a sampling box of at most 65,536 cells.
    /// Cold chunks remain reserved until their last deposit is loaded.
    ///
    /// # Errors
    /// Rejects inconsistent geometry, expired handles or a different scene.
    pub fn try_settle<T>(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        materials: &mut TerrainMaterials,
        fragment: &Debris<'_, T>,
        support: impl Fn(IVec3) -> bool,
    ) -> io::Result<bool> {
        Ok(
            self.deposit(world, scene, materials, fragment, support, Placement::Exact)?
                == RubbleOutcome::Merged,
        )
    }

    /// Check the body's motion, contacts and attachments without scanning its
    /// voxels. Call after a solved tick. [`Self::try_pack`] rechecks eligibility
    /// and requires actual solid support at the new voxel positions.
    #[must_use]
    pub fn ready_to_pack(&self, world: &PhysicsWorld, id: crate::BodyId) -> bool {
        world.body(id).is_some_and(|pose| {
            self.eligible(
                world,
                id,
                pose,
                Placement::Pack(self.policy.max_vertical_shift),
            )
        })
    }

    fn eligible(
        &self,
        world: &PhysicsWorld,
        id: crate::BodyId,
        pose: crate::BodyState,
        mode: Placement,
    ) -> bool {
        let stable = match mode {
            Placement::Exact => {
                pose.sleeping && (world.sim.bodies[id.0].is_dynamic() || world.resting_debris(id))
            }
            Placement::Pack(_) => {
                pose.sleeping
                    || (!self.policy.require_sleep && world.quiet_on(id, self.base, self.grid))
            }
        };
        stable && !pose.suspended && world.free_fragment(id)
    }

    /// Like [`Self::try_settle`], also accept a sleeping fragment parked by
    /// [`crate::DebrisStream`] or a quiet body with sustained low velocity and
    /// a solved supporting contact. Close a vertical gap or penetration of
    /// at most two grid cells. Each source voxel, including its material,
    /// is placed once in a face-connected deposit. If a centre cannot be
    /// matched within two cells before vertical adjustment, refuse the
    /// whole fragment. Use only for debris, on stable ground. A
    /// successful deposit can only be lifted when the layer permits it.
    ///
    /// # Errors
    /// As for [`Self::try_settle`].
    pub fn try_pack<T>(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        materials: &mut TerrainMaterials,
        fragment: &Debris<'_, T>,
        support: impl Fn(IVec3) -> bool,
    ) -> io::Result<bool> {
        Ok(
            self.try_pack_detailed(world, scene, materials, fragment, support)?
                == RubbleOutcome::Merged,
        )
    }

    /// Like [`Self::try_pack`], distinguishing temporary obstruction by
    /// another body from a failed fit. Neither refusal changes the scene.
    ///
    /// # Errors
    /// As for [`Self::try_settle`].
    pub fn try_pack_detailed<T>(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        materials: &mut TerrainMaterials,
        fragment: &Debris<'_, T>,
        support: impl Fn(IVec3) -> bool,
    ) -> io::Result<RubbleOutcome> {
        self.deposit(
            world,
            scene,
            materials,
            fragment,
            support,
            Placement::Pack(self.policy.max_vertical_shift),
        )
    }

    // A cut must release affected stones before any new deposit relies on them.
    fn awaiting_release(&self, base: &Grid, layer: &Grid) -> bool {
        !self.is_empty() && self.revisions != (base.mutation_counter(), layer.mutation_counter())
    }

    fn deposit<T>(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        materials: &mut TerrainMaterials,
        fragment: &Debris<'_, T>,
        support: impl Fn(IVec3) -> bool,
        mode: Placement,
    ) -> io::Result<RubbleOutcome> {
        fragment.validate()?;
        let id = fragment.body;
        let pose = world
            .body(id)
            .ok_or_else(|| invalid("expired rubble body"))?;
        if fragment.shape.count() > self.policy.max_cells || !self.eligible(world, id, pose, mode) {
            return Ok(RubbleOutcome::Rejected);
        }
        let (base, layer) = self.grids(scene, materials)?;
        if self.awaiting_release(base, layer) {
            return Ok(RubbleOutcome::Rejected);
        }
        let Some(mut voxels) = projection::project(
            fragment,
            pose,
            layer.transform,
            mode,
            self.policy.max_angle_degrees,
        ) else {
            return Ok(RubbleOutcome::Rejected);
        };
        let Some(stone) = Stone::fit(
            base,
            layer,
            &mut voxels,
            world.terrain.policy,
            support,
            mode,
        ) else {
            return Ok(RubbleOutcome::Rejected);
        };
        if self
            .stream
            .as_ref()
            .is_some_and(|stream| stream.reserved(&stone))
        {
            return Ok(RubbleOutcome::Rejected);
        }
        if let Some(other) = stone.blocker(world, id, layer.transform) {
            return Ok(RubbleOutcome::Occupied(other));
        }
        self.revisions.0 = base.mutation_counter();
        world.remove(id);
        self.install(world, scene, materials, stone, voxels);
        Ok(RubbleOutcome::Merged)
    }

    fn install(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        materials: &mut TerrainMaterials,
        stone: Stone,
        voxels: Vec<TerrainVoxel>,
    ) {
        let layer = scene.grid_mut(self.grid).unwrap();
        let changes = changed_pages(layer, &stone.cells, world.terrain.policy.passable.is_some());
        let map = materials.rubble.entry(self.grid).or_insert_with(|| Paint {
            scene: self.scene,
            chunks: HashMap::new(),
        });
        let spans: Vec<_> = voxels
            .into_iter()
            .map(|v| {
                map.insert(v);
                column(v)
            })
            .collect();
        layer.set_columns(&spans);
        self.revisions.1 = layer.mutation_counter();
        world.terrain.patch(
            &mut world.sim,
            scene,
            self.grid,
            &changes,
            crate::terrain::Patch::Deposit,
        );
        self.stones.push(stone);
    }

    /// Lift one intact stone by a grid-local cell, for example to grab or
    /// push it. Returns `None` if lifting is disabled, the cell is empty or the stone is already
    /// cut and waiting for [release](Self::release). Call release on the
    /// following ticks to wake anything that was resting on this stone.
    ///
    /// # Errors
    /// Rejects missing grids, a different scene or a replaced material map.
    pub fn lift(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        materials: &mut TerrainMaterials,
        at: IVec3,
    ) -> io::Result<Option<super::TerrainPiece>> {
        let (_, layer) = self.grids(scene, materials)?;
        if !self.policy.allow_lift {
            return Ok(None);
        }
        let Some(index) = self.stones.iter().position(|s| s.cells.contains(&at)) else {
            return Ok(None);
        };
        if self.stones[index]
            .cells
            .iter()
            .any(|&p| !layer.voxel_solid(p))
        {
            return Ok(None);
        }
        let mut cut = self.extract(index, world, scene, materials);
        debug_assert_eq!(cut.pieces.len(), 1);
        Ok(cut.pieces.pop())
    }

    /// Reopen at most one edited or undermined stone. Call after terrain
    /// edits and before accepting new deposits each tick. Return surviving
    /// face-connected islands to the host for ordinary fragment spawning.
    /// Removed cells never come back. A result with no pieces means the
    /// entire stone was destroyed.
    ///
    /// # Errors
    /// Rejects missing grids, a different scene or a replaced material map.
    pub fn release(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        materials: &mut TerrainMaterials,
    ) -> io::Result<Option<TerrainFragments>> {
        let (base, layer) = self.grids(scene, materials)?;
        let current = (base.mutation_counter(), layer.mutation_counter());
        if self.revisions == current {
            return Ok(None);
        }
        let edited = self.revisions.1 != current.1;
        let Some(index) = self
            .stones
            .iter()
            .position(|s| s.disturbed(base, layer, edited, world.terrain.policy))
        else {
            self.revisions = current;
            return Ok(None);
        };
        Ok(Some(self.extract(index, world, scene, materials)))
    }

    fn extract(
        &mut self,
        index: usize,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        materials: &mut TerrainMaterials,
    ) -> TerrainFragments {
        let layer = scene.grid(self.grid).unwrap();
        let stone = &self.stones[index];
        let mask: Vec<_> = stone
            .cells
            .iter()
            .copied()
            .filter(|&p| layer.voxel_solid(p))
            .map(|p| (p, FractureAction::Detach(1)))
            .collect();
        let mut cut = plan::partition(&mask, |p| materials.deposited(self.grid, p).unwrap());
        for piece in &mut cut.pieces {
            piece.loose = true;
        }
        cut.commit(
            world,
            scene,
            self.grid,
            materials,
            VoxColor::BEDROCK_FALLBACK,
        );
        let map = materials.rubble.get_mut(&self.grid).unwrap();
        let removed = self.stones.remove(index);
        for p in removed.cells {
            map.chunks.get_mut(&voxel_split(p).0).unwrap().remove(&p);
        }
        for at in removed.chunks {
            if map.chunks[&at].is_empty() {
                map.chunks.remove(&at);
                layer_remove(scene.grid_mut(self.grid).unwrap(), at);
            }
        }
        // Leave the revision pending to propagate lost contacts up the pile.
        cut
    }
}

#[cfg(test)]
mod tests;
