//! Material-aware terrain cuts. Impacts and demolition plan before committing
//! and load cold pages off-thread. The interactive brush edits synchronously.
pub(crate) mod plan;
mod rubble;
use crate::{PhysicsWorld, TerrainImpact, geometry::PAGE, positive};
use glam::IVec3;
pub use plan::{AsyncDemolition, TerrainBrush, TerrainDemolition};
use roxlap_scene::{Grid, GridId, Scene, Texture3D, VoxColor, archive::ArchivedChunk, voxel_split};
pub use rubble::{RubbleBudget, RubbleLayer, RubbleOutcome, RubblePolicy};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    io, thread,
};

pub(crate) type Changes = BTreeMap<[i32; 3], (u64, BTreeSet<[i32; 3]>)>;

/// What happens to a cell reached through the struck material.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FractureAction {
    /// Stop propagation here.
    Keep,
    /// Remove as dust or particles.
    Crush,
    /// Extract connected cells with this label as one piece.
    Detach(u16),
}

/// A terrain material's impact threshold and damage stencil.
#[derive(Clone, Copy)]
pub struct ChipMaterial<'a> {
    /// Minimum point impulse in N·s, inclusive.
    pub threshold: f64,
    /// Limit along each axis, in cells.
    pub radius: u16,
    /// Minimum estimated work per cut cell in joules.
    pub joules_per_cell: f64,
    /// Offset in the struck face, +Z into the terrain. The hit cell is zero.
    pub pattern: &'a dyn Fn(&TerrainImpact, IVec3) -> FractureAction,
}

impl ChipMaterial<'_> {
    fn allowance(self, hit: &TerrainImpact, cap: usize) -> usize {
        if !positive(self.threshold)
            || hit.impulse < self.threshold
            || !positive(self.joules_per_cell)
            || !positive(hit.energy())
        {
            return 0;
        }
        cap.min((hit.energy() / self.joules_per_cell) as usize)
    }
}

#[derive(Clone)]
struct Region {
    texture: Option<Texture3D>,
    lo: IVec3,
    hi: IVec3,
    id: u8,
}

/// Sparse physical material regions owned by the host. A uniform grid costs
/// one entry. Boxes apply to buried cells and future edits at those positions.
#[derive(Default)]
pub struct TerrainMaterials {
    interiors: HashMap<u8, Texture3D>,
    // Only opt-in rubble grids pay for individual, removable overrides.
    rubble: HashMap<GridId, rubble::Paint>,
    defaults: HashMap<GridId, u8>,
    regions: HashMap<(GridId, IVec3), Vec<Region>>,
}

impl TerrainMaterials {
    pub(crate) fn subset(&self, id: GridId, keys: impl Iterator<Item = IVec3>) -> Self {
        let mut paint = Self::default();
        paint.interiors.clone_from(&self.interiors);
        if let Some(&material) = self.defaults.get(&id) {
            paint.set_default(id, material);
        }
        for at in keys {
            let key = (id, at);
            if let Some(regions) = self.regions.get(&key) {
                paint.regions.insert(key, regions.clone());
            }
        }
        paint
    }

    /// Assign a constant colour or a volume sampled in signed grid-local
    /// coordinates. The pattern continues across chunks and painted boxes.
    /// Without an assignment, impacts use the colour of the struck face.
    pub fn set_interior(&mut self, id: u8, texture: impl Into<Texture3D>) {
        self.interiors.insert(id, texture.into());
    }

    /// Colour for a newly exposed cell. Deposited rubble retains its original
    /// colour. A box override takes precedence over the material texture.
    #[must_use]
    pub fn interior_at(&self, grid: GridId, p: IVec3, fallback: VoxColor) -> VoxColor {
        self.resolve(grid, p, None, || fallback).color
    }

    fn resolve(
        &self,
        grid: GridId,
        at: IVec3,
        surface: Option<VoxColor>,
        fallback: impl FnOnce() -> VoxColor,
    ) -> TerrainVoxel {
        if let Some(cell) = self.deposited(grid, at) {
            return cell;
        }
        let region = self.region(grid, at);
        let material = self.material(grid, region);
        let color = surface.unwrap_or_else(|| {
            if let Some(Region {
                lo,
                texture: Some(texture),
                ..
            }) = region
            {
                return texture.sample(at.wrapping_sub(*lo));
            }
            self.interiors
                .get(&material)
                .map_or_else(fallback, |t| t.sample(at))
        });
        TerrainVoxel {
            at,
            color,
            material,
        }
    }

    /// Set the fallback for a grid. The initial default is zero.
    pub fn set_default(&mut self, grid: GridId, id: u8) {
        self.defaults.insert(grid, id);
    }

    /// Paint an inclusive grid-local region. Overlaps favour the most recent box.
    pub fn paint(&mut self, grid: GridId, a: IVec3, b: IVec3, id: u8) {
        self.add_region(grid, a, b, id, None);
    }

    /// As [`Self::paint`], but sample this texture relative to the minimum
    /// corner of the entire box. Useful for separate trunks of the same wood.
    pub fn paint_textured(&mut self, grid: GridId, a: IVec3, b: IVec3, id: u8, texture: Texture3D) {
        self.add_region(grid, a, b, id, Some(texture));
    }

    fn add_region(&mut self, grid: GridId, a: IVec3, b: IVec3, id: u8, texture: Option<Texture3D>) {
        let region = Region {
            lo: a.min(b),
            hi: a.max(b),
            id,
            texture,
        };
        let lo = voxel_split(region.lo).0;
        let hi = voxel_split(region.hi).0;
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    self.regions
                        .entry((grid, IVec3::new(x, y, z)))
                        .or_default()
                        .push(region.clone());
                }
            }
        }
    }

    fn deposited(&self, grid: GridId, p: IVec3) -> Option<TerrainVoxel> {
        self.rubble.get(&grid)?.voxel(p)
    }

    /// Query the material without touching the geometry or the disk.
    #[must_use]
    pub fn at(&self, grid: GridId, p: IVec3) -> u8 {
        if let Some(cell) = self.deposited(grid, p) {
            return cell.material;
        }
        self.material(grid, self.region(grid, p))
    }

    fn material(&self, grid: GridId, region: Option<&Region>) -> u8 {
        region.map_or_else(|| self.defaults.get(&grid).copied().unwrap_or(0), |r| r.id)
    }

    fn region(&self, grid: GridId, p: IVec3) -> Option<&Region> {
        self.regions.get(&(grid, voxel_split(p).0)).and_then(|v| {
            v.iter()
                .rev()
                .find(|r| p.cmpge(r.lo).all() && p.cmple(r.hi).all())
        })
    }
}

/// Work limits per accepted impact. Larger detached structures stay in the grid.
#[derive(Clone, Copy, Debug)]
pub struct ChipLimits {
    /// Maximum cells directly taken by a mask.
    pub cells: usize,
    /// Maximum size of one unsupported island. Zero disables secondary collapse.
    pub loose: usize,
    /// Shared solid-cell budget for all structural searches.
    pub search: usize,
    /// Maximum queued contacts, including a contact waiting for disk.
    pub pending: usize,
}

impl Default for ChipLimits {
    fn default() -> Self {
        Self {
            cells: 1024,
            loose: 8192,
            search: 16384,
            pending: 16,
        }
    }
}

/// One removed voxel, before the cut.
#[derive(Clone, Copy, Debug)]
pub struct TerrainVoxel {
    /// Signed grid-local coordinate.
    pub at: IVec3,
    /// Original surface colour or fallback for buried material.
    pub color: VoxColor,
    /// Physical material ID.
    pub material: u8,
}

/// One six-connected group. Cells are disjoint across pieces and dust.
pub struct TerrainPiece {
    /// Occupied cells in source coordinates.
    pub cells: Vec<TerrainVoxel>,
    /// True for a structure separated from its supports by this cut.
    pub loose: bool,
}

impl TerrainPiece {
    /// Preserve cell offsets, colours and physical IDs relative to a new pivot.
    /// The returned grid position is the world placement of that pivot before
    /// applying the grid transform.
    #[must_use]
    pub fn to_volume(&self, pivot: IVec3) -> (IVec3, crate::VoxelVolume) {
        let origin = self.cells.first().map_or(IVec3::ZERO, |c| c.at);
        let mut volume = crate::VoxelVolume::default();
        for cell in &self.cells {
            let at = pivot + (cell.at - origin);
            volume.set_voxel(at, Some(cell.color));
            volume.set_material(at, cell.material);
        }
        (origin, volume)
    }
}

/// A committed cut. The host chooses how to simulate or draw each piece.
pub struct TerrainCut {
    /// Contact that caused the cut.
    pub hit: TerrainImpact,
    /// Cells crushed by the pattern.
    pub dust: Vec<TerrainVoxel>,
    /// Extracted chips and unsupported structures.
    pub pieces: Vec<TerrainPiece>,
    /// Number of 16³ collision pages patched immediately.
    pub rebuilt_pages: usize,
}

/// All cells taken by one scripted demolition, grouped before the terrain edit.
#[derive(Default)]
pub struct TerrainFragments {
    /// Cells marked for dust or particle effects.
    pub dust: Vec<TerrainVoxel>,
    /// Connected labelled fragments followed by detached structures.
    pub pieces: Vec<TerrainPiece>,
    /// Number of 16³ collision pages rebuilt in place.
    pub rebuilt_pages: usize,
}

impl TerrainFragments {
    fn commit(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        id: GridId,
        materials: &TerrainMaterials,
        fallback: VoxColor,
    ) {
        let cells: Vec<_> = self
            .dust
            .iter()
            .chain(self.pieces.iter().flat_map(|p| &p.cells))
            .map(|v| v.at)
            .collect();
        self.rebuilt_pages = world.carve_cells(scene, id, &cells, |p| {
            materials.interior_at(id, p, fallback)
        });
    }
}

impl PhysicsWorld {
    /// Carve resident voxels and refresh just the affected collision pages.
    /// Use for scripted cuts without detached pieces. As with
    /// [`Grid::carve_cells_with_colfunc`], the caller owns the material map.
    /// Returns the number of immediately patched pages. Missing grids are a
    /// no-op. Unrelated prior edits still cause the normal asynchronous rebuild.
    pub fn carve_cells(
        &mut self,
        scene: &mut Scene,
        id: GridId,
        cells: &[IVec3],
        paint: impl FnMut(IVec3) -> VoxColor,
    ) -> usize {
        let Some(grid) = scene.grid_mut(id) else {
            return 0;
        };
        let changes = changed_pages(grid, cells, self.terrain.policy.passable.is_some());
        grid.carve_cells_with_colfunc(cells, paint);
        self.terrain.patch(
            &mut self.sim,
            scene,
            id,
            &changes,
            crate::terrain::Patch::Cut,
        )
    }
}

fn changed_pages(grid: &Grid, cells: &[IVec3], color_sensitive: bool) -> Changes {
    let mut changes = Changes::new();
    for &p in cells {
        let (chunk, local) = voxel_split(p);
        let (_, pages) = changes
            .entry(chunk.to_array())
            .or_insert_with(|| (grid.chunk_version(chunk), BTreeSet::new()));
        pages.insert((local.as_ivec3() / PAGE * PAGE).to_array());
        // Revealing a previously buried face can change collision when
        // the solidity policy tests the colour of visible voxels.
        if color_sensitive {
            for q in plan::neighbors(p) {
                let (other, pos) = voxel_split(q);
                if other == chunk {
                    pages.insert((pos.as_ivec3() / PAGE * PAGE).to_array());
                }
            }
        }
    }
    changes
}

// Pin all observed disk pages across retries, including the cold one.
#[derive(Default)]
struct Reads(HashMap<IVec3, (u64, Option<ArchivedChunk>)>);

impl Reads {
    fn observe(&mut self, grid: &Grid, chunk: IVec3) -> Option<&ArchivedChunk> {
        self.0
            .entry(chunk)
            .or_insert_with(|| {
                (
                    grid.chunk_version(chunk),
                    grid.archived_chunk(chunk).cloned(),
                )
            })
            .1
            .as_ref()
    }

    fn current(&self, grid: &Grid) -> bool {
        self.0
            .iter()
            .all(|(at, (v, _))| grid.chunk_version(*at) == *v)
    }
}

#[derive(Default)]
struct Loading(Option<thread::JoinHandle<io::Result<()>>>);

impl Loading {
    fn start(&mut self, page: ArchivedChunk) -> io::Result<()> {
        self.0 = Some(
            thread::Builder::new()
                .name("roxlap-chip".into())
                .spawn(move || page.load().map(|_| ()))?,
        );
        Ok(())
    }

    fn ready(&mut self) -> io::Result<bool> {
        if self.0.as_ref().is_some_and(|h| !h.is_finished()) {
            return Ok(false);
        }
        if let Some(task) = self.0.take() {
            task.join()
                .map_err(|_| io::Error::other("terrain read worker panicked"))??;
        }
        Ok(true)
    }
}

struct Pending {
    hit: TerrainImpact,
    reads: Reads,
}

impl Pending {
    fn current(&self, scene: &Scene) -> bool {
        let h = self.hit;
        scene.instance() == h.scene
            && scene.grid(h.grid).is_some_and(|g| {
                g.transform == h.transform
                    && g.chunk_version(h.chunk) == h.version
                    && self.reads.current(g)
            })
    }
}

/// Bounded queue for a single scene. Drop with the scene or on reset.
#[derive(Default)]
pub struct TerrainChipping {
    /// Material map, independent of render colours.
    pub materials: TerrainMaterials,
    /// Processing limits.
    pub limits: ChipLimits,
    pending: VecDeque<Pending>,
    loading: Loading,
}

impl TerrainChipping {
    /// Number of contacts still awaiting evaluation.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    fn enqueue<'a>(
        &mut self,
        hits: &[TerrainImpact],
        rules: &impl Fn(u8) -> Option<ChipMaterial<'a>>,
    ) {
        let mut candidates: Vec<_> = hits
            .iter()
            .filter(|h| {
                let id = self.materials.at(h.grid, h.cell);
                rules(id).is_some_and(|m| m.allowance(h, self.limits.cells) > 0)
            })
            .collect();
        candidates.sort_by(|a, b| b.impulse.total_cmp(&a.impulse));
        for &hit in candidates
            .into_iter()
            .take(self.limits.pending.saturating_sub(self.pending.len()))
        {
            self.pending.push_back(Pending {
                hit,
                reads: Reads::default(),
            });
        }
    }

    /// Queue the tick's contacts and apply at most one cut. Call with an empty
    /// slice on subsequent ticks to drain work. Stale hits are discarded.
    /// In a paged world, only touched installed pages change. Other terrain
    /// follows the normal asynchronous rebuild and movement guard.
    ///
    /// # Errors
    /// Reports background archive read errors without applying a partial cut.
    pub fn apply<'a>(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        hits: &[TerrainImpact],
        rules: impl Fn(u8) -> Option<ChipMaterial<'a>>,
    ) -> io::Result<Option<TerrainCut>> {
        self.enqueue(hits, &rules);
        if !self.loading.ready().inspect_err(|_| {
            self.pending.pop_front();
        })? {
            return Ok(None);
        }
        while let Some(mut pending) = self.pending.pop_front() {
            if !pending.current(scene) {
                continue;
            }
            let hit = pending.hit;
            let grid = scene.grid_mut(hit.grid).unwrap();
            let id = self.materials.at(hit.grid, hit.cell);
            let Some(rule) = rules(id) else { continue };
            let mut cut = match plan::cut(
                &mut pending,
                grid,
                &self.materials,
                world.terrain.policy,
                self.limits,
                rule,
            ) {
                Ok(Some(cut)) => cut,
                Ok(None) => return Ok(None),
                Err(page) => {
                    self.pending.push_front(pending);
                    self.loading.start(page)?;
                    return Ok(None);
                }
            };
            // Release archive pins so an edited VXL can move into the live grid.
            drop(pending);
            let face = grid
                .voxel_color(hit.cell)
                .unwrap_or(VoxColor::BEDROCK_FALLBACK);
            cut.commit(world, scene, hit.grid, &self.materials, face);
            return Ok(Some(TerrainCut {
                hit,
                dust: cut.dust,
                pieces: cut.pieces,
                rebuilt_pages: cut.rebuilt_pages,
            }));
        }
        Ok(None)
    }
}

#[cfg(test)]
mod brush_tests;
