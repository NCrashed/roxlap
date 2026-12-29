//! Immediate edits to a grid with the same material lookup as impact cuts.
use super::{
    Expansion, Flood, Grid, GridId, IVec3, TerrainMaterials, TerrainPiece, VoxColor, neighbors,
};
use crate::VoxelHit;
use std::{collections::HashSet, convert::Infallible};

/// Synchronous brush for one grid. Pass the grid corresponding to `id`.
/// Queries use [`Grid::voxel_solid`] directly, including the last layer of
/// each chunk. Cold chunks can load synchronously. As for ordinary grid
/// edits, collision catches up on the next terrain rebuild. For staged
/// reads and immediate collider updates use [`crate::TerrainDemolition`].
#[derive(Clone, Copy)]
pub struct TerrainBrush<'a> {
    id: GridId,
    materials: &'a TerrainMaterials,
}

impl<'a> TerrainBrush<'a> {
    /// Resolve surface colours and buried materials in source grid coordinates.
    #[must_use]
    pub fn new(id: GridId, materials: &'a TerrainMaterials) -> Self {
        Self { id, materials }
    }

    /// Carve the solid cells of a face brush. Returns the actual cut for
    /// [`Self::detach_neighbors`] or a host's structural solver.
    pub fn cut(self, grid: &mut Grid, hit: VoxelHit, radius: i32) -> Vec<IVec3> {
        let removed: Vec<_> = hit
            .face_cells(radius)
            .filter(|&p| grid.voxel_solid(p))
            .collect();
        let fallback = grid
            .voxel_color(hit.cell)
            .unwrap_or(VoxColor::BEDROCK_FALLBACK);
        grid.carve_cells_with_colfunc(&removed, |p| {
            self.materials.interior_at(self.id, p, fallback)
        });
        removed
    }

    /// Recheck a surviving solid after an edit. Remove its entire face-connected
    /// island only if it fits within `limit` cells and no cell satisfies `support`.
    /// An empty seed, zero limit or supported island leaves the grid untouched.
    pub fn detach(
        self,
        grid: &mut Grid,
        seed: IVec3,
        limit: usize,
        support: impl Fn(IVec3) -> bool,
    ) -> Option<TerrainPiece> {
        self.detach_from(grid, [seed], limit, support).pop()
    }

    /// Check all face neighbours of an already applied cut. Each unsupported
    /// island has its own inclusive cell limit. An island encountered from
    /// several sides is returned only once. Zero disables the search.
    /// Use [`TerrainPiece::to_volume`] to choose a body-local pivot.
    pub fn detach_neighbors(
        self,
        grid: &mut Grid,
        removed: &[IVec3],
        limit: usize,
        support: impl Fn(IVec3) -> bool,
    ) -> Vec<TerrainPiece> {
        self.detach_from(
            grid,
            removed.iter().copied().flat_map(neighbors),
            limit,
            support,
        )
    }

    fn detach_from(
        self,
        grid: &mut Grid,
        seeds: impl IntoIterator<Item = IVec3>,
        limit: usize,
        support: impl Fn(IVec3) -> bool,
    ) -> Vec<TerrainPiece> {
        let mut pieces = Vec::new();
        if limit == 0 {
            return pieces;
        }
        let mut visited = HashSet::new();
        let mut flood = Flood::default();
        let mut removed = Vec::new();
        for seed in seeds {
            if visited.contains(&seed) || !grid.voxel_solid(seed) {
                continue;
            }
            flood.start(seed);
            if flood.loose(grid, limit, &support, &visited) {
                let cells = flood
                    .queue
                    .iter()
                    .map(|&p| {
                        self.materials.resolve(self.id, p, grid.voxel_color(p), || {
                            VoxColor::BEDROCK_FALLBACK
                        })
                    })
                    .collect();
                pieces.push(TerrainPiece { cells, loose: true });
                removed.extend_from_slice(&flood.queue);
            }
            // A partial search stopped at an anchor or the size limit.
            // Any other path into it belongs to the same fixed component.
            visited.extend(flood.queue.iter().copied());
            flood.reset();
        }
        grid.carve_cells_with_colfunc(&removed, |p| {
            self.materials
                .interior_at(self.id, p, VoxColor::BEDROCK_FALLBACK)
        });
        pieces
    }
}

impl Flood {
    fn loose(
        &mut self,
        grid: &Grid,
        limit: usize,
        support: &impl Fn(IVec3) -> bool,
        visited: &HashSet<IVec3>,
    ) -> bool {
        loop {
            let Ok(step) = self.expand(
                support,
                |q| Ok::<_, Infallible>(grid.voxel_solid(q)),
                |q, count| count < limit && !visited.contains(&q),
            );
            match step {
                Expansion::Fixed => return false,
                Expansion::Loose => return true,
                Expansion::Growing => {}
            }
        }
    }
}
