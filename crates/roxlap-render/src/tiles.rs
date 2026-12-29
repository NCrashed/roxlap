//! Incremental presentation of editable voxel objects in signed local space.
use crate::{Backend, Kv6, PreparedSpriteModel, Rgb, VoxColor, VoxelSource};
use glam::{I64Vec3, IVec3};
use std::collections::{BTreeMap, BTreeSet};

mod instances;
pub use instances::TiledSprites;

#[cfg(test)]
mod tests;

const SIDE: i64 = 32;
type Key = [i32; 3];
type Pages = BTreeMap<Key, PreparedSpriteModel>;

fn tile(pivot: IVec3, p: IVec3) -> Key {
    (p.as_i64vec3() - pivot.as_i64vec3() + I64Vec3::splat(SIDE / 2))
        .div_euclid(I64Vec3::splat(SIDE))
        .as_ivec3()
        .to_array()
}

fn offset(key: Key) -> I64Vec3 {
    IVec3::from_array(key).as_i64vec3() * SIDE
}

fn tile_origin(pivot: IVec3, key: Key) -> I64Vec3 {
    pivot.as_i64vec3() + offset(key) - I64Vec3::splat(SIDE / 2)
}

fn index([x, y, z]: [u32; 3]) -> usize {
    let side = SIDE as u32;
    ((x * side + y) * side + z) as usize
}

fn dense_model(cells: &[Option<VoxColor>]) -> Kv6 {
    let side = SIDE as u32;
    Kv6::from_fn(side, side, side, |x, y, z| cells[index([x, y, z])])
}

fn tile_model(grid: &(impl VoxelSource + ?Sized), pivot: IVec3, key: Key) -> Kv6 {
    let origin = tile_origin(pivot, key);
    // Edge tiles can straddle i32 limits. Clip the query only, keeping
    // the original tile origin for the local voxel coordinates.
    let lo = origin.max(IVec3::MIN.as_i64vec3()).as_ivec3();
    let hi = (origin + I64Vec3::splat(SIDE - 1))
        .min(IVec3::MAX.as_i64vec3())
        .as_ivec3();
    let mut dense = vec![None; SIDE.pow(3) as usize];
    for (p, color) in grid.cells_in_box(lo, hi) {
        dense[index((p.as_i64vec3() - origin).as_uvec3().to_array())] = Some(color);
    }
    dense_model(&dense)
}

/// An owned update for one object. Deliver updates in order to the renderer.
/// An empty full replacement still removes the previous geometry.
#[must_use]
pub struct TileDelta {
    replace: bool,
    pages: Pages,
}

impl TileDelta {
    /// Whether this supersedes the whole object, including any shared model.
    #[must_use]
    pub fn replaces_all(&self) -> bool {
        self.replace
    }

    /// Changed tile coordinates relative to the pivot tile, in sorted order.
    pub fn keys(&self) -> impl ExactSizeIterator<Item = [i32; 3]> + '_ {
        self.pages.keys().copied()
    }

    /// Surface for a changed tile. An empty model removes that tile.
    #[must_use]
    pub fn model(&self, key: [i32; 3]) -> Option<&Kv6> {
        self.pages.get(&key).map(PreparedSpriteModel::kv6)
    }
}

enum State {
    Shared,
    Replace(Option<Pages>),
    Live,
}

/// Simulation-side tracker for one editable object. Its pivot is the
/// local point mapped to the sprite position. Edits can grow in any
/// direction. Only occupied tiles and pending changes consume storage.
///
/// ```
/// use glam::IVec3;
/// use roxlap_render::{Backend, VoxelTiles, VoxColor};
/// let mut cells = vec![(IVec3::ZERO, VoxColor::rgb(120, 80, 40))];
/// let mut tiles = VoxelTiles::new(IVec3::ZERO, &[]);
/// let initial = tiles.publish(&cells[..], Backend::Cpu).unwrap();
/// assert!(initial.replaces_all());
/// cells.clear();
/// tiles.changed([IVec3::ZERO]);
/// let edit = tiles.publish(&cells[..], Backend::Cpu).unwrap();
/// assert!(edit.model([0; 3]).unwrap().voxels.is_empty());
/// ```
pub struct VoxelTiles {
    pivot: IVec3,
    materials: Box<[(Rgb, u8)]>,
    state: State,
    dirty: BTreeSet<Key>,
}

impl VoxelTiles {
    /// Edge length in cells. Tile zero is centred at the local pivot.
    pub const SIDE: i32 = SIDE as i32;

    /// Publish all occupied tiles on the first frame. Materials use the
    /// same colour-to-ID mapping as sprite model registration.
    #[must_use]
    pub fn new(pivot: IVec3, materials: &[(Rgb, u8)]) -> Self {
        Self {
            pivot,
            materials: materials.into(),
            state: State::Replace(None),
            dirty: BTreeSet::new(),
        }
    }

    /// Start with an externally registered shared model. The first edit
    /// replaces that instance with private tiles.
    #[must_use]
    pub fn shared(pivot: IVec3, materials: &[(Rgb, u8)]) -> Self {
        Self {
            state: State::Shared,
            ..Self::new(pivot, materials)
        }
    }

    /// Replace the previous geometry on the next publication, even for
    /// an empty source. Use after a bulk load or a renderer reset.
    pub fn rebuild(&mut self) {
        self.state = State::Replace(None);
        self.dirty.clear();
    }

    /// Mark local cells after painting, adding or removing them. Edits in
    /// one tile coalesce, including changes made after worker preparation.
    pub fn changed(&mut self, cells: impl IntoIterator<Item = IVec3>) {
        let mut cells = cells.into_iter().peekable();
        match self.state {
            State::Shared if cells.peek().is_some() => self.rebuild(),
            State::Shared | State::Replace(None) => {}
            _ => self.dirty.extend(cells.map(|p| tile(self.pivot, p))),
        }
    }

    /// Optionally build a new object's surfaces and GPU mip levels on
    /// a worker before publishing. Does nothing for a live or prepared object.
    pub fn prepare(&mut self, grid: &(impl VoxelSource + ?Sized), backend: Backend) {
        if !matches!(self.state, State::Replace(None)) {
            return;
        }
        let mut pages = BTreeMap::<Key, Vec<_>>::new();
        for (p, color) in grid.cells() {
            let key = tile(self.pivot, p);
            let local = (p.as_i64vec3() - tile_origin(self.pivot, key))
                .as_uvec3()
                .to_array();
            pages.entry(key).or_default().push((index(local), color));
        }
        let mut dense = vec![None; SIDE.pow(3) as usize];
        let mut ready = Pages::new();
        for (key, cells) in pages {
            dense.fill(None);
            for (i, color) in cells {
                dense[i] = Some(color);
            }
            ready.insert(
                key,
                PreparedSpriteModel::new(backend, dense_model(&dense), &self.materials),
            );
        }
        self.state = State::Replace(Some(ready));
    }

    /// Capture one owned update. No change returns `None` without reading
    /// the source. Using the target backend avoids redundant mip generation.
    pub fn publish(
        &mut self,
        grid: &(impl VoxelSource + ?Sized),
        backend: Backend,
    ) -> Option<TileDelta> {
        self.prepare(grid, backend);
        let pages = match &mut self.state {
            State::Replace(ready) => ready.take(),
            _ if self.dirty.is_empty() => return None,
            _ => None,
        };
        let replace = pages.is_some();
        let mut pages = pages.unwrap_or_default();
        for key in std::mem::take(&mut self.dirty) {
            let model = tile_model(grid, self.pivot, key);
            if replace && model.voxels.is_empty() {
                pages.remove(&key);
            } else {
                // In-place refresh consumes KV6 directly. Only new slots
                // benefit from worker preparation of the GPU representation.
                let target = if replace { backend } else { Backend::Cpu };
                pages.insert(
                    key,
                    PreparedSpriteModel::new(target, model, &self.materials),
                );
            }
        }
        self.state = State::Live;
        Some(TileDelta { replace, pages })
    }
}
