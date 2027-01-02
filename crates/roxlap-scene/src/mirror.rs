//! Incremental presentation of resident voxel terrain on a separate thread.
use crate::{
    DirtyExtent, Grid, GridId, GridTransform, LodThresholds, Scene, SceneInstance,
    archive::ArchivedChunk,
};
use glam::IVec3;
use roxlap_formats::vxl::Vxl;
use std::{
    collections::{BTreeMap, HashMap},
    io,
    sync::Arc,
};

#[cfg(test)]
mod tests;

/// Simulation side of [`Scene::terrain_mirror`]. Keep it with the original scene.
pub struct TerrainSync {
    source: SceneInstance,
    target: SceneInstance,
    subscription: Arc<()>,
    settings: BTreeMap<GridId, Settings>,
    overlays: Vec<(GridId, GridId)>,
    next: u64,
}

/// Render side of [`Scene::terrain_mirror`]. Only the simulation edits terrain.
pub struct TerrainMirror {
    scene: Scene,
    next: u64,
}

/// Owned chunk replacements, evictions and grid settings for one render frame.
/// Deliver nonempty deltas once, in capture order. No borrow of the source survives.
#[must_use]
pub struct TerrainDelta {
    target: SceneInstance,
    sequence: u64,
    settings: Vec<(GridId, Settings)>,
    chunks: Vec<Chunk>,
}

impl TerrainDelta {
    /// Number of changed chunk addresses after coalescing overlays.
    #[must_use]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// True if neither voxel data nor grid settings changed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty() && self.settings.is_empty()
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Settings {
    transform: GridTransform,
    sky: bool,
    mip: Option<u32>,
    clip: Option<i32>,
    lod: LodThresholds,
    hint: Option<([i32; 3], [u32; 3])>,
    color_words: u32,
    slots: u16,
    excluded: bool,
    presentation: bool,
}

impl Settings {
    fn read(g: &Grid) -> Self {
        Self {
            transform: g.transform,
            sky: g.render_sky,
            mip: g.mip_levels_override,
            clip: g.z_clip,
            lod: g.lod_thresholds,
            hint: g.gpu_residency_hint,
            color_words: g.gpu_color_words_per_chunk,
            slots: g.gpu_detail_slots,
            excluded: g.render_excluded,
            presentation: g.presentation_only,
        }
    }

    fn install(self, g: &mut Grid) {
        g.transform = self.transform;
        g.render_sky = self.sky;
        g.mip_levels_override = self.mip;
        g.z_clip = self.clip;
        g.lod_thresholds = self.lod;
        g.gpu_residency_hint = self.hint;
        g.gpu_color_words_per_chunk = self.color_words;
        g.gpu_detail_slots = self.slots;
        g.render_excluded = self.excluded;
        g.presentation_only = self.presentation;
        g.billboards = None;
    }
}

fn aligned(scene: &Scene, pairs: &[(GridId, GridId)]) -> bool {
    pairs.iter().all(|&(base, top)| {
        let pair = scene.grid(base).zip(scene.grid(top));
        pair.is_some_and(|(a, b)| a.transform == b.transform)
    })
}

impl Scene {
    /// Split terrain presentation into a simulation-side publisher and an
    /// independent render scene. Pass `[]` for one-to-one grids. Each optional
    /// `(base, overlay)` pair draws two aligned solids in the base grid. The
    /// overlay keeps its ID and settings but has no chunks in the mirror.
    /// Use disjoint solids on the same lattice. The base controls rendering.
    ///
    /// Grid IDs and placements, clipping, sky, LOD and GPU residency settings
    /// follow the source. Generators, gameplay components and render caches
    /// remain local. Archive pages stay lazy unless two chunks need compositing.
    /// This consumes [`Grid::take_dirty_chunks`]. Use one publisher per source
    /// and do not drain its dirty extents elsewhere. Recreate after changing
    /// the grid set. Drop the publisher to end its subscription.
    ///
    /// ```
    /// use roxlap_scene::{Scene, GridTransform, VoxColor};
    /// let mut world = Scene::new();
    /// let ground = world.add_grid(GridTransform::identity());
    /// let rubble = world.add_grid(GridTransform::identity());
    /// let (mut sync, mut view) = world.terrain_mirror([(ground, rubble)])?;
    /// let at = glam::IVec3::new(1, 2, 3);
    /// world.grid_mut(rubble).unwrap().set_voxel(at, Some(VoxColor::rgb(20, 30, 40)));
    /// let delta = sync.capture(&mut world)?;
    /// // Send delta to the rendering thread.
    /// view.apply(delta)?;
    /// assert!(view.scene().grid(ground).unwrap().voxel_solid(at));
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// # Errors
    /// Rejects missing or misaligned grids, repeated IDs and concurrent publishers.
    pub fn terrain_mirror(
        &mut self,
        overlays: impl IntoIterator<Item = (GridId, GridId)>,
    ) -> io::Result<(TerrainSync, TerrainMirror)> {
        let overlays: Vec<_> = overlays.into_iter().collect();
        let mut seen = std::collections::HashSet::new();
        if !aligned(self, &overlays)
            || overlays
                .iter()
                .any(|&(a, b)| !seen.insert(a) || !seen.insert(b))
        {
            return Err(io::Error::other("expected distinct, aligned terrain grids"));
        }
        if self.grids().any(|(_, g)| g.mirror.strong_count() != 0) {
            return Err(io::Error::other("terrain already has a publisher"));
        }
        let mut scene = Scene::new();
        scene.next_grid_id = self.next_grid_id;
        let subscription = Arc::new(());
        for (id, g) in self.grids_mut() {
            g.mirror = Arc::downgrade(&subscription);
            scene.grids.insert(id, Grid::new(g.transform));
        }
        let mut sync = TerrainSync {
            source: self.instance(),
            target: scene.instance(),
            subscription,
            settings: BTreeMap::new(),
            overlays,
            next: 0,
        };
        let mut view = TerrainMirror { scene, next: 0 };
        view.apply(sync.collect(self))?;
        Ok((sync, view))
    }
}

impl TerrainSync {
    /// Drain all changed addresses once, after a completed simulation step.
    /// Removing a chunk manually requires [`Grid::bump_chunk_version`].
    ///
    /// # Errors
    /// A different scene, changed grid set or divergent overlay transform
    /// leaves pending edits intact.
    pub fn capture(&mut self, scene: &mut Scene) -> io::Result<TerrainDelta> {
        let token = Arc::downgrade(&self.subscription);
        if scene.instance() != self.source
            || scene.grid_count() != self.settings.len()
            || scene.grids().any(|(_, g)| !g.mirror.ptr_eq(&token))
            || !aligned(scene, &self.overlays)
        {
            return Err(io::Error::other(
                "terrain mirror no longer matches the source",
            ));
        }
        Ok(self.collect(scene))
    }

    fn collect(&mut self, scene: &mut Scene) -> TerrainDelta {
        let mut changes = HashMap::<_, DirtyExtent>::new();
        let mut settings = Vec::new();
        for (id, g) in scene.grids_mut() {
            let state = Settings::read(g);
            let initial = !self.settings.contains_key(&id);
            if self.settings.get(&id) != Some(&state) {
                self.settings.insert(id, state);
                settings.push((id, state));
            }
            let grid = self
                .overlays
                .iter()
                .find(|(_, top)| id == *top)
                .map_or(id, |&(base, _)| base);
            let mut dirty = g.take_dirty_chunks();
            if initial {
                dirty.clear();
                dirty.extend(g.chunk_indices().map(|&at| (at, DirtyExtent::Full)));
            }
            for (at, extent) in dirty {
                changes
                    .entry((grid, at))
                    .and_modify(|e| *e = e.union(extent))
                    .or_insert(extent);
            }
        }
        let chunks = changes
            .into_iter()
            .map(|((grid, at), extent)| {
                let base = &scene.grids[&grid];
                let top = self
                    .overlays
                    .iter()
                    .find(|(b, _)| *b == grid)
                    .map(|&(_, id)| &scene.grids[&id]);
                Chunk::read(base, top, grid, at, extent)
            })
            .collect();
        let delta = TerrainDelta {
            target: self.target,
            sequence: self.next,
            settings,
            chunks,
        };
        self.next += u64::from(!delta.is_empty());
        delta
    }
}

impl TerrainMirror {
    /// Read the presentation scene, for example to reuse the previous frame.
    #[must_use]
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    /// Borrow the scene for a renderer. Keep its grids and terrain owned by the mirror.
    pub fn scene_mut(&mut self) -> &mut Scene {
        &mut self.scene
    }

    /// Consume an update before drawing its frame.
    ///
    /// # Errors
    /// Rejects foreign or out-of-order frames and missing destination grids
    /// before touching the destination. Recreate the pair after losing a delta.
    pub fn apply(&mut self, delta: TerrainDelta) -> io::Result<()> {
        if self.scene.instance() != delta.target || self.next != delta.sequence {
            return Err(io::Error::other("wrong terrain mirror or update order"));
        }
        if delta.is_empty() {
            return Ok(());
        }
        let mut grids = delta
            .settings
            .iter()
            .map(|(id, _)| id)
            .chain(delta.chunks.iter().map(|c| &c.grid));
        if !grids.all(|id| self.scene.grids.contains_key(id)) {
            return Err(io::Error::other("missing terrain mirror grid"));
        }
        for (id, settings) in delta.settings {
            settings.install(self.grid(id));
        }
        for chunk in delta.chunks {
            let grid = self.grid(chunk.grid);
            chunk.install(grid);
        }
        self.next += 1;
        Ok(())
    }

    fn grid(&mut self, id: GridId) -> &mut Grid {
        self.scene
            .grid_mut(id)
            .expect("validated before applying the delta")
    }
}

struct Chunk {
    grid: GridId,
    at: IVec3,
    extent: DirtyExtent,
    payload: Payload,
}

enum Payload {
    Resident(Vxl),
    Archived(ArchivedChunk),
    Evicted,
}

impl Chunk {
    fn read(base: &Grid, top: Option<&Grid>, grid: GridId, at: IVec3, extent: DirtyExtent) -> Self {
        let payload = match top.filter(|g| g.has_chunk(at)) {
            Some(top) if base.has_chunk(at) => {
                Payload::Resident(composite(base.chunk(at).unwrap(), top.chunk(at).unwrap()))
            }
            overlay => {
                let single = overlay.unwrap_or(base);
                if let Some(vxl) = single.chunks.get(&at) {
                    Payload::Resident(vxl.packed_base())
                } else {
                    single
                        .archived_chunk(at)
                        .cloned()
                        .map_or(Payload::Evicted, Payload::Archived)
                }
            }
        };
        Self {
            grid,
            at,
            extent,
            payload,
        }
    }

    fn install(self, g: &mut Grid) {
        let at = self.at;
        g.billboards = None;
        if g.archived_chunk(at).is_some() {
            g.archive.mirror_page(at, None);
        }
        match self.payload {
            Payload::Evicted => {
                g.chunks.remove(&at);
                g.forget_chunk_tracking(at);
                g.note_chunk_set_changed();
                return;
            }
            Payload::Archived(page) => {
                g.chunks.remove(&at);
                g.archive.mirror_page(at, Some(page));
            }
            Payload::Resident(data) => {
                g.chunks.insert(at, data);
            }
        }
        // A renderer may skip the frame with the eviction. A fresh version
        // must still differ on return, without retaining tombstones forever.
        g.restore_chunk_version(at, g.mutation_counter());
        match self.extent {
            DirtyExtent::Full => g.bump_chunk_version(at),
            DirtyExtent::Bbox(lo, hi) => g.bump_chunk_version_bbox(at, lo, hi),
        }
    }
}

// The two solids share a lattice. Insert only the occupied runs of the
// sparse overlay chunk. The VXL editor keeps openings under overhangs.
fn composite(base: &Vxl, pile: &Vxl) -> Vxl {
    use roxlap_formats::edit::{MAXZDIM, SpanOp, Vspan, expandrle, set_spans_with_colfunc};
    let mut result = base.packed_base();
    let mut spans = Vec::new();
    let mut runs = [0; MAXZDIM as usize + 2];
    for i in 0..pile.vsid * pile.vsid {
        if pile.column_is_empty(i as usize) {
            continue;
        }
        expandrle(pile.column_data(i as usize), &mut runs);
        for &[top, bottom] in runs
            .as_chunks::<2>()
            .0
            .iter()
            .take_while(|r| r[0] < MAXZDIM)
        {
            spans.push(Vspan {
                x: i % pile.vsid,
                y: i / pile.vsid,
                z0: top as u8,
                z1: (bottom - 1) as u8,
            });
            if bottom == MAXZDIM {
                break;
            }
        }
    }
    result.reserve_edit_capacity(spans.len() * 32 + 4096);
    set_spans_with_colfunc(&mut result, &spans, SpanOp::Insert, |x, y, z| {
        pile.voxel_color(x as u32, y as u32, z as u32)
            .unwrap_or(crate::VoxColor::BEDROCK_FALLBACK)
    });
    result.packed_base()
}
