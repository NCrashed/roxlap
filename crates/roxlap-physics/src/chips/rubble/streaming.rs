//! A stone can straddle chunk seams. Move every chunk touched by the same
//! stone together. This keeps edits, picks and support checks local.
mod batch;
mod save;

use super::{
    Grid, Paint, PhysicsWorld, RubbleLayer, Scene, Stone, TerrainMaterials, invalid, layer_remove,
};
use crate::{
    Anchor, DebrisConfig, DebrisStatus,
    debris::cache::{Bounds, Cache, disconnected, gap},
};
use batch::Batch;
use glam::IVec3;
use roxlap_scene::GridTransform;
use std::{
    collections::{HashMap, HashSet},
    io,
    path::PathBuf,
};

struct Region {
    chunks: HashSet<IVec3>,
    bounds: Bounds,
}

// One graph vertex per occupied chunk. Edges come only from stones
// crossing a boundary. The reserved last Z slice separates vertical chunks.
fn regions(stones: &[Stone]) -> Vec<Region> {
    let mut by_chunk: HashMap<IVec3, Vec<&Stone>> = HashMap::new();
    for stone in stones {
        for &at in &stone.chunks {
            by_chunk.entry(at).or_default().push(stone);
        }
    }
    let mut regions = Vec::new();
    for stone in stones {
        let start = stone.chunks[0];
        if !by_chunk.contains_key(&start) {
            continue;
        }
        let mut chunks = HashSet::from([start]);
        let mut stack = vec![start];
        let (mut lo, mut hi) = (stone.lo, stone.hi);
        while let Some(at) = stack.pop() {
            for member in by_chunk.remove(&at).unwrap() {
                lo = lo.min(member.lo);
                hi = hi.max(member.hi);
                stack.extend(member.chunks.iter().copied().filter(|&p| chunks.insert(p)));
            }
        }
        let bounds =
            Bounds::from_corners(lo.as_dvec3().to_array(), (hi.as_dvec3() + 1.).to_array());
        regions.push(Region { chunks, bounds });
    }
    regions
}

pub(super) struct Stream {
    cache: Cache<Batch, ()>,
    reserved: HashSet<IVec3>,
    archived: usize,
    regions: Vec<Region>,
    version: Option<u64>,
}

struct Resident<'a> {
    layer: &'a mut Grid,
    stones: &'a mut Vec<Stone>,
    paint: &'a mut Paint,
}

impl Resident<'_> {
    fn take(&mut self, region: &Region) -> Batch {
        let stones = self
            .stones
            .extract_if(.., |s| region.chunks.contains(&s.chunks[0]))
            .collect();
        let chunks = region
            .chunks
            .iter()
            .map(|at| (*at, self.paint.chunks.remove(at).unwrap()))
            .collect();
        Batch {
            stones,
            paint: Paint {
                scene: self.paint.scene,
                chunks,
            },
        }
    }

    fn put(&mut self, batch: Batch) {
        self.stones.extend(batch.stones);
        self.paint.chunks.extend(batch.paint.chunks);
    }
}

impl Stream {
    pub(super) fn reserved(&self, stone: &Stone) -> bool {
        stone.chunks.iter().any(|at| self.reserved.contains(at))
    }

    fn refresh(&mut self, layer: &Grid, stones: &[Stone]) {
        let version = layer.mutation_counter();
        if self.version != Some(version) {
            self.regions = regions(stones);
            self.version = Some(version);
        }
    }

    fn candidate(&mut self) -> Option<Region> {
        let index = self
            .regions
            .iter()
            .position(|r| self.cache.can_unload(self.cache.distance(&r.bounds)))?;
        Some(self.regions.swap_remove(index))
    }

    fn unload(&mut self, live: &mut Resident<'_>) -> io::Result<bool> {
        let Some(region) = self.candidate() else {
            return Ok(false);
        };
        let batch = live.take(&region);
        let count = batch.stones.len();
        if let Err(data) = self.cache.store(region.bounds, (), batch) {
            live.put(data);
            self.version = None;
            return Err(disconnected());
        }
        for at in region.chunks {
            self.reserved.insert(at);
            layer_remove(live.layer, at);
        }
        self.archived += count;
        self.version = Some(live.layer.mutation_counter());
        Ok(true)
    }

    fn poll(&mut self, live: &mut Resident<'_>, anchors: &[Anchor]) -> io::Result<DebrisStatus> {
        let scale = live.layer.transform.voxel_world_size;
        self.cache.pump(anchors, scale, |(), (data, grid)| {
            self.archived -= data.stones.len();
            live.put(data);
            for (at, vxl) in grid.chunks {
                self.reserved.remove(&at);
                live.layer.chunks.insert(at, vxl);
                live.layer.bump_chunk_version(at);
            }
        })
    }
    // When every pile is already local, avoid repeating Rapier's traversal
    // of active bodies and joint groups on the common path.
    fn local_anchors(
        &self,
        world: &PhysicsWorld,
        t: GridTransform,
        anchors: &[Anchor],
    ) -> io::Result<Vec<Anchor>> {
        let scale = t.voxel_world_size;
        if !crate::positive(scale) || !t.origin.is_finite() || !t.rotation.is_normalized() {
            return Err(invalid("invalid rubble grid transform"));
        }
        let local = |a: Anchor| Anchor {
            center: t.world_to_local(a.center),
            radius: a.radius / scale,
        };
        let mut result: Vec<_> = anchors.iter().copied().map(local).collect();
        if self.archived != 0
            || self
                .regions
                .iter()
                .any(|r| self.cache.can_unload(gap(&r.bounds, &result) * scale))
        {
            let active = world.active(anchors);
            for sweep in crate::terrain::sweeps(&world.sim, &active) {
                if !anchors
                    .iter()
                    .any(|a| a.center.distance(sweep.center) + sweep.radius <= a.radius)
                {
                    result.push(local(sweep));
                }
            }
        }
        Ok(result)
    }
}

impl RubbleLayer {
    /// Enable asynchronous paging into the system temporary directory.
    /// The cache is private to this layer and is discarded on drop.
    ///
    /// # Errors
    /// As for [enable_streaming_in](Self::enable_streaming_in).
    pub fn enable_streaming(&mut self, config: DebrisConfig) -> io::Result<()> {
        self.enable_streaming_in(config, std::env::temp_dir())
    }

    /// Choose a directory for this session's cache. The worker keeps a failed
    /// write in memory and pauses new evictions until it is restored.
    ///
    /// # Errors
    /// Requires a positive transfer limit, finite margins with
    /// `0 <= prefetch < retain`, an available thread and no existing stream.
    pub fn enable_streaming_in(
        &mut self,
        config: DebrisConfig,
        dir: impl Into<PathBuf>,
    ) -> io::Result<()> {
        if self.stream.is_some() {
            return Err(invalid("rubble streaming already enabled"));
        }
        self.stream = Some(Box::new(Stream {
            cache: Cache::new(config, dir.into())?,
            reserved: HashSet::new(),
            archived: 0,
            regions: Vec::new(),
            version: None,
        }));
        Ok(())
    }

    /// Number of stones on disk or in transit, excluded from [len](Self::len).
    #[must_use]
    pub fn archived(&self) -> usize {
        self.stream.as_ref().map_or(0, |s| s.archived)
    }

    /// Poll before stepping, after restoring free debris. Use the same anchors
    /// for the layer and the physics world. Retry without stepping while
    /// `blocking > 0`. Counts in the status are groups of linked chunks.
    /// Poll [release](Self::release) as usual to process intervening edits.
    /// A layer without streaming enabled is always ready.
    ///
    /// # Errors
    /// Invalid anchors, an incompatible scene, a stopped worker or unreadable
    /// data. Failed reads leave the original record available for retry.
    pub fn pump(
        &mut self,
        world: &PhysicsWorld,
        scene: &mut Scene,
        materials: &mut TerrainMaterials,
        anchors: &[Anchor],
    ) -> io::Result<DebrisStatus> {
        let (base, layer) = self.grids(scene, materials)?;
        let Some(stream) = &mut self.stream else {
            return Ok(DebrisStatus::default());
        };
        let revision = base.mutation_counter();
        stream.refresh(layer, &self.stones);
        let anchors = stream.local_anchors(world, layer.transform, anchors)?;
        let mut live = Resident {
            stones: &mut self.stones,
            layer: scene.grid_mut(self.grid).unwrap(),
            paint: materials.rubble.entry(self.grid).or_insert_with(|| Paint {
                scene: self.scene,
                chunks: HashMap::new(),
            }),
        };
        let mut status = stream.poll(&mut live, &anchors)?;
        // A pending edit (including a freshly restored pile) must pass through
        // release before a write. Never acknowledge a cut by paging it out.
        if self.revisions == (revision, live.layer.mutation_counter())
            && stream.unload(&mut live)?
        {
            self.revisions.1 = live.layer.mutation_counter();
            status.in_flight += 1;
        }
        Ok(status)
    }
}
