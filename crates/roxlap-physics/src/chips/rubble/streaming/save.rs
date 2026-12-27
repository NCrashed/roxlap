//! Checkpoints contain the deposits, never the transient grid handles or
//! cache paths. Keep each seam-connected region in a separate record.
use super::{
    Batch, Grid, Paint, RubbleLayer, Scene, TerrainMaterials, batch::Header, invalid, regions,
};
use crate::{
    checkpoint::{Reader, Writer, damaged},
    debris::storage::Record,
};
use roxlap_scene::{CHUNK_SIZE_Z, SceneInstance, voxel_split};
use serde::{Deserialize, Serialize};
use std::io;

#[derive(Serialize, Deserialize)]
struct Deposit {
    sizes: Vec<usize>,
    checksum: u64,
    bytes: Vec<u8>,
}

impl Deposit {
    fn write(batch: &Batch, out: &mut Writer) -> io::Result<()> {
        let mut bytes = Vec::new();
        let Header {
            sizes, checksum, ..
        } = batch.encode(&mut bytes)?;
        out.write(&Self {
            sizes,
            checksum,
            bytes,
        })
    }

    fn decode(self, scene: SceneInstance) -> io::Result<Batch> {
        let count = self
            .sizes
            .iter()
            .try_fold(0usize, |sum, &n| sum.checked_add(n));
        if self.sizes.is_empty()
            || self.sizes.contains(&0)
            || count.and_then(|n| n.checked_mul(18)) != Some(self.bytes.len())
        {
            return Err(damaged());
        }
        let header = Header {
            sizes: self.sizes,
            scene,
            checksum: self.checksum,
        };
        let batch = Batch::decode(&self.bytes[..], &header)?;
        let unique: usize = batch
            .paint
            .chunks
            .values()
            .map(std::collections::HashMap::len)
            .sum();
        if Some(unique) != count
            || batch.stones.iter().any(|s| {
                s.feet.is_empty()
                    || s.cells
                        .iter()
                        .any(|&p| voxel_split(p).1.z == CHUNK_SIZE_Z - 1)
            })
        {
            return Err(damaged());
        }
        Ok(batch)
    }
}

impl RubbleLayer {
    /// Write all settled stones, including in-flight and archived groups.
    /// Drain [release](Self::release) before saving a recently carved pile.
    ///
    /// # Errors
    /// Fails for a different scene, unreleased cuts or a failed read/write.
    pub fn save(
        &self,
        scene: &Scene,
        materials: &TerrainMaterials,
        out: &mut Writer,
    ) -> io::Result<()> {
        let (_, grid) = self.grids(scene, materials)?;
        if self
            .stones
            .iter()
            .any(|s| s.cells.iter().any(|&p| !grid.voxel_solid(p)))
        {
            return Err(invalid("release cut stones before saving"));
        }
        let groups = regions(&self.stones);
        let cold = self.stream.as_ref().map_or(0, |s| s.cache.len());
        out.write(&(groups.len(), cold))?;
        for group in groups {
            let paint = &materials.rubble[&self.grid];
            let chunks = group
                .chunks
                .iter()
                .map(|&at| (at, paint.chunks[&at].clone()))
                .collect();
            let stones = self
                .stones
                .iter()
                .filter(|s| group.chunks.contains(&s.chunks[0]))
                .cloned()
                .collect();
            Deposit::write(
                &Batch {
                    stones,
                    paint: Paint {
                        scene: self.scene,
                        chunks,
                    },
                },
                out,
            )?;
        }
        if let Some(stream) = &self.stream {
            stream
                .cache
                .visit(|(), _, batch| Deposit::write(&batch, out))?;
        }
        Ok(())
    }

    /// Restore into a new empty layer on the restored foundation. Enable
    /// streaming first to keep cold groups off the grid. Without streaming
    /// all groups become resident. Continue polling [release](Self::release).
    ///
    /// # Errors
    /// On any validation or I/O error discard the candidate scene and layer.
    pub fn load(
        &mut self,
        scene: &mut Scene,
        materials: &mut TerrainMaterials,
        input: &mut Reader,
    ) -> io::Result<()> {
        self.ensure_empty(scene, materials)?;
        let (live, cold): (usize, usize) = input.read()?;
        let grid = scene.grid_mut(self.grid).unwrap();
        let paint = materials.rubble.entry(self.grid).or_insert_with(|| Paint {
            scene: self.scene,
            chunks: std::collections::HashMap::new(),
        });
        for i in 0..live.checked_add(cold).ok_or_else(damaged)? {
            let batch = input.read::<Deposit>()?.decode(self.scene)?;
            self.restore_group(grid, paint, batch, i >= live)?;
        }
        Ok(())
    }

    fn ensure_empty(&self, scene: &Scene, materials: &TerrainMaterials) -> io::Result<()> {
        let (_, grid) = self.grids(scene, materials)?;
        if !self.is_empty() || self.archived() != 0 || grid.chunk_count() != 0 {
            return Err(invalid("expected a fresh rubble layer"));
        }
        Ok(())
    }

    fn restore_group(
        &mut self,
        grid: &mut Grid,
        paint: &mut Paint,
        batch: Batch,
        cold: bool,
    ) -> io::Result<()> {
        let mut groups = regions(&batch.stones);
        if groups.len() != 1 {
            return Err(damaged());
        }
        let group = groups.pop().unwrap();
        if group.chunks.iter().any(|at| {
            paint.chunks.contains_key(at)
                || self
                    .stream
                    .as_ref()
                    .is_some_and(|s| s.reserved.contains(at))
        }) {
            return Err(damaged());
        }
        if let Some(stream) = self.stream.as_mut().filter(|_| cold) {
            let count = batch.stones.len();
            stream.cache.seed(group.bounds, (), batch)?;
            stream.archived += count;
            stream.reserved.extend(group.chunks);
        } else {
            let (batch, built) = batch.prepare()?;
            self.stones.extend(batch.stones);
            paint.chunks.extend(batch.paint.chunks);
            for (at, data) in built.chunks {
                grid.chunks.insert(at, data);
                grid.bump_chunk_version(at);
            }
        }
        Ok(())
    }
}
