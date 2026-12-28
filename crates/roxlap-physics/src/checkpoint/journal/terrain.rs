use super::{Key, Payload, Reader, Target, Writer, damaged, io};
use glam::IVec3;
use roxlap_formats::vxl;
use roxlap_scene::{
    Grid, GridId, Scene,
    snapshot::{SNAPSHOT_VERSION, SceneSnapshot},
};

fn packed(g: &Grid, at: IVec3) -> io::Result<vxl::Vxl> {
    if let Some(page) = g.archived_chunk(at) {
        return page.read_uncached();
    }
    Ok(g.chunks.get(&at).ok_or_else(damaged)?.packed_base())
}

impl Writer {
    /// Capture selected grids. [crate::checkpoint::Journal] defers archive
    /// reads to its worker. Bump chunk versions on direct VXL edits, just as
    /// for the renderer. Regular grid editing functions do this automatically.
    ///
    /// # Errors
    /// Reports invalid page references or a failed metadata write.
    pub fn write_scene(
        &mut self,
        scene: &Scene,
        mut include: impl FnMut(GridId) -> bool,
    ) -> io::Result<()> {
        let mut meta = scene.snapshot_metadata();
        meta.grids.retain(|(id, _)| include(*id));
        self.write(&(SNAPSHOT_VERSION, &meta))?;
        for (id, _) in meta.grids {
            let g = scene.grid(id).ok_or_else(damaged)?;
            let mut keys: Vec<_> = g.chunk_indices().copied().collect();
            keys.sort_unstable_by_key(IVec3::to_array);
            self.write(&keys)?;
            for at in keys {
                self.capture(g, (scene.instance(), id, at, g.chunk_version(at)))?;
            }
        }
        Ok(())
    }

    fn capture(&mut self, g: &Grid, key: Key) -> io::Result<()> {
        let at = key.2;
        let Target::Incremental(batch) = &mut self.target else {
            return self.bytes(vxl::serialize(&packed(g, at)?));
        };
        let known = batch.prior.as_ref().and_then(|c| c.chunks.get(&key));
        let page = if let Some(&block) = known.filter(|_| key.3 != u64::MAX) {
            Payload::Reuse(block)
        } else if let Some(page) = g.archived_chunk(at) {
            Payload::Disk(page.clone())
        } else {
            Payload::Packed(Box::new(packed(g, at)?))
        };
        batch.entries.push((Some(key), page));
        Ok(())
    }
}

impl Reader {
    /// Restore a compact editable scene written by [Writer::write_scene].
    ///
    /// # Errors
    /// Rejects incompatible scene versions, missing, duplicate or corrupt pages.
    pub fn read_scene(&mut self) -> io::Result<Scene> {
        let (version, mut meta) = self.read::<(u32, SceneSnapshot)>()?;
        if version != SNAPSHOT_VERSION {
            return Err(damaged());
        }
        for (_, grid) in &mut meta.grids {
            let keys = self.read::<Vec<IVec3>>()?;
            if !grid.chunks.is_empty()
                || !keys.windows(2).all(|w| w[0].to_array() < w[1].to_array())
            {
                return Err(damaged());
            }
            for at in keys {
                grid.chunks.push((at, self.bytes()?));
            }
        }
        Scene::from_snapshot_compact(&meta).map_err(io::Error::other)
    }
}
