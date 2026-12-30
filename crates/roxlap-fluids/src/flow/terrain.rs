//! Immutable occupancy masks. Grid-local cells use the same axes as the terrain.
use super::{BTreeSet, Fill, FluidPage, FluidWorld, LEN, Pos, SIDE, STRIDE};
use std::io;

pub(super) fn origin(key: Pos) -> io::Result<Pos> {
    let [x, y, z] = key.map(|i| i.checked_mul(SIDE));
    match (x, y, z) {
        (Some(x), Some(y), Some(z)) => Ok([x, y, z]),
        _ => Err(io::Error::other("fluid page outside grid coordinates")),
    }
}

/// One 16³ terrain revision, safe to hand to the simulation thread.
#[derive(Clone, Debug)]
pub struct TerrainPage {
    grid: u64,
    key: Pos,
    revision: (u64, u64),
    open: [u64; 64],
}

impl TerrainPage {
    /// Build a mask at a page coordinate. The predicate takes global cell
    /// coordinates. Use a newer generation when a terrain chunk is reinstalled.
    ///
    /// # Errors
    /// The page must fit signed cell coordinates.
    pub fn capture(
        grid: u64,
        key: Pos,
        generation: u64,
        version: u64,
        mut is_open: impl FnMut(Pos) -> bool,
    ) -> io::Result<Self> {
        let base = origin(key)?;
        let mut open = [0; 64];
        for i in 0..LEN {
            let at = std::array::from_fn(|axis| base[axis] + (i / STRIDE[axis] % 16) as i32);
            if is_open(at) {
                open[i / 64] |= 1 << (i % 64);
            }
        }
        Ok(Self {
            grid,
            key,
            revision: (generation, version),
            open,
        })
    }

    fn validate(&self, page: &FluidPage) -> io::Result<()> {
        if page.revision.is_some_and(|r| r > self.revision) {
            return Err(io::Error::other("stale terrain page"));
        }
        if page.revision == Some(self.revision) && page.open != self.open {
            return Err(io::Error::other("conflicting terrain revision"));
        }
        for (row, (&before, &after)) in page.open.iter().zip(&self.open).enumerate() {
            let mut closed = before & !after;
            while closed != 0 {
                let i = row * 64 + closed.trailing_zeros() as usize;
                if page.solid(i) {
                    return Err(io::Error::other("terrain would bury solid"));
                }
                if page.get(i) != Fill::default() {
                    return Err(io::Error::other("terrain would bury fluid"));
                }
                closed &= closed - 1;
            }
        }
        Ok(())
    }
}

impl FluidWorld {
    /// Stable identity of an upright domain, independent of process-local scene IDs.
    #[must_use]
    pub fn for_grid(grid: u64) -> Self {
        Self {
            grid,
            ..Self::default()
        }
    }

    /// Coordinates of pages still participating in flow.
    pub fn resident_pages(&self) -> impl Iterator<Item = Pos> + '_ {
        self.pages.keys().copied()
    }

    /// Install or refresh an occupancy mask. Wake the page on an actual
    /// topology change. A rejected patch leaves the previous page intact.
    ///
    /// # Errors
    /// Rejects a different grid, stale revisions, disk errors or burial of fluid or a moving solid.
    pub fn install(&mut self, mask: &TerrainPage) -> io::Result<bool> {
        if self.grid != mask.grid {
            return Err(io::Error::other("wrong terrain grid"));
        }
        let key = mask.key;
        let incoming = if let Some(cold) = self.parked.get(&key) {
            let page = cold.read(key)?;
            mask.validate(&page)?;
            self.parked.remove(&key);
            self.pages.insert(key, page);
            true
        } else {
            false
        };
        let page = self.pages.entry(key).or_insert_with(|| FluidPage::new(key));
        mask.validate(page)?;
        let changed = incoming || page.open != mask.open || page.revision.is_none();
        page.revision = Some(mask.revision);
        if changed {
            page.open = mask.open;
            self.wake(key);
        }
        Ok(changed)
    }

    /// Seal and spill all resident pages outside the requested set.
    ///
    /// # Errors
    /// A failed write leaves that page resident. Retry the same request.
    pub fn retain_pages(&mut self, wanted: &BTreeSet<Pos>) -> io::Result<()> {
        let stale: Vec<_> = self
            .resident_pages()
            .filter(|p| !wanted.contains(p))
            .collect();
        for key in stale {
            self.park(key)?;
        }
        Ok(())
    }

    /// Follow a moving set of 16³ pages on a grid with one voxel per cell.
    /// Missing and unloaded archive chunks are sealed. Supply known empty
    /// space explicitly with [`TerrainPage::capture`]. Call on the terrain
    /// owner, before flow. Never consumes renderer or physics dirty extents.
    /// Increase generation after replacing terrain, even at version zero.
    ///
    /// # Errors
    /// See [`Self::install`] and [`Self::retain_pages`]. Rejected topology
    /// freezes the step until the caller resolves it.
    #[cfg(feature = "scene")]
    pub fn follow_grid(
        &mut self,
        grid: &roxlap_scene::Grid,
        generation: u64,
        wanted: &BTreeSet<Pos>,
    ) -> io::Result<()> {
        self.retain_pages(wanted)?;
        for &key in wanted {
            self.refresh(grid, generation, key)?;
        }
        Ok(())
    }
    #[cfg(feature = "scene")]
    fn refresh(&mut self, grid: &roxlap_scene::Grid, generation: u64, key: Pos) -> io::Result<()> {
        let base = origin(key)?;
        let (chunk, offset) = roxlap_scene::voxel_split(base.into());
        let version = grid.chunk_version(chunk);
        if !grid.has_chunk(chunk) || grid.archived_chunk(chunk).is_some_and(|c| !c.is_loaded()) {
            self.park(key)?;
            return Ok(());
        }
        if self
            .pages
            .get(&key)
            .is_some_and(|p| p.revision == Some((generation, version)))
        {
            return Ok(());
        }
        let vxl = grid
            .chunk(chunk)
            .ok_or_else(|| io::Error::other("terrain unavailable"))?;
        let mask = TerrainPage::capture(self.grid, key, generation, version, |p| {
            let local: [u32; 3] = std::array::from_fn(|a| offset[a] + (p[a] - base[a]) as u32);
            !roxlap_scene::Grid::chunk_voxel_solid(vxl, local.into())
        })?;
        self.install(&mask)?;
        Ok(())
    }
}
