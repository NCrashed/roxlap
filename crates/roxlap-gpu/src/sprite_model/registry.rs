//! The CPU side registry: every model with its chain of mips.

use super::SpriteModel;
#[cfg(doc)]
use super::SpriteRegistryResident;

/// A complete mip chain built without a device or a mutable registry.
/// Move it to the render thread for [`SpriteModelRegistry::add_prepared_lod`].
pub struct SpriteLod(Vec<SpriteModel>);

impl SpriteLod {
    /// Include the finest level even for a zero limit. Stop at 1³.
    #[must_use]
    pub fn new(model: SpriteModel, max_levels: u32) -> Self {
        Self::with(model, max_levels, SpriteModel::downsample)
    }

    fn with(
        model: SpriteModel,
        max_levels: u32,
        mut downsample: impl FnMut(&SpriteModel) -> SpriteModel,
    ) -> Self {
        let mut levels = vec![model];
        for _ in 1..max_levels {
            let last = &levels[levels.len() - 1];
            if last.dims == [1; 3] {
                break;
            }
            levels.push(downsample(last));
        }
        Self(levels)
    }
}

/// A registry of sprite models. Instances reference a model by
/// `model_id`, which is a **LOD chain** id: each chain holds one or
/// more concrete mip levels (finest first), and the renderer
/// picks the level per instance by distance. Identical KV6s are added
/// once and shared by many instances. **Copy-on-modify**:
/// [`Self::fork`] deep-copies a chain so edits to the fork leave the
/// parent (and its instances) intact.
#[derive(Debug, Clone, Default)]
pub struct SpriteModelRegistry {
    /// Concrete mip-level volumes (the GPU buffers concatenate these).
    pub(super) entries: Vec<SpriteModel>,
    /// `chains[model_id]` = entry ids, finest (mip-0) first.
    pub(super) chains: Vec<Vec<u32>>,
}

impl SpriteModelRegistry {
    /// An empty registry (no models, no chains) — equivalent to
    /// [`Default::default`]. Populate via [`Self::add`] / [`Self::add_lod`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a single-level (no-LOD) model; returns its `model_id`.
    pub fn add(&mut self, model: SpriteModel) -> u32 {
        self.add_prepared_lod(SpriteLod(vec![model]))
    }

    /// Register a model with up to `max_levels` LOD mips (each a 2×
    /// [`SpriteModel::downsample`] of the previous; stops early once a
    /// level collapses to 1³). Returns its `model_id`.
    pub fn add_lod(&mut self, model: SpriteModel, max_levels: u32) -> u32 {
        self.add_prepared_lod(SpriteLod::new(model, max_levels))
    }

    /// Append all precomputed levels, returning the new model id.
    pub fn add_prepared_lod(&mut self, chain: SpriteLod) -> u32 {
        let first = self.entries.len() as u32;
        self.entries.extend(chain.0);
        let id = self.chains.len() as u32;
        self.chains
            .push((first..self.entries.len() as u32).collect());
        id
    }

    /// Copy-on-modify: deep-copy every level of chain `parent` into new
    /// entries + a new chain, and return its `model_id`. The fork owns
    /// independent voxel data, so mutating it does not affect the
    /// parent or any instance still pointing at it.
    ///
    /// # Panics
    /// If `parent` is not a registered `model_id`.
    pub fn fork(&mut self, parent: u32) -> u32 {
        let levels = &self.chains[parent as usize];
        let copy = levels.iter().map(|&e| self.entries[e as usize].clone());
        self.add_prepared_lod(SpriteLod(copy.collect()))
    }

    /// The finest (mip-0) model of chain `id`.
    #[must_use]
    pub fn model(&self, id: u32) -> &SpriteModel {
        &self.entries[self.chains[id as usize][0] as usize]
    }

    /// Like [`Self::model`] but returns `None` for an out-of-range or
    /// tombstoned (emptied) chain instead of panicking — the guarded form
    /// for public primitives handed an arbitrary `chain_id`.
    #[must_use]
    pub fn model_checked(&self, id: u32) -> Option<&SpriteModel> {
        let entry = *self.chains.get(id as usize)?.first()?;
        self.entries.get(entry as usize)
    }

    /// Mutable access to the finest (mip-0) model for editing — the
    /// copy-on-modify entry point (typically on a [`Self::fork`]).
    /// After a *structural* edit (occupancy/dims), call
    /// [`Self::rebuild_lod`] so the coarser mips match; a pure recolour
    /// can use [`Self::recolor_chain`] instead.
    pub fn model_mut(&mut self, id: u32) -> &mut SpriteModel {
        let e = self.chains[id as usize][0] as usize;
        &mut self.entries[e]
    }

    /// Recolour every LOD level of chain `id` (so a forked tint shows
    /// at all distances).
    pub fn recolor_chain(&mut self, id: u32, f: impl Fn(u32) -> u32 + Copy) {
        for &e in &self.chains[id as usize] {
            self.entries[e as usize].recolor(f);
        }
    }

    /// Regenerate chain `id`'s coarser mip levels from its (possibly
    /// just-edited) mip-0. Run after a structural edit via
    /// [`Self::model_mut`] so the LOD ladder stays consistent. No-op
    /// for a single-level (no-LOD) chain.
    pub fn rebuild_lod(&mut self, id: u32) {
        for pair in self.chains[id as usize].windows(2) {
            self.entries[pair[1] as usize] = self.entries[pair[0] as usize].downsample();
        }
    }

    /// Free chain `chain_id`'s voxel data **in place**: replace each of
    /// its LOD entries with [`SpriteModel::empty`] and clear the chain.
    /// Entry ids and every other `model_id` are **preserved** (the chain
    /// becomes empty, its entries become placeholders), so no id remap is
    /// needed and the resident registry's entry alignment stays intact.
    ///
    /// This is safe to pair with the resident side because
    /// [`SpriteRegistryResident::remove_model`] tombstones the same
    /// entries (`dead[e]`) and [`compact`](SpriteRegistryResident::compact)
    /// reads only live entries — so the resident never touches the empty
    /// placeholders left here. Call `remove_model` (resident) **before**
    /// this so those tombstones are set. No-op if `chain_id` is out of
    /// range or already removed.
    pub fn remove(&mut self, chain_id: u32) {
        let Some(chain) = self.chains.get_mut(chain_id as usize) else {
            return;
        };
        for e in std::mem::take(chain) {
            self.entries[e as usize] = SpriteModel::empty();
        }
    }

    /// Whether `chain_id` is a live (registered, not [`removed`](Self::remove))
    /// model. `false` for an out-of-range id or a tombstoned chain.
    #[must_use]
    pub fn is_live(&self, chain_id: u32) -> bool {
        self.chains
            .get(chain_id as usize)
            .is_some_and(|c| !c.is_empty())
    }

    /// Number of LOD chains (distinct `model_id`s). Counts tombstoned
    /// (removed) chains too — ids are never reused, so this is also the
    /// next id that [`Self::add`] / [`Self::add_lod`] will mint.
    #[must_use]
    pub fn len(&self) -> usize {
        self.chains.len()
    }

    /// `true` iff no chain was ever registered (`len() == 0`). Note a
    /// registry whose every chain has been [`removed`](Self::remove) is
    /// **not** empty by this test — tombstoned ids still count.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chains.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Large models are slow to downsample, so no level may be thrown away.
    #[test]
    fn lod_computes_only_the_levels_it_keeps() {
        let model = SpriteModel {
            dims: [32; 3],
            ..SpriteModel::empty()
        };
        for (max_levels, kept) in [(0, 1), (1, 1), (4, 4), (6, 6), (9, 6)] {
            let mut calls = 0;
            let lod = SpriteLod::with(model.clone(), max_levels, |m| {
                calls += 1;
                SpriteModel {
                    dims: m.dims.map(|n| n / 2),
                    ..SpriteModel::empty()
                }
            });
            assert_eq!((lod.0.len(), calls), (kept, kept - 1), "{max_levels}");
        }
    }
}
