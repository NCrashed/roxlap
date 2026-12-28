//! Split device-independent model preparation from registry updates.
use crate::{Backend, BackendImpl, Kv6, Rgb, SceneRenderer, SpriteModelId};
use roxlap_gpu::{build_sprite_model_with_materials, sprite_model::SpriteLod};

pub(super) fn lod(kv6: &Kv6, materials: &[(Rgb, u8)]) -> SpriteLod {
    SpriteLod::new(build_sprite_model_with_materials(kv6, materials), 4)
}

/// CPU-owned sprite data, ready to move from a worker to the render thread.
/// No device resources or registry ids are reserved until registration.
pub struct PreparedSpriteModel {
    kv6: Kv6,
    materials: Vec<(Rgb, u8)>,
    levels: Option<SpriteLod>,
}

impl PreparedSpriteModel {
    /// Prepare for the target [`SceneRenderer::backend`]. Only the GPU
    /// backend needs packed occupancy, per-voxel materials and mip levels.
    #[must_use]
    pub fn new(backend: Backend, kv6: Kv6, materials: &[(Rgb, u8)]) -> Self {
        let levels = (backend == Backend::Gpu).then(|| lod(&kv6, materials));
        Self {
            kv6,
            materials: materials.to_vec(),
            levels,
        }
    }

    /// The original model, e.g. for refreshing an existing fixed-size slot.
    #[must_use]
    pub fn kv6(&self) -> &Kv6 {
        &self.kv6
    }
}

impl SceneRenderer {
    /// Register a [`PreparedSpriteModel`] and upload it on the active backend.
    /// If the backend changed after preparation, fall back to normal registration.
    pub fn add_prepared_sprite_model(&mut self, model: PreparedSpriteModel) -> SpriteModelId {
        self.add_prepared_sprite_models(vec![model])[0]
    }

    /// Register a batch of worker-prepared models. Returned handles follow
    /// input order. The GPU backend publishes the complete batch together,
    /// including models prepared for a different backend.
    pub fn add_prepared_sprite_models(
        &mut self,
        models: Vec<PreparedSpriteModel>,
    ) -> Vec<SpriteModelId> {
        if models.is_empty() {
            return Vec::new();
        }
        match &mut self.inner {
            BackendImpl::Cpu(cpu) => models
                .into_iter()
                .map(|m| {
                    let idx = cpu.add_model_with_materials(&m.kv6, &m.materials);
                    self.model_map.alloc(idx as u32)
                })
                .collect(),
            BackendImpl::Gpu(gpu) => {
                let chains = models.into_iter().map(|m| {
                    let levels = m.levels.unwrap_or_else(|| lod(&m.kv6, &m.materials));
                    (levels, m.materials)
                });
                gpu.add_model_chains(chains)
                    .map(|idx| self.model_map.alloc(idx as u32))
                    .collect()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VoxColor;
    #[test]
    fn only_gpu_prepares_mips_and_both_keep_the_source() {
        for backend in [Backend::Cpu, Backend::Gpu] {
            let model = std::thread::spawn(move || {
                let kv6 = Kv6::from_fn(2, 1, 1, |_, _, _| Some(VoxColor(0x8012_3456)));
                PreparedSpriteModel::new(backend, kv6, &[(Rgb(0x12_3456), 5)])
            })
            .join()
            .unwrap();
            assert_eq!(model.levels.is_some(), backend == Backend::Gpu);
            assert_eq!(model.kv6().voxels.len(), 2);
            assert_eq!(model.kv6().voxels[0].col, 0x8012_3456);
            assert_eq!(model.materials, [(Rgb(0x12_3456), 5)]);
        }
    }
}
