//! Sprites on the GPU: models, their instances, flipbook clips and KFA limbs.
use super::GpuBackend;
use crate::{
    DecodedClip, DynSpriteTransform, KfaSprite, Kv6, Rgb, Sprite, SpriteSet, VoxelFrame,
    cpu::empty_kv6,
};
use roxlap_core::kfa_draw::solve_kfa_limbs;
use roxlap_gpu::{
    SpriteInstance, SpriteInstanceTransform, SpriteModelRegistry, build_sprite_model,
    build_sprite_model_with_materials, sprite_model::SpriteLod,
    sprite_model_from_clip_frame_with_materials, sprite_model_from_voxel_frame_with_materials,
};

/// The display settings a host model gives its instances.
pub(super) struct ModelTemplate {
    material: u8,
    alpha_mul: u8,
    flags: u32,
    tint: u32,
    material_map: Vec<(Rgb, u8)>,
}

impl ModelTemplate {
    fn new(model: &Sprite) -> Self {
        Self {
            material: model.material,
            alpha_mul: model.alpha_mul,
            flags: model.flags,
            tint: model.tint,
            material_map: model.material_map.clone(),
        }
    }
}

fn instance_of(model_id: u32, sprite: &Sprite) -> SpriteInstance {
    SpriteInstance {
        model_id,
        transform: SpriteInstanceTransform::from_sprite(sprite),
        material: sprite.material,
        alpha_mul: sprite.alpha_mul,
        flags: sprite.flags,
        tint: sprite.tint,
    }
}

fn transform_of(xf: DynSpriteTransform) -> SpriteInstanceTransform {
    let mut pose = Sprite::axis_aligned(empty_kv6(), [0.; 3]);
    xf.apply_to(&mut pose);
    SpriteInstanceTransform::from_sprite(&pose)
}

impl GpuBackend {
    /// Build an instanced model registry from `set` and upload it.
    /// One registry model per [`SpriteSet::models`] entry; each
    /// instance references its model + carries its placed transform.
    pub(crate) fn set_sprites(&mut self, set: &SpriteSet) {
        let mut registry = SpriteModelRegistry::new();
        let model_ids: Vec<u32> = set
            .models
            .iter()
            .map(|m| {
                registry.add_prepared_lod(crate::prepared_sprite::lod(&m.kv6, &m.material_map))
            })
            .collect();

        let mut instances = Vec::with_capacity(set.instances.len());
        for inst in &set.instances {
            let Some(&model_id) = model_ids.get(inst.model) else {
                continue;
            };
            let mut instance = instance_of(model_id, &set.models[inst.model]);
            instance.transform.pos = inst.pos;
            instances.push(instance);
        }
        self.gpu.set_sprite_instances(&registry, &instances);
        self.carve_model_id = set.carve_model.and_then(|i| model_ids.get(i).copied());
        self.sprite_model_ids = model_ids;
        self.carve_z = 0;
        // Static instances reset the KFA region; re-register if needed.
        self.kfa_base = instances.len();
        self.kfa_limb_models.clear();
        self.sprite_registry = Some(registry);
        self.sprite_instances = instances;
        // Retain model templates for dynamic adds; a new set drops dynamics
        // (including animated-clip instances + the clip chains, which lived
        // in the now-replaced registry — the host re-registers clips after
        // a `set_sprites`, like the streamed sprite models).
        self.templates = set.models.iter().map(ModelTemplate::new).collect();
        self.dyn_count = 0;
        self.clips.clear();
    }

    /// Append one dynamic instance of `model_index` pre-posed by `xf`;
    /// returns its dynamic-sublist index (the new last), or `None` —
    /// appending nothing — when the model/registry is missing, so the
    /// facade never books a handle for an instance that was not
    /// created (QE.3a). Uses the incremental `append_sprite_instances`
    /// (no registry rebuild) and mirrors the instance into
    /// `sprite_instances`.
    pub(crate) fn add_dyn_instance_posed(
        &mut self,
        model_index: usize,
        xf: DynSpriteTransform,
    ) -> Option<usize> {
        let idx = self.dyn_count;
        let (Some(&chain_id), Some(model), Some(registry)) = (
            self.sprite_model_ids.get(model_index),
            self.templates.get(model_index),
            self.sprite_registry.as_ref(),
        ) else {
            return None;
        };
        let inst = SpriteInstance {
            model_id: chain_id,
            transform: transform_of(xf),
            material: model.material,
            alpha_mul: model.alpha_mul,
            flags: model.flags,
            tint: model.tint,
        };
        self.gpu.append_sprite_instances(registry, &[inst]);
        self.sprite_instances.push(inst);
        self.dyn_count += 1;
        Some(idx)
    }

    /// Remove an instance and move the last one into its place.
    pub(crate) fn remove_dyn_instance(&mut self, idx: usize) {
        let base = self.sprite_instances.len() - self.dyn_count;
        let gpu_index = base + idx;
        self.gpu.remove_sprite_instance(gpu_index);
        self.sprite_instances.swap_remove(gpu_index);
        self.dyn_count -= 1;
    }

    /// Dynamic instance `idx`, about to be changed. The device gets all
    /// changes at once in the next [`Self::render`], so moving a whole
    /// cluster is a single upload.
    pub(crate) fn dyn_instance_mut(&mut self, idx: usize) -> Option<&mut SpriteInstance> {
        let base = self.sprite_instances.len() - self.dyn_count;
        let instance = self.sprite_instances.get_mut(base + idx)?;
        self.transforms_dirty = true;
        Some(instance)
    }

    pub(crate) fn set_dyn_instance_transform(&mut self, idx: usize, xf: DynSpriteTransform) {
        if let Some(instance) = self.dyn_instance_mut(idx) {
            instance.transform = transform_of(xf);
        }
    }

    /// Register a model whose voxels carry per-voxel material ids (TV.3),
    /// classified by colour from `material_map`.
    pub(crate) fn add_model(&mut self, kv6: &Kv6, material_map: &[(Rgb, u8)]) -> usize {
        let levels = crate::prepared_sprite::lod(kv6, material_map);
        self.add_model_chains([(levels, material_map.to_vec())])
            .start
    }

    /// Add each model's LOD chain with its colour→material map. Returns the
    /// host indices, in input order.
    pub(crate) fn add_model_chains(
        &mut self,
        models: impl IntoIterator<Item = (SpriteLod, Vec<(Rgb, u8)>)>,
    ) -> std::ops::Range<usize> {
        let start = self.sprite_model_ids.len();
        let registry = self.sprite_registry.get_or_insert_default();
        for (levels, material_map) in models {
            self.sprite_model_ids
                .push(registry.add_prepared_lod(levels));
            let mut model = Sprite::axis_aligned(empty_kv6(), [0.; 3]);
            model.material_map = material_map;
            self.templates.push(ModelTemplate::new(&model));
        }
        self.gpu.add_sprite_models(registry);
        start..self.sprite_model_ids.len()
    }

    /// Remove host model `host_idx`: tombstone its chain on the GPU
    /// resident **first** (sets the `dead` flags), then free its voxel
    /// data in the CPU-side registry.
    /// Ordering matters — `gpu.remove_sprite_model` must run before
    /// `registry.remove` so the resident's dead-aware compact only ever
    /// reads live entries. No-op if `host_idx` is unknown.
    pub(crate) fn remove_model(&mut self, host_idx: usize) {
        let Some(&chain_id) = self.sprite_model_ids.get(host_idx) else {
            return;
        };
        if self.carve_model_id == Some(chain_id) {
            self.carve_model_id = None;
        }
        // 1. Resident tombstone (frees GPU colour slots, marks `dead`).
        self.gpu.remove_sprite_model(chain_id);
        // 2. CPU registry free (must follow step 1 — see method doc).
        if let Some(reg) = self.sprite_registry.as_mut() {
            reg.remove(chain_id);
        }
    }

    /// Reclaim the GPU buffer holes left by [`Self::remove_model`] by
    /// repacking the resident registry to its live models only. Ids are
    /// preserved. No-op if no registry is resident.
    pub(crate) fn compact_models(&mut self) {
        if let Some(reg) = self.sprite_registry.as_ref() {
            self.gpu.compact_sprite_models(reg);
        }
    }

    /// Replace a model's voxels. `None` keeps the per-voxel material map, an
    /// empty one clears it.
    pub(crate) fn update_sprite_model(
        &mut self,
        model_index: usize,
        kv6: &Kv6,
        material_map: Option<&[(Rgb, u8)]>,
    ) {
        let Some(&chain_id) = self.sprite_model_ids.get(model_index) else {
            return;
        };
        let Some(reg) = self.sprite_registry.as_mut() else {
            return;
        };
        let template = &mut self.templates[model_index];
        if let Some(map) = material_map {
            template.material_map = map.to_vec();
        }
        // Rebuild mip-0 from the edited kv6, then refresh the coarse mips
        // so every LOD level matches before the single-chain re-upload.
        *reg.model_mut(chain_id) = build_sprite_model_with_materials(kv6, &template.material_map);
        reg.rebuild_lod(chain_id);
        self.gpu.update_sprite_model(reg, chain_id);
    }

    /// Carve the next z-layer off the carve model, rebuild its LOD
    /// chain, and re-upload — GPU.12 copy-on-modify. Returns voxels
    /// removed (`0` when nothing to carve / no carve model).
    pub(crate) fn carve_active_sprite(&mut self) -> u32 {
        let Some(id) = self.carve_model_id else {
            return 0;
        };
        let Some(reg) = self.sprite_registry.as_mut() else {
            return 0;
        };
        let dims = reg.model(id).dims;
        let z = self.carve_z;
        if z >= dims[2] {
            return 0;
        }
        let m = reg.model_mut(id);
        let mut removed = 0u32;
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                if m.set_voxel(x, y, z, None) {
                    removed += 1;
                }
            }
        }
        reg.rebuild_lod(id);
        self.carve_z = z + 1;
        // GPU.12 incremental: re-upload only this model's chain, not the
        // whole registry (instances/cull/bounds are unchanged by a carve).
        self.gpu.update_sprite_model(reg, id);
        removed
    }

    /// Register an animated voxel clip (VCL.4): upload every frame as an
    /// LOD chain (the flipbook). With a non-empty `material_map` (TV.3), each
    /// frame's voxels are classified into per-voxel material ids by colour —
    /// the clip analogue of [`Self::add_model`]. An empty map
    /// is the plain all-opaque clip. Returns its positional clip index.
    /// Lazily creates the registry/resident if none exists yet (like
    /// [`Self::add_model`]).
    pub(crate) fn add_voxel_clip_with_materials(
        &mut self,
        clip: &DecodedClip,
        material_map: &[(Rgb, u8)],
    ) -> usize {
        let mut registry = self.sprite_registry.take().unwrap_or_default();
        let mut chains = Vec::with_capacity(clip.frames.len());
        for frame in 0..clip.frames.len() {
            let chain = registry.add_lod(
                sprite_model_from_clip_frame_with_materials(clip, frame, material_map),
                4,
            );
            // Establishes residency (zero-instance upload) if none yet, else
            // appends just this chain's volume.
            self.gpu.add_sprite_model(&registry, chain);
            chains.push(chain);
            // #4: keep the staging pool bounded — an N-frame flipbook stages
            // N volumes of `write_buffer`s before the next submit; flush in
            // batches so a big clip (or many at once) can't exhaust it.
            if self.clip_upload_budget != u32::MAX
                && (frame as u32 + 1).is_multiple_of(self.clip_upload_budget)
            {
                self.gpu.flush_writes();
            }
        }
        self.sprite_registry = Some(registry);
        let idx = self.clips.len();
        self.clips.push(chains);
        // Final flush of this clip's residual (< budget) batch so a later
        // clip registered the same frame starts from a drained pool.
        if self.clip_upload_budget != u32::MAX {
            self.gpu.flush_writes();
        }
        idx
    }

    /// Tombstone clip `clip_idx`: remove each frame chain from the resident
    /// registry (instances of it then draw nothing). Chain ids are never
    /// reused, so other clips stay valid. No-op if out of range.
    pub(crate) fn remove_voxel_clip(&mut self, clip_idx: usize) {
        let Some(chains) = self.clips.get(clip_idx).cloned() else {
            return;
        };
        for chain in chains {
            // Resident tombstone first, then CPU registry free (see
            // `remove_model`'s ordering note).
            self.gpu.remove_sprite_model(chain);
            if let Some(reg) = self.sprite_registry.as_mut() {
                reg.remove(chain);
            }
        }
        if let Some(c) = self.clips.get_mut(clip_idx) {
            c.clear();
        }
        // The facade detaches the clip's instances in its shared
        // bookkeeping (QE.3a); the tombstoned chains draw nothing.
    }

    /// Append a dynamic instance playing clip `clip_idx`, posed by `xf`,
    /// starting on frame 0. Returns its dynamic-sublist index. A clip
    /// instance is a regular dynamic instance whose `model_id` is one of
    /// the clip's frame chains; [`Self::set_clip_frame`] swaps it.
    pub(crate) fn add_clip_instance(
        &mut self,
        clip_idx: usize,
        xf: DynSpriteTransform,
    ) -> Option<usize> {
        let idx = self.dyn_count;
        let (Some(&chain0), Some(registry)) = (
            self.clips.get(clip_idx).and_then(|c| c.first()),
            self.sprite_registry.as_ref(),
        ) else {
            // Appending nothing (empty clip / no registry yet) — the
            // facade books no handle either (QE.3a).
            return None;
        };
        let mut pose = Sprite::axis_aligned(empty_kv6(), [0.; 3]);
        xf.apply_to(&mut pose);
        let inst = instance_of(chain0, &pose);
        self.gpu.append_sprite_instances(registry, &[inst]);
        self.sprite_instances.push(inst);
        self.dyn_count += 1;
        Some(idx)
    }

    /// Device-side reaction to a clip-instance frame change (QE.3a —
    /// the bookkeeping + same-frame guard live in the facade's
    /// [`SceneState`](crate::SceneState)): repoint the instance's model
    /// at `clips[clip_idx][frame]` (the cheap per-frame flipbook step —
    /// no volume re-upload). No-op on an out-of-range index/frame.
    pub(crate) fn apply_clip_frame(&mut self, idx: usize, clip_idx: usize, frame: usize) {
        if idx >= self.dyn_count {
            return;
        }
        let Some(&chain) = self.clips.get(clip_idx).and_then(|c| c.get(frame)) else {
            return;
        };
        let gpu_index = (self.sprite_instances.len() - self.dyn_count) + idx;
        self.sprite_instances[gpu_index].model_id = chain;
        if let Some(reg) = self.sprite_registry.as_ref() {
            self.gpu.set_sprite_instance_model(reg, gpu_index, chain);
        }
    }

    /// Device-side reaction to a clip-instance retarget (BB.1; QE.3a —
    /// bookkeeping in the facade): repoint the instance's model at the
    /// new clip's frame 0. No volume re-upload — just a model-id swap,
    /// like [`Self::apply_clip_frame`]. Returns `false` if `idx` is out
    /// of range or the new clip has no frames (the facade then leaves
    /// its bookkeeping unchanged).
    pub(crate) fn apply_clip_retarget(&mut self, idx: usize, new_clip_idx: usize) -> bool {
        if idx >= self.dyn_count {
            return false;
        }
        let Some(&chain0) = self.clips.get(new_clip_idx).and_then(|c| c.first()) else {
            return false;
        };
        let gpu_index = (self.sprite_instances.len() - self.dyn_count) + idx;
        self.sprite_instances[gpu_index].model_id = chain0;
        if let Some(reg) = self.sprite_registry.as_ref() {
            self.gpu.set_sprite_instance_model(reg, gpu_index, chain0);
        }
        true
    }

    /// Re-upload **one** frame's volume of clip `clip_idx` in place (the
    /// editor's single-voxel paint), without touching the other frames. The
    /// frame's LOD chain is rebuilt + re-uploaded — O(1 frame), not the
    /// whole flipbook. No-op if out of range.
    pub(crate) fn update_clip_frame(
        &mut self,
        clip_idx: usize,
        frame: usize,
        vf: &VoxelFrame,
        dims: [u32; 3],
        pivot: [f32; 3],
        voxel_world_size: f32,
        material_map: &[(Rgb, u8)],
    ) -> bool {
        let Some(&chain_id) = self.clips.get(clip_idx).and_then(|c| c.get(frame)) else {
            return false;
        };
        let Some(reg) = self.sprite_registry.as_mut() else {
            return false;
        };
        // Recompute dirs so the edited frame's model is byte-identical to the
        // register path (`sprite_model_from_clip_frame`), not flat zeros —
        // matters only if per-instance shading is ever applied to a clip.
        // `material_map` re-classifies the edited frame's voxels (TV.3) so an
        // in-place edit keeps the clip's per-voxel materials.
        let dirs = vf.dirs(dims);
        *reg.model_mut(chain_id) = sprite_model_from_voxel_frame_with_materials(
            vf,
            &dirs,
            dims,
            pivot,
            voxel_world_size,
            material_map,
        );
        reg.rebuild_lod(chain_id);
        self.gpu.update_sprite_model(reg, chain_id);
        true
    }

    /// Register KFA sprites: append each limb's kv6 as an instanced
    /// model (with an LOD chain, like static sprites) and seed one
    /// instance per limb at its current pose. Volumes upload once here;
    /// [`update_kfa_poses`](Self::update_kfa_poses) only moves them.
    pub(crate) fn set_kfa_sprites(&mut self, kfas: &mut [KfaSprite]) {
        let mut registry = self.sprite_registry.take().unwrap_or_default();
        for chain in self.kfa_limb_models.drain(..) {
            registry.remove(chain);
        }
        let mut limbs = Vec::new();
        for kfa in kfas.iter_mut() {
            // Pose the limbs so the seed instances are correct frame 0.
            solve_kfa_limbs(kfa);
            for limb in &kfa.limbs {
                let id = registry.add_lod(build_sprite_model(&limb.kv6), 4);
                self.kfa_limb_models.push(id);
                limbs.push(instance_of(id, limb));
            }
        }
        // Replace the previous limbs, between the static and the dynamic
        // instances.
        let dynamic = self.sprite_instances.len() - self.dyn_count;
        self.sprite_instances.splice(self.kfa_base..dynamic, limbs);
        self.gpu
            .set_sprite_instances(&registry, &self.sprite_instances);
        self.sprite_registry = Some(registry);
    }

    /// Re-pose registered KFA limbs and push the new transforms to the
    /// GPU without re-uploading any model volume (GPU.10 cheap path).
    /// Another number of limbs means other sprites, so register those.
    pub(crate) fn update_kfa_poses(&mut self, kfas: &mut [KfaSprite]) {
        if kfas.iter().map(|k| k.limbs.len()).sum::<usize>() != self.kfa_limb_models.len() {
            self.set_kfa_sprites(kfas);
            return;
        }
        for kfa in kfas.iter_mut() {
            solve_kfa_limbs(kfa);
        }
        let limbs = kfas.iter().flat_map(|k| &k.limbs);
        for (i, (limb, &model)) in limbs.zip(&self.kfa_limb_models).enumerate() {
            self.sprite_instances[self.kfa_base + i] = instance_of(model, limb);
        }
        self.transforms_dirty = true;
    }
}
