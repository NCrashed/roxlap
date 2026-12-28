//! Sprites on the CPU: models, their instances, flipbook clips and KFA limbs.
use super::{CpuBackend, empty_kv6};
use crate::{DecodedClip, DynSpriteTransform, KfaSprite, Kv6, Rgb, Sprite, SpriteSet, VoxelFrame};
use roxlap_core::{
    dda_sprite::{ClipFlipbook, SpriteDense},
    kfa_draw::solve_kfa_limbs,
};
use std::sync::Arc;

/// The model index of a clip instance.
const NO_MODEL: usize = usize::MAX;

/// PF.8 — one cached dense decode plus the shape key of the kv6 it was
/// decoded from. The key (`dims + voxel count`) backstops the explicit
/// invalidations: a lingering instance whose kv6 no longer matches the
/// template (e.g. spawned before a `remove_model` tombstone) misses the
/// cache and falls back to its own inline decode instead of drawing the
/// wrong volume.
pub(super) struct DenseCacheEntry {
    key: (u32, u32, u32, usize),
    dense: Arc<SpriteDense>,
}

/// Shape key of a kv6 for [`DenseCacheEntry`] staleness checks.
fn kv6_key(k: &Kv6) -> (u32, u32, u32, usize) {
    (k.xsiz, k.ysiz, k.zsiz, k.voxels.len())
}

/// Decode a sprite's kv6 (with its material map when present) — the
/// single decode the PF.8 caches hold.
fn decode_dense(s: &Sprite) -> SpriteDense {
    if s.material_map.is_empty() {
        SpriteDense::from_kv6(&s.kv6)
    } else {
        SpriteDense::from_kv6_with_materials(&s.kv6, &s.material_map)
    }
}

/// Fetch the cached dense for model/limb slot `m` when its key matches
/// `sprite`'s kv6, else decode inline (the pre-PF.8 per-draw behaviour).
pub(super) fn dense_or_decode(
    cache: &[Option<DenseCacheEntry>],
    m: usize,
    sprite: &Sprite,
) -> Arc<SpriteDense> {
    if let Some(Some(e)) = cache.get(m)
        && e.key == kv6_key(&sprite.kv6)
    {
        return e.dense.clone();
    }
    Arc::new(decode_dense(sprite))
}

/// Decode `sprite` again if the cached entry is of another shape.
fn refresh_dense(slot: &mut Option<DenseCacheEntry>, sprite: &Sprite) {
    let key = kv6_key(&sprite.kv6);
    if slot.as_ref().is_none_or(|e| e.key != key) {
        *slot = Some(DenseCacheEntry {
            key,
            dense: Arc::new(decode_dense(sprite)),
        });
    }
}

impl CpuBackend {
    pub(crate) fn dyn_instance_mut(&mut self, idx: usize) -> Option<&mut Sprite> {
        self.dyn_sprites.get_mut(idx)
    }

    pub(crate) fn set_dyn_instance_transform(&mut self, idx: usize, xf: DynSpriteTransform) {
        if let Some(sprite) = self.dyn_sprites.get_mut(idx) {
            xf.apply_to(sprite);
        }
    }

    /// Pre-build one [`Sprite`] per instance (model KV6 cloned, the
    /// instance position applied) so per-frame drawing never re-clones.
    pub(crate) fn set_sprites(&mut self, set: &SpriteSet) {
        let mut sprites = Vec::with_capacity(set.instances.len());
        let mut sprite_models = Vec::with_capacity(set.instances.len());
        for inst in &set.instances {
            if let Some(model) = set.models.get(inst.model) {
                let mut s = model.clone();
                s.p = inst.pos;
                sprites.push(s);
                sprite_models.push(inst.model);
            }
        }
        self.sprites = sprites;
        self.sprite_models = sprite_models;
        // Retain templates for dynamic adds; a new set drops old dynamics.
        self.models.clone_from(&set.models);
        self.dyn_sprites.clear();
        self.dyn_models.clear();
        self.kfa_limbs.clear();
        self.kfa_limb_root.clear();
        self.limb_dense.clear();
        // Mirror the GPU backend: drop the registered clip flipbooks too, so
        // clip indices restart at 0 on both backends (and the old volumes
        // don't leak).
        self.clip_books.clear();
        // PF.8 — a fresh model set invalidates every cached decode.
        self.model_dense.clear();
    }

    /// Append one dynamic instance of `model_index` pre-posed by `xf`;
    /// returns its dynamic-sublist index (always the new last), or
    /// `None` (appending nothing) if the model id is unknown - so the
    /// facade never books a handle for an instance that was not
    /// created (QE.3a).
    pub(crate) fn add_dyn_instance_posed(
        &mut self,
        model_index: usize,
        xf: DynSpriteTransform,
    ) -> Option<usize> {
        let idx = self.dyn_sprites.len();
        let model = self.models.get(model_index)?;
        let mut s = model.clone();
        xf.apply_to(&mut s);
        self.dyn_sprites.push(s);
        self.dyn_models.push(model_index);
        Some(idx)
    }

    /// Remove an instance and move the last one into its place.
    pub(crate) fn remove_dyn_instance(&mut self, idx: usize) {
        self.dyn_sprites.swap_remove(idx);
        self.dyn_models.swap_remove(idx);
    }

    /// Register a model template carrying a per-voxel material colour map
    /// (TV.3 mixed models). Instances clone it, so the map travels with each
    /// spawned instance and the per-draw decode classifies voxels by colour.
    pub(crate) fn add_model(&mut self, kv6: &Kv6, material_map: &[(Rgb, u8)]) -> usize {
        let idx = self.models.len();
        let mut s = Sprite::axis_aligned(kv6.clone(), [0.0, 0.0, 0.0]);
        s.material_map = material_map.to_vec();
        self.models.push(s);
        idx
    }

    /// Tombstone model template `host_idx` in place: replace it with an
    /// empty placeholder (freeing its kv6) but keep the slot, mirroring
    /// the GPU backend's in-place tombstone. Existing instances keep their
    /// own kv6 clones and draw until removed via
    /// [`Self::remove_dyn_instance`]. No-op if `host_idx` is out of range.
    pub(crate) fn remove_model(&mut self, host_idx: usize) {
        // PF.8 — drop the cached decode; lingering instances (which keep
        // their own kv6 clones) fall back to inline decodes via the shape
        // key mismatch.
        if let Some(slot) = self.model_dense.get_mut(host_idx) {
            *slot = None;
        }
        if let Some(t) = self.models.get_mut(host_idx) {
            *t = Sprite::axis_aligned(empty_kv6(), [0.0, 0.0, 0.0]);
        }
    }

    /// No reclamation step on the CPU backend — removed templates already
    /// dropped their kv6 in [`Self::remove_model`], and live instances own
    /// independent clones. Present only for facade parity with the GPU
    /// backend's buffer repack.
    #[allow(clippy::unused_self)]
    pub(crate) fn compact_models(&mut self) {}

    /// Replace a model's voxels in its template and every instance. `None`
    /// keeps the per-voxel material map, an empty one clears it.
    pub(crate) fn update_sprite_model(
        &mut self,
        model_index: usize,
        kv6: &Kv6,
        material_map: Option<&[(Rgb, u8)]>,
    ) {
        let placed = self.sprites.iter_mut().zip(&self.sprite_models);
        let dynamic = self.dyn_sprites.iter_mut().zip(&self.dyn_models);
        let instances = placed
            .chain(dynamic)
            .filter_map(|(sprite, &model)| (model == model_index).then_some(sprite));
        // The template too, for instances added later.
        for sprite in instances.chain(self.models.get_mut(model_index)) {
            sprite.kv6 = kv6.clone();
            if let Some(map) = material_map {
                sprite.material_map = map.to_vec();
            }
        }
        // PF.8 — the swapped kv6 invalidates the cached decode (explicit:
        // the shape key alone can collide across e.g. streaming-clip
        // frames with equal dims + voxel counts).
        if let Some(slot) = self.model_dense.get_mut(model_index) {
            *slot = None;
        }
    }

    /// Register an animated voxel clip (VCL.4): decode every frame into a
    /// cached [`ClipFlipbook`]. With a non-empty `material_map` (TV.3), each
    /// frame's voxels are classified into per-voxel material ids by colour —
    /// the clip analogue of [`Self::add_model`]. An empty map
    /// is the plain all-opaque clip.
    pub(crate) fn add_voxel_clip_with_materials(
        &mut self,
        clip: &DecodedClip,
        material_map: &[(Rgb, u8)],
    ) -> usize {
        let idx = self.clip_books.len();
        self.clip_books
            .push(ClipFlipbook::from_decoded_with_materials(
                clip,
                material_map,
            ));
        idx
    }

    /// Tombstone clip `clip_idx` in place (replace its flipbook with an
    /// empty one). Existing instances of it then draw nothing; the slot is
    /// kept so other clip indices stay valid. No-op if out of range.
    pub(crate) fn remove_voxel_clip(&mut self, clip_idx: usize) {
        // The facade detaches the clip's instances in its shared
        // bookkeeping (QE.3a); this backend just empties the flipbook.
        if let Some(book) = self.clip_books.get_mut(clip_idx) {
            *book = ClipFlipbook::empty();
        }
    }

    /// Append a dynamic instance playing clip `clip_idx`, posed by `xf`,
    /// starting on frame 0. Returns its dynamic-sublist index. The
    /// `dyn_sprites` entry is a pose carrier (empty kv6); the clip's
    /// frames supply the pixels — which frame comes from the facade's
    /// [`SceneState::dyn_clip`](crate::SceneState) bookkeeping (QE.3a).
    /// `Option` for facade parity with the GPU backend, which can
    /// decline (empty clip / no registry); the CPU path always appends.
    #[allow(clippy::unnecessary_wraps)]
    pub(crate) fn add_clip_instance(
        &mut self,
        _clip_idx: usize,
        xf: DynSpriteTransform,
    ) -> Option<usize> {
        let idx = self.dyn_sprites.len();
        let mut s = Sprite::axis_aligned(empty_kv6(), [0.0, 0.0, 0.0]);
        xf.apply_to(&mut s);
        self.dyn_sprites.push(s);
        self.dyn_models.push(NO_MODEL);
        Some(idx)
    }

    /// Replace one frame's cached dense grid of clip `clip_idx` (the editor's
    /// single-frame edit). Returns `false` if out of range.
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
        let dense = SpriteDense::from_voxel_frame_with_materials(vf, dims, pivot, material_map)
            .with_voxel_world_size(voxel_world_size);
        self.clip_books
            .get_mut(clip_idx)
            .is_some_and(|b| b.set_frame(frame, dense))
    }

    /// Register KFA sprites: solve every limb's world transform and cache
    /// the posed [`Sprite`]s (full clone, including each limb's kv6 —
    /// once, at registration). PF.8 — also resets the limb dense cache.
    pub(crate) fn set_kfa_sprites(&mut self, kfas: &mut [KfaSprite]) {
        self.kfa_limbs.clear();
        self.limb_dense.clear();
        // FW.4 review #7 — one fog/cutaway verdict per ACTOR, not per
        // limb: record each limb's actor-root anchor (`kfa.p`) so a body
        // straddling a Visible/Memory cell boundary isn't dismembered.
        self.kfa_limb_root.clear();
        for kfa in kfas.iter_mut() {
            solve_kfa_limbs(kfa);
            self.kfa_limbs.extend(kfa.limbs.iter().cloned());
            self.kfa_limb_root
                .extend(std::iter::repeat_n(kfa.p, kfa.limbs.len()));
        }
    }

    /// Re-solve every KFA limb's world transform for the next
    /// [`Self::render`]. PF.8 — pose-only: limb voxel data is animation-
    /// invariant, so only the transform + display fields are copied (the
    /// old full-clone path deep-copied every limb's kv6 EVERY pose
    /// update). A limb-count mismatch (re-registration) falls back to the
    /// full rebuild.
    pub(crate) fn update_kfa_poses(&mut self, kfas: &mut [KfaSprite]) {
        let total: usize = kfas.iter().map(|k| k.limbs.len()).sum();
        if total != self.kfa_limbs.len() {
            self.set_kfa_sprites(kfas);
            return;
        }
        let mut i = 0usize;
        for kfa in kfas.iter_mut() {
            solve_kfa_limbs(kfa);
            for limb in &kfa.limbs {
                self.kfa_limb_root[i] = kfa.p; // FW.4 #7 — per-actor root
                let dst = &mut self.kfa_limbs[i];
                dst.p = limb.p;
                dst.s = limb.s;
                dst.h = limb.h;
                dst.f = limb.f;
                dst.flags = limb.flags;
                dst.material = limb.material;
                dst.alpha_mul = limb.alpha_mul;
                dst.tint = limb.tint;
                i += 1;
            }
        }
    }

    /// PF.8 — refresh the dense-decode caches for everything the frame
    /// will draw: model templates referenced by static/dynamic instances,
    /// and posed KFA limbs. One decode per model/limb, reused by the draw
    /// AND the shadow-occluder build.
    pub(super) fn ensure_dense_caches(&mut self) {
        if self.model_dense.len() < self.models.len() {
            self.model_dense.resize_with(self.models.len(), || None);
        }
        for &m in self.sprite_models.iter().chain(&self.dyn_models) {
            // Clip instances have no model.
            if let Some(model) = self.models.get(m) {
                refresh_dense(&mut self.model_dense[m], model);
            }
        }
        if self.limb_dense.len() != self.kfa_limbs.len() {
            self.limb_dense = (0..self.kfa_limbs.len()).map(|_| None).collect();
        }
        for (slot, limb) in self.limb_dense.iter_mut().zip(&self.kfa_limbs) {
            refresh_dense(slot, limb);
        }
    }
}
