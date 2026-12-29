//! The registry and its instances on the GPU.
//!
//! Every model's data is concatenated into shared buffers, so one bind
//! group serves them all. Models can be added, edited and removed without
//! uploading the others again.

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Vec3};
use roxlap_formats::sprite::Sprite;

use super::allocator::{ColorsAllocator, with_headroom};
use super::casters::Casters;
use super::cull::{CullInstance, CullScratch, IDENTITY_COLMUL, LastCull};
use super::occupied::Occupied;
use super::{SpriteModel, SpriteModelRegistry};

/// Per-instance transform consumed by the model-DDA shader: the
/// inverse model→world rotation (so a world ray can be brought into
/// model-local space) plus the instance's world position. Stored as
/// three padded columns for std140/std430 (`mat3x3` 16-byte columns).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct SpriteInstanceTransform {
    /// Inverse of `[s | h | f]`, column-major, each column padded to
    /// `vec4`. `inv_rot * v = c0*v.x + c1*v.y + c2*v.z`.
    pub inv_rot: [[f32; 4]; 3],
    /// Instance world position (the KV6 pivot maps here).
    pub pos: [f32; 3],
    /// Longest model→world basis column length — `1.0` for
    /// orthonormal poses. The CPU cull
    /// multiplies the model's unit-basis [`SpriteModel::bound_radius`]
    /// by it (exact for rotation × uniform-or-per-axis scale; a
    /// sheared basis can still exceed it, which nothing produces
    /// today). Zero marks a singular basis, culled before tile binning.
    pub max_scale: f32,
}

impl SpriteInstanceTransform {
    /// Build from a sprite pose. `s/h/f` are the model→world basis
    /// columns; we invert them so the shader can map world→local, and
    /// keep the longest column length for cull-sphere / LOD scaling.
    #[must_use]
    pub fn from_sprite(sprite: &Sprite) -> Self {
        let Some(inv) = mat3_inverse([sprite.s, sprite.h, sprite.f]) else {
            // A zero inverse would map every ray in the sprite's tiles
            // to its pivot, covering whole tiles with the centre voxel.
            return Self {
                pos: sprite.p,
                ..Self::zeroed()
            };
        };
        let len = |c: [f32; 3]| Vec3::from_array(c).length();
        Self {
            inv_rot: [
                [inv[0][0], inv[0][1], inv[0][2], 0.0],
                [inv[1][0], inv[1][1], inv[1][2], 0.0],
                [inv[2][0], inv[2][1], inv[2][2], 0.0],
            ],
            pos: sprite.p,
            max_scale: len(sprite.s).max(len(sprite.h)).max(len(sprite.f)),
        }
    }
}

/// One sprite instance: a model reference + world pose.
#[derive(Debug, Clone, Copy)]
pub struct SpriteInstance {
    /// LOD-chain id from [`SpriteModelRegistry::add`] / `add_lod` —
    /// which model this instance draws. The per-frame cull substitutes
    /// the distance-picked concrete mip entry.
    pub model_id: u32,
    /// World pose: inverse model→world rotation/scale + position (see
    /// [`SpriteInstanceTransform::from_sprite`]).
    pub transform: SpriteInstanceTransform,
    /// Voxel-material id (TV stage): indexes the renderer's global material
    /// palette for this instance's opacity + blend mode. `0` (the default)
    /// is opaque, so an unset instance renders unchanged.
    pub material: u8,
    /// Per-instance alpha multiplier (TV stage), `0..=255` (`255` =
    /// unscaled, the default).
    pub alpha_mul: u8,
    /// Sprite shadow flags (`roxlap_formats::sprite` bits 4/5:
    /// `NO_SHADOW_CAST` / `NO_SHADOW_RECEIVE`). `0` (default) ⇒ casts +
    /// receives. Only honoured when the device is sprite-shadow capable.
    pub flags: u32,
    /// Per-instance RGB tint, packed `0x00RRGGBB` (white `0x00FF_FFFF` = no-op).
    pub tint: u32,
}

impl SpriteInstance {
    /// A model reference + pose with the default opaque material
    /// (`material = 0`, `alpha_mul = 255`), shadows on (`flags = 0`), and no
    /// tint (`0x00FF_FFFF`).
    #[must_use]
    pub fn new(model_id: u32, transform: SpriteInstanceTransform) -> Self {
        Self {
            model_id,
            transform,
            material: 0,
            alpha_mul: 255,
            flags: 0,
            tint: 0x00FF_FFFF,
        }
    }
}

/// GPU per-model metadata: where this model's data starts in the
/// shared registry buffers + its dims/pivot. Mirrors `ModelMeta` in
/// the shader (std430, 80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub(super) struct SpriteModelMeta {
    pub(super) occupancy_offset: u32,
    pub(super) colors_offset: u32,
    pub(super) color_offsets_offset: u32,
    pub(super) occ_words_per_col: u32,
    pub(super) dims: [u32; 3],
    /// 1 if this model has per-voxel materials (`materials_vox` is
    /// populated for it); 0 ⇒ use the instance's uniform material.
    pub(super) has_vox_materials: u32,
    pub(super) pivot: [f32; 3],
    /// World size of one voxel of this (mip) entry.
    pub(super) voxel_world_size: f32,
    pub(super) occupied: Occupied,
}

/// GPU per-instance record. Mirrors `Instance` in the shader (std430,
/// 80 bytes): inverse rotation columns + position + model id + the TV
/// material id and per-instance alpha multiplier.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub(super) struct SpriteInstanceGpu {
    pub(super) inv_rot0: [f32; 4],
    pub(super) inv_rot1: [f32; 4],
    pub(super) inv_rot2: [f32; 4],
    pub(super) pos: [f32; 3],
    pub(super) model_id: u32,
    /// TV: material id into the global palette (binding 12).
    pub(super) material: u32,
    /// TV: per-instance alpha multiplier, normalised to `0..=1`.
    pub(super) alpha_mul: f32,
    /// Sprite shadow flags (mirror of `roxlap_formats::sprite` bits 4/5):
    /// bit4 = NO_SHADOW_CAST, bit5 = NO_SHADOW_RECEIVE. `0` ⇒ casts + receives.
    pub(super) flags: u32,
    /// Per-instance RGB tint, packed `0x00RRGGBB` (white `0x00FF_FFFF` = no-op).
    pub(super) tint: u32,
}

impl SpriteModelMeta {
    /// Everything but the offsets into the shared buffers.
    fn new(m: &SpriteModel) -> Self {
        Self {
            occ_words_per_col: m.occ_words_per_col,
            dims: m.dims,
            has_vox_materials: (!m.materials.is_empty()).into(),
            pivot: m.pivot,
            voxel_world_size: m.voxel_world_size,
            occupied: Occupied::from_model(m),
            ..Self::zeroed()
        }
    }
}

impl SpriteInstanceGpu {
    pub(super) fn new(model_id: u32, i: &SpriteInstance) -> Self {
        let [inv_rot0, inv_rot1, inv_rot2] = i.transform.inv_rot;
        Self {
            inv_rot0,
            inv_rot1,
            inv_rot2,
            pos: i.transform.pos,
            model_id,
            material: i.material.into(),
            alpha_mul: f32::from(i.alpha_mul) / 255.0,
            flags: i.flags,
            tint: i.tint,
        }
    }
}

/// Invert a 3×3 matrix given as basis columns `[c0, c1, c2]`,
/// returning the inverse as columns. For an orthonormal basis this is
/// the transpose; the general path covers rotation + non-unit scale.
#[must_use]
pub(super) fn mat3_inverse(cols: [[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let [a, b, c] = cols.map(Vec3::from_array); // columns
    let (bc, ca, ab) = (b.cross(c), c.cross(a), a.cross(b));
    // Determinant via scalar triple product a · (b × c).
    let det = a.dot(bc);
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    // Inverse rows are (b×c, c×a, a×b)/det; return as columns of the
    // inverse, i.e. transpose of those rows.
    Some(
        Mat3::from_cols(bc * inv_det, ca * inv_det, ab * inv_det)
            .transpose()
            .to_cols_array_2d(),
    )
}

/// GPU-resident registry + instances: every model's occupancy /
/// colours / offsets concatenated into shared storage buffers, a
/// per-model metadata table, and a capacity-sized instance buffer
/// rewritten each frame with the frustum-visible subset (GPU.10.2).
/// One bind group serves all models (same approach as the multi-grid
/// scene).
pub struct SpriteRegistryResident {
    /// Concatenated per-model occupancy bitmaps (1 bit per voxel,
    /// 32 per u32 word, z innermost within a column); each model's
    /// region starts at its `model_meta` `occupancy_offset`.
    pub occupancy: wgpu::Buffer,
    /// Concatenated packed voxel colours, one u32 per solid voxel
    /// (blue bits 0-7, green 8-15, red 16-23; the high byte is carried
    /// through but unread — sprite shading comes from the per-instance
    /// `kv6colmul` table). Rank-indexed via [`Self::color_offsets`].
    pub colors: wgpu::Buffer,
    /// Per-voxel surface-normal index, concatenated across models in the
    /// same layout as [`colors`](Self::colors). The shader indexes the
    /// per-instance `kv6colmul` table by it.
    pub dirs: wgpu::Buffer,
    /// Per-voxel material id (TV.3), same layout as [`colors`](Self::colors)
    /// (one u32 per voxel). `0` for models without per-voxel materials; the
    /// per-model `has_vox_materials` flag in `model_meta` says whether to use
    /// it (else the shader falls back to the instance's uniform material).
    pub materials_vox: wgpu::Buffer,
    /// Concatenated per-model `cols + 1` prefix tables: column
    /// `(x, y)`'s colours span
    /// `colors[offsets[col] .. offsets[col + 1]]` (offsets are local
    /// to the model's colour block).
    pub color_offsets: wgpu::Buffer,
    /// Per-model metadata table (std430, 80 B each): occupied bounds, offsets,
    /// dims, pivot, per-voxel-materials flag, and the mip entry's
    /// `voxel_world_size`. Indexed by the instance's culled `model_id`.
    pub model_meta: wgpu::Buffer,
    /// Holds up to `instance_capacity` instances; the visible subset
    /// is packed into `[0, count)` each frame by [`Self::cull_bin_upload`].
    pub instances: wgpu::Buffer,
    /// Allocation size of [`Self::instances`] in records (grown
    /// power-of-2-style by `append_instances`); the per-frame visible
    /// count is at most this.
    pub instance_capacity: u32,
    /// Per-visible-instance `kv6colmul[256]` tables, packed in the same
    /// order as the `instances` buffer each frame (two u32 per u64
    /// entry: lanes 0|1 then 2|3). Sized `instance_capacity * 256 * 2`
    /// u32; rewritten by [`Self::cull_bin_upload`].
    pub colmul: wgpu::Buffer,
    /// Offset and count into [`Self::tile_instances`] per screen tile.
    pub tile_ranges: wgpu::Buffer,
    /// Indices of visible instances, grouped by tile.
    pub tile_instances: wgpu::Buffer,
    /// Whether [`Self::colmul`] is filled with the identity table, so an
    /// unlit frame can skip writing it.
    colmul_identity: bool,

    /// Every instance, visible or not.
    pub(super) cull: Vec<CullInstance>,
    /// `chains[chain_id]` lists a model's entries, finest first. Empty
    /// once the model is removed.
    pub(super) chains: Vec<Vec<u32>>,
    /// What [`Self::model_meta`] holds, one record per entry.
    pub(super) meta: Vec<SpriteModelMeta>,
    /// Entries of removed models. They keep their place, so that the ids
    /// of the others stay valid.
    pub(super) dead: Vec<bool>,
    /// Placement of the entries in the three per-voxel buffers.
    pub(super) colors_alloc: ColorsAllocator,
    /// Words in use of [`Self::occupancy`] and [`Self::color_offsets`],
    /// which hold the entries without gaps.
    pub(super) occ_used: u32,
    coloff_used: u32,

    /// Reset by everything that changes the outcome of a cull.
    pub(super) last_cull: Option<LastCull>,
    pub(super) scratch: CullScratch,
    pub(super) casters: Casters,
}

/// Which array of a model goes into a shared buffer, and where its record
/// keeps the offset.
type Concat = (
    fn(&SpriteModel) -> &[u32],
    fn(&mut SpriteModelMeta) -> &mut u32,
);
const OCCUPANCY: Concat = (|m| &m.occupancy, |meta| &mut meta.occupancy_offset);
const COLOR_OFFSETS: Concat = (|m| &m.color_offsets, |meta| &mut meta.color_offsets_offset);

fn roomy_buffer(device: &wgpu::Device, label: &str, words: &[u32]) -> wgpu::Buffer {
    let capacity = with_headroom(words.len() as u32) as usize;
    filled_buffer(device, label, words, capacity)
}

/// Written by the cull before anything reads it.
fn instances_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    filled_buffer::<SpriteInstanceGpu>(device, "roxlap-gpu sprites.instances", &[], capacity)
}

/// Contents for the three buffers with one word per voxel. They share an
/// allocator, so an entry sits at the same offset in each.
struct PackedVoxels {
    colors: Vec<u32>,
    dirs: Vec<u32>,
    materials: Vec<u32>,
}

impl PackedVoxels {
    fn new(words: u32) -> Self {
        let zeros = vec![0; words as usize];
        Self {
            colors: zeros.clone(),
            dirs: zeros.clone(),
            materials: zeros,
        }
    }

    fn put(&mut self, offset: u32, model: &SpriteModel) {
        let start = offset as usize;
        self.colors[start..start + model.colors.len()].copy_from_slice(&model.colors);
        self.dirs[start..start + model.dirs.len()].copy_from_slice(&model.dirs);
        for (word, &material) in self.materials[start..].iter_mut().zip(&model.materials) {
            *word = material.into();
        }
    }

    fn buffers(&self, device: &wgpu::Device) -> [wgpu::Buffer; 3] {
        [
            ("roxlap-gpu sprites.colors", &self.colors),
            ("roxlap-gpu sprites.dirs", &self.dirs),
            ("roxlap-gpu sprites.materials_vox", &self.materials),
        ]
        .map(|(label, words)| filled_buffer(device, label, words, 0))
    }
}

/// A storage buffer that starts with `data`, with room for `capacity`
/// records and at least one.
pub(super) fn filled_buffer<T: Pod>(
    device: &wgpu::Device,
    label: &str,
    data: &[T],
    capacity: usize,
) -> wgpu::Buffer {
    let records = capacity.max(data.len()).max(1);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (records * size_of::<T>()) as u64,
        // Tests read the contents back.
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    if !data.is_empty() {
        buffer
            .slice(..size_of_val(data) as u64)
            .get_mapped_range_mut()
            .expect("mapped at creation")
            .copy_from_slice(bytemuck::cast_slice(data));
    }
    buffer.unmap();
    buffer
}

/// Write `data` from the start, into a bigger buffer if it doesn't fit.
fn write_or_grow<T: Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    buffer: &mut wgpu::Buffer,
    data: &[T],
) {
    if size_of_val(data) as u64 > buffer.size() {
        *buffer = filled_buffer(device, label, data, data.len().next_power_of_two());
    } else {
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(data));
    }
}

fn write_words(queue: &wgpu::Queue, buffer: &wgpu::Buffer, word: u32, data: &[u32]) {
    queue.write_buffer(buffer, u64::from(word) * 4, bytemuck::cast_slice(data));
}

/// Lay one array of every live entry out without gaps and store where
/// each one starts. Dead entries take no space.
fn concat(
    registry: &SpriteModelRegistry,
    meta: &mut [SpriteModelMeta],
    dead: &[bool],
    data: fn(&SpriteModel) -> &[u32],
    offset: fn(&mut SpriteModelMeta) -> &mut u32,
) -> Vec<u32> {
    let mut all = Vec::new();
    for ((model, meta), &dead) in registry.entries.iter().zip(meta).zip(dead) {
        *offset(meta) = if dead { 0 } else { all.len() as u32 };
        if !dead {
            all.extend_from_slice(data(model));
        }
    }
    all
}

impl SpriteRegistryResident {
    /// Enough for one record of any buffer the terrain pass binds from
    /// here, for the frames that bind a stand-in.
    pub(crate) const STAND_IN_BYTES: u64 = size_of::<SpriteModelMeta>() as u64;

    /// Concatenate `registry`'s models into shared buffers and prepare
    /// `instances` for per-frame culling. Model-relative indices stay
    /// as built; the shader adds each model's base offset from the
    /// metadata table.
    #[must_use]
    pub fn upload(
        device: &wgpu::Device,
        registry: &SpriteModelRegistry,
        instances: &[SpriteInstance],
    ) -> Self {
        let entries = &registry.entries;
        let mut meta: Vec<_> = entries.iter().map(SpriteModelMeta::new).collect();
        let dead = vec![false; meta.len()];
        let occupancy = concat(registry, &mut meta, &dead, OCCUPANCY.0, OCCUPANCY.1);
        let offsets = concat(registry, &mut meta, &dead, COLOR_OFFSETS.0, COLOR_OFFSETS.1);
        let colors_alloc = ColorsAllocator::default();
        let empty = |label| filled_buffer::<u32>(device, label, &[], 0);
        let cull: Vec<_> = instances
            .iter()
            .map(|i| CullInstance::new(registry, i))
            .collect();
        let mut resident = Self {
            occupancy: filled_buffer(device, "roxlap-gpu sprites.occupancy", &occupancy, 0),
            color_offsets: filled_buffer(device, "roxlap-gpu sprites.color_offsets", &offsets, 0),
            // Filled by the repack below.
            colors: empty("roxlap-gpu sprites.colors"),
            dirs: empty("roxlap-gpu sprites.dirs"),
            materials_vox: empty("roxlap-gpu sprites.materials_vox"),
            model_meta: empty("roxlap-gpu sprites.model_meta"),
            instances: instances_buffer(device, cull.len()),
            instance_capacity: cull.len() as u32,
            colmul: empty("roxlap-gpu sprites.colmul"),
            tile_ranges: empty("roxlap-gpu sprites.tile_ranges"),
            tile_instances: empty("roxlap-gpu sprites.tile_instances"),
            colmul_identity: false,
            cull,
            chains: registry.chains.clone(),
            meta,
            dead,
            colors_alloc,
            occ_used: occupancy.len() as u32,
            coloff_used: offsets.len() as u32,
            last_cull: None,
            scratch: CullScratch::default(),
            casters: Casters::default(),
        };
        resident.repack_voxels(device, registry);
        resident.model_meta =
            filled_buffer(device, "roxlap-gpu sprites.model_meta", &resident.meta, 0);
        resident
    }

    /// Number of resident instances (the cull set length).
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.cull.len()
    }

    /// Append new instances **without** re-uploading any model volume —
    /// the incremental counterpart to [`Self::upload`], for streaming
    /// spawns (asteroids, projectiles, …). Returns the index of the first
    /// appended instance; the block occupies `[base, base + N)`.
    ///
    /// The model volumes are untouched, so every appended instance must
    /// reference a `model_id` (LOD chain) that was already present in the
    /// `registry` passed to [`Self::upload`]. Registering a *new* model
    /// still requires a full [`Self::upload`] (its voxels must be laid
    /// into the shared buffers). `registry` here is only read for the new
    /// instances' bound-sphere radii and must be the resident one.
    ///
    /// The `instances` GPU buffer is only *grown* here (power-of-two,
    /// amortised O(1)); its contents are **not** written. [`Self::
    /// cull_bin_upload`] rewrites the whole visible range from `cull` every
    /// frame before the sprite pass reads it — exactly as for the static
    /// instances — so appending only needs to extend `cull` and ensure
    /// capacity. Writing the buffer here too caused a mid-frame
    /// write-while-in-flight hazard on some drivers (a stray full-screen
    /// flash on append). `colmul` likewise grows lazily in
    /// `cull_bin_upload`. After a removal the capacity is not shrunk.
    pub fn append_instances(
        &mut self,
        device: &wgpu::Device,
        registry: &SpriteModelRegistry,
        instances: &[SpriteInstance],
    ) -> u32 {
        let base = self.cull.len() as u32;
        if instances.is_empty() {
            return base;
        }
        self.last_cull = None;
        for i in instances {
            debug_assert!(
                (i.model_id as usize) < self.chains.len(),
                "append_instances: model {} isn't resident",
                i.model_id
            );
            self.cull.push(CullInstance::new(registry, i));
        }
        if self.cull.len() > self.instance_capacity as usize {
            let capacity = self.cull.len().next_power_of_two();
            self.instance_capacity = capacity as u32;
            self.instances = instances_buffer(device, capacity);
        }
        base
    }

    /// Remove the instance at `index` by swap-remove — O(1), no GPU work
    /// (the next [`Self::cull_bin_upload`] repacks the visible set from
    /// the shrunk cull list). Capacity is retained for reuse.
    ///
    /// Returns `Some(old_last)` when a different instance was moved into
    /// `index` to fill the hole (its index changed from `old_last` to
    /// `index` — callers holding instance handles must fix up that one),
    /// or `None` if `index` was the last element or out of range. Because
    /// this reorders, any [`Self::set_instance_colmul`] table set by
    /// position should be re-applied after a removal.
    pub fn remove_instance(&mut self, index: usize) -> Option<usize> {
        if index >= self.cull.len() {
            return None;
        }
        self.last_cull = None;
        let last = self.cull.len() - 1;
        self.cull.swap_remove(index);
        (index != last).then_some(last)
    }

    /// Set the per-instance `kv6colmul[256]` lighting tables (voxlap's
    /// `update_reflects` output), in the same order/length as the
    /// instances passed to [`Self::upload`]. The next
    /// [`Self::cull_bin_upload`] packs the visible subset to the GPU.
    /// Instances beyond `tables.len()` keep their previous tables.
    pub fn set_instance_colmul(&mut self, tables: &[[u64; 256]]) {
        self.last_cull = None;
        for (instance, &table) in self.cull.iter_mut().zip(tables) {
            match &mut instance.colmul {
                Some(held) => **held = table,
                none => *none = Some(Box::new(table)),
            }
        }
    }

    /// Refresh instance poses in place from `instances` — for animated
    /// sprites (e.g. KFA limbs re-posed each frame) — **without** any
    /// model-volume re-upload. `instances` must match the set passed to
    /// [`Self::upload`] in length + order; each keeps its `model_id`
    /// (LOD chain) so only the transform + cull centre change. No GPU
    /// write happens here: the next [`Self::cull_bin_upload`] re-uploads
    /// the packed visible subset, as it already does every frame.
    pub fn update_transforms(&mut self, instances: &[SpriteInstance]) {
        debug_assert_eq!(
            instances.len(),
            self.cull.len(),
            "update_transforms instance count must match upload"
        );
        self.last_cull = None;
        for (cull, instance) in self.cull.iter_mut().zip(instances) {
            cull.set_pose(instance);
        }
    }

    /// Repoint instance `idx` at a different LOD chain — the per-frame
    /// **flipbook** step for animated voxel clips (VCL.2). The instance's
    /// transform / colmul are untouched; only which model's volume it
    /// draws changes. The new chain's volume must already be resident
    /// (uploaded via [`Self::add_model`] / [`Self::upload`]); `registry`
    /// is the one those uploads used (so the bounding radius reseeds from
    /// the new model). Like [`Self::update_transforms`], this is a CPU-side
    /// rewrite — the next [`Self::cull_bin_upload`] re-uploads the packed
    /// visible subset, so it costs nothing extra on the GPU. No-op if `idx`
    /// is out of range.
    ///
    /// All frames of a clip share the same `dims`, so a flipbook swap
    /// leaves the bounding radius unchanged; reseeding it anyway keeps the
    /// method correct for arbitrary chain swaps.
    pub fn set_instance_model(
        &mut self,
        registry: &SpriteModelRegistry,
        idx: usize,
        chain_id: u32,
    ) {
        if let (Some(model), Some(instance)) =
            (registry.model_checked(chain_id), self.cull.get_mut(idx))
        {
            instance.set_model(chain_id, model.bound_radius());
            self.last_cull = None;
        }
    }

    /// re-upload only the entries of LOD chain
    /// `chain_id` after an in-place edit (carve / recolour) of its model,
    /// **without** rebuilding the whole registry. `registry` must be the
    /// same registry uploaded (same entry ids), with chain `chain_id`'s
    /// entries already edited (`model_mut` + `rebuild_lod`).
    ///
    /// For each entry: occupancy + color_offsets are dims-fixed, so they
    /// are written in place; colors + dirs (variable, parallel) go through
    /// the suballocator — written in place when they fit the slack,
    /// relocated (with a `model_meta` rewrite) when they outgrow it, and
    /// only when the buffer tail overflows are colors/dirs grown + the
    /// whole registry repacked. Instances / cull / colmul are untouched
    /// (a carve never moves an instance or grows its bounds) — that is the
    /// win over [`Self::upload`].
    ///
    /// # Panics (debug)
    /// If an entry's dims changed (occupancy / color_offsets length), which
    /// the in-place path can't absorb — growing dims needs a full
    /// re-upload via [`Self::upload`].
    pub fn update_model(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        registry: &SpriteModelRegistry,
        chain_id: u32,
    ) {
        self.last_cull = None;
        let mut repack = false;
        for &e in &self.chains[chain_id as usize] {
            let e = e as usize;
            let model = &registry.entries[e];
            let old = self.meta[e];
            debug_assert_eq!(model.dims, old.dims, "update_model: entry {e} was resized");
            write_words(
                queue,
                &self.occupancy,
                old.occupancy_offset,
                &model.occupancy,
            );
            write_words(
                queue,
                &self.color_offsets,
                old.color_offsets_offset,
                &model.color_offsets,
            );
            let len = model.colors.len() as u32;
            let placed = self.colors_alloc.place(e, len);
            if let Some(offset) = placed {
                let mut packed = PackedVoxels::new(len);
                packed.put(0, model);
                self.write_voxels(queue, offset, &packed);
            }
            repack |= placed.is_none();
            // The edit may have moved the occupied box, even if the number
            // of voxels is the same.
            let meta = SpriteModelMeta {
                occupancy_offset: old.occupancy_offset,
                color_offsets_offset: old.color_offsets_offset,
                colors_offset: placed.unwrap_or(old.colors_offset),
                ..SpriteModelMeta::new(model)
            };
            if bytemuck::bytes_of(&meta) != bytemuck::bytes_of(&old) {
                self.meta[e] = meta;
                let at = (e * size_of::<SpriteModelMeta>()) as u64;
                queue.write_buffer(&self.model_meta, at, bytemuck::bytes_of(&meta));
            }
        }
        if repack {
            self.repack_voxels(device, registry);
            self.write_meta(device, queue, 0);
        }
    }

    /// Give the per-voxel buffers fresh room for every entry, which moves
    /// them all. The caller writes [`Self::model_meta`].
    fn repack_voxels(&mut self, device: &wgpu::Device, registry: &SpriteModelRegistry) {
        self.layout_voxels(registry);
        let mut packed = PackedVoxels::new(self.colors_alloc.cap_total());
        for (slot, model) in self.colors_alloc.slots.iter().zip(&registry.entries) {
            if slot.len != 0 {
                packed.put(slot.off, model);
            }
        }
        [self.colors, self.dirs, self.materials_vox] = packed.buffers(device);
        log::debug!(
            "sprite voxel buffers repacked to {} words",
            packed.colors.len()
        );
    }

    fn layout_voxels(&mut self, registry: &SpriteModelRegistry) {
        let lens: Vec<_> = registry
            .entries
            .iter()
            .zip(&self.dead)
            .map(|(model, &dead)| if dead { 0 } else { model.colors.len() as u32 })
            .collect();
        self.colors_alloc.repack(&lens);
        for (meta, slot) in self.meta.iter_mut().zip(&self.colors_alloc.slots) {
            meta.colors_offset = if slot.len == 0 { 0 } else { slot.off };
        }
    }

    // Only the appended suffix needs a CPU upload. Move the unchanged,
    // already resident prefix directly between GPU buffers. Queue submission
    // also orders any outstanding writes to the source before the copies.
    fn grow_voxels(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        registry: &SpriteModelRegistry,
        first: usize,
    ) {
        let old = std::mem::take(&mut self.colors_alloc);
        self.layout_voxels(registry);
        let copies = self.colors_alloc.relocations(&old, first);
        let size = u64::from(self.colors_alloc.cap_total()) * 4;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for (buffer, label) in [
            (&mut self.colors, "roxlap-gpu sprites.colors"),
            (&mut self.dirs, "roxlap-gpu sprites.dirs"),
            (&mut self.materials_vox, "roxlap-gpu sprites.materials_vox"),
        ] {
            let grown = crate::bindings::buffer(device, label, size, buffer.usage());
            for &(src, dst, words) in &copies {
                encoder.copy_buffer_to_buffer(
                    buffer,
                    u64::from(src) * 4,
                    &grown,
                    u64::from(dst) * 4,
                    u64::from(words) * 4,
                );
            }
            *buffer = grown;
        }
        queue.submit([encoder.finish()]);
    }

    fn write_voxels(&self, queue: &wgpu::Queue, offset: u32, voxels: &PackedVoxels) {
        write_words(queue, &self.colors, offset, &voxels.colors);
        write_words(queue, &self.dirs, offset, &voxels.dirs);
        write_words(queue, &self.materials_vox, offset, &voxels.materials);
    }

    /// Append a new model (its full LOD chain) to the resident registry
    /// **without** re-uploading the existing models' volumes — the
    /// incremental counterpart to a full [`Self::upload`], for streaming
    /// in new geometry (unique asteroids, generated meshes).
    ///
    /// Contract (mirrors [`Self::update_model`]): the caller owns the
    /// `SpriteModelRegistry`, has just appended this chain to it (e.g. via
    /// [`SpriteModelRegistry::add_lod`]), and passes the resulting
    /// `chain_id`. The chain's entries must be the registry's newest (ids
    /// `>= ` the resident entry count) — entries are append-only.
    ///
    /// Instances may reference the new chain immediately after this call.
    pub fn add_model(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        registry: &SpriteModelRegistry,
        chain_id: u32,
    ) {
        debug_assert_eq!(chain_id as usize, self.chains.len());
        self.add_models(device, queue, registry);
    }

    /// Publish all chains appended since the previous upload, in registry
    /// order. The registry must be the resident one, with the old prefix
    /// unchanged. Each buffer grows at most once for the entire batch.
    pub fn add_models(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        registry: &SpriteModelRegistry,
    ) {
        let first = self.meta.len();
        let new = &registry.entries[first..];
        if new.is_empty() {
            return;
        }
        self.last_cull = None;
        self.chains
            .extend_from_slice(&registry.chains[self.chains.len()..]);
        let (occ_start, coloff_start) = (self.occ_used, self.coloff_used);
        let mut repack = false;
        for model in new {
            // After one overflow the repack places every entry anyway.
            let colors = self.colors_alloc.push(model.colors.len() as u32);
            repack |= colors.is_none();
            self.meta.push(SpriteModelMeta {
                occupancy_offset: self.occ_used,
                colors_offset: colors.unwrap_or(0),
                color_offsets_offset: self.coloff_used,
                ..SpriteModelMeta::new(model)
            });
            self.dead.push(false);
            self.occ_used += model.occupancy.len() as u32;
            self.coloff_used += model.color_offsets.len() as u32;
        }

        // Growing a buffer closes the gaps of removed models, which moves
        // the older entries too.
        let fits = |used: u32, buffer: &wgpu::Buffer| u64::from(used) * 4 <= buffer.size();
        let mut moved = repack;
        if fits(self.occ_used, &self.occupancy) {
            let words: Vec<u32> = new.iter().flat_map(|m| &m.occupancy).copied().collect();
            write_words(queue, &self.occupancy, occ_start, &words);
        } else {
            self.compact_occupancy(device, registry);
            moved = true;
        }
        if fits(self.coloff_used, &self.color_offsets) {
            let words: Vec<u32> = new.iter().flat_map(|m| &m.color_offsets).copied().collect();
            write_words(queue, &self.color_offsets, coloff_start, &words);
        } else {
            self.compact_color_offsets(device, registry);
            moved = true;
        }
        if repack {
            self.grow_voxels(device, queue, registry, first);
        }
        self.write_new_voxels(queue, registry, first);
        self.write_meta(device, queue, if moved { 0 } else { first });
    }

    /// Write the voxels of the entries from `first` on, in as few pieces
    /// as possible. Reused slots may lie between older models.
    fn write_new_voxels(&self, queue: &wgpu::Queue, registry: &SpriteModelRegistry, first: usize) {
        let mut models = registry.entries[first..].iter();
        for run in self.colors_alloc.upload_runs(first) {
            let start = run[0].off;
            let last = run[run.len() - 1];
            let mut packed = PackedVoxels::new(last.off + last.len - start);
            for (slot, model) in run.iter().zip(&mut models) {
                packed.put(slot.off - start, model);
            }
            self.write_voxels(queue, start, &packed);
        }
    }

    /// Bring [`Self::model_meta`] up to date from entry `first` on.
    fn write_meta(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, first: usize) {
        let count = self.meta.len();
        if size_of_val(self.meta.as_slice()) as u64 > self.model_meta.size() {
            let capacity = count + count / 2 + 8;
            self.model_meta = filled_buffer(
                device,
                "roxlap-gpu sprites.model_meta",
                &self.meta,
                capacity,
            );
        } else {
            let at = size_of_val(&self.meta[..first]) as u64;
            let new = bytemuck::cast_slice(&self.meta[first..]);
            queue.write_buffer(&self.model_meta, at, new);
        }
    }

    /// Number of removed-but-not-yet-compacted models (tombstoned chains).
    /// A caller streams `add_model` / `remove_model` and calls
    /// [`Self::compact`] once this (relative to [`Self::live_model_count`])
    /// crosses a threshold.
    #[must_use]
    pub fn dead_model_count(&self) -> usize {
        self.chains.iter().filter(|c| c.is_empty()).count()
    }

    /// Number of live (non-removed) models.
    #[must_use]
    pub fn live_model_count(&self) -> usize {
        self.chains.iter().filter(|c| !c.is_empty()).count()
    }

    /// Remove a model (tombstone its LOD chain) — the counterpart to
    /// [`Self::add_model`]. O(chain length): marks the chain's entries
    /// dead and frees their `colors`/`dirs` slots for reuse by a later
    /// `add_model`. The `occupancy` / `color_offsets` holes are **not**
    /// reclaimed until [`Self::compact`]; entry ids (and the caller's other
    /// `chain_id`s) stay stable.
    ///
    /// Instances of the removed chain are **not** dropped here — they
    /// linger in the cull set but draw as nothing (skipped in
    /// [`Self::cull_bin_upload`]); the caller removes them via
    /// [`Self::remove_instance`] when convenient. A no-op if `chain_id` is
    /// out of range or already removed.
    pub fn remove_model(&mut self, chain_id: u32) {
        let Some(chain) = self.chains.get_mut(chain_id as usize) else {
            return;
        };
        for e in std::mem::take(chain) {
            self.dead[e as usize] = true;
            self.colors_alloc.free(e as usize);
        }
        self.last_cull = None;
    }

    /// Reclaim the holes left by [`Self::remove_model`]: rebuild the shared
    /// volume buffers from the live entries only, dropping every dead
    /// entry's data. Entry ids and `chain_id`s are preserved (dead entries
    /// keep a zero-length `meta` tombstone), so the caller's handles stay
    /// valid and no remap is needed.
    ///
    /// `registry` must be the resident one (entry ids 1:1, as for
    /// [`Self::add_model`] / [`Self::update_model`]). O(live volume) —
    /// call it when [`Self::dead_model_count`] is high, not every frame.
    pub fn compact(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        registry: &SpriteModelRegistry,
    ) {
        self.last_cull = None;
        self.compact_occupancy(device, registry);
        self.compact_color_offsets(device, registry);
        self.repack_voxels(device, registry);
        self.write_meta(device, queue, 0);
    }

    fn compact_occupancy(&mut self, device: &wgpu::Device, registry: &SpriteModelRegistry) {
        let (data, offset) = OCCUPANCY;
        let words = concat(registry, &mut self.meta, &self.dead, data, offset);
        self.occ_used = words.len() as u32;
        self.occupancy = roomy_buffer(device, "roxlap-gpu sprites.occupancy", &words);
    }

    fn compact_color_offsets(&mut self, device: &wgpu::Device, registry: &SpriteModelRegistry) {
        let (data, offset) = COLOR_OFFSETS;
        let words = concat(registry, &mut self.meta, &self.dead, data, offset);
        self.coloff_used = words.len() as u32;
        self.color_offsets = roomy_buffer(device, "roxlap-gpu sprites.color_offsets", &words);
    }

    /// Upload the result of a cull with at least one visible instance.
    pub(super) fn upload_visible(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let s = &self.scratch;
        queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(&s.visible));
        write_or_grow(
            device,
            queue,
            "roxlap-gpu sprites.tile_ranges",
            &mut self.tile_ranges,
            &s.tile_ranges,
        );
        write_or_grow(
            device,
            queue,
            "roxlap-gpu sprites.tile_instances",
            &mut self.tile_instances,
            &s.tile_instances,
        );
        let label = "roxlap-gpu sprites.colmul";
        if !s.colmul.is_empty() {
            write_or_grow(device, queue, label, &mut self.colmul, &s.colmul);
            self.colmul_identity = false;
        } else if !self.colmul_identity
            || self.colmul.size() < size_of_val(&IDENTITY_COLMUL) as u64 * s.visible.len() as u64
        {
            let tables = vec![IDENTITY_COLMUL; s.visible.len().next_power_of_two()];
            self.colmul = filled_buffer(device, label, &tables, 0);
            self.colmul_identity = true;
        }
    }
}
