//! Clean-room KV6 sprite raycaster for the DDA backend (Substage
//! DDA.8).
//!
//! Renders KV6 sprites by **per-pixel ray casting**: for every screen
//! pixel the sprite covers, transform the camera ray into the sprite's
//! local voxel space, 3D-DDA through the KV6, and depth-composite the
//! first solid voxel against the shared z-buffer. Clean-room (no voxlap
//! code), the sprite counterpart to the terrain renderer in
//! [`crate::dda`].
//!
//! **Depth parity.** Transforming the ray by the inverse sprite basis
//! leaves the ray parameter unchanged in world units — a hit at local
//! parameter `t` is at world point `cam.pos + dir·t` — so the
//! perpendicular depth is `t · (dir·forward)`, exactly the convention
//! [`crate::dda`] writes for terrain. Sprites therefore occlude and are
//! occluded by DDA terrain correctly.
//!
//! Shading reads the KV6 voxel's baked brightness byte (high byte of
//! the packed colour) via `crate::dda::shade` — the clean-room
//! brightness model, not voxlap's `dir`-LUT reflection shading.

use glam::{DVec3, IVec3, Mat3, Vec3};
use rayon::prelude::*;
use roxlap_formats::Rgb;
use roxlap_formats::kv6::Kv6;
use roxlap_formats::material::{Material, MaterialTable, material_for_color};
use roxlap_formats::sprite::{
    SPRITE_FLAG_INVISIBLE, SPRITE_FLAG_LIGHT_AMBIENT_ONLY, SPRITE_FLAG_LIGHT_WORLD_UP,
    SPRITE_FLAG_NO_Z, Sprite,
};
use roxlap_formats::voxel_clip::{DecodedClip, VoxelFrame};

use std::ops::Range;
use std::sync::Arc;

use crate::camera_math::CameraState;
use crate::color::{brightness, channels, f32_to_rgb, full_bright, pack, rgb_to_f32};
use crate::dda::{
    CpuLights, ShadowTester, WorldOccluder, WorldShadow, WorldShadowCtx, emissive_shade,
    intersect_aabb, pixel_ray, shade, shade_dynamic,
};
use crate::face_cache::FaceCache;
use crate::grid_walk::GridWalk;
use crate::layers::Layers;
use crate::opticast::OpticastSettings;

#[cfg(target_arch = "x86_64")]
#[path = "dda_sprite/packet_avx2.rs"]
mod packet;

/// No packet version here; every ray goes through [`first_solid`].
#[cfg(not(target_arch = "x86_64"))]
mod packet {
    use super::{CameraState, GridWalk, Mat3, OpticastSettings, SpriteDense, Vec3};

    pub(super) enum Packets {}
    pub(super) enum Hits {}

    impl Packets {
        pub(super) fn new(
            _: &SpriteDense,
            _: &CameraState,
            _: &OpticastSettings,
            _: Mat3,
            _: Vec3,
        ) -> Option<Self> {
            None
        }

        pub(super) fn cast8(&self, _: u32, _: u32) -> Option<Hits> {
            match *self {}
        }
    }

    impl Hits {
        pub(super) fn get(&self, _: usize) -> Option<GridWalk> {
            match *self {}
        }
    }
}
use packet::Packets;

/// Rays per packet.
const LANES: usize = 8;

/// Near-plane parameter: voxels nearer than this (camera-forward) are
/// dropped, keeping the pinhole divide finite.
const NEAR_Z: f32 = 1.0;

// Accumulate the half-open occupied box while decoding. Large editable
// pages often contain just a couple of cells after a fracture.
#[derive(Clone, Copy)]
struct Occupied {
    min: [i32; 3],
    max: [i32; 3],
}

impl Occupied {
    const EMPTY: Self = Self {
        min: [i32::MAX; 3],
        max: [0; 3],
    };

    fn include(&mut self, p: [i32; 3]) {
        for (i, v) in p.into_iter().enumerate() {
            self.min[i] = self.min[i].min(v);
            self.max[i] = self.max[i].max(v + 1);
        }
    }
}

/// Dense occupancy + colour grid for one sprite frame, plus its pivot —
/// the decoded form the per-pixel raycaster marches. Built once from a
/// [`Kv6`] ([`SpriteDense::from_kv6`]) or a voxel-clip [`VoxelFrame`]
/// ([`SpriteDense::from_voxel_frame`]); the latter lets an animated clip
/// cache every frame's grid up front instead of rebuilding per frame.
///
/// Both sources store only **surface** voxels (a from-air ray's first
/// hit is the visible surface), so the grid is the visible hull.
#[derive(Clone)]
pub struct SpriteDense {
    occupied: Occupied,
    dims: [i32; 3],
    occ: Box<[bool]>,
    col: Box<[u32]>,
    /// Per-voxel material id (TV stage), parallel to [`col`](Self::col) /
    /// [`occ`](Self::occ) (same dense index). **Empty** means every voxel
    /// uses the draw-time uniform material (the TV.1 path); a non-empty
    /// array gives mixed-material models (opaque frame + glass, TV.3). Only
    /// consulted on the [`draw_sprite_dense_shaded`] accumulate path.
    mat: Box<[u8]>,
    pivot: [f32; 3],
    /// World units per voxel (the clip's `voxel_world_size`; `1.0`
    /// for kv6 models). The draw + occluder entries scale the
    /// instance basis by it, mirroring the GPU shader's
    /// `(p - pivot) * voxel_world_size` — CPU/GPU parity for scaled
    /// clips.
    voxel_world_size: f32,
}

impl SpriteDense {
    /// Decode a [`Kv6`]'s surface-voxel run tables into a dense grid.
    #[must_use]
    pub fn from_kv6(kv6: &Kv6) -> Self {
        let dims = [kv6.xsiz as i32, kv6.ysiz as i32, kv6.zsiz as i32];
        let n = (dims[0].max(0) * dims[1].max(0) * dims[2].max(0)) as usize;
        let mut occupied = Occupied::EMPTY;
        let mut occ = vec![false; n].into_boxed_slice();
        let mut col = vec![0u32; n].into_boxed_slice();
        let mut vi = 0usize;
        for x in 0..kv6.xsiz as usize {
            for y in 0..kv6.ysiz as usize {
                let cnt = usize::from(kv6.ylen[x][y]);
                for _ in 0..cnt {
                    let v = kv6.voxels[vi];
                    vi += 1;
                    let z = i32::from(v.z);
                    if z >= 0 && z < dims[2] {
                        let idx = ((x as i32 * dims[1] + y as i32) * dims[2] + z) as usize;
                        occupied.include([x as i32, y as i32, z]);
                        occ[idx] = true;
                        // The high byte is voxlap's shading slot here (often 0),
                        // not a brightness: draw the colour as authored.
                        col[idx] = full_bright(v.col);
                    }
                }
            }
        }
        Self {
            dims,
            occupied,
            occ,
            col,
            mat: Box::default(),
            pivot: [kv6.xpiv, kv6.ypiv, kv6.zpiv],
            voxel_world_size: 1.0,
        }
    }

    /// Like [`from_kv6`](Self::from_kv6) but classifies each voxel into a
    /// material id by colour (TV.3 mixed models) via `material_map`
    /// (`(rgb, material_id)` pairs; see
    /// [`material_for_color`]).
    /// The resulting per-voxel `mat` array is consulted by the
    /// [`draw_sprite_dense_shaded`] accumulate path. An empty map yields the
    /// same all-opaque (uniform) result as `from_kv6`.
    #[must_use]
    pub fn from_kv6_with_materials(kv6: &Kv6, material_map: &[(Rgb, u8)]) -> Self {
        Self::from_kv6(kv6).with_materials(material_map)
    }

    /// Decode a voxel-clip [`VoxelFrame`] (dense-column layout) into the
    /// dense grid, given the clip's `dims` + `pivot`. The frame's columns
    /// are `col = x + y*dims[0]`, each a per-column occupancy bitmask with
    /// an ascending-z colour run — walked here into the raycaster's
    /// `(x·my + y)·mz + z` grid.
    #[must_use]
    pub fn from_voxel_frame(frame: &VoxelFrame, dims: [u32; 3], pivot: [f32; 3]) -> Self {
        let [mx, my, mz] = dims;
        let owpc = mz.div_ceil(32).max(1) as usize;
        let n = (mx * my * mz) as usize;
        let mut occupied = Occupied::EMPTY;
        let mut occ = vec![false; n].into_boxed_slice();
        let mut col = vec![0u32; n].into_boxed_slice();
        for col_idx in 0..(mx * my) as usize {
            let x = col_idx as u32 % mx;
            let y = col_idx as u32 / mx;
            let run_start = frame.color_offsets[col_idx] as usize;
            let mut k = 0usize;
            for z in 0..mz {
                let word = frame.occupancy[col_idx * owpc + (z >> 5) as usize];
                if (word >> (z & 31)) & 1 != 0 {
                    let idx = (((x * my + y) * mz) + z) as usize;
                    occ[idx] = true;
                    occupied.include([x as i32, y as i32, z as i32]);
                    col[idx] = full_bright(frame.colors[run_start + k]);
                    k += 1;
                }
            }
        }
        Self {
            dims: dims.map(|d| d as i32),
            occupied,
            occ,
            col,
            mat: Box::default(),
            pivot,
            voxel_world_size: 1.0,
        }
    }

    /// Set the render scale (world units per voxel) — the clip's
    /// `voxel_world_size`. Chainable; the default is `1.0`.
    #[must_use]
    pub fn with_voxel_world_size(mut self, vws: f32) -> Self {
        self.voxel_world_size = vws;
        self
    }

    /// Like [`from_voxel_frame`](Self::from_voxel_frame) but classifies each
    /// voxel into a material id by colour (TV.3 mixed models) via
    /// `material_map` — the clip analogue of
    /// [`from_kv6_with_materials`](Self::from_kv6_with_materials). An empty
    /// map yields the same all-opaque (uniform) result as `from_voxel_frame`.
    #[must_use]
    pub fn from_voxel_frame_with_materials(
        frame: &VoxelFrame,
        dims: [u32; 3],
        pivot: [f32; 3],
        material_map: &[(Rgb, u8)],
    ) -> Self {
        Self::from_voxel_frame(frame, dims, pivot).with_materials(material_map)
    }

    /// Give each solid voxel the material `material_map` has for its colour.
    /// An empty map leaves the sprite without per-voxel materials.
    fn with_materials(self, material_map: &[(Rgb, u8)]) -> Self {
        if material_map.is_empty() {
            return self;
        }
        let voxels = self.occ.iter().zip(&self.col);
        let mat = voxels
            .map(|(&solid, &color)| {
                if solid {
                    material_for_color(material_map, color)
                } else {
                    0
                }
            })
            .collect();
        Self { mat, ..self }
    }

    #[inline]
    fn idx_of(&self, c: [i32; 3]) -> usize {
        ((c[0] * self.dims[1] + c[1]) * self.dims[2] + c[2]) as usize
    }

    /// Upper bound on the cells one ray can visit.
    fn max_steps(&self) -> usize {
        self.dims.iter().sum::<i32>() as usize + 8
    }
}

/// Inverse of the sprite basis (columns `s | h | f`), or `None` if
/// degenerate. Maps a world delta into local voxel space.
///
/// Not [`Mat3::inverse`]: that has no degeneracy threshold and rounds
/// differently.
fn invert_basis(basis: Mat3) -> Option<Mat3> {
    let (s, h, f) = (basis.x_axis, basis.y_axis, basis.z_axis);
    let adjugate = Mat3::from_cols(h.cross(f), f.cross(s), s.cross(h)).transpose();
    let det = basis.row(0).dot(adjugate.x_axis);
    if det.abs() < 1e-12 {
        return None;
    }
    Some(adjugate * (1.0 / det))
}

/// Lit faces of one sprite: few are in view at once.
type SpriteFaces = FaceCache<256>;

/// World-space centre of a voxel, for flat-per-voxel lighting.
#[inline]
fn voxel_center_world(basis: Mat3, pos: Vec3, pivot: Vec3, cell: [i32; 3]) -> Vec3 {
    pos + basis * (IVec3::from(cell).as_vec3() + 0.5 - pivot)
}

/// Walk a ray (in sprite-local voxel space) to its first solid voxel. The ray
/// parameter is the same as the world ray's.
fn first_solid(dense: &SpriteDense, origin: [f32; 3], dir: [f32; 3]) -> Option<GridWalk> {
    let hi = dense.dims.map(|d| d as f32);
    let t_range = intersect_aabb(origin, dir, [0.0; 3], hi)?;
    first_solid_within(dense, origin, dir, t_range)
}

/// [`first_solid`] for a ray already clipped to `(t_enter, t_exit)`.
#[inline]
fn first_solid_within(
    dense: &SpriteDense,
    origin: [f32; 3],
    dir: [f32; 3],
    t_range: (f32, f32),
) -> Option<GridWalk> {
    let mut walk = GridWalk::enter_box([0; 3], dense.dims, origin, dir, 1.0, t_range);
    for _ in 0..dense.max_steps() {
        if !walk.inside([0; 3], dense.dims) {
            return None;
        }
        if dense.occ[dense.idx_of(walk.cell)] {
            return Some(walk);
        }
        walk.advance();
    }
    None
}

/// XS.2 — one sprite volume in the scene shadow occluder: its decoded dense
/// voxels + world pose, with the cached inverse instance basis for
/// world→sprite-local transforms. PF.8 — the dense grid is shared
/// (`Arc`) with the draw path's per-model cache instead of deep-cloned
/// per occluder rebuild.
struct SpriteOccEntry {
    dense: Arc<SpriteDense>,
    pos: Vec3,
    pivot: Vec3,
    minv: Mat3,
}

/// XS.2 — a [`WorldOccluder`] over sprite volumes, so **sprites cast** hard
/// shadows onto terrain and each other (and so a sprite-receive query also
/// sees other sprites). Owns the decoded [`SpriteDense`] grids; populate with
/// [`Self::push`].
///
/// A world-space shadow ray is transformed into each sprite's local frame and
/// the dense occupancy is DDA-marched. The ray parameter is the same in both
/// frames, so `max_t` holds for scaled instances too. Empty ⇒ casts nothing.
#[derive(Default)]
pub struct SpriteOccluder {
    entries: Vec<SpriteOccEntry>,
}

impl SpriteOccluder {
    /// An empty occluder (casts nothing). Add sprite volumes with
    /// [`push`](Self::push).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether the occluder holds any sprite volumes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Add a decoded sprite volume at a world pose (`pos` = world pivot;
    /// `s`/`h`/`f` = model→world basis columns, the same pose the draw uses).
    /// A degenerate (non-invertible) basis is skipped. PF.8 — takes the
    /// dense grid by `Arc` (an occluder rebuild shares the draw path's
    /// cached decodes instead of re-densifying every caster per frame).
    pub fn push(
        &mut self,
        dense: Arc<SpriteDense>,
        pos: [f32; 3],
        s: [f32; 3],
        h: [f32; 3],
        f: [f32; 3],
    ) {
        // Same clip render scale as the draw entry (see
        // `draw_sprite_dense_shaded`) — shadows must match the pixels.
        let sc = dense.voxel_world_size;
        let Some(minv) = invert_basis(Mat3::from_cols_array_2d(&[s, h, f]) * sc) else {
            return;
        };
        let pivot = dense.pivot.into();
        self.entries.push(SpriteOccEntry {
            dense,
            pos: pos.into(),
            pivot,
            minv,
        });
    }
}

impl WorldOccluder for SpriteOccluder {
    fn occluded_world(&self, origin: DVec3, dir: Vec3, max_t: f32) -> bool {
        self.entries
            .iter()
            .any(|e| sprite_entry_occluded(e, origin, dir, max_t))
    }
}

/// March one sprite entry's dense occupancy along a world-space ray; `true` if
/// a solid voxel blocks it within `max_t` world units.
fn sprite_entry_occluded(e: &SpriteOccEntry, ow: DVec3, dw: Vec3, max_t: f32) -> bool {
    // World → sprite-local voxel space (same transform as the draw). SC.2 —
    // the origin subtraction runs in f64 (both are large world coords, so this
    // avoids catastrophic cancellation) then narrows to f32 for the local
    // basis apply; the sprite frame's coords are small.
    let rel = (ow - e.pos.as_dvec3()).as_vec3();
    let origin = (e.minv * rel + e.pivot).to_array();
    let dir = (e.minv * dw).to_array();

    let hi = e.dense.dims.map(|d| d as f32);
    let Some((t0, t1)) = intersect_aabb(origin, dir, [0.0; 3], hi) else {
        return false;
    };
    let t_enter = t0.max(0.0);
    let t_exit = t1.min(max_t);
    if t_enter > t_exit {
        return false;
    }
    first_solid_within(&e.dense, origin, dir, (t_enter, t_exit)).is_some()
}

/// Material context for a translucent sprite draw (TV stage): the global
/// [`MaterialTable`] plus this instance's uniform material id and per-frame
/// alpha multiplier. Passed (as `Some`) to [`draw_sprite_dense_shaded`] /
/// [`ClipFlipbook::draw_frame_shaded`] to enable front-to-back
/// accumulate-and-continue compositing; `None` (or an all-opaque effective
/// material) takes the existing first-hit opaque path byte-for-byte.
#[derive(Clone, Copy)]
pub struct SpriteShade<'a> {
    /// Global voxel-material palette (per-voxel id → opacity + blend mode).
    pub materials: &'a MaterialTable,
    /// Uniform material id for every voxel of this sprite whose dense
    /// per-voxel `mat` array is empty (the TV.1 whole-sprite material).
    pub material: u8,
    /// Per-instance opacity multiplier (`255` = unscaled), so an effect can
    /// fade out by cheap per-frame updates without re-uploading the volume.
    pub alpha_mul: u8,
    /// Per-instance RGB colour tint, packed `0x00RRGGBB` — each rendered
    /// voxel's colour is multiplied by it. `0x00FF_FFFF` (white) is a no-op.
    pub tint: u32,
    /// DL.7 — world-space dynamic lights. When `enabled`, the opaque hit is
    /// lit (sun + point lights + cel + ramp, flat per voxel) instead of the
    /// baked `shade`. `CpuLights::default()` (disabled) ⇒ unchanged.
    pub lights: CpuLights<'a>,
    /// XS.2 — world-space scene occluder for **sprites receiving** hard
    /// shadows: a lit sprite voxel marches a shadow ray (world space) against
    /// this and is darkened where terrain / other sprites block the caster.
    /// `None` (the default) ⇒ unshadowed sprites (the pre-XS.2 look).
    pub shadow: Option<&'a dyn WorldOccluder>,
}

/// Per-instance RGB tint: multiply `color`'s RGB by `tint`'s (both packed,
/// `tint`'s channels normalised by 255), preserving `color`'s high byte. White
/// tint (`0x00FF_FFFF`) returns `color` unchanged. Mirrors the GPU `apply_tint`.
#[inline]
fn tint_packed(color: u32, tint: u32) -> u32 {
    if full_bright(tint) == full_bright(Rgb::WHITE.0) {
        return color;
    }
    pack(brightness(color), channels(color) * channels(tint) / 255)
}

/// Per-instance billboard lighting mode (BB.2b), decoded from the sprite
/// `flags` (bits 6/7). Controls the surface normal / direct-light handling at
/// the sprite shade site so a camera-facing billboard needn't suffer the
/// camera-dependent N·L of its (camera-tracking) face normal.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpriteLightMode {
    /// The DDA hit-face normal (default; today's DL.7 look).
    FaceNormal,
    /// A fixed world-up normal (stable directional shading).
    WorldUp,
    /// Ambient only — no sun / point-light direct term (flat cutout).
    AmbientOnly,
    /// Full-bright / emissive — the voxel colour at full intensity, ignoring
    /// lighting (glows: fire, spell auras). Encoded as **both** flag bits set.
    FullBright,
}

impl SpriteLightMode {
    /// Decode the mode from a sprite instance's `flags` word (bits
    /// 6/7 — `SPRITE_FLAG_LIGHT_WORLD_UP` /
    /// `SPRITE_FLAG_LIGHT_AMBIENT_ONLY`). Neither bit ⇒
    /// [`FaceNormal`](Self::FaceNormal) (the default); both ⇒
    /// [`FullBright`](Self::FullBright).
    #[must_use]
    pub fn from_flags(flags: u32) -> Self {
        let world_up = flags & SPRITE_FLAG_LIGHT_WORLD_UP != 0;
        let ambient_only = flags & SPRITE_FLAG_LIGHT_AMBIENT_ONLY != 0;
        match (ambient_only, world_up) {
            (true, true) => Self::FullBright, // both bits set
            (true, false) => Self::AmbientOnly,
            (false, true) => Self::WorldUp,
            (false, false) => Self::FaceNormal,
        }
    }
}

/// Shade a sprite voxel under a [`SpriteLightMode`] (BB.2b): `FaceNormal` is
/// the plain [`shade_dynamic`]; `WorldUp` swaps in a fixed world-up normal;
/// `AmbientOnly` drops the sun + point lights (and stylization) for a flat
/// ambient term. Shared by both sprite shade sites (opaque + translucent).
fn shade_dynamic_mode(
    mode: SpriteLightMode,
    albedo: Vec3,
    n_world: Vec3,
    center: Vec3,
    shadow_offset: f32,
    lights: &CpuLights<'_>,
    tester: Option<&dyn ShadowTester>,
) -> u32 {
    let lit =
        |n, lights, tester| shade_dynamic(albedo, 1.0, n, center, shadow_offset, lights, tester);
    match mode {
        SpriteLightMode::FaceNormal => lit(n_world, lights, tester),
        // voxlap is z-down, so up is `-z`.
        SpriteLightMode::WorldUp => lit(Vec3::NEG_Z, lights, tester),
        SpriteLightMode::AmbientOnly => {
            let amb = CpuLights {
                sun: false,
                points: &[],
                bands: 0, // smooth ambient (no cel ramp toward shadow_tint)
                ..*lights
            };
            lit(n_world, &amb, None)
        }
        // Emissive: the voxel colour at full intensity, ignoring the rig.
        SpriteLightMode::FullBright => f32_to_rgb(albedo),
    }
}

/// Turns the voxels of one sprite draw into final colours.
struct VoxelShader<'a> {
    dense: &'a SpriteDense,
    /// Instance pose: model→world basis and pivot position.
    basis: Mat3,
    /// Inverse of `basis`.
    minv: Mat3,
    pos: Vec3,
    light_mode: SpriteLightMode,
    ctx: Option<&'a SpriteShade<'a>>,
}

impl VoxelShader<'_> {
    /// Material id of voxel `idx`: its own, or the whole sprite's.
    #[inline]
    fn material_id(&self, ctx: &SpriteShade, idx: usize) -> u8 {
        let own = &self.dense.mat;
        if own.is_empty() {
            ctx.material
        } else {
            own[idx]
        }
    }

    /// Colour of voxel `idx`, where `walk` stands. In order: emissive (EV,
    /// ignores all lighting), dynamic lights (DL.7), else the baked `shade`;
    /// then the instance tint.
    #[inline]
    fn color(&self, faces: &mut SpriteFaces, walk: &GridWalk, idx: usize, emissive: u8) -> u32 {
        let color = self.dense.col[idx];
        let lights = self.ctx.map(|c| &c.lights).filter(|l| l.enabled);
        let lit = match (emissive, lights) {
            (1.., _) => emissive_shade(color, emissive),
            (0, Some(lights)) => {
                let n = walk.normal();
                faces.get(walk.cell, n, || {
                    self.light(color, n.into(), walk.cell, lights)
                })
            }
            (0, None) => shade(color, 0),
        };
        tint_packed(lit, self.ctx.map_or(Rgb::WHITE.0, |c| c.tint))
    }

    /// Dynamic light on one voxel face, flat over the face. Shading is in
    /// world space, so the shadow query (XS.2) needs no transform.
    fn light(&self, color: u32, n_local: Vec3, cell: [i32; 3], lights: &CpuLights) -> u32 {
        let center = voxel_center_world(self.basis, self.pos, self.dense.pivot.into(), cell);
        let shadow = self.ctx.and_then(|c| c.shadow).map(|occ| WorldShadow {
            ctx: WorldShadowCtx::identity(occ),
        });
        let tester = shadow.as_ref().map(|t| t as &dyn ShadowTester);
        // The basis may be scaled: normals go through the inverse transpose,
        // and the shadow offset, given in voxels, grows with the voxel.
        let normal = (self.minv.transpose() * n_local).normalize_or_zero();
        let shadow_offset = lights.shadow_bias * (self.basis * n_local).length();
        shade_dynamic_mode(
            self.light_mode,
            rgb_to_f32(color),
            normal,
            center,
            shadow_offset,
            lights,
            tester,
        )
    }
}

/// Only a uniform opaque material can stop unconditionally at the first hit.
/// Its emissive strength is constant for the whole draw.
enum Surface<'a> {
    Opaque(u8),
    Layered(&'a SpriteShade<'a>),
}

impl<'a> Surface<'a> {
    fn new(dense: &SpriteDense, ctx: Option<&'a SpriteShade<'a>>) -> Self {
        let Some(ctx) = ctx else {
            return Self::Opaque(Material::OPAQUE.emissive);
        };
        let material = ctx.materials.get(ctx.material);
        if dense.mat.is_empty() && material.is_opaque() {
            Self::Opaque(material.emissive)
        } else {
            Self::Layered(ctx)
        }
    }
}

/// Shared by all rows. Each worker owns its face cache and output slices.
struct SpriteDraw<'a> {
    cam: &'a CameraState,
    settings: &'a OpticastSettings,
    origin: [f32; 3],
    shader: VoxelShader<'a>,
    surface: Surface<'a>,
    no_z: bool,
}

impl SpriteDraw<'_> {
    fn draw_row(
        &self,
        faces: &mut SpriteFaces,
        packets: Option<&Packets>,
        xs: Range<u32>,
        py: u32,
        fb: &mut [u32],
        zb: &mut [f32],
    ) -> u32 {
        let direction = |px| Vec3::from(pixel_ray(self.cam, self.settings, px, py).1);
        let mut written = 0;
        let mut draw = |px: u32, walk, dir| {
            let x = px as usize;
            written += u32::from(self.draw_hit(faces, walk, dir, &mut fb[x], &mut zb[x]));
        };
        if let Some(packets) = packets {
            let end = xs.end;
            for start in xs.step_by(LANES) {
                let Some(hits) = packets.cast8(start, py) else {
                    continue;
                };
                // The last packet may extend past the clipped rectangle.
                for (lane, px) in (start..end).take(LANES).enumerate() {
                    if let Some(walk) = hits.get(lane) {
                        draw(px, walk, direction(px));
                    }
                }
            }
        } else {
            for px in xs {
                let dir = direction(px);
                let local = self.shader.minv * dir;
                if let Some(walk) = first_solid(self.shader.dense, self.origin, local.to_array()) {
                    draw(px, walk, dir);
                }
            }
        }
        written
    }

    #[inline]
    fn draw_hit(
        &self,
        faces: &mut SpriteFaces,
        walk: GridWalk,
        dir: Vec3,
        pixel: &mut u32,
        z: &mut f32,
    ) -> bool {
        // Rays are unnormalised. Terrain stores perpendicular depth.
        let fwd_dot = dir.dot(self.cam.forward.into());
        match self.surface {
            Surface::Opaque(emissive) => {
                let depth = walk.t * fwd_dot;
                if depth < NEAR_Z {
                    return false;
                }
                self.write_opaque(pixel, z, depth, || {
                    let voxel = self.shader.dense.idx_of(walk.cell);
                    self.shader.color(faces, &walk, voxel, emissive)
                })
            }
            Surface::Layered(ctx) => {
                let limit = if self.no_z { f32::INFINITY } else { *z };
                // Skip the local ray transform and layer setup for a hidden first hit.
                // The walk still clips subsequent voxels against the same limit.
                if fwd_dot <= 1e-6 || walk.t * fwd_dot >= limit {
                    return false;
                }
                let len = (self.shader.minv * dir).length();
                let Some((layers, opaque)) =
                    cast_layers(&self.shader, ctx, faces, walk, len, fwd_dot, limit)
                else {
                    return false;
                };
                // Only an opaque voxel behind the layers replaces terrain depth.
                if let Some((color, depth)) = opaque {
                    self.write_opaque(pixel, z, depth, || layers.over(color))
                } else {
                    *pixel = layers.over(*pixel);
                    true
                }
            }
        }
    }

    /// Defer lighting and shadow queries until the surface passes the depth test.
    #[inline]
    fn write_opaque(
        &self,
        pixel: &mut u32,
        z: &mut f32,
        depth: f32,
        color: impl FnOnce() -> u32,
    ) -> bool {
        if self.no_z || depth < *z {
            *pixel = color();
            *z = depth;
            true
        } else {
            false
        }
    }
}

/// Follow a ray from its first solid voxel, adding up translucent voxels
/// front to back until an opaque voxel, full opacity, or `max_depth` (the
/// terrain depth: everything past it is hidden).
///
/// Returns the layers and, if the ray ended on an opaque voxel, its colour
/// and perpendicular depth. Without one the background is what the framebuffer
/// already holds. `None` if nothing was added.
///
/// `fwd_dot = dir · camera forward` converts the ray parameter to
/// perpendicular depth; `dir_len` converts it to voxel units.
fn cast_layers(
    shader: &VoxelShader,
    ctx: &SpriteShade,
    faces: &mut SpriteFaces,
    mut walk: GridWalk,
    dir_len: f32,
    fwd_dot: f32,
    max_depth: f32,
) -> Option<(Layers, Option<(u32, f32)>)> {
    let dense = shader.dense;
    let alpha_mul = f32::from(ctx.alpha_mul) / 255.0;
    let mut layers = Layers::new();
    for _ in 0..dense.max_steps() {
        let depth = walk.t * fwd_dot;
        if !walk.inside([0; 3], dense.dims) || depth >= max_depth {
            break;
        }
        let idx = dense.idx_of(walk.cell);
        let solid = dense.occ[idx];
        if solid && depth >= NEAR_Z {
            let mat_id = shader.material_id(ctx, idx);
            let m = ctx.materials.get(mat_id);
            if m.is_opaque() {
                let color = shader.color(faces, &walk, idx, m.emissive);
                return Some((layers, Some((color, depth))));
            }
            let alpha = f32::from(m.alpha) / 255.0 * alpha_mul;
            // Only the part of the voxel in front of the terrain counts.
            let t_end = || walk.t_leave().min(max_depth / fwd_dot);
            let path_len = || (t_end() - walk.t).max(0.0) * dir_len;
            if let Some(opacity) = layers.opacity(m, mat_id, alpha, path_len) {
                let lit = shader.color(faces, &walk, idx, m.emissive);
                if layers.add(m, mat_id, opacity, lit) {
                    break;
                }
            }
        }
        layers.in_solid = solid;
        walk.advance();
    }
    layers.touched.then_some((layers, None))
}

/// Draw one KV6 [`Sprite`] into `(fb, zb)` by per-pixel ray casting,
/// depth-compositing against whatever the terrain pass already wrote.
/// Returns the number of pixels written.
///
/// `cam` / `settings` are the **same** per-frame projection the DDA
/// terrain pass used (build via [`crate::camera_math::derive`]), so
/// sprite and terrain share one pinhole and z convention. `pitch_pixels`
/// is the framebuffer row stride. Honours `SPRITE_FLAG_INVISIBLE`
/// (skip) and `SPRITE_FLAG_NO_Z` (write without the depth test).
#[must_use]
pub fn draw_sprite_dda(
    fb: &mut [u32],
    zb: &mut [f32],
    pitch_pixels: usize,
    width: u32,
    height: u32,
    cam: &CameraState,
    settings: &OpticastSettings,
    sprite: &Sprite,
) -> u32 {
    draw_sprite_dda_shaded(
        fb,
        zb,
        pitch_pixels,
        width,
        height,
        cam,
        settings,
        sprite,
        None,
    )
}

/// Draw one KV6 [`Sprite`], optionally with a translucent material (TV
/// stage) — the [`draw_sprite_dense_shaded`] counterpart of
/// [`draw_sprite_dda`]. `shade_ctx == None` (or an opaque effective
/// material) renders the sprite opaque, byte-for-byte unchanged.
#[must_use]
pub fn draw_sprite_dda_shaded(
    fb: &mut [u32],
    zb: &mut [f32],
    pitch_pixels: usize,
    width: u32,
    height: u32,
    cam: &CameraState,
    settings: &OpticastSettings,
    sprite: &Sprite,
    shade_ctx: Option<SpriteShade>,
) -> u32 {
    if sprite.flags & SPRITE_FLAG_INVISIBLE != 0 {
        return 0;
    }
    // Decodes the KV6 to a dense grid each call (the per-frame cost an
    // animated clip avoids via [`ClipFlipbook`]'s cached grids). A non-empty
    // `material_map` classifies voxels into per-voxel materials (TV.3 mixed
    // models); an empty one is the plain uniform-material decode.
    let dense = if sprite.material_map.is_empty() {
        SpriteDense::from_kv6(&sprite.kv6)
    } else {
        SpriteDense::from_kv6_with_materials(&sprite.kv6, &sprite.material_map)
    };
    draw_sprite_dense_shaded(
        fb,
        zb,
        pitch_pixels,
        width,
        height,
        cam,
        settings,
        &dense,
        sprite.p,
        sprite.s,
        sprite.h,
        sprite.f,
        sprite.flags,
        shade_ctx,
    )
}

/// Draw a pre-decoded [`SpriteDense`] at a world pose — the generalised
/// core of [`draw_sprite_dda`], shared by the KV6 path and animated
/// [`ClipFlipbook`] frames. `pos` is the world pivot; `s`/`h`/`f` are the
/// model→world basis columns (local +x/+y/+z); `flags` honours
/// [`SPRITE_FLAG_INVISIBLE`] / [`SPRITE_FLAG_NO_Z`]. Returns pixels written.
///
/// Fully opaque (the existing first-hit path). For translucent sprites use
/// [`draw_sprite_dense_shaded`].
#[must_use]
pub fn draw_sprite_dense(
    fb: &mut [u32],
    zb: &mut [f32],
    pitch_pixels: usize,
    width: u32,
    height: u32,
    cam: &CameraState,
    settings: &OpticastSettings,
    dense: &SpriteDense,
    pos: [f32; 3],
    s: [f32; 3],
    h: [f32; 3],
    f: [f32; 3],
    flags: u32,
) -> u32 {
    draw_sprite_dense_shaded(
        fb,
        zb,
        pitch_pixels,
        width,
        height,
        cam,
        settings,
        dense,
        pos,
        s,
        h,
        f,
        flags,
        None,
    )
}

/// Draw a pre-decoded [`SpriteDense`] at a world pose, optionally with a
/// translucent material (TV stage). `shade_ctx`:
/// - `None`, or a `Some` whose effective material is opaque ⇒ the existing
///   first-hit, depth-tested opaque path, **byte-for-byte unchanged**.
/// - `Some` with a translucent uniform material (or a non-empty per-voxel
///   `mat` array) ⇒ front-to-back accumulate-and-continue: each ray marches
///   through the sprite compositing `AlphaBlend`/`Additive` layers over what
///   lies behind (terrain/sky already in the framebuffer, or an opaque voxel
///   of the model). Opaque voxels write the model surface depth; purely
///   translucent pixels composite over the framebuffer without touching the
///   z-buffer (they do not occlude). See `PORTING-TRANSPARENCY.md`.
#[must_use]
pub fn draw_sprite_dense_shaded(
    fb: &mut [u32],
    zb: &mut [f32],
    pitch_pixels: usize,
    width: u32,
    height: u32,
    cam: &CameraState,
    settings: &OpticastSettings,
    dense: &SpriteDense,
    pos: [f32; 3],
    s: [f32; 3],
    h: [f32; 3],
    f: [f32; 3],
    flags: u32,
    shade_ctx: Option<SpriteShade>,
) -> u32 {
    if flags & SPRITE_FLAG_INVISIBLE != 0 || dense.occ.is_empty() {
        return 0;
    }
    // Clip render scale: `basis · ((v − pivot) · vws)` ≡
    // `(basis · vws) · (v − pivot)`, so scaling the basis once here
    // reproduces the GPU shader's per-voxel `* voxel_world_size`
    // without touching any transform below. Exact no-op at 1.0.
    let sc = dense.voxel_world_size;
    let basis = Mat3::from_cols_array_2d(&[s, h, f]) * sc;
    let Some(minv) = invert_basis(basis) else {
        return 0;
    };
    let pos = Vec3::from(pos);

    // Screen bounding box from the 8 corners of the local voxel box.
    let Some((xs, ys)) = project_screen_rect(dense, pos, basis, cam, settings, width, height)
    else {
        return 0;
    };

    let origin = minv * (Vec3::from(cam.pos) - pos) + Vec3::from(dense.pivot);
    let packets = Packets::new(dense, cam, settings, minv, origin);
    let draw = SpriteDraw {
        cam,
        settings,
        origin: origin.to_array(),
        shader: VoxelShader {
            dense,
            basis,
            minv,
            pos,
            light_mode: SpriteLightMode::from_flags(flags),
            ctx: shade_ctx.as_ref(),
        },
        surface: Surface::new(dense, shade_ctx.as_ref()),
        no_z: flags & SPRITE_FLAG_NO_Z != 0,
    };
    debug_assert_eq!(fb.len(), zb.len());
    let draw_row = |faces: &mut SpriteFaces, (py, (fb, zb)): (usize, (&mut [u32], &mut [f32]))| {
        draw.draw_row(faces, packets.as_ref(), xs.clone(), py as u32, fb, zb)
    };
    let rows = ys.len();
    let cols = xs.len();
    // Lit colours only repeat when a voxel covers a few pixels: compare the
    // screen rect with the sprite's largest side.
    let [dx, dy, dz] = dense.dims.map(|d| d as usize);
    let largest_side = (dx * dy).max(dy * dz).max(dx * dz);
    let lit = shade_ctx.is_some_and(|s| s.lights.enabled);
    let new_cache = || SpriteFaces::new(lit && rows * cols >= 4 * largest_side);

    // PF.8 — the sprite pass was entirely single-threaded after the
    // rayon-parallel terrain; large footprints (a close-up character,
    // a big translucent volume) now use the same worker pool. Small
    // rects stay serial — per-sprite rayon overhead would dominate.
    const SPRITE_PAR_MIN_PIXELS: usize = 32 * 32;
    if rows >= 2 && rows * cols >= SPRITE_PAR_MIN_PIXELS {
        fb.par_chunks_mut(pitch_pixels)
            .zip(zb.par_chunks_mut(pitch_pixels))
            .enumerate()
            .skip(ys.start as usize)
            .take(rows)
            .map_init(new_cache, draw_row)
            .sum()
    } else {
        let mut faces = new_cache();
        fb.chunks_mut(pitch_pixels)
            .zip(zb.chunks_mut(pitch_pixels))
            .enumerate()
            .skip(ys.start as usize)
            .take(rows)
            .map(|row| draw_row(&mut faces, row))
            .sum()
    }
}

/// Project the sprite's local voxel AABB to clipped column and row ranges.
/// Returns `None` if it can't appear and the full viewport if it straddles
/// the near plane.
fn project_screen_rect(
    dense: &SpriteDense,
    pos: Vec3,
    basis: Mat3,
    cam: &CameraState,
    settings: &OpticastSettings,
    width: u32,
    height: u32,
) -> Option<(Range<u32>, Range<u32>)> {
    if dense.occupied.max == [0; 3] {
        return None;
    }
    let [x_min, y_min, z_min] = dense.occupied.min.map(|v| v as f32);
    let [x_max, y_max, z_max] = dense.occupied.max.map(|v| v as f32);
    let pivot = Vec3::from(dense.pivot);
    let (s, h, f) = (basis.x_axis, basis.y_axis, basis.z_axis);
    let cam_pos = Vec3::from(cam.pos);
    let [right, down, forward] = [cam.right, cam.down, cam.forward].map(Vec3::from);
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    let mut all_front = true;
    for cx in [x_min, x_max] {
        for cy in [y_min, y_max] {
            for cz in [z_min, z_max] {
                // Local → world via the sprite basis about the pivot.
                let l = Vec3::new(cx, cy, cz) - pivot;
                let world = pos + l.x * s + l.y * h + l.z * f;
                let rel = world - cam_pos;
                let cz_cam = rel.dot(forward);
                if cz_cam < NEAR_Z {
                    all_front = false;
                    continue;
                }
                let cx_cam = rel.dot(right);
                let cy_cam = rel.dot(down);
                let sx = settings.hx + cx_cam / cz_cam * settings.hz;
                let sy = settings.hy + cy_cam / cz_cam * settings.hz;
                x0 = x0.min(sx);
                y0 = y0.min(sy);
                x1 = x1.max(sx);
                y1 = y1.max(sy);
            }
        }
    }
    let (w, h) = (width as f32, height as f32);
    let (rx0, ry0, rx1, ry1) = if all_front {
        (
            (x0 - 1.0).max(0.0),
            (y0 - 1.0).max(0.0),
            (x1 + 1.0).min(w),
            (y1 + 1.0).min(h),
        )
    } else {
        // Straddles the near plane → scan the whole viewport.
        (0.0, 0.0, w, h)
    };
    if rx0 >= rx1 || ry0 >= ry1 {
        return None;
    }
    Some((rx0 as u32..rx1.ceil() as u32, ry0 as u32..ry1.ceil() as u32))
}

/// CPU-side decoded animated voxel clip: every frame's [`SpriteDense`]
/// is cached at construction, so per-frame playback is a grid **select**
/// — not the per-frame voxel-volume decode [`draw_sprite_dda`] pays each
/// call. The CPU counterpart to the GPU flipbook (VCL.2). Build once from
/// a [`DecodedClip`], then [`draw_frame`](ClipFlipbook::draw_frame) the
/// active frame each render.
pub struct ClipFlipbook {
    /// PF.8 — `Arc` per frame so the shadow occluder shares the cached
    /// decode instead of deep-cloning the current frame per rebuild.
    frames: Box<[Arc<SpriteDense>]>,
}

impl ClipFlipbook {
    /// An empty flipbook (no frames) — a tombstone for a removed clip;
    /// [`draw_frame`](Self::draw_frame) always draws nothing.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            frames: Box::default(),
        }
    }

    /// Decode + cache every frame of `clip` (one [`SpriteDense`] each).
    #[must_use]
    pub fn from_decoded(clip: &DecodedClip) -> Self {
        Self::from_decoded_with_materials(clip, &[])
    }

    /// Like [`from_decoded`](Self::from_decoded) but classifies every frame's
    /// voxels into per-voxel material ids by colour (TV.3 mixed models) via
    /// `material_map` — the clip analogue of
    /// [`SpriteDense::from_kv6_with_materials`]. An empty map yields the same
    /// all-opaque result as `from_decoded`.
    #[must_use]
    pub fn from_decoded_with_materials(clip: &DecodedClip, material_map: &[(Rgb, u8)]) -> Self {
        let frames = clip
            .frames
            .iter()
            .map(|frame| {
                Arc::new(
                    SpriteDense::from_voxel_frame_with_materials(
                        frame,
                        clip.dims,
                        clip.pivot,
                        material_map,
                    )
                    .with_voxel_world_size(clip.voxel_world_size),
                )
            })
            .collect();
        Self { frames }
    }

    /// Number of cached frames. `0` for a tombstone from
    /// [`empty`](Self::empty).
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Borrow frame `frame`'s cached dense grid, if in range.
    #[must_use]
    pub fn frame(&self, frame: usize) -> Option<&SpriteDense> {
        self.frames.get(frame).map(Arc::as_ref)
    }

    /// Share frame `frame`'s cached dense grid (PF.8) — a cheap refcount
    /// clone for the shadow occluder (was a deep clone per rebuild).
    #[must_use]
    pub fn frame_arc(&self, frame: usize) -> Option<Arc<SpriteDense>> {
        self.frames.get(frame).cloned()
    }

    /// Replace one frame's cached dense grid in place — the CPU side of an
    /// editor's single-frame edit (no re-decode of the other frames).
    /// Returns `false` if `frame` is out of range.
    pub fn set_frame(&mut self, frame: usize, dense: SpriteDense) -> bool {
        let Some(slot) = self.frames.get_mut(frame) else {
            return false;
        };
        *slot = Arc::new(dense);
        true
    }

    /// Draw frame `frame` at a world pose via [`draw_sprite_dense`] —
    /// `pos` is the world pivot, `s`/`h`/`f` the model→world basis columns.
    /// Returns pixels written (0 if `frame` is out of range).
    #[must_use]
    pub fn draw_frame(
        &self,
        fb: &mut [u32],
        zb: &mut [f32],
        pitch_pixels: usize,
        width: u32,
        height: u32,
        cam: &CameraState,
        settings: &OpticastSettings,
        frame: usize,
        pos: [f32; 3],
        s: [f32; 3],
        h: [f32; 3],
        f: [f32; 3],
        flags: u32,
    ) -> u32 {
        self.draw_frame_shaded(
            fb,
            zb,
            pitch_pixels,
            width,
            height,
            cam,
            settings,
            frame,
            pos,
            s,
            h,
            f,
            flags,
            None,
        )
    }

    /// Draw frame `frame`, optionally with a translucent material (TV stage)
    /// — the [`draw_sprite_dense_shaded`] counterpart of
    /// [`draw_frame`](Self::draw_frame). `shade_ctx == None` (or an opaque
    /// effective material) renders the frame opaque, unchanged.
    #[must_use]
    pub fn draw_frame_shaded(
        &self,
        fb: &mut [u32],
        zb: &mut [f32],
        pitch_pixels: usize,
        width: u32,
        height: u32,
        cam: &CameraState,
        settings: &OpticastSettings,
        frame: usize,
        pos: [f32; 3],
        s: [f32; 3],
        h: [f32; 3],
        f: [f32; 3],
        flags: u32,
        shade_ctx: Option<SpriteShade>,
    ) -> u32 {
        let Some(dense) = self.frames.get(frame) else {
            return 0;
        };
        draw_sprite_dense_shaded(
            fb,
            zb,
            pitch_pixels,
            width,
            height,
            cam,
            settings,
            dense,
            pos,
            s,
            h,
            f,
            flags,
            shade_ctx,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Camera;
    use crate::camera_math;
    use crate::dda::CpuPointLight;
    use roxlap_formats::VoxColor;
    use roxlap_formats::kv6::Kv6;
    use roxlap_formats::sprite::Sprite;
    use roxlap_formats::voxel_clip::{LoopMode, VoxelClip, VoxelFrame};

    const SIZE: u32 = 64;
    const CENTRE: usize = (SIZE / 2 * SIZE + SIZE / 2) as usize;
    const IDENTITY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    const COPPER: VoxColor = VoxColor(0x80_C0_40_20);
    const GREY: u32 = 0x80_20_20_20;

    fn settings() -> OpticastSettings {
        OpticastSettings::for_oracle_framebuffer(SIZE, SIZE)
    }

    /// Camera at the origin looking down +y, 90° field of view.
    fn cam_looking_y() -> CameraState {
        let camera = Camera {
            pos: [0.0; 3],
            right: [1.0, 0.0, 0.0],
            down: [0.0, 0.0, 1.0],
            forward: [0.0, 1.0, 0.0],
        };
        camera_math::derive(&camera, SIZE, SIZE, 32.0, 32.0, 32.0)
    }

    /// The image test sprites are drawn into.
    #[derive(Clone, Debug, PartialEq)]
    struct Frame {
        fb: Vec<u32>,
        zb: Vec<f32>,
    }

    impl Frame {
        fn new(background: u32, depth: f32) -> Self {
            let n = (SIZE * SIZE) as usize;
            Self {
                fb: vec![background; n],
                zb: vec![depth; n],
            }
        }

        fn draw_sprite(&mut self, sprite: &Sprite) -> u32 {
            draw_sprite_dda(
                &mut self.fb,
                &mut self.zb,
                SIZE as usize,
                SIZE,
                SIZE,
                &cam_looking_y(),
                &settings(),
                sprite,
            )
        }

        /// Draw `dense` with its pivot `y` straight ahead of the camera.
        fn draw(&mut self, dense: &SpriteDense, y: f32, shade: SpriteShade) -> u32 {
            self.draw_posed(dense, y, IDENTITY, 0, Some(shade))
        }

        fn draw_posed(
            &mut self,
            dense: &SpriteDense,
            y: f32,
            [s, h, f]: [[f32; 3]; 3],
            flags: u32,
            shade: Option<SpriteShade>,
        ) -> u32 {
            draw_sprite_dense_shaded(
                &mut self.fb,
                &mut self.zb,
                SIZE as usize,
                SIZE,
                SIZE,
                &cam_looking_y(),
                &settings(),
                dense,
                [0.0, y, 0.0],
                s,
                h,
                f,
                flags,
                shade,
            )
        }
    }

    /// Material table with `material` as id 1.
    fn palette(material: Material) -> MaterialTable {
        let mut table = MaterialTable::new();
        table.set(1, material);
        table
    }

    /// Draw with uniform material `material` from `materials`, no lights.
    fn shade_with(materials: &MaterialTable, material: u8) -> SpriteShade<'_> {
        SpriteShade {
            materials,
            material,
            alpha_mul: 255,
            tint: 0x00FF_FFFF,
            lights: CpuLights::default(),
            shadow: None,
        }
    }

    /// One voxel thick. A cube is hollow, so a ray would cross two layers.
    fn pane(color: VoxColor) -> SpriteDense {
        SpriteDense::from_kv6(&Kv6::solid_box(12, 1, 12, color))
    }

    fn cube(side: u32, color: VoxColor) -> SpriteDense {
        SpriteDense::from_kv6(&Kv6::solid_cube(side, color))
    }

    /// A white sun towards `sun_dir`, casting full shadows, and no ambient.
    fn sun(sun_dir: [f32; 3]) -> CpuLights<'static> {
        CpuLights {
            enabled: true,
            sun: true,
            sun_dir,
            sun_color: [1.0; 3],
            sun_intensity: 1.0,
            sun_casts_shadow: true,
            shadow_strength: 1.0,
            shadow_bias: 1.5,
            shadow_max_dist: 100.0,
            ..CpuLights::default()
        }
    }

    /// `back` seen through a layer of `front` with the given opacity.
    fn mix(back: u32, front: u32, opacity: f32) -> Vec3 {
        rgb_to_f32(back).lerp(rgb_to_f32(front), opacity)
    }

    /// Compare a pixel with a `0..1` colour, allowing for rounding.
    #[track_caller]
    fn assert_color(got: u32, want: Vec3, what: &str) {
        let error = (rgb_to_f32(got) - want).abs().max_element() * 255.0;
        assert!(error <= 2.0, "{what}: got {got:08x}, want {want}");
    }

    // ---------- finding the voxel ----------

    #[test]
    fn first_solid_finds_the_voxel_and_its_face() {
        // Air in front of the solid part, so the ray has to step to it.
        let half =
            SpriteDense::from_kv6(&Kv6::from_fn(8, 8, 8, |_, _, z| (z >= 4).then_some(COPPER)));
        let walk = first_solid(&half, [4.0, 4.0, -5.0], [0.0, 0.0, 1.0]).unwrap();
        assert_eq!((walk.cell, walk.normal()), ([4, 4, 4], [0.0, 0.0, -1.0]));

        // Directions get longer with resolution and smaller voxels; the
        // outer voxel layer must be hit all the same.
        let full = cube(8, COPPER);
        for length in [1.0, 1e3, 1e4, 1e5] {
            let walk = first_solid(&full, [4.3, -50.0, 4.2], [0.0, length, 0.0]).unwrap();
            assert_eq!(walk.cell, [4, 0, 4], "direction length {length}");
            assert_eq!(walk.normal(), [0.0, -1.0, 0.0]);
        }
    }

    /// The high byte of a sprite colour is voxlap's `dir` slot, not a
    /// brightness, so 0 must not turn the sprite black.
    #[test]
    fn cube_renders_with_its_colour_and_depth() {
        for high_byte in [0x80_00_00_00, 0] {
            let color = VoxColor(high_byte | (COPPER.0 & 0x00FF_FFFF));
            let mut frame = Frame::new(0, f32::INFINITY);
            let sprite = Sprite::axis_aligned(Kv6::solid_cube(8, color), [0.0, 40.0, 0.0]);
            let wrote = frame.draw_sprite(&sprite);
            let drawn = frame.fb.iter().filter(|&&p| p != 0).count();
            assert!(wrote > 20 && wrote as usize == drawn, "{wrote} vs {drawn}");
            assert_eq!(frame.fb[CENTRE], COPPER.0, "high byte {high_byte:08x}");
            // The cube spans y = 36..44.
            assert!((frame.zb[CENTRE] - 36.0).abs() < 1e-3);
        }
    }

    #[test]
    fn nothing_is_drawn_for_hidden_or_flattened_sprites() {
        let sprite = Sprite::axis_aligned(Kv6::solid_cube(8, COPPER), [0.0, 40.0, 0.0]);
        let mut hidden = sprite.clone();
        hidden.flags |= SPRITE_FLAG_INVISIBLE;
        let mut flattened = sprite;
        flattened.f = flattened.s; // no inverse
        for sprite in [&hidden, &flattened] {
            let mut frame = Frame::new(GREY, f32::INFINITY);
            assert_eq!(frame.draw_sprite(sprite), 0);
            assert_eq!(frame, Frame::new(GREY, f32::INFINITY));
        }

        let [s, h, f] = IDENTITY;
        let dense = cube(8, COPPER);
        let mut frame = Frame::new(GREY, f32::INFINITY);
        for (x, flags) in [(0.0, SPRITE_FLAG_INVISIBLE), (100.0, 0)] {
            let written = draw_sprite_dense(
                &mut frame.fb,
                &mut frame.zb,
                SIZE as usize,
                SIZE,
                SIZE,
                &cam_looking_y(),
                &settings(),
                &dense,
                [x, 40.0, 0.0],
                s,
                h,
                f,
                flags,
            );
            assert_eq!(written, 0);
        }
        assert_eq!(frame, Frame::new(GREY, f32::INFINITY));
    }

    #[test]
    fn padded_sprite_uses_the_same_screen_rectangle_as_its_solid_part() {
        let small = cube(2, COPPER);
        let inside = |x: u32, y: u32, z: u32| {
            (4..6).contains(&x) && (20..22).contains(&y) && (18..20).contains(&z)
        };
        let padded = SpriteDense::from_kv6(&Kv6::from_fn(32, 32, 32, |x, y, z| {
            inside(x, y, z).then_some(COPPER)
        }));
        let clip = SpriteDense::from_voxel_frame(
            &clip_frame([32; 3], |x, y, z| inside(x, y, z).then_some(COPPER.0)),
            [32; 3],
            [16.; 3],
        );
        let rect = |dense: &SpriteDense, pos: [f32; 3]| {
            let cam = cam_looking_y();
            project_screen_rect(
                dense,
                pos.into(),
                Mat3::IDENTITY,
                &cam,
                &settings(),
                SIZE,
                SIZE,
            )
        };
        let precise = rect(&small, [0., 40., 0.]);
        assert_eq!(precise, Some((30..34, 30..34)));
        // A single voxel at the model origin must still cover its far edges.
        assert_eq!(rect(&cube(1, COPPER), [0., 40., 0.]), precise);
        for dense in [&padded, &clip] {
            assert_eq!(rect(dense, [11., 35., -3.]), precise);
        }
        let empty = SpriteDense::from_kv6(&Kv6::from_fn(4, 4, 4, |_, _, _| None));
        assert_eq!(rect(&empty, [0., 40., 0.]), None);
    }

    // ---------- pose ----------

    /// The length of the `s/h/f` columns is the sprite's scale. The bounds are
    /// loose: the front face of a scaled cube also moves nearer or farther.
    #[test]
    fn scaled_basis_scales_drawn_extent() {
        let pixels = |k: f32| {
            let mut sprite = Sprite::axis_aligned(Kv6::solid_cube(8, COPPER), [0.0, 40.0, 0.0]);
            for column in [&mut sprite.s, &mut sprite.h, &mut sprite.f] {
                *column = column.map(|v| v * k);
            }
            f64::from(Frame::new(0, f32::INFINITY).draw_sprite(&sprite))
        };
        let unit = pixels(1.0);
        assert!(unit > 0.0);
        let (double, half) = (pixels(2.0) / unit, pixels(0.5) / unit);
        assert!((3.0..8.0).contains(&double), "twice the size: x{double:.2}");
        assert!((0.08..0.5).contains(&half), "half the size: x{half:.2}");
    }

    /// Swapping two axes of a wide box's pose makes it tall on screen.
    #[test]
    fn posed_basis_reorients_silhouette() {
        // Width minus height of what was drawn, in pixels.
        let wider_by = |sprite: &Sprite| {
            let mut frame = Frame::new(0, f32::INFINITY);
            frame.draw_sprite(sprite);
            let drawn = |i: &usize| frame.fb[*i] != 0;
            let row = SIZE as usize;
            let columns = (0..row).filter(|x| (0..row).any(|y| drawn(&(y * row + x))));
            let rows = (0..row).filter(|y| (0..row).any(|x| drawn(&(y * row + x))));
            columns.count() as i32 - rows.count() as i32
        };
        let wide = Sprite::axis_aligned(Kv6::solid_box(16, 4, 4, COPPER), [0.0, 40.0, 0.0]);
        let mut tall = wide.clone();
        (tall.s, tall.f) = (wide.f, wide.s);
        let (wide, tall) = (wider_by(&wide), wider_by(&tall));
        assert!(wide > 4 && tall < -4, "wide {wide}, tall {tall}");
    }

    /// `voxel_world_size = k` is the same as a basis scaled by `k`, for the
    /// pixels and for the shadow a sprite casts.
    #[test]
    fn voxel_world_size_matches_scaled_basis() {
        let unit = cube(8, COPPER);
        let scaled = unit.clone().with_voxel_world_size(2.0);
        let basis = |k: f32| IDENTITY.map(|column| column.map(|v| v * k));
        let draw = |dense: &SpriteDense, k: f32| {
            let mut frame = Frame::new(GREY, f32::INFINITY);
            assert!(frame.draw_posed(dense, 40.0, basis(k), 0, None) > 0);
            frame
        };
        assert_eq!(draw(&scaled, 1.0), draw(&unit, 2.0));

        let occludes = |dense: &SpriteDense, k: f32| {
            let mut occ = SpriteOccluder::new();
            let [s, h, f] = basis(k);
            occ.push(Arc::new(dense.clone()), [0.0, 40.0, 0.0], s, h, f);
            // 6 units to the side: outside the unit cube (half size 4) but
            // inside the doubled one.
            occ.occluded_world(DVec3::X * 6.0, Vec3::Y, 100.0)
        };
        assert!(occludes(&scaled, 1.0) && occludes(&unit, 2.0));
        assert!(!occludes(&unit, 1.0));
    }

    // ---------- depth ----------

    #[test]
    fn terrain_rejects_opaque_hits_before_shadow_queries() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct Queries(AtomicUsize);
        impl WorldOccluder for Queries {
            fn occluded_world(&self, _: DVec3, _: Vec3, _: f32) -> bool {
                self.0.fetch_add(1, Ordering::Relaxed);
                false
            }
        }

        let queries = Queries(AtomicUsize::new(0));
        let table = MaterialTable::new();
        let shade = SpriteShade {
            lights: sun([0.0, -1.0, 0.0]),
            shadow: Some(&queries),
            ..shade_with(&table, 0)
        };
        let dense = cube(8, COPPER);
        let mut frame = Frame::new(GREY, 10.0);
        assert_eq!(frame.draw(&dense, 40.0, shade), 0);
        assert_eq!(queries.0.load(Ordering::Relaxed), 0);

        let written = frame.draw_posed(&dense, 40.0, IDENTITY, SPRITE_FLAG_NO_Z, Some(shade));
        assert!(written > 0);
        assert!(queries.0.load(Ordering::Relaxed) > 0);
        assert_eq!(frame.zb[CENTRE], 36.0);
    }

    #[test]
    fn a_surface_at_the_near_plane_draws_once_and_loses_depth_ties() {
        // A single voxel also exercises the scalar path on AVX2 hosts.
        let dense = cube(1, COPPER);
        let mut frame = Frame::new(GREY, f32::INFINITY);
        assert_eq!(frame.draw_posed(&dense, 1.25, IDENTITY, 0, None), 0);
        // The ray enters the glass before the near plane and exits without
        // reaching a visible layer. It must not count as a written pixel.
        let glass = palette(Material::alpha_blend(128));
        assert_eq!(frame.draw(&dense, 1.25, shade_with(&glass, 1)), 0);
        assert_eq!(frame, Frame::new(GREY, f32::INFINITY));
        let written = frame.draw_posed(&dense, 1.5, IDENTITY, 0, None);
        assert_eq!(frame.zb[CENTRE], 1.0);
        assert_eq!(
            written as usize,
            frame.zb.iter().filter(|z| z.is_finite()).count()
        );
        assert_eq!(frame.draw_posed(&dense, 1.5, IDENTITY, 0, None), 0);
    }

    #[test]
    fn glass_needs_a_forward_ray_to_measure_visible_depth() {
        let glass = palette(Material::volumetric(128));
        let dense = cube(1, COPPER);
        let [s, h, f] = IDENTITY;
        let mut frame = Frame::new(GREY, 50.0);
        // Only the centre ray intersects at these focal lengths.
        for (hz, expected) in [(1e-6, 0), (2e-6, 1)] {
            let projection = OpticastSettings { hz, ..settings() };
            let written = draw_sprite_dense_shaded(
                &mut frame.fb,
                &mut frame.zb,
                SIZE as usize,
                SIZE,
                SIZE,
                &cam_looking_y(),
                &projection,
                &dense,
                [0.0, 4.0, 0.0],
                s,
                h,
                f,
                0,
                Some(shade_with(&glass, 1)),
            );
            assert_eq!(written, expected);
        }
    }

    #[test]
    fn clipped_glass_counts_only_visible_pixels_and_preserves_row_padding() {
        let (width, height, pitch) = (29, 17, 35usize);
        let projection = OpticastSettings::for_oracle_framebuffer(width, height);
        let glass = palette(Material::alpha_blend(128));
        let [s, h, f] = IDENTITY;
        let mut fb = vec![GREY; pitch * height as usize];
        let mut zb = vec![50.0; fb.len()];
        let written = draw_sprite_dense_shaded(
            &mut fb,
            &mut zb,
            pitch,
            width,
            height,
            &cam_looking_y(),
            &projection,
            &pane(COPPER),
            [0.0, 5.0, 0.0],
            s,
            h,
            f,
            0,
            Some(shade_with(&glass, 1)),
        );
        assert_eq!(written, width * height);
        for row in fb.chunks_exact(pitch) {
            let (image, padding) = row.split_at(width as usize);
            assert!(image.iter().all(|&p| p != GREY));
            assert!(padding.iter().all(|&p| p == GREY));
        }
        assert!(zb.iter().all(|&z| z == 50.0));
    }

    #[test]
    fn sprite_respects_the_zbuffer_unless_told_not_to() {
        let dense = cube(8, COPPER);
        let glass = palette(Material::alpha_blend(128));
        let near = Frame::new(GREY, 10.0);
        // The sprite starts at depth 36.
        for shade in [None, Some(shade_with(&glass, 1))] {
            let mut frame = near.clone();
            assert_eq!(frame.draw_posed(&dense, 40.0, IDENTITY, 0, shade), 0);
            assert_eq!(frame, near, "hidden behind nearer terrain");

            let mut frame = Frame::new(GREY, 100.0);
            frame.draw_posed(&dense, 40.0, IDENTITY, 0, shade);
            assert_ne!(frame.fb[CENTRE], GREY, "in front of farther terrain");

            let mut frame = near.clone();
            frame.draw_posed(&dense, 40.0, IDENTITY, SPRITE_FLAG_NO_Z, shade);
            assert_ne!(frame.fb[CENTRE], GREY, "NO_Z ignores the terrain");
        }
    }

    /// Rows of a big sprite are drawn in parallel; how they are split must
    /// not show, neither in the colours nor through the face cache.
    #[test]
    fn thread_count_does_not_change_the_image() {
        let speckled = SpriteDense::from_kv6(&Kv6::from_fn(16, 16, 16, |x, y, z| {
            ((x * 7 + y * 13 + z * 29) % 5 < 3).then_some(VoxColor(x << 20 | y << 12 | z << 4 | 15))
        }));
        let light = CpuPointLight {
            pos: [3.0, 2.0, -4.0],
            color: [1.0; 3],
            intensity: 2.0,
            radius: 40.0,
            casts_shadow: false,
            spot_dir: [0.0; 3],
            cos_inner: -1.0,
            cos_outer: -1.0,
        };
        let glass = palette(Material::alpha_blend(128));
        for material in [0, 1] {
            let draw = |threads| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
                pool.build().unwrap().install(|| {
                    let mut shade = shade_with(&glass, material);
                    shade.lights = CpuLights {
                        enabled: true,
                        points: std::slice::from_ref(&light),
                        ambient: [0.2; 3],
                        ..CpuLights::default()
                    };
                    let mut frame = Frame::new(GREY, f32::INFINITY);
                    // Close enough to fill the screen.
                    frame.draw(&speckled, 14.0, shade);
                    frame
                })
            };
            assert!(draw(1) == draw(4), "material {material}");
        }
    }

    // ---------- materials ----------

    #[test]
    fn translucent_sprites_blend_with_what_is_behind() {
        let dense = pane(COPPER);
        let centre = |material, alpha_mul| {
            let table = palette(material);
            let shade = SpriteShade {
                alpha_mul,
                ..shade_with(&table, 1)
            };
            let mut frame = Frame::new(GREY, f32::INFINITY);
            frame.draw(&dense, 40.0, shade);
            assert_eq!(frame.zb[CENTRE], f32::INFINITY, "glass writes no depth");
            frame.fb[CENTRE]
        };
        let glow = rgb_to_f32(GREY) + rgb_to_f32(COPPER.0);
        assert_color(centre(Material::additive(255), 255), glow, "additive");
        let half = mix(GREY, COPPER.0, 128.0 / 255.0);
        assert_color(centre(Material::alpha_blend(128), 255), half, "alpha");
        let faded = mix(GREY, COPPER.0, 64.0 / 255.0);
        assert_color(centre(Material::alpha_blend(255), 64), faded, "alpha_mul");
        // An emissive layer glows, but lets as much through.
        let bright = mix(GREY, emissive_shade(COPPER.0, 255), 128.0 / 255.0);
        let material = Material::alpha_blend(128).with_emissive(255);
        assert_color(centre(material, 255), bright, "emissive glass");
    }

    /// Glass over something opaque gives the same colour whether that is
    /// another sprite or the back half of the same model, and only the opaque
    /// part writes depth.
    #[test]
    fn glass_tints_the_opaque_voxels_behind_it() {
        let (red, cyan) = (VoxColor(0x80_FF_00_00), VoxColor(0x80_00_FF_FF));
        let glass = palette(Material::alpha_blend(128));
        let want = mix(red.0, cyan.0, 128.0 / 255.0);

        let mut two = Frame::new(GREY, f32::INFINITY);
        two.draw(&cube(12, red), 80.0, shade_with(&glass, 0));
        two.draw(&pane(cyan), 40.0, shade_with(&glass, 1));
        assert_color(two.fb[CENTRE], want, "two sprites");
        assert!((two.zb[CENTRE] - 74.0).abs() < 1e-3, "front of the red one");

        let halves = Kv6::from_fn(8, 8, 8, |_, y, _| Some(if y < 4 { cyan } else { red }));
        let model = SpriteDense::from_kv6_with_materials(&halves, &[(cyan.rgb_part(), 1)]);
        let mut one = Frame::new(GREY, f32::INFINITY);
        one.draw_posed(&model, 40.0, IDENTITY, 0, Some(shade_with(&glass, 0)));
        let edge = (0..one.fb.len())
            .find(|&i| one.zb[i].is_finite())
            .expect("some rays pass the glass and reach the red half");
        assert_color(one.fb[edge], want, "one model");
        assert!(one.zb[edge] >= 40.0 - 1e-3, "depth of the red half");
    }

    /// Alpha blending counts a run of touching voxels as one layer, so a wall
    /// looks the same however thick it is.
    #[test]
    fn alpha_blend_ignores_thickness() {
        let glass = palette(Material::alpha_blend(128));
        let centre = |thickness| {
            let slab = SpriteDense::from_kv6(&Kv6::solid_box(8, thickness, 8, COPPER));
            let mut frame = Frame::new(GREY, f32::INFINITY);
            frame.draw(&slab, 40.0, shade_with(&glass, 1));
            frame.fb[CENTRE]
        };
        assert_ne!(centre(1), GREY);
        assert_eq!(centre(1), centre(2));
    }

    /// Volumetric opacity follows the ray's path through the volume, and only
    /// the part in front of the terrain counts.
    #[test]
    fn volumetric_opacity_follows_the_visible_depth() {
        let smoke = palette(Material::volumetric(40));
        // `from_fn` would drop the inside.
        let filled = Kv6::from_fn_keep_interior(8, 8, 8, |_, _, _| Some(COPPER), |_| true);
        let dense = SpriteDense::from_kv6(&filled);
        for depth in [0.1, 0.5, 1.0, 1.5, 5.0, 8.0, 20.0] {
            // The volume spans depths 36..44.
            let mut frame = Frame::new(GREY, 36.0 + depth);
            frame.draw(&dense, 40.0, shade_with(&smoke, 1));
            let opacity = 1.0 - (1.0f32 - 40.0 / 255.0).powf(depth.min(8.0));
            let want = mix(GREY, COPPER.0, opacity);
            assert_color(frame.fb[CENTRE], want, &format!("depth {depth}"));
        }
    }

    /// An opaque material draws exactly what no material at all does.
    #[test]
    fn opaque_shade_ctx_matches_plain_path() {
        let table = MaterialTable::new();
        let draw = |shade| {
            let mut frame = Frame::new(0, f32::INFINITY);
            frame.draw_posed(&cube(8, COPPER), 40.0, IDENTITY, 0, shade);
            frame
        };
        assert_eq!(draw(None), draw(Some(shade_with(&table, 0))));
    }

    #[test]
    fn material_map_assigns_ids_by_colour() {
        let glass = Rgb(0x00AA_BBCC);
        let dims = [6, 6, 6];
        let layer = |solid: std::ops::Range<u32>| {
            clip_frame(dims, move |_, _, z| {
                solid.contains(&z).then_some(0x80AA_BBCC)
            })
        };
        let clip = two_frame_clip(dims, layer(0..3), layer(3..6));
        let kv6 = Kv6::solid_cube(6, VoxColor(0x80_AA_BB_CC));
        let check = |dense: &SpriteDense, id: u8| {
            assert_eq!(dense.mat.len(), dense.col.len());
            assert!(dense.occ.iter().any(|&o| o));
            for (&solid, &mat) in dense.occ.iter().zip(&dense.mat) {
                assert!(!solid || mat == id, "material {mat}, want {id}");
            }
        };
        let other = Rgb(0x0012_3456);
        for (map, id) in [([(glass, 2)], 2), ([(other, 5)], 0)] {
            check(&SpriteDense::from_kv6_with_materials(&kv6, &map), id);
            let book = ClipFlipbook::from_decoded_with_materials(&clip, &map);
            assert_eq!(book.frame_count(), 2);
            for frame in 0..2 {
                check(book.frame(frame).unwrap(), id);
            }
        }
        // No map, no per-voxel ids.
        assert!(
            SpriteDense::from_kv6_with_materials(&kv6, &[])
                .mat
                .is_empty()
        );
        let book = ClipFlipbook::from_decoded_with_materials(&clip, &[]);
        assert!(book.frame(0).unwrap().mat.is_empty());
    }

    /// Per-voxel ids win over the sprite's own material.
    #[test]
    fn per_voxel_material_overrides_the_uniform_one() {
        let glass = palette(Material::alpha_blend(120));
        let kv6 = Kv6::solid_cube(10, COPPER);
        let draw = |dense: &SpriteDense, material| {
            let mut frame = Frame::new(GREY, f32::INFINITY);
            frame.draw(dense, 40.0, shade_with(&glass, material));
            frame
        };
        let mapped = SpriteDense::from_kv6_with_materials(&kv6, &[(COPPER.rgb_part(), 1)]);
        let uniform = draw(&SpriteDense::from_kv6(&kv6), 1);
        assert_ne!(uniform.fb[CENTRE], GREY);
        assert_eq!(draw(&mapped, 0), uniform);
    }

    #[test]
    fn tint_multiplies_the_colour() {
        let table = MaterialTable::new();
        for (tint, want) in [(0x00FF_FFFF, COPPER.0), (0x0080_FF00, 0x80_60_40_00)] {
            let shade = SpriteShade {
                tint,
                ..shade_with(&table, 0)
            };
            let mut frame = Frame::new(0, f32::INFINITY);
            frame.draw(&cube(8, COPPER), 40.0, shade);
            assert_color(frame.fb[CENTRE], rgb_to_f32(want), &format!("{tint:06x}"));
        }
    }

    // ---------- lighting ----------

    #[test]
    fn light_modes_pick_the_normal_and_the_lights() {
        let up = Vec3::NEG_Z;
        let lights = CpuLights {
            ambient: [0.2; 3],
            sun_intensity: 0.5,
            ..sun(up.to_array())
        };
        for (mode, normal, want) in [
            (SpriteLightMode::FaceNormal, up, 0.7),
            (SpriteLightMode::FaceNormal, Vec3::X, 0.2),
            (SpriteLightMode::WorldUp, Vec3::X, 0.7),
            (SpriteLightMode::AmbientOnly, up, 0.2),
            (SpriteLightMode::FullBright, Vec3::X, 1.0),
        ] {
            let got = shade_dynamic_mode(mode, Vec3::ONE, normal, Vec3::ZERO, 0.0, &lights, None);
            assert_color(got, Vec3::splat(want), "light mode");
        }
    }

    /// The face a ray enters the sprite's box through is lit like any other,
    /// whatever the sprite's scale, and the sprite never shadows it itself.
    #[test]
    fn front_face_gets_full_sun_at_any_scale() {
        let table = MaterialTable::new();
        for scale in [0.25, 1.0, 4.0] {
            let dense = cube(8, COPPER).with_voxel_world_size(scale);
            let mut itself = SpriteOccluder::new();
            let [s, h, f] = IDENTITY;
            itself.push(Arc::new(dense.clone()), [0.0, 40.0, 0.0], s, h, f);
            for shadow in [None, Some(&itself as &dyn WorldOccluder)] {
                let shade = SpriteShade {
                    lights: sun([0.0, -1.0, 0.0]),
                    shadow,
                    ..shade_with(&table, 0)
                };
                let mut frame = Frame::new(0, f32::INFINITY);
                frame.draw(&dense, 40.0, shade);
                let what = format!("scale {scale}, shadows {}", shadow.is_some());
                assert_color(frame.fb[CENTRE], rgb_to_f32(COPPER.0), &what);
            }
        }
    }

    #[test]
    fn sprite_occluder_blocks_rays_through_its_voxels() {
        let mut occ = SpriteOccluder::new();
        assert!(occ.is_empty());
        let [s, h, f] = IDENTITY;
        // Spans -4..4 on every axis.
        occ.push(Arc::new(cube(8, COPPER)), [0.0; 3], s, h, f);
        assert!(!occ.is_empty());
        let blocked = |x, max_t| occ.occluded_world(DVec3::new(x, 0.0, -50.0), Vec3::Z, max_t);
        assert!(blocked(0.0, 100.0), "through the cube");
        assert!(!blocked(50.0, 100.0), "past its side");
        assert!(!blocked(0.0, 10.0), "ends before the cube");
    }

    #[test]
    fn sprite_receives_a_shadow() {
        let table = MaterialTable::new();
        let mut blocker = SpriteOccluder::new();
        let [s, h, f] = IDENTITY;
        blocker.push(Arc::new(cube(8, COPPER)), [0.0, 25.0, 0.0], s, h, f);
        let centre = |shadow| {
            let shade = SpriteShade {
                lights: CpuLights {
                    ambient: [0.3; 3],
                    sun_intensity: 0.6,
                    shadow_strength: 0.75,
                    ..sun([0.0, -1.0, 0.0])
                },
                shadow,
                ..shade_with(&table, 0)
            };
            let mut frame = Frame::new(0, f32::INFINITY);
            frame.draw(&cube(8, COPPER), 40.0, shade);
            frame.fb[CENTRE]
        };
        let albedo = rgb_to_f32(COPPER.0);
        assert_color(centre(None), albedo * 0.9, "lit");
        assert_color(centre(Some(&blocker)), albedo * 0.45, "in shadow");
    }

    #[test]
    fn dynamic_lights_apply_to_all_but_emissive_voxels() {
        let dim = CpuLights {
            enabled: true,
            ambient: [0.3; 3],
            ..CpuLights::default()
        };
        let centre = |material, lights| {
            let table = palette(material);
            let shade = SpriteShade {
                lights,
                ..shade_with(&table, 1)
            };
            let mut frame = Frame::new(GREY, f32::INFINITY);
            frame.draw(&pane(COPPER), 40.0, shade);
            frame.fb[CENTRE]
        };
        let dimmed = f32_to_rgb(rgb_to_f32(COPPER.0) * 0.3);
        let solid = centre(Material::OPAQUE, dim);
        assert_color(solid, rgb_to_f32(dimmed), "opaque");
        let glass = centre(Material::alpha_blend(160), dim);
        assert_color(glass, mix(GREY, dimmed, 160.0 / 255.0), "translucent");

        let glowing = Material::OPAQUE.with_emissive(255);
        let want = emissive_shade(COPPER.0, 255);
        assert_eq!(centre(glowing, dim), want, "emissive ignores the lights");
        assert_eq!(centre(glowing, CpuLights::default()), want);
    }

    // ---------- animated clips ----------

    /// Build a [`VoxelFrame`] from a dense `fill(x, y, z)`.
    fn clip_frame(dims: [u32; 3], fill: impl Fn(u32, u32, u32) -> Option<u32>) -> VoxelFrame {
        let words = dims[2].div_ceil(32) as usize;
        let mut frame = VoxelFrame {
            occupancy: vec![0; (dims[0] * dims[1]) as usize * words],
            colors: vec![],
            color_offsets: vec![0],
        };
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                let column = (x + y * dims[0]) as usize * words;
                for z in 0..dims[2] {
                    if let Some(color) = fill(x, y, z) {
                        frame.occupancy[column + (z >> 5) as usize] |= 1 << (z & 31);
                        frame.colors.push(color);
                    }
                }
                frame.color_offsets.push(frame.colors.len() as u32);
            }
        }
        frame
    }

    fn two_frame_clip(dims: [u32; 3], a: VoxelFrame, b: VoxelFrame) -> DecodedClip {
        let pivot = dims.map(|d| d as f32 / 2.0);
        VoxelClip::from_frames(dims, pivot, 1.0, LoopMode::Loop, &[a, b], &[], 33, 0)
            .decode()
            .unwrap()
    }

    #[test]
    fn clip_flipbook_draws_and_replaces_frames() {
        const RED: u32 = 0x80_FF_00_00;
        const GREEN: u32 = 0x80_00_FF_00;
        let dims = [8, 8, 8];
        let clip = two_frame_clip(
            dims,
            clip_frame(dims, |_, _, z| (z < 4).then_some(RED)),
            clip_frame(dims, |_, _, z| (z >= 4).then_some(GREEN)),
        );
        let mut book = ClipFlipbook::from_decoded(&clip);
        assert_eq!(book.frame_count(), 2);
        // Colours drawn, other than the black background.
        let colors = |book: &ClipFlipbook, frame| {
            let mut image = Frame::new(0, f32::INFINITY);
            let [s, h, f] = IDENTITY;
            let wrote = book.draw_frame(
                &mut image.fb,
                &mut image.zb,
                SIZE as usize,
                SIZE,
                SIZE,
                &cam_looking_y(),
                &settings(),
                frame,
                [0.0, 40.0, 0.0],
                s,
                h,
                f,
                0,
            );
            image.fb.retain(|&p| p != 0);
            assert_eq!(image.fb.len(), wrote as usize);
            image.fb.dedup();
            image.fb
        };
        assert_eq!(colors(&book, 0), [RED]);
        assert_eq!(colors(&book, 1), [GREEN]);
        assert!(colors(&book, 2).is_empty() && book.frame(2).is_none());

        let green = book.frame(1).unwrap().clone();
        assert!(book.set_frame(0, green.clone()));
        assert_eq!(colors(&book, 0), [GREEN]);
        assert!(!book.set_frame(9, green), "no such frame");
    }
}
