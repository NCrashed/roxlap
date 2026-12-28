//! The per-frame cull: which instances are in view, at which mip, and in
//! which screen tiles.

use glam::Vec3;

use super::resident::{SpriteInstanceGpu, SpriteModelMeta};
use super::{SpriteInstance, SpriteModelRegistry, SpriteRegistryResident, tile_bounds};

/// Screen tile edge in pixels. Each tile lists the sprites that may cover
/// it, so a pixel only tests those.
pub(crate) const SPRITE_TILE_SIZE: u32 = 16;

/// A table that leaves every colour as it is: `0x0100` in each lane.
pub(super) const IDENTITY_COLMUL: [u64; 256] = [0x0100_0100_0100_0100; 256];

/// View frustum for CPU instance culling, in world space. Built each
/// frame from the world camera. `half_w`/`half_h` are the tangents of
/// the half-FOV (so the side planes are `|x| <= half_w * z` etc. in
/// camera space).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewFrustum {
    /// Eye position, world voxel units.
    pub pos: [f32; 3],
    /// Unit basis toward screen-right (right-handed with `down`/`forward`).
    pub right: [f32; 3],
    /// Unit basis toward screen-down (+z is down in voxlap space).
    pub down: [f32; 3],
    /// Unit view direction; the near side of the frustum is the plane
    /// `z = 0` in this camera space.
    pub forward: [f32; 3],
    /// `tan(fov_x / 2)`: a camera-space point is inside the side planes
    /// when `|x| <= half_w * z`.
    pub half_w: f32,
    /// `tan(fov_y / 2)`: inside the top/bottom planes when
    /// `|y| <= half_h * z`.
    pub half_h: f32,
    /// Far-plane distance along `forward`, world units — instances whose
    /// bounding sphere lies wholly beyond it are culled.
    pub far: f32,
}

/// One clipped grid's cutaway volume for the sprite cull: the
/// **footprint rule**. An instance whose origin, mapped into the grid's
/// local voxel frame, lands inside the grid's XY chunk footprint with
/// `z < z_clip` is hidden this frame — dropped from the visible set,
/// which also stops it casting sprite shadows (the shadow pass marches
/// the culled visible set). Instances outside the footprint are never
/// affected.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpriteCutawayClip {
    /// Grid world origin.
    pub origin: [f32; 3],
    /// World→local rotation rows: `local[i] = dot(inv_rows[i], w - origin)`
    /// (= the grid's local→world rotation columns, reused as rows).
    pub inv_rows: [[f32; 3]; 3],
    /// `1 / voxel_world_size` — world offsets → voxel coords.
    pub inv_vws: f32,
    /// XY footprint `[lo, hi)` of the grid's resident chunks, voxel coords.
    pub xy_lo: [f32; 2],
    /// See [`Self::xy_lo`].
    pub xy_hi: [f32; 2],
    /// The clip plane ([`crate::GridWorldTransform::z_clip`]), voxel z.
    pub z_clip: f32,
}

impl SpriteCutawayClip {
    /// Whether the footprint rule hides a world-space point.
    pub(super) fn hides(&self, p: [f32; 3]) -> bool {
        let rel = Vec3::from(p) - Vec3::from(self.origin);
        let [x, y, z] = self
            .inv_rows
            .map(|row| Vec3::from(row).dot(rel) * self.inv_vws);
        let inside = |v: f32, axis: usize| v >= self.xy_lo[axis] && v < self.xy_hi[axis];
        inside(x, 0) && inside(y, 1) && z < self.z_clip
    }
}

/// Which sprites fog of war hides.
#[derive(Clone, Copy)]
pub struct SpriteFog<'a> {
    /// Whether to drop a sprite, given its centre in world space.
    pub hidden: &'a dyn Fn([f32; 3]) -> bool,
    /// Change this whenever `hidden` would answer differently. An
    /// unchanged view reuses the previous cull. Zero means no fog.
    pub version: u64,
}

/// What [`SpriteRegistryResident::cull_bin_upload`] selects sprites by.
#[derive(Clone, Copy)]
pub struct SpriteView<'a> {
    /// The camera.
    pub frustum: ViewFrustum,
    /// Width and height of the marched image in pixels.
    pub screen: (u32, u32),
    /// Use a coarser mip once a voxel is smaller than this many pixels.
    pub lod_px: f32,
    /// Volumes that hide the sprites centred in them.
    pub clips: &'a [SpriteCutawayClip],
    /// Sprites the player can't see.
    pub fog: Option<SpriteFog<'a>>,
}

/// The sprites one frame draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisibleSprites {
    /// Instances packed at the start of the instance buffer.
    pub count: u32,
    /// Tiles per screen row, as the shader indexes `tile_ranges`.
    pub tiles_x: u32,
}

/// An earlier cull, whose results are still in the buffers.
pub(super) struct LastCull {
    frustum: ViewFrustum,
    screen: (u32, u32),
    lod_px: f32,
    clips: Vec<SpriteCutawayClip>,
    fog_version: u64,
    result: VisibleSprites,
}

impl LastCull {
    fn matches(&self, view: &SpriteView) -> bool {
        self.frustum == view.frustum
            && self.screen == view.screen
            && self.lod_px == view.lod_px
            && self.clips == view.clips
            && self.fog_version == view.fog.map_or(0, |f| f.version)
    }
}

/// Inclusive tile bounds of a camera-space sphere. Projecting a disc
/// at the centre depth can miss the near corners of even a flat sprite.
/// Use the tangent rays along each screen axis instead.
pub(super) fn sphere_tiles(
    [x, y, z]: [f32; 3],
    radius: f32,
    [cx, cy]: [f32; 2],
    focal: f32,
    tile_size: f32,
    [last_x, last_y]: [i32; 2],
) -> [i32; 4] {
    if z <= radius {
        // The sphere crosses the eye plane. Its projection can be unbounded.
        return [0, last_x, 0, last_y];
    }
    // A tangent of slope m satisfies (offset - m*z)^2 = r^2*(1 + m^2).
    // Solve in f64 to keep the smaller root accurate when z is close to r.
    let z = f64::from(z);
    let r = f64::from(radius);
    let denom = z * z - r * r;
    let scale = f64::from(focal) / denom;
    let axis = |offset: f32, mid: f32, last: i32| {
        let a = f64::from(offset);
        let extent = r * (a * a + denom).sqrt();
        let tile = |n: f64| {
            let pixel = f64::from(mid) + n * scale;
            ((pixel / f64::from(tile_size)).floor() as i32).clamp(0, last)
        };
        (tile(a * z - extent), tile(a * z + extent))
    };
    let (left, right) = axis(x, cx, last_x);
    let (top, bottom) = axis(y, cy, last_y);
    [left, right, top, bottom]
}

/// An instance with its bounding sphere, centred at its position.
pub(super) struct CullInstance {
    /// `model_id` holds the chain here. The cull replaces it in the copy
    /// it uploads with the chosen level's entry.
    pub(super) gpu: SpriteInstanceGpu,
    /// World-space radius: `model_radius` times `max_scale`.
    pub(super) radius: f32,
    model_radius: f32,
    max_scale: f32,
    /// voxlap `kv6colmul[256]`, a colour factor per surface normal.
    /// `None` is the identity.
    pub(super) colmul: Option<Box<[u64; 256]>>,
}

impl CullInstance {
    pub(super) fn new(registry: &SpriteModelRegistry, instance: &SpriteInstance) -> Self {
        let mut cull = Self {
            gpu: SpriteInstanceGpu::new(instance.model_id, instance),
            radius: 0.0,
            // An upload may still contain instances of a removed model.
            model_radius: registry
                .model_checked(instance.model_id)
                .map_or(0.0, super::model::SpriteModel::bound_radius),
            max_scale: 0.0,
            colmul: None,
        };
        cull.set_pose(instance);
        cull
    }

    /// Take over everything but the model.
    pub(super) fn set_pose(&mut self, instance: &SpriteInstance) {
        self.gpu = SpriteInstanceGpu::new(self.gpu.model_id, instance);
        self.max_scale = instance.transform.max_scale;
        self.radius = self.model_radius * self.max_scale;
    }

    pub(super) fn set_model(&mut self, chain_id: u32, model_radius: f32) {
        self.gpu.model_id = chain_id;
        self.model_radius = model_radius;
        self.radius = model_radius * self.max_scale;
    }

    /// Camera-space centre, unless the sphere is wholly beyond a frustum plane.
    fn visible_center(&self, f: &ViewFrustum, nw: f32, nh: f32) -> Option<[f32; 3]> {
        let rel = Vec3::from(self.gpu.pos) - Vec3::from(f.pos);
        let z = rel.dot(f.forward.into());
        let r = self.radius;
        if z + r < 0.0 || z - r > f.far {
            return None; // behind / beyond far
        }
        let x = rel.dot(f.right.into());
        if x.abs() - f.half_w * z > r * nw {
            return None; // right / left
        }
        let y = rel.dot(f.down.into());
        if y.abs() - f.half_h * z > r * nh {
            return None; // bottom / top
        }
        Some([x, y, z])
    }

    fn at_lod(&self, chain: &[u32], z: f32, px_per_world: f32, lod_px: f32) -> SpriteInstanceGpu {
        // The coarsest level whose voxels still cover `lod_px` pixels.
        // One pixel avoids sub-pixel voxels; more brings LOD closer.
        let level = if z > 1e-3 && chain.len() > 1 {
            // Mip-0 voxel screen size; a scaled instance's voxels
            // are `max_scale`× larger in world, so it holds the
            // fine mip proportionally longer (PS.1).
            let voxel_px = px_per_world * self.max_scale / z;
            ((lod_px / voxel_px).log2().ceil().max(0.0) as usize).min(chain.len() - 1)
        } else {
            0
        };
        SpriteInstanceGpu {
            model_id: chain[level],
            ..self.gpu
        }
    }
}

/// Workspace of the cull, kept to avoid allocating every frame.
#[derive(Default)]
pub(super) struct CullScratch {
    pub(super) visible: Vec<SpriteInstanceGpu>,
    /// Tile bounds per visible instance: left, right, top, bottom.
    pub(super) boxes: Vec<[i32; 4]>,
    /// Empty while every table is the identity.
    pub(super) colmul: Vec<[u64; 256]>,
    /// Start and length in `tile_instances` per tile.
    pub(super) tile_ranges: Vec<[u32; 2]>,
    pub(super) tile_instances: Vec<u32>,
}

impl CullScratch {
    fn clear(&mut self) {
        self.visible.clear();
        self.boxes.clear();
        self.colmul.clear();
    }

    /// List the visible instances per tile, in draw order.
    fn group_by_tile(&mut self, tiles_x: u32, tiles: u32) {
        let tiles_of = |&[x0, x1, y0, y1]: &[i32; 4]| {
            (y0..=y1).flat_map(move |y| (x0..=x1).map(move |x| (y * tiles_x as i32 + x) as usize))
        };
        self.tile_ranges.clear();
        self.tile_ranges.resize(tiles as usize, [0; 2]);
        for tile in self.boxes.iter().flat_map(tiles_of) {
            self.tile_ranges[tile][1] += 1;
        }
        let mut total = 0;
        for [start, len] in &mut self.tile_ranges {
            *start = total;
            total += std::mem::take(len); // counted again while filling
        }
        self.tile_instances.clear();
        self.tile_instances.resize(total as usize, 0);
        for (instance, bounds) in (0..).zip(&self.boxes) {
            for tile in tiles_of(bounds) {
                let [start, len] = &mut self.tile_ranges[tile];
                self.tile_instances[(*start + *len) as usize] = instance;
                *len += 1;
            }
        }
    }
}

impl SpriteRegistryResident {
    /// Pack the instances in view into the instance buffer and list them
    /// per screen tile. Does nothing if neither the view nor the registry
    /// changed since the last call.
    pub fn cull_bin_upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: &SpriteView,
    ) -> VisibleSprites {
        if let Some(last) = &self.last_cull
            && last.matches(view)
        {
            return last.result;
        }
        let (width, height) = view.screen;
        let [tiles_x, tiles_y] = [width, height].map(|n| n.div_ceil(SPRITE_TILE_SIZE).max(1));
        let last_tile = [tiles_x as i32 - 1, tiles_y as i32 - 1];
        let f = &view.frustum;
        let nw = (1.0 + f.half_w * f.half_w).sqrt();
        let nh = (1.0 + f.half_h * f.half_h).sqrt();
        let middle = [width as f32 * 0.5, height as f32 * 0.5];
        let px_per_world = middle[0] / f.half_w; // the same vertically
        let tile_size = SPRITE_TILE_SIZE as f32;

        self.casters.invalidate();
        let scratch = &mut self.scratch;
        scratch.clear();
        let any_colmul = self.cull.iter().any(|i| i.colmul.is_some());
        for instance in &self.cull {
            // Instances of a removed model stay until the host drops them.
            let chain = &self.chains[instance.gpu.model_id as usize];
            let center = instance.gpu.pos;
            if instance.max_scale <= 0.0
                || chain.is_empty()
                || view.clips.iter().any(|c| c.hides(center))
                || view.fog.is_some_and(|fog| (fog.hidden)(center))
            {
                continue;
            }
            let Some(center) = instance.visible_center(f, nw, nh) else {
                continue;
            };
            let gpu = instance.at_lod(chain, center[2], px_per_world, view.lod_px);
            let meta: &SpriteModelMeta = &self.meta[gpu.model_id as usize];
            let bounds = sphere_tiles(
                center,
                instance.radius,
                middle,
                px_per_world,
                tile_size,
                last_tile,
            );
            let bounds =
                tile_bounds::tighten(bounds, &gpu, meta, f, middle, px_per_world, tile_size);
            scratch.visible.push(gpu);
            scratch.boxes.push(bounds);
            if any_colmul {
                let table = instance.colmul.as_deref().unwrap_or(&IDENTITY_COLMUL);
                scratch.colmul.push(*table);
            }
        }

        let result = VisibleSprites {
            count: scratch.visible.len() as u32,
            tiles_x,
        };
        if result.count > 0 {
            scratch.group_by_tile(tiles_x, tiles_x * tiles_y);
            self.upload_visible(device, queue);
        }
        self.last_cull = Some(LastCull {
            frustum: view.frustum,
            screen: view.screen,
            lod_px: view.lod_px,
            clips: view.clips.to_vec(),
            fog_version: view.fog.map_or(0, |f| f.version),
            result,
        });
        result
    }
}
