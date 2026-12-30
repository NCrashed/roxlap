//! Drawing one sprite: the screen area it covers, and the rows in it.

use std::ops::Range;

use glam::{Mat3, Vec3};
use roxlap_formats::material::{BlendMode, Material};

use super::batch::{Ray, Row};
use super::packet::Packets;
use super::ray::{LANES, first_solid};
use super::shade::{SpriteFaces, VoxelShader};
use super::{SpriteDense, SpriteShade};
use crate::camera_math::CameraState;
use crate::dda::pixel_ray;
use crate::grid_walk::GridWalk;
use crate::layers::Layers;
use crate::opticast::OpticastSettings;

/// Near-plane parameter: voxels nearer than this (camera-forward) are
/// dropped, keeping the pinhole divide finite.
const NEAR_Z: f32 = 1.0;

/// Only a uniform opaque material can stop unconditionally at the first hit.
/// Its emissive strength is constant for the whole draw.
pub(super) enum Surface<'a> {
    Opaque(u8),
    Layered(&'a SpriteShade<'a>),
}

impl<'a> Surface<'a> {
    pub(super) fn new(dense: &SpriteDense, ctx: Option<&'a SpriteShade<'a>>) -> Self {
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
pub(super) struct SpriteDraw<'a> {
    pub(super) cam: &'a CameraState,
    pub(super) settings: &'a OpticastSettings,
    pub(super) origin: [f32; 3],
    pub(super) shader: VoxelShader<'a>,
    pub(super) surface: Surface<'a>,
    pub(super) no_z: bool,
    pub(super) world_volume: bool,
}

impl SpriteDraw<'_> {
    // A surface behind the near plane is clipped. A world-space medium
    // can surround the eye and still attenuates the entire forward segment.
    fn layer_at(&self, ctx: &SpriteShade, idx: usize, depth: f32) -> Option<(u8, Material)> {
        let id = self.shader.material_id(ctx, idx);
        let m = ctx.materials.get(id);
        (depth >= NEAR_Z || self.world_volume && m.mode == BlendMode::Volumetric).then_some((id, m))
    }

    pub(super) fn draw_row(
        &self,
        faces: &mut SpriteFaces,
        packets: Option<&Packets>,
        xs: Range<u32>,
        py: u32,
        fb: &mut [u32],
        zb: &mut [f32],
        mut row: Option<&mut Row>,
    ) -> u32 {
        let direction = |px| Vec3::from(pixel_ray(self.cam, self.settings, px, py).1);
        let mut written = 0;
        let mut draw = |px: u32, walk, dir| {
            let x = px as usize;
            written += u32::from(self.draw_hit(
                faces,
                walk,
                dir,
                &mut fb[x],
                &mut zb[x],
                row.as_deref_mut().map(|r| &mut r.rays[x]),
            ));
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
        ray: Option<&mut Ray>,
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
                let len = if self.world_volume {
                    dir
                } else {
                    self.shader.minv * dir
                }
                .length();
                let Some((layers, opaque)) =
                    cast_layers(self, ctx, faces, walk, len, fwd_dot, limit, ray)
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
/// With a batch ray, record the layers there for the final depth test and
/// return only the opaque hit. A standalone draw blends immediately.
/// Returns the layers and, if the ray ended on an opaque voxel, its colour
/// and perpendicular depth. Without one the background is what the framebuffer
/// already holds. `None` if nothing was added.
///
/// `fwd_dot = dir · camera forward` converts the ray parameter to
/// perpendicular depth; `dir_len` converts it to the selected absorption units.
fn cast_layers(
    draw: &SpriteDraw,
    ctx: &SpriteShade,
    faces: &mut SpriteFaces,
    mut walk: GridWalk,
    dir_len: f32,
    fwd_dot: f32,
    max_depth: f32,
    mut ray: Option<&mut Ray>,
) -> Option<(Layers, Option<(u32, f32)>)> {
    let shader = &draw.shader;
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
        if solid && let Some((mat_id, m)) = draw.layer_at(ctx, idx, depth) {
            if m.is_opaque() {
                let color = shader.color(faces, &walk, idx, m.emissive);
                return Some((layers, Some((color, depth))));
            }
            let alpha = f32::from(m.alpha) / 255.0 * alpha_mul;
            if layers.begin(m, mat_id) {
                let lit = shader.color(faces, &walk, idx, m.emissive);
                let span = Span {
                    walk: &walk,
                    fwd_dot,
                    dir_len,
                    max_depth,
                };
                if span.emit(&mut layers, ray.as_deref_mut(), m, mat_id, alpha, lit) {
                    break;
                }
            }
        }
        layers.in_solid = solid;
        walk.advance();
    }
    layers.touched.then_some((layers, None))
}

/// Converts one cell interval to either a deferred pair of world depths
/// or an immediate path length clipped by the current background.
struct Span<'a> {
    walk: &'a GridWalk,
    fwd_dot: f32,
    dir_len: f32,
    max_depth: f32,
}

impl Span<'_> {
    fn emit(
        &self,
        layers: &mut Layers,
        ray: Option<&mut Ray>,
        m: Material,
        id: u8,
        alpha: f32,
        lit: u32,
    ) -> bool {
        if let Some(ray) = ray {
            ray.record(
                self.walk.t * self.fwd_dot,
                self.walk.t_leave() * self.fwd_dot,
                lit,
                m.mode,
                alpha,
                self.dir_len / self.fwd_dot,
            );
            return false;
        }
        let opacity = Layers::coverage(m, alpha, || {
            let end = self.walk.t_leave().min(self.max_depth / self.fwd_dot);
            (end - self.walk.t).max(0.0) * self.dir_len
        });
        layers.add(m, id, opacity, lit)
    }
}

/// Project the sprite's local voxel AABB to clipped column and row ranges.
/// Returns `None` if it can't appear and the full viewport if it straddles
/// the near plane.
pub(super) fn project_screen_rect(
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
