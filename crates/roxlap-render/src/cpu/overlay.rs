//! World-space overlays reuse the last frame's projection and read its depth.
//! Only the colour buffer changes, so overlays never occlude later draws.

#[cfg(test)]
mod tests;

use glam::{DVec3, Vec2, Vec3};
use roxlap_core::{Camera, camera_math};

use super::{
    CpuBackend,
    raster::{Triangle, draw_in_bands},
};
use crate::{Line3, camera_coords, images::QuadDraw};

/// Clip before the pinhole divide, in camera-forward voxel units.
const NEAR_Z: f32 = 0.0625;
/// Let strokes and images rest on the terrain without z-fighting.
const DEPTH_BIAS: f32 = 0.5;

#[derive(Clone, Copy)]
struct Projection {
    camera: camera_math::CameraState,
    centre: Vec2,
    focal: f32,
}

impl Projection {
    fn camera_space(&self, point: [f32; 3]) -> Vec3 {
        camera_coords(&self.camera, point).into()
    }

    /// Interpolate reciprocal depth in screen space, for both lines and triangles.
    fn project(&self, point: Vec3) -> (Vec2, f32) {
        let inv_z = point.z.recip();
        (self.centre + point.truncate() * self.focal * inv_z, inv_z)
    }
}

/// Alpha-blend `rgb` (`0x__RRGGBB`) over `dst` (`0x00RRGGBB`) by `alpha`
/// (`0..=255`). Returns `0x00RRGGBB`, matching the framebuffer packing.
fn blend_rgb(dst: u32, rgb: u32, alpha: u32) -> u32 {
    if alpha >= 255 {
        return rgb & 0x00ff_ffff;
    }
    let ia = 255 - alpha;
    let r = (((rgb >> 16) & 0xff) * alpha + ((dst >> 16) & 0xff) * ia) / 255;
    let g = (((rgb >> 8) & 0xff) * alpha + ((dst >> 8) & 0xff) * ia) / 255;
    let b = ((rgb & 0xff) * alpha + (dst & 0xff) * ia) / 255;
    (r << 16) | (g << 8) | b
}

/// A retained RGBA8 image-sprite texture (straight alpha, row-major).
/// Sampled nearest-neighbour by [`CpuBackend::draw_images`].
pub(super) struct CpuImage {
    rgba: Vec<u8>,
    width: u32,
    height: u32,
}

impl CpuImage {
    /// Nearest-neighbour fetch at normalised `(u, v)` (clamped to the
    /// edge) → `(r, g, b, a)` bytes.
    fn sample(&self, u: f32, v: f32) -> (u32, u32, u32, u32) {
        let w = self.width.max(1);
        let h = self.height.max(1);
        // `as i32` truncates toward zero; clamp keeps us in-bounds for
        // UVs that drift just outside [0, 1] at a quad edge.
        let tx = ((u * w as f32) as i32).clamp(0, w as i32 - 1) as u32;
        let ty = ((v * h as f32) as i32).clamp(0, h as i32 - 1) as u32;
        let idx = ((ty * w + tx) * 4) as usize;
        (
            u32::from(self.rgba[idx]),
            u32::from(self.rgba[idx + 1]),
            u32::from(self.rgba[idx + 2]),
            u32::from(self.rgba[idx + 3]),
        )
    }
}

impl CpuBackend {
    /// Upload (or replace) an RGBA8 image; reuses a freed slot when one
    /// exists, else appends. See [`SceneRenderer::upload_image`].
    /// Returns the SLOT the image landed in (append or reuse); the
    /// facade owns the generational handle. Input is facade-validated.
    pub(crate) fn upload_image(&mut self, rgba: &[u8], width: u32, height: u32) -> usize {
        debug_assert!(
            width > 0 && height > 0 && rgba.len() == (width as usize) * (height as usize) * 4
        );
        let img = CpuImage {
            rgba: rgba.to_vec(),
            width,
            height,
        };
        if let Some(slot) = self.images.iter().position(Option::is_none) {
            self.images[slot] = Some(img);
            slot
        } else {
            self.images.push(Some(img));
            self.images.len() - 1
        }
    }

    /// Release a previously uploaded image (the slot becomes reusable).
    pub(crate) fn drop_image(&mut self, slot: usize) {
        if let Some(s) = self.images.get_mut(slot) {
            *s = None;
        }
    }

    /// Source `(width, height)` of an uploaded image, for `pick_image`.
    pub(crate) fn image_dims(&self, slot: usize) -> Option<(u32, u32)> {
        let image = self.images.get(slot)?.as_ref()?;
        Some((image.width, image.height))
    }

    /// Alpha byte of texel `(tx, ty)`; `0` for an unknown id / out-of-range.
    pub(crate) fn image_alpha_at(&self, slot: usize, tx: u32, ty: u32) -> u8 {
        let Some(Some(img)) = self.images.get(slot) else {
            return 0;
        };
        if tx >= img.width || ty >= img.height {
            return 0;
        }
        let idx = ((ty * img.width + tx) * 4 + 3) as usize;
        img.rgba.get(idx).copied().unwrap_or(0)
    }
}

struct Overlay<'a> {
    view: Projection,
    width: u32,
    height: u32,
    /// The first row of `pixels` and `depth`, which may be only a band.
    top: i32,
    pixels: &'a mut [u32],
    depth: &'a [f32],
    images: &'a [Option<CpuImage>],
}

impl CpuBackend {
    fn overlay_projection(&self, camera: &Camera) -> Option<Projection> {
        let (w, h) = self.last_dims;
        let (hx, hy, hz) = self.last_hxyz;
        if w == 0 || h == 0 || hz <= 0.0 {
            return None;
        }
        Some(Projection {
            camera: camera_math::derive(camera, w, h, hx, hy, hz),
            centre: Vec2::new(hx, hy),
            focal: hz,
        })
    }

    fn overlay(&mut self, camera: &Camera) -> Option<Overlay<'_>> {
        let view = self.overlay_projection(camera)?;
        let (width, height) = self.last_dims;
        let len = width as usize * height as usize;
        Some(Overlay {
            view,
            width,
            height,
            top: 0,
            pixels: self.framebuffer.get_mut(..len)?,
            depth: self.zbuffer.get(..len)?,
            images: &self.images,
        })
    }

    /// Project to window pixels, the inverse of `pixel_ray`. Preserve the
    /// division order here because callers use the subpixel result for picking.
    pub(crate) fn project_point(&self, camera: &Camera, world: [f32; 3]) -> Option<(f32, f32)> {
        let view = self.overlay_projection(camera)?;
        let p = view.camera_space(world);
        if p.z < NEAR_Z {
            return None;
        }
        let screen = view.centre + p.truncate() * view.focal / p.z;
        Some(self.logical_to_window_f(screen.x, screen.y))
    }

    pub(crate) fn draw_lines(&mut self, camera: &Camera, lines: &[Line3]) {
        let Some(mut target) = self.overlay(camera) else {
            return;
        };
        for line in lines {
            target.line(line);
        }
    }

    pub(crate) fn draw_images(&mut self, camera: &Camera, quads: &[QuadDraw]) {
        let Some(target) = self.overlay(camera) else {
            return;
        };
        let width = target.width as usize;
        draw_in_bands(target.pixels, width, |rows, pixels| {
            let start = rows.start as usize * width;
            let mut band = Overlay {
                top: rows.start,
                depth: &target.depth[start..start + pixels.len()],
                pixels,
                ..target
            };
            for quad in quads {
                if let Some(Some(image)) = band.images.get(quad.image) {
                    band.quad(quad, image);
                }
            }
        });
    }
}

/// Clip in segment parameter space. Reconstruct both endpoints in the
/// original direction so rounding stays consistent at pixel boundaries.
fn clip_segment(a: Vec3, b: Vec3) -> Option<[Vec3; 2]> {
    if a.z < NEAR_Z && b.z < NEAR_Z {
        return None;
    }
    let delta = b - a;
    let (mut start, mut end) = (0.0f32, 1.0f32);
    if delta.z.abs() > f32::EPSILON {
        let t = (NEAR_Z - a.z) / delta.z;
        if delta.z > 0. {
            start = start.max(t);
        } else {
            end = end.min(t);
        }
    }
    Some([a + delta * start, a + delta * end])
}

impl Overlay<'_> {
    fn line(&mut self, line: &Line3) {
        let alpha = line.color.0 >> 24;
        if alpha == 0 {
            return;
        }
        let [a, b] = [line.a, line.b].map(|p| {
            self.view
                .camera_space(DVec3::from_array(p).as_vec3().to_array())
        });
        let Some([a, b]) = clip_segment(a, b) else {
            return;
        };

        let (start, inv_a) = self.view.project(a);
        let (end, inv_b) = self.view.project(b);
        let delta = end - start;
        // Walk the dominant screen axis and stamp the width perpendicular
        // to it. Include both endpoints, even for a subpixel segment.
        let steps = delta.abs().max_element().ceil().max(1.);
        let perp = delta.perp() / delta.length().max(1e-6);
        let half = ((line.width_px - 1.).max(0.) * 0.5).round() as i32;
        let Some(visible) = self.visible_steps(start, delta, steps, half) else {
            return;
        };
        for i in visible {
            let t = i as f32 / steps;
            let depth = (inv_a + (inv_b - inv_a) * t).recip();
            let centre = start + delta * t;
            for offset in -half..=half {
                let p = (centre + perp * offset as f32).round().as_ivec2();
                if let Some(index) = self.index(p.x, p.y)
                    && let Some(pixel) = self.pixel(index, depth, line.depth_test)
                {
                    *pixel = blend_rgb(*pixel, line.color.0, alpha);
                }
            }
        }
    }

    /// The steps of a line that may touch the screen. Close to the camera its
    /// ends project billions of pixels away.
    fn visible_steps(
        &self,
        start: Vec2,
        delta: Vec2,
        steps: f32,
        half: i32,
    ) -> Option<std::ops::RangeInclusive<i64>> {
        let margin = half as f32 + 2.;
        let size = Vec2::new(self.width as f32, self.height as f32);
        let (mut from, mut to) = (0f32, 1f32);
        for axis in 0..2 {
            let (lo, hi) = (-margin - start[axis], size[axis] + margin - start[axis]);
            if delta[axis] == 0. {
                if lo > 0. || hi < 0. {
                    return None;
                }
                continue;
            }
            let (a, b) = (lo / delta[axis], hi / delta[axis]);
            from = from.max(a.min(b));
            to = to.min(a.max(b));
        }
        // Rounding may cost a step on either side.
        (steps.is_finite() && from <= to).then(|| {
            let first = (from * steps).floor() as i64 - 1;
            let last = (to * steps).ceil() as i64 + 1;
            first.max(0)..=last.min(steps as i64)
        })
    }

    fn index(&self, x: i32, y: i32) -> Option<usize> {
        if (0..self.width as i32).contains(&x) && (0..self.height as i32).contains(&y) {
            Some(y as usize * self.width as usize + x as usize)
        } else {
            None
        }
    }

    fn pixel(&mut self, index: usize, depth: f32, test: bool) -> Option<&mut u32> {
        if test && depth > self.depth[index] + DEPTH_BIAS {
            return None;
        }
        Some(&mut self.pixels[index])
    }
}

#[derive(Clone, Copy)]
struct ClipVert {
    cam: Vec3,
    uv: Vec2,
}

impl ClipVert {
    fn intersection(self, other: Self) -> Self {
        let t = (NEAR_Z - self.cam.z) / (other.cam.z - self.cam.z);
        Self {
            cam: (self.cam + (other.cam - self.cam) * t).with_z(NEAR_Z),
            uv: self.uv + (other.uv - self.uv) * t,
        }
    }

    fn project(self, view: &Projection) -> ScreenVert {
        let (pos, inv_z) = view.project(self.cam);
        ScreenVert {
            pos,
            inv_z,
            uv_over_z: self.uv * inv_z,
        }
    }
}

/// Sutherland–Hodgman against one plane. Each edge emits the intersection
/// if it crosses the plane, then its endpoint if that endpoint is visible.
fn clip_near([a, b, c]: [ClipVert; 3]) -> impl Iterator<Item = ClipVert> {
    [(c, a), (a, b), (b, c)].into_iter().flat_map(|(from, to)| {
        let inside = to.cam.z >= NEAR_Z;
        let crossing = (from.cam.z >= NEAR_Z) != inside;
        crossing
            .then(|| from.intersection(to))
            .into_iter()
            .chain(inside.then_some(to))
    })
}

#[derive(Clone, Copy)]
struct ScreenVert {
    pos: Vec2,
    inv_z: f32,
    uv_over_z: Vec2,
}

impl Overlay<'_> {
    fn quad(&mut self, quad: &QuadDraw, image: &CpuImage) {
        let uv = [Vec2::ZERO, Vec2::X, Vec2::Y, Vec2::ONE];
        let [tl, tr, bl, br] = std::array::from_fn(|i| ClipVert {
            cam: self.view.camera_space(quad.corners[i]),
            uv: uv[i],
        });
        for tri in [[tl, tr, bl], [tr, br, bl]] {
            let mut verts = clip_near(tri);
            let (Some(first), Some(prev)) = (verts.next(), verts.next()) else {
                continue;
            };
            // Fan-triangulate the clipped polygon without allocating it.
            let first = first.project(&self.view);
            let mut prev = prev.project(&self.view);
            for v in verts {
                let next = v.project(&self.view);
                self.triangle([first, prev, next], quad, image);
                prev = next;
            }
        }
    }

    fn triangle(&mut self, [a, b, c]: [ScreenVert; 3], quad: &QuadDraw, image: &CpuImage) {
        let Some(tri) = Triangle::new([a.pos, b.pos, c.pos], 1e-6) else {
            return;
        };
        let rows = (self.pixels.len() / self.width as usize) as i32;
        let lo = a.pos.min(b.pos).min(c.pos).floor().as_ivec2();
        let hi = a.pos.max(b.pos).max(c.pos).ceil().as_ivec2();
        let columns = lo.x.max(0)..hi.x.min(self.width as i32);
        let cutoff = (quad.alpha_cutoff.clamp(0., 1.) * 255.) as u32;
        let tint = quad.tint.0.to_be_bytes().map(u32::from);
        for y in lo.y.max(self.top)..hi.y.min(self.top + rows) {
            let row = (y - self.top) as usize * self.width as usize;
            for x in tri.row(y, columns.clone()) {
                let [u, v, w] = tri.weights(Vec2::new(x as f32, y as f32) + 0.5);
                let inv_z = u * a.inv_z + v * b.inv_z + w * c.inv_z;
                if inv_z <= 0. {
                    continue;
                }
                let depth = inv_z.recip();
                let Some(pixel) = self.pixel(row + x as usize, depth, quad.depth_test) else {
                    continue;
                };
                let uv = (u * a.uv_over_z + v * b.uv_over_z + w * c.uv_over_z) * depth;
                blend_texel(pixel, image, uv, tint, cutoff);
            }
        }
    }
}

/// Test the texture's alpha before applying the straight-alpha tint.
fn blend_texel(pixel: &mut u32, image: &CpuImage, uv: Vec2, [a, r, g, b]: [u32; 4], cutoff: u32) {
    let (tr, tg, tb, ta) = image.sample(uv.x, uv.y);
    let alpha = ta * a / 255;
    if ta < cutoff || alpha == 0 {
        return;
    }
    let rgb = ((tr * r / 255) << 16) | ((tg * g / 255) << 8) | (tb * b / 255);
    *pixel = blend_rgb(*pixel, rgb, alpha);
}
