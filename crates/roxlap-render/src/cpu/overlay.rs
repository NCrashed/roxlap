//! World-space overlays reuse the last frame's projection and read its depth.
//! Only the colour buffer changes, so overlays never occlude later draws.

#[cfg(test)]
mod tests;

use glam::{DVec3, Vec2, Vec3};
use roxlap_core::{Camera, camera_math};

use super::{CpuBackend, CpuImage, blend_rgb, raster::Triangle};
use crate::{Line3, QuadDraw, camera_coords};

/// Clip before the pinhole divide, in camera-forward voxel units.
const NEAR_Z: f32 = 0.0625;
/// Let strokes and images rest on the terrain without z-fighting.
const DEPTH_BIAS: f32 = 0.5;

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

struct Overlay<'a> {
    view: Projection,
    width: u32,
    height: u32,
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
        let Some(mut target) = self.overlay(camera) else {
            return;
        };
        for quad in quads {
            if let Some(Some(image)) = target.images.get(quad.image) {
                target.quad(quad, image);
            }
        }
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
        let lo = a
            .pos
            .min(b.pos)
            .min(c.pos)
            .floor()
            .max(Vec2::ZERO)
            .as_ivec2();
        let last = Vec2::new(self.width as f32, self.height as f32) - Vec2::ONE;
        let hi = a.pos.max(b.pos).max(c.pos).ceil().min(last).as_ivec2();
        let cutoff = (quad.alpha_cutoff.clamp(0., 1.) * 255.) as u32;
        let tint = quad.tint.0.to_be_bytes().map(u32::from);
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let p = Vec2::new(x as f32, y as f32) + 0.5;
                let Some([u, v, w]) = tri.weights(p) else {
                    continue;
                };
                let inv_z = u * a.inv_z + v * b.inv_z + w * c.inv_z;
                if inv_z <= 0. {
                    continue;
                }
                let depth = inv_z.recip();
                let index = y as usize * self.width as usize + x as usize;
                let Some(pixel) = self.pixel(index, depth, quad.depth_test) else {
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
