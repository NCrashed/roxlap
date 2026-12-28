//! Textured quads and lines drawn over the scene.
use crate::{BackendImpl, Camera, OverlayColor, SceneRenderer, narrow};
use glam::Vec3;

/// A world-space line segment to draw over a rendered frame via
/// [`SceneRenderer::draw_lines`] — editor gizmos (bounding boxes, floor
/// grids, axes, hover wireframes), debug paths, etc.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Line3 {
    /// World-space endpoints (voxel units), in the same frame the
    /// rendered scene + `camera` use.
    pub a: [f64; 3],
    /// The segment's other endpoint, same space as `a`.
    pub b: [f64; 3],
    /// `0xAARRGGBB` — the high byte is an alpha blend factor (`0xFF`
    /// opaque, `0x00` invisible), the low 24 bits the RGB colour.
    pub color: OverlayColor,
    /// Screen-space thickness in pixels (`<= 1.0` draws a 1px line).
    pub width_px: f32,
    /// `true`: the segment is occluded by nearer rendered geometry
    /// (depth-tested against the frame's z-buffer). `false`: always on
    /// top (e.g. a hover highlight that should show through the model).
    pub depth_test: bool,
}

/// A handle to an uploaded image-sprite texture, returned by
/// [`SceneRenderer::upload_image`]. **Generational** (QE-B6): image
/// slots are reused after [`drop_image`](SceneRenderer::drop_image),
/// so each handle carries the slot's generation — a stale handle
/// (kept across a drop) resolves to a safe no-op instead of aliasing
/// whatever texture re-took the slot. Pass it in an [`ImageSprite`]
/// for [`SceneRenderer::draw_images`]. Opaque on purpose — there's no
/// arithmetic to do on it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ImageId {
    slot: u32,
    generation: u32,
}

/// The backends reuse image slots, so each slot counts its own generations.
#[derive(Default)]
pub(crate) struct ImageSlotMap {
    /// Per backend slot: its generation, and whether it is in use.
    slots: Vec<(u32, bool)>,
}

impl ImageSlotMap {
    /// Register the slot the backend just filled.
    fn insert(&mut self, slot: usize) -> ImageId {
        if slot >= self.slots.len() {
            self.slots.resize(slot + 1, (0, false));
        }
        let (generation, live) = &mut self.slots[slot];
        *live = true;
        ImageId {
            slot: slot as u32,
            generation: *generation,
        }
    }

    fn index(&self, id: ImageId) -> Option<usize> {
        let slot = id.slot as usize;
        (self.slots.get(slot) == Some(&(id.generation, true))).then_some(slot)
    }

    fn remove(&mut self, id: ImageId) -> Option<usize> {
        let slot = self.index(id)?;
        self.slots[slot] = (id.generation.wrapping_add(1), false);
        Some(slot)
    }
}

/// How an [`ImageSprite`]'s quad is oriented in the world.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ImageFacing {
    /// Fixed in world space: the quad lies in the plane spanned by `u`
    /// (the image's +column / width direction) and `v` (its +row /
    /// height direction). Both are world-space directions; their length
    /// is ignored (the quad is sized by [`ImageSprite::size`]), so pass
    /// the plane's axes directly. Row 0 of the image is the `origin`
    /// edge and rows grow along `v`.
    World {
        /// World direction of the image's +column (width) axis.
        u: [f32; 3],
        /// World direction of the image's +row (height) axis.
        v: [f32; 3],
    },
    /// Always faces the camera (billboard); `up` is the world direction
    /// the image's top edge points toward (e.g. world `-Z` for the
    /// scene-demo's z-down world, or any "up" the host prefers).
    Billboard {
        /// World direction the image's top edge points toward.
        up: [f32; 3],
    },
}

/// One placed 2D image sprite for the current frame: a flat textured
/// quad in world space, composited over the rendered scene with the
/// frame's depth buffer (so the voxel model can occlude it). Built per
/// frame and passed to [`SceneRenderer::draw_images`], mirroring
/// [`Line3`] / [`SceneRenderer::draw_lines`]. The texture is uploaded
/// once via [`SceneRenderer::upload_image`] and referenced by [`image`].
///
/// [`image`]: ImageSprite::image
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ImageSprite {
    /// The uploaded texture to draw (from [`SceneRenderer::upload_image`]).
    pub image: ImageId,
    /// World position of the quad's **top-left** corner — the image's
    /// `(column 0, row 0)` texel. The quad extends `size[0]` along the
    /// facing's `u` and `size[1]` along its `v`.
    pub origin: [f32; 3],
    /// World orientation of the quad — fixed in world or camera-facing.
    pub facing: ImageFacing,
    /// World size of the quad along `u` and `v`. For pixel-art traced at
    /// 1 texel = 1 voxel, pass `[width as f32, height as f32]`.
    pub size: [f32; 2],
    /// Multiplied into every sampled texel (tint + opacity) — real
    /// alpha, so [`OverlayColor`]. `OverlayColor(0xFFFF_FFFF)` draws the
    /// texture unchanged; the high byte scales the texel alpha
    /// (`OverlayColor(0x80FF_FFFF)` = 50 % opacity).
    pub tint: OverlayColor,
    /// Alpha cutoff in `0.0..=1.0`. Texels whose **own** alpha is below
    /// this are discarded outright (not blended) — crisp pixel-art edges
    /// instead of a semi-transparent haze, and the same threshold decides
    /// what [`SceneRenderer::pick_image`] treats as solid. `0.0` keeps the
    /// plain straight-alpha over-blend (every non-zero texel draws).
    pub alpha_cutoff: f32,
    /// `true`: occluded by nearer rendered geometry (depth-tested against
    /// the frame's depth buffer, with a bias so a quad resting on a
    /// coincident voxel face doesn't z-fight). `false`: always on top.
    pub depth_test: bool,
    /// `true`: draw regardless of which way the quad faces (no backface
    /// cull) — what reference images usually want. `false`: cull when the
    /// quad faces away from the camera. Ignored for
    /// [`ImageFacing::Billboard`] (it always faces the camera).
    pub double_sided: bool,
}

/// Backend-agnostic resolved quad: four world corners (`TL, TR, BL, BR`,
/// with UVs `(0,0) (1,0) (0,1) (1,1)`) + the texture to map. The facade
/// resolves [`ImageSprite::facing`] into corners and culls back-facing
/// quads once, so both backends draw from the same geometry.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QuadDraw {
    pub corners: [[f32; 3]; 4],
    /// Backend texture SLOT (facade-resolved; see `draw_images`).
    pub image: usize,
    pub tint: OverlayColor,
    pub depth_test: bool,
    pub alpha_cutoff: f32,
}

/// Result of [`SceneRenderer::pick_image`] — a resolved screen→sprite hit.
/// `uv` is the normalised position within the quad (`(0,0)` = top-left
/// corner); `texel` is the matching source-image pixel; `world` is the
/// hit point; `t` is its euclidean distance from the camera.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ImagePickHit {
    /// The hit sprite's texture handle.
    pub image: ImageId,
    /// Normalised position within the quad (`(0,0)` = top-left).
    pub uv: [f32; 2],
    /// The matching source-image pixel (column, row).
    pub texel: (u32, u32),
    /// World-space hit point on the quad.
    pub world: [f32; 3],
    /// Euclidean distance from the camera to `world`.
    pub t: f32,
}

/// Depth-test slack (same spirit as the backends' `DEPTH_BIAS`) so a
/// [`SceneRenderer::pick_image`] hit on a sprite resting on a coincident
/// voxel face isn't rejected as "occluded".
const PICK_DEPTH_BIAS: f32 = 0.5;

/// `v` normalised; a (near) zero vector is returned unchanged.
fn v_norm(v: Vec3) -> Vec3 {
    let len = v.length();
    if len < 1e-12 { v } else { v * (1.0 / len) }
}

/// Intersect a ray (`origin` + `dir`, `dir` un-normalised) with a quad
/// `[TL, TR, BL, BR]` and return `(uv, t)` for a front/back hit inside
/// the quad — `uv` in `0..=1` (`(0,0)` = `TL`), `t` the ray parameter
/// (`hit = origin + dir·t`). `None` for a parallel ray, a hit behind the
/// origin, a degenerate quad, or a hit outside the `u`/`v` span. Solves
/// affine coords exactly for a (possibly skew) parallelogram. Standalone
/// so the geometry is unit-testable without a renderer.
fn ray_quad_uv(
    origin: [f32; 3],
    dir: [f32; 3],
    corners: &[[f32; 3]; 4],
) -> Option<([f32; 2], f32)> {
    let [tl, tr, bl, _br] = corners.map(Vec3::from_array);
    let (origin, dir) = (Vec3::from_array(origin), Vec3::from_array(dir));
    let ue = tr - tl; // +u edge (width)
    let ve = bl - tl; // +v edge (height)
    let n = ue.cross(ve);
    let denom = dir.dot(n);
    if denom.abs() < 1e-12 {
        return None; // ray parallel to the quad's plane
    }
    let t = (tl - origin).dot(n) / denom;
    if t <= 1e-6 {
        return None; // behind / at the origin
    }
    let p = origin + dir * t;
    let rel = p - tl;
    let guu = ue.dot(ue);
    let guv = ue.dot(ve);
    let gvv = ve.dot(ve);
    let det = guu * gvv - guv * guv;
    if det.abs() < 1e-12 {
        return None; // degenerate quad
    }
    let wu = rel.dot(ue);
    let wv = rel.dot(ve);
    let a = (gvv * wu - guv * wv) / det;
    let b = (guu * wv - guv * wu) / det;
    if !(0.0..=1.0).contains(&a) || !(0.0..=1.0).contains(&b) {
        return None; // outside the quad
    }
    Some(([a, b], t))
}

/// Resolve an [`ImageSprite`] into its four world corners (`TL, TR, BL,
/// BR`), or `None` when a `double_sided == false` world quad faces away
/// from the camera (back-face cull) or its plane is degenerate. The
/// camera basis is used only for [`ImageFacing::Billboard`] and the cull
/// test.
fn resolve_quad(sprite: &ImageSprite, image: usize, camera: &Camera) -> Option<QuadDraw> {
    let cam_pos = narrow(camera.pos);
    let cam_fwd = v_norm(narrow(camera.forward));

    let (u_hat, v_hat) = match sprite.facing {
        ImageFacing::World { u, v } => (v_norm(u.into()), v_norm(v.into())),
        ImageFacing::Billboard { up } => {
            // Horizontal axis ⟂ both the view direction and `up`; fall
            // back to the camera right when `up` is parallel to the view.
            let up = Vec3::from_array(up);
            let mut u_hat = v_norm(cam_fwd.cross(up));
            if u_hat.dot(u_hat) < 1e-12 {
                u_hat = v_norm(narrow(camera.right));
            }
            // Vertical axis ⟂ both, pointing *down* (rows grow downward)
            // so the top edge ends up toward `up`.
            let mut v_hat = v_norm(cam_fwd.cross(u_hat));
            if v_hat.dot(up) > 0.0 {
                v_hat = -v_hat;
            }
            (u_hat, v_hat)
        }
    };

    let du = u_hat * sprite.size[0];
    let dv = v_hat * sprite.size[1];
    let tl = Vec3::from_array(sprite.origin);
    let tr = tl + du;
    let bl = tl + dv;
    let br = tr + dv;

    // Back-face cull for fixed world quads (billboards always face us).
    if !sprite.double_sided
        && let ImageFacing::World { .. } = sprite.facing
    {
        let normal = du.cross(dv);
        // Front-facing when the quad normal points toward the camera.
        if normal.dot(cam_pos - tl) <= 0.0 {
            return None;
        }
    }

    Some(QuadDraw {
        corners: [tl, tr, bl, br].map(|c| c.to_array()),
        image,
        tint: sprite.tint,
        depth_test: sprite.depth_test,
        alpha_cutoff: sprite.alpha_cutoff,
    })
}

impl SceneRenderer {
    /// Draw world-space [`Line3`] segments over the frame
    /// [`render`](Self::render) composited, using that frame's camera +
    /// projection + depth buffer. Call **after** [`render`](Self::render)
    /// and **before** [`present`](Self::present) / `paint_egui`
    /// (`hud` feature) — the lines land in the framebuffer, so a
    /// subsequent `paint_egui` still draws its panels on top.
    ///
    /// `camera` must be the one the last frame rendered with (the
    /// projection is taken from that frame). Depth-tested segments
    /// (`Line3::depth_test`) are occluded by nearer rendered geometry;
    /// always-on-top segments ignore depth. See [`Line3`] for colour /
    /// width / blend semantics.
    pub fn draw_lines(&mut self, camera: &Camera, lines: &[Line3]) {
        on_backend!(&mut self.inner, b => b.draw_lines(camera, lines));
    }

    /// Upload (or replace) an RGBA8 image and return a stable [`ImageId`]
    /// to reference it in [`draw_images`](Self::draw_images). `rgba` is
    /// row-major, `width * height * 4` bytes, **straight** (un-premultiplied)
    /// alpha. The texture is retained until [`drop_image`](Self::drop_image),
    /// so the per-frame draw call stays cheap. Sampling is
    /// nearest-neighbour (pixel-art friendly — no blurring).
    ///
    /// Returns `None` for malformed input — a wrong byte count
    /// (`!= width·height·4`) or a zero dimension — so a bad upload can't be
    /// confused with the first valid id (`ImageId(0)`).
    pub fn upload_image(&mut self, rgba: &[u8], width: u32, height: u32) -> Option<ImageId> {
        let bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4));
        if rgba.is_empty() || bytes != Some(rgba.len()) {
            return None;
        }
        let slot = match &mut self.inner {
            BackendImpl::Cpu(c) => c.upload_image(rgba, width, height),
            BackendImpl::Gpu(g) => g.upload_image(rgba, width, height)?,
        };
        Some(self.images.insert(slot))
    }

    /// Release a texture uploaded with [`upload_image`](Self::upload_image).
    /// Stale handles (already dropped, or aliasing a reused slot) are a
    /// safe no-op — ids are generational since QE-B6.
    pub fn drop_image(&mut self, id: ImageId) {
        if let Some(slot) = self.images.remove(id) {
            on_backend!(&mut self.inner, b => b.drop_image(slot));
        }
    }

    /// Draw 2D [`ImageSprite`]s over the frame [`render`](Self::render)
    /// composited — flat textured quads placed in world space, using that
    /// frame's camera + projection + depth buffer. Same contract as
    /// [`draw_lines`](Self::draw_lines): call **after** [`render`](Self::render)
    /// and **before** [`present`](Self::present) / `paint_egui` (`hud` feature).
    ///
    /// UVs are perspective-correct (no affine warp on an obliquely-viewed
    /// quad). Depth-tested sprites are occluded by nearer rendered
    /// geometry (with a bias to avoid z-fighting on a coincident face);
    /// the texture's straight alpha + the [`ImageSprite::tint`] composite
    /// over the scene. `camera` must be the one the last frame rendered.
    pub fn draw_images(&mut self, camera: &Camera, images: &[ImageSprite]) {
        self.draw_image_batch(camera, images, false);
    }

    /// Draw world geometry such as smoke that also belongs in scene captures.
    /// Use the scene camera for every batch and keep the textures alive until
    /// the capture is taken or deferred. GPU capture includes the batch on
    /// linear BGRA8/RGBA8 surfaces, before any UI or debug lines.
    pub fn draw_scene_images(&mut self, camera: &Camera, images: &[ImageSprite]) {
        self.draw_image_batch(camera, images, true);
    }

    fn draw_image_batch(&mut self, camera: &Camera, images: &[ImageSprite], in_scene: bool) {
        // A stale image handle draws nothing.
        let quads: Vec<QuadDraw> = images
            .iter()
            .filter_map(|s| resolve_quad(s, self.images.index(s.image)?, camera))
            .collect();
        if !quads.is_empty() {
            match &mut self.inner {
                BackendImpl::Cpu(b) => b.draw_images(camera, &quads),
                BackendImpl::Gpu(b) => b.draw_images(camera, &quads, in_scene),
            }
        }
    }

    /// Screen→sprite pick: the nearest [`ImageSprite`] hit under window
    /// pixel `(x, y)`, resolving which texel was clicked. `sprites` is the
    /// same list passed to [`draw_images`](Self::draw_images) (image
    /// sprites are immediate-mode, so the caller owns the set). `None` for
    /// a miss.
    ///
    /// The ray is intersected with each quad's plane and mapped to its
    /// `uv` / source texel. A texel whose alpha is below the sprite's
    /// [`ImageSprite::alpha_cutoff`] (and any fully-transparent texel) is
    /// **see-through** — the pick passes through it to a sprite behind.
    /// For [`depth_test`](ImageSprite::depth_test) sprites the hit is
    /// rejected when nearer scene geometry occludes that pixel (shares the
    /// depth convention + bias of [`pick`](Self::pick); on the GPU backend
    /// the occlusion test costs a click-time depth readback).
    #[must_use]
    pub fn pick_image(
        &self,
        camera: &Camera,
        x: f64,
        y: f64,
        sprites: &[ImageSprite],
    ) -> Option<ImagePickHit> {
        let (width, height) = on_backend!(&self.inner, b => b.window_dims());
        let on_screen =
            (0.0..f64::from(width)).contains(&x) && (0.0..f64::from(height)).contains(&y);
        if sprites.is_empty() || !on_screen {
            return None;
        }
        let dir = narrow(self.pixel_ray(camera, x, y)?);
        let dir_len = dir.length();
        if dir_len < 1e-9 {
            return None;
        }
        let origin = narrow(camera.pos);
        // How far the scene is under this pixel, `None` for the sky.
        let scene_t = self.pick_depth(x as u32, y as u32);

        let hits = sprites.iter().filter_map(|sprite| {
            let slot = self.images.index(sprite.image)?;
            // A quad that isn't drawn because of its back face can't be hit.
            let quad = resolve_quad(sprite, slot, camera)?;
            let (uv, t) = ray_quad_uv(origin.to_array(), dir.to_array(), &quad.corners)?;
            let distance = t * dir_len;
            if sprite.depth_test && scene_t.is_some_and(|scene| distance > scene + PICK_DEPTH_BIAS)
            {
                return None;
            }

            let (width, height) = on_backend!(&self.inner, b => b.image_dims(slot))?;
            let texel = |at: f32, size: u32| ((at * size as f32) as u32).min(size - 1);
            let (tx, ty) = (texel(uv[0], width), texel(uv[1], height));
            // A fully transparent texel is never solid, whatever the cutoff.
            let cutoff = (sprite.alpha_cutoff.clamp(0.0, 1.0) * 255.0) as u8;
            let alpha = on_backend!(&self.inner, b => b.image_alpha_at(slot, tx, ty));
            (alpha >= cutoff.max(1)).then(|| ImagePickHit {
                image: sprite.image,
                uv,
                texel: (tx, ty),
                world: (origin + dir * t).to_array(),
                t: distance,
            })
        });
        // The first of equally near sprites wins.
        hits.min_by(|a, b| a.t.total_cmp(&b.t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dropped_image_never_resolves_to_a_newer_one() {
        let mut map = ImageSlotMap::default();
        let old = map.insert(0);
        assert_eq!(map.index(old), Some(0));
        assert_eq!(map.remove(old), Some(0));
        let new = map.insert(0);
        assert_eq!((map.index(old), map.remove(old)), (None, None));
        assert_eq!(map.index(new), Some(0));
        // The backend may fill a slot past the end.
        let far = map.insert(2);
        assert_eq!(map.index(far), Some(2));
        assert_eq!(
            map.index(ImageId {
                slot: 1,
                generation: 0
            }),
            None
        );
        assert_eq!(
            map.index(ImageId {
                slot: 9,
                generation: 0
            }),
            None
        );
    }

    /// A camera at the origin looking down +Y (voxlap z-down world): right
    /// = -X, down = +Z, forward = +Y. Handedness `right × down == forward`.
    fn cam_looking_y() -> Camera {
        Camera {
            pos: [0.0, 0.0, 0.0],
            right: [-1.0, 0.0, 0.0],
            down: [0.0, 0.0, 1.0],
            forward: [0.0, 1.0, 0.0],
        }
    }

    #[test]
    fn world_quad_corner_layout() {
        // Top-left at (-5, 10, -5); u = +X (width), v = +Z (down). A
        // 10×10 quad facing the camera (its +Y normal points back at us).
        let sprite = ImageSprite {
            image: ImageId {
                slot: 0,
                generation: 0,
            },
            origin: [-5.0, 10.0, -5.0],
            facing: ImageFacing::World {
                u: [1.0, 0.0, 0.0],
                v: [0.0, 0.0, 1.0],
            },
            size: [10.0, 10.0],
            tint: OverlayColor(0xFFFF_FFFF),
            alpha_cutoff: 0.0,
            depth_test: true,
            double_sided: true,
        };
        let q = resolve_quad(&sprite, 0, &cam_looking_y()).expect("front-facing");
        assert_eq!(q.corners[0], [-5.0, 10.0, -5.0], "TL = origin");
        assert_eq!(q.corners[1], [5.0, 10.0, -5.0], "TR = origin + u·size");
        assert_eq!(q.corners[2], [-5.0, 10.0, 5.0], "BL = origin + v·size");
        assert_eq!(q.corners[3], [5.0, 10.0, 5.0], "BR = origin + u + v");
    }

    #[test]
    fn world_quad_backface_culls_when_single_sided() {
        // Same plane but spanned so its normal (u × v) points *away* from
        // the camera: swap u/v so the winding flips.
        let sprite = ImageSprite {
            image: ImageId {
                slot: 0,
                generation: 0,
            },
            origin: [-5.0, 10.0, -5.0],
            facing: ImageFacing::World {
                u: [0.0, 0.0, 1.0], // v-ish
                v: [1.0, 0.0, 0.0], // u-ish → normal flips to -Y... toward camera?
            },
            size: [10.0, 10.0],
            tint: OverlayColor(0xFFFF_FFFF),
            alpha_cutoff: 0.0,
            depth_test: true,
            double_sided: false,
        };
        // With double_sided=false one of the two windings must cull; the
        // opposite winding must draw. Exactly one of the two resolves.
        let a = resolve_quad(&sprite, 0, &cam_looking_y()).is_some();
        let mut flipped = sprite;
        flipped.facing = ImageFacing::World {
            u: [1.0, 0.0, 0.0],
            v: [0.0, 0.0, 1.0],
        };
        let b = resolve_quad(&flipped, 0, &cam_looking_y()).is_some();
        assert!(a ^ b, "exactly one winding is front-facing");
    }

    #[test]
    fn double_sided_never_culls() {
        let mut sprite = ImageSprite {
            image: ImageId {
                slot: 0,
                generation: 0,
            },
            origin: [-5.0, 10.0, -5.0],
            facing: ImageFacing::World {
                u: [0.0, 0.0, 1.0],
                v: [1.0, 0.0, 0.0],
            },
            size: [10.0, 10.0],
            tint: OverlayColor(0xFFFF_FFFF),
            alpha_cutoff: 0.0,
            depth_test: true,
            double_sided: true,
        };
        assert!(resolve_quad(&sprite, 0, &cam_looking_y()).is_some());
        sprite.facing = ImageFacing::World {
            u: [1.0, 0.0, 0.0],
            v: [0.0, 0.0, 1.0],
        };
        assert!(resolve_quad(&sprite, 0, &cam_looking_y()).is_some());
    }

    #[test]
    fn ray_quad_uv_center_and_corners() {
        // 10×10 quad on the y=10 plane: TL(-5,10,-5) u=+X v=+Z. Camera at
        // origin looking +Y. A ray straight at the quad centre → uv (.5,.5).
        let corners = [
            [-5.0, 10.0, -5.0], // TL
            [5.0, 10.0, -5.0],  // TR
            [-5.0, 10.0, 5.0],  // BL
            [5.0, 10.0, 5.0],   // BR
        ];
        let (uv, t) = ray_quad_uv([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], &corners).expect("center hit");
        assert!(
            (uv[0] - 0.5).abs() < 1e-5 && (uv[1] - 0.5).abs() < 1e-5,
            "centre → (.5,.5)"
        );
        assert!((t - 10.0).abs() < 1e-4, "t = plane distance");
        // Ray toward the TL corner texel region (−x, +y, −z) → uv near (0,0).
        let (uv_tl, _) = ray_quad_uv([0.0, 0.0, 0.0], [-4.0, 10.0, -4.0], &corners).unwrap();
        assert!(uv_tl[0] < 0.2 && uv_tl[1] < 0.2, "toward TL → small uv");
    }

    #[test]
    fn ray_quad_uv_misses_outside_and_behind() {
        let corners = [
            [-5.0, 10.0, -5.0],
            [5.0, 10.0, -5.0],
            [-5.0, 10.0, 5.0],
            [5.0, 10.0, 5.0],
        ];
        // Ray pointing away (−Y) never reaches the +Y plane in front.
        assert!(ray_quad_uv([0.0, 0.0, 0.0], [0.0, -1.0, 0.0], &corners).is_none());
        // Ray parallel to the quad plane (in +X) → no intersection.
        assert!(ray_quad_uv([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], &corners).is_none());
        // Ray hitting the plane far outside the quad → outside uv.
        assert!(ray_quad_uv([100.0, 0.0, 0.0], [0.0, 1.0, 0.0], &corners).is_none());
    }

    #[test]
    fn billboard_axes_orthogonal_and_top_toward_up() {
        // World up = -Z (z-down world). The billboard's v (top→bottom)
        // must point away from `up`, and u/v must be ⟂ the view direction.
        let up = [0.0, 0.0, -1.0];
        let sprite = ImageSprite {
            image: ImageId {
                slot: 0,
                generation: 0,
            },
            origin: [0.0, 50.0, 0.0],
            facing: ImageFacing::Billboard { up },
            size: [4.0, 4.0],
            tint: OverlayColor(0xFFFF_FFFF),
            alpha_cutoff: 0.0,
            depth_test: false,
            double_sided: false, // billboards must NEVER cull
        };
        let q = resolve_quad(&sprite, 0, &cam_looking_y()).expect("billboard always faces camera");
        let [tl, tr, bl, _] = q.corners.map(Vec3::from_array);
        let (u, v) = (tr - tl, bl - tl); // u·size, v·size
        let fwd = Vec3::Y;
        assert!(u.dot(fwd).abs() < 1e-5, "u ⟂ view");
        assert!(v.dot(fwd).abs() < 1e-5, "v ⟂ view");
        assert!(u.dot(v).abs() < 1e-5, "u ⟂ v");
        assert!(
            v.dot(Vec3::from_array(up)) < 0.0,
            "rows grow away from `up` (top edge toward up)"
        );
    }

    #[test]
    fn billboard_images_are_not_mirrored() {
        for camera in [cam_looking_y(), Camera::from_yaw_pitch([0.; 3], 0.7, 0.3)] {
            let up = (-narrow(camera.down)).to_array();
            let quad = resolve_quad(
                &ImageSprite {
                    image: ImageId {
                        slot: 0,
                        generation: 0,
                    },
                    origin: [0.; 3],
                    facing: ImageFacing::Billboard { up },
                    size: [2., 2.],
                    tint: OverlayColor(0xffff_ffff),
                    alpha_cutoff: 0.,
                    depth_test: false,
                    double_sided: false,
                },
                0,
                &camera,
            )
            .unwrap();
            let [tl, tr, bl, _] = quad.corners.map(Vec3::from_array);
            assert!((tr - tl).dot(narrow(camera.right)) > 1.99);
            assert!((bl - tl).dot(narrow(camera.down)) > 1.99);
        }
    }
}
