//! Overlays drawn over the pending frame, between
//! [`GpuRenderer::render_scene`] and [`GpuRenderer::present`]: world-space
//! lines, textured quads and the egui HUD.

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};

use crate::GpuRenderer;
use crate::bindings::{
    BindGroupCache, Bindings, GrowBuffer, bgl_sampler_entry, bgl_storage_entry, bgl_texture_entry,
    bgl_uniform_entry, bind_group_layout, buffer, for_fragment, screen_pass, screen_pipeline,
    shader, uniform_buffer,
};
use crate::shader_src::{image_shader_source, line_shader_source};

/// A world-space line segment for [`GpuRenderer::draw_lines_deferred`].
/// `color` is straight RGBA in `0..=1` (the alpha drives the over-blend);
/// `width_px` is the screen-space thickness; `depth_test` occludes the
/// segment behind nearer marched geometry.
#[derive(Clone, Copy, Debug)]
pub struct GpuLine {
    /// First endpoint, world voxel units.
    pub a: [f32; 3],
    /// Second endpoint, world voxel units.
    pub b: [f32; 3],
    /// Straight (non-premultiplied) RGBA, each channel `0..=1`; alpha
    /// drives the over-blend onto the frame.
    pub color: [f32; 4],
    /// Screen-space line thickness in pixels; values below `1.0` are
    /// clamped up to 1 px.
    pub width_px: f32,
    /// `true` ⇒ fragments behind nearer marched scene geometry are
    /// discarded (with a small bias so surface-hugging lines don't
    /// z-fight); `false` ⇒ always drawn on top.
    pub depth_test: bool,
}

/// World camera basis for projecting [`GpuLine`] endpoints — the same
/// pinhole the scene-DDA pass marches with (`right`/`down`/`forward`
/// orthonormal, `pos` in world voxel units).
#[derive(Clone, Copy, Debug)]
pub struct GpuLineCamera {
    /// Eye position in world voxel units.
    pub pos: [f32; 3],
    /// Unit basis toward screen-right (must match the scene camera's
    /// right-handed `right × down == forward` basis).
    pub right: [f32; 3],
    /// Unit basis toward screen-down (+z is down in voxlap space).
    pub down: [f32; 3],
    /// Unit view direction; endpoints with a forward component below
    /// the near plane are clipped before projection.
    pub forward: [f32; 3],
}

/// A world-space 2D image-sprite quad for [`GpuRenderer::draw_images_deferred`].
/// `corners` are the four world points `TL, TR, BL, BR` (UVs `(0,0) (1,0)
/// (0,1) (1,1)`); `image` indexes a texture uploaded via
/// [`GpuRenderer::upload_image`]; `tint` is straight RGBA in `0..=1`
/// (multiplied into every texel); `depth_test` occludes the quad behind
/// nearer marched geometry. The facade resolves orientation + back-face
/// culling, so this is pure geometry.
#[derive(Clone, Copy, Debug)]
pub struct GpuImageQuad {
    /// The four world-space corner points in `TL, TR, BL, BR` order
    /// (voxel units), mapping to UVs `(0,0) (1,0) (0,1) (1,1)`. Need
    /// not be planar-axis-aligned; the quad is split into two
    /// perspective-correct triangles.
    pub corners: [[f32; 3]; 4],
    /// Texture handle returned by [`GpuRenderer::upload_image`].
    /// Quads referencing an id that was never uploaded are skipped.
    pub image: usize,
    /// Straight RGBA multiplier `0..=1` applied to every texel
    /// (`[1.0; 4]` = untinted); the combined alpha drives the
    /// over-blend.
    pub tint: [f32; 4],
    /// `true` ⇒ fragments behind nearer marched scene geometry are
    /// discarded; `false` ⇒ always drawn on top.
    pub depth_test: bool,
    /// Texels with alpha below this (`0..=1`) are discarded in the FS.
    /// `0.0` keeps the plain over-blend.
    pub alpha_cutoff: f32,
}

/// Near plane (camera-forward distance) that overlays are clipped to, so
/// the pinhole divide stays finite.
pub(crate) const LINE_NEAR_Z: f32 = 0.0625;
/// Depth-test slack (euclidean world distance) so a line resting on the
/// surface it traces doesn't z-fight the marched geometry.
const LINE_DEPTH_BIAS: f32 = 0.5;

/// `cam` is the camera-space point on the line. The shader divides by its
/// forward part, so the point is interpolated perspective-correctly, and
/// takes its length per pixel: distance itself isn't linear in either
/// space. `depth_test` is `1.0` or `0.0`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineVertex {
    ndc: [f32; 2],
    cam: [f32; 3],
    depth_test: f32,
    color: [f32; 4],
}

/// As [`LineVertex`]. `uv` is interpolated the same way as `cam`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ImageVertex {
    ndc: [f32; 2],
    cam: [f32; 3],
    depth_test: f32,
    cutoff: f32,
    uv: [f32; 2],
    tint: [f32; 4],
}

/// `Params` in `overlay.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OverlayParams {
    /// The window, which `clip.xy` ranges over.
    screen: [u32; 2],
    depth_bias: f32,
    /// Ignore the depth buffer: it is missing or from an older frame.
    no_depth: u32,
    /// The depth buffer is stored unflipped, so the lookup is mirrored.
    flip_x: u32,
    /// The size the scene was marched at.
    depth: [u32; 2],
    _pad: u32,
}

/// The marcher's pinhole, for projecting overlays onto its pixels.
struct Projection<'a> {
    cam: &'a GpuLineCamera,
    size: Vec2,
    half_w: f32,
    half_h: f32,
    flip_x: bool,
}

impl<'a> Projection<'a> {
    fn new(cam: &'a GpuLineCamera, (w, h): (u32, u32), fov_y: f32, flip_x: bool) -> Self {
        let size = Vec2::new(w as f32, h as f32);
        let half_h = (fov_y * 0.5).tan();
        Self {
            cam,
            size,
            half_w: half_h * (size.x / size.y),
            half_h,
            flip_x,
        }
    }

    fn to_camera(&self, p: [f32; 3]) -> [f32; 3] {
        let c = self.cam;
        crate::camera_coords(c.pos, c.right, c.down, c.forward, p)
    }

    /// NDC of a camera-space point, before [`Self::flip`].
    fn ndc(&self, [x, y, z]: [f32; 3]) -> Vec2 {
        Vec2::new(x / (z * self.half_w), -y / (z * self.half_h))
    }

    /// Mirror x like the blit does.
    fn flip(&self, ndc: Vec2) -> [f32; 2] {
        [if self.flip_x { -ndc.x } else { ndc.x }, ndc.y]
    }
}

/// Six vertices per line in view: a quad of constant screen width.
fn build_line_vertices(proj: &Projection, lines: &[GpuLine]) -> Vec<LineVertex> {
    let mut out = Vec::with_capacity(lines.len() * 6);
    for line in lines {
        let [from, to] = [line.a, line.b].map(|p| Vec3::from(proj.to_camera(p)));
        let dz = to.z - from.z;
        let (mut t0, mut t1) = (0.0f32, 1.0f32);
        if from.z < LINE_NEAR_Z && to.z < LINE_NEAR_Z {
            continue;
        }
        if from.z < LINE_NEAR_Z {
            t0 = (LINE_NEAR_Z - from.z) / dz;
        } else if to.z < LINE_NEAR_Z {
            t1 = (LINE_NEAR_Z - from.z) / dz;
        }
        let ends = [t0, t1].map(|t| from + (to - from) * t);
        let [p0, p1] =
            ends.map(|p| (proj.ndc(p.to_array()) * Vec2::new(0.5, -0.5) + 0.5) * proj.size);
        let half = line.width_px.max(1.0) * 0.5;
        let along = p1 - p0;
        let offset = along.perp() / along.length().max(1e-6) * half;
        let vertex = |px: Vec2, end: Vec3| LineVertex {
            ndc: proj.flip(px / proj.size * Vec2::new(2.0, -2.0) + Vec2::new(-1.0, 1.0)),
            cam: end.to_array(),
            depth_test: f32::from(line.depth_test),
            color: line.color,
        };
        let [a, b] = [p0 + offset, p0 - offset].map(|p| vertex(p, ends[0]));
        let [c, d] = [p1 + offset, p1 - offset].map(|p| vertex(p, ends[1]));
        out.extend([a, b, c, c, b, d]);
    }
    out
}

/// Camera-space textured-quad vertex (near-clip working set): the
/// `(right, down, forward)` components + the texture `uv`.
#[derive(Clone, Copy)]
struct ClipVertex {
    cam: [f32; 3],
    uv: [f32; 2],
}

/// Clip a convex camera-space polygon against the near plane
/// (`forward >= LINE_NEAR_Z`), interpolating UVs at each crossing.
fn clip_near(poly: &[ClipVertex]) -> Vec<ClipVertex> {
    let n = poly.len();
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..n {
        let cur = poly[i];
        let prev = poly[(i + n - 1) % n];
        let cur_in = cur.cam[2] >= LINE_NEAR_Z;
        let prev_in = prev.cam[2] >= LINE_NEAR_Z;
        if cur_in != prev_in {
            let t = (LINE_NEAR_Z - prev.cam[2]) / (cur.cam[2] - prev.cam[2]);
            let (from, to) = (Vec3::from_array(prev.cam), Vec3::from_array(cur.cam));
            let (uv0, uv1) = (Vec2::from_array(prev.uv), Vec2::from_array(cur.uv));
            let mut cam = from + (to - from) * t;
            cam.z = LINE_NEAR_Z;
            out.push(ClipVertex {
                cam: cam.to_array(),
                uv: (uv0 + (uv1 - uv0) * t).to_array(),
            });
        }
        if cur_in {
            out.push(cur);
        }
    }
    out
}

/// Triangles for the part of `quad` in front of the near plane.
fn build_image_vertices(proj: &Projection, quad: &GpuImageQuad) -> Vec<ImageVertex> {
    let project = |v: ClipVertex| ImageVertex {
        ndc: proj.flip(proj.ndc(v.cam)),
        cam: v.cam,
        depth_test: f32::from(quad.depth_test),
        cutoff: quad.alpha_cutoff,
        uv: v.uv,
        tint: quad.tint,
    };
    let corner = |i: usize| ClipVertex {
        cam: proj.to_camera(quad.corners[i]),
        uv: [(i & 1) as f32, (i >> 1) as f32],
    };
    let [tl, tr, bl, br] = [0, 1, 2, 3].map(corner);
    let mut out = Vec::with_capacity(12);
    for triangle in [[tl, tr, bl], [tr, br, bl]] {
        let clipped = clip_near(&triangle);
        if let Some((&first, rest)) = clipped.split_first() {
            for edge in rest.windows(2) {
                out.extend([first, edge[0], edge[1]].map(project));
            }
        }
    }
    out
}

/// One kind of overlay: straight-alpha triangles, depth-tested by the
/// fragment shader against the marched scene.
struct OverlayPass {
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    vertices: GrowBuffer,
    /// Bound as the depth buffer before the first scene.
    no_scene: wgpu::Buffer,
}

impl OverlayPass {
    fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        label: &'static str,
        source: &str,
        extra: &[wgpu::BindGroupLayoutEntry],
        vertex: wgpu::VertexBufferLayout<'_>,
    ) -> Self {
        let mut entries = vec![bgl_uniform_entry(0), bgl_storage_entry(1, true)];
        entries.extend_from_slice(extra);
        let entries: Vec<_> = entries.into_iter().map(for_fragment).collect();
        let bgl = bind_group_layout(device, label, &entries);
        let target = wgpu::ColorTargetState {
            format,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        };
        let module = shader(device, label, source);
        Self {
            pipeline: screen_pipeline(device, label, &bgl, &module, &[Some(vertex)], target),
            bgl,
            params: uniform_buffer::<OverlayParams>(device, label),
            vertices: GrowBuffer::new(device, label, 4096, wgpu::BufferUsages::VERTEX),
            no_scene: buffer(device, label, 4, wgpu::BufferUsages::STORAGE),
        }
    }

    fn lines(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let vertex = wgpu::VertexBufferLayout {
            array_stride: size_of::<LineVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x2, // ndc
                1 => Float32x3, // cam
                2 => Float32,   // depth_test
                3 => Float32x4, // color
            ],
        };
        Self::new(
            device,
            format,
            "roxlap-gpu lines",
            &line_shader_source(),
            &[],
            vertex,
        )
    }

    fn images(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let vertex = wgpu::VertexBufferLayout {
            array_stride: size_of::<ImageVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x2, // ndc
                1 => Float32x3, // cam
                2 => Float32,   // depth_test
                3 => Float32,   // cutoff
                4 => Float32x2, // uv
                5 => Float32x4, // tint
            ],
        };
        let extra = [
            bgl_texture_entry(
                2,
                wgpu::TextureSampleType::Float { filterable: true },
                wgpu::TextureViewDimension::D2,
            ),
            bgl_sampler_entry(3),
        ];
        Self::new(
            device,
            format,
            "roxlap-gpu images",
            &image_shader_source(),
            &extra,
            vertex,
        )
    }

    /// Draw vertex ranges onto `view`, each with its own bind group.
    fn paint(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: &wgpu::TextureView,
        draws: impl IntoIterator<Item = (std::ops::Range<u32>, wgpu::BindGroup)>,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut pass = screen_pass(&mut encoder, "roxlap-gpu overlay", view, wgpu::LoadOp::Load);
        pass.set_pipeline(&self.pipeline);
        pass.set_vertex_buffer(0, self.vertices.get().slice(..));
        for (range, group) in draws {
            pass.set_bind_group(0, &group, &[]);
            pass.draw(range, 0..1);
        }
        drop(pass);
        queue.submit([encoder.finish()]);
    }

    /// The bindings every overlay shares.
    fn bindings(&self, depth: Option<&wgpu::Buffer>) -> Bindings {
        vec![
            (0, (&self.params).into()),
            (1, depth.unwrap_or(&self.no_scene).into()),
        ]
    }
}

struct ImagePass {
    overlay: OverlayPass,
    sampler: wgpu::Sampler,
}

/// An uploaded image and the bind group that draws it.
struct Image {
    view: wgpu::TextureView,
    bind_group: BindGroupCache,
}

/// Overlay state. The pipelines compile on first use.
#[derive(Default)]
pub(crate) struct Overlays {
    lines: Option<OverlayPass>,
    line_bind_group: BindGroupCache,
    image_pass: Option<ImagePass>,
    /// Indexed by image id. A dropped image leaves a free slot.
    images: Vec<Option<Image>>,
}

impl Overlays {
    /// Let go of the depth buffer. Otherwise an image that isn't drawn again
    /// would keep the old one in memory.
    pub(crate) fn release_depth(&mut self) {
        self.line_bind_group = BindGroupCache::default();
        for image in self.images.iter_mut().flatten() {
            image.bind_group = BindGroupCache::default();
        }
    }
}

impl GpuRenderer {
    /// `None` before any scene has set the field of view.
    fn overlay_projection<'a>(&self, cam: &'a GpuLineCamera) -> Option<Projection<'a>> {
        (self.last_fov_y_rad > 0.0)
            .then(|| Projection::new(cam, self.render_dims(), self.last_fov_y_rad, self.flip_x))
    }

    fn overlay_params(&self) -> OverlayParams {
        OverlayParams {
            screen: self.surface_dims().into(),
            depth_bias: LINE_DEPTH_BIAS,
            no_depth: (!self.scene_depth_valid).into(),
            flip_x: self.flip_x.into(),
            depth: self.render_dims().into(),
            _pad: 0,
        }
    }

    /// Draw world-space lines over the pending frame, using the last
    /// scene's field of view. They land on the marched geometry and are
    /// hidden behind it if depth-tested. Does nothing if no frame is
    /// pending.
    pub fn draw_lines_deferred(&mut self, cam: &GpuLineCamera, lines: &[GpuLine]) {
        let (Some(projection), Some(frame)) = (self.overlay_projection(cam), &self.pending_frame)
        else {
            return;
        };
        let vertices = build_line_vertices(&projection, lines);
        if vertices.is_empty() {
            return;
        }
        let params = self.overlay_params();
        let (device, queue) = (&self.device, &self.queue);
        let pass = self
            .overlays
            .lines
            .get_or_insert_with(|| OverlayPass::lines(device, self.surface_config.format));
        queue.write_buffer(&pass.params, 0, bytemuck::bytes_of(&params));
        pass.vertices.write(device, queue, &vertices);
        let depth = self.targets.as_ref().map(|t| &t.march.depth);
        let bindings = pass.bindings(depth);
        let group =
            self.overlays
                .line_bind_group
                .get(device, "roxlap-gpu lines", &pass.bgl, bindings);
        pass.paint(device, queue, &frame.1, [(0..vertices.len() as u32, group)]);
    }

    /// Upload an RGBA8 image and return its id for [`GpuImageQuad::image`].
    /// `rgba` is row-major with straight alpha. Ids of dropped images are
    /// used again. `None` if a side is zero or the data doesn't have
    /// `width * height * 4` bytes.
    pub fn upload_image(&mut self, rgba: &[u8], width: u32, height: u32) -> Option<usize> {
        if width == 0 || height == 0 || rgba.len() != (width as usize) * (height as usize) * 4 {
            return None;
        }
        let image = Image {
            view: crate::sky::upload_rgba(&self.device, &self.queue, rgba, width, height),
            bind_group: BindGroupCache::default(),
        };
        let images = &mut self.overlays.images;
        let slot = images
            .iter()
            .position(Option::is_none)
            .unwrap_or(images.len());
        if slot == images.len() {
            images.push(None);
        }
        images[slot] = Some(image);
        Some(slot)
    }

    /// Release an image uploaded with [`Self::upload_image`].
    pub fn drop_image(&mut self, id: usize) {
        if let Some(slot) = self.overlays.images.get_mut(id) {
            *slot = None;
        }
    }

    /// Draw textured quads over the pending frame, in order. The rules of
    /// [`Self::draw_lines_deferred`] apply. Quads with an unknown image
    /// are skipped.
    pub fn draw_images_deferred(&mut self, cam: &GpuLineCamera, quads: &[GpuImageQuad]) {
        let (Some(projection), Some(frame)) = (self.overlay_projection(cam), &self.pending_frame)
        else {
            return;
        };
        self.paint_images(&frame.1.clone(), &projection, self.overlay_params(), quads);
    }

    pub(crate) fn capture_images(
        &mut self,
        view: &wgpu::TextureView,
        cam: &GpuLineCamera,
        quads: &[GpuImageQuad],
    ) {
        let mut params = self.overlay_params();
        params.screen = self.logical_dims().into();
        params.flip_x = 0;
        let projection = Projection::new(cam, self.render_dims(), self.last_fov_y_rad, false);
        self.paint_images(view, &projection, params, quads);
    }

    fn paint_images(
        &mut self,
        view: &wgpu::TextureView,
        projection: &Projection<'_>,
        params: OverlayParams,
        quads: &[GpuImageQuad],
    ) {
        let (device, queue) = (&self.device, &self.queue);
        let mut vertices = Vec::new();
        let mut ranges = Vec::new();
        for quad in quads {
            if let Some(Some(_)) = self.overlays.images.get(quad.image) {
                let start = vertices.len() as u32;
                vertices.extend(build_image_vertices(projection, quad));
                ranges.push((start..vertices.len() as u32, quad.image));
            }
        }
        if vertices.is_empty() {
            return;
        }
        let ImagePass { overlay, sampler } = self.overlays.image_pass.get_or_insert_with(|| {
            ImagePass {
                overlay: OverlayPass::images(device, self.surface_config.format),
                // Crisp texels, and no wrapping at the edges.
                sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                    label: Some("roxlap-gpu images"),
                    ..Default::default()
                }),
            }
        });
        queue.write_buffer(&overlay.params, 0, bytemuck::bytes_of(&params));
        overlay.vertices.write(device, queue, &vertices);
        let depth = self.targets.as_ref().map(|t| &t.march.depth);
        let mut draws = Vec::with_capacity(ranges.len());
        for (range, id) in ranges {
            let Some(image) = &mut self.overlays.images[id] else {
                continue;
            };
            let mut bindings = overlay.bindings(depth);
            bindings.extend([(2, (&image.view).into()), (3, (&*sampler).into())]);
            let group = image
                .bind_group
                .get(device, "roxlap-gpu images", &overlay.bgl, bindings);
            draws.push((range, group));
        }
        overlay.paint(device, queue, view, draws);
    }

    /// Overlay an `egui` UI on the pending frame, then present it
    /// (`hud` feature). `jobs` are the host's tessellated primitives
    /// (`egui::Context::tessellate`), `textures` the per-frame texture
    /// delta from `egui::FullOutput`, `pixels_per_point` the UI scale.
    ///
    /// Draws with `LoadOp::Load` over the marcher's frame (a separate
    /// encoder submitted after the scene's), so the UI composites on top
    /// of the world. Texture updates still run if no frame is pending.
    #[cfg(feature = "hud")]
    pub fn paint_egui(
        &mut self,
        jobs: &[egui::ClippedPrimitive],
        textures: &egui::TexturesDelta,
        pixels_per_point: f32,
    ) {
        use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

        // wgpu only does a best-effort release while unwinding. Discard
        // the image normally before propagating a failed HUD upload, or
        // its acquire semaphore can still be live at swapchain teardown.
        if let Err(payload) = catch_unwind(AssertUnwindSafe(|| {
            self.submit_egui(jobs, textures, pixels_per_point);
        })) {
            self.pending_frame = None;
            resume_unwind(payload);
        }
        self.present();
    }

    #[cfg(feature = "hud")]
    fn submit_egui(
        &mut self,
        jobs: &[egui::ClippedPrimitive],
        textures: &egui::TexturesDelta,
        pixels_per_point: f32,
    ) {
        let format = self.surface_config.format;
        let egui_rend = self.egui_renderer.get_or_insert_with(|| {
            egui_wgpu::Renderer::new(
                &self.device,
                format,
                egui_wgpu::RendererOptions {
                    msaa_samples: 1,
                    depth_stencil_format: None,
                    dithering: false,
                    ..Default::default()
                },
            )
        });

        // Apply the uploads even with no frame to paint: the host clears
        // the delta after this call, so it can't be applied later.
        for (id, deltas) in &textures.set {
            for delta in deltas {
                egui_rend.update_texture(&self.device, &self.queue, *id, delta);
            }
        }
        let Some((_, surf_view)) = &self.pending_frame else {
            for id in &textures.free {
                egui_rend.free_texture(id);
            }
            return;
        };
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.surface_config.width, self.surface_config.height],
            pixels_per_point,
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("roxlap-gpu egui"),
            });
        let user_bufs =
            egui_rend.update_buffers(&self.device, &self.queue, &mut encoder, jobs, &screen);
        {
            // egui-wgpu wants a `'static` pass.
            let mut pass = screen_pass(
                &mut encoder,
                "roxlap-gpu egui",
                surf_view,
                wgpu::LoadOp::Load,
            )
            .forget_lifetime();
            egui_rend.render(&mut pass, jobs, &screen);
        }
        self.queue.submit(
            user_bufs
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        // Only after submit: this frame's draws may use a freed texture.
        for id in &textures.free {
            egui_rend.free_texture(id);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_line_through_the_near_plane_is_cut_there() {
        let cam = crate::GpuLineCamera {
            pos: [0.0; 3],
            right: [1.0, 0.0, 0.0],
            down: [0.0, 1.0, 0.0],
            forward: [0.0, 0.0, 1.0],
        };
        let projection = super::Projection::new(&cam, (100, 100), 1.0, false);
        let depths = |a: f32, b: f32| -> Vec<f32> {
            let line = crate::GpuLine {
                a: [0.0, 0.0, a],
                b: [0.0, 0.0, b],
                color: [1.0; 4],
                width_px: 2.0,
                depth_test: true,
            };
            let vertices = super::build_line_vertices(&projection, &[line]);
            vertices.iter().map(|v| v.cam[2]).collect()
        };
        let near = super::LINE_NEAR_Z;
        assert_eq!(depths(-2.0, 2.0), [near, near, 2.0, 2.0, near, 2.0]);
        assert_eq!(depths(2.0, -2.0), [2.0, 2.0, near, near, 2.0, near]);
        assert!(depths(-1.0, 0.0).is_empty());
    }

    /// Overlays from near to far, over a scene at a constant distance. Each
    /// pixel must be cut where its own world distance passes the scene's.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn overlays_are_cut_at_their_world_distance() {
        use super::*;
        use wgpu::util::DeviceExt;

        const SIZE: u32 = 64;
        const SCENE: f32 = 6.0;
        let Ok(gpu) = crate::HeadlessGpu::new_blocking(crate::GpuRendererSettings::default())
        else {
            eprintln!("[skip] no GPU adapter reachable");
            return;
        };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let cam = GpuLineCamera {
            pos: [0.0; 3],
            right: [1.0, 0.0, 0.0],
            down: [0.0, 1.0, 0.0],
            forward: [0.0, 0.0, 1.0],
        };
        let fov = std::f32::consts::FRAC_PI_2;
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let params = OverlayParams {
            screen: [SIZE; 2],
            depth_bias: 0.0,
            no_depth: 0,
            flip_x: 0,
            depth: [SIZE; 2],
            _pad: 0,
        };
        let depth = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[SCENE; (SIZE * SIZE) as usize]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let white = crate::sky::upload_rgba(device, queue, &[255; 4], 1, 1);
        let target = || {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: SIZE,
                    height: SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let paint = |pass: &OverlayPass, count: u32, extra: Bindings| {
            queue.write_buffer(&pass.params, 0, bytemuck::bytes_of(&params));
            let mut bindings = pass.bindings(Some(&depth));
            bindings.extend(extra);
            let group = crate::bindings::bind_group(device, "test", &pass.bgl, &bindings);
            let texture = target();
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            pass.paint(device, queue, &view, [(0..count, group)]);
            let pixels = buffer(
                device,
                "test",
                u64::from(SIZE * SIZE * 4),
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            );
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            encoder.copy_texture_to_buffer(
                texture.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &pixels,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(SIZE * 4),
                        rows_per_image: None,
                    },
                },
                texture.size(),
            );
            queue.submit([encoder.finish()]);
            crate::bindings::read_words(device, queue, &pixels, 0, u64::from(SIZE * SIZE)).unwrap()
        };
        // At 90 degrees, a pixel's slope is its NDC.
        let slope = |i: u32| (i as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;

        // A floor-level axis one unit below the eye, from 1.1 to 100 ahead.
        let mut lines = OverlayPass::lines(device, format);
        let projection = Projection::new(&cam, (SIZE, SIZE), fov, false);
        let line = GpuLine {
            a: [0.02, 1.0, 1.1],
            b: [0.02, 1.0, 100.0],
            color: [1.0; 4],
            width_px: 4.0,
            depth_test: true,
        };
        let vertices = build_line_vertices(&projection, &[line]);
        lines.vertices.write(device, queue, &vertices);
        let image = paint(&lines, vertices.len() as u32, vec![]);
        for y in SIZE / 2 + 1..SIZE - 4 {
            let forward = 1.0 / slope(y);
            let distance = forward.hypot(1.0);
            if (distance - SCENE).abs() > 0.5 {
                let drawn = image[(y * SIZE + SIZE / 2) as usize] != 0;
                assert_eq!(drawn, distance < SCENE, "line at distance {distance}");
            }
        }

        // A wall 5 ahead that fills the view. Its corners are 8.7 away.
        let mut images = OverlayPass::images(device, format);
        let quad = GpuImageQuad {
            corners: [[-5., -5., 5.], [5., -5., 5.], [-5., 5., 5.], [5., 5., 5.]],
            image: 0,
            tint: [1.0; 4],
            depth_test: true,
            alpha_cutoff: 0.0,
        };
        let vertices = build_image_vertices(&projection, &quad);
        images.vertices.write(device, queue, &vertices);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());
        let image = paint(
            &images,
            vertices.len() as u32,
            vec![(2, (&white).into()), (3, (&sampler).into())],
        );
        for y in 0..SIZE {
            for x in 0..SIZE {
                let distance = 5.0 * (1.0 + slope(x).powi(2) + slope(y).powi(2)).sqrt();
                if (distance - SCENE).abs() > 0.01 {
                    let drawn = image[(y * SIZE + x) as usize] != 0;
                    assert_eq!(drawn, distance < SCENE, "image at distance {distance}");
                }
            }
        }
    }
}
