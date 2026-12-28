//! Software rasteriser for egui tessellation — the CPU backend's `hud`
//! overlay path (no GPU). egui hands us textured triangles
//! ([`ClippedPrimitive`] meshes); we sample the font/image atlas,
//! modulate by the per-vertex colour, and src-over the result into the
//! softbuffer framebuffer.
//!
//! Scope: `Primitive::Mesh` only — `Primitive::Callback` (custom GPU
//! paints) is ignored, which is fine for a HUD. Compositing is done in
//! sRGB space directly (egui's wgpu shader works in linear); the gamma
//! shortcut is visually fine for UI text/panels and keeps the inner
//! loop integer-cheap.

use std::collections::HashMap;
use std::ops::Range;

use egui::epaint::{ClippedPrimitive, Primitive, Vertex};
use egui::{Color32, ImageData, TextureId, TexturesDelta};
use glam::{Vec2, Vec4};

use crate::cpu::raster::{Triangle, draw_in_bands};

/// One cached egui texture: premultiplied sRGBA pixels, row-major
/// (top-to-bottom), `w × h`.
struct Tex {
    w: usize,
    h: usize,
    px: Vec<Color32>,
}

impl Tex {
    /// The nearest texel as RGBA `0..=255`.
    fn sample(&self, uv: Vec2) -> Vec4 {
        let x = ((uv.x * self.w as f32) as usize).min(self.w - 1);
        let y = ((uv.y * self.h as f32) as usize).min(self.h - 1);
        Vec4::from_array(self.px[y * self.w + x].to_array().map(f32::from))
    }
}

/// Atlas cache + rasteriser. Holds the textures egui uploads via the
/// per-frame [`egui::TexturesDelta`]; [`Self::paint`] draws a frame's
/// primitives into a `0x00RRGGBB` framebuffer.
#[derive(Default)]
pub(crate) struct EguiRaster {
    textures: HashMap<TextureId, Tex>,
}

impl EguiRaster {
    /// Apply a frame's texture uploads and partial patches. Call before
    /// [`Self::paint`], and [`Self::free_textures`] after it.
    pub(crate) fn update_textures(&mut self, textures: &TexturesDelta) {
        // Deltas for one texture are ordered, so apply them in sequence.
        let set = textures
            .set
            .iter()
            .flat_map(|(id, deltas)| deltas.iter().map(move |delta| (id, delta)));
        for (id, delta) in set {
            let [pw, ph] = delta.image.resolution();
            // egui 0.34 merged font atlases into `Color` (the `Font`
            // variant is gone); pixels are premultiplied sRGBA.
            let ImageData::Color(img) = &delta.image;
            let patch: Vec<Color32> = img.pixels().to_vec();
            match delta.pos {
                // Whole-texture (re)upload.
                None => {
                    self.textures.insert(
                        *id,
                        Tex {
                            w: pw,
                            h: ph,
                            px: patch,
                        },
                    );
                }
                // Patch a sub-region of an existing texture.
                Some([ox, oy]) => {
                    if let Some(tex) = self.textures.get_mut(id) {
                        for row in 0..ph {
                            let dy = oy + row;
                            if dy >= tex.h {
                                break;
                            }
                            for col in 0..pw {
                                let dx = ox + col;
                                if dx >= tex.w {
                                    continue;
                                }
                                tex.px[dy * tex.w + dx] = patch[row * pw + col];
                            }
                        }
                    }
                }
            }
        }
    }

    /// Drop the textures egui is done with. The frame that frees a
    /// texture may still draw with it, so this follows [`Self::paint`].
    pub(crate) fn free_textures(&mut self, textures: &TexturesDelta) {
        for id in &textures.free {
            self.textures.remove(id);
        }
    }

    /// Rasterise `jobs` into `fb` (`width × height`, `0x00RRGGBB`).
    /// `pixels_per_point` scales egui's logical points to physical
    /// pixels.
    pub(crate) fn paint(
        &self,
        fb: &mut [u32],
        width: u32,
        height: u32,
        jobs: &[ClippedPrimitive],
        pixels_per_point: f32,
    ) {
        if jobs.is_empty() {
            return;
        }
        let fb = &mut fb[..width as usize * height as usize];
        draw_in_bands(fb, width as usize, |rows, pixels| {
            let mut band = Band {
                columns: 0..width as i32,
                rows,
                pixels,
            };
            for job in jobs {
                self.paint_job(&mut band, job, pixels_per_point);
            }
        });
    }

    fn paint_job(&self, band: &mut Band, job: &ClippedPrimitive, ppp: f32) {
        let (min, max) = (job.clip_rect.min * ppp, job.clip_rect.max * ppp);
        let clip = PixelRect {
            columns: min.x.floor() as i32..max.x.ceil() as i32,
            rows: min.y.floor() as i32..max.y.ceil() as i32,
        };
        match &job.primitive {
            Primitive::Mesh(mesh) => {
                let clip = band.clip(&clip);
                if let Some(tex) = self.textures.get(&mesh.texture_id)
                    && !clip.columns.is_empty()
                    && !clip.rows.is_empty()
                {
                    for tri in mesh.indices.as_chunks::<3>().0 {
                        let vertices = tri.map(|i| &mesh.vertices[i as usize]);
                        band.triangle(&clip, tex, vertices, ppp);
                    }
                }
            }
            // Overwrites with black, without blending.
            Primitive::Clear(rect) => {
                let rect = job.clip_rect.intersect(*rect) * ppp;
                let rect = band.clip(&PixelRect {
                    columns: rect.min.x.round() as i32..rect.max.x.round() as i32,
                    rows: rect.min.y.round() as i32..rect.max.y.round() as i32,
                });
                for y in rect.rows {
                    band.row(y, rect.columns.clone()).fill(0);
                }
            }
            Primitive::Callback(_) => {} // GPU-only
        }
    }
}

struct PixelRect {
    columns: Range<i32>,
    rows: Range<i32>,
}

fn intersect(a: &Range<i32>, b: &Range<i32>) -> Range<i32> {
    a.start.max(b.start)..a.end.min(b.end)
}

/// Some rows of the framebuffer.
struct Band<'a> {
    columns: Range<i32>,
    rows: Range<i32>,
    pixels: &'a mut [u32],
}

impl Band<'_> {
    fn clip(&self, rect: &PixelRect) -> PixelRect {
        PixelRect {
            columns: intersect(&self.columns, &rect.columns),
            rows: intersect(&self.rows, &rect.rows),
        }
    }

    /// Pixels of row `y`, empty for an inverted range.
    fn row(&mut self, y: i32, columns: Range<i32>) -> &mut [u32] {
        let start = (y - self.rows.start) as usize * self.columns.len();
        let row = &mut self.pixels[start..start + self.columns.len()];
        row.get_mut(columns.start as usize..columns.end as usize)
            .unwrap_or_default()
    }

    /// `clip` lies inside this band.
    fn triangle(&mut self, clip: &PixelRect, tex: &Tex, vertices: [&Vertex; 3], ppp: f32) {
        let pos = vertices.map(|v| Vec2::new(v.pos.x, v.pos.y) * ppp);
        let lo = pos[0].min(pos[1]).min(pos[2]).floor().as_ivec2();
        let hi = pos[0].max(pos[1]).max(pos[2]).ceil().as_ivec2();
        let columns = intersect(&clip.columns, &(lo.x..hi.x));
        let rows = intersect(&clip.rows, &(lo.y..hi.y));
        if columns.is_empty() || rows.is_empty() {
            return;
        }
        let Some(tri) = Triangle::new(pos, 0.0) else {
            return;
        };

        let uv = vertices.map(|v| Vec2::new(v.uv.x, v.uv.y));
        let colors = vertices.map(|v| Vec4::from_array(v.color.to_array().map(f32::from)));
        // Panels are filled from a single white texel.
        let flat = (uv[0] == uv[1] && uv[0] == uv[2])
            && (colors[0] == colors[1] && colors[0] == colors[2]);
        let source = flat.then(|| Source::new(colors[0] * tex.sample(uv[0])));

        for y in rows {
            let inside = tri.row(y, columns.clone());
            let row = self.row(y, inside.clone());
            if let Some(source) = &source {
                row.iter_mut().for_each(|pixel| source.over(pixel));
                continue;
            }
            for (x, pixel) in inside.zip(row) {
                let [a, b, c] = tri.weights(Vec2::new(x as f32, y as f32) + 0.5);
                let color = colors[0] * a + colors[1] * b + colors[2] * c;
                let texel = tex.sample(uv[0] * a + uv[1] * b + uv[2] * c);
                Source::new(color * texel).over(pixel);
            }
        }
    }
}

/// A premultiplied colour to draw over opaque pixels, in 16.16 fixed point.
struct Source {
    rgb: [u32; 3],
    /// How much of the pixel below remains.
    keep: u32,
}

impl Source {
    /// `product` is vertex colour times texel, both `0..=255` RGBA.
    fn new(product: Vec4) -> Self {
        let [r, g, b, a] = (product * (65536.0 / 255.0)).to_array();
        // Half a unit more rounds to the nearest colour.
        Self {
            rgb: [r, g, b].map(|c| c as u32 + 0x8000),
            keep: 65536 - ((a / 255.0) as u32).min(65536),
        }
    }

    fn over(&self, pixel: &mut u32) {
        let channel = |i: usize, shift: u32| {
            let below = (*pixel >> shift) & 0xff;
            // An additive colour can go past white.
            ((self.rgb[i] + below * self.keep) >> 16).min(255) << shift
        };
        *pixel = channel(0, 16) | channel(1, 8) | channel(2, 0);
    }
}

#[cfg(test)]
mod tests {
    /// `Clear` blanks only the part of its rect inside the clip rect.
    #[test]
    fn clear_primitive_blanks_the_clipped_rect() {
        use egui::epaint::{ClippedPrimitive, Primitive};
        use egui::{Rect, pos2};

        let job = ClippedPrimitive {
            clip_rect: Rect::from_min_max(pos2(0.0, 0.0), pos2(2.0, 4.0)),
            primitive: Primitive::Clear(Rect::from_min_max(pos2(1.0, 1.0), pos2(3.0, 3.0))),
        };
        let mut fb = [1_u32; 16];
        super::EguiRaster::default().paint(&mut fb, 4, 4, &[job], 1.0);
        for (i, &px) in fb.iter().enumerate() {
            let cleared = i % 4 == 1 && (1..3).contains(&(i / 4));
            assert_eq!(px == 0, cleared, "pixel {i}");
        }
    }

    /// Paint a rectangle of two triangles over a grey 8x8 frame.
    fn paint_rect(color: egui::Color32) -> [u32; 64] {
        use egui::epaint::{ClippedPrimitive, ImageData, ImageDelta, Mesh, Primitive};
        use egui::{Color32, ColorImage, Rect, TextureId, TextureOptions, TexturesDelta, pos2};

        let mut mesh = Mesh::default();
        let rect = Rect::from_min_max(pos2(0.0, 0.0), pos2(8.0, 8.0));
        mesh.add_colored_rect(rect, color);
        let job = ClippedPrimitive {
            clip_rect: rect,
            primitive: Primitive::Mesh(mesh),
        };
        let white = ColorImage::filled([1, 1], Color32::WHITE);
        let delta = ImageDelta::full(ImageData::from(white), TextureOptions::NEAREST);
        let mut textures = TexturesDelta::default();
        textures
            .set
            .entry(TextureId::default())
            .or_default()
            .push(delta);
        let mut raster = super::EguiRaster::default();
        raster.update_textures(&textures);
        // egui checks in debug builds that no upload is dropped.
        textures.clear();
        let mut fb = [0x0080_8080; 64];
        raster.paint(&mut fb, 8, 8, &[job], 1.0);
        fb
    }

    #[test]
    fn a_see_through_rect_has_no_diagonal_seam() {
        let fb = paint_rect(egui::Color32::from_rgba_premultiplied(100, 0, 0, 128));
        assert!(fb.iter().all(|&px| px == fb[0]), "{fb:x?}");
        // 100 + 128 * 127 / 255 and 128 * 127 / 255.
        assert_eq!(fb[0], 0x00a4_4040);
    }

    #[test]
    fn an_opaque_rect_keeps_its_exact_colour() {
        let fb = paint_rect(egui::Color32::from_rgb(1, 127, 254));
        assert_eq!(fb, [0x0001_7ffe; 64]);
    }

    /// egui 0.37 stopped bundling fonts by default. Without the
    /// `default_fonts` feature every HUD glyph renders as an empty box.
    #[test]
    fn default_fonts_are_bundled() {
        assert!(!egui::FontDefinitions::default().font_data.is_empty());
    }
}
