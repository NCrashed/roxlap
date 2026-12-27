//! Composite a decoded image rectangle, capture the visible slab, then dispose.

use super::{VoxelFrame, voxelize_rgba};

type Pixel = [u8; 4];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Blend {
    Source,
    Over,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Disposal {
    Keep,
    Background,
    Previous,
}

pub(crate) struct Frame<'a> {
    pub rgba: &'a [u8],
    pub offset: [u32; 2],
    pub size: [u32; 2],
    pub blend: Blend,
    pub dispose: Disposal,
}

impl Frame<'_> {
    /// GIF rectangles can extend past the screen. Clip the destination only,
    /// keeping the original source stride even for a partly visible row.
    fn rows<'a>(
        &self,
        pixels: &'a mut [Pixel],
        stride: usize,
    ) -> impl Iterator<Item = &'a mut [Pixel]> {
        let [left, top] = self.offset.map(|n| n as usize);
        let [width, height] = self.size.map(|n| n as usize);
        let start = left.min(stride);
        let end = (start + width).min(stride);
        pixels
            .chunks_exact_mut(stride)
            .skip(top)
            .take(height)
            .map(move |row| &mut row[start..end])
    }
}

pub(crate) struct Canvas {
    dims: [u32; 3],
    cutoff: u8,
    pixels: Vec<Pixel>,
}

impl Canvas {
    pub fn new(dims: [u32; 3], cutoff: u8) -> Self {
        let [width, _, height] = dims;
        Self {
            dims,
            cutoff,
            pixels: vec![[0; 4]; width as usize * height as usize],
        }
    }

    pub fn render(&mut self, frame: &Frame<'_>) -> VoxelFrame {
        let stride = self.dims[0] as usize;
        let previous = self.draw(frame);
        let visible = voxelize_rgba(self.pixels.as_flattened(), self.dims, self.cutoff);
        match frame.dispose {
            Disposal::Keep => {}
            Disposal::Background => {
                for row in frame.rows(&mut self.pixels, stride) {
                    row.fill([0; 4]);
                }
            }
            Disposal::Previous => {
                for (dst, pixel) in frame.rows(&mut self.pixels, stride).flatten().zip(previous) {
                    *dst = pixel;
                }
            }
        }
        visible
    }

    fn draw(&mut self, frame: &Frame<'_>) -> Vec<Pixel> {
        let stride = self.dims[0] as usize;
        let source = frame.rgba.as_chunks::<4>().0;
        // Only Previous needs a backup, and only for the visible rectangle.
        let mut previous = Vec::new();
        for (y, row) in frame.rows(&mut self.pixels, stride).enumerate() {
            if frame.dispose == Disposal::Previous {
                previous.extend_from_slice(row);
            }
            let start = y * frame.size[0] as usize;
            let src = &source[start..start + row.len()];
            if frame.blend == Blend::Source {
                row.copy_from_slice(src);
            } else {
                for (dst, &pixel) in row.iter_mut().zip(src) {
                    over(dst, pixel);
                }
            }
        }
        previous
    }
}

/// GIF supplies only the two endpoints. APNG also uses partial alpha.
#[allow(clippy::cast_possible_truncation)]
fn over(dst: &mut Pixel, src: Pixel) {
    match src[3] {
        0 => {}
        255 => *dst = src,
        alpha => {
            let a = u32::from(alpha);
            let remaining = 255 - a;
            for (d, s) in dst[..3].iter_mut().zip(src) {
                *d = ((u32::from(s) * a + u32::from(*d) * remaining) / 255) as u8;
            }
            dst[3] = (a + u32::from(dst[3]) * remaining / 255) as u8;
        }
    }
}
