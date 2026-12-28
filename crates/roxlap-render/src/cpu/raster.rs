//! Triangle coverage shared by the image quads and the UI.
use glam::Vec2;
use rayon::prelude::*;
use std::ops::Range;

/// Split `pixels` into bands of whole rows and draw them in parallel. `draw`
/// gets the rows of its band. Drawing everything in the same order in each
/// band keeps the blending order of every pixel.
pub(crate) fn draw_in_bands(
    pixels: &mut [u32],
    width: usize,
    draw: impl Fn(Range<i32>, &mut [u32]) + Sync,
) {
    if width == 0 {
        return;
    }
    let bands = 2 * rayon::current_num_threads();
    let height = (pixels.len() / width).div_ceil(bands).max(8);
    pixels
        .par_chunks_mut(height * width)
        .enumerate()
        .for_each(|(i, band)| {
            let top = i * height;
            let bottom = top + band.len() / width;
            draw(top as i32..bottom as i32, band);
        });
}

/// One triangle edge, stored in the same order by both of its triangles so
/// that they compute exactly opposite areas.
#[derive(Clone, Copy)]
struct Edge {
    origin: Vec2,
    dir: Vec2,
    scale: f32,
    /// Whether points exactly on the edge belong to this triangle.
    closed: bool,
}

impl Edge {
    fn new(a: Vec2, b: Vec2, inv_area: f32) -> Self {
        let forward = (a.x, a.y) <= (b.x, b.y);
        let (origin, end) = if forward { (a, b) } else { (b, a) };
        let dir = end - origin;
        // Flipped both by the direction and by the winding, so the two
        // triangles on either side always disagree.
        let scale = if forward { inv_area } else { -inv_area };
        Self {
            origin,
            dir,
            scale,
            closed: scale > 0.,
        }
    }

    fn weight(&self, p: Vec2) -> f32 {
        self.dir.perp_dot(p - self.origin) * self.scale
    }

    fn contains(&self, p: Vec2) -> bool {
        let w = self.weight(p);
        w > 0. || (w == 0. && self.closed)
    }

    /// Cut `lo..hi` down to where the edge crosses row `y`, keeping enough
    /// slack for rounding.
    fn clip_row(&self, y: f32, lo: &mut f32, hi: &mut f32) {
        // The weight grows along x by this much per pixel.
        let slope = -self.dir.y * self.scale;
        let offset = self.dir.x * (y - self.origin.y) / self.dir.y;
        let slack = 2. + (offset.abs() + self.origin.x.abs()) * 1e-6;
        // `max` and `min` ignore a NaN from an almost horizontal edge.
        if slope > 0. {
            *lo = lo.max(self.origin.x + offset - slack);
        } else if slope < 0. {
            *hi = hi.min(self.origin.x + offset + slack);
        }
    }
}

/// A triangle of either winding. Where two of them share an edge, every
/// point on it is inside exactly one.
pub(crate) struct Triangle([Edge; 3]);

impl Triangle {
    /// `None` if the area (twice, in pixels) is below `min_area`.
    pub(crate) fn new([a, b, c]: [Vec2; 3], min_area: f32) -> Option<Self> {
        let area = (b - a).perp_dot(c - a);
        (area.abs() > min_area).then(|| {
            let k = area.recip();
            Self([Edge::new(b, c, k), Edge::new(c, a, k), Edge::new(a, b, k)])
        })
    }

    /// How much each corner contributes at `p`.
    pub(crate) fn weights(&self, p: Vec2) -> [f32; 3] {
        self.0.map(|edge| edge.weight(p))
    }

    fn contains(&self, p: Vec2) -> bool {
        self.0.iter().all(|edge| edge.contains(p))
    }

    /// The pixels of row `y` whose centres are inside. That is one run, as
    /// the triangle is convex and the weights are monotonic along a row.
    pub(crate) fn row(&self, y: i32, columns: Range<i32>) -> Range<i32> {
        let centre = |x: i32| Vec2::new(x as f32, y as f32) + 0.5;
        let (mut lo, mut hi) = (columns.start as f32, columns.end as f32);
        for edge in &self.0 {
            edge.clip_row(y as f32 + 0.5, &mut lo, &mut hi);
        }
        let (mut start, mut end) = (lo as i32, hi.ceil() as i32);
        while start < end && !self.contains(centre(start)) {
            start += 1;
        }
        while start < end && !self.contains(centre(end - 1)) {
            end -= 1;
        }
        start..end
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbours_cover_every_point_of_a_quad_once() {
        // Corners on pixel centres, so many points lie exactly on an edge.
        let quads = [
            [(0.5, 0.5), (6.5, 0.5), (0.5, 6.5), (6.5, 6.5)],
            [(3.5, 0.5), (6.5, 3.5), (0.5, 3.5), (3.5, 6.5)],
            [(0.3, 0.9), (7.1, 1.7), (1.3, 6.2), (6.6, 7.4)],
        ];
        for quad in quads {
            let [a, b, c, d] = quad.map(Vec2::from);
            // Fans and strips, with equal and opposite windings.
            for pair in [[[a, b, c], [b, d, c]], [[a, b, c], [b, c, d]]] {
                let tris = pair.map(|t| Triangle::new(t, 0.).unwrap());
                for i in 0..64 {
                    let p = Vec2::new((i % 8) as f32, (i / 8) as f32) + 0.5;
                    let hits = tris.iter().filter(|t| t.contains(p)).count();
                    assert!(hits <= 1, "{p} drawn twice");
                    let centre = (a + b + c + d) / 4.;
                    if (p - centre).abs().element_sum() < 1.5 {
                        assert_eq!(hits, 1, "hole at {p}");
                    }
                }
            }
        }
    }

    #[test]
    fn weights_add_up_and_reproduce_the_corners() {
        let corners = [(1., 2.), (9., 3.), (4., 11.)].map(Vec2::from);
        let tri = Triangle::new(corners, 0.).unwrap();
        let p = Vec2::new(5., 5.);
        let w = tri.weights(p);
        assert!((w.iter().sum::<f32>() - 1.).abs() < 1e-6);
        let back: Vec2 = corners.iter().zip(w).map(|(&c, w)| c * w).sum();
        assert!((back - p).length() < 1e-5);
        assert!(tri.contains(p) && !tri.contains(Vec2::ZERO));
    }

    #[test]
    fn rows_match_a_test_of_every_pixel() {
        // xorshift, scaled from on-screen to far past the screen.
        let mut state = 0x9e37_79b9_u32;
        let mut random = |scale: f32| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32 - 0.5) * scale + 16.
        };
        for i in 0..3000 {
            let scale = [20., 60., 1e3, 1e6][i % 4];
            let mut corners = [Vec2::ZERO; 3].map(|_| Vec2::new(random(scale), random(scale)));
            if i % 3 == 0 {
                // Land on pixel centres, and level two corners.
                corners = corners.map(|c| c.floor() + 0.5);
                corners[1].y = corners[0].y;
            }
            let Some(tri) = Triangle::new(corners, 0.) else {
                continue;
            };
            for y in 0..32 {
                let inside = |&x: &i32| tri.contains(Vec2::new(x as f32, y as f32) + 0.5);
                let expected: Vec<i32> = (0..32).filter(inside).collect();
                let row: Vec<i32> = tri.row(y, 0..32).collect();
                assert_eq!(row, expected, "{corners:?} row {y}");
            }
        }
    }

    #[test]
    fn bands_cover_every_row_once() {
        for rows in [0, 1, 7, 8, 100, 1000] {
            let mut pixels = vec![0; rows * 3];
            draw_in_bands(&mut pixels, 3, |band, pixels| {
                for (y, row) in band.zip(pixels.chunks_mut(3)) {
                    row.iter_mut().for_each(|p| *p += y as u32 + 1);
                }
            });
            let expected: Vec<u32> = (0..rows * 3).map(|i| i as u32 / 3 + 1).collect();
            assert_eq!(pixels, expected);
        }
        draw_in_bands(&mut [], 0, |_, _| unreachable!());
    }
}
