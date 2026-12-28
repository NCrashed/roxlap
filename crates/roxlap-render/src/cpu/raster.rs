//! Triangle coverage shared by the image quads and the UI.
use glam::Vec2;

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

    fn weight(&self, p: Vec2) -> Option<f32> {
        let w = self.dir.perp_dot(p - self.origin) * self.scale;
        (w > 0. || (w == 0. && self.closed)).then_some(w)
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

    /// How much each corner contributes at `p`, or `None` outside.
    pub(crate) fn weights(&self, p: Vec2) -> Option<[f32; 3]> {
        let [a, b, c] = &self.0;
        Some([a.weight(p)?, b.weight(p)?, c.weight(p)?])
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
                    let hits = tris.iter().filter(|t| t.weights(p).is_some()).count();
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
        let w = tri.weights(p).unwrap();
        assert!((w.iter().sum::<f32>() - 1.).abs() < 1e-6);
        let back: Vec2 = corners.iter().zip(w).map(|(&c, w)| c * w).sum();
        assert!((back - p).length() < 1e-5);
        assert!(tri.weights(Vec2::ZERO).is_none());
    }
}
